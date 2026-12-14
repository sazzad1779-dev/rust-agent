use std::{convert::Infallible, time::Duration};

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::{HeaderValue, StatusCode},
    response::{
        Html, IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use tracing::Instrument;
use uuid::Uuid;

use crate::agent::{Agent, AgentEvent, Events, Query, Reply, types::ThinkingMode};

const TURN_TIMEOUT: Duration = Duration::from_secs(110);

pub fn router(agent: Agent) -> Router {
    Router::new()
        .route("/", get(chat_page))
        .route("/query", post(query))
        .route("/query/chat_stream", post(chat_stream))
        .with_state(agent)
}

async fn chat_page() -> Html<&'static str> {
    Html(include_str!("../ui/chat.html"))
}

#[derive(Deserialize)]
struct Request {
    query: String,
    session_id: String,
    user_id: Option<String>,
    initial: Option<bool>,
    thinking_mode: Option<String>,
}

impl Request {
    fn user_id(&self) -> &str {
        self.user_id
            .as_deref()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or("anonymous")
    }

    fn to_query(&self) -> Result<Query, &'static str> {
        if self.session_id.trim().is_empty() || self.query.trim().is_empty() {
            return Err("session_id and query must not be empty");
        }
        if self.session_id.len() > 256 || self.user_id().len() > 256 {
            return Err("session_id and user_id must fit in 256 bytes");
        }
        if self.query.chars().count() > 32_000 {
            return Err("query must fit in 32000 characters");
        }
        let thinking_mode = match self.thinking_mode.as_deref() {
            None => ThinkingMode::Mid,
            Some(mode) if mode.eq_ignore_ascii_case("low") => ThinkingMode::Low,
            Some(mode) if mode.eq_ignore_ascii_case("mid") => ThinkingMode::Mid,
            Some(mode) if mode.eq_ignore_ascii_case("high") => ThinkingMode::High,
            Some(_) => return Err("thinking_mode must be low, mid, or high"),
        };
        Ok(Query {
            question: self.query.clone(),
            user_id: self.user_id().into(),
            session_id: self.session_id.clone(),
            initial: self.initial.unwrap_or(false),
            thinking_mode,
        })
    }

    fn error(&self, status: StatusCode, message: &str) -> Response {
        (
            status,
            Json(json!({
                "success": false, "user_id": self.user_id(), "session_id": self.session_id,
                "content": message, "error": message, "sources": null, "email_actions": null,
                "title": null, "summary": null, "topics": null
            })),
        )
            .into_response()
    }
}

async fn query(State(agent): State<Agent>, body: Result<Json<Request>, JsonRejection>) -> Response {
    let mut turn = agent.telemetry.turn("query");
    let span = turn.span.clone();
    let response = async {
        let Json(request) = match body {
            Ok(body) => body,
            Err(error) => {
                turn.outcome("invalid");
                return error.into_response();
            }
        };
        let query = match request.to_query() {
            Ok(query) => query,
            Err(message) => {
                turn.outcome("invalid");
                return request.error(StatusCode::BAD_REQUEST, message);
            }
        };
        let events = Events::default();
        match tokio::time::timeout(TURN_TIMEOUT, agent.run(query, &events, turn.trace.clone()))
            .await
        {
            Ok(Ok(reply)) => {
                turn.outcome("success");
                Json(json!({
                    "success": true, "session_id": request.session_id, "user_id": request.user_id(),
                    "content": reply.content, "sources": reply.sources, "title": reply.title,
                    "summary": "", "topics": [], "email_actions": reply.email_actions, "error": null
                }))
                .into_response()
            }
            Ok(Err(_)) => {
                turn.outcome("error");
                request.error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "An error occurred while processing your request.",
                )
            }
            Err(_) => {
                turn.outcome("timeout");
                request.error(
                    StatusCode::REQUEST_TIMEOUT,
                    "Request timed out. Please try again.",
                )
            }
        }
    }
    .instrument(span)
    .await;
    with_request_id(response, turn.id)
}

async fn chat_stream(
    State(agent): State<Agent>,
    body: Result<Json<Request>, JsonRejection>,
) -> Response {
    let mut turn = agent.telemetry.turn("chat_stream");
    let id = turn.id;
    let Json(request) = match body {
        Ok(body) => body,
        Err(error) => {
            turn.outcome("invalid");
            return with_request_id(error.into_response(), id);
        }
    };
    let query = match request.to_query() {
        Ok(query) => query,
        Err(message) => {
            turn.outcome("invalid");
            return with_request_id(request.error(StatusCode::BAD_REQUEST, message), id);
        }
    };
    let (sender, receiver) = mpsc::channel(32);
    let span = turn.span.clone();
    tokio::spawn(async move {
        let events = Events(Some(sender.clone()));
        let result = tokio::select! {
            _ = sender.closed() => return,
            result = tokio::time::timeout(TURN_TIMEOUT, agent.run(query, &events, turn.trace.clone())) => result,
        };
        match result {
            Ok(Ok(reply)) => {
                turn.outcome("success");
                finish(&events, reply).await;
            }
            Ok(Err(_)) => {
                turn.outcome("error");
                send_error(&events, "An error occurred while processing your request.").await;
            }
            Err(_) => {
                turn.outcome("timeout");
                send_error(&events, "Request timed out. Please try again.").await;
            }
        }
    }.instrument(span));
    let response = ReceiverStream::new(receiver).map(|AgentEvent { kind, data }| {
        Ok::<_, Infallible>(Event::default().event(kind).data(data.to_string()))
    });
    let mut response = with_request_id(
        Sse::new(response)
            .keep_alive(KeepAlive::default())
            .into_response(),
        id,
    );
    response
        .headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    response
}

fn with_request_id(mut response: Response, id: Uuid) -> Response {
    let value = HeaderValue::from_str(&id.simple().to_string()).expect("hex request ID");
    response.headers_mut().insert("x-request-id", value);
    response
}

async fn finish(events: &Events, reply: Reply) {
    if !reply.sources.is_empty() {
        events
            .send("sources", json!({"sources": reply.sources}))
            .await;
    }
    if let Some(email_actions) = reply.email_actions {
        events
            .send("email_action", json!({"email_actions": email_actions}))
            .await;
    }
    if let Some(title) = reply.title {
        events.send("title", json!({"title": title})).await;
    }
    let usage =
        serde_json::to_value(reply.usage).unwrap_or_else(|_| Value::Object(Default::default()));
    events.send("usage", usage).await;
    events.send("done", json!({})).await;
}

async fn send_error(events: &Events, message: &str) {
    events
        .send("error", json!({"message": message, "content": message}))
        .await;
}
