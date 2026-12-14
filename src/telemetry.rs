use std::{
    env,
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde_json::{Value, json};
use tokio::{sync::mpsc, task::JoinHandle};
use tracing::Span;
use url::Url;
use uuid::Uuid;

#[derive(Clone, Default)]
pub struct Telemetry {
    sender: Option<mpsc::Sender<Vec<Value>>>,
    capture_content: bool,
}

#[derive(Clone, Default)]
pub struct Trace(Option<ContextIds>);

#[derive(Clone)]
struct ContextIds {
    trace: Arc<TraceData>,
    parent_id: String,
}

struct TraceData {
    trace_id: Uuid,
    name: &'static str,
    observations: Mutex<Vec<Value>>,
    first_token_ms: Mutex<Option<f64>>,
    started: Instant,
    content: Option<Mutex<TraceContent>>,
}

#[derive(Default)]
struct TraceContent {
    input: Option<Value>,
    output: Option<Value>,
}

pub struct Turn {
    pub span: Span,
    pub id: Uuid,
    pub trace: Trace,
    exporter: Telemetry,
    clock: Clock,
    outcome: &'static str,
    name: &'static str,
}

pub struct Observation {
    trace: Trace,
    id: String,
    clock: Clock,
    name: &'static str,
    kind: &'static str,
    finished: bool,
    content: TraceContent,
}

struct Clock {
    started: Instant,
    unix_nanos: u128,
}

impl Clock {
    fn start() -> Self {
        Self {
            started: Instant::now(),
            unix_nanos: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        }
    }
}

impl Telemetry {
    pub fn from_env() -> Result<(Self, Option<JoinHandle<()>>)> {
        let public = env::var("LANGFUSE_PUBLIC_KEY")
            .ok()
            .filter(|key| !key.is_empty());
        let secret = env::var("LANGFUSE_SECRET_KEY")
            .ok()
            .filter(|key| !key.is_empty());
        let (public, secret) = match (public, secret) {
            (Some(public), Some(secret)) => (public, secret),
            (None, None) => return Ok((Self::default(), None)),
            _ => anyhow::bail!("Set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"),
        };
        let host = env::var("LANGFUSE_HOST")
            .ok()
            .filter(|host| !host.trim().is_empty())
            .or_else(|| {
                env::var("LANGFUSE_BASE_URL")
                    .ok()
                    .filter(|host| !host.trim().is_empty())
            })
            .unwrap_or_else(|| "https://cloud.langfuse.com".into());
        let mut endpoint = Url::parse(&host).context("Invalid LANGFUSE_HOST")?;
        ensure!(
            matches!(endpoint.scheme(), "http" | "https")
                && endpoint.host_str().is_some()
                && endpoint.username().is_empty()
                && endpoint.password().is_none()
                && endpoint.query().is_none()
                && endpoint.fragment().is_none(),
            "LANGFUSE_HOST must be an HTTP(S) base URL without credentials, query, or fragment"
        );
        let path = format!(
            "{}/api/public/otel/v1/traces",
            endpoint.path().trim_end_matches('/')
        );
        endpoint.set_path(&path);
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(4))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        let environment =
            env::var("LANGFUSE_TRACING_ENVIRONMENT").unwrap_or_else(|_| "default".into());
        let (sender, mut receiver) = mpsc::channel::<Vec<Value>>(128);
        let worker = tokio::spawn(async move {
            while let Some(spans) = receiver.recv().await {
                let result = trace_request(&client, &endpoint, &public, &secret)
                    .json(&payload(spans, &environment))
                    .send()
                    .await;
                match result {
                    Ok(response) if response.status().is_success() => {
                        if let Ok(reply) = response.json::<Value>().await {
                            let rejected = &reply["partialSuccess"]["rejectedSpans"];
                            let rejected = rejected
                                .as_u64()
                                .or_else(|| rejected.as_str()?.parse().ok())
                                .unwrap_or_default();
                            if rejected > 0 {
                                tracing::warn!(rejected, "Langfuse partially rejected a trace");
                            }
                        }
                    }
                    Ok(response) if response.status() == reqwest::StatusCode::UNAUTHORIZED => {
                        tracing::warn!(
                            "Langfuse rejected the credentials; check the project ID or public key, secret key, and configured Langfuse region"
                        );
                    }
                    Ok(response) => {
                        tracing::warn!(status = %response.status(), "Langfuse rejected a trace")
                    }
                    Err(error) => tracing::warn!(
                        timed_out = error.is_timeout(),
                        "Langfuse trace export failed"
                    ),
                }
            }
        });
        let capture_content = !env::var("LANGFUSE_CAPTURE_CONTENT")
            .is_ok_and(|value| value.eq_ignore_ascii_case("false"));
        tracing::info!(host, capture_content, "Langfuse tracing enabled");
        Ok((
            Self {
                sender: Some(sender),
                capture_content,
            },
            Some(worker),
        ))
    }

    pub fn turn(&self, name: &'static str) -> Turn {
        let clock = Clock::start();
        let id = Uuid::new_v4();
        let span =
            tracing::info_span!("public_agent_turn", request_id = %id.simple(), operation = name);
        let trace = Trace(self.sender.as_ref().map(|_| ContextIds {
            trace: Arc::new(TraceData {
                trace_id: id,
                name,
                observations: Mutex::new(Vec::new()),
                first_token_ms: Mutex::new(None),
                started: clock.started,
                content: self.capture_content.then(Mutex::default),
            }),
            parent_id: span_id(),
        }));
        Turn {
            span,
            id,
            trace,
            exporter: self.clone(),
            clock,
            outcome: "cancelled",
            name,
        }
    }
}

fn trace_request(
    client: &reqwest::Client,
    endpoint: &Url,
    public_key_or_project_id: &str,
    secret_key: &str,
) -> reqwest::RequestBuilder {
    let request = client
        .post(endpoint.clone())
        .header("x-langfuse-ingestion-version", "4");
    if public_key_or_project_id.starts_with("pk-lf-") {
        request.basic_auth(public_key_or_project_id, Some(secret_key))
    } else {
        request
            .bearer_auth(secret_key)
            .header("langfuse-project-id", public_key_or_project_id)
    }
}

impl Turn {
    pub fn outcome(&mut self, outcome: &'static str) {
        self.outcome = outcome;
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.outcome == "skipped" {
            return;
        }
        let elapsed_ms = self.clock.started.elapsed().as_secs_f64() * 1000.0;
        self.span.in_scope(|| {
            tracing::info!(
                outcome = self.outcome,
                elapsed_ms,
                "Public agent turn finished"
            )
        });
        if let (Some(context), Some(sender)) = (&self.trace.0, &self.exporter.sender) {
            let first_token_ms = *context
                .trace
                .first_token_ms
                .lock()
                .expect("first token timing");
            let mut attrs = vec![(
                "langfuse.observation.metadata.outcome",
                self.outcome.to_owned(),
            )];
            if let Some(first_token_ms) = first_token_ms {
                attrs.push((
                    "langfuse.observation.metadata.first_token_ms",
                    format!("{first_token_ms:.1}"),
                ));
            }
            if let Some(content) = &context.trace.content {
                let mut content = content.lock().expect("trace content");
                attrs.extend(std::mem::take(&mut *content).attributes(self.outcome));
            }
            let root = observation(
                context,
                &context.parent_id,
                None,
                &self.clock,
                self.name,
                "agent",
                self.outcome,
                attrs,
            );
            let mut spans =
                std::mem::take(&mut *context.trace.observations.lock().expect("observations"));
            spans.push(root);
            if sender.try_send(spans).is_err() {
                tracing::warn!("Langfuse export queue unavailable; trace dropped");
            }
        }
    }
}

impl Trace {
    pub fn observation(&self, name: &'static str, kind: &'static str) -> Observation {
        Observation {
            trace: self.clone(),
            id: span_id(),
            clock: Clock::start(),
            name,
            kind,
            finished: false,
            content: TraceContent::default(),
        }
    }

    pub fn captures_content(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|context| context.trace.content.is_some())
    }

    pub fn input(&self, input: &str) {
        if self.captures_content() {
            self.input_json(json!(input));
        }
    }

    pub fn input_json(&self, input: Value) {
        if let Some(content) = self
            .0
            .as_ref()
            .and_then(|context| context.trace.content.as_ref())
        {
            content.lock().expect("trace content").input = Some(redact_content(input));
        }
    }

    pub fn output(&self, output: &str) {
        if self.captures_content() {
            self.output_json(json!(output));
        }
    }

    pub fn output_json(&self, output: Value) {
        if let Some(content) = self
            .0
            .as_ref()
            .and_then(|context| context.trace.content.as_ref())
        {
            content.lock().expect("trace content").output = Some(redact_content(output));
        }
    }

    pub fn first_token(&self) {
        if let Some(context) = &self.0 {
            let mut first = context
                .trace
                .first_token_ms
                .lock()
                .expect("first token timing");
            first.get_or_insert_with(|| context.trace.started.elapsed().as_secs_f64() * 1000.0);
        }
    }
}

impl Observation {
    pub fn captures_content(&self) -> bool {
        self.trace.captures_content()
    }

    pub fn input_json(mut self, input: Value) -> Self {
        if self.captures_content() {
            self.content.input = Some(redact_content(input));
        }
        self
    }

    pub fn output_json(mut self, output: Value) -> Self {
        if self.captures_content() {
            self.content.output = Some(redact_content(output));
        }
        self
    }

    pub fn child_trace(&self) -> Trace {
        Trace(self.trace.0.as_ref().map(|context| ContextIds {
            trace: context.trace.clone(),
            parent_id: self.id.clone(),
        }))
    }

    pub fn finish(mut self, outcome: &'static str, attrs: Vec<(&'static str, String)>) {
        self.record(outcome, attrs);
        self.finished = true;
    }

    fn record(&mut self, outcome: &str, mut attrs: Vec<(&'static str, String)>) {
        if let Some(context) = &self.trace.0 {
            attrs.push(("langfuse.observation.metadata.outcome", outcome.to_owned()));
            if self.kind == "tool" {
                attrs.push(("gen_ai.tool.name", self.name.to_owned()));
            }
            if self.captures_content() {
                attrs.extend(std::mem::take(&mut self.content).attributes(outcome));
            }
            let value = observation(
                context,
                &self.id,
                Some(&context.parent_id),
                &self.clock,
                self.name,
                self.kind,
                outcome,
                attrs,
            );
            context
                .trace
                .observations
                .lock()
                .expect("observations")
                .push(value);
        }
    }
}

impl Drop for Observation {
    fn drop(&mut self) {
        if !self.finished {
            self.record("cancelled", Vec::new());
        }
    }
}

impl TraceContent {
    fn attributes(self, outcome: &str) -> [(&'static str, String); 2] {
        let input = self.input.unwrap_or_else(|| json!({"status": "no_input"}));
        let output = self
            .output
            .unwrap_or_else(|| json!({"status": outcome, "result": "no_output"}));
        [
            ("langfuse.observation.input", input.to_string()),
            ("langfuse.observation.output", output.to_string()),
        ]
    }
}

fn redact_content(mut value: Value) -> Value {
    static EMAIL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b[\p{L}\p{N}.!#$%&'*+/=?^_\x60{|}~-]+@[\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)*\.[\p{L}]{2,}\b").expect("email regex")
    });
    fn visit(value: &mut Value, email: &Regex) {
        match value {
            Value::String(text) => {
                if let std::borrow::Cow::Owned(redacted) =
                    email.replace_all(text, "[redacted email]")
                {
                    *text = redacted;
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| visit(item, email)),
            Value::Object(fields) => fields.values_mut().for_each(|item| visit(item, email)),
            _ => {}
        }
    }
    visit(&mut value, &EMAIL);
    value
}

fn span_id() -> String {
    Uuid::new_v4().simple().to_string()[16..].to_owned()
}

fn observation(
    context: &ContextIds,
    id: &str,
    parent: Option<&str>,
    clock: &Clock,
    name: &str,
    kind: &str,
    outcome: &str,
    mut attrs: Vec<(&'static str, String)>,
) -> Value {
    attrs.extend([
        ("langfuse.trace.name", context.trace.name.to_owned()),
        ("langfuse.observation.type", kind.to_owned()),
    ]);
    let attributes: Vec<_> = attrs
        .into_iter()
        .map(|(key, value)| attribute(key, value))
        .collect();
    let error = matches!(outcome, "error" | "timeout");
    let mut span = json!({
        "traceId": context.trace.trace_id.simple().to_string(),
        "spanId": id,
        "name": name,
        "kind": 1,
        "startTimeUnixNano": clock.unix_nanos.to_string(),
        "endTimeUnixNano": (clock.unix_nanos + clock.started.elapsed().as_nanos()).to_string(),
        "status": {"code": if error { 2 } else { 1 }, "message": outcome},
        "attributes": attributes,
    });
    if let Some(parent) = parent {
        span["parentSpanId"] = json!(parent);
    }
    span
}

fn attribute(key: &str, value: impl Into<String>) -> Value {
    json!({"key": key, "value": {"stringValue": value.into()}})
}

fn payload(spans: Vec<Value>, environment: &str) -> Value {
    json!({"resourceSpans": [{
        "resource": {"attributes": [
            attribute("service.name", "sevensix-public-agent"),
            attribute("deployment.environment.name", environment),
        ]},
        "scopeSpans": [{"scope": {"name": "sevensix.public_agent"}, "spans": spans}]
    }]})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authenticates_with_the_public_and_secret_key_pair() {
        let endpoint = Url::parse("https://example.com/api/public/otel/v1/traces").unwrap();
        let client = reqwest::Client::new();
        let request = trace_request(&client, &endpoint, "pk-lf-test", "sk-lf-test")
            .build()
            .unwrap();
        assert_eq!(
            request.headers()[reqwest::header::AUTHORIZATION],
            "Basic cGstbGYtdGVzdDpzay1sZi10ZXN0"
        );
        assert!(!request.headers().contains_key("langfuse-project-id"));
        assert_eq!(request.headers()["x-langfuse-ingestion-version"], "4");
    }

    #[test]
    fn authenticates_with_a_project_id_and_bearer_secret() {
        let endpoint = Url::parse("https://example.com/api/public/otel/v1/traces").unwrap();
        let client = reqwest::Client::new();
        let request = trace_request(&client, &endpoint, "test-project-id", "sk-lf-test")
            .build()
            .unwrap();
        assert_eq!(
            request.headers()[reqwest::header::AUTHORIZATION],
            "Bearer sk-lf-test"
        );
        assert_eq!(request.headers()["langfuse-project-id"], "test-project-id");
        assert_eq!(request.headers()["x-langfuse-ingestion-version"], "4");
    }

    #[tokio::test]
    async fn exports_parented_observations_and_ignores_disabled_exporter() {
        let (sender, mut receiver) = mpsc::channel(1);
        let telemetry = Telemetry {
            sender: Some(sender),
            capture_content: true,
        };
        let mut turn = telemetry.turn("chat_stream");
        let trace_id = turn.id.simple().to_string();
        turn.trace.input("Find optics for me@example.com");
        turn.trace.output("Here are two options.");
        turn.trace.first_token();
        let tool = turn
            .trace
            .observation("retrieve_product_op", "tool")
            .input_json(json!("find optics"));
        tool.child_trace()
            .observation("validate_product", "generation")
            .finish(
                "success",
                vec![("gen_ai.request.model", "test-model".into())],
            );
        tool.output_json(json!({"source_count": 2}))
            .finish("success", Vec::new());
        turn.outcome("success");
        drop(turn);

        let spans = receiver.try_recv().unwrap();
        assert_eq!(spans.len(), 3);
        let generation = &spans[0];
        let tool = &spans[1];
        let root = &spans[2];
        assert_eq!(generation["traceId"], trace_id);
        assert_eq!(generation["parentSpanId"], tool["spanId"]);
        assert_eq!(tool["parentSpanId"], root["spanId"]);
        assert_eq!(root["status"]["code"], 1);
        assert!(root.get("parentSpanId").is_none());
        assert_eq!(
            span_attr(root, "langfuse.observation.input"),
            Some(
                json!("Find optics for [redacted email]")
                    .to_string()
                    .as_str()
            ),
        );
        assert_eq!(
            span_attr(root, "langfuse.observation.output"),
            Some(json!("Here are two options.").to_string().as_str()),
        );
        assert_eq!(span_attr(tool, "langfuse.observation.type"), Some("tool"));
        assert_eq!(
            span_attr(tool, "gen_ai.tool.name"),
            Some("retrieve_product_op")
        );
        assert_eq!(
            span_attr(tool, "langfuse.observation.input"),
            Some("\"find optics\"")
        );
        assert_eq!(
            span_attr(tool, "langfuse.observation.output"),
            Some("{\"source_count\":2}"),
        );
        let otlp = payload(spans, "test");
        assert_eq!(
            otlp["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"],
            "validate_product"
        );

        drop(Telemetry::default().turn("query"));
    }

    #[tokio::test]
    async fn respects_metadata_only_configuration() {
        let (sender, mut receiver) = mpsc::channel(1);
        let telemetry = Telemetry {
            sender: Some(sender),
            capture_content: false,
        };
        let turn = telemetry.turn("query");
        turn.trace.input("question");
        turn.trace.output_json(json!("answer"));
        turn.trace
            .observation("general_node", "generation")
            .input_json(json!("question"))
            .output_json(json!("answer"))
            .finish("success", Vec::new());
        drop(turn);
        for span in receiver.try_recv().unwrap() {
            assert_eq!(span_attr(&span, "langfuse.observation.input"), None);
            assert_eq!(span_attr(&span, "langfuse.observation.output"), None);
        }
    }

    #[tokio::test]
    async fn keeps_full_prompts_and_records_cancelled_outputs() {
        let (sender, mut receiver) = mpsc::channel(1);
        let telemetry = Telemetry {
            sender: Some(sender),
            capture_content: true,
        };
        let turn = telemetry.turn("query");
        let prompt = "Optical measurements. ".repeat(500);
        drop(
            turn.trace
                .observation("generate_response_node", "generation")
                .input_json(json!([
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": "Contact me at me@example.com."},
                ])),
        );
        drop(turn);

        let spans = receiver.try_recv().unwrap();
        for span in &spans {
            assert!(span_attr(span, "langfuse.observation.input").is_some());
            assert!(span_attr(span, "langfuse.observation.output").is_some());
        }
        let messages: Value =
            serde_json::from_str(span_attr(&spans[0], "langfuse.observation.input").unwrap())
                .unwrap();
        assert_eq!(messages[0]["content"], prompt);
        assert_eq!(messages[1]["content"], "Contact me at [redacted email].");
        let output: Value =
            serde_json::from_str(span_attr(&spans[0], "langfuse.observation.output").unwrap())
                .unwrap();
        assert_eq!(output["status"], "cancelled");
    }

    fn span_attr<'a>(span: &'a Value, key: &str) -> Option<&'a str> {
        span["attributes"]
            .as_array()?
            .iter()
            .find(|attr| attr["key"] == key)?["value"]["stringValue"]
            .as_str()
    }
}
