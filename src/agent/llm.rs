use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow, bail};
use futures_util::StreamExt;
use rig_core::{
    completion::{CompletionRequest, CompletionResponse, FinishReason},
    error::ProviderError,
    message::{Message, ToolChoice, UserContent},
    providers::openai::OpenAI,
    streaming::{Item, StreamEvent},
};
use schemars::{JsonSchema, Schema};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use url::Url;

use super::{Events, types::Evidence};
use crate::telemetry::{Observation, Trace};

#[derive(Clone)]
pub struct Llm {
    client: OpenAI,
    model: String,
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct Usage {
    estimated_cost: f64,
    unpriced_calls: u64,
    total_input_tokens: u64,
    total_output_tokens: u64,
    total_latency_sec: f64,
}

pub struct Meter {
    usage: Arc<Mutex<Usage>>,
    pub trace: Trace,
}

impl Meter {
    pub fn new(trace: Trace) -> Self {
        Self {
            usage: Arc::default(),
            trace,
        }
    }

    pub fn for_observation(&self, observation: &Observation) -> Self {
        Self {
            usage: self.usage.clone(),
            trace: observation.child_trace(),
        }
    }

    pub fn read(&self) -> Usage {
        *self.usage.lock().expect("usage meter")
    }

    pub fn record(&self, response: Option<&CompletionResponse>, elapsed: Duration) {
        let mut usage = self.usage.lock().expect("usage meter");
        usage.total_latency_sec += elapsed.as_secs_f64();
        if let Some(response) = response {
            usage.total_input_tokens += response.usage.input_tokens.unwrap_or_default();
            usage.total_output_tokens += response.usage.output_tokens.unwrap_or_default();
            if let Some(cost) = response.usage.cost {
                usage.estimated_cost += cost.total;
                return;
            }
        }
        usage.unpriced_calls += 1;
    }
}

impl Llm {
    pub fn new(model: String) -> Result<Self> {
        Ok(Self {
            client: OpenAI::from_env()?,
            model,
        })
    }

    pub fn request(
        system: &str,
        history: Vec<Message>,
        user: &str,
        effort: &str,
        max_tokens: u64,
    ) -> CompletionRequest {
        let mut request = CompletionRequest::new(user).max_tokens(max_tokens);
        request.chat_history = std::iter::once(Message::system(system))
            .chain(history)
            .chain(std::iter::once(Message::user(user)))
            .map(Into::into)
            .collect();
        request.additional_params(json!({"reasoning": {"effort": effort}, "store": false}))
    }

    async fn complete(
        &self,
        operation: &'static str,
        request: CompletionRequest,
        meter: &Meter,
    ) -> Result<CompletionResponse> {
        let model = self.client.responses(self.model.as_str());
        for remaining in (0..=2).rev() {
            let start = Instant::now();
            let observation = generation_observation(meter, operation, &request);
            let result = model.call(request.clone()).await;
            let elapsed = start.elapsed();
            meter.record(result.as_ref().ok(), elapsed);
            self.observe(observation, &request, result.as_ref(), "", elapsed);
            match result {
                Ok(response) => {
                    completed(&response)?;
                    return Ok(response);
                }
                Err(error) if remaining > 0 && error.is_retryable() => {
                    tracing::debug!(attempt = 3 - remaining, "Retrying model request");
                    tokio::time::sleep(Duration::from_millis(150 * (3 - remaining))).await;
                }
                Err(error) => return Err(error.into()),
            }
        }
        unreachable!("model calls exhausted")
    }

    pub async fn text(
        &self,
        operation: &'static str,
        request: CompletionRequest,
        meter: &Meter,
    ) -> Result<String> {
        let response = self.complete(operation, request, meter).await?;
        let content = response.text();
        if content.trim().is_empty() {
            bail!("Model returned empty text");
        }
        Ok(content)
    }

    pub async fn structured<T: JsonSchema + DeserializeOwned>(
        &self,
        operation: &'static str,
        request: CompletionRequest,
        meter: &Meter,
    ) -> Result<T> {
        let schema = strict_schema::<T>()?;
        let text = self
            .text(operation, request.output_schema(schema), meter)
            .await?;
        Ok(serde_json::from_str(&text)?)
    }

    pub async fn search(
        &self,
        operation: &'static str,
        prompt: &str,
        query: &str,
        meter: &Meter,
    ) -> Result<Evidence> {
        let request = Self::request(prompt, Vec::new(), query, "medium", 1350)
            .additional_params(json!({
                "reasoning": {"effort": "medium"},
                "store": false,
                "tools": [{"type": "web_search", "filters": {"allowed_domains": ["sevensix.co.jp"]}}],
                "include": ["web_search_call.action.sources"]
            }))
            .tool_choice(ToolChoice::Required);
        let tool = meter
            .trace
            .observation("web_search", "tool")
            .input_json(json!({
                "query": query,
                "allowed_domains": ["sevensix.co.jp"],
            }));
        let tool_meter = meter.for_observation(&tool);
        let result = self
            .complete(operation, request, &tool_meter)
            .await
            .and_then(|response| web_evidence(&response));
        let outcome = if result.is_ok() { "success" } else { "error" };
        let tool = match &result {
            Ok(evidence) if tool.captures_content() => tool.output_json(json!({
                "text": evidence.text,
                "sources": evidence.urls,
            })),
            _ => tool,
        };
        tool.finish(outcome, Vec::new());
        result
    }

    pub async fn answer(
        &self,
        request: CompletionRequest,
        meter: &Meter,
        events: &Events,
        node: &'static str,
    ) -> Result<String> {
        let model = self.client.responses(self.model.as_str());
        let mut delivered = String::new();
        let mut emitted = false;
        let mut remaining = 2;
        let response = loop {
            let start = Instant::now();
            let observation = generation_observation(meter, node, &request);
            let result = async {
                let mut stream = model.stream(request.clone())?;
                while let Some(event) = stream.next().await {
                    match event? {
                        Item::Event(StreamEvent::Text { text, .. }) if !text.is_empty() => {
                            if delivered.is_empty() && events.0.is_some() {
                                meter.trace.first_token();
                            }
                            delivered.push_str(&text);
                            emitted = true;
                            events.send("token", json!({"content": text})).await;
                        }
                        Item::Event(StreamEvent::Reasoning { text, .. }) if !text.is_empty() => {
                            emitted = true;
                            events
                                .send("reasoning", json!({"node": node, "content": text}))
                                .await;
                        }
                        _ => {}
                    }
                }
                stream.finish().await
            }
            .await;
            let elapsed = start.elapsed();
            meter.record(result.as_ref().ok(), elapsed);
            self.observe(observation, &request, result.as_ref(), &delivered, elapsed);
            match result {
                Ok(response) => break response,
                Err(error) if !emitted && remaining > 0 && error.is_retryable() => {
                    remaining -= 1;
                    tracing::debug!(attempt = 2 - remaining, "Retrying model stream");
                    tokio::time::sleep(Duration::from_millis(150 * (2 - remaining))).await;
                }
                Err(error) => return Err(error.into()),
            }
        };
        completed(&response)?;
        let text = response.text();
        if text.trim().is_empty() {
            bail!("Model returned empty answer");
        }
        if let Some(tail) = text.strip_prefix(&delivered) {
            if !tail.is_empty() {
                if delivered.is_empty() && events.0.is_some() {
                    meter.trace.first_token();
                }
                events.send("token", json!({"content": tail})).await;
            }
        } else {
            bail!("Streamed text differs from the completed answer");
        }
        Ok(text)
    }

    fn observe(
        &self,
        mut observation: Observation,
        request: &CompletionRequest,
        result: Result<&CompletionResponse, &ProviderError>,
        partial: &str,
        elapsed: Duration,
    ) {
        let response = result.ok();
        let success = response
            .is_some_and(|reply| completed(reply).is_ok() && !reply.text().trim().is_empty());
        let (input, output) = response.map_or((0, 0), |reply| {
            (
                reply.usage.input_tokens.unwrap_or_default(),
                reply.usage.output_tokens.unwrap_or_default(),
            )
        });
        let model_name = response
            .and_then(CompletionResponse::model)
            .unwrap_or(&self.model);
        let mut attrs = vec![("gen_ai.request.model", model_name.to_owned())];
        if observation.captures_content() {
            observation = observation.output_json(generation_output(result, partial));
            attrs.push((
                "langfuse.observation.model.parameters",
                request_parameters(request).to_string(),
            ));
        }
        if let Some(response) = response {
            let mut usage = serde_json::Map::new();
            if let Some(input) = response.usage.input_tokens {
                usage.insert("input".into(), json!(input));
            }
            if let Some(output) = response.usage.output_tokens {
                usage.insert("output".into(), json!(output));
            }
            if !usage.is_empty() {
                attrs.push((
                    "langfuse.observation.usage_details",
                    Value::Object(usage).to_string(),
                ));
            }
            if let Some(cost) = response.usage.cost {
                attrs.push((
                    "langfuse.observation.cost_details",
                    json!({"total": cost.total}).to_string(),
                ));
            }
        }
        observation.finish(if success { "success" } else { "error" }, attrs);
        tracing::debug!(
            model = self.model,
            success,
            input_tokens = input,
            output_tokens = output,
            elapsed_ms = elapsed.as_secs_f64() * 1000.0,
            "Model attempt finished"
        );
    }
}

fn generation_observation(
    meter: &Meter,
    operation: &'static str,
    request: &CompletionRequest,
) -> Observation {
    let observation = meter.trace.observation(operation, "generation");
    if observation.captures_content() {
        return observation.input_json(prompt_messages(request));
    }
    observation
}

fn prompt_messages(request: &CompletionRequest) -> Value {
    Value::Array(
        request
            .chat_history
            .iter()
            .map(|message| match message.as_ref() {
                Message::System { content } => json!({"role": "system", "content": content}),
                Message::User { content } => {
                    let text = content
                        .iter()
                        .filter_map(UserContent::as_text)
                        .collect::<Vec<_>>()
                        .join("\n");
                    json!({"role": "user", "content": text})
                }
                Message::Assistant(message) => {
                    json!({"role": "assistant", "content": message.text()})
                }
            })
            .collect(),
    )
}

fn request_parameters(request: &CompletionRequest) -> Value {
    json!({
        "max_output_tokens": request.max_tokens,
        "temperature": request.temperature,
        "provider_options": request.additional_params,
        "tool_choice": request.tool_choice,
        "output_schema": request.output_schema,
    })
}

fn generation_output(result: Result<&CompletionResponse, &ProviderError>, partial: &str) -> Value {
    match result {
        Ok(response) => {
            let text = response.text();
            let status = if completed(response).is_err() {
                "incomplete"
            } else if text.trim().is_empty() {
                "empty"
            } else {
                "completed"
            };
            let mut output = json!({"role": "assistant", "content": text, "status": status});
            if let Some(reason) = response.finish_reason() {
                output["finish_reason"] = json!(format!("{reason:?}"));
            }
            output
        }
        Err(error) => json!({
            "role": "assistant",
            "content": partial,
            "status": "error",
            "error_kind": format!("{:?}", error.kind()),
        }),
    }
}

fn web_evidence(response: &CompletionResponse) -> Result<Evidence> {
    let output = response.raw["output"]
        .as_array()
        .ok_or_else(|| anyhow!("Missing search response output"))?;
    if !output
        .iter()
        .any(|item| item["type"] == "web_search_call" && item["status"] == "completed")
    {
        bail!("Hosted search did not complete");
    }
    let mut urls = Vec::new();
    for item in output {
        if let Some(sources) = item["action"]["sources"].as_array() {
            for source in sources {
                add_url(&mut urls, &source["url"]);
            }
        }
        if let Some(parts) = item["content"].as_array() {
            for part in parts {
                if let Some(annotations) = part["annotations"].as_array() {
                    for annotation in annotations {
                        add_url(&mut urls, &annotation["url"]);
                    }
                }
            }
        }
    }
    Ok(Evidence {
        text: response.text(),
        urls,
        ..Default::default()
    })
}

fn completed(response: &CompletionResponse) -> Result<()> {
    if response.error.is_some() || !matches!(response.finish_reason(), Some(FinishReason::Stop)) {
        bail!("Model did not complete its answer");
    }
    Ok(())
}

fn strict_schema<T: JsonSchema>() -> Result<Schema> {
    let mut schema = serde_json::to_value(schemars::schema_for!(T))?;
    strict_objects(&mut schema);
    Ok(serde_json::from_value(schema)?)
}

fn strict_objects(value: &mut Value) {
    match value {
        Value::Object(object) => {
            object.remove("$schema");
            if let Some(properties) = object.get("properties").and_then(Value::as_object) {
                let required: Vec<_> = properties.keys().cloned().collect();
                object.insert("required".into(), json!(required));
                object.insert("additionalProperties".into(), Value::Bool(false));
            }
            for entry in object.values_mut() {
                strict_objects(entry);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(strict_objects),
        _ => {}
    }
}

fn add_url(urls: &mut Vec<String>, value: &Value) {
    if let Some(url) = value.as_str().and_then(site_url) {
        if !urls.contains(&url) {
            urls.push(url);
        }
    }
}

pub fn site_url(raw: &str) -> Option<String> {
    let mut url = Url::parse(raw).ok()?;
    let host = url.host_str()?;
    if !matches!(url.scheme(), "http" | "https")
        || !(host == "sevensix.co.jp" || host.ends_with(".sevensix.co.jp"))
    {
        return None;
    }
    url.set_query(None);
    url.set_fragment(None);
    Some(url.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_the_rendered_system_history_and_full_final_prompt() {
        let prompt = format!("Question with context: {}", "光".repeat(9_000));
        let request = Llm::request(
            "Rendered system instructions",
            vec![
                Message::user("Earlier question"),
                Message::assistant("Earlier answer"),
            ],
            &prompt,
            "medium",
            3000,
        );
        assert_eq!(
            prompt_messages(&request),
            json!([
                {"role": "system", "content": "Rendered system instructions"},
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
                {"role": "user", "content": prompt},
            ])
        );
        assert_eq!(request_parameters(&request)["max_output_tokens"], 3000);
        assert_eq!(
            request_parameters(&request)["provider_options"]["reasoning"]["effort"],
            "medium"
        );
    }

    #[test]
    fn exports_partial_model_output_on_transport_failure() {
        let result = generation_output(Err(&ProviderError::Truncated), "partial reply");
        assert_eq!(result["status"], "error");
        assert_eq!(result["role"], "assistant");
        assert_eq!(result["content"], "partial reply");
    }

    #[test]
    fn search_sources_use_the_company_domain() {
        assert!(site_url("https://sevensix.co.jp.example.com/page").is_none());
        assert!(site_url("https://other.example/?site=sevensix.co.jp").is_none());
        assert_eq!(
            site_url("https://www.sevensix.co.jp/page?utm_source=search").as_deref(),
            Some("https://www.sevensix.co.jp/page"),
        );
    }
}
