mod llm;
mod memory;
mod retrieval;
pub mod types;
mod weaviate;

use std::{
    collections::HashSet,
    sync::{Arc, LazyLock},
};

use anyhow::Result;
use futures_util::future;
use regex::Regex;
use serde::Serialize;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio::sync::{Semaphore, mpsc};

use crate::{
    config::Config,
    telemetry::{Telemetry, Trace},
};
use llm::{Llm, Meter, Usage};
use memory::Conversation;
use retrieval::Retrieval;
use tracing::Instrument;
use types::{EmailAction, Evidence, Intent, Job, ThinkingMode, jobs};

const REWRITE: &str = include_str!("../../prompts/rewrite.txt");
const DECOMPOSE: &str = include_str!("../../prompts/decompose.txt");
const GENERAL: &str = include_str!("../../prompts/general.txt");
const GENERAL_EVIDENCE: &str = include_str!("../../prompts/general_evidence.txt");
const RULE: &str = include_str!("../../prompts/rule.txt");
const GENERATE: &str = include_str!("../../prompts/generate.txt");
const ANSWER_INPUT: &str = include_str!("../../prompts/answer_input.txt");
const EMAIL: &str = include_str!("../../prompts/email.txt");
const TITLE: &str = include_str!("../../prompts/title.txt");
const TITLE_INPUT: &str = include_str!("../../prompts/title_input.txt");

#[derive(Clone)]
pub struct Agent {
    db: PgPool,
    pub telemetry: Telemetry,
    llm: Llm,
    retrieval: Retrieval,
    summary_slots: Arc<Semaphore>,
}

pub struct Query {
    pub question: String,
    pub user_id: String,
    pub session_id: String,
    pub initial: bool,
    pub thinking_mode: ThinkingMode,
}

pub struct Reply {
    pub content: String,
    pub sources: Vec<Source>,
    pub title: Option<String>,
    pub email_actions: Option<Vec<EmailAction>>,
    pub usage: Usage,
}

#[derive(Serialize)]
struct Answer {
    turn_number: i64,
    content: String,
    sources: Vec<Source>,
    sole_general: bool,
}

#[derive(Serialize)]
pub struct Source {
    name: String,
    url: String,
    content_type: &'static str,
    metadata: Value,
}

#[derive(Default)]
pub struct Events(pub Option<mpsc::Sender<AgentEvent>>);

pub struct AgentEvent {
    pub kind: &'static str,
    pub data: Value,
}

impl Events {
    pub async fn send(&self, kind: &'static str, mut data: Value) {
        if let Some(sender) = &self.0 {
            data["type"] = json!(kind);
            let _ = sender.send(AgentEvent { kind, data }).await;
        }
    }

    async fn status(&self, label: &str) {
        self.send("status", json!({"label": label})).await;
    }

    pub async fn tool(&self, kind: &'static str, tool: &str, label: &str, query: Option<&str>) {
        let payload = match query {
            Some(query) => json!({"tool": tool, "label": label, "args": {"query": query}}),
            None => json!({"tool": tool}),
        };
        self.send(kind, payload).await;
    }
}

impl Agent {
    pub fn new(config: Config, db: PgPool, telemetry: Telemetry) -> Result<Self> {
        let vector = weaviate::Weaviate::new(
            &config.weaviate_endpoint,
            &config.openai_api_key,
            config.weaviate_api_key.as_deref(),
        )?;
        Ok(Self {
            llm: Llm::new(config.model)?,
            telemetry,
            retrieval: Retrieval::new(db.clone(), vector),
            db,
            summary_slots: Arc::new(Semaphore::new(2)),
        })
    }

    pub async fn run(&self, query: Query, events: &Events, trace: Trace) -> Result<Reply> {
        trace.input(&query.question);
        let meter = Meter::new(trace.clone());
        let key = Conversation {
            user_id: query.user_id,
            session_id: query.session_id,
        };
        // Title and email detection depend only on the original question, so they run
        // alongside the main pipeline instead of after the answer.
        let metadata_timeout = std::time::Duration::from_secs(12);
        let metadata = async {
            let (title, email_actions) = tokio::join!(
                tokio::time::timeout(
                    metadata_timeout,
                    self.title(&query.question, query.initial, &meter)
                ),
                tokio::time::timeout(
                    metadata_timeout,
                    self.email_actions(&query.question, &meter)
                ),
            );
            Ok::<_, anyhow::Error>((title.unwrap_or_default(), email_actions.unwrap_or_default()))
        };
        // try_join drops the metadata work as soon as the main pipeline fails.
        let (answer, (title, email_actions)) = tokio::try_join!(
            self.respond(&query.question, query.thinking_mode, &key, &meter, events),
            metadata,
        )?;
        memory::save(
            &self.db,
            &key,
            answer.turn_number,
            &query.question,
            &answer.content,
            answer.sole_general,
        )
        .await?;
        self.schedule_summary(key, answer.turn_number);
        trace.output(&answer.content);
        Ok(Reply {
            content: answer.content,
            sources: answer.sources,
            title,
            email_actions,
            usage: meter.read(),
        })
    }

    async fn respond(
        &self,
        question: &str,
        mode: ThinkingMode,
        key: &Conversation,
        meter: &Meter,
        events: &Events,
    ) -> Result<Answer> {
        events.status("🔍 Analyzing your query...").await;
        let history = memory::load(&self.db, key).await?;
        let turn_number = history.next_turn();
        let rewritten = if turn_number == 1 {
            question.to_owned()
        } else {
            events.status("📝 Rewriting query...").await;
            let request = Llm::request(
                &history.prompt(REWRITE),
                history.messages(3),
                question,
                "medium",
                2000,
            );
            self.llm
                .text("rewrite_query", request, meter)
                .await
                .unwrap_or_else(|_| question.to_owned())
        };
        if turn_number > 1 {
            events
                .send(
                    "process",
                    json!({"node": "rewriter_node", "content": rewritten}),
                )
                .await;
        }
        events.status("🧩 Decomposing intent...").await;
        let request = Llm::request(
            &history.prompt(DECOMPOSE),
            history.messages(1),
            &rewritten,
            "medium",
            2000,
        );
        let decomposition = self
            .llm
            .structured::<types::Decomposition>("decompose_intent", request, meter)
            .await
            .ok();
        if let Some(plan) = &decomposition {
            events
                .send(
                    "process",
                    json!({
                        "node": "decompose_intent_node",
                        "content": serde_json::to_string(plan)?,
                    }),
                )
                .await;
        }
        let jobs = jobs(decomposition, &rewritten);
        let sole_general = jobs.len() == 1 && jobs[0].intent == Intent::General;
        tracing::debug!(
            branch_count = jobs.len(),
            sole_general,
            "Intent routing finished"
        );
        let (content, sources) = if sole_general {
            events.status("💬 Answering directly...").await;
            let request = Llm::request(GENERAL, Vec::new(), &jobs[0].query, "low", 1024);
            (
                self.llm
                    .answer(request, meter, events, "general_node")
                    .await?,
                Vec::new(),
            )
        } else {
            // Every branch runs at once; generation waits for all of them. join_all keeps
            // the job order, so a slow branch never delays another branch's start.
            let results = future::join_all(jobs.into_iter().map(|job| async move {
                let evidence = self.branch(&job, mode, meter, events).await;
                (job, evidence)
            }))
            .await;
            let mut branches: Vec<_> = results.iter().collect();
            branches.sort_by_key(|(job, _)| match job.intent {
                Intent::RuleBased | Intent::General => 0,
                Intent::ProductRetrieve => 1,
                Intent::WebSearch => 2,
            });
            let context = branches
                .into_iter()
                .map(|(job, evidence)| evidence_block(job, evidence))
                .collect::<Vec<_>>()
                .join("\n\n");
            let input = fill(
                ANSWER_INPUT,
                &[("question", question), ("context", &context)],
            );
            events.status("✍️ Generating answer...").await;
            let request = Llm::request(
                &history.prompt(GENERATE),
                history.messages(1),
                &input,
                "medium",
                3000,
            );
            let answer = self
                .llm
                .answer(request, meter, events, "generate_response_node")
                .await?;
            (answer, sources(results))
        };
        Ok(Answer {
            turn_number,
            content,
            sources,
            sole_general,
        })
    }

    async fn branch(
        &self,
        job: &Job,
        mode: ThinkingMode,
        meter: &Meter,
        events: &Events,
    ) -> Evidence {
        match job.intent {
            Intent::ProductRetrieve => {
                events.status("🛍️ Running product search...").await;
                self.retrieval
                    .product(&job.query, mode, &self.llm, meter, events)
                    .await
            }
            Intent::WebSearch => {
                events.status("🌐 Searching the web...").await;
                self.retrieval
                    .web(&job.query, &self.llm, meter, events)
                    .await
            }
            Intent::RuleBased | Intent::General => {
                let (prompt, limit, status) = if job.intent == Intent::RuleBased {
                    (RULE, 700, "📏 Checking rule-based answers...")
                } else {
                    (GENERAL_EVIDENCE, 300, "💬 Answering directly...")
                };
                events.status(status).await;
                let request = Llm::request(prompt, Vec::new(), &job.query, "low", limit);
                match self.llm.text(job.intent.name(), request, meter).await {
                    Ok(text) => Evidence {
                        valid: true,
                        text,
                        ..Default::default()
                    },
                    Err(_) => Evidence {
                        reason: "branch unavailable".into(),
                        ..Default::default()
                    },
                }
            }
        }
    }

    async fn title(&self, question: &str, initial: bool, meter: &Meter) -> Option<String> {
        if !initial {
            return None;
        }
        let input = fill(TITLE_INPUT, &[("question", question)]);
        let request = Llm::request(TITLE, Vec::new(), &input, "low", 500);
        let title = self
            .llm
            .text("conversation_title", request, meter)
            .await
            .unwrap_or_else(|_| {
                question
                    .split_whitespace()
                    .take(5)
                    .collect::<Vec<_>>()
                    .join(" ")
            });
        let title = title.trim().replace(['"', '\''], "");
        Some(if title.chars().count() > 50 {
            format!("{}...", title.chars().take(47).collect::<String>())
        } else {
            title
        })
    }

    async fn email_actions(&self, question: &str, meter: &Meter) -> Option<Vec<EmailAction>> {
        static EMAIL_PATTERN: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"(?i)\b[^\s@]+@[^\s@]+\.[^\s@]{2,}\b").unwrap());
        if !EMAIL_PATTERN.is_match(question) {
            return None;
        }
        let request = Llm::request(EMAIL, Vec::new(), question, "low", 1000);
        self.llm
            .structured::<EmailAction>("email_action", request, meter)
            .await
            .ok()
            .map(|action| vec![action])
    }

    fn schedule_summary(&self, key: Conversation, turn: i64) {
        if turn < 5 {
            return;
        }
        let service = self.clone();
        tokio::spawn(async move {
            if let Ok(_permit) = service.summary_slots.try_acquire() {
                let mut trace = service.telemetry.turn("conversation_summary");
                let result = tokio::time::timeout(
                    std::time::Duration::from_secs(45),
                    memory::summarize(&service.db, &service.llm, &key, turn, trace.trace.clone()),
                )
                .instrument(trace.span.clone())
                .await;
                trace.outcome(match result {
                    Ok(Ok(true)) => "success",
                    Ok(Ok(false)) => "skipped",
                    Ok(Err(_)) => "error",
                    Err(_) => "timeout",
                });
            } else {
                tracing::debug!("Background summary deferred");
            }
        });
    }
}

fn evidence_block(job: &Job, evidence: &Evidence) -> String {
    let label = if evidence.valid {
        match job.intent {
            Intent::RuleBased => "rule_based | VERBATIM — reproduce exactly".into(),
            Intent::ProductRetrieve => "product_retrieve:valid | EVIDENCE — synthesize".into(),
            Intent::WebSearch => {
                "web_search:valid | EVIDENCE — synthesize, facts include their own source URLs"
                    .into()
            }
            Intent::General => "general | EVIDENCE — synthesize".into(),
        }
    } else {
        match job.intent {
            Intent::ProductRetrieve if !evidence.text.is_empty() => format!(
                "product_retrieve:unavailable ({}) | EVIDENCE — synthesize, partial content below, bridge honestly or decline",
                evidence.reason,
            ),
            _ => format!(
                "{}:unavailable ({}) | EVIDENCE — synthesize",
                job.intent.name(),
                evidence.reason
            ),
        }
    };
    format!("[{label}]\nQ: {}\n{}", job.query, evidence.text)
}

fn sources(results: Vec<(Job, Evidence)>) -> Vec<Source> {
    let mut seen = HashSet::new();
    results
        .into_iter()
        .flat_map(|(job, evidence)| {
            evidence.urls.into_iter().filter_map(move |raw_url| {
                let url = url::Url::parse(&raw_url).ok()?;
                let name = url.host_str()?.to_owned();
                if !matches!(url.scheme(), "http" | "https") {
                    return None;
                }
                Some(Source {
                    name,
                    url: url.into(),
                    content_type: if job.intent == Intent::WebSearch {
                        "web"
                    } else {
                        "product"
                    },
                    metadata: json!({"intent": job.intent, "sub_query_id": job.id}),
                })
            })
        })
        .filter(|source| seen.insert(source.url.clone()))
        .collect()
}

fn fill(template: &str, values: &[(&str, &str)]) -> String {
    static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\{([a-z_]+)\}").unwrap());
    PLACEHOLDER
        .replace_all(template, |captures: &regex::Captures<'_>| {
            values
                .iter()
                .find(|(key, _)| *key == &captures[1])
                .map_or_else(|| captures[0].to_owned(), |(_, value)| (*value).to_owned())
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_only_substitutes_prompt_placeholders() {
        assert_eq!(
            fill(
                "Q: {question} E: {context}",
                &[("question", "{context}"), ("context", "evidence")]
            ),
            "Q: {context} E: evidence",
        );
    }
}
