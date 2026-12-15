use anyhow::{Result, ensure};
use rig_core::message::Message;
use schemars::JsonSchema;
use serde::Deserialize;
use sqlx::{PgPool, types::Json};

use super::llm::{Llm, Meter};

const PROMPT: &str = include_str!("../../prompts/summary.txt");
const INPUT: &str = include_str!("../../prompts/summary_input.txt");
const RECENT_TURNS: i64 = 3;

#[derive(Clone)]
pub struct Conversation {
    pub user_id: String,
    pub session_id: String,
}

#[derive(sqlx::FromRow)]
struct Turn {
    turn_number: i64,
    question: String,
    answer: String,
    general_only: bool,
}

#[derive(sqlx::FromRow)]
struct Summary {
    last_turn: i64,
    summary: String,
    topics: Json<Vec<String>>,
}

#[derive(Deserialize, JsonSchema)]
struct SummaryOutput {
    /// Cumulative summary, 180–260 words.
    summary: String,
    /// One to five topic keywords.
    topics: Vec<String>,
}

pub struct History {
    turns: Vec<Turn>,
    summary: String,
}

impl History {
    pub fn next_turn(&self) -> i64 {
        self.turns.last().map_or(1, |turn| turn.turn_number + 1)
    }

    pub fn messages(&self, turns: usize) -> Vec<Message> {
        self.turns[self.turns.len().saturating_sub(turns)..]
            .iter()
            .flat_map(|turn| {
                [
                    Message::user(&turn.question),
                    Message::assistant(&turn.answer),
                ]
            })
            .collect()
    }

    pub fn prompt(&self, system: &str) -> String {
        if self.summary.trim().is_empty() {
            return system.to_owned();
        }
        format!(
            "{system}\n\n<conversation_summary>\n{}\n</conversation_summary>",
            self.summary
        )
    }
}

pub async fn load(db: &PgPool, key: &Conversation) -> Result<History> {
    // The recent turns and the summary are independent, so fetch them concurrently.
    let (turns, summary) = tokio::join!(
        sqlx::query_as::<_, Turn>(
            "SELECT turn_number, question, answer, general_only FROM public_agent.turns
             WHERE user_id = $1 AND session_id = $2 ORDER BY turn_number DESC LIMIT $3",
        )
        .bind(&key.user_id)
        .bind(&key.session_id)
        .bind(RECENT_TURNS)
        .fetch_all(db),
        summary(db, key),
    );
    let mut turns = turns?;
    turns.reverse();
    let summary = summary.unwrap_or_else(|error| {
        tracing::warn!(%error, "Could not load conversation summary");
        None
    });
    Ok(History {
        turns,
        summary: summary.map_or_else(String::new, |summary| summary.summary),
    })
}

pub async fn save(
    db: &PgPool,
    key: &Conversation,
    turn_number: i64,
    question: &str,
    answer: &str,
    general_only: bool,
) -> Result<()> {
    let inserted = sqlx::query(
        "INSERT INTO public_agent.turns (user_id, session_id, turn_number, question, answer, general_only)
         VALUES ($1, $2, $3, $4, $5, $6)
         ON CONFLICT (user_id, session_id, turn_number) DO NOTHING",
    ).bind(&key.user_id).bind(&key.session_id).bind(turn_number)
        .bind(question).bind(answer).bind(general_only).execute(db).await?;
    ensure!(
        inserted.rows_affected() == 1,
        "Another request committed this conversation turn"
    );
    Ok(())
}

pub async fn summarize(
    db: &PgPool,
    llm: &Llm,
    key: &Conversation,
    latest_turn: i64,
    trace: crate::telemetry::Trace,
) -> Result<bool> {
    if trace.captures_content() {
        trace.input_json(serde_json::json!({"latest_turn": latest_turn}));
    }
    let previous = summary(db, key).await?;
    let last_turn = previous.as_ref().map_or(0, |summary| summary.last_turn);
    let cutoff = latest_turn - RECENT_TURNS;
    let threshold = if previous.is_some() { 3 } else { 2 };
    if cutoff - last_turn < threshold {
        return Ok(false);
    }
    let turns: Vec<Turn> = sqlx::query_as(
        "SELECT turn_number, question, answer, general_only FROM public_agent.turns
         WHERE user_id = $1 AND session_id = $2 AND turn_number > $3 AND turn_number <= $4
         ORDER BY turn_number LIMIT 12",
    )
    .bind(&key.user_id)
    .bind(&key.session_id)
    .bind(last_turn)
    .bind(cutoff)
    .fetch_all(db)
    .await?;
    let Some(boundary) = turns.last().map(|turn| turn.turn_number) else {
        return Ok(false);
    };
    let (previous_text, previous_topics) = previous.map_or_else(
        || (String::new(), Vec::new()),
        |summary| (summary.summary, summary.topics.0),
    );
    let transcript = transcript(&turns);
    if trace.captures_content() {
        trace.input_json(serde_json::json!({
            "previous_summary": previous_text,
            "transcript": transcript,
            "through_turn": boundary,
        }));
    }
    let updated = if transcript.is_empty() {
        SummaryOutput {
            summary: previous_text,
            topics: previous_topics,
        }
    } else {
        let previous_text = if previous_text.is_empty() {
            "(no previous summary)"
        } else {
            &previous_text
        };
        let prompt = super::fill(
            INPUT,
            &[("prev_summary", previous_text), ("transcript", &transcript)],
        );
        let request = Llm::request(PROMPT, Vec::new(), &prompt, "low", 500);
        let mut updated: SummaryOutput = llm
            .structured(
                "summarize_conversation",
                request,
                &Meter::new(trace.clone()),
            )
            .await?;
        ensure!(
            !updated.summary.trim().is_empty(),
            "Model returned empty conversation summary"
        );
        if updated.topics.is_empty() {
            updated.topics = previous_topics;
        }
        updated.topics.truncate(5);
        updated
    };
    let write = sqlx::query(
        "INSERT INTO public_agent.summaries AS current_summary (user_id, session_id, last_turn, summary, topics)
         SELECT $1, $2, $3, $4, $5 WHERE $6::bigint = 0 OR EXISTS (
             SELECT 1 FROM public_agent.summaries WHERE user_id = $1 AND session_id = $2 AND last_turn = $6
         )
         ON CONFLICT (user_id, session_id) DO UPDATE
         SET last_turn = EXCLUDED.last_turn, summary = EXCLUDED.summary,
             topics = EXCLUDED.topics, updated_at = now()
         WHERE current_summary.last_turn = $6",
    ).bind(&key.user_id).bind(&key.session_id).bind(boundary)
        .bind(&updated.summary).bind(Json(&updated.topics)).bind(last_turn)
        .execute(db).await?;
    if trace.captures_content() {
        trace.output_json(serde_json::json!({
            "summary": updated.summary,
            "topics": updated.topics,
            "through_turn": boundary,
            "stored": write.rows_affected() > 0,
        }));
    }
    Ok(true)
}

async fn summary(db: &PgPool, key: &Conversation) -> Result<Option<Summary>> {
    Ok(sqlx::query_as(
        "SELECT last_turn, summary, topics FROM public_agent.summaries WHERE user_id = $1 AND session_id = $2",
    ).bind(&key.user_id).bind(&key.session_id).fetch_optional(db).await?)
}

fn transcript(turns: &[Turn]) -> String {
    turns
        .iter()
        .filter(|turn| !turn.general_only)
        .map(|turn| {
            format!(
                "User: {}\n\nAssistant: {}",
                truncate(&turn.question, 1000),
                truncate(&turn.answer, 2000),
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn truncate(text: &str, limit: usize) -> String {
    let text = text.trim();
    if let Some((end, _)) = text.char_indices().nth(limit) {
        return format!("{}…", text[..end].trim_end());
    }
    text.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_transcript_excludes_general_turns() {
        let turns = [
            Turn {
                turn_number: 1,
                question: "Hi".into(),
                answer: "Hello".into(),
                general_only: true,
            },
            Turn {
                turn_number: 2,
                question: "波長は？".into(),
                answer: "1040 nm".into(),
                general_only: false,
            },
        ];
        assert_eq!(transcript(&turns), "User: 波長は？\n\nAssistant: 1040 nm");
        assert_eq!(truncate("波長は？", 2), "波長…");
    }
}
