use std::collections::HashSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Intent {
    WebSearch,
    RuleBased,
    ProductRetrieve,
    General,
}

impl Intent {
    pub fn name(self) -> &'static str {
        match self {
            Self::WebSearch => "web_search",
            Self::RuleBased => "rule_based",
            Self::ProductRetrieve => "product_retrieve",
            Self::General => "general",
        }
    }
}

#[derive(Deserialize, JsonSchema, Serialize)]
pub struct Decomposition {
    pub sub_queries: Vec<SubQuery>,
}

#[derive(Deserialize, JsonSchema, Serialize)]
pub struct SubQuery {
    /// Short stable ID, e.g. sq0 or sq1.
    pub id: String,
    /// Atomic sub-question extracted from the user's message.
    pub text: String,
    pub intents: Vec<Intent>,
}

pub struct Job {
    pub id: String,
    pub query: String,
    pub intent: Intent,
}

pub fn jobs(decomposition: Option<Decomposition>, query: &str) -> Vec<Job> {
    let mut sub_queries = decomposition.map_or_else(Vec::new, |result| result.sub_queries);
    sub_queries.retain(|sq| !sq.text.trim().is_empty() && !sq.intents.is_empty());
    // Fold any overflow into the fourth branch group so each clause still reaches synthesis.
    if sub_queries.len() > 4 {
        let overflow = sub_queries.split_off(4);
        for sq in overflow {
            sub_queries[3].text.push_str("\n");
            sub_queries[3].text.push_str(&sq.text);
            sub_queries[3].intents.extend(sq.intents);
        }
    }
    let mut jobs = Vec::new();
    let mut ids = HashSet::new();
    for (index, sq) in sub_queries.into_iter().enumerate() {
        let mut id = sq.id;
        if id.trim().is_empty() || ids.contains(&id) {
            id = format!("sq{index}");
            while ids.contains(&id) {
                id.push('_');
            }
        }
        ids.insert(id.clone());
        let unique: HashSet<_> = sq.intents.iter().copied().collect();
        let mut seen = HashSet::new();
        for intent in sq.intents {
            if seen.insert(intent) && (intent != Intent::General || unique.len() == 1) {
                jobs.push(Job {
                    id: id.clone(),
                    query: sq.text.clone(),
                    intent,
                });
            }
        }
    }
    if jobs.is_empty() {
        jobs.push(Job {
            id: "sq0".into(),
            query: query.into(),
            intent: Intent::General,
        });
    }
    jobs
}

#[derive(Deserialize, JsonSchema)]
pub struct Validation {
    pub valid: bool,
    pub reason: String,
}

#[derive(Deserialize, JsonSchema, Serialize)]
pub struct EmailAction {
    pub emails: Vec<String>,
    pub context: String,
}

#[derive(Clone, Copy)]
pub enum ThinkingMode {
    Low,
    Mid,
    High,
}

impl ThinkingMode {
    pub fn search_settings(self) -> (u32, f32) {
        match self {
            Self::Low => (4, 0.65),
            Self::Mid => (6, 0.75),
            Self::High => (6, 0.80),
        }
    }
}

#[derive(Default)]
pub struct Evidence {
    pub text: String,
    pub urls: Vec<String>,
    pub valid: bool,
    pub reason: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_duplicate_ids_and_intents() {
        let raw = serde_json::from_value(serde_json::json!({
            "sub_queries": [
                {"id": "sq0", "text": "Which product?", "intents": ["product_retrieve","general","product_retrieve"]},
                {"id": "sq0", "text": "How much?", "intents": ["rule_based"]}
            ]
        })).unwrap();
        let jobs = jobs(Some(raw), "query");
        assert_eq!(jobs.len(), 2);
        assert_ne!(jobs[0].id, jobs[1].id);
        assert_eq!(jobs[0].intent, Intent::ProductRetrieve);
        assert_eq!(jobs[1].intent, Intent::RuleBased);
    }
}
