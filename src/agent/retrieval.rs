use anyhow::{Result, ensure};
use regex::Regex;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sqlx::{PgPool, Postgres, QueryBuilder};
use std::sync::LazyLock;

use super::{
    Events,
    llm::{Llm, Meter, site_url},
    types::{Evidence, ThinkingMode, Validation},
    weaviate::Weaviate,
};

const SQL: &str = include_str!("../../prompts/sql.txt");
const WEB: &str = include_str!("../../prompts/web.txt");
const WEB_PRODUCT: &str = include_str!("../../prompts/web_product.txt");
const VALIDATE_PRODUCT: &str = include_str!("../../prompts/validate_product.txt");
const VALIDATE_WEB: &str = include_str!("../../prompts/validate_web.txt");

#[derive(Clone)]
pub struct Retrieval {
    db: PgPool,
    vector: Weaviate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Tier {
    Full,
    Broadened,
    Web,
}

fn tier(attempt: usize, transient: bool) -> Tier {
    match (attempt, transient) {
        (0, _) | (_, true) => Tier::Full,
        (1, _) => Tier::Broadened,
        _ => Tier::Web,
    }
}

impl Retrieval {
    pub fn new(db: PgPool, vector: Weaviate) -> Self {
        Self { db, vector }
    }

    pub async fn product(
        &self,
        query: &str,
        mode: ThinkingMode,
        llm: &Llm,
        meter: &Meter,
        events: &Events,
    ) -> Evidence {
        let mut evidence = Evidence::default();
        let mut transient = false;
        let (limit, alpha) = mode.search_settings();

        for attempt in 0..3 {
            events
                .tool(
                    "tool_start",
                    "retrieve_product_op",
                    "Retrieving product information",
                    Some(query),
                )
                .await;
            let selected = tier(attempt, transient);
            let tier_name = match selected {
                Tier::Full => "full",
                Tier::Broadened => "broadened",
                Tier::Web => "web",
            };
            let observation = meter
                .trace
                .observation("retrieve_product_op", "tool")
                .input_json(json!({
                    "query": query,
                    "attempt": attempt + 1,
                    "tier": tier_name,
                }));
            let attempt_meter = meter.for_observation(&observation);
            let meter = &attempt_meter;
            let (result, master) = match selected {
                Tier::Full => tokio::join!(
                    self.vector(query, limit, alpha, 0.85, meter),
                    self.master(query, llm, meter),
                ),
                Tier::Broadened => (
                    self.vector(query, limit * 2, (alpha - 0.25).max(0.2), 0.90, meter)
                        .await,
                    Evidence::default(),
                ),
                Tier::Web => (
                    llm.search("product_web_search", WEB_PRODUCT, query, meter)
                        .await
                        .map(compact_web_product),
                    Evidence::default(),
                ),
            };
            events
                .tool(
                    "tool_end",
                    "retrieve_product_op",
                    "Finished product retrieval",
                    None,
                )
                .await;
            transient = result.is_err() && master.text.is_empty();
            evidence = result.unwrap_or_default();
            if !master.text.is_empty() {
                evidence.text = if evidence.text.is_empty() {
                    master.text
                } else {
                    format!(
                        "{}\n\nVector DB Search Results:\n{}",
                        master.text, evidence.text
                    )
                };
                evidence.urls.extend(master.urls);
            }
            let validation = validate(
                llm,
                meter,
                "validate_product",
                VALIDATE_PRODUCT,
                query,
                "Retrieved data",
                &evidence.text,
                if transient {
                    "retrieval error"
                } else {
                    "no matching product returned"
                },
            )
            .await;
            evidence.valid = validation.valid;
            evidence.reason = validation.reason;
            let observation = with_evidence(observation, &evidence);
            observation.finish(
                if transient {
                    "error"
                } else if evidence.valid {
                    "success"
                } else {
                    "miss"
                },
                vec![
                    (
                        "langfuse.observation.metadata.attempt",
                        (attempt + 1).to_string(),
                    ),
                    ("langfuse.observation.metadata.tier", tier_name.into()),
                    (
                        "langfuse.observation.metadata.source_count",
                        evidence.urls.len().to_string(),
                    ),
                ],
            );
            if evidence.valid {
                break;
            }
        }
        evidence
    }

    pub async fn web(&self, query: &str, llm: &Llm, meter: &Meter, events: &Events) -> Evidence {
        let mut evidence = Evidence::default();
        for attempt in 1..=2 {
            let observation = meter
                .trace
                .observation("company_web_lookup", "retriever")
                .input_json(json!({
                    "query": query,
                    "attempt": attempt,
                }));
            let attempt_meter = meter.for_observation(&observation);
            let meter = &attempt_meter;
            events
                .tool(
                    "tool_start",
                    "web_search",
                    "Searching sevensix.co.jp",
                    Some(query),
                )
                .await;
            let result = llm.search("company_web_search", WEB, query, meter).await;
            let failed = result.is_err();
            evidence = result.unwrap_or_default();
            events
                .tool("tool_end", "web_search", "Finished web search", None)
                .await;
            let validation = validate(
                llm,
                meter,
                "validate_web_search",
                VALIDATE_WEB,
                query,
                "Search result",
                &evidence.text,
                "no web search result returned",
            )
            .await;
            evidence.valid = validation.valid;
            evidence.reason = validation.reason;
            let observation = with_evidence(observation, &evidence);
            observation.finish(
                if failed {
                    "error"
                } else if evidence.valid {
                    "success"
                } else {
                    "miss"
                },
                vec![
                    ("langfuse.observation.metadata.attempt", attempt.to_string()),
                    (
                        "langfuse.observation.metadata.source_count",
                        evidence.urls.len().to_string(),
                    ),
                ],
            );
            if evidence.valid {
                break;
            }
        }
        evidence
    }

    async fn vector(
        &self,
        query: &str,
        limit: u32,
        alpha: f32,
        distance: f32,
        meter: &Meter,
    ) -> Result<Evidence> {
        let start = std::time::Instant::now();
        let ids = self.vector.ranked_ids(query, limit, alpha, distance).await;
        meter.record(None, start.elapsed());
        let ids = ids?;
        if ids.is_empty() {
            return Ok(Evidence::default());
        }
        let rows: Vec<ProductRecord> = sqlx::query_as(
            "SELECT p.summary, p.source_url, p.feature, p.specification, p.application, p.master_data
             FROM unnest($1::int[]) WITH ORDINALITY AS ranked(id, rank)
             JOIN agent.product_records p ON p.id = ranked.id ORDER BY ranked.rank",
        ).bind(ids).fetch_all(&self.db).await?;
        let mut evidence = Evidence::default();
        for row in rows {
            if let Some(url) = &row.source_url {
                evidence.urls.push(url.clone());
            }
            let data = [
                ("summary", row.summary),
                ("source_url", row.source_url),
                ("feature", row.feature),
                ("specification", row.specification),
                ("application", row.application),
                ("master_data", row.master_data),
            ];
            if !evidence.text.is_empty() {
                evidence.text.push_str("\n\n");
            }
            for (name, value) in data {
                if let Some(value) = value.filter(|value| !value.trim().is_empty()) {
                    evidence.text.push_str(&format!("{name}: {value}\n"));
                }
            }
        }
        Ok(evidence)
    }

    async fn master(&self, query: &str, llm: &Llm, meter: &Meter) -> Evidence {
        let request = Llm::request(
            SQL,
            Vec::new(),
            &format!("follow the instruction to extract the info from this input:\n{query}"),
            "low",
            400,
        );
        let Ok(filters) = llm
            .structured::<SqlFilters>("extract_sql_filters", request, meter)
            .await
        else {
            return Evidence::default();
        };
        let result = async {
            let mut sql = QueryBuilder::new("SELECT jsonb_strip_nulls(to_jsonb(p) - ARRAY['created_at','modified_at','product_id','id']) FROM agent.products p WHERE TRUE");
            let base_len = sql.sql().len();
            filters.append(&mut sql)?;
            if sql.sql().len() == base_len {
                return Ok(Evidence::default());
            }
            sql.push(" LIMIT 5");
            let rows: Vec<Value> = sql.build_query_scalar().fetch_all(&self.db).await?;
            Ok::<_, anyhow::Error>(format_master(rows))
        }.await;
        result.unwrap_or_else(|error| {
            tracing::warn!(error = %error, "Master product retrieval failed");
            Evidence::default()
        })
    }
}

fn with_evidence(
    observation: crate::telemetry::Observation,
    evidence: &Evidence,
) -> crate::telemetry::Observation {
    if !observation.captures_content() {
        return observation;
    }
    observation.output_json(json!({
        "validated": evidence.valid,
        "reason": evidence.reason,
        "text": evidence.text,
        "sources": evidence.urls,
    }))
}

#[derive(sqlx::FromRow)]
struct ProductRecord {
    summary: Option<String>,
    source_url: Option<String>,
    feature: Option<String>,
    specification: Option<String>,
    application: Option<String>,
    master_data: Option<String>,
}

async fn validate(
    llm: &Llm,
    meter: &Meter,
    operation: &'static str,
    prompt: &str,
    question: &str,
    label: &str,
    evidence: &str,
    miss: &str,
) -> Validation {
    if evidence.trim().is_empty() {
        return Validation {
            valid: false,
            reason: miss.into(),
        };
    }
    let request = Llm::request(
        prompt,
        Vec::new(),
        &format!("Question: {question}\n{label}: {evidence}"),
        "low",
        1000,
    );
    llm.structured(operation, request, meter)
        .await
        .unwrap_or_else(|_| Validation {
            valid: false,
            reason: "validation error".into(),
        })
}

fn compact_web_product(mut evidence: Evidence) -> Evidence {
    static URLS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"https?://[^\s)>\]]+"#).unwrap());
    static LINKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[([^\]]*)\]\([^)]+\)").unwrap());
    if evidence.text.contains("NO_RESULTS") {
        return Evidence::default();
    }
    for found in URLS.find_iter(&evidence.text) {
        if let Some(url) = site_url(found.as_str().trim_end_matches(['.', ','])) {
            if !evidence.urls.contains(&url) {
                evidence.urls.push(url);
            }
        }
    }
    evidence.urls.truncate(3);
    let mut lines = Vec::new();
    let mut length = 0;
    for raw in evidence
        .text
        .lines()
        .take_while(|line| !line.trim().starts_with("Sources:"))
    {
        let no_links = LINKS.replace_all(raw, "$1");
        let no_urls = URLS.replace_all(&no_links, "");
        let line = no_urls.trim_matches(|c: char| c.is_whitespace() || "-–—".contains(c));
        if line.is_empty() || line == "sevensix.co.jp" {
            continue;
        }
        let line: String = line.chars().take(798).collect();
        length += line.chars().count() + 3;
        if length > 801 || lines.len() == 6 {
            break;
        }
        lines.push(format!("- {line}"));
    }
    if lines.is_empty() {
        return Evidence::default();
    }
    let sources = format!("Sources: {}", evidence.urls.join(", "));
    if !evidence.urls.is_empty() && length + sources.chars().count() <= 800 {
        lines.push(sources);
    }
    evidence.text = lines.join("\n");
    evidence
}

fn format_master(rows: Vec<Value>) -> Evidence {
    let mut evidence = Evidence::default();
    for (index, row) in rows.iter().filter_map(Value::as_object).enumerate() {
        if index == 0 {
            evidence.text.push_str("Master data:\n");
        }
        let number = index + 1;
        evidence
            .text
            .push_str(&format!("=== Product {number} ===\n"));
        for (key, value) in row {
            let value_text = match key.as_str() {
                "demo_machine_rental" if value.as_bool() == Some(true) => "available".into(),
                "demo_machine_rental" => "not available".into(),
                "time_span" => format!("operating in {} mode", value.as_str().unwrap_or_default()),
                _ => value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned),
            };
            evidence
                .text
                .push_str(&format!("{}: {value_text}\n", key.replace('_', " ")));
        }
        if !row.contains_key("demo_machine_rental") {
            evidence
                .text
                .push_str("demo machine rental: not available for demo right now\n");
        }
        evidence
            .text
            .push_str(&format!("=== End of Product {number} ===\n\n"));
        if let Some(url) = row.get("source_url").and_then(Value::as_str) {
            evidence.urls.push(url.to_owned());
        }
    }
    let end = evidence.text.trim_end().len();
    evidence.text.truncate(end);
    evidence
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum MatchType {
    Like,
    Exact,
}

#[derive(Deserialize, JsonSchema)]
struct StringCondition {
    values: Vec<String>,
    match_type: MatchType,
}

#[derive(Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Operator {
    #[serde(rename = "=")]
    Eq,
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = ">=")]
    Gte,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = "<=")]
    Lte,
    Between,
    Approx,
    In,
    IsNull,
    IsNotNull,
}

#[derive(Deserialize, JsonSchema)]
struct NumericCondition {
    operator: Operator,
    value: f64,
    value2: Option<f64>,
    values: Option<Vec<f64>>,
}

#[derive(Deserialize, JsonSchema)]
struct SqlFilters {
    /// Category or product description when the user did not specify a category level.
    category_search: Option<StringCondition>,
    major_categories: Option<StringCondition>,
    medium_category: Option<StringCondition>,
    subcategory: Option<StringCondition>,
    manufacturer: Option<StringCondition>,
    product_name: Option<StringCondition>,
    model: Option<StringCondition>,
    model_number: Option<StringCondition>,
    /// Desired wavelength in nm, or a range used to find overlapping products.
    wavelength_range_nm: Option<NumericCondition>,
    minimum_wavelength_nm: Option<NumericCondition>,
    maximum_wavelength_nm: Option<NumericCondition>,
    average_power_w: Option<NumericCondition>,
    maximum_output_w: Option<NumericCondition>,
    pulse_width_ps: Option<NumericCondition>,
    repetition_frequency_hz: Option<NumericCondition>,
    repetition_rate_hz: Option<NumericCondition>,
    time_span: Option<StringCondition>,
    processing: Option<StringCondition>,
    communication: Option<StringCondition>,
    spectroscopy_and_measurement: Option<StringCondition>,
    imaging: Option<StringCondition>,
    demo_machine_rental: Option<bool>,
}

impl SqlFilters {
    fn append(self, sql: &mut QueryBuilder<'_, Postgres>) -> Result<()> {
        const CATEGORY_COLUMNS: [&str; 7] = [
            "major_categories",
            "medium_category",
            "subcategory",
            "product_name",
            "model",
            "model_number",
            "manufacturer",
        ];
        if let Some(category) = self.category_search {
            for value in category.values {
                sql.push(" AND (");
                for (index, column) in CATEGORY_COLUMNS.into_iter().enumerate() {
                    if index > 0 {
                        sql.push(" OR ");
                    }
                    string_match(sql, column, &value, &MatchType::Like);
                }
                sql.push(")");
            }
        }
        let text = [
            ("major_categories", self.major_categories),
            ("medium_category", self.medium_category),
            ("subcategory", self.subcategory),
            ("manufacturer", self.manufacturer),
            ("product_name", self.product_name),
            ("model", self.model),
            ("model_number", self.model_number),
            ("time_span", self.time_span),
            ("processing", self.processing),
            ("communication", self.communication),
            (
                "spectroscopy_and_measurement",
                self.spectroscopy_and_measurement,
            ),
            ("imaging", self.imaging),
        ];
        for (column, condition) in text {
            if let Some(condition) = condition.filter(|entry| !entry.values.is_empty()) {
                sql.push(" AND (");
                for (index, value) in condition.values.iter().enumerate() {
                    if index > 0 {
                        sql.push(" OR ");
                    }
                    string_match(sql, column, value, &condition.match_type);
                }
                sql.push(")");
            }
        }
        if let Some(rental) = self.demo_machine_rental {
            sql.push(" AND demo_machine_rental = ").push_bind(rental);
        }
        if let Some(range) = self.wavelength_range_nm {
            let upper = match range.operator {
                Operator::Between => range.value2,
                Operator::Eq => Some(range.value),
                _ => None,
            };
            if let Some(upper) = upper {
                sql.push(" AND minimum_wavelength_nm <= ")
                    .push_bind(upper)
                    .push(" AND maximum_wavelength_nm >= ")
                    .push_bind(range.value);
            }
        }
        let numeric = [
            ("minimum_wavelength_nm", self.minimum_wavelength_nm),
            ("maximum_wavelength_nm", self.maximum_wavelength_nm),
            ("average_power_w", self.average_power_w),
            ("maximum_output_w", self.maximum_output_w),
            ("pulse_width_ps", self.pulse_width_ps),
            ("repetition_frequency_hz", self.repetition_frequency_hz),
            ("repetition_rate_hz", self.repetition_rate_hz),
        ];
        for (column, condition) in numeric {
            if let Some(condition) = condition {
                numeric_match(sql, column, condition)?;
            }
        }
        Ok(())
    }
}

fn string_match(sql: &mut QueryBuilder<'_, Postgres>, column: &str, value: &str, kind: &MatchType) {
    sql.push("LOWER(").push(column);
    match kind {
        MatchType::Like => sql.push(") LIKE LOWER(").push_bind(format!("%{value}%")),
        MatchType::Exact => sql.push(") = LOWER(").push_bind(value.to_owned()),
    };
    sql.push(")");
}

fn numeric_match(
    sql: &mut QueryBuilder<'_, Postgres>,
    column: &str,
    value: NumericCondition,
) -> Result<()> {
    use Operator::*;
    match value.operator {
        IsNull => {
            sql.push(" AND (")
                .push(column)
                .push(" IS NULL OR ")
                .push(column)
                .push(" = 0)");
        }
        IsNotNull => {
            sql.push(" AND (")
                .push(column)
                .push(" IS NOT NULL AND ")
                .push(column)
                .push(" != 0)");
        }
        In => {
            if let Some(values) = value.values.filter(|values| !values.is_empty()) {
                sql.push(" AND ").push(column).push(" IN (");
                let mut list = sql.separated(", ");
                for item in values {
                    list.push_bind(item);
                }
                list.push_unseparated(")");
            }
        }
        Between | Approx => {
            ensure!(
                matches!(value.operator, Approx) || value.value2.is_some(),
                "BETWEEN requires value2"
            );
            let (low, high) = match value.operator {
                Approx => (value.value * 0.9, value.value * 1.1),
                _ => (value.value, value.value2.unwrap_or_default()),
            };
            sql.push(" AND ")
                .push(column)
                .push(" BETWEEN ")
                .push_bind(low)
                .push(" AND ")
                .push_bind(high);
        }
        operator => {
            let symbol = match operator {
                Eq => " = ",
                Gt => " > ",
                Gte => " >= ",
                Lt => " < ",
                Lte => " <= ",
                _ => unreachable!(),
            };
            sql.push(" AND ")
                .push(column)
                .push(symbol)
                .push_bind(value.value);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transient_retries_restart_full_retrieval() {
        assert_eq!(tier(0, false), Tier::Full);
        assert_eq!(tier(1, false), Tier::Broadened);
        assert_eq!(tier(2, false), Tier::Web);
        assert_eq!(tier(2, true), Tier::Full);
    }

    #[test]
    fn sql_filter_values_are_bound() {
        let filters: SqlFilters = serde_json::from_value(serde_json::json!({
            "product_name": {"values": ["unsafe ' name"], "match_type": "exact"},
            "wavelength_range_nm": {"operator": "between", "value": 1030, "value2": 1060}
        }))
        .unwrap();
        let mut sql = QueryBuilder::new("SELECT * FROM agent.products WHERE TRUE");
        filters.append(&mut sql).unwrap();
        assert_eq!(
            sql.sql(),
            "SELECT * FROM agent.products WHERE TRUE AND (LOWER(product_name) = LOWER($1)) AND minimum_wavelength_nm <= $2 AND maximum_wavelength_nm >= $3"
        );
    }
}
