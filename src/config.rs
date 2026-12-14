use std::{env, net::SocketAddr};

use anyhow::{Context, Result};

pub struct Config {
    pub bind: SocketAddr,
    pub database_url: String,
    pub model: String,
    pub weaviate_endpoint: String,
    pub weaviate_api_key: Option<String>,
    pub openai_api_key: String,
}

impl Config {
    pub fn load() -> Result<Self> {
        let weaviate_endpoint = match env::var("WEAVIATE_GRPC_URL") {
            Ok(endpoint) => endpoint,
            Err(_) => format!(
                "http://{}:{}",
                env::var("WEAVIATE_GRPC_HOST").unwrap_or_else(|_| "127.0.0.1".into()),
                env::var("WEAVIATE_GRPC_PORT").unwrap_or_else(|_| "50051".into()),
            ),
        };
        Ok(Self {
            bind: env::var("BIND_ADDR")
                .unwrap_or_else(|_| "127.0.0.1:8000".into())
                .parse()
                .context("Invalid BIND_ADDR")?,
            database_url: env::var("DATABASE_URL").context("Set DATABASE_URL")?,
            model: env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-6-luna".into()),
            weaviate_endpoint,
            weaviate_api_key: env::var("WEAVIATE_API_KEY")
                .ok()
                .filter(|key| !key.is_empty()),
            openai_api_key: env::var("OPENAI_API_KEY").context("Set OPENAI_API_KEY")?,
        })
    }
}
