mod agent;
mod api;
mod config;
mod telemetry;

use std::time::Duration;

use anyhow::{Context, Result};
use sqlx::{
    Connection, PgConnection,
    postgres::{PgConnectOptions, PgPoolOptions},
};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::builder()
                .with_default_directive("sevensix_public_agent=info".parse()?)
                .from_env_lossy(),
        )
        .init();
    let config = config::Config::load()?;
    let (telemetry, exporter) = telemetry::Telemetry::from_env()?;
    let db_options: PgConnectOptions = config
        .database_url
        .parse()
        .context("Invalid DATABASE_URL for PostgreSQL")?;
    let target = match db_options.get_socket() {
        Some(path) => format!("{} (port {})", path.display(), db_options.get_port()),
        None => format!("{}:{}", db_options.get_host(), db_options.get_port()),
    };
    let mut connection = tokio::time::timeout(
        Duration::from_secs(10),
        PgConnection::connect_with(&db_options),
    )
    .await
    .with_context(|| format!("PostgreSQL at {target} did not connect within 10 seconds"))?
    .with_context(|| format!("Could not connect to PostgreSQL at {target}"))?;
    sqlx::migrate!()
        .run(&mut connection)
        .await
        .context("Could not apply the public agent PostgreSQL migrations")?;
    connection
        .close()
        .await
        .context("Could not close the PostgreSQL setup connection")?;

    let pool = PgPoolOptions::new()
        .max_connections(12)
        .connect_lazy_with(db_options);
    let addr = config.bind;
    let service = agent::Agent::new(config, pool, telemetry)?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(address = %listener.local_addr()?, "Public agent listening");
    let result = axum::serve(listener, api::router(service))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await;
    if let Some(mut worker) = exporter {
        if tokio::time::timeout(Duration::from_secs(5), &mut worker)
            .await
            .is_err()
        {
            worker.abort();
            tracing::warn!("Langfuse exporter did not drain before shutdown");
        }
    }
    result?;
    Ok(())
}
