# rust public agent

Rust port of the rust public assistant. It uses Rig with one OpenAI Responses model, PostgreSQL for product records and conversation memory, and the existing Weaviate gRPC collection for hybrid retrieval.

## Run locally

Install Rust 1.97.1 or later. Set these environment variables before running `cargo run`:

| Variable              | Value                                                                                                                                                 |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY`    | OpenAI key for the Responses API and Weaviate's OpenAI vectorizer                                                                                     |
| `OPENAI_MODEL`      | Defaults to `gpt-6-luna`                                                                                                                            |
| `DATABASE_URL`      | PostgreSQL connection URL with read access to `agent.products` and `agent.product_records` and write access to `public_agent`                   |
| `WEAVIATE_GRPC_URL` | Weaviate gRPC endpoint, including scheme. Defaults to `http://127.0.0.1:50051`. You can also set `WEAVIATE_GRPC_HOST` and `WEAVIATE_GRPC_PORT`. |
| `WEAVIATE_API_KEY`  | Weaviate bearer token, where required                                                                                                                 |
| `BIND_ADDR`         | Defaults to `127.0.0.1:8000`                                                                                                                        |
| `RUST_LOG`          | Defaults to `rust_public_agent=info`. Set `rust_public_agent=debug` to include model attempt and routing details.                                 |

Use a development database for the first run. Startup applies [the conversation migration](migrations/202612140001_public_agent.sql). The product tables and vector collection are populated by the existing rust ingestion pipeline. Run this service behind the existing rust server, which supplies the session and user identity.

```sh
curl -N http://127.0.0.1:8000/query/chat_stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"What products do you have for spectroscopy?","session_id":"local-demo","agent_type":"public_assistant","level":1,"thinking_mode":"mid","initial":true}'
```

`POST /query` accepts the same payload and returns JSON. The stream emits answer `token` events, status, tool activity, optional sources, email actions and title, and ends with usage and `done`. A failed turn emits `error`.

Open [the local chat UI](http://127.0.0.1:8000/) after the agent starts. The page shows live progress above the assistant's reply as the agent prepares it. Select **Activity** once the reply starts to review those steps. Follow-up questions stay in the current session until you select **New chat** or reload the page. The existing rust UI can continue to stream through the rust API, which reads the event `type` in the JSON payload.

Each completed reply shows the time from submission to the first answer token, the total elapsed time, total model output tokens across the request, and the estimated model cost in USD. Partial costs cover the calls with reported pricing.

If startup reports a PostgreSQL connection error, use the host and port in the error to run `pg_isready -h <db-host> -p <db-port> -t 3` from the same machine. Use a `postgresql://` or `postgres://` URL in `DATABASE_URL`. A refusal usually means nothing is listening on that address. A timeout points to a network path or an unresponsive server. If PostgreSQL responds and startup reports an authentication or TLS error, check those connection settings. Startup reports migration errors separately.

## Langfuse tracing

Set `LANGFUSE_SECRET_KEY` to the `sk-lf-…` secret from **Project Settings → API Keys**. Set `LANGFUSE_PUBLIC_KEY` to either the project ID, which uses Bearer auth, or its matching `pk-lf-…` public key, which uses Basic auth. Use the project's regional or self-hosted URL in `LANGFUSE_HOST` or `LANGFUSE_BASE_URL`. If both are set, `LANGFUSE_HOST` takes precedence. If neither is set, the exporter uses `https://cloud.langfuse.com` (EU). Optionally set `LANGFUSE_TRACING_ENVIRONMENT` to a value such as `development` or `production`.

Run your existing curl request with `-i` (and `-N` for SSE). The response's `x-request-id` is the trace ID in Langfuse. Open that trace to see model calls, retrieval attempts, validation, outcome, token usage and available cost estimates. Streaming traces include `first_token_ms` in the root observation metadata. Background summaries that do work have their own traces.

The service exports traces over [Langfuse OTLP/HTTP](https://langfuse.com/integrations/native/opentelemetry). Open the root observation for the query and final answer. Open any generation observation for the ordered messages sent to Rig, including the rendered system prompt, selected history, and full current input. Generation metadata includes the output budget, provider options, tool configuration, and structured-output schema when used. Tool observations show the actual tool names, arguments, retrieved text, sources, and outcome where available. A greeting can finish without calling a tool.

Full capture includes rendered prompts, selected conversation history, retrieval evidence, and model outputs. Email addresses remain redacted, and provider reasoning and credentials are excluded. If an error or cancellation leaves a span without a result, the trace records an explicit status. Set `LANGFUSE_CAPTURE_CONTENT=false` to export metadata only. The export queue sends in the background. Already-ingested traces keep the data they received when they were sent.

## Release package

Run `./scripts/package-release.sh` to build and package for the current Rust host. Pass a Rust target triple to use a different installed target with the appropriate linker. The script writes `dist/rust-public-agent-<target>.tar.gz`.

Unpack the archive on a machine matching the target, export the same service settings, and run the included `rust-public-agent` binary (`.exe` on Windows). Rust and Cargo are needed on the build machine only. The binary includes the prompts and migrations and connects to the configured PostgreSQL, Weaviate, OpenAI, and optional Langfuse endpoints.

The chat UI is built into the binary and served at `/`. Share the archive for a local demo, or share the existing rust UI URL for a hosted deployment with the agent behind the rust API. Keep the agent's service credentials in its server environment.

## Check behavior before replacing Python

Run `cargo fmt --check`, `cargo check`, and `cargo test`. Against development services, compare product IDs and source URLs, follow-up rewriting, a mixed product and policy query, hosted company search, and one conversation long enough to trigger a summary. Verify the stream with the existing rust API consumer. The Rust service stores its own conversation turns. Keep active Python sessions on Python until their histories have been imported or their users begin new sessions.
