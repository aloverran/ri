// OpenAI Codex provider -- ChatGPT subscription access to GPT-5.x models.
//
// Uses the OpenAI Responses API via `chatgpt.com/backend-api/codex/responses`.
// Authentication is OpenAI's device-code flow: the user enters a short code
// at auth.openai.com from any device while ri polls for approval, so no
// browser needs to reach the machine running ri.
// The access token is a JWT embedding a `chatgpt_account_id` claim required
// as a header on every request.
//
// The Responses API differs from Chat Completions:
//   - Messages use `input` array with typed items (input_text, function_call, etc.)
//   - The system prompt and the tool set go in the top-level `instructions`
//     and `tools` fields on `gpt-5.5`, and in the first two `input` items on
//     the Responses-Lite models
//   - Reasoning is encrypted; the full item JSON is stored as a "signature"
//     and replayed verbatim on future requests
//   - SSE events carry their type inside the JSON `data` payload, not in `event:`

use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{json, Value};
use tokio::sync::Mutex;
use uuid::Uuid;

use ri::{
    ApiError, AuthMethod, ContentBlock, Deviation, DeviationKind, DropReason, EventStream,
    LlmProvider, Message, Model, ModelCost, RequestOptions, Role, Side, StreamEvent, ThinkingLevel,
    ThinkingReplay, ToolSchema, Usage,
};
use crate::sse::{self, SseEvent, SseInterpreter};
use crate::creds::{self, Credentials};
use crate::media;
use crate::projection;

// -- Constants --

const BASE_URL: &str = "https://chatgpt.com/backend-api/codex/responses";

const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const DEVICE_USERCODE_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/usercode";
const DEVICE_TOKEN_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/token";
const DEVICE_VERIFICATION_URL: &str = "https://auth.openai.com/codex/device";
const DEVICE_REDIRECT_URI: &str = "https://auth.openai.com/deviceauth/callback";

/// How long a device code stays claimable. OpenAI does not report the
/// expiry in the usercode response; this matches the Codex CLI's own cap.
const DEVICE_POLL_TIMEOUT: Duration = Duration::from_secs(15 * 60);

/// JWT claim path where OpenAI stores account metadata.
const JWT_CLAIM_PATH: &str = "https://api.openai.com/auth";

const MAX_RETRIES: u32 = 3;
const BASE_DELAY_MS: u64 = 1000;

// -- Credential storage --

fn creds_path() -> eyre::Result<PathBuf> {
    Ok(creds::ri_dir()?.join("openai_codex_auth.json"))
}

fn load_creds() -> Option<Credentials> {
    creds::load(&creds_path().ok()?)
}

// -- Provider --

pub struct OpenAICodexProvider {
    /// The device code minted by `begin_login`, consumed by
    /// `complete_device_login`. Access tokens and account IDs are read
    /// fresh from disk via `load_creds` (the account ID is embedded in
    /// the JWT so re-deriving it is free).
    login: Mutex<Option<DeviceLogin>>,
}

struct DeviceLogin {
    device_auth_id: String,
    user_code: String,
    poll_interval: Duration,
}

impl OpenAICodexProvider {
    pub fn new() -> Self {
        Self { login: Mutex::new(None) }
    }

    /// Return `(access_token, account_id)`. Refreshes under the shared
    /// credential lock if the on-disk token is past its expiry buffer.
    async fn ensure_valid_token(&self) -> eyre::Result<(String, String)> {
        let creds = match load_creds() {
            Some(c) => c,
            None => return Ok((String::new(), String::new())),
        };
        if !creds.is_expired() {
            let account_id = extract_account_id(&creds.access_token).unwrap_or_default();
            return Ok((creds.access_token, account_id));
        }

        let guard = crate::creds::CredsGuard::acquire(creds_path()?).await?;
        let mut current = creds;
        if let Some(fresh) = guard.read() {
            if !fresh.is_expired() {
                let account_id = extract_account_id(&fresh.access_token).unwrap_or_default();
                return Ok((fresh.access_token, account_id));
            }
            current = fresh;
        }
        let refreshed = refresh_token(&current).await
            .map_err(|e| eyre::eyre!(
                "OpenAI Codex OAuth refresh failed -- re-login required ({e})"
            ))?;
        guard.write(&refreshed).await?;
        let account_id = extract_account_id(&refreshed.access_token).unwrap_or_default();
        Ok((refreshed.access_token, account_id))
    }
}

#[async_trait]
impl LlmProvider for OpenAICodexProvider {
    fn id(&self) -> &str { "openai-codex" }
    fn name(&self) -> &str { "ChatGPT Codex" }

    fn models(&self) -> Vec<Model> {
        catalog().into_iter().map(|(model, _)| model).collect()
    }

    fn is_authenticated(&self) -> bool {
        load_creds().is_some()
    }

    fn can_logout(&self) -> bool {
        load_creds().is_some()
    }

    async fn begin_login(&self) -> eyre::Result<Option<AuthMethod>> {
        let client = reqwest::Client::builder()
            .timeout(TOKEN_HTTP_TIMEOUT)
            .build()?;
        let response = client
            .post(DEVICE_USERCODE_URL)
            .json(&json!({ "client_id": CLIENT_ID }))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(eyre::eyre!("Device code request failed ({}): {}", status, body));
        }

        let body: Value = response.json().await?;
        let device_auth_id = body["device_auth_id"].as_str()
            .ok_or_else(|| eyre::eyre!("Missing device_auth_id in device code response: {}", body))?
            .to_string();
        let user_code = body["user_code"].as_str()
            .ok_or_else(|| eyre::eyre!("Missing user_code in device code response: {}", body))?
            .to_string();
        // OpenAI sends the interval as a string ("5"); accept a bare number too.
        let interval_seconds = match &body["interval"] {
            Value::String(s) => s.trim().parse::<u64>().ok(),
            Value::Number(n) => n.as_u64(),
            _ => None,
        }
        .ok_or_else(|| eyre::eyre!("Missing interval in device code response: {}", body))?;

        *self.login.lock().await = Some(DeviceLogin {
            device_auth_id,
            user_code: user_code.clone(),
            poll_interval: Duration::from_secs(interval_seconds.max(1)),
        });

        Ok(Some(AuthMethod::DeviceCode {
            verification_uri: DEVICE_VERIFICATION_URL.to_string(),
            user_code,
        }))
    }

    async fn complete_login(&self, _response: &str) -> eyre::Result<()> {
        Err(eyre::eyre!(
            "ChatGPT Codex logs in by device code approval; there is no code to submit"
        ))
    }

    async fn complete_device_login(&self) -> eyre::Result<()> {
        let login = self.login.lock().await.take()
            .ok_or_else(|| eyre::eyre!("No login in progress"))?;
        let client = reqwest::Client::builder()
            .timeout(TOKEN_HTTP_TIMEOUT)
            .build()?;
        let deadline = Instant::now() + DEVICE_POLL_TIMEOUT;

        // 403 means the user has not approved the code yet. The Codex CLI
        // also keeps polling through 404, so ri does the same.
        let device_token_response: Value = loop {
            let response = client
                .post(DEVICE_TOKEN_URL)
                .json(&json!({
                    "device_auth_id": login.device_auth_id,
                    "user_code": login.user_code,
                }))
                .send()
                .await?;
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            if status.is_success() {
                break serde_json::from_str(&body)
                    .map_err(|e| eyre::eyre!("Malformed device token response ({e}): {body}"))?;
            }
            if !matches!(status.as_u16(), 403 | 404) {
                return Err(eyre::eyre!("Device authorization failed ({}): {}", status, body));
            }
            if Instant::now() >= deadline {
                return Err(eyre::eyre!(
                    "Device code [{}] was not approved within {} minutes",
                    login.user_code,
                    DEVICE_POLL_TIMEOUT.as_secs() / 60
                ));
            }
            tokio::time::sleep(login.poll_interval).await;
        };

        // The server mints the PKCE pair for this flow and hands the verifier
        // back with the code.
        let authorization_code = device_token_response["authorization_code"].as_str()
            .ok_or_else(|| eyre::eyre!("Missing authorization_code in device token response: {}", device_token_response))?;
        let code_verifier = device_token_response["code_verifier"].as_str()
            .ok_or_else(|| eyre::eyre!("Missing code_verifier in device token response: {}", device_token_response))?;

        let creds = exchange_code_for_credentials(authorization_code, code_verifier).await?;
        // Validate that we can extract an account ID before persisting, so a
        // malformed JWT surfaces as a login failure rather than a stream error.
        extract_account_id(&creds.access_token)
            .ok_or_else(|| eyre::eyre!("Failed to extract account ID from token"))?;
        let guard = crate::creds::CredsGuard::acquire(creds_path()?).await?;
        guard.write(&creds).await?;
        Ok(())
    }

    async fn logout(&self) -> eyre::Result<()> {
        if let Ok(path) = creds_path() {
            let _ = std::fs::remove_file(&path);
        }
        Ok(())
    }

    async fn stream(&self, opts: RequestOptions) -> Result<EventStream, ApiError> {
        let caps = capabilities(&opts.model.id).ok_or_else(|| {
            ApiError::other(format!("'{}' is not in the ChatGPT Codex catalog", opts.model.id))
        })?;
        let (token, account_id) = self.ensure_valid_token().await
            .map_err(|e| ApiError::other(format!("{e:#}")))?;

        if token.is_empty() {
            return Err(ApiError::other("Not authenticated with OpenAI Codex"));
        }

        let cache_key = prompt_cache_key(&opts.messages);
        let resolved = resolve_blobs(&opts).await;
        let projection = project(&opts, caps, &cache_key, &resolved);
        let response = send_with_retry(
            &token,
            &account_id,
            caps,
            &projection.body,
            &cache_key,
        ).await?;

        let bytes = response.bytes_stream();
        let made_before_sending = futures::stream::iter(
            projection.deviations.into_iter().map(|d| Ok(StreamEvent::Deviation(d))),
        );
        Ok(Box::pin(made_before_sending.chain(sse::drive_sse_stream(bytes, CodexState::new()))))
    }
}

/// Per-model facts the `Model` struct does not carry.
#[derive(Clone, Copy)]
struct Capabilities {
    /// The highest `reasoning.effort` the model accepts. ri's `XHigh` means
    /// the ceiling, as it does for Anthropic, so it maps here rather than to
    /// the literal `xhigh`. The `ultra` effort above it is a multi-agent
    /// delegation mode, not a depth, and is never sent.
    maximum_reasoning_effort: &'static str,
    /// Whether the model reads the Responses-Lite request shape: the system
    /// prompt and the tool set as the first `input` items instead of the
    /// top-level `instructions` and `tools` fields, reasoning carried across
    /// every turn, and one tool call at a time.
    responses_lite: bool,
}

/// The models `GET chatgpt.com/backend-api/codex/models` lists for a ChatGPT
/// account, probed 2026-09-23. Ids and display names are the server's. Every
/// row was exercised through this provider's request shape, including a
/// function call. Context windows are the server's `context_window`; the
/// GPT-5.6 and GPT-6 rows also report a 872k `max_context_window` that this
/// provider does not opt into. Cost is not published for subscription use;
/// the figures carry the GPT-5.2 API list price forward as the value proxy.
///
/// `responses_lite` is the server's own `use_responses_lite` flag: true for
/// every GPT-6 and GPT-5.6 row, false for GPT-5.5. The server also lists the
/// hidden rows `gpt-reserve` and `codex-auto-review`, which are Codex's own
/// internal models rather than models to offer.
fn catalog() -> Vec<(Model, Capabilities)> {
    let cost = ModelCost { input: 1.75, output: 14.0, cache_read: 0.175, cache_write: 0.0 };
    vec![
        (
            Model {
                id: "gpt-6-astra".into(), name: "GPT-6 Astra".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max", responses_lite: true },
        ),
        (
            Model {
                id: "gpt-6-sol".into(), name: "GPT-6 Sol".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max", responses_lite: true },
        ),
        (
            Model {
                id: "gpt-6-luna".into(), name: "GPT-6 Luna".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max", responses_lite: true },
        ),
        (
            Model {
                id: "gpt-5.6-sol".into(), name: "GPT-5.6 Sol".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max", responses_lite: true },
        ),
        (
            Model {
                id: "gpt-5.6-terra".into(), name: "GPT-5.6 Terra".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max", responses_lite: true },
        ),
        (
            Model {
                id: "gpt-5.6-luna".into(), name: "GPT-5.6 Luna".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max", responses_lite: true },
        ),
        (
            Model {
                id: "gpt-5.5".into(), name: "GPT-5.5".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "xhigh", responses_lite: false },
        ),
    ]
}

/// Look up the catalog row for one model. Every `RequestOptions.model` is a
/// `Model` returned verbatim by `registry::resolve`, and `registry::resolve`
/// returns only rows from `catalog()`. A `None` here therefore means
/// `registry::resolve` and `catalog()` no longer match.
fn capabilities(model_id: &str) -> Option<Capabilities> {
    catalog().into_iter().find(|(m, _)| m.id == model_id).map(|(_, caps)| caps)
}

// -- Token exchange & refresh --

/// Hard cap on any OAuth token HTTP call. Refresh typically completes in
/// under a second; the cap exists so a stalled endpoint cannot hold the
/// cross-process refresh lock indefinitely.
const TOKEN_HTTP_TIMEOUT: Duration = Duration::from_secs(30);

/// Exchange the authorization code from an approved device login for
/// tokens. Uses form-urlencoded (not JSON). The redirect URI must match
/// the one OpenAI bound the code to, which for device logins is a fixed
/// page on auth.openai.com.
async fn exchange_code_for_credentials(authorization_code: &str, code_verifier: &str) -> eyre::Result<Credentials> {
    let client = reqwest::Client::builder()
        .timeout(TOKEN_HTTP_TIMEOUT)
        .build()?;
    let response = client
        .post(TOKEN_URL)
        .form(&[
            ("grant_type", "authorization_code"),
            ("client_id", CLIENT_ID),
            ("code", authorization_code),
            ("code_verifier", code_verifier),
            ("redirect_uri", DEVICE_REDIRECT_URI),
        ])
        .send()
        .await?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(eyre::eyre!("Token exchange failed ({}): {}", status, body));
    }

    let body: Value = response.json().await?;
    parse_token_response(&body)
}

async fn refresh_token(credentials: &Credentials) -> eyre::Result<Credentials> {
    let client = reqwest::Client::builder()
        .timeout(TOKEN_HTTP_TIMEOUT)
        .build()?;
    let response = client
        .post(TOKEN_URL)
        .form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", credentials.refresh_token.as_str()),
            ("client_id", CLIENT_ID),
        ])
        .send()
        .await?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(eyre::eyre!("Token refresh failed ({}): {}", status, body));
    }

    let body: Value = response.json().await?;
    parse_token_response(&body)
}

fn parse_token_response(body: &Value) -> eyre::Result<Credentials> {
    let access = body["access_token"].as_str()
        .ok_or_else(|| eyre::eyre!("Missing access_token in response"))?
        .to_string();

    let refresh = body["refresh_token"].as_str()
        .ok_or_else(|| eyre::eyre!("Missing refresh_token in response"))?
        .to_string();

    let expires_in = body["expires_in"].as_u64()
        .ok_or_else(|| eyre::eyre!("Missing expires_in in response"))?;

    Ok(Credentials {
        access_token: access,
        refresh_token: refresh,
        expires: Credentials::compute_expiry(expires_in),
        project_id: None,
        email: None,
    })
}

// -- JWT account ID extraction --

fn extract_account_id(token: &str) -> Option<String> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 { return None; }

    // JWT payload is base64url-encoded. The spec says no padding, but some
    // issuers include it. Strip trailing '=' to handle both cases.
    use base64::Engine;
    let payload = parts[1].trim_end_matches('=');
    let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload).ok()?;
    let payload: Value = serde_json::from_slice(&decoded).ok()?;

    payload.get(JWT_CLAIM_PATH)
        .and_then(|auth| auth.get("chatgpt_account_id"))
        .and_then(|id| id.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
}

// -- HTTP request with retry --

fn is_retryable(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// Send one request, retrying the transient failures. The envelope is the
/// Codex CLI's: no `OpenAI-Beta` (the header the HTTP path no longer carries),
/// the prompt cache key in both `session-id` and `thread-id` (ChatGPT derives
/// its cache affinity from them), and the Responses-Lite opt-in on the models
/// that read that request shape.
async fn send_with_retry(
    token: &str,
    account_id: &str,
    caps: Capabilities,
    body: &Value,
    cache_key: &str,
) -> Result<reqwest::Response, ApiError> {
    let client = reqwest::Client::new();
    let body_str = body.to_string();

    tracing::trace!("Codex request body: {}", body_str);

    let mut last_error = None;
    for attempt in 0..=MAX_RETRIES {
        let mut request = client
            .post(BASE_URL)
            .header("authorization", format!("Bearer {}", token))
            .header("chatgpt-account-id", account_id)
            .header("originator", "ri")
            .header("user-agent", "ri")
            .header("accept", "text/event-stream")
            .header("content-type", "application/json");

        if !cache_key.is_empty() {
            request = request
                .header("session-id", cache_key)
                .header("thread-id", cache_key);
        }
        if caps.responses_lite {
            request = request.header("x-openai-internal-codex-responses-lite", "true");
        }

        let result = request
            .body(body_str.clone())
            .send()
            .await;

        match result {
            Ok(response) => {
                let status = response.status().as_u16();
                if status < 400 {
                    return Ok(response);
                }

                let error_text = response.text().await.unwrap_or_default();

                if attempt < MAX_RETRIES && is_retryable(status) {
                    let delay = BASE_DELAY_MS * 2u64.pow(attempt);
                    tracing::info!("Codex returned {}, retrying in {}ms (attempt {})", status, delay, attempt + 1);
                    tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                    continue;
                }

                return Err(parse_codex_error(status, &error_text));
            }
            Err(e) => {
                let detail = e.to_string();
                last_error = Some(Box::new(e) as Box<dyn std::error::Error + Send + Sync>);
                if attempt < MAX_RETRIES {
                    let delay = BASE_DELAY_MS * 2u64.pow(attempt);
                    tracing::info!("Codex network error, retrying in {}ms (attempt {}): {detail}", delay, attempt + 1);
                    tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                    continue;
                }
            }
        }
    }

    Err(ApiError::other(last_error.unwrap_or_else(|| "Failed after retries".into())))
}

// -- Codex error types --

/// Error received during a Codex SSE stream (`error` or `response.failed` events).
/// Stores the parsed event since Codex SSE payloads are already JSON.
#[derive(Debug)]
struct CodexStreamError {
    event: Value,
}

impl fmt::Display for CodexStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Try "error" event shape: { message, code }
        // Then "response.failed" shape: { response: { error: { message } } }
        let message = self.event["message"].as_str()
            .or_else(|| self.event.pointer("/response/error/message").and_then(|v| v.as_str()))
            .or_else(|| self.event["code"].as_str())
            .unwrap_or("Codex error");

        let pretty = serde_json::to_string_pretty(&self.event)
            .unwrap_or_else(|_| format!("{:?}", self.event));
        write!(f, "{}\n\nRaw event:\n{}", message, pretty)
    }
}

impl std::error::Error for CodexStreamError {}

fn parse_codex_error(status: u16, body: &str) -> ApiError {
    // OpenAI's transient failures: 429 (rate limit / model overloaded) and 5xx
    // server errors. A permanent balance (`insufficient_quota`) is NOT retried --
    // it would just keep failing and burn the backoff schedule.
    let code = serde_json::from_str::<Value>(body).ok().and_then(|p| {
        p["error"]["code"]
            .as_str()
            .or_else(|| p["error"]["type"].as_str())
            .map(String::from)
    });

    let err = crate::sse::HttpApiError { status, body: body.to_string() };
    if code.as_deref() == Some("insufficient_quota") {
        return ApiError::other(err);
    }
    let retryable = status == 429
        || (500..=599).contains(&status)
        || matches!(code.as_deref(), Some("rate_limit_exceeded" | "usage_limit" | "server_error"));
    if retryable {
        ApiError::retryable(0, err)
    } else {
        ApiError::other(err)
    }
}

// -- Request projection --

/// A context projected onto one Responses request: the body to send, and the
/// deviations the projection made on the way. The API reports nothing about
/// the input it received, so every deviation here is the client's own.
struct Projection {
    body: Value,
    deviations: Vec<Deviation>,
}

/// Project a context onto the Responses API.
///
/// A Responses-Lite model takes its system prompt and its tool set as the
/// first two items of `input`; `gpt-5.5` takes them in the top-level
/// `instructions` and `tools` fields. Either way the leading run of system
/// messages is the system prompt, and every later system message goes in
/// place as a `developer` message. A later `Tools` declaration rides in place
/// as an `additional_tools` item while the set only grows; `additional_tools`
/// cannot retract a tool, so a declaration that drops one sends the set in
/// force at the end of the context at the head instead, and each displaced
/// declaration is reported.
fn project(
    opts: &RequestOptions,
    caps: Capabilities,
    cache_key: &str,
    resolved: &media::ResolvedMap,
) -> Projection {
    let (leading, rest) = projection::split_leading_system(&opts.messages);
    let ids = ItemIds::new(cache_key);
    let head_tools = ri::declared_tools(leading);
    let positional_tools = caps.responses_lite && declarations_only_add(&head_tools, rest);

    let mut wire = Wire {
        caps,
        complete: ri::complete_tool_pairs(&opts.messages),
        resolved,
        ids: &ids,
        positional_tools,
        in_force: head_tools.clone(),
        input: Vec::new(),
        deviations: Vec::new(),
    };

    let system = projection::joined_text(leading);
    let declared = ri::declared_tools(&opts.messages);
    if caps.responses_lite {
        let head = if positional_tools { &head_tools } else { &declared };
        wire.input.push(ids.additional_tools(head));
        if !system.is_empty() {
            wire.input.push(ids.developer_message(&system));
        }
    }
    for msg in rest {
        wire.push(msg);
    }

    let mut body = json!({
        "model": opts.model.id,
        "store": false,
        "stream": true,
        "input": wire.input,
        "text": { "verbosity": "medium" },
        "include": ["reasoning.encrypted_content"],
        "tool_choice": "auto",
        // A Responses-Lite model takes one tool call per turn; gpt-5.5 takes
        // as many as it asks for.
        "parallel_tool_calls": !caps.responses_lite,
    });

    if !caps.responses_lite {
        if !system.is_empty() {
            body["instructions"] = json!(system);
        }
        if !declared.is_empty() {
            let tools: Vec<Value> = declared.iter().map(function_json).collect();
            body["tools"] = json!(tools);
        }
    }

    if !cache_key.is_empty() {
        body["prompt_cache_key"] = json!(cache_key);
    }

    if opts.thinking != ThinkingLevel::Off && opts.model.reasoning {
        let effort = match opts.thinking {
            ThinkingLevel::Off => unreachable!(),
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::XHigh => caps.maximum_reasoning_effort,
        };
        let mut reasoning = json!({ "effort": effort, "summary": "auto" });
        if caps.responses_lite {
            // The reasoning of every earlier turn, not just this one. A model
            // without Responses-Lite takes the server's `current_turn`.
            reasoning["context"] = json!("all_turns");
        }
        body["reasoning"] = reasoning;
    }

    Projection { body, deviations: wire.deviations }
}

/// The request's `prompt_cache_key`, which the `session-id` and `thread-id`
/// headers repeat: ChatGPT derives a request's cache affinity from it. The
/// first non-system message's id anchors it, because that message is the
/// one a context keeps as it grows.
fn prompt_cache_key(messages: &[Message]) -> String {
    messages
        .iter()
        .find(|m| m.role != Role::System)
        .or_else(|| messages.first())
        .map(|m| m.id.to_string())
        .unwrap_or_default()
}

/// Whether every `Tools` declaration after the leading system run only adds
/// to the set in force before it. An `additional_tools` item adds tools to
/// the conversation and cannot retract one or redefine one (verified against
/// the live API: a later item naming a different set leaves the earlier tools
/// callable), so a narrowing declaration cannot go in place.
fn declarations_only_add(head: &[ToolSchema], rest: &[Message]) -> bool {
    let mut in_force = head;
    for declared in rest
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|b| match b {
            ContentBlock::Tools { tools } => Some(tools),
            _ => None,
        })
    {
        if !in_force.iter().all(|t| declared.contains(t)) {
            return false;
        }
        in_force = declared;
    }
    true
}

/// The ids of the items this provider writes at the head of every request.
/// Those items are rebuilt from the context each time, so each id is a UUID v5
/// over the prompt cache key and the item's own payload: a retry of the same
/// request writes the same ids and the server's prompt cache still matches.
struct ItemIds {
    namespace: Uuid,
}

impl ItemIds {
    fn new(cache_key: &str) -> Self {
        Self { namespace: Uuid::new_v5(&Uuid::NAMESPACE_OID, cache_key.as_bytes()) }
    }

    /// The tool set as an `additional_tools` item, the only place a
    /// Responses-Lite model reads tools.
    fn additional_tools(&self, tools: &[ToolSchema]) -> Value {
        let tools = lite_tools_json(tools);
        json!({
            "type": "additional_tools",
            "id": self.id("at", &tools),
            "role": "developer",
            "tools": tools,
        })
    }

    /// The system prompt as a `developer` message, where a Responses-Lite
    /// model reads it.
    fn developer_message(&self, text: &str) -> Value {
        json!({
            "type": "message",
            "id": self.id("msg", &json!(text)),
            "role": "developer",
            "content": [{ "type": "input_text", "text": text }],
        })
    }

    fn id(&self, prefix: &str, payload: &Value) -> String {
        format!("{}_{}", prefix, Uuid::new_v5(&self.namespace, payload.to_string().as_bytes()))
    }
}

/// A tool set as a Responses-Lite model reads it: one `namespace` tool holding
/// every function, which is what the Codex CLI sends to the ChatGPT backend.
/// An empty set sends no namespace at all, because a namespace with no tools
/// is a 400.
fn lite_tools_json(tools: &[ToolSchema]) -> Value {
    if tools.is_empty() {
        return json!([]);
    }
    let functions: Vec<Value> = tools.iter().map(function_json).collect();
    json!([{ "type": "namespace", "name": "functions", "description": "", "tools": functions }])
}

/// The wire form of one function tool, the same object in the top-level
/// `tools` array and inside a namespace.
fn function_json(t: &ToolSchema) -> Value {
    json!({
        "type": "function",
        "name": t.name,
        "description": t.description,
        "parameters": t.parameters,
        "strict": false,
    })
}

/// The context's messages, one at a time, turned into Responses items.
///
/// The API's `input` is a flat list of items rather than a list of messages,
/// so a message's blocks are walked in order and each one either joins the
/// message item being built or closes it and becomes an item of its own.
struct Wire<'a> {
    caps: Capabilities,
    /// The tool call ids with both a call and a result. Only those two can go
    /// as protocol; a half of a pair goes as text.
    complete: HashSet<&'a str>,
    resolved: &'a media::ResolvedMap,
    ids: &'a ItemIds,
    /// Whether a `Tools` block after the leading run goes in place.
    positional_tools: bool,
    /// The tool set the request has declared so far, against which the next
    /// declaration's additions are read.
    in_force: Vec<ToolSchema>,
    input: Vec<Value>,
    deviations: Vec<Deviation>,
}

impl Wire<'_> {
    fn push(&mut self, msg: &Message) {
        // A system message carries the operator's authority, which this API
        // spells `developer`; everything else that is not the assistant's own
        // output is the user's turn.
        let role = if msg.role == Role::System { "developer" } else { "user" };
        let mut pending: Vec<Value> = Vec::new();

        for (b, block) in msg.content.iter().enumerate() {
            match block {
                ContentBlock::Text { text, sig } if msg.role == Role::Assistant => {
                    // An item id alone is nothing to replay.
                    if text.is_empty() { continue; }
                    self.flush(role, &mut pending);
                    self.input.push(assistant_message_json(text, sig.as_deref()));
                }
                ContentBlock::Text { text, .. } => {
                    if !text.is_empty() {
                        pending.push(json!({ "type": "input_text", "text": text }));
                    }
                }
                ContentBlock::Blob { hash, .. } => {
                    match self.resolved.get(hash) {
                        Some(media::Resolved::Inline { media_type, b64 }) if msg.role != Role::Assistant => {
                            pending.push(self.image_item(media_type, b64));
                        }
                        // A placeholder, a Files-API reference this provider
                        // does not use, a blob that failed to read, or an
                        // image in the assistant's own turn, where this API
                        // takes text alone.
                        resolved => {
                            let text = match resolved {
                                Some(media::Resolved::Placeholder(t)) => t.clone(),
                                _ => block.as_text_or_placeholder(),
                            };
                            self.deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                            if msg.role == Role::Assistant {
                                self.flush(role, &mut pending);
                                self.input.push(assistant_message_json(&text, None));
                            } else {
                                pending.push(json!({ "type": "input_text", "text": text }));
                            }
                        }
                    }
                }
                ContentBlock::Thinking { thinking, replay, model } => {
                    match wire_thinking(msg.role, thinking, replay.as_ref(), model.as_deref()) {
                        WireThinking::Native(item) => {
                            self.flush(role, &mut pending);
                            self.input.push(item);
                        }
                        WireThinking::Text(text) => {
                            self.deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText });
                            if msg.role == Role::Assistant {
                                self.flush(role, &mut pending);
                                self.input.push(assistant_message_json(&text, None));
                            } else {
                                pending.push(json!({ "type": "input_text", "text": text }));
                            }
                        }
                        WireThinking::Drop(reason) => {
                            self.deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason } });
                        }
                    }
                }
                ContentBlock::ToolUse { id, name, input, .. } => {
                    self.flush(role, &mut pending);
                    if self.complete.contains(id.as_str()) {
                        self.input.push(json!({
                            "type": "function_call",
                            "call_id": id,
                            "name": name,
                            "arguments": serde_json::to_string(input).unwrap_or_default(),
                        }));
                    } else {
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolCallDemotedToText });
                        if let Some(text) = block.tool_as_text() {
                            self.input.push(assistant_message_json(&text, None));
                        }
                    }
                }
                ContentBlock::ToolResult { tool_use_id, content, .. } => {
                    self.flush(role, &mut pending);
                    if self.complete.contains(tool_use_id.as_str()) {
                        let output = self.tool_output(msg, b, content);
                        self.input.push(json!({
                            "type": "function_call_output",
                            "call_id": tool_use_id,
                            "output": output,
                        }));
                    } else {
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolResultDemotedToText });
                        if let Some(text) = block.tool_as_text() {
                            self.input.push(json!({
                                "type": "message",
                                "role": "user",
                                "content": [{ "type": "input_text", "text": text }],
                            }));
                        }
                    }
                }
                ContentBlock::Tools { tools } => {
                    if !self.positional_tools {
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolsHoisted });
                        continue;
                    }
                    let added: Vec<ToolSchema> = tools
                        .iter()
                        .filter(|t| !self.in_force.contains(t))
                        .cloned()
                        .collect();
                    self.in_force = tools.clone();
                    if !added.is_empty() {
                        self.flush(role, &mut pending);
                        self.input.push(self.ids.additional_tools(&added));
                    }
                }
                // An error block is a note for the operator, never model input.
                ContentBlock::Error { .. } => {}
                ContentBlock::Unknown(value) => {
                    tracing::debug!("a block of an unknown type was left out of the Codex request: {}", value);
                }
            }
        }

        self.flush(role, &mut pending);
    }

    /// Close the message item being built, if any content reached it.
    fn flush(&mut self, role: &str, pending: &mut Vec<Value>) {
        if pending.is_empty() {
            return;
        }
        self.input.push(json!({
            "type": "message",
            "role": role,
            "content": std::mem::take(pending),
        }));
    }

    /// The `output` of one tool result: a bare string for a text-only result,
    /// and an array of content items when the result carries an image this
    /// model reads.
    fn tool_output(&mut self, msg: &Message, block: usize, content: &[ContentBlock]) -> Value {
        let mut images: Vec<Value> = Vec::new();
        let mut parts: Vec<String> = Vec::new();
        for inner in content {
            match inner {
                ContentBlock::Blob { hash, .. } => match self.resolved.get(hash) {
                    Some(media::Resolved::Inline { media_type, b64 }) => {
                        images.push(self.image_item(media_type, b64));
                    }
                    resolved => {
                        let text = match resolved {
                            Some(media::Resolved::Placeholder(t)) => t.clone(),
                            _ => inner.as_text_or_placeholder(),
                        };
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                        parts.push(text);
                    }
                },
                other => parts.push(other.as_text_or_placeholder()),
            }
        }

        let text = parts.iter().filter(|p| !p.is_empty()).cloned().collect::<Vec<_>>().join("\n");
        if images.is_empty() {
            // The API rejects an empty string, and an empty result still has
            // to read as one.
            return json!(if text.is_empty() { "(empty)" } else { text.as_str() });
        }
        let mut items: Vec<Value> = Vec::new();
        if !text.is_empty() {
            items.push(json!({ "type": "input_text", "text": text }));
        }
        items.extend(images);
        json!(items)
    }

    /// One inline image. A Responses-Lite model takes no `detail`, as the
    /// Codex CLI strips it there.
    fn image_item(&self, media_type: &str, b64: &str) -> Value {
        let mut item = json!({
            "type": "input_image",
            "image_url": format!("data:{};base64,{}", media_type, b64),
        });
        if !self.caps.responses_lite {
            item["detail"] = json!("auto");
        }
        item
    }
}

/// The wire form of one assistant text item. The block's `sig` is the id the
/// API gave the item when it produced it, so replaying it keeps the item's
/// identity across turns; a signature from another provider is not an id here
/// and is left off.
fn assistant_message_json(text: &str, sig: Option<&str>) -> Value {
    let mut item = json!({
        "type": "message",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
        "status": "completed",
    });
    if let Some(id) = sig.filter(|s| s.starts_with("msg_")) {
        item["id"] = json!(id);
    }
    item
}

/// How one thinking block goes to the model.
enum WireThinking {
    /// The reasoning item itself, replayed verbatim.
    Native(Value),
    /// The summary as labeled text; the encrypted item stays home.
    Text(String),
    /// Nothing: no item this model can read and no text to show.
    Drop(DropReason),
}

/// Decide the wire form of a thinking block. An OpenAI reasoning item is
/// replayed to any model of this catalog -- the server decides for itself
/// whether an item from one model still reads on another. A block from Claude
/// or Gemini carries a signature this API cannot read, and thinking inside a
/// user-role message is not the assistant's turn, so both go as text.
fn wire_thinking(
    role: Role,
    thinking: &str,
    replay: Option<&ThinkingReplay>,
    producer: Option<&str>,
) -> WireThinking {
    let as_text = || match projection::thinking_as_text(thinking) {
        Some(text) => WireThinking::Text(text),
        None => WireThinking::Drop(DropReason::TokenAbsent),
    };
    if role != Role::Assistant {
        return as_text();
    }
    let Some(ThinkingReplay::Encrypted(item)) = replay else {
        return as_text();
    };
    if !producer.is_some_and(|p| p.starts_with("gpt-")) {
        return as_text();
    }
    match serde_json::from_str::<Value>(item) {
        Ok(item) => WireThinking::Native(item),
        Err(e) => {
            tracing::warn!("a stored reasoning item is not JSON and was sent as text instead: {}", e);
            as_text()
        }
    }
}

// -- Blob resolution --

/// Capability-aware resolution pass. These models read png/jpeg/webp/gif images
/// inline (as a data-URL), in a user message or inside a tool result, which a
/// live probe on 2026-09-23 confirmed; audio/pdf/video, an unsupported image
/// format, or an over-cap image becomes a surfaced placeholder. The accepted
/// set and the 20 MB cap are OpenAI's documented limits.
const OPENAI_ACCEPTED_IMAGE: &[&str] = &["image/png", "image/jpeg", "image/webp", "image/gif"];
const OPENAI_IMAGE_LIMIT: u64 = 20 * 1024 * 1024;

async fn resolve_blobs(opts: &RequestOptions) -> media::ResolvedMap {
    let mut map = media::ResolvedMap::new();
    for (mime, hash, size) in media::collect_blobs(&opts.messages) {
        // The codex / GPT-5.x models here are natively multimodal for images
        // (vision) but do NOT accept input_audio or input_file; audio/pdf/video
        // are genuinely unsupported, so a placeholder is the correct total result.
        let resolved = if !mime.starts_with("image/") || !OPENAI_ACCEPTED_IMAGE.contains(&mime.as_str()) {
            media::Resolved::Placeholder(format!(
                "[attachment {}, {} - this model can't read it]",
                mime, media::human_size(size)
            ))
        } else if size > OPENAI_IMAGE_LIMIT {
            media::Resolved::Placeholder(format!(
                "[attachment {}, {} - exceeds this model's inline image limit]",
                mime, media::human_size(size)
            ))
        } else {
            match media::read_blob_b64(&opts.blobs, &hash).await {
                Some(b64) => media::Resolved::Inline { media_type: mime.clone(), b64 },
                None => media::Resolved::Placeholder(format!("[missing attachment {}]", mime)),
            }
        };
        map.insert(hash, resolved);
    }
    map
}

// -- SSE interpretation --
//
// The Codex/Responses API sends SSE where the event type is inside the JSON
// payload's `type` field, not in the SSE `event:` line. Our SseInterpreter
// receives these with an empty event_type and must dispatch on the parsed JSON.

struct CodexState {
    /// Currently open block type for tracking start/end boundaries.
    current: Option<CodexBlock>,
    /// Accumulated reasoning summary text for the current thinking block.
    thinking_buf: String,
    /// The full reasoning item JSON, stored for replay as a signature.
    reasoning_item: Option<Value>,
    /// Current function_call partial JSON accumulator.
    tool_json_buf: String,
    /// Usage from response.completed event.
    usage: Usage,
    done: bool,
}

#[derive(Debug)]
enum CodexBlock {
    Reasoning,
    Message,
    /// Keyed by `call_id`. Every provider has an equivalent of that id. The
    /// item's own `fc_` id is dropped at this edge. The API pairs a call with
    /// its output by `call_id` alone and accepts the item back without an
    /// `fc_` id. Both are verified against the live API.
    FunctionCall { call_id: String },
}

impl CodexState {
    fn new() -> Self {
        Self {
            current: None,
            thinking_buf: String::new(),
            reasoning_item: None,
            tool_json_buf: String::new(),
            usage: Usage::default(),
            done: false,
        }
    }

    fn interpret_event(&mut self, data: &str) -> Vec<Result<StreamEvent, ApiError>> {
        if data.is_empty() || data == "[DONE]" {
            return self.finalize();
        }

        let event: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => return Vec::new(), // Silently skip unparseable lines
        };

        let event_type = match event["type"].as_str() {
            Some(t) => t,
            None => return Vec::new(),
        };

        let mut out = Vec::new();

        match event_type {
            // -- Error events --
            "error" | "response.failed" => {
                out.push(Err(ApiError::other(CodexStreamError { event: event.clone() })));
            }

            // -- Item lifecycle --
            "response.output_item.added" => {
                let item = &event["item"];
                let item_type = item["type"].as_str().unwrap_or("");

                match item_type {
                    "reasoning" => {
                        self.finish_current(&mut out);
                        self.current = Some(CodexBlock::Reasoning);
                        self.thinking_buf.clear();
                        self.reasoning_item = None;
                        out.push(Ok(StreamEvent::ThinkingStart));
                    }
                    "message" => {
                        self.finish_current(&mut out);
                        self.current = Some(CodexBlock::Message);
                        out.push(Ok(StreamEvent::TextStart));
                    }
                    "function_call" => {
                        self.finish_current(&mut out);
                        let call_id = item["call_id"].as_str().unwrap_or("").to_string();
                        let name = item["name"].as_str().unwrap_or("").to_string();

                        self.tool_json_buf.clear();
                        // Seed with any arguments already present in the added event
                        if let Some(args) = item["arguments"].as_str() {
                            self.tool_json_buf.push_str(args);
                        }

                        self.current = Some(CodexBlock::FunctionCall { call_id: call_id.clone() });
                        out.push(Ok(StreamEvent::ToolCallStart { id: call_id, name }));
                    }
                    _ => {}
                }
            }

            // -- Reasoning summary streaming --
            "response.reasoning_summary_text.delta" => {
                if let Some(delta) = event["delta"].as_str() {
                    self.thinking_buf.push_str(delta);
                    out.push(Ok(StreamEvent::ThinkingDelta(delta.to_string())));
                }
            }
            "response.reasoning_summary_part.done" => {
                // Part boundary -- add separator so multiple summary parts are readable.
                self.thinking_buf.push_str("\n\n");
                out.push(Ok(StreamEvent::ThinkingDelta("\n\n".to_string())));
            }
            "response.reasoning_summary_part.added" => {
                // No action needed; delta events carry the content.
            }

            // -- Text streaming --
            "response.output_text.delta" => {
                if let Some(delta) = event["delta"].as_str() {
                    out.push(Ok(StreamEvent::TextDelta(delta.to_string())));
                }
            }
            "response.refusal.delta" => {
                // Model refused; surface as text so the user sees it.
                if let Some(delta) = event["delta"].as_str() {
                    out.push(Ok(StreamEvent::TextDelta(delta.to_string())));
                }
            }
            "response.content_part.added" => {
                // Track content parts within a message item (output_text, refusal).
                // No stream event needed; deltas carry the data.
            }

            // -- Function call arguments --
            "response.function_call_arguments.delta" => {
                if let Some(delta) = event["delta"].as_str() {
                    self.tool_json_buf.push_str(delta);
                    if let Some(CodexBlock::FunctionCall { call_id }) = &self.current {
                        out.push(Ok(StreamEvent::ToolCallDelta {
                            id: call_id.clone(),
                            json_fragment: delta.to_string(),
                        }));
                    }
                }
            }
            "response.function_call_arguments.done" => {
                // Final arguments; overwrite buffer with the complete version.
                if let Some(args) = event["arguments"].as_str() {
                    self.tool_json_buf = args.to_string();
                }
            }

            // -- Item done --
            "response.output_item.done" => {
                let item = &event["item"];
                let item_type = item["type"].as_str().unwrap_or("");

                match item_type {
                    "reasoning" => {
                        // Store the full item JSON as the encrypted replay blob.
                        self.reasoning_item = Some(item.clone());
                        let replay = serde_json::to_string(item)
                            .ok()
                            .map(ri::ThinkingReplay::Encrypted);
                        // Only emit ThinkingEnd if we haven't already (via finish_current).
                        if matches!(&self.current, Some(CodexBlock::Reasoning)) {
                            out.push(Ok(StreamEvent::ThinkingEnd { replay }));
                            self.current = None;
                        }
                    }
                    "message" => {
                        let sig = item["id"].as_str().map(|s| s.to_string());
                        if matches!(&self.current, Some(CodexBlock::Message)) {
                            out.push(Ok(StreamEvent::TextEnd { sig }));
                            self.current = None;
                        }
                    }
                    "function_call" => {
                        if let Some(CodexBlock::FunctionCall { call_id }) = &self.current {
                            out.push(Ok(StreamEvent::ToolCallEnd { id: call_id.clone(), sig: None }));
                            self.current = None;
                        }
                    }
                    _ => {}
                }
            }

            // -- Response complete --
            "response.done" | "response.completed" | "response.incomplete" => {
                // Guard: the API may send both event types for the same response.
                if self.done { return out; }

                if let Some(response) = event.get("response") {
                    if let Some(usage) = response.get("usage") {
                        let cached = usage.pointer("/input_tokens_details/cached_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        let input_total = usage["input_tokens"].as_u64().unwrap_or(0);

                        self.usage = Usage {
                            // OpenAI's input_tokens already includes cached tokens,
                            // matching ri's convention (input_tokens = total prompt context).
                            input_tokens: input_total,
                            output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
                            cache_read_tokens: cached,
                            cache_write_tokens: 0,
                            extras: Some(usage.clone()),
                        };
                    }
                }

                self.finish_current(&mut out);
                if event_type == "response.incomplete" || event["response"]["status"].as_str() == Some("incomplete") {
                    let reason = event.pointer("/response/incomplete_details/reason")
                        .and_then(|r| r.as_str())
                        .unwrap_or("none given");
                    tracing::warn!("the response ended incomplete (incomplete reason [{}])", reason);
                    out.push(Ok(StreamEvent::Error(format!(
                        "The response ended before the model finished, so this reply is cut off (incomplete reason [{}])",
                        reason
                    ))));
                }
                let u = &self.usage;
                if u.input_tokens > 0 || u.output_tokens > 0 {
                    out.push(Ok(StreamEvent::Usage(u.clone())));
                }
                out.push(Ok(StreamEvent::Done));
                self.done = true;
            }

            _ => {
                // Unknown event types are silently ignored.
                // The Responses API may add new event types over time.
            }
        }

        out
    }

    fn finish_current(&mut self, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        match self.current.take() {
            Some(CodexBlock::Reasoning) => {
                let replay = self.reasoning_item.take()
                    .and_then(|item| serde_json::to_string(&item).ok())
                    .map(ri::ThinkingReplay::Encrypted);
                out.push(Ok(StreamEvent::ThinkingEnd { replay }));
            }
            Some(CodexBlock::Message) => {
                out.push(Ok(StreamEvent::TextEnd { sig: None }));
            }
            Some(CodexBlock::FunctionCall { call_id }) => {
                out.push(Ok(StreamEvent::ToolCallEnd { id: call_id, sig: None }));
            }
            None => {}
        }
    }

    fn finalize(&mut self) -> Vec<Result<StreamEvent, ApiError>> {
        if self.done { return Vec::new(); }
        let mut out = Vec::new();
        self.finish_current(&mut out);
        let u = &self.usage;
        if u.input_tokens > 0 || u.output_tokens > 0 {
            out.push(Ok(StreamEvent::Usage(u.clone())));
        }
        out.push(Ok(StreamEvent::Done));
        self.done = true;
        out
    }
}

impl SseInterpreter for CodexState {
    fn interpret(&mut self, sse: &SseEvent) -> Vec<Result<StreamEvent, ApiError>> {
        // Codex SSE uses the JSON data payload for event dispatch, not the event: line.
        self.interpret_event(&sse.data)
    }

    fn finish(&mut self) -> Vec<Result<StreamEvent, ApiError>> {
        self.finalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn user(text: &str) -> Message {
        Message::new(Role::User, vec![ContentBlock::text(text)], None)
    }

    fn assistant(blocks: Vec<ContentBlock>) -> Message {
        Message::new(Role::Assistant, blocks, None)
    }

    fn system(blocks: Vec<ContentBlock>) -> Message {
        Message::new(Role::System, blocks, None)
    }

    fn schema(name: &str) -> ToolSchema {
        ToolSchema {
            name: name.into(),
            description: format!("the {name} tool"),
            parameters: json!({ "type": "object", "properties": {}, "required": [] }),
        }
    }

    /// A thinking block as Claude signs one: a signature this API cannot read.
    fn claude_thinking() -> ContentBlock {
        ContentBlock::Thinking {
            thinking: "hm".into(),
            replay: Some(ThinkingReplay::Signature("c2ln".into())),
            model: Some("claude-opus-5-5".into()),
        }
    }

    /// A thinking block as this provider stores one: the whole reasoning item.
    fn own_thinking() -> ContentBlock {
        ContentBlock::Thinking {
            thinking: "planning".into(),
            replay: Some(ThinkingReplay::Encrypted(
                json!({ "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAA" }).to_string(),
            )),
            model: Some("gpt-5.6-sol".into()),
        }
    }

    /// A session that starts with a prompt and one tool, runs a tool round
    /// whose assistant turn carries both a grafted Claude block and the
    /// model's own reasoning, then adds a tool and changes its instructions
    /// mid-way. Narrowing the tools afterwards cannot go in place, so the
    /// whole declaration timeline collapses to the head and is reported.
    fn session() -> Vec<Message> {
        vec![
            system(vec![ContentBlock::text("Be terse."), ContentBlock::tools(vec![schema("read")])]),
            user("go"),
            assistant(vec![
                claude_thinking(),
                own_thinking(),
                ContentBlock::Text { text: "reading".into(), sig: Some("msg_own".into()) },
                ContentBlock::tool_use("t1", "read", json!({ "path": "a" })),
            ]),
            Message::new(Role::User, vec![ContentBlock::tool_result_text("t1", "ok", false, None)], None),
            system(vec![ContentBlock::text("Answer in uppercase."), ContentBlock::tools(vec![schema("read"), schema("exec")])]),
            user("again"),
        ]
    }

    fn projected(model_id: &str, messages: Vec<Message>) -> Projection {
        let model = catalog().into_iter().map(|(m, _)| m).find(|m| m.id == model_id).unwrap();
        let caps = capabilities(model_id).unwrap();
        let dir = std::env::temp_dir().join("ri-codex-projection-test");
        let opts = RequestOptions {
            model,
            messages,
            thinking: ThinkingLevel::Medium,
            max_tokens: None,
            native_tools: false,
            blobs: Arc::new(ri::Blobs::new(dir).unwrap()),
        };
        project(&opts, caps, "conv-1", &media::ResolvedMap::new())
    }

    #[test]
    fn session_that_changes_tools_and_instructions_midway_on_a_lite_body() {
        let p = projected("gpt-5.6-sol", session());
        let body = &p.body;
        assert!(body.get("instructions").is_none(), "a Lite model reads its prompt from input");
        assert!(body.get("tools").is_none(), "a Lite model reads its tools from input");
        assert_eq!(body["parallel_tool_calls"], false);
        assert_eq!(body["reasoning"]["context"], "all_turns");

        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["type"], "additional_tools");
        assert_eq!(input[0]["role"], "developer");
        assert_eq!(input[0]["id"], "at_7e14ffa0-1b68-567a-9a96-709099ea0564");
        assert_eq!(input[0]["tools"][0]["type"], "namespace");
        assert_eq!(input[0]["tools"][0]["name"], "functions");
        assert_eq!(input[0]["tools"][0]["tools"][0]["name"], "read");
        assert_eq!(input[1]["type"], "message");
        assert_eq!(input[1]["role"], "developer");
        assert_eq!(input[1]["content"][0]["text"], "Be terse.");
        assert_eq!(input[2]["role"], "user");
        assert_eq!(input[2]["content"][0]["text"], "go");
        assert_eq!(input[3]["role"], "assistant");
        assert_eq!(input[3]["content"][0]["text"], "[thinking: hm]", "a Claude signature never goes to this API");
        assert_eq!(input[4]["type"], "reasoning", "the model's own item replays verbatim");
        assert_eq!(input[4]["encrypted_content"], "gAAA");
        assert_eq!(input[5]["id"], "msg_own", "the API's own item id replays with the text");
        assert_eq!(input[6]["type"], "function_call");
        assert_eq!(input[6]["call_id"], "t1");
        assert_eq!(input[7]["type"], "function_call_output");
        assert_eq!(input[7]["output"], "ok", "a text-only result stays a bare string");
        assert_eq!(input[8]["role"], "developer");
        assert_eq!(input[8]["content"][0]["text"], "Answer in uppercase.");
        assert_eq!(input[9]["type"], "additional_tools", "the added tool rides in place");
        assert_eq!(input[9]["tools"][0]["tools"][0]["name"], "exec");
        assert_eq!(input[9]["tools"][0]["tools"].as_array().unwrap().len(), 1);
        assert_eq!(input[10]["content"][0]["text"], "again");
        assert_eq!(input.len(), 11);

        let kinds: Vec<&DeviationKind> = p.deviations.iter().map(|d| &d.kind).collect();
        assert_eq!(kinds, vec![&DeviationKind::ThinkingDemotedToText], "{:?}", p.deviations);

        // The same context projected again writes the same head ids, so a
        // retry hits the same prompt cache.
        assert_eq!(projected("gpt-5.6-sol", session()).body["input"][0]["id"], input[0]["id"]);

        let mut narrowed = session();
        narrowed.push(system(vec![ContentBlock::tools(vec![schema("read")])]));
        let p = projected("gpt-5.6-sol", narrowed);
        let input = p.body["input"].as_array().unwrap();
        assert_eq!(input[0]["tools"][0]["tools"].as_array().unwrap().len(), 1, "the head carries the set in force");
        assert!(!input.iter().skip(1).any(|i| i["type"] == "additional_tools"), "no declaration rides in place");
        let hoisted = p.deviations.iter().filter(|d| d.kind == DeviationKind::ToolsHoisted).count();
        assert_eq!(hoisted, 2, "both later declarations are reported: {:?}", p.deviations);
    }

    #[test]
    fn session_that_changes_tools_and_instructions_midway_on_a_standard_body() {
        let p = projected("gpt-5.5", session());
        let body = &p.body;
        assert_eq!(body["instructions"], "Be terse.");
        assert_eq!(body["tools"].as_array().unwrap().len(), 2, "the set in force goes at the head");
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][1]["name"], "exec");
        assert_eq!(body["parallel_tool_calls"], true);
        assert!(body["reasoning"].get("context").is_none(), "only a Lite model carries every turn's reasoning");
        assert_eq!(body["reasoning"]["effort"], "medium");

        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["content"][0]["text"], "go", "no head items live in input here");
        assert_eq!(input[1]["content"][0]["text"], "[thinking: hm]");
        assert_eq!(input[2]["type"], "reasoning");
        assert_eq!(input[5]["type"], "function_call_output");
        assert_eq!(input[6]["role"], "developer", "a later system message still goes in place");
        assert_eq!(input[6]["content"][0]["text"], "Answer in uppercase.");
        assert!(!input.iter().any(|i| i["type"] == "additional_tools"));

        let kinds: Vec<&DeviationKind> = p.deviations.iter().map(|d| &d.kind).collect();
        assert!(kinds.contains(&&DeviationKind::ThinkingDemotedToText));
        assert_eq!(kinds.iter().filter(|k| ***k == DeviationKind::ToolsHoisted).count(), 1);
    }
}
