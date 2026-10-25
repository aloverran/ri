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
//   - Reasoning is encrypted. A thinking block keeps the summary as its text
//     and the item's id and `encrypted_content` in its OpenAI facet, and a
//     later request to this API rebuilds the item from them
//   - SSE events carry their type inside the JSON `data` payload, not in `event:`

use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use async_trait::async_trait;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;
use uuid::Uuid;

use ri::{
    ApiError, AuthMethod, BlockKind, ContentBlock, Deviation, DeviationKind, DropReason, EventStream, Facet,
    HasMeta, LlmProvider, Message, Model, ModelCost, RequestOptions, Role, Side, StopReason, StreamEvent,
    ThinkingLevel, ToolSchema, Usage,
};
use crate::sse::{self, SseEvent, SseInterpreter};
use crate::creds::{self, Credentials};
use crate::json_difference::find_json_difference;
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
        Ok(Box::pin(made_before_sending.chain(sse::drive_sse_stream(bytes, CodexState::new(&opts.model.id)))))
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
        .filter_map(|b| match &b.kind {
            BlockKind::Tools { tools } => Some(tools),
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

        for (block_index, block) in projection::join_foreign_text_runs::<OpenAIBlockFacet>(msg) {
            let block = block.as_ref();
            let facet = projection::read_facet::<OpenAIBlockFacet>(block, &msg.id, block_index);
            match &block.kind {
                BlockKind::Text { text } if msg.role == Role::Assistant => {
                    // An item id alone is nothing to send back.
                    if text.is_empty() { continue; }
                    if let Some(item) = self.build_item_for_request(block, facet.as_ref(), msg, block_index) {
                        self.flush(role, &mut pending);
                        self.input.push(item);
                    }
                }
                BlockKind::Text { text } => {
                    if !text.is_empty() {
                        pending.push(json!({ "type": "input_text", "text": text }));
                    }
                }
                BlockKind::Blob { hash, .. } => {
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
                            self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                            if msg.role == Role::Assistant {
                                self.flush(role, &mut pending);
                                self.input.push(assistant_message_json(&text));
                            } else {
                                pending.push(json!({ "type": "input_text", "text": text }));
                            }
                        }
                    }
                }
                BlockKind::Thinking { thinking } => match check_thinking_is_readable(msg.role, facet.as_ref()) {
                    Ok(()) => {
                        if let Some(item) = self.build_item_for_request(block, facet.as_ref(), msg, block_index) {
                            self.flush(role, &mut pending);
                            self.input.push(item);
                        }
                    }
                    Err(reason) => match projection::thinking_as_text(thinking) {
                        Some(text) => {
                            self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText });
                            if msg.role == Role::Assistant {
                                self.flush(role, &mut pending);
                                self.input.push(assistant_message_json(&text));
                            } else {
                                pending.push(json!({ "type": "input_text", "text": text }));
                            }
                        }
                        None => {
                            self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason } });
                        }
                    },
                },
                BlockKind::ToolUse { id, .. } => {
                    self.flush(role, &mut pending);
                    if self.complete.contains(id.as_str()) {
                        if let Some(item) = self.build_item_for_request(block, facet.as_ref(), msg, block_index) {
                            self.input.push(item);
                        }
                    } else {
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ToolCallDemotedToText });
                        if let Some(text) = block.tool_as_text() {
                            self.input.push(assistant_message_json(&text));
                        }
                    }
                }
                BlockKind::ToolResult { tool_use_id, content, .. } => {
                    self.flush(role, &mut pending);
                    if self.complete.contains(tool_use_id.as_str()) {
                        let output = self.tool_output(msg, block_index, content);
                        self.input.push(json!({
                            "type": "function_call_output",
                            "call_id": tool_use_id,
                            "output": output,
                        }));
                    } else {
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ToolResultDemotedToText });
                        if let Some(text) = block.tool_as_text() {
                            self.input.push(json!({
                                "type": "message",
                                "role": "user",
                                "content": [{ "type": "input_text", "text": text }],
                            }));
                        }
                    }
                }
                BlockKind::Tools { tools } => {
                    if !self.positional_tools {
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ToolsHoisted });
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
                // No server tool is declared on this API, so every server
                // call is another API's and goes as text.
                BlockKind::ServerCall { name, input, output, is_error } => {
                    let text = projection::server_call_as_text(name, input.as_ref(), output.as_ref(), *is_error);
                    self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ServerCallDemotedToText });
                    if msg.role == Role::Assistant {
                        self.flush(role, &mut pending);
                        self.input.push(assistant_message_json(&text));
                    } else {
                        pending.push(json!({ "type": "input_text", "text": text }));
                    }
                }
                BlockKind::UnparsedBlock { .. } if msg.role == Role::Assistant && facet.is_some() => {
                    if let Some(item) = self.build_item_for_request(block, facet.as_ref(), msg, block_index) {
                        self.flush(role, &mut pending);
                        self.input.push(item);
                    }
                }
                BlockKind::UnparsedBlock { .. } => {
                    self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::UnparsedBlockDropped });
                }
                // An error block is a note for the operator, never model input.
                BlockKind::Error { .. } => {}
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

    /// The item for one block as this request sends it. A block whose facet
    /// records a rebuild difference is reported, because the form sent is
    /// ri's rebuild and not what the API sent. A thinking block whose text no
    /// longer splits into the summary parts its facet records, as after an
    /// edit, goes back with its text as one summary part, or none when the
    /// text is empty.
    fn build_item_for_request(
        &mut self,
        block: &ContentBlock,
        facet: Option<&OpenAIBlockFacet>,
        msg: &Message,
        block_index: usize,
    ) -> Option<Value> {
        if let (BlockKind::Thinking { thinking }, Some(facet)) = (&block.kind, facet) {
            if split_summary(thinking, &facet.summary_part_byte_lengths).is_none() {
                tracing::warn!(
                    "Block [{}] of message [{}] no longer splits into the summary parts its OpenAI facet records, \
                     so its text goes back as one summary part",
                    block_index, msg.id
                );
            }
        }
        let mut item = build_item(&block.kind, facet)?;
        limit_to_confirmed_fields(&mut item);
        if facet.is_some_and(|f| f.rebuild_difference.is_some()) {
            self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlockChangedByRebuild });
        }
        Some(item)
    }

    /// The `output` of one tool result: a bare string for a text-only result,
    /// and an array of content items when the result carries an image this
    /// model reads.
    fn tool_output(&mut self, msg: &Message, block_index: usize, content: &[ContentBlock]) -> Value {
        let mut images: Vec<Value> = Vec::new();
        let mut parts: Vec<String> = Vec::new();
        for inner in content {
            match &inner.kind {
                BlockKind::Blob { hash, .. } => match self.resolved.get(hash) {
                    Some(media::Resolved::Inline { media_type, b64 }) => {
                        images.push(self.image_item(media_type, b64));
                    }
                    resolved => {
                        let text = match resolved {
                            Some(media::Resolved::Placeholder(t)) => t.clone(),
                            _ => inner.as_text_or_placeholder(),
                        };
                        self.deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                        parts.push(text);
                    }
                },
                _ => parts.push(inner.as_text_or_placeholder()),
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

/// Whether a thinking block can go to this API as the reasoning item it was,
/// and the reason when it cannot. It can when it sits in an assistant message
/// and its OpenAI facet holds the item's `encrypted_content`, which carries
/// the reasoning itself. The item goes to any model of this catalog: the
/// server decides for itself whether an item from one model still reads on
/// another. A block from Claude or Gemini has no OpenAI facet, and thinking
/// inside a user-role message is not the assistant's turn, so both go as text.
fn check_thinking_is_readable(role: Role, facet: Option<&OpenAIBlockFacet>) -> Result<(), DropReason> {
    if role != Role::Assistant || !facet.is_some_and(|f| f.encrypted_content.is_some()) {
        return Err(DropReason::TokenAbsent);
    }
    Ok(())
}

/// Limit a rebuilt item to the form requests have always sent, which the
/// live API is confirmed to accept: a message goes as `completed` and without
/// its `phase`, and a function call without its `id`, `status`, and
/// `namespace`, because the API pairs a call with its output by `call_id`
/// alone. The API reference and the Codex CLI send these fields back, and
/// the reference asks for `phase` on gpt-5.3-codex and later, but no request
/// carrying them has run against this account's backend.
fn limit_to_confirmed_fields(item: &mut Value) {
    let Some(fields) = item.as_object_mut() else { return };
    match fields.get("type").and_then(Value::as_str) {
        Some("message") => {
            fields.remove("phase");
            fields.insert("status".into(), json!("completed"));
        }
        Some("function_call") => {
            for key in ["id", "status", "namespace"] {
                fields.remove(key);
            }
        }
        _ => {}
    }
}

/// The data of a Responses item that ri's block kinds do not hold, stored on
/// the block under `openai-responses`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OpenAIBlockFacet {
    /// The model that served the reply, as `response.created` names it, or
    /// the requested model when it names none.
    model: String,
    /// The item's `id`: `rs_` for reasoning, `msg_` for a message, and `fc_`
    /// for a function call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    /// The item's `status`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    status: Option<String>,
    /// A reasoning item's `encrypted_content`, which holds the reasoning
    /// itself. A later request cannot send the item back without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    encrypted_content: Option<String>,
    /// The length in UTF-8 bytes of each part of a reasoning item's
    /// `summary`, in order. The block's text joins the parts with a blank
    /// line, and a part may hold blank lines of its own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    summary_part_byte_lengths: Vec<usize>,
    /// A message's `phase`: `commentary` or `final_answer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    phase: Option<String>,
    /// A function call's `namespace`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    namespace: Option<String>,
    /// How ri's rebuild of the item differed from what the API sent, one
    /// difference per line. Each request that sends the rebuild reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rebuild_difference: Option<String>,
}

impl Facet for OpenAIBlockFacet {
    const KEY: &'static str = "openai-responses";
}

impl OpenAIBlockFacet {
    /// A facet that records only the model that served the reply.
    fn new(model: &str) -> Self {
        Self {
            model: model.to_string(),
            id: None,
            status: None,
            encrypted_content: None,
            summary_part_byte_lengths: Vec::new(),
            phase: None,
            namespace: None,
            rebuild_difference: None,
        }
    }
}

/// The text between two summary parts of a reasoning item in a thinking
/// block's text.
const SUMMARY_PART_SEPARATOR: &str = "\n\n";

/// Read one finished Responses item into ri's kind and the OpenAI facet. An
/// item of a type ri does not read is kept whole as an unparsed block. A reasoning item's text is its
/// summary parts joined with a blank line. A message's text is the text of
/// its content parts run together, a refusal's included, so a message with
/// more than one part does not rebuild and the rebuild check reports it.
/// Function call arguments that are not JSON become an error object in
/// their place.
fn parse_item(item: &Value, served_model: &str) -> (BlockKind, OpenAIBlockFacet) {
    let facet = OpenAIBlockFacet {
        id: item["id"].as_str().map(String::from),
        status: item["status"].as_str().map(String::from),
        ..OpenAIBlockFacet::new(served_model)
    };
    match item["type"].as_str().unwrap_or("") {
        "reasoning" => {
            let parts: Vec<&str> = item["summary"]
                .as_array()
                .map(|parts| parts.iter().map(|part| part["text"].as_str().unwrap_or("")).collect())
                .unwrap_or_default();
            let facet = OpenAIBlockFacet {
                encrypted_content: item["encrypted_content"].as_str().map(String::from),
                summary_part_byte_lengths: parts.iter().map(|part| part.len()).collect(),
                ..facet
            };
            (BlockKind::Thinking { thinking: parts.join(SUMMARY_PART_SEPARATOR) }, facet)
        }
        "message" => {
            let text: String = item["content"]
                .as_array()
                .map(|parts| {
                    parts.iter().map(|part| part["text"].as_str().or(part["refusal"].as_str()).unwrap_or("")).collect()
                })
                .unwrap_or_default();
            let facet = OpenAIBlockFacet { phase: item["phase"].as_str().map(String::from), ..facet };
            (BlockKind::Text { text }, facet)
        }
        "function_call" => {
            let arguments = item["arguments"].as_str().unwrap_or("");
            let input = serde_json::from_str::<Value>(arguments)
                .unwrap_or_else(|_| json!({ "error": "Invalid JSON from model", "partial": arguments }));
            let kind = BlockKind::ToolUse {
                id: item["call_id"].as_str().unwrap_or("").to_string(),
                name: item["name"].as_str().unwrap_or("").to_string(),
                input,
            };
            let facet = OpenAIBlockFacet { namespace: item["namespace"].as_str().map(String::from), ..facet };
            (kind, facet)
        }
        _ => (BlockKind::UnparsedBlock { original_json: item.clone() }, OpenAIBlockFacet::new(served_model)),
    }
}

/// The Responses item for a block of a kind the API sends, built from the
/// kind and the OpenAI facet, or `None` for a kind the API never sends. An
/// unparsed block is the item as the API sent it.
/// Projection builds what it sends from this form, and the rebuild check
/// compares it with what the API sent, so the two cannot drift apart.
fn build_item(kind: &BlockKind, facet: Option<&OpenAIBlockFacet>) -> Option<Value> {
    let mut item = match kind {
        BlockKind::Text { text } => {
            let mut item = assistant_message_json(text);
            if let Some(phase) = facet.and_then(|f| f.phase.as_ref()) {
                item["phase"] = json!(phase);
            }
            item
        }
        BlockKind::Thinking { thinking } => {
            let byte_lengths = facet.map(|f| f.summary_part_byte_lengths.as_slice()).unwrap_or_default();
            let parts = split_summary(thinking, byte_lengths)
                .unwrap_or_else(|| if thinking.is_empty() { Vec::new() } else { vec![thinking.as_str()] });
            let summary: Vec<Value> = parts.iter().map(|part| json!({ "type": "summary_text", "text": part })).collect();
            let mut item = json!({ "type": "reasoning", "summary": summary, "content": [] });
            if let Some(encrypted_content) = facet.and_then(|f| f.encrypted_content.as_ref()) {
                item["encrypted_content"] = json!(encrypted_content);
            }
            item
        }
        BlockKind::ToolUse { id, name, input } => {
            let mut item = json!({
                "type": "function_call",
                "call_id": id,
                "name": name,
                "arguments": serde_json::to_string(input).unwrap_or_default(),
            });
            if let Some(namespace) = facet.and_then(|f| f.namespace.as_ref()) {
                item["namespace"] = json!(namespace);
            }
            item
        }
        BlockKind::UnparsedBlock { original_json } => return Some(original_json.clone()),
        BlockKind::Tools { .. } | BlockKind::Blob { .. } | BlockKind::ToolResult { .. } | BlockKind::Error { .. }
        | BlockKind::ServerCall { .. } => return None,
    };
    if let Some(id) = facet.and_then(|f| f.id.as_ref()) {
        item["id"] = json!(id);
    }
    if let Some(status) = facet.and_then(|f| f.status.as_ref()) {
        item["status"] = json!(status);
    }
    Some(item)
}

/// Split a thinking block's text into the summary parts its facet records,
/// or `None` when the lengths do not fit the text, as after an edit.
fn split_summary<'a>(text: &'a str, byte_lengths: &[usize]) -> Option<Vec<&'a str>> {
    let mut parts = Vec::with_capacity(byte_lengths.len());
    let mut rest = text;
    for (part_index, &length) in byte_lengths.iter().enumerate() {
        if part_index > 0 {
            rest = rest.strip_prefix(SUMMARY_PART_SEPARATOR)?;
        }
        parts.push(rest.get(..length)?);
        rest = &rest[length..];
    }
    rest.is_empty().then_some(parts)
}

/// One assistant text item as this API reads it back.
fn assistant_message_json(text: &str) -> Value {
    json!({
        "type": "message",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
        "status": "completed",
    })
}

/// Bring an item the API sent to the form ri rebuilds, where the two differ
/// only in how they write the same thing: a null field is no field, the
/// output-only fields `created_by`, `logprobs`, and `obfuscation` are left
/// out, a direct `caller` is the default, a reasoning item without `content`
/// has an empty one, a message without `status` is `completed`, and function
/// call arguments are compared as the JSON they hold, so ri's spacing and key
/// order stand for the model's.
fn normalize_item(item: &mut Value) {
    const OUTPUT_ONLY_FIELDS: [&str; 3] = ["created_by", "logprobs", "obfuscation"];
    let Some(fields) = item.as_object_mut() else { return };
    fields.retain(|key, value| !value.is_null() && !OUTPUT_ONLY_FIELDS.contains(&key.as_str()));
    if fields.get("caller") == Some(&json!({ "type": "direct" })) {
        fields.remove("caller");
    }
    match fields.get("type").and_then(Value::as_str) {
        Some("reasoning") => {
            fields.entry("content").or_insert_with(|| json!([]));
        }
        Some("message") => {
            fields.entry("status").or_insert_with(|| json!("completed"));
        }
        _ => {}
    }
    for list in ["content", "summary"] {
        if let Some(parts) = fields.get_mut(list).and_then(Value::as_array_mut) {
            for part in parts.iter_mut().filter_map(Value::as_object_mut) {
                for key in OUTPUT_ONLY_FIELDS {
                    part.remove(key);
                }
            }
        }
    }
    let arguments = fields.get("arguments").and_then(Value::as_str).and_then(|a| serde_json::from_str::<Value>(a).ok());
    if let Some(arguments) = arguments {
        fields.insert("arguments".into(), Value::String(arguments.to_string()));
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
//
// Each item's finished form arrives whole in `response.output_item.done`, and
// each block is built from that form. The deltas before it only stream the
// item live, and they leave a partial block if the stream breaks first.

/// The event types of the items ri does not read, and of audio output, which
/// ri never asks for. Each such item arrives whole as an unparsed block and
/// warns when it finishes, so its events need no warning of their own.
const UNREAD_ITEM_EVENT_PREFIXES: &[&str] = &[
    "response.custom_tool_call_input.",
    "response.shell_call_command.",
    "response.shell_call_output_content.",
    "response.web_search_call.",
    "response.file_search_call.",
    "response.code_interpreter_call.",
    "response.code_interpreter_call_code.",
    "response.image_generation_call.",
    "response.mcp_list_tools.",
    "response.mcp_call.",
    "response.mcp_call_arguments.",
    "response.compaction.",
    "response.audio.",
];

struct CodexState {
    /// The item ri streams live events for. The API sends one item at a
    /// time; an item it starts while another is streaming arrives whole.
    streaming_item: Option<StreamingItem>,
    /// The blocks of items that finished while another item was streaming,
    /// held until that item finishes so the blocks stay one at a time and in
    /// order.
    held_blocks: Vec<ContentBlock>,
    requested_model: String,
    /// The model serving the reply, once `response.created` names it.
    served_model: Option<String>,
    /// Usage from the terminal event.
    usage: Usage,
    done: bool,
}

struct StreamingItem {
    /// The item's `output_index`, when the API sends one.
    output_index: Option<u64>,
    kind: StreamingItemKind,
}

enum StreamingItemKind {
    Reasoning,
    Message,
    /// The call's `call_id`, which becomes the id of its block.
    FunctionCall { call_id: String },
}

impl CodexState {
    fn new(requested_model: &str) -> Self {
        Self {
            streaming_item: None,
            held_blocks: Vec::new(),
            requested_model: requested_model.to_string(),
            served_model: None,
            usage: Usage::default(),
            done: false,
        }
    }

    /// The model the reply's blocks record: the served model, or the
    /// requested model when `response.created` named none.
    fn served_or_requested_model(&self) -> &str {
        self.served_model.as_deref().unwrap_or(&self.requested_model)
    }

    fn interpret_event(&mut self, data: &str) -> Vec<Result<StreamEvent, ApiError>> {
        if data.is_empty() {
            return Vec::new();
        }
        if data == "[DONE]" {
            return self.finalize();
        }

        let event: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("OpenAI sent a stream event that is not JSON, so ri skips it: {}", e);
                return Vec::new();
            }
        };
        let Some(event_type) = event["type"].as_str() else {
            tracing::warn!("OpenAI sent a stream event without a type, so ri skips it: {}", event);
            return Vec::new();
        };

        let mut out = Vec::new();
        match event_type {
            "error" | "response.failed" => {
                out.push(Err(ApiError::other(CodexStreamError { event: event.clone() })));
                self.done = true;
            }
            "response.created" => self.record_served_model(&event),
            "response.output_item.added" => self.open_item(&event, &mut out),
            "response.output_item.done" => self.close_item(&event, &mut out),

            "response.reasoning_summary_part.added" => {
                // The block's text joins summary parts with a blank line, so
                // the live text and a partial block read the same way.
                let is_later_part = event["summary_index"].as_u64().is_some_and(|i| i > 0);
                if is_later_part && matches!(self.streaming_item_kind(&event), Some(StreamingItemKind::Reasoning)) {
                    out.push(Ok(StreamEvent::ThinkingDelta(SUMMARY_PART_SEPARATOR.to_string())));
                }
            }
            "response.reasoning_summary_text.delta" => {
                if let (Some(StreamingItemKind::Reasoning), Some(delta)) = (self.streaming_item_kind(&event), event["delta"].as_str()) {
                    out.push(Ok(StreamEvent::ThinkingDelta(delta.to_string())));
                }
            }
            "response.output_text.delta" | "response.refusal.delta" => {
                if let (Some(StreamingItemKind::Message), Some(delta)) = (self.streaming_item_kind(&event), event["delta"].as_str()) {
                    out.push(Ok(StreamEvent::TextDelta(delta.to_string())));
                }
            }
            "response.function_call_arguments.delta" => {
                if let (Some(StreamingItemKind::FunctionCall { call_id }), Some(delta)) = (self.streaming_item_kind(&event), event["delta"].as_str()) {
                    out.push(Ok(StreamEvent::ToolCallDelta { id: call_id.clone(), json_fragment: delta.to_string() }));
                }
            }

            "response.done" | "response.completed" | "response.incomplete" => self.complete_response(&event, event_type, &mut out),

            // Events that carry nothing ri reads, or that say again what
            // `response.output_item.done` or the terminal event says whole.
            "response.queued"
            | "response.in_progress"
            | "response.metadata"
            | "response.content_part.added"
            | "response.content_part.done"
            | "response.output_text.done"
            | "response.output_text.annotation.added"
            | "response.refusal.done"
            | "response.reasoning_summary_part.done"
            | "response.reasoning_summary_text.done"
            | "response.reasoning_text.delta"
            | "response.reasoning_text.done"
            | "response.function_call_arguments.done" => {}
            other if UNREAD_ITEM_EVENT_PREFIXES.iter().any(|prefix| other.starts_with(prefix)) => {}
            other => {
                tracing::warn!("OpenAI sent a stream event of unknown type [{}], which ri skips", other);
            }
        }

        out
    }

    fn record_served_model(&mut self, event: &Value) {
        let Some(served) = event["response"]["model"].as_str() else { return };
        if served != self.requested_model {
            tracing::warn!(
                "OpenAI served the reply with [{}] instead of the requested [{}], so the reply's blocks record [{}]",
                served, self.requested_model, served
            );
        }
        self.served_model = Some(served.to_string());
    }

    /// The kind of the streaming item, when the event belongs to it: the
    /// event names the item's `output_index`, or neither names one.
    fn streaming_item_kind(&self, event: &Value) -> Option<&StreamingItemKind> {
        let item = self.streaming_item.as_ref()?;
        (item.output_index == event["output_index"].as_u64()).then_some(&item.kind)
    }

    /// Start the live events of an item the API opens. An item of a type ri
    /// does not read starts nothing, and an item the API opens while another
    /// is streaming arrives whole when it finishes.
    fn open_item(&mut self, event: &Value, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        let item = &event["item"];
        let item_type = item["type"].as_str().unwrap_or("");
        let kind = match item_type {
            "reasoning" => StreamingItemKind::Reasoning,
            "message" => StreamingItemKind::Message,
            "function_call" => StreamingItemKind::FunctionCall { call_id: item["call_id"].as_str().unwrap_or("").to_string() },
            _ => return,
        };
        if self.streaming_item.is_some() {
            tracing::warn!(
                "OpenAI opened a [{}] item while another item was still streaming, so ri takes the new item whole when it finishes",
                item_type
            );
            return;
        }
        match &kind {
            StreamingItemKind::Reasoning => out.push(Ok(StreamEvent::ThinkingStart)),
            StreamingItemKind::Message => out.push(Ok(StreamEvent::TextStart)),
            StreamingItemKind::FunctionCall { call_id } => {
                let name = item["name"].as_str().unwrap_or("").to_string();
                out.push(Ok(StreamEvent::ToolCallStart { id: call_id.clone(), name }));
                if let Some(arguments) = item["arguments"].as_str().filter(|a| !a.is_empty()) {
                    out.push(Ok(StreamEvent::ToolCallDelta { id: call_id.clone(), json_fragment: arguments.to_string() }));
                }
            }
        }
        self.streaming_item = Some(StreamingItem { output_index: event["output_index"].as_u64(), kind });
    }

    /// End an item the API has finished by sending its block. A function call
    /// the API closes with a status other than `completed` was cut off, so its
    /// block is the error block for an unfinished call and the call never
    /// runs.
    fn close_item(&mut self, event: &Value, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        let item = &event["item"];
        let is_unfinished_call = item["type"] == "function_call" && item["status"].as_str().is_some_and(|s| s != "completed");
        let block = if is_unfinished_call {
            ContentBlock::error_for_unfinished_tool_call(
                item["call_id"].as_str().unwrap_or(""),
                item["name"].as_str().unwrap_or(""),
                item["arguments"].as_str().unwrap_or(""),
            )
        } else {
            self.finish_item(item)
        };
        if self.streaming_item_kind(event).is_some() {
            self.streaming_item = None;
            out.push(Ok(StreamEvent::BlockEnd(block)));
            out.extend(self.held_blocks.drain(..).map(|b| Ok(StreamEvent::BlockEnd(b))));
        } else if self.streaming_item.is_some() {
            self.held_blocks.push(block);
        } else {
            out.push(Ok(StreamEvent::BlockEnd(block)));
        }
    }

    /// Turn an item the API has finished into ri's block, and check that the
    /// block rebuilds into what the API sent. A difference is logged and
    /// recorded in the facet. An item of a type ri does not read warns, and
    /// its block holds the item whole.
    fn finish_item(&self, item: &Value) -> ContentBlock {
        let mut item = item.clone();
        normalize_item(&mut item);
        let (kind, mut facet) = parse_item(&item, self.served_or_requested_model());
        if matches!(kind, BlockKind::UnparsedBlock { .. }) {
            tracing::warn!(
                "OpenAI sent a [{}] item, which ri keeps whole, and only OpenAI reads it back",
                item["type"].as_str().unwrap_or("")
            );
        }
        let rebuilt_item = build_item(&kind, Some(&facet)).unwrap_or(Value::Null);
        if let Some(difference) = find_json_difference(&item, &rebuilt_item) {
            tracing::warn!(
                "OpenAI sent a [{}] item that ri does not rebuild exactly, so later requests send ri's form. \
                 Each line compares what OpenAI sent (expected) with ri's form (found):\n{}",
                item["type"].as_str().unwrap_or(""), difference
            );
            facet.rebuild_difference = Some(difference);
        }
        let mut block = ContentBlock::from(kind);
        if let Err(e) = block.set_facet(&facet) {
            tracing::error!(
                "ri could not store the OpenAI facet of a [{}] item: {}",
                item["type"].as_str().unwrap_or(""), e
            );
        }
        block
    }

    fn complete_response(&mut self, event: &Value, event_type: &str, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        // Guard: the API may send both event types for the same response.
        if self.done { return; }

        if let Some(usage) = event.pointer("/response/usage") {
            let cached = usage.pointer("/input_tokens_details/cached_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            self.usage = Usage {
                // OpenAI's input_tokens already includes cached tokens,
                // matching ri's convention (input_tokens = total prompt context).
                input_tokens: usage["input_tokens"].as_u64().unwrap_or(0),
                output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
                cache_read_tokens: cached,
                cache_write_tokens: 0,
                extras: Some(usage.clone()),
            };
        }

        let status = event["response"]["status"].as_str()
            .unwrap_or(if event_type == "response.incomplete" { "incomplete" } else { "completed" });
        let stop_reason = match status {
            "completed" => StopReason::EndTurn,
            "incomplete" => {
                let reason = event.pointer("/response/incomplete_details/reason").and_then(Value::as_str).unwrap_or("");
                match reason {
                    "max_output_tokens" => {
                        tracing::info!("the response reached its output token limit, so the reply is cut off");
                        StopReason::MaxTokens
                    }
                    // An error event closes the partial block of an item
                    // still streaming, so the reply keeps what streamed of it,
                    // ahead of any held block.
                    "content_filter" => {
                        tracing::warn!("OpenAI's content filter stopped the response");
                        out.push(Ok(StreamEvent::Error(
                            "OpenAI's content filter stopped the response, so this reply is cut off (incomplete reason [content_filter])".into(),
                        )));
                        StopReason::Refusal
                    }
                    other => {
                        tracing::warn!("the response ended incomplete for a reason ri does not know [{}]", other);
                        StopReason::Unrecognized(other.to_string())
                    }
                }
            }
            other => {
                tracing::warn!("the response ended with a status ri does not know [{}]", other);
                StopReason::Unrecognized(other.to_string())
            }
        };
        // The API finishes every item before it ends the response, even one
        // it cuts off, so an item still streaming here is a broken stream.
        // The error event closes its partial block ahead of the held blocks.
        if self.streaming_item.is_some() && stop_reason != StopReason::Refusal {
            tracing::warn!("OpenAI ended the response before it finished the item it was streaming");
            out.push(Ok(StreamEvent::Error(
                "OpenAI ended the response before it finished an item, so that item is cut off".into(),
            )));
        }
        if self.served_model.is_none() {
            tracing::warn!(
                "OpenAI named no model in its reply, so the reply's blocks record the requested model [{}]",
                self.requested_model
            );
        }
        self.end_response(Some(stop_reason), out);
    }

    /// End a stream that stopped before a terminal event. The Responses API
    /// always ends a response with one, so the reply may be missing content;
    /// an error event says so, and closes the partial block of an item still
    /// streaming.
    fn finalize(&mut self) -> Vec<Result<StreamEvent, ApiError>> {
        let mut out = Vec::new();
        if !self.done {
            tracing::warn!("the stream ended before OpenAI completed the response");
            out.push(Ok(StreamEvent::Error(
                "The stream ended before OpenAI completed the response, so this reply may be cut off".into(),
            )));
            self.end_response(None, &mut out);
        }
        out
    }

    /// Send the blocks the reply still holds and end it, with the stop reason
    /// when the API named one. A block is held only while an item streams,
    /// and an item still streaming here was closed by an error event first,
    /// so the held blocks follow its partial block.
    fn end_response(&mut self, stop_reason: Option<StopReason>, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        self.streaming_item = None;
        out.extend(self.held_blocks.drain(..).map(|b| Ok(StreamEvent::BlockEnd(b))));
        if let Some(stop_reason) = stop_reason {
            out.push(Ok(StreamEvent::StopReason(stop_reason)));
        }
        let u = &self.usage;
        if u.input_tokens > 0 || u.output_tokens > 0 {
            out.push(Ok(StreamEvent::Usage(u.clone())));
        }
        out.push(Ok(StreamEvent::Done));
        self.done = true;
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

    const SERVED: &str = "gpt-6-astra";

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

    fn attach_openai_facet(mut block: ContentBlock, facet: OpenAIBlockFacet) -> ContentBlock {
        block.set_facet(&facet).unwrap();
        block
    }

    fn facet(block: &ContentBlock) -> OpenAIBlockFacet {
        block.facet::<OpenAIBlockFacet>().expect("the block has an OpenAI facet").unwrap()
    }

    /// The facet of a block the model made, before any item field is set.
    fn openai_facet(model: &str) -> OpenAIBlockFacet {
        OpenAIBlockFacet {
            model: model.into(),
            id: None,
            status: None,
            encrypted_content: None,
            summary_part_byte_lengths: Vec::new(),
            phase: None,
            namespace: None,
            rebuild_difference: None,
        }
    }

    /// A thinking block as Claude signs one: a facet this API cannot read.
    fn claude_thinking() -> ContentBlock {
        let mut block = ContentBlock::thinking("hm");
        block.meta = Some(json!({ "anthropic-messages": { "model": "claude-opus-5-5", "signature": "c2ln" } }));
        block
    }

    /// A thinking block as this provider stores one: the summary as text,
    /// and the item's id and encrypted content in the facet.
    fn openai_thinking() -> ContentBlock {
        attach_openai_facet(ContentBlock::thinking("planning"), OpenAIBlockFacet {
            id: Some("rs_1".into()),
            encrypted_content: Some("gAAA".into()),
            summary_part_byte_lengths: vec![8],
            ..openai_facet("gpt-5.6-sol")
        })
    }

    /// A session that starts with a prompt and one tool, runs a tool round
    /// whose assistant turn carries both a grafted Claude block and the
    /// model's own reasoning, then adds a tool and changes its instructions
    /// mid-way. Narrowing the tools afterwards cannot go in place, so the
    /// whole declaration timeline collapses to the head and is reported.
    fn session() -> Vec<Message> {
        let openai_text = attach_openai_facet(ContentBlock::text("reading"), OpenAIBlockFacet {
            id: Some("msg_own".into()),
            ..openai_facet("gpt-5.6-sol")
        });
        vec![
            system(vec![ContentBlock::text("Be terse."), ContentBlock::tools(vec![schema("read")])]),
            user("go"),
            assistant(vec![
                claude_thinking(),
                openai_thinking(),
                openai_text,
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
        assert_eq!(
            input[4],
            json!({
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{ "type": "summary_text", "text": "planning" }],
                "content": [],
                "encrypted_content": "gAAA",
            }),
            "the model's own item goes back as it arrived"
        );
        assert_eq!(input[5]["id"], "msg_own", "the API's own item id goes back with the text");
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

    const FIRST_SUMMARY_PART: &str = "**Planning**\n\nI will read the file first.";

    fn reasoning_item() -> Value {
        json!({
            "type": "reasoning",
            "id": "rs_1",
            "summary": [
                { "type": "summary_text", "text": FIRST_SUMMARY_PART },
                { "type": "summary_text", "text": "**Reading**" },
            ],
            "content": [],
            "encrypted_content": "gAAAAB",
        })
    }

    fn message_item() -> Value {
        json!({
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "phase": "commentary",
            "status": "completed",
            "content": [{ "type": "output_text", "text": "Checking the file.", "annotations": [], "logprobs": [] }],
        })
    }

    fn call_item_events(output_index: u64, call_id: &str, name: &str, arguments: &str, extra: Value) -> Vec<Value> {
        let mut done = json!({
            "type": "function_call",
            "id": format!("fc_{output_index}"),
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            "status": "completed",
        });
        for (key, value) in extra.as_object().unwrap() {
            done[key] = value.clone();
        }
        let (head, tail) = arguments.split_at(arguments.len() / 2);
        vec![
            json!({ "type": "response.output_item.added", "output_index": output_index, "item": {
                "type": "function_call", "id": format!("fc_{output_index}"), "call_id": call_id, "name": name,
                "arguments": "", "status": "in_progress",
            }}),
            json!({ "type": "response.function_call_arguments.delta", "output_index": output_index, "delta": head }),
            json!({ "type": "response.function_call_arguments.delta", "output_index": output_index, "delta": tail }),
            json!({ "type": "response.function_call_arguments.done", "output_index": output_index, "arguments": arguments }),
            json!({ "type": "response.output_item.done", "output_index": output_index, "item": done }),
        ]
    }

    /// One streamed reply in the documented order: reasoning with two summary
    /// parts, a commentary message, a direct call to `read` with spaced
    /// arguments and a null field, a web search ri does not read, and a call a
    /// server-side program made.
    fn reply_events() -> Vec<Value> {
        let mut events = vec![
            json!({ "type": "response.created", "response": { "id": "resp_1", "status": "in_progress", "model": SERVED, "output": [] } }),
            json!({ "type": "response.in_progress", "response": { "id": "resp_1", "status": "in_progress" } }),
            json!({ "type": "response.output_item.added", "output_index": 0, "item": { "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": null } }),
            json!({ "type": "response.reasoning_summary_part.added", "output_index": 0, "summary_index": 0, "part": { "type": "summary_text", "text": "" } }),
            json!({ "type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "**Planning**\n\nI will read" }),
            json!({ "type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": " the file first." }),
            json!({ "type": "response.reasoning_summary_text.done", "output_index": 0, "summary_index": 0, "text": FIRST_SUMMARY_PART }),
            json!({ "type": "response.reasoning_summary_part.done", "output_index": 0, "summary_index": 0 }),
            json!({ "type": "response.reasoning_summary_part.added", "output_index": 0, "summary_index": 1, "part": { "type": "summary_text", "text": "" } }),
            json!({ "type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 1, "delta": "**Reading**" }),
            json!({ "type": "response.reasoning_summary_part.done", "output_index": 0, "summary_index": 1 }),
            json!({ "type": "response.output_item.done", "output_index": 0, "item": reasoning_item() }),
            json!({ "type": "response.output_item.added", "output_index": 1, "item": {
                "type": "message", "id": "msg_1", "role": "assistant", "phase": "commentary", "status": "in_progress", "content": [],
            }}),
            json!({ "type": "response.content_part.added", "output_index": 1, "content_index": 0, "part": { "type": "output_text", "text": "", "annotations": [] } }),
            json!({ "type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "Checking ", "logprobs": [], "obfuscation": "q1" }),
            json!({ "type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "the file.", "logprobs": [], "obfuscation": "q2" }),
            json!({ "type": "response.output_text.done", "output_index": 1, "content_index": 0, "text": "Checking the file.", "logprobs": [] }),
            json!({ "type": "response.content_part.done", "output_index": 1, "content_index": 0 }),
            json!({ "type": "response.output_item.done", "output_index": 1, "item": message_item() }),
        ];
        events.extend(call_item_events(2, "call_1", "read", "{\"path\": \"a.rs\"}", json!({ "caller": { "type": "direct" }, "namespace": null })));
        events.extend([
            json!({ "type": "response.output_item.added", "output_index": 3, "item": { "type": "web_search_call", "id": "ws_3", "status": "in_progress" } }),
            json!({ "type": "response.web_search_call.searching", "output_index": 3, "item_id": "ws_3" }),
            json!({ "type": "response.output_item.done", "output_index": 3, "item": {
                "type": "web_search_call", "id": "ws_3", "status": "completed", "action": { "type": "search", "query": "a.rs" },
            }}),
        ]);
        events.extend(call_item_events(4, "call_2", "exec", "{\"cmd\":\"ls\"}", json!({ "caller": { "type": "program", "caller_id": "prog_1" } })));
        events.push(json!({ "type": "response.completed", "response": {
            "id": "resp_1",
            "status": "completed",
            "model": SERVED,
            "usage": { "input_tokens": 812, "input_tokens_details": { "cached_tokens": 512 }, "output_tokens": 96 },
        }}));
        events
    }

    /// The reply the accumulator builds from a run of stream events, with the
    /// stream's end after the last.
    fn streamed(events: &[Value]) -> ri::Reply {
        let mut state = CodexState::new(SERVED);
        let mut accumulator = ri::StreamAccumulator::new();
        for event in events {
            let sse = SseEvent { event_type: String::new(), data: event.to_string() };
            for out in state.interpret(&sse) {
                accumulator.feed(&out.unwrap());
            }
        }
        for out in state.finish() {
            accumulator.feed(&out.unwrap());
        }
        accumulator.finish()
    }

    /// A reply with reasoning, commentary, a web search, and two calls, sent
    /// back to the model in the next turn. Each item goes back as it arrived,
    /// apart from the fields not yet confirmed against the live API. The web
    /// search is kept whole and goes back as it came, and only the call a
    /// server-side program made fails to rebuild, which the request reports.
    #[test]
    fn streamed_reply_sent_back_to_its_model() {
        let reply = streamed(&reply_events());
        let usage = reply.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.cache_read_tokens, usage.output_tokens), (812, 512, 96));
        assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));

        let content = reply.content;
        assert_eq!(content.len(), 5, "{:#?}", content);
        assert_eq!(content[0].kind, BlockKind::Thinking { thinking: format!("{FIRST_SUMMARY_PART}\n\n**Reading**") });
        assert_eq!(facet(&content[0]), OpenAIBlockFacet {
            id: Some("rs_1".into()),
            encrypted_content: Some("gAAAAB".into()),
            summary_part_byte_lengths: vec![FIRST_SUMMARY_PART.len(), "**Reading**".len()],
            ..openai_facet(SERVED)
        });
        assert_eq!(content[1].kind, BlockKind::Text { text: "Checking the file.".into() });
        assert_eq!(facet(&content[1]), OpenAIBlockFacet {
            id: Some("msg_1".into()),
            status: Some("completed".into()),
            phase: Some("commentary".into()),
            ..openai_facet(SERVED)
        });
        assert_eq!(content[2].kind, BlockKind::ToolUse { id: "call_1".into(), name: "read".into(), input: json!({ "path": "a.rs" }) });
        assert_eq!(facet(&content[2]), OpenAIBlockFacet {
            id: Some("fc_2".into()),
            status: Some("completed".into()),
            ..openai_facet(SERVED)
        });
        let web_search = json!({
            "type": "web_search_call", "id": "ws_3", "status": "completed", "action": { "type": "search", "query": "a.rs" },
        });
        assert_eq!(content[3].kind, BlockKind::UnparsedBlock { original_json: web_search.clone() });
        assert_eq!(facet(&content[3]), openai_facet(SERVED));
        assert!(matches!(&content[4].kind, BlockKind::ToolUse { id, .. } if id == "call_2"));
        let difference = facet(&content[4]).rebuild_difference.expect("a program's call does not rebuild");
        assert!(difference.contains("[/caller] is missing"), "{difference}");

        let reply_message = assistant(content);
        let results = Message::new(Role::User, vec![
            ContentBlock::tool_result_text("call_1", "fn main() {}", false, None),
            ContentBlock::tool_result_text("call_2", "a.rs", false, None),
        ], None);
        let p = projected(SERVED, vec![user("read a.rs"), reply_message.clone(), results]);
        let input = p.body["input"].as_array().unwrap();
        assert_eq!(input[2], reasoning_item());
        assert_eq!(input[3], json!({
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{ "type": "output_text", "text": "Checking the file.", "annotations": [] }],
        }));
        assert_eq!(input[4], json!({ "type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{\"path\":\"a.rs\"}" }));
        assert_eq!(input[5], web_search);
        assert_eq!(input[6], json!({ "type": "function_call", "call_id": "call_2", "name": "exec", "arguments": "{\"cmd\":\"ls\"}" }));
        assert_eq!(input[7]["call_id"], "call_1");
        assert_eq!(input[8]["call_id"], "call_2");
        assert_eq!(input.len(), 9);
        assert_eq!(p.deviations, vec![Deviation {
            message: reply_message.id.clone(),
            block: Some(4),
            by: Side::Client,
            kind: DeviationKind::BlockChangedByRebuild,
        }]);
    }

    /// A stream that stops in the second summary part, before the API ends
    /// the response, keeps the summary as far as it streamed, with the parts
    /// joined as a finished block joins them, and notes the cut. The partial
    /// block has no facet, so it goes back as text.
    #[test]
    fn stream_that_breaks_inside_the_summary() {
        let events = reply_events();
        let reply = streamed(&events[..10]);
        assert_eq!(reply.content, vec![
            ContentBlock::thinking(format!("{FIRST_SUMMARY_PART}\n\n**Reading**")),
            ContentBlock::error("The stream ended before OpenAI completed the response, so this reply may be cut off"),
        ]);
    }

    /// The API opens a message while its reasoning still streams, which its
    /// documented order rules out. The message arrives whole and waits for
    /// the reasoning, so the blocks keep their order. When the reasoning never
    /// finishes, the reply keeps what streamed of it, notes the cut, and then
    /// holds the message.
    #[test]
    fn reply_whose_items_overlap() {
        let created = json!({ "type": "response.created", "response": { "model": SERVED } });
        let reasoning_added = json!({ "type": "response.output_item.added", "output_index": 0, "item": { "type": "reasoning", "id": "rs_1", "summary": [] } });
        let reasoning_delta = json!({ "type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "**Planning**" });
        let message_added = json!({ "type": "response.output_item.added", "output_index": 1, "item": {
            "type": "message", "id": "msg_1", "role": "assistant", "status": "in_progress", "content": [],
        }});
        let message_delta = json!({ "type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "Checking" });
        let message_done = json!({ "type": "response.output_item.done", "output_index": 1, "item": message_item() });
        let reasoning_done = json!({ "type": "response.output_item.done", "output_index": 0, "item": reasoning_item() });
        let completed = json!({ "type": "response.completed", "response": { "status": "completed", "model": SERVED } });

        let reply = streamed(&[
            created.clone(), reasoning_added.clone(), reasoning_delta.clone(), message_added.clone(), message_delta.clone(),
            message_done.clone(), reasoning_done, completed.clone(),
        ]);
        let kinds: Vec<&BlockKind> = reply.content.iter().map(|b| &b.kind).collect();
        assert_eq!(kinds, vec![
            &BlockKind::Thinking { thinking: format!("{FIRST_SUMMARY_PART}\n\n**Reading**") },
            &BlockKind::Text { text: "Checking the file.".into() },
        ]);

        let reply = streamed(&[created, reasoning_added, reasoning_delta, message_added, message_delta, message_done, completed]);
        let kinds: Vec<&BlockKind> = reply.content.iter().map(|b| &b.kind).collect();
        assert_eq!(kinds, vec![
            &BlockKind::Thinking { thinking: "**Planning**".into() },
            &BlockKind::Error { message: "OpenAI ended the response before it finished an item, so that item is cut off".into(), details: None },
            &BlockKind::Text { text: "Checking the file.".into() },
        ]);
    }

    /// A response cut off by the output limit inside a call. The API closes
    /// the call as `incomplete`, and the reply holds the call's arguments as
    /// far as they came in an error block, so the call never runs. The stop
    /// reason says the reply is cut off, so no note of its own does.
    #[test]
    fn response_cut_off_inside_a_call() {
        let mut events = vec![json!({ "type": "response.created", "response": { "model": SERVED } })];
        events.extend(call_item_events(0, "call_1", "write", "{\"path\": \"a.rs\", \"text\": \"fn ma", json!({ "status": "incomplete" })));
        events.push(json!({ "type": "response.incomplete", "response": {
            "status": "incomplete",
            "incomplete_details": { "reason": "max_output_tokens" },
            "usage": { "input_tokens": 40, "output_tokens": 128 },
        }}));
        let reply = streamed(&events);
        assert_eq!(reply.content, vec![
            ContentBlock::error_for_unfinished_tool_call("call_1", "write", "{\"path\": \"a.rs\", \"text\": \"fn ma"),
        ]);
        assert_eq!(reply.stop_reason, Some(StopReason::MaxTokens));
    }

    /// The content filter stops a reply midway through its text. The reply
    /// keeps the text as far as it streamed, then the filter's note, and
    /// reads as a refusal.
    #[test]
    fn reply_stopped_by_the_content_filter() {
        let reply = streamed(&[
            json!({ "type": "response.created", "response": { "model": SERVED } }),
            json!({ "type": "response.output_item.added", "output_index": 0, "item": {
                "type": "message", "id": "msg_1", "role": "assistant", "status": "in_progress", "content": [],
            }}),
            json!({ "type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "Here is how" }),
            json!({ "type": "response.incomplete", "response": {
                "status": "incomplete", "incomplete_details": { "reason": "content_filter" }, "model": SERVED,
            }}),
        ]);
        assert_eq!(reply.content, vec![
            ContentBlock::text("Here is how"),
            ContentBlock::error("OpenAI's content filter stopped the response, so this reply is cut off (incomplete reason [content_filter])"),
        ]);
        assert_eq!(reply.stop_reason, Some(StopReason::Refusal));
    }

    /// A Claude turn that searched the web and answered in text split around
    /// its citations, then a Gemini turn holding a part ri keeps whole, both
    /// continued on this API. The split answer reads as one text, the search
    /// goes as text, and the Gemini part is left out.
    #[test]
    fn turns_with_server_calls_from_other_apis_continued_here() {
        let claude_turn = assistant(vec![
            ContentBlock::from(BlockKind::ServerCall { name: "web_search".into(), input: Some(json!({ "query": "rust" })), output: None, is_error: false }),
            ContentBlock::from(BlockKind::ServerCall { name: "web_search".into(), input: None, output: Some(json!([{ "title": "Rust", "url": "https://rust-lang.org" }])), is_error: false }),
            ContentBlock::text("Rust is"),
            ContentBlock::text(" "),
            ContentBlock::text("a language."),
        ]);
        let gemini_turn = assistant(vec![
            ContentBlock::from(BlockKind::UnparsedBlock { original_json: json!({ "videoMetadata": {} }) }),
            ContentBlock::text("Done."),
        ]);
        let p = projected(SERVED, vec![user("what is rust"), claude_turn.clone(), user("thanks"), gemini_turn.clone()]);
        let texts: Vec<&str> = p.body["input"].as_array().unwrap().iter()
            .filter_map(|item| item.pointer("/content/0/text").and_then(Value::as_str))
            .collect();
        assert!(texts.contains(&"[server call: web_search] {\"query\":\"rust\"}"), "{texts:?}");
        assert!(texts.contains(&"[server result: web_search] [{\"title\":\"Rust\",\"url\":\"https://rust-lang.org\"}]"), "{texts:?}");
        assert!(texts.contains(&"Rust is a language."), "{texts:?}");
        assert!(texts.contains(&"Done."), "{texts:?}");
        let kinds: Vec<(&ri::MessageId, Option<usize>, &DeviationKind)> = p.deviations.iter().map(|d| (&d.message, d.block, &d.kind)).collect();
        assert_eq!(kinds, vec![
            (&claude_turn.id, Some(0), &DeviationKind::ServerCallDemotedToText),
            (&claude_turn.id, Some(1), &DeviationKind::ServerCallDemotedToText),
            (&gemini_turn.id, Some(0), &DeviationKind::UnparsedBlockDropped),
        ]);
    }
}
