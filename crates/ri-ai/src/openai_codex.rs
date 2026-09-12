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
//   - System prompt goes in `instructions`, not in messages
//   - Messages use `input` array with typed items (input_text, function_call, etc.)
//   - Reasoning is encrypted; the full item JSON is stored as a "signature"
//     and replayed verbatim on future requests
//   - Tool call IDs are compound: `call_id|item_id`
//   - SSE events carry their type inside the JSON `data` payload, not in `event:`

use std::fmt;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::Mutex;

use ri::{
    ApiError, AuthMethod, ContentBlock, EventStream, LlmProvider, Message, Model, ModelCost,
    RequestOptions, Role, StreamEvent, ThinkingLevel, Usage,
};
use crate::sse::{self, SseEvent, SseInterpreter};
use crate::creds::{self, Credentials};
use crate::media;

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

        let prompt_cache_key = derive_prompt_cache_key(&opts.messages);
        let resolved = resolve_blobs(&opts).await;
        let body = build_body(&opts, caps, prompt_cache_key.as_deref(), &resolved);
        let response = send_with_retry(
            &token,
            &account_id,
            &body,
            prompt_cache_key.as_deref(),
        ).await?;

        let bytes = response.bytes_stream();
        let interpreter = CodexState::new();
        Ok(Box::pin(sse::drive_sse_stream(bytes, interpreter)))
    }
}

// -- Model catalog --

/// Per-model facts the `Model` struct does not carry.
#[derive(Clone, Copy)]
struct Capabilities {
    /// The highest `reasoning.effort` the model accepts. ri's `XHigh` means
    /// the ceiling, as it does for Anthropic, so it maps here rather than to
    /// the literal `xhigh`.
    maximum_reasoning_effort: &'static str,
}

/// The models `GET chatgpt.com/backend-api/codex/models` lists for a ChatGPT
/// account, probed 2026-09-12. Ids and display names are the server's. Every
/// row was exercised through this provider's request shape, including a
/// function call. Context windows are the server's `context_window`; the
/// GPT-5.6 and GPT-6 rows also report a 872k `max_context_window` that this
/// provider does not opt into. Cost is not published for subscription use;
/// the figures carry the GPT-5.2 API list price forward as the value proxy.
fn catalog() -> Vec<(Model, Capabilities)> {
    let cost = ModelCost { input: 1.75, output: 14.0, cache_read: 0.175, cache_write: 0.0 };
    vec![
        (
            Model {
                id: "gpt-6-astra".into(), name: "GPT-6 Astra".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max" },
        ),
        (
            Model {
                id: "gpt-5.6-sol".into(), name: "GPT-5.6 Sol".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max" },
        ),
        (
            Model {
                id: "gpt-5.6-terra".into(), name: "GPT-5.6 Terra".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max" },
        ),
        (
            Model {
                id: "gpt-5.6-luna".into(), name: "GPT-5.6 Luna".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "max" },
        ),
        (
            Model {
                id: "gpt-5.5".into(), name: "GPT-5.5".into(),
                reasoning: true, context_window: 272_000, max_tokens: 128_000, cost: cost.clone(),
            },
            Capabilities { maximum_reasoning_effort: "xhigh" },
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

async fn send_with_retry(
    token: &str,
    account_id: &str,
    body: &Value,
    session_id: Option<&str>,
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
            .header("OpenAI-Beta", "responses=experimental")
            .header("originator", "ri")
            .header("user-agent", "ri")
            .header("accept", "text/event-stream")
            .header("content-type", "application/json");

        if let Some(id) = session_id.filter(|s| !s.is_empty()) {
            request = request.header("session_id", id);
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

// -- Request body --

fn build_body(opts: &RequestOptions, caps: Capabilities, prompt_cache_key: Option<&str>, resolved: &media::ResolvedMap) -> Value {
    let messages = build_input_messages(&opts.messages, resolved);

    let mut body = json!({
        "model": opts.model.id,
        "store": false,
        "stream": true,
        "instructions": opts.system_text(),
        "input": messages,
        "text": { "verbosity": "medium" },
        "include": ["reasoning.encrypted_content"],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
    });

    if !opts.tools.is_empty() {
        let tools: Vec<Value> = opts.tools.iter().map(|t| {
            json!({
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "strict": Value::Null,
            })
        }).collect();
        body["tools"] = json!(tools);
    }

    if let Some(key) = prompt_cache_key.filter(|s| !s.is_empty()) {
        body["prompt_cache_key"] = json!(key);
    }

    if opts.thinking != ThinkingLevel::Off && opts.model.reasoning {
        let effort = match opts.thinking {
            ThinkingLevel::Off => unreachable!(),
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::XHigh => caps.maximum_reasoning_effort,
        };
        body["reasoning"] = json!({
            "effort": effort,
            "summary": "auto",
        });
    }

    body
}

/// Derive a stable cache key for a conversation from the earliest non-system message.
///
/// Codex prompt caching benefits from a stable `prompt_cache_key` and matching
/// `session_id` header across turns. We use the first non-system message ID as a
/// deterministic per-conversation anchor.
fn derive_prompt_cache_key(messages: &[Message]) -> Option<String> {
    messages
        .iter()
        .find(|m| m.role != Role::System)
        .or_else(|| messages.first())
        .map(|m| m.id.to_string())
}

// -- Message conversion (ri messages -> Responses API input) --

/// Capability-aware resolution pass. These models read png/jpeg/webp/gif images
/// inline (as a data-URL); audio/pdf/video, an unsupported image format, or an
/// over-cap image becomes a surfaced placeholder. The accepted set and the 20 MB
/// cap are OpenAI's documented limits -- not verified against the live API here
/// (no credentials), unlike the Anthropic and Gemini sets.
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

fn build_input_messages(messages: &[Message], resolved: &media::ResolvedMap) -> Vec<Value> {
    let mut input: Vec<Value> = Vec::new();
    let mut text_block_counter = 0usize;

    // Only emit structured tool protocol (function_call / function_call_output)
    // for complete call+result pairs. Orphaned tool blocks are skipped -- the
    // Codex API returns 400 if it sees a function_call without a matching output.
    let complete = ri::complete_tool_pairs(messages);

    for msg in messages {
        if msg.role == Role::System { continue; }

        match msg.role {
            Role::User => {
                let content: Vec<Value> = msg.content.iter().filter_map(|block| {
                    match block {
                        ContentBlock::Text { text, .. } => {
                            Some(json!({ "type": "input_text", "text": text }))
                        }
                        ContentBlock::Blob { hash, .. } => match resolved.get(hash) {
                            Some(media::Resolved::Inline { media_type, b64 }) => {
                                Some(json!({
                                    "type": "input_image",
                                    "detail": "auto",
                                    "image_url": format!("data:{};base64,{}", media_type, b64),
                                }))
                            }
                            Some(media::Resolved::Placeholder(t)) => {
                                Some(json!({ "type": "input_text", "text": t }))
                            }
                            // FileUri isn't an OpenAI concept here; missing degrades
                            // to descriptive text. Surface, never drop.
                            Some(media::Resolved::FileUri { .. }) | None => {
                                Some(json!({ "type": "input_text", "text": block.as_text_or_placeholder() }))
                            }
                        },
                        _ => None,
                    }
                }).collect();

                if !content.is_empty() {
                    input.push(json!({ "role": "user", "content": content }));
                }
            }

            Role::Assistant => {
                for block in &msg.content {
                    match block {
                        ContentBlock::Thinking { replay, .. } => {
                            // Reasoning blocks: replay the stored encrypted blob.
                            // If no replay data, skip -- we can't fabricate encrypted reasoning.
                            if let Some(ri::ThinkingReplay::Encrypted(blob)) = replay {
                                if let Ok(item) = serde_json::from_str::<Value>(blob) {
                                    input.push(item);
                                }
                            }
                        }
                        ContentBlock::Text { text, .. } => {
                            let msg_id = format!("msg_{}", text_block_counter);
                            text_block_counter += 1;
                            input.push(json!({
                                "type": "message",
                                "role": "assistant",
                                "content": [{ "type": "output_text", "text": text, "annotations": [] }],
                                "status": "completed",
                                "id": msg_id,
                            }));
                        }
                        ContentBlock::ToolUse { id, name, input: args, .. } => {
                            if !complete.contains(id.as_str()) {
                                // Orphaned call -- downgrade to text so the model
                                // still sees what happened without invalid protocol.
                                if let Some(text) = block.tool_as_text() {
                                    let msg_id = format!("msg_{}", text_block_counter);
                                    text_block_counter += 1;
                                    input.push(json!({
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
                                        "status": "completed",
                                        "id": msg_id,
                                    }));
                                }
                                continue;
                            }
                            let (call_id, item_id) = split_compound_id(id);
                            input.push(json!({
                                "type": "function_call",
                                "id": item_id,
                                "call_id": call_id,
                                "name": name,
                                "arguments": serde_json::to_string(args).unwrap_or_default(),
                            }));
                        }
                        _ => {}
                    }
                }
            }

            Role::System => {} // Filtered above, but satisfy the match.
        }

        // Tool results: these live in user messages in ri's model (role=User
        // with ToolResult blocks), but need to become function_call_output items.
        if msg.role == Role::User || msg.role == Role::Assistant {
            // Media inside a tool result is hoisted to a SINGLE trailing user
            // message after all function_call_output items of this ri-message
            // (function_call_output.output is string-only, and a user message
            // interleaved between two outputs would break pairing).
            let mut hoisted: Vec<Value> = Vec::new();
            for block in &msg.content {
                if let ContentBlock::ToolResult { tool_use_id, content, .. } = block {
                    if !complete.contains(tool_use_id.as_str()) {
                        // Orphaned result -- downgrade to user text.
                        if let Some(text) = block.tool_as_text() {
                            input.push(json!({ "role": "user", "content": [{ "type": "input_text", "text": text }] }));
                        }
                        continue;
                    }
                    // as_text_or_placeholder so a Blob yields descriptive text,
                    // not an empty output.
                    let text: String = content.iter()
                        .map(|b| b.as_text_or_placeholder())
                        .collect::<Vec<_>>()
                        .join("\n");

                    let (call_id, _) = split_compound_id(tool_use_id);
                    // Codex has no is_error field on function_call_output; errors
                    // are already expressed in the text content itself.
                    input.push(json!({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": if text.is_empty() { "(empty)".to_string() } else { text },
                    }));

                    for b in content {
                        if let ContentBlock::Blob { hash, .. } = b {
                            if let Some(media::Resolved::Inline { media_type, b64 }) = resolved.get(hash) {
                                hoisted.push(json!({
                                    "type": "input_image",
                                    "detail": "auto",
                                    "image_url": format!("data:{};base64,{}", media_type, b64),
                                }));
                            }
                        }
                    }
                }
            }
            if !hoisted.is_empty() {
                input.push(json!({ "role": "user", "content": hoisted }));
            }
        }
    }

    input
}

/// Split a compound tool call ID (`call_id|item_id`) into its parts.
/// If not compound, treats the whole string as call_id with no item_id.
fn split_compound_id(id: &str) -> (&str, Option<&str>) {
    match id.split_once('|') {
        Some((call, item)) => (call, Some(item)),
        None => (id, None),
    }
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
    FunctionCall { call_id: String, item_id: String },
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
                        let item_id = item["id"].as_str().unwrap_or("").to_string();
                        let name = item["name"].as_str().unwrap_or("").to_string();
                        let compound_id = format!("{}|{}", call_id, item_id);

                        self.tool_json_buf.clear();
                        // Seed with any arguments already present in the added event
                        if let Some(args) = item["arguments"].as_str() {
                            self.tool_json_buf.push_str(args);
                        }

                        self.current = Some(CodexBlock::FunctionCall {
                            call_id, item_id,
                        });
                        out.push(Ok(StreamEvent::ToolCallStart { id: compound_id, name }));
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
                    if let Some(CodexBlock::FunctionCall { call_id, item_id, .. }) = &self.current {
                        let compound_id = format!("{}|{}", call_id, item_id);
                        out.push(Ok(StreamEvent::ToolCallDelta {
                            id: compound_id,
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
                        if let Some(CodexBlock::FunctionCall { call_id, item_id }) = &self.current {
                            let compound_id = format!("{}|{}", call_id, item_id);
                            out.push(Ok(StreamEvent::ToolCallEnd { id: compound_id, sig: None }));
                            self.current = None;
                        }
                    }
                    _ => {}
                }
            }

            // -- Response complete --
            "response.done" | "response.completed" => {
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
            Some(CodexBlock::FunctionCall { call_id, item_id, .. }) => {
                let compound_id = format!("{}|{}", call_id, item_id);
                out.push(Ok(StreamEvent::ToolCallEnd { id: compound_id, sig: None }));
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
