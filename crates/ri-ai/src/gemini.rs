// Google Gemini provider.
//
// Supports three variants:
//   Cli:          standard Gemini models via cloudcode-pa.googleapis.com (OAuth)
//   Antigravity:  Gemini 3 via daily-cloudcode-pa.sandbox.googleapis.com (OAuth)
//   ApiKey:       Gemini 3 and 4 via generativelanguage.googleapis.com (GEMINI_API_KEY env var)
//
// OAuth credential management and project discovery are in gemini_auth.rs.

use std::collections::{HashMap, HashSet};
use async_trait::async_trait;
use base64::Engine;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::Mutex;

use ri::{
    ApiError, AuthMethod, BlobHash, BlockKind, ContentBlock, Deviation, DeviationKind, DropReason,
    EventStream, Facet, HasMeta, LlmProvider, Message, Model, ModelCost, RequestOptions, Role, Side,
    StopReason, StreamEvent, ThinkingLevel, Usage,
};
use crate::sse::{self, SseEvent, SseInterpreter};
use crate::gemini_auth;
use crate::json_difference::find_json_difference;
use crate::media;
use crate::projection;

// -- Variant --

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeminiVariant {
    Cli,
    Antigravity,
    /// Direct Gemini API via GEMINI_API_KEY env var. No OAuth, no project.
    ApiKey,
}

// -- API key file storage --

fn api_key_path() -> eyre::Result<std::path::PathBuf> {
    Ok(crate::creds::ri_dir()?.join("gemini_api_key"))
}

fn load_api_key() -> Option<String> {
    // Saved file takes priority; env var is the fallback.
    if let Ok(path) = api_key_path() {
        if let Ok(key) = std::fs::read_to_string(&path) {
            let key = key.trim().to_string();
            if !key.is_empty() { return Some(key); }
        }
    }
    std::env::var("GEMINI_API_KEY").ok().filter(|k| !k.is_empty())
}

fn save_api_key(key: &str) -> eyre::Result<()> {
    let path = api_key_path()?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, key)?;
    crate::creds::restrict_file_permissions(&path)?;
    Ok(())
}

// -- Provider struct --

pub struct GeminiProvider {
    variant: GeminiVariant,
    /// PKCE verifier and state live here across the `begin_login` ->
    /// `complete_login` HTTP round trip. Access tokens and project IDs are
    /// read fresh from disk via `gemini_auth::load_creds` on each call.
    login: Mutex<LoginInProgress>,
    /// Mandatory Files-API cache: `hash -> (fileUri, expiry)`. A large or
    /// video blob is uploaded ONCE and reused across turns; entries past the
    /// 48h TTL are dropped on access. Interior mutability with a `std::sync`
    /// Mutex -- the critical section is short and never held across an await.
    /// The `fileUri` is never persisted into a message; only the hash is.
    files_cache: std::sync::Mutex<HashMap<BlobHash, (String, chrono::DateTime<chrono::Utc>)>>,
}

#[derive(Default)]
struct LoginInProgress {
    verifier: Option<String>,
    state: Option<String>,
}

impl GeminiProvider {
    pub fn new(variant: GeminiVariant) -> Self {
        Self {
            variant,
            login: Mutex::new(LoginInProgress::default()),
            files_cache: std::sync::Mutex::new(HashMap::new()),
        }
    }

    /// Return `(access_token, project_id)` for this provider. For OAuth
    /// variants, refreshes under the shared credential lock if the on-disk
    /// token is past its expiry buffer. For the API-key variant, just reads
    /// the key.
    async fn ensure_valid_token(&self) -> eyre::Result<(String, String)> {
        if self.variant == GeminiVariant::ApiKey {
            return Ok((load_api_key().unwrap_or_default(), String::new()));
        }

        let creds = match gemini_auth::load_creds(self.variant) {
            Some(c) => c,
            None => return Ok((String::new(), String::new())),
        };
        if !creds.is_expired() {
            return Ok((creds.access_token, creds.project_id.unwrap_or_default()));
        }

        let path = gemini_auth::creds_path(self.variant)?;
        let guard = crate::creds::CredsGuard::acquire(path).await?;
        let mut current = creds;
        if let Some(fresh) = guard.read() {
            if !fresh.is_expired() {
                return Ok((fresh.access_token, fresh.project_id.unwrap_or_default()));
            }
            current = fresh;
        }
        let refreshed = gemini_auth::refresh_token(&current, self.variant).await
            .map_err(|e| eyre::eyre!(
                "Google OAuth refresh failed -- re-login required ({e})"
            ))?;
        guard.write(&refreshed).await?;
        Ok((refreshed.access_token, refreshed.project_id.unwrap_or_default()))
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    fn id(&self) -> &str {
        match self.variant {
            GeminiVariant::Cli => "google-gemini-cli",
            GeminiVariant::Antigravity => "google-antigravity",
            GeminiVariant::ApiKey => "google-gemini-api",
        }
    }

    fn name(&self) -> &str {
        match self.variant {
            GeminiVariant::Cli => "Google Gemini CLI",
            GeminiVariant::Antigravity => "Google Antigravity",
            GeminiVariant::ApiKey => "Google Gemini API",
        }
    }

    fn models(&self) -> Vec<Model> {
        match self.variant {
            GeminiVariant::Cli => vec![
                Model {
                    id: "gemini-2.5-pro".into(), name: "Gemini 2.5 Pro".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 1.25, output: 10.0, cache_read: 0.125, cache_write: 0.375 },
                },
                Model {
                    id: "gemini-2.5-flash".into(), name: "Gemini 2.5 Flash".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 0.3, output: 2.5, cache_read: 0.03, cache_write: 0.0 },
                },
            ],
            GeminiVariant::Antigravity => vec![
                Model {
                    id: "gemini-3.1-pro-high".into(), name: "Gemini 3.1 Pro".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 2.0, output: 12.0, cache_read: 0.2, cache_write: 0.375 },
                },
                Model {
                    id: "gemini-3.1-pro-low".into(), name: "Gemini 3.1 Pro (Low)".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 2.0, output: 12.0, cache_read: 0.2, cache_write: 0.375 },
                },
                Model {
                    id: "gemini-3-flash".into(), name: "Gemini 3 Flash".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 0.5, output: 3.0, cache_read: 0.05, cache_write: 0.0 },
                },
            ],
            GeminiVariant::ApiKey => vec![
                Model {
                    id: "gemini-4-carbon".into(), name: "Gemini 4 Carbon".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 4.0, output: 20.0, cache_read: 0.2, cache_write: 0.0 },
                },
                Model {
                    id: "gemini-4-argon".into(), name: "Gemini 4 Argon".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 4.0, output: 20.0, cache_read: 0.2, cache_write: 0.0 },
                },
                Model {
                    id: "gemini-3.1-pro-preview".into(), name: "Gemini 3.1 Pro".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 2.0, output: 12.0, cache_read: 0.2, cache_write: 0.375 },
                },
                Model {
                    id: "gemini-3.8-flash".into(), name: "Gemini 3.8 Flash".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 1.5, output: 7.5, cache_read: 0.15, cache_write: 0.0 },
                },
                Model {
                    id: "gemini-3-flash-preview".into(), name: "Gemini 3 Flash".into(),
                    reasoning: true, context_window: 1_048_576, max_tokens: 65_536,
                    cost: ModelCost { input: 0.5, output: 3.0, cache_read: 0.05, cache_write: 0.0 },
                },
            ],
        }
    }

    fn is_authenticated(&self) -> bool {
        match self.variant {
            GeminiVariant::ApiKey => load_api_key().is_some(),
            _ => gemini_auth::load_creds(self.variant).is_some(),
        }
    }

    fn account_label(&self) -> Option<String> {
        match self.variant {
            GeminiVariant::ApiKey => {
                if load_api_key().is_some() { Some("API key".to_string()) } else { None }
            }
            _ => gemini_auth::load_creds(self.variant).and_then(|c| c.email),
        }
    }

    fn can_logout(&self) -> bool {
        match self.variant {
            // Can logout if key is saved to file (not just env var).
            GeminiVariant::ApiKey => api_key_path().ok()
                .map(|p| p.exists())
                .unwrap_or(false),
            _ => gemini_auth::load_creds(self.variant).is_some(),
        }
    }

    async fn begin_login(&self) -> eyre::Result<Option<AuthMethod>> {
        if self.variant == GeminiVariant::ApiKey {
            return Ok(Some(AuthMethod::TextInput {
                prompt: "Enter your Gemini API key (from aistudio.google.com):".into(),
                placeholder: "API key...".into(),
            }));
        }
        let cfg = gemini_auth::config_for(self.variant);
        let verifier = crate::creds::generate_verifier();
        let challenge = crate::creds::challenge(&verifier);
        let login_state = crate::creds::generate_verifier();

        let auth_url = gemini_auth::build_auth_url(self.variant, &challenge, &login_state);

        let mut login = self.login.lock().await;
        login.verifier = Some(verifier);
        login.state = Some(login_state);

        Ok(Some(AuthMethod::LocalCallback {
            url: auth_url,
            port: cfg.port,
            path: cfg.callback_path.to_string(),
        }))
    }

    async fn complete_login(&self, code: &str) -> eyre::Result<()> {
        if self.variant == GeminiVariant::ApiKey {
            let key = code.trim();
            if key.is_empty() {
                return Err(eyre::eyre!("API key cannot be empty"));
            }
            save_api_key(key)?;
            return Ok(());
        }
        let (verifier, login_state) = {
            let mut login = self.login.lock().await;
            let v = login.verifier.take()
                .ok_or_else(|| eyre::eyre!("No login in progress"))?;
            let s = login.state.take()
                .ok_or_else(|| eyre::eyre!("No login state"))?;
            (v, s)
        };

        let (actual_code, returned_state) = match code.split_once('#') {
            Some((c, s)) => (c.to_string(), s.to_string()),
            None => (code.to_string(), login_state.clone()),
        };

        if returned_state != login_state {
            return Err(eyre::eyre!("OAuth state mismatch"));
        }

        let creds = gemini_auth::exchange_code(self.variant, &actual_code, &verifier).await?;
        let guard = crate::creds::CredsGuard::acquire(gemini_auth::creds_path(self.variant)?).await?;
        guard.write(&creds).await?;
        Ok(())
    }

    async fn logout(&self) -> eyre::Result<()> {
        let path = match self.variant {
            GeminiVariant::ApiKey => api_key_path()?,
            _ => gemini_auth::creds_path(self.variant)?,
        };
        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    async fn stream(&self, opts: RequestOptions) -> Result<EventStream, ApiError> {
        let (token, project_id) = self.ensure_valid_token().await
            .map_err(|e| ApiError::other(format!("{e:#}")))?;

        // The Files API (large/video uploads) is reachable only with the
        // public API key via `x-goog-api-key`; OAuth variants resolve
        // inline-or-placeholder only.
        let api_key = if self.variant == GeminiVariant::ApiKey && !token.is_empty() {
            Some(token.clone())
        } else {
            None
        };
        let resolved = self.resolve_blobs(&opts, api_key.as_deref()).await;
        let mut deviations: Vec<Deviation> = Vec::new();
        let request = build_request(self.variant, &token, &project_id, &opts, &resolved, &mut deviations);
        let (_, bytes) = sse::send(request, classify_error).await?;
        let made_before_sending = futures::stream::iter(
            deviations.into_iter().map(|d| Ok(StreamEvent::Deviation(d))),
        );
        let state = GeminiState::new(&opts.model.id);
        Ok(Box::pin(made_before_sending.chain(stream_storing_media(bytes, state, opts.blobs.clone()))))
    }
}

/// The events of one Gemini response. Media the model wrote is stored in the
/// blob store before the block that names it goes out, so a stored reply
/// never names bytes the store lacks. A failed write leaves the block
/// naming a missing blob, which later requests send as a placeholder.
fn stream_storing_media(
    bytes: impl futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send + 'static,
    mut state: GeminiState,
    blobs: std::sync::Arc<ri::Blobs>,
) -> impl futures::Stream<Item = Result<StreamEvent, ApiError>> + Send {
    async_stream::stream! {
        let events = sse::parse_sse_events(bytes);
        tokio::pin!(events);
        while let Some(sse) = events.next().await {
            let sse = match sse {
                Ok(sse) => sse,
                Err(e) => {
                    yield Err(e);
                    return;
                }
            };
            let interpreted = state.interpret_sse(&sse);
            for media in std::mem::take(&mut state.media_to_store) {
                let blobs = blobs.clone();
                let size = media.len();
                match tokio::task::spawn_blocking(move || blobs.put(&media)).await {
                    Ok(Ok(_)) => {}
                    Ok(Err(e)) => tracing::warn!("ri could not store [{}] bytes of media from Gemini, so the reply names a missing blob: {}", size, e),
                    Err(e) => tracing::warn!("ri could not store [{}] bytes of media from Gemini, so the reply names a missing blob: {}", size, e),
                }
            }
            for event in interpreted {
                yield event;
            }
        }
        for event in state.finish() {
            yield event;
        }
    }
}

/// Map a Gemini error response to an `ApiError`. Gemini's transient failures are
/// 429 `RESOURCE_EXHAUSTED` (a per-minute throttle) and 500/503 `UNAVAILABLE`;
/// it delivers its retry delay in the body as a `google.rpc.RetryInfo` detail. A
/// 429 that names a daily quota (`PerDay`/`QUOTA_EXHAUSTED`) is permanent -- it
/// would just keep failing -- so it is NOT retried. Used for both the HTTP
/// response (status set) and a mid-stream error chunk (status from `error.code`).
fn classify_error(status: u16, body: &str, retry_after_ms: Option<u64>) -> ApiError {
    let json = serde_json::from_str::<Value>(body).ok();
    let error = json.as_ref().and_then(|p| p.get("error"));
    let gstatus = error.and_then(|e| e["status"].as_str());

    let rate_limited = status == 429 || gstatus == Some("RESOURCE_EXHAUSTED");
    let server_error = (500..=599).contains(&status) || gstatus == Some("UNAVAILABLE");

    let err = sse::HttpApiError { status, body: body.to_string() };
    if rate_limited && is_permanent_quota(error) {
        return ApiError::other(err); // daily/balance exhaustion -- would keep failing
    }
    if rate_limited || server_error {
        let delay = retry_after_ms.or_else(|| retry_info_delay_ms(error)).unwrap_or(0);
        return ApiError::retryable(delay, err);
    }
    ApiError::other(err)
}

/// Whether a Gemini 429 names a daily/long-window quota, an exhausted balance,
/// or the project's monthly spending cap -- the throttle won't clear on a short
/// backoff. Quotas name their metric in the `QuotaFailure`/`ErrorInfo` details;
/// the spending cap carries no details and says so only in its message.
fn is_permanent_quota(error: Option<&Value>) -> bool {
    let Some(error) = error else { return false };
    let hay = error.to_string().to_lowercase();
    hay.contains("perday") || hay.contains("daily") || hay.contains("quota_exhausted") || hay.contains("spending cap")
}

/// Gemini's retry delay lives in the body as a `google.rpc.RetryInfo` detail
/// with a `retryDelay` like "15s" or "27.2s".
fn retry_info_delay_ms(error: Option<&Value>) -> Option<u64> {
    let details = error?["details"].as_array()?;
    for d in details {
        if d["@type"].as_str().is_some_and(|t| t.ends_with("RetryInfo")) {
            let s = d["retryDelay"].as_str()?;
            let secs: f64 = s.trim().trim_end_matches('s').parse().ok()?;
            return Some((secs * 1000.0) as u64);
        }
    }
    None
}

/// Maximum raw blob size sent inline as base64. Larger blobs -- and all video,
/// which the API accepts only through the Files API -- are uploaded to the
/// Files API and referenced by `fileUri` instead.
const GEMINI_INLINE_LIMIT: u64 = 18_000_000;

/// Files API entries live 48h; we expire our cache slightly early (47h) so a
/// uri is never referenced after the server has swept it.
const FILES_API_TTL_HOURS: i64 = 47;

/// The image formats Gemini reads inline, verified against the API. Any other
/// `image/*` -- tiff, svg, ico, bmp -- returns a hard "Unsupported MIME type"
/// 400, so it is surfaced as a placeholder rather than sent. Audio/video/pdf
/// keep their own sendable paths.
const GEMINI_ACCEPTED_IMAGE: &[&str] = &[
    "image/png", "image/jpeg", "image/gif", "image/webp",
    "image/heic", "image/heif", "image/avif",
];

impl GeminiProvider {
    /// A still-valid cached fileUri for a hash, dropping the entry if past TTL.
    fn cached_file_uri(&self, hash: &BlobHash) -> Option<String> {
        let mut cache = self.files_cache.lock().unwrap();
        match cache.get(hash) {
            Some((uri, expiry)) if *expiry > chrono::Utc::now() => Some(uri.clone()),
            Some(_) => { cache.remove(hash); None }
            None => None,
        }
    }

    fn store_file_uri(&self, hash: BlobHash, uri: String) {
        let expiry = chrono::Utc::now() + chrono::Duration::hours(FILES_API_TTL_HOURS);
        self.files_cache.lock().unwrap().insert(hash, (uri, expiry));
    }

    /// Capability-aware resolution pass: Gemini takes image/audio/video/pdf.
    /// Non-video blobs at or under [`GEMINI_INLINE_LIMIT`] resolve to inline
    /// base64; everything else (bigger, or any video) goes through the Files
    /// API to a `fileUri`. A non-sendable modality, a missing blob, or an
    /// upload that can't be performed surfaces as a placeholder -- never a
    /// silent drop, never a raw 400.
    ///
    /// Deliberately no pixel-dimension guard (unlike the Anthropic pass): Gemini
    /// never rejects on dimensions -- it resamples every image to a fixed token
    /// budget (verified: a 9000px image is accepted and normalized), so a guard
    /// would only reject inputs the model handles fine.
    async fn resolve_blobs(&self, opts: &RequestOptions, api_key: Option<&str>) -> media::ResolvedMap {
        let mut map = media::ResolvedMap::new();
        for (mime, hash, size) in media::collect_blobs(&opts.messages) {
            let is_video = mime.starts_with("video/");
            let is_image = mime.starts_with("image/");
            let sendable = (is_image && GEMINI_ACCEPTED_IMAGE.contains(&mime.as_str()))
                || mime.starts_with("audio/")
                || is_video
                || mime == "application/pdf";
            let resolved = if !sendable {
                media::Resolved::Placeholder(format!(
                    "[attachment {}, {} - this model can't read it]",
                    mime, media::human_size(size)
                ))
            } else if !is_video && size <= GEMINI_INLINE_LIMIT {
                match media::read_blob_b64(&opts.blobs, &hash).await {
                    Some(b64) => media::Resolved::Inline { media_type: mime.clone(), b64 },
                    None => media::Resolved::Placeholder(format!("[missing attachment {}]", mime)),
                }
            } else {
                self.resolve_via_files_api(opts, &mime, &hash, size, is_video, api_key).await
            };
            map.insert(hash, resolved);
        }
        map
    }

    /// The Files-API path for large blobs and all video: cache-hit -> reuse;
    /// otherwise read the raw bytes off the Tokio path, upload once, cache,
    /// and reference by `fileUri`.
    async fn resolve_via_files_api(
        &self,
        opts: &RequestOptions,
        mime: &str,
        hash: &BlobHash,
        size: u64,
        is_video: bool,
        api_key: Option<&str>,
    ) -> media::Resolved {
        if let Some(uri) = self.cached_file_uri(hash) {
            return media::Resolved::FileUri { media_type: mime.to_string(), uri };
        }
        let Some(api_key) = api_key else {
            return media::Resolved::Placeholder(format!(
                "[attachment {}, {} - too large to inline; Files API needs an API key]",
                mime, media::human_size(size)
            ));
        };
        // Read the raw bytes off the Tokio worker pool (a large video must not
        // block an async worker).
        let bytes = {
            let blobs = opts.blobs.clone();
            let h = hash.clone();
            match tokio::task::spawn_blocking(move || blobs.get(&h)).await {
                Ok(Ok(Some(b))) => b,
                _ => return media::Resolved::Placeholder(format!("[missing attachment {}]", mime)),
            }
        };
        match upload_to_files_api(api_key, mime, bytes, is_video).await {
            Ok(uri) => {
                self.store_file_uri(hash.clone(), uri.clone());
                media::Resolved::FileUri { media_type: mime.to_string(), uri }
            }
            Err(e) => {
                tracing::warn!("Gemini Files API upload failed for {mime}: {e:#}");
                media::Resolved::Placeholder(format!(
                    "[attachment {}, {} - upload failed]",
                    mime, media::human_size(size)
                ))
            }
        }
    }
}

/// Upload raw bytes to the Gemini Files API and return the file's https `uri`.
///
/// Uses the simple **media** upload (`uploadType=media`, raw body) rather than
/// reqwest's `multipart::Form`: the latter emits `multipart/form-data`, which
/// the Files endpoint rejects, and `uploadType=media` needs no extra crate
/// feature. The response is `{file:{uri,name,state,mimeType}}`. Images/audio
/// are `ACTIVE` immediately; video enters `PROCESSING` and is polled to
/// `ACTIVE` (or `FAILED`) before the uri is usable.
async fn upload_to_files_api(
    api_key: &str,
    mime: &str,
    bytes: Vec<u8>,
    is_video: bool,
) -> eyre::Result<String> {
    let client = reqwest::Client::new();
    let resp = client
        .post("https://generativelanguage.googleapis.com/upload/v1beta/files?uploadType=media")
        .header("x-goog-api-key", api_key)
        .header("content-type", mime)
        .body(bytes)
        .send()
        .await?;
    let status = resp.status();
    let text = resp.text().await?;
    if !status.is_success() {
        return Err(eyre::eyre!("Files API upload {}: {}", status, text));
    }
    let parsed: Value = serde_json::from_str(&text)?;
    let file = &parsed["file"];
    let uri = file["uri"].as_str()
        .ok_or_else(|| eyre::eyre!("Files API response missing file.uri: {}", text))?
        .to_string();
    let name = file["name"].as_str().unwrap_or_default().to_string();
    let state = file["state"].as_str().unwrap_or_default();
    if is_video || state == "PROCESSING" {
        poll_file_active(&client, api_key, &name).await?;
    } else if state == "FAILED" {
        return Err(eyre::eyre!("Files API processing FAILED for {}", name));
    }
    Ok(uri)
}

/// Poll `GET /v1beta/{name}` until the file reaches `ACTIVE`. Errors on
/// `FAILED` or a timeout so the caller falls back to a placeholder rather than
/// referencing an unusable file.
async fn poll_file_active(client: &reqwest::Client, api_key: &str, name: &str) -> eyre::Result<()> {
    if name.is_empty() {
        return Err(eyre::eyre!("Files API returned no file name to poll"));
    }
    let url = format!("https://generativelanguage.googleapis.com/v1beta/{}", name);
    // Up to ~5 minutes at a 5s interval -- ample for short clips.
    for _ in 0..60 {
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        let resp = client.get(&url).header("x-goog-api-key", api_key).send().await?;
        let parsed: Value = resp.json().await?;
        match parsed["state"].as_str().unwrap_or_default() {
            "ACTIVE" => return Ok(()),
            "FAILED" => return Err(eyre::eyre!("Files API processing FAILED for {}", name)),
            _ => continue,
        }
    }
    Err(eyre::eyre!("Files API processing timed out for {}", name))
}

// -- Request building --

fn build_request(
    variant: GeminiVariant,
    token: &str,
    project_id: &str,
    opts: &RequestOptions,
    resolved: &media::ResolvedMap,
    deviations: &mut Vec<Deviation>,
) -> reqwest::RequestBuilder {
    if variant == GeminiVariant::ApiKey {
        return build_api_key_request(token, opts, resolved, deviations);
    }

    let body = build_cloud_body(variant, project_id, opts, resolved, deviations);
    let endpoint = match variant {
        GeminiVariant::Antigravity => gemini_auth::ANTIGRAVITY_DAILY_ENDPOINT,
        GeminiVariant::Cli => gemini_auth::GEMINI_CLI_ENDPOINT,
        GeminiVariant::ApiKey => unreachable!(),
    };
    let url = format!("{}/v1internal:streamGenerateContent?alt=sse", endpoint);

    let ua = match variant {
        GeminiVariant::Antigravity => "antigravity/1.18.0 darwin/arm64",
        GeminiVariant::Cli => "google-cloud-sdk vscode_cloudshelleditor/0.1",
        GeminiVariant::ApiKey => unreachable!(),
    };

    tracing::trace!(%url, %body, "Gemini Cloud Code Assist request");

    reqwest::Client::new()
        .post(&url)
        .header("authorization", format!("Bearer {}", token))
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .header("user-agent", ua)
        .header("x-goog-api-client", "gl-node/22.17.0")
        .header("client-metadata", json!({
            "ideType": "IDE_UNSPECIFIED",
            "platform": "PLATFORM_UNSPECIFIED",
            "pluginType": "GEMINI"
        }).to_string())
        .body(body.to_string())
}

/// Build request for the public Gemini API (API key auth, no Cloud Code Assist wrapper).
fn build_api_key_request(
    api_key: &str,
    opts: &RequestOptions,
    resolved: &media::ResolvedMap,
    deviations: &mut Vec<Deviation>,
) -> reqwest::RequestBuilder {
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{}:streamGenerateContent?alt=sse",
        opts.model.id,
    );

    let body = build_api_key_body(opts, resolved, deviations);

    tracing::trace!("Gemini API key request to model [{}]", opts.model.id);

    reqwest::Client::new()
        .post(&url)
        .header("x-goog-api-key", api_key)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .body(body.to_string())
}

/// Body for the public Gemini API -- a direct GenerateContentRequest
/// (no project/model/request envelope like Cloud Code Assist).
fn build_api_key_body(
    opts: &RequestOptions,
    resolved: &media::ResolvedMap,
    deviations: &mut Vec<Deviation>,
) -> Value {
    let contents = build_contents(&opts.messages, &opts.model.id, GeminiVariant::ApiKey, resolved, deviations);

    let mut generation_config = json!({});
    if let Some(max_tokens) = opts.max_tokens {
        generation_config["maxOutputTokens"] = json!(max_tokens);
    }
    if let Some(config) = build_thinking_config(opts.thinking, &opts.model) {
        generation_config["thinkingConfig"] = config;
    }

    let mut body = json!({
        "contents": contents,
        "generationConfig": generation_config,
    });

    let system = projection::joined_text(projection::split_leading_system(&opts.messages).0);
    if !system.is_empty() {
        body["systemInstruction"] = json!({ "parts": [{ "text": system }] });
    }

    declare_tools(&mut body, GeminiVariant::ApiKey, &opts.messages);
    body
}

/// Declare the context's client tools and the variant's server tools on a
/// `GenerateContentRequest`. Gemini runs server tools beside client
/// functions only when the request asks it to return their parts.
fn declare_tools(request: &mut Value, variant: GeminiVariant, messages: &[Message]) {
    let mut tools: Vec<Value> = Vec::new();
    let declared = ri::declared_tools(messages);
    if !declared.is_empty() {
        let declarations: Vec<Value> = declared.iter().map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            })
        }).collect();
        tools.push(json!({ "functionDeclarations": declarations }));
    }
    let server_tools = server_tools(variant);
    if !server_tools.is_empty() {
        request["toolConfig"] = json!({ "includeServerSideToolInvocations": true });
    }
    tools.extend(server_tools);
    if !tools.is_empty() {
        request["tools"] = Value::Array(tools);
    }
}

/// The tools Gemini runs on its own side that a request on this variant
/// declares: search, code execution, and URL reading on the public API,
/// accepted by every model of its catalog. ri has no credentials to measure
/// them on Cloud Code Assist and Antigravity, so those declare none.
fn server_tools(variant: GeminiVariant) -> Vec<Value> {
    match variant {
        GeminiVariant::ApiKey => vec![
            json!({ "googleSearch": {} }),
            json!({ "codeExecution": {} }),
            json!({ "urlContext": {} }),
        ],
        GeminiVariant::Cli | GeminiVariant::Antigravity => Vec::new(),
    }
}

fn build_cloud_body(
    variant: GeminiVariant,
    project_id: &str,
    opts: &RequestOptions,
    resolved: &media::ResolvedMap,
    deviations: &mut Vec<Deviation>,
) -> Value {
    let contents = build_contents(&opts.messages, &opts.model.id, variant, resolved, deviations);

    let mut generation_config = json!({});
    if let Some(max_tokens) = opts.max_tokens {
        generation_config["maxOutputTokens"] = json!(max_tokens);
    }
    if let Some(config) = build_thinking_config(opts.thinking, &opts.model) {
        generation_config["thinkingConfig"] = config;
    }

    let mut request = json!({ "contents": contents });

    let leading = projection::joined_text(projection::split_leading_system(&opts.messages).0);
    let system_text = if variant == GeminiVariant::Antigravity {
        format!("{}\n\n{}\n{}", ANTIGRAVITY_SYSTEM_INSTRUCTION, BRIDGE_PROMPT, leading)
    } else {
        leading
    };
    request["systemInstruction"] = json!({ "parts": [{ "text": system_text }] });

    request["generationConfig"] = generation_config;

    declare_tools(&mut request, variant, &opts.messages);

    let mut body = json!({
        "project": project_id,
        "model": opts.model.id,
        "request": request,
        "userAgent": if variant == GeminiVariant::Antigravity { "antigravity" } else { "ri-coding-agent" },
        "requestId": format!("{}-{}-{}",
            if variant == GeminiVariant::Antigravity { "agent" } else { "ri" },
            chrono::Utc::now().timestamp_millis(),
            &uuid::Uuid::new_v4().to_string()[..8]
        ),
    });

    if variant == GeminiVariant::Antigravity {
        body["requestType"] = json!("agent");
    }

    body
}

// -- Message conversion --

/// Project a context onto Gemini's `contents`, collecting the deviations the
/// projection makes.
///
/// Gemini has no system role inside `contents` and reads a tool list only at
/// the head of a request: the leading system run is the caller's
/// `systemInstruction`, every later system message goes in place as user text
/// in a system envelope, and a `Tools` block renders nothing because the caller
/// sends the set in force at the end of the context.
fn build_contents(
    messages: &[Message],
    model_id: &str,
    variant: GeminiVariant,
    resolved: &media::ResolvedMap,
    deviations: &mut Vec<Deviation>,
) -> Vec<Value> {
    let requires_signature = !is_gemini2(model_id);
    let leading_system = projection::split_leading_system(messages).0.len();

    // Each block's Gemini facet, read once for every pass below.
    let facets: Vec<Vec<Option<GeminiBlockFacet>>> = messages.iter()
        .map(|m| m.content.iter().enumerate()
            .map(|(block_index, block)| projection::read_facet::<GeminiBlockFacet>(block, &m.id, block_index))
            .collect())
        .collect();

    // Every call with its result goes as a native functionCall and
    // functionResponse, whichever model made it, so one set governs both
    // halves and the model is never handed a result for a call it does not
    // see. Antigravity fails on calls in history, so there every call and
    // result goes as text.
    let native: HashSet<&str> = match variant {
        GeminiVariant::Antigravity => HashSet::new(),
        GeminiVariant::Cli | GeminiVariant::ApiKey => ri::complete_tool_pairs(messages),
    };
    let mut tool_names: HashMap<&str, &str> = HashMap::new();
    let mut ids_generated_by_ri: HashSet<&str> = HashSet::new();
    for (msg, message_facets) in messages.iter().zip(&facets) {
        for (block, facet) in msg.content.iter().zip(message_facets) {
            if let BlockKind::ToolUse { id, name, .. } = &block.kind {
                tool_names.insert(id, name);
                if facet.as_ref().is_some_and(|f| f.id_generated_by_ri) {
                    ids_generated_by_ri.insert(id);
                }
            }
        }
    }

    // The request head carries the set in force at the end of the context, so
    // every declaration after the first names a set the model never read at the
    // point the context declared it.
    let later_declarations = messages.iter()
        .flat_map(|m| m.content.iter().enumerate().map(move |(b, c)| (m, b, c)))
        .filter(|(_, _, c)| matches!(c.kind, BlockKind::Tools { .. }))
        .skip(1);
    for (msg, b, _) in later_declarations {
        deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolsHoisted });
    }

    let mut contents: Vec<Value> = Vec::new();

    for (index, (msg, message_facets)) in messages.iter().zip(&facets).enumerate() {
        // The leading run is `systemInstruction`, built by the caller.
        if index < leading_system { continue; }

        if msg.role == Role::System {
            deviations.push(Deviation { message: msg.id.clone(), block: None, by: Side::Client, kind: DeviationKind::SystemDemotedToUser });
            let text = projection::joined_text(std::slice::from_ref(msg));
            if !text.is_empty() {
                push_parts(&mut contents, "user", vec![json!({ "text": projection::wrap_in_system_message(&text) })]);
            }
            continue;
        }

        let blocks = projection::join_foreign_text_runs::<GeminiBlockFacet>(msg);
        let filtered: Vec<(usize, &ContentBlock)> = blocks.iter()
            .map(|(b, block)| (*b, block.as_ref()))
            .filter(|(_, c)| !matches!(c.kind, BlockKind::Error { .. }))
            .collect();

        if filtered.is_empty() { continue; }

        let has_tool_results = filtered.iter().any(|(_, c)| matches!(c.kind, BlockKind::ToolResult { .. }));

        if has_tool_results {
            // A tool-result message becomes one user Content. Each result is a
            // native functionResponse when its call is sent natively,
            // otherwise read-only text -- emitting a functionResponse whose
            // functionCall was demoted hands the model a result for a call it never
            // made. Media carried inside a result is hoisted to sibling parts either
            // way, so bytes are never lost on downgrade.
            let mut parts: Vec<Value> = Vec::new();
            let mut hoisted: Vec<Value> = Vec::new();
            for &(b, c) in &filtered {
                if let BlockKind::ToolResult { tool_use_id, content, is_error, .. } = &c.kind {
                    if native.contains(tool_use_id.as_str()) {
                        let tool_name = tool_names.get(tool_use_id.as_str())
                            .copied()
                            .unwrap_or_else(|| {
                                tracing::warn!("No tool name found for tool_use_id [{}]", tool_use_id);
                                "unknown"
                            });
                        // as_text_or_placeholder so a Blob yields descriptive text
                        // in the functionResponse, not an empty string.
                        let output_text: String = content.iter()
                            .map(|b| b.as_text_or_placeholder())
                            .collect::<Vec<_>>()
                            .join("\n");
                        let response = if *is_error {
                            json!({ "error": output_text })
                        } else {
                            json!({ "output": output_text })
                        };
                        let mut function_response = json!({ "name": tool_name, "response": response });
                        if !ids_generated_by_ri.contains(tool_use_id.as_str()) {
                            function_response["id"] = json!(tool_use_id);
                        }
                        parts.push(json!({ "functionResponse": function_response }));
                    } else {
                        deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolResultDemotedToText });
                        if let Some(t) = c.tool_as_text() {
                            parts.push(json!({ "text": t }));
                        }
                    }
                    // Hoist any injectable inner blob to a sibling media part.
                    for inner in content {
                        if let BlockKind::Blob { hash, .. } = &inner.kind {
                            match resolved.get(hash) {
                                Some(media::Resolved::Inline { media_type, b64 }) => {
                                    hoisted.push(json!({ "inlineData": { "mimeType": media_type, "data": b64 } }));
                                }
                                Some(media::Resolved::FileUri { media_type, uri }) => {
                                    hoisted.push(json!({ "fileData": { "mimeType": media_type, "fileUri": uri } }));
                                }
                                // The placeholder text already rides in the
                                // response text built above.
                                _ => deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder }),
                            }
                        }
                    }
                }
            }
            // Media after the responses, all within the one Content.
            parts.extend(hoisted);
            push_parts(&mut contents, "user", parts);
            continue;
        }

        let gemini_role = match msg.role {
            Role::Assistant => "model",
            // A system message never reaches here; the branch above demotes it.
            Role::User | Role::System => "user",
        };

        // Blocks that keep this message's role accumulate in `parts`. Anything
        // that can't go as this model's own protocol -- thinking from another
        // model, or a server call that cannot go back natively -- accumulates
        // in `demoted_parts` and is emitted as a trailing user Content (after
        // this message's prose; any intra-message interleaving is flattened),
        // so the model reads it as an external observation rather than its own
        // behavior to imitate. (A demotion left in the model turn is few-shot
        // bait: Gemini echoes the text shape, emitting phantom non-executing
        // "tool calls" or literal `[thinking: ...]` prose in place of native
        // thought.)
        //
        // A `thoughtSignature` is bound to the part it arrived on. Gemini puts a
        // turn's signature on its first functionCall or on its final text part,
        // never on the thought summary, and the server restores the turn's
        // reasoning from that signature alone. A `thought: true` part without a
        // signature is billed and not read (verified live 2026-10-13 on
        // gemini-4-argon). So this model's own summaries do not go back: the
        // sibling part's signature carries them, and the turn's reasoning is
        // lost only when no emitted part carries one.
        let is_assistant_message = msg.role == Role::Assistant;
        let server_parts_go_natively = server_parts_go_natively(msg, message_facets, model_id, variant);
        let mut parts: Vec<Value> = Vec::new();
        let mut demoted_parts: Vec<Value> = Vec::new();
        let mut unsent_thinking_blocks: Vec<usize> = Vec::new();
        let mut is_first_call = true;
        for (b, block) in filtered {
            let facet = message_facets[b].as_ref();
            match &block.kind {
                BlockKind::Text { text } => {
                    // A signature goes back only in the model's own turn. A
                    // signed empty part is Gemini's own shape for a turn whose
                    // visible text ended before its signature arrived.
                    let facet = facet.filter(|_| is_assistant_message);
                    let signed = facet.is_some_and(|f| f.thought_signature.is_some());
                    if text.trim().is_empty() && !signed { continue; }
                    parts.extend(build_part_for_request(block, facet, resolved, msg, b, deviations));
                }
                BlockKind::Thinking { thinking } => {
                    // Only this model's own signature goes back: a signature
                    // from another Gemini model is accepted but restores
                    // nothing, and another provider's thinking has no Gemini
                    // facet.
                    match facet.filter(|f| is_assistant_message && f.model == model_id) {
                        Some(own) if own.thought_signature.is_some() => {
                            parts.extend(build_part_for_request(block, Some(own), resolved, msg, b, deviations));
                        }
                        Some(_) => unsent_thinking_blocks.push(b),
                        None => match projection::thinking_as_text(thinking) {
                            Some(t) => {
                                deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText });
                                demoted_parts.push(json!({ "text": t }));
                            }
                            None => deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason: DropReason::TokenAbsent } }),
                        },
                    }
                }
                BlockKind::ToolUse { id, .. } => {
                    if native.contains(id.as_str()) {
                        if let Some(mut part) = build_part_for_request(block, facet, resolved, msg, b, deviations) {
                            // Gemini 3 validates a signature on the first
                            // call of each step. A call made by another
                            // model, or stored without its signature, takes
                            // the value Gemini documents for calls it did
                            // not sign.
                            if is_first_call && requires_signature && part.get("thoughtSignature").is_none() {
                                part["thoughtSignature"] = json!(UNSIGNED_CALL_SIGNATURE);
                            }
                            is_first_call = false;
                            parts.push(part);
                        }
                    } else {
                        deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolCallDemotedToText });
                        if let Some(t) = block.tool_as_text() {
                            demoted_parts.push(json!({ "text": t }));
                        }
                    }
                }
                BlockKind::ServerCall { name, input, output, is_error } => {
                    let is_gemini_part = facet.is_some();
                    let sent = (is_gemini_part && server_parts_go_natively)
                        .then(|| build_part_for_request(block, facet, resolved, msg, b, deviations))
                        .flatten();
                    match sent {
                        Some(part) => parts.push(part),
                        None => {
                            deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ServerCallDemotedToText });
                            demoted_parts.push(json!({ "text": projection::server_call_as_text(name, input.as_ref(), output.as_ref(), *is_error) }));
                        }
                    }
                }
                BlockKind::UnparsedBlock { .. } => {
                    match facet.filter(|_| is_assistant_message).and_then(|f| build_part_for_request(block, Some(f), resolved, msg, b, deviations)) {
                        Some(part) => parts.push(part),
                        None => deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::UnparsedBlockDropped }),
                    }
                }
                BlockKind::ToolResult { .. } => {}
                BlockKind::Blob { hash, .. } => {
                    // Media the model wrote goes back as the part it was,
                    // name included.
                    let own_media = facet.filter(|_| is_assistant_message);
                    if let Some(part) = own_media.and_then(|f| build_part_for_request(block, Some(f), resolved, msg, b, deviations)) {
                        parts.push(part);
                        continue;
                    }
                    parts.push(match resolved.get(hash) {
                        Some(media::Resolved::Inline { media_type, b64 }) => {
                            json!({ "inlineData": { "mimeType": media_type, "data": b64 } })
                        }
                        Some(media::Resolved::FileUri { media_type, uri }) => {
                            json!({ "fileData": { "mimeType": media_type, "fileUri": uri } })
                        }
                        Some(media::Resolved::Placeholder(t)) => {
                            deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                            json!({ "text": t })
                        }
                        None => {
                            deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                            json!({ "text": block.as_text_or_placeholder() })
                        }
                    });
                }
                BlockKind::Error { .. } | BlockKind::Tools { .. } => {}
            }
        }

        let has_real_signature = parts.iter().any(|p| p.get("thoughtSignature").is_some_and(|s| s != UNSIGNED_CALL_SIGNATURE));
        if !has_real_signature {
            for b in unsent_thinking_blocks {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason: DropReason::TokenAbsent } });
            }
        }
        push_parts(&mut contents, gemini_role, parts);
        push_parts(&mut contents, "user", demoted_parts);
    }

    contents
}

/// The `thoughtSignature` Gemini documents for a function call it did not
/// sign, such as one made by another model.
const UNSIGNED_CALL_SIGNATURE: &str = "skip_thought_signature_validator";

/// Whether the Gemini server parts of a message go back as the parts they
/// were. Gemini loses the evidence of a turn whose server parts are not all
/// present, so they go all together or not at all: in the model's own turn,
/// to the model that wrote them, on the API that ran them, each call with
/// its result, and each in a shape `build_part` rebuilds. Each part goes with the id and signature it arrived with;
/// Gemini signs only some of them.
fn server_parts_go_natively(msg: &Message, facets: &[Option<GeminiBlockFacet>], model_id: &str, variant: GeminiVariant) -> bool {
    if variant != GeminiVariant::ApiKey || msg.role != Role::Assistant {
        return false;
    }
    let mut call_ids: HashSet<&str> = HashSet::new();
    let mut result_ids: HashSet<&str> = HashSet::new();
    for (block, facet) in msg.content.iter().zip(facets) {
        let (BlockKind::ServerCall { input, output, .. }, Some(facet)) = (&block.kind, facet) else { continue };
        let Some(id) = facet.id.as_deref() else { return false };
        if facet.model != model_id {
            return false;
        }
        match (input, output) {
            (Some(_), None) => call_ids.insert(id),
            (None, Some(_)) => result_ids.insert(id),
            _ => return false,
        };
    }
    call_ids == result_ids
}

/// Append `parts` to `contents` under `role`, merging into the trailing Content
/// when it already carries that role. Gemini 400s on two consecutive same-role
/// Contents, so every Content is built here -- which also guarantees each one
/// already has a `parts` array for the merge to extend. Empty `parts` is a no-op.
fn push_parts(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if parts.is_empty() { return; }
    if let Some(last) = contents.last_mut() {
        if last.get("role").and_then(|r| r.as_str()) == Some(role) {
            if let Some(arr) = last.get_mut("parts").and_then(|p| p.as_array_mut()) {
                arr.extend(parts);
                return;
            }
        }
    }
    contents.push(json!({ "role": role, "parts": parts }));
}

/// The block as the Gemini part it was. A block whose facet records a
/// rebuild difference is reported, because the form sent is ri's rebuild and
/// not what the API sent.
fn build_part_for_request(
    block: &ContentBlock,
    facet: Option<&GeminiBlockFacet>,
    resolved: &media::ResolvedMap,
    msg: &Message,
    block_index: usize,
    deviations: &mut Vec<Deviation>,
) -> Option<Value> {
    let part = build_part(&block.kind, facet, resolved)?;
    if facet.is_some_and(|f| f.rebuild_difference.is_some()) {
        deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlockChangedByRebuild });
    }
    Some(part)
}

fn is_gemini2(model_id: &str) -> bool {
    model_id.starts_with("gemini-2")
}

fn build_thinking_config(level: ThinkingLevel, model: &Model) -> Option<Value> {
    if !model.reasoning {
        return None;
    }
    if is_gemini2(&model.id) {
        let thinking_budget = match level {
            ThinkingLevel::Off => return None,
            ThinkingLevel::Low => 2048,
            ThinkingLevel::Medium => 8192,
            ThinkingLevel::High => 16384,
            ThinkingLevel::XHigh => 32768,
        };
        return Some(json!({ "includeThoughts": true, "thinkingBudget": thinking_budget }));
    }
    let is_pro = model.id.contains("3-pro") || model.id.contains("3.1-pro");
    let thinking_level = match level {
        ThinkingLevel::Off | ThinkingLevel::Low => "LOW",
        ThinkingLevel::Medium => if is_pro { "HIGH" } else { "MEDIUM" },
        ThinkingLevel::High | ThinkingLevel::XHigh => "HIGH",
    };
    Some(json!({ "includeThoughts": true, "thinkingLevel": thinking_level }))
}

/// What a Gemini part holds beyond ri's canonical kind: the fields the API
/// needs back on a later turn, and the model that wrote the part. Every
/// thinking, server, media, and unparsed block parsed from a finished part
/// carries one. A text or call block carries one when its part was signed,
/// when ri generated the call's id, or when its rebuild differed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GeminiBlockFacet {
    /// The model that served the reply, as the response's `modelVersion`
    /// names it, or the requested model when no response chunk names one.
    model: String,
    /// The part's `thoughtSignature`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    thought_signature: Option<String>,
    /// The id of a server part, which pairs a call with its result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    /// The API sent the call without an id, so ri generated the block's id,
    /// which the rebuilt part leaves out.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    id_generated_by_ri: bool,
    /// How ri's rebuild of the part differed from what the API sent, one
    /// difference per line. Each request that sends the rebuild reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rebuild_difference: Option<String>,
}

impl GeminiBlockFacet {
    fn new(model: &str) -> Self {
        Self { model: model.to_string(), thought_signature: None, id: None, id_generated_by_ri: false, rebuild_difference: None }
    }
}

impl Facet for GeminiBlockFacet {
    const KEY: &'static str = "gemini-generate-content";
}

/// The `ServerCall` name of Gemini's code execution, whose parts
/// (`executableCode`, `codeExecutionResult`) name no tool type.
const CODE_EXECUTION: &str = "code_execution";

/// One finished Gemini part read into ri's kind, the Gemini facet, and the
/// media bytes the block names, which the caller stores.
struct ParsedPart {
    kind: BlockKind,
    facet: Option<GeminiBlockFacet>,
    media: Option<Vec<u8>>,
}

/// Read one finished Gemini part into ri's kind and the Gemini facet. A text
/// part is a run of streamed chunks merged into one. A call the API sent
/// without an id, or with an empty one, gets the id `{name}_{generated_id_suffix}`.
/// A part of a type ri does not read, or media that is not base64, is kept
/// whole as an `UnparsedBlock`.
fn parse_part(part: &Value, served_model: &str, generated_id_suffix: &str) -> ParsedPart {
    let mut facet = GeminiBlockFacet::new(served_model);
    facet.thought_signature = part["thoughtSignature"].as_str().map(String::from);
    let signed = facet.thought_signature.is_some();
    let without_id = |fields: &Value| -> Value {
        let mut fields = fields.clone();
        if let Some(fields) = fields.as_object_mut() { fields.remove("id"); }
        fields
    };
    let parsed = |kind, facet| ParsedPart { kind, facet, media: None };
    if let Some(text) = part["text"].as_str() {
        if part["thought"].as_bool() == Some(true) {
            return parsed(BlockKind::Thinking { thinking: text.to_string() }, Some(facet));
        }
        return parsed(BlockKind::Text { text: text.to_string() }, signed.then_some(facet));
    }
    if let Some(call) = part.get("functionCall") {
        let name = call["name"].as_str().unwrap_or("").to_string();
        let (id, id_generated_by_ri) = match call["id"].as_str().filter(|id| !id.is_empty()) {
            Some(id) => (id.to_string(), false),
            None => (format!("{name}_{generated_id_suffix}"), true),
        };
        let facet = Some(GeminiBlockFacet { id_generated_by_ri, ..facet })
            .filter(|f| f.thought_signature.is_some() || f.id_generated_by_ri);
        return parsed(BlockKind::ToolUse { id, name, input: call["args"].clone() }, facet);
    }
    let server_part = [("toolCall", true), ("toolResponse", false), ("executableCode", true), ("codeExecutionResult", false)]
        .into_iter()
        .find_map(|(key, is_call)| part.get(key).map(|fields| (key, is_call, fields)));
    if let Some((key, is_call, fields)) = server_part {
        facet.id = fields["id"].as_str().map(String::from);
        let kind = match key {
            "toolCall" => BlockKind::ServerCall {
                name: fields["toolType"].as_str().unwrap_or_default().to_string(),
                input: fields.get("args").cloned(),
                output: None,
                is_error: false,
            },
            "toolResponse" => BlockKind::ServerCall {
                name: fields["toolType"].as_str().unwrap_or_default().to_string(),
                input: None,
                output: fields.get("response").cloned(),
                is_error: false,
            },
            _ => BlockKind::ServerCall {
                name: CODE_EXECUTION.to_string(),
                input: is_call.then(|| without_id(fields)),
                output: (!is_call).then(|| without_id(fields)),
                is_error: !is_call && fields["outcome"].as_str() != Some("OUTCOME_OK"),
            },
        };
        return parsed(kind, Some(facet));
    }
    if let Some(media) = part.get("inlineData") {
        let data = media["data"].as_str().unwrap_or_default();
        match base64::engine::general_purpose::STANDARD.decode(data) {
            Ok(bytes) => {
                let kind = BlockKind::Blob {
                    media_type: media["mimeType"].as_str().unwrap_or_default().to_string(),
                    hash: ri::blob::hash_bytes(&bytes),
                    name: media["displayName"].as_str().map(String::from),
                    size: bytes.len() as u64,
                };
                return ParsedPart { kind, facet: Some(facet), media: Some(bytes) };
            }
            Err(e) => tracing::warn!("Gemini sent media whose data is not base64, so ri keeps the part whole: {}", e),
        }
    }
    let original_json = part.clone();
    facet.thought_signature = None;
    parsed(BlockKind::UnparsedBlock { original_json }, Some(facet))
}

/// The Gemini part for a block of a kind the API sends, built from the kind,
/// the Gemini facet, and the request's resolved media, or `None` for a kind
/// the API never sends or media that is not inline. Projection builds what
/// it sends from this form, and the rebuild check compares it with what the
/// API sent, so the two cannot drift apart.
fn build_part(kind: &BlockKind, facet: Option<&GeminiBlockFacet>, resolved: &media::ResolvedMap) -> Option<Value> {
    let with_id = |fields: &Value| -> Value {
        let mut fields = fields.clone();
        if let (Some(fields), Some(id)) = (fields.as_object_mut(), facet.and_then(|f| f.id.as_ref())) {
            fields.insert("id".into(), json!(id));
        }
        fields
    };
    let mut part = match kind {
        BlockKind::Text { text } => json!({ "text": text }),
        BlockKind::Thinking { thinking } => json!({ "text": thinking, "thought": true }),
        BlockKind::ToolUse { id, name, input } => {
            let mut call = json!({ "name": name, "args": input });
            if !facet.is_some_and(|f| f.id_generated_by_ri) {
                call["id"] = json!(id);
            }
            json!({ "functionCall": call })
        }
        BlockKind::ServerCall { name, input, output, .. } => match (name.as_str(), input, output) {
            (CODE_EXECUTION, Some(input), None) => json!({ "executableCode": with_id(input) }),
            (CODE_EXECUTION, None, Some(output)) => json!({ "codeExecutionResult": with_id(output) }),
            (_, Some(input), None) => json!({ "toolCall": with_id(&json!({ "toolType": name, "args": input })) }),
            (_, None, Some(output)) => json!({ "toolResponse": with_id(&json!({ "toolType": name, "response": output })) }),
            _ => return None,
        },
        BlockKind::Blob { hash, name, .. } => {
            let Some(media::Resolved::Inline { media_type, b64 }) = resolved.get(hash) else { return None };
            let mut media = json!({ "mimeType": media_type, "data": b64 });
            if let Some(name) = name {
                media["displayName"] = json!(name);
            }
            json!({ "inlineData": media })
        }
        BlockKind::UnparsedBlock { original_json } => return Some(original_json.clone()),
        BlockKind::Tools { .. } | BlockKind::ToolResult { .. } | BlockKind::Error { .. } => return None,
    };
    if let Some(signature) = facet.and_then(|f| f.thought_signature.as_ref()) {
        part["thoughtSignature"] = json!(signature);
    }
    Some(part)
}

// -- SSE interpretation --

struct GeminiState {
    /// The run of text parts the API is still sending, merged into one part:
    /// thought summaries or visible text, never both.
    text_run: Option<Map<String, Value>>,
    requested_model: String,
    /// The model serving the reply, once a response chunk names it.
    served_model: Option<String>,
    /// The response's `responseId`, once a chunk names it. Ids ri
    /// generates for calls include it, so two replies never share one.
    response_id: Option<String>,
    /// How many function calls the reply has made so far.
    function_call_count: u64,
    /// The bytes of media blocks emitted since the driver last stored them.
    media_to_store: Vec<Vec<u8>>,
    usage: Usage,
    done: bool,
}

impl GeminiState {
    fn new(requested_model: &str) -> Self {
        Self {
            text_run: None,
            requested_model: requested_model.to_string(),
            served_model: None,
            response_id: None,
            function_call_count: 0,
            media_to_store: Vec::new(),
            usage: Usage::default(),
            done: false,
        }
    }

    /// The model the reply's blocks record: the served model, or the
    /// requested model until a chunk names one.
    fn served_or_requested_model(&self) -> &str {
        self.served_model.as_deref().unwrap_or(&self.requested_model)
    }

    fn emit_usage(&self, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        let u = &self.usage;
        if u.input_tokens > 0 || u.output_tokens > 0 {
            out.push(Ok(StreamEvent::Usage(u.clone())));
        }
    }

    fn interpret_sse(&mut self, sse: &SseEvent) -> Vec<Result<StreamEvent, ApiError>> {
        let mut out = Vec::new();

        if sse.data.is_empty() { return out; }
        if sse.data == "[DONE]" {
            self.finish_text_run(&mut out);
            self.emit_usage(&mut out);
            out.push(Ok(StreamEvent::Done));
            self.done = true;
            return out;
        }

        let chunk: Value = match serde_json::from_str(&sse.data) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("Gemini sent a stream event that is not JSON, so ri skips it: {}", e);
                return out;
            }
        };

        let response = chunk.get("response").unwrap_or(&chunk);

        if let Some(error) = chunk.get("error").or_else(|| response.get("error")) {
            // Surface this as a classified error so a retryable
            // rate-limit/overload here rides out through the same policy as an
            // HTTP error rather than ending the turn. An open run of text is
            // unfinished, so the accumulator keeps it as a partial block.
            let code = error.get("code").and_then(|c| c.as_u64()).unwrap_or(0) as u16;
            let body = serde_json::json!({ "error": error }).to_string();
            out.push(Err(classify_error(code, &body, None)));
            self.done = true;
            return out;
        }

        self.record_served_model(response);
        if let Some(id) = response["responseId"].as_str() {
            self.response_id = Some(id.to_string());
        }
        self.record_usage(response);

        let candidate = match response.get("candidates").and_then(|c| c.get(0)) {
            Some(c) => c,
            None => {
                if let Some(reason) = response["promptFeedback"]["blockReason"].as_str() {
                    self.end_with_blocked_prompt(reason, &response["promptFeedback"], &mut out);
                }
                return out;
            }
        };

        if let Some(parts) = candidate.get("content")
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
        {
            for part in parts {
                self.process_part(part, &mut out);
            }
        }

        if let Some(reason) = candidate.get("finishReason").and_then(|r| r.as_str()) {
            self.finish_text_run(&mut out);
            if self.served_model.is_none() {
                tracing::warn!(
                    "Gemini named no model in its reply, so the reply's blocks record the requested model [{}]",
                    self.requested_model
                );
            }
            let stop_reason = stop_reason_of(reason);
            if stop_reason == StopReason::Refusal {
                let mut explanation = format!("Gemini stopped the reply (finish reason [{reason}])");
                if let Some(message) = candidate["finishMessage"].as_str() {
                    explanation.push_str(": ");
                    explanation.push_str(message);
                }
                out.push(Ok(StreamEvent::Error(explanation)));
            }
            self.end_response(stop_reason, &mut out);
        }

        out
    }

    /// Read the chunk's usage. Gemini repeats the running totals on every
    /// chunk, so the last chunk's counts hold. The prompt ri sent and the
    /// tool results Gemini added on its own side are both input.
    fn record_usage(&mut self, response: &Value) {
        let Some(um) = response.get("usageMetadata") else { return };
        if let Some(n) = um["promptTokenCount"].as_u64() {
            self.usage.input_tokens = n + um["toolUsePromptTokenCount"].as_u64().unwrap_or(0);
        }
        let candidates_token_count = um["candidatesTokenCount"].as_u64();
        let thoughts_token_count = um["thoughtsTokenCount"].as_u64();
        if candidates_token_count.is_some() || thoughts_token_count.is_some() {
            self.usage.output_tokens = candidates_token_count.unwrap_or(0) + thoughts_token_count.unwrap_or(0);
        }
        if let Some(n) = um["cachedContentTokenCount"].as_u64() { self.usage.cache_read_tokens = n; }
        self.usage.extras = Some(um.clone());
    }

    /// Gemini refused the prompt before writing anything: the response has
    /// no candidate, only the reason.
    fn end_with_blocked_prompt(&mut self, reason: &str, feedback: &Value, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        tracing::warn!("Gemini blocked the prompt (block reason [{}])", reason);
        let mut explanation = format!("Gemini blocked the prompt and wrote no reply (block reason [{reason}])");
        if let Some(message) = feedback["blockReasonMessage"].as_str() {
            explanation.push_str(": ");
            explanation.push_str(message);
        }
        out.push(Ok(StreamEvent::Error(explanation)));
        self.end_response(StopReason::Refusal, out);
    }

    fn end_response(&mut self, stop_reason: StopReason, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        self.emit_usage(out);
        out.push(Ok(StreamEvent::StopReason(stop_reason)));
        out.push(Ok(StreamEvent::Done));
        self.done = true;
    }

    /// Record the model a response chunk names. Every chunk names the same
    /// one, so a model other than the requested one is reported once.
    fn record_served_model(&mut self, response: &Value) {
        let Some(served) = response["modelVersion"].as_str() else { return };
        if self.served_model.as_deref() == Some(served) { return; }
        if served != self.requested_model {
            tracing::warn!(
                "Gemini served the reply with model [{}] although ri requested [{}]. The reply's blocks record [{}], \
                 so a later request to [{}] reads the reply's thought summaries as another model's.",
                served, self.requested_model, served, self.requested_model
            );
        }
        self.served_model = Some(served.to_string());
    }

    fn process_part(&mut self, part: &Value, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        let mut part = part.clone();
        normalize_part(&mut part);
        let Some(fields) = part.as_object() else {
            tracing::warn!("Gemini sent a part that is not an object, which ri leaves out of the reply: {}", part);
            return;
        };
        if let Some(text) = fields.get("text").and_then(Value::as_str) {
            self.continue_text_run(&part, fields, text, out);
            return;
        }
        self.finish_text_run(out);
        if fields.contains_key("functionCall") {
            self.function_call_count += 1;
        }
        let block = self.finish_part(&part);
        // A part other than text arrives whole, so its live events and its
        // finished block go out together.
        match &block.kind {
            BlockKind::ToolUse { id, name, input } => {
                out.push(Ok(StreamEvent::ToolCallStart { id: id.clone(), name: name.clone() }));
                out.push(Ok(StreamEvent::ToolCallDelta { id: id.clone(), json_fragment: input.to_string() }));
            }
            BlockKind::Text { text } => {
                out.push(Ok(StreamEvent::TextStart));
                out.push(Ok(StreamEvent::TextDelta(text.clone())));
            }
            _ => {}
        }
        out.push(Ok(StreamEvent::BlockEnd(block)));
    }

    /// Add a text part to the run of text the API is still sending. A part of
    /// the other kind first finishes the run, and a signed part finishes the
    /// run after itself, because its signature belongs to the text up to the
    /// part it arrived on. An empty part with nothing else on it adds nothing,
    /// so it neither opens a run nor finishes one.
    fn continue_text_run(&mut self, part: &Value, fields: &Map<String, Value>, text: &str, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        if text.is_empty() && fields.keys().all(|k| k == "text" || k == "thought") {
            return;
        }
        let is_thought = fields.get("thought").and_then(Value::as_bool) == Some(true);
        if self.text_run.as_ref().is_some_and(|run| (run.get("thought").and_then(Value::as_bool) == Some(true)) != is_thought) {
            self.finish_text_run(out);
        }
        if self.text_run.is_none() {
            out.push(Ok(if is_thought { StreamEvent::ThinkingStart } else { StreamEvent::TextStart }));
        }
        let run = self.text_run.get_or_insert_with(Map::new);
        let mut merged_text = match run.remove("text") {
            Some(Value::String(s)) => s,
            _ => String::new(),
        };
        merged_text.push_str(text);
        for (key, value) in fields {
            run.insert(key.clone(), value.clone());
        }
        run.insert("text".into(), Value::String(merged_text));
        if !text.is_empty() {
            out.push(Ok(if is_thought { StreamEvent::ThinkingDelta(text.to_string()) } else { StreamEvent::TextDelta(text.to_string()) }));
        }
        if part["thoughtSignature"].is_string() {
            self.finish_text_run(out);
        }
    }

    /// Finish the run of text, if one is open, and emit its block.
    fn finish_text_run(&mut self, out: &mut Vec<Result<StreamEvent, ApiError>>) {
        let Some(run) = self.text_run.take() else { return };
        let block = self.finish_part(&Value::Object(run));
        out.push(Ok(StreamEvent::BlockEnd(block)));
    }

    /// Turn a part the API has finished sending into ri's block, and check
    /// that the block rebuilds into what the API sent. A difference is logged
    /// and recorded in the facet. Media bytes wait in `media_to_store`.
    fn finish_part(&mut self, part: &Value) -> ContentBlock {
        let generated_id_suffix = match &self.response_id {
            Some(response_id) => format!("{}_{}", response_id, self.function_call_count),
            None => self.function_call_count.to_string(),
        };
        let ParsedPart { kind, mut facet, media } = parse_part(part, self.served_or_requested_model(), &generated_id_suffix);
        if let BlockKind::UnparsedBlock { .. } = kind {
            tracing::warn!("Gemini sent a [{}] part, which ri keeps whole, and only Gemini reads it back", part_type(part));
        }
        let mut sent_media = media::ResolvedMap::new();
        if let (BlockKind::Blob { hash, media_type, .. }, Some(b64)) = (&kind, part["inlineData"]["data"].as_str()) {
            sent_media.insert(hash.clone(), media::Resolved::Inline { media_type: media_type.clone(), b64: b64.to_string() });
        }
        let rebuilt_part = build_part(&kind, facet.as_ref(), &sent_media).unwrap_or(Value::Null);
        if let Some(difference) = find_json_difference(part, &rebuilt_part) {
            tracing::warn!(
                "Gemini sent a [{}] part that ri does not rebuild exactly, so later requests send ri's form. \
                 Each line compares what Gemini sent (expected) with ri's form (found):\n{}",
                part_type(part), difference
            );
            facet
                .get_or_insert_with(|| GeminiBlockFacet::new(self.served_or_requested_model()))
                .rebuild_difference = Some(difference);
        }
        self.media_to_store.extend(media);
        let mut block = ContentBlock::from(kind);
        if let Some(facet) = facet {
            if let Err(e) = block.set_facet(&facet) {
                tracing::error!("ri could not store the Gemini facet of a [{}] part: {}", part_type(part), e);
            }
        }
        block
    }
}

/// ri's stop reason for a Gemini finish reason. Gemini ends a turn it will
/// continue with `CONTINUATION`, which ri does not continue.
fn stop_reason_of(finish_reason: &str) -> StopReason {
    match finish_reason {
        "STOP" => StopReason::EndTurn,
        "CONTINUATION" => StopReason::PauseTurn,
        "MAX_TOKENS" => {
            tracing::info!("the model stopped at the output token limit (finish reason [MAX_TOKENS])");
            StopReason::MaxTokens
        }
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => StopReason::Refusal,
        reason if reason.starts_with("IMAGE_") => StopReason::Refusal,
        "MISSING_THOUGHT_SIGNATURE" => {
            tracing::error!("Gemini stopped the reply because a request from ri lacked a thought signature (finish reason [MISSING_THOUGHT_SIGNATURE])");
            StopReason::Unrecognized(finish_reason.to_string())
        }
        other => {
            tracing::warn!("Gemini ended the reply with finish reason [{}], which ri does not recognize", other);
            StopReason::Unrecognized(other.to_string())
        }
    }
}

/// Bring a part the API sent to the form ri rebuilds, where the two differ
/// only in how they write the same thing: `thought: false` and an empty
/// `thoughtSignature` are the defaults, and a call without `args` has empty
/// arguments. Every part is normalized as it arrives, so a run of text merges
/// normalized parts.
fn normalize_part(part: &mut Value) {
    let Some(fields) = part.as_object_mut() else { return };
    if fields.get("thought") == Some(&Value::Bool(false)) {
        fields.remove("thought");
    }
    if fields.get("thoughtSignature") == Some(&Value::String(String::new())) {
        fields.remove("thoughtSignature");
    }
    if let Some(call) = fields.get_mut("functionCall").and_then(Value::as_object_mut) {
        call.entry("args").or_insert_with(|| json!({}));
    }
}

/// The fields of a part other than its signature, which name its type in a
/// warning.
fn part_type(part: &Value) -> String {
    match part.as_object() {
        Some(fields) => fields.keys().filter(|k| *k != "thoughtSignature").cloned().collect::<Vec<_>>().join(", "),
        None => part.to_string(),
    }
}

impl SseInterpreter for GeminiState {
    fn interpret(&mut self, sse: &SseEvent) -> Vec<Result<StreamEvent, ApiError>> {
        self.interpret_sse(sse)
    }

    fn finish(&mut self) -> Vec<Result<StreamEvent, ApiError>> {
        if self.done { return Vec::new(); }
        let mut out = Vec::new();
        self.emit_usage(&mut out);
        out.push(Ok(StreamEvent::Done));
        out
    }
}

// -- System instructions --

const ANTIGRAVITY_SYSTEM_INSTRUCTION: &str = include_str!("prompts/antigravity_system.md");

/// Prompt injection to override Antigravity's baked-in system identity.
/// Without this, the model follows Google's hardcoded instructions (absolute paths,
/// web-app conventions, Antigravity branding) which conflict with ri's tool interface.
/// Fragile: depends on the model's willingness to honor overrides, which may change
/// between Gemini versions. If Antigravity starts ignoring this, the symptom will be
/// the model using absolute paths and calling itself "Antigravity."
const BRIDGE_PROMPT: &str = include_str!("prompts/antigravity_bridge.md");

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use ri::ToolSchema;

    const TARGET: &str = "gemini-3-flash-preview";
    const PRODUCER: &str = "gemini-4-argon";

    fn schema(name: &str) -> ToolSchema {
        ToolSchema {
            name: name.into(),
            description: format!("the {name} tool"),
            parameters: json!({ "type": "object", "properties": {}, "required": [] }),
        }
    }

    fn attach_gemini_facet(mut block: ContentBlock, model: &str, thought_signature: Option<&str>) -> ContentBlock {
        block.set_facet(&GeminiBlockFacet { thought_signature: thought_signature.map(String::from), ..GeminiBlockFacet::new(model) }).unwrap();
        block
    }

    fn facet(block: &ContentBlock) -> Option<GeminiBlockFacet> {
        block.facet::<GeminiBlockFacet>().map(Result::unwrap)
    }

    fn options(model_id: &str, messages: Vec<Message>) -> RequestOptions {
        let model = GeminiProvider::new(GeminiVariant::ApiKey)
            .models()
            .into_iter()
            .find(|m| m.id == model_id)
            .unwrap();
        let dir = std::env::temp_dir().join("ri-gemini-projection-test");
        RequestOptions {
            model,
            messages,
            thinking: ThinkingLevel::Low,
            max_tokens: Some(200),
            blobs: Arc::new(ri::Blobs::new(dir).unwrap()),
        }
    }

    fn projected(model_id: &str, messages: Vec<Message>) -> (Value, Vec<Deviation>) {
        let mut deviations: Vec<Deviation> = Vec::new();
        let body = build_api_key_body(&options(model_id, messages), &media::ResolvedMap::new(), &mut deviations);
        (body, deviations)
    }

    fn projected_with_media(model_id: &str, messages: Vec<Message>, resolved: &media::ResolvedMap) -> (Value, Vec<Deviation>) {
        let mut deviations: Vec<Deviation> = Vec::new();
        let body = build_api_key_body(&options(model_id, messages), resolved, &mut deviations);
        (body, deviations)
    }

    /// A session that started on Claude, moved to Gemini, and then narrowed
    /// its tools and changed its instructions mid-way. Gemini reads the
    /// instruction change as user text, the tool list only at the head, and
    /// only its own thinking signature.
    #[test]
    fn claude_session_continued_on_gemini_and_narrowed_midway() {
        let mut claude_thought = ContentBlock::thinking("claude reasoned");
        claude_thought.meta = Some(json!({ "anthropic-messages": { "model": "claude-opus-5-5", "signature": "c2ln" } }));
        let messages = vec![
            Message::new(Role::System, vec![
                ContentBlock::text("Be terse."),
                ContentBlock::tools(vec![schema("read"), schema("exec")]),
            ], None),
            Message::new(Role::User, vec![ContentBlock::text("go")], None),
            Message::new(Role::Assistant, vec![claude_thought, ContentBlock::text("a")], None),
            Message::new(Role::System, vec![
                ContentBlock::text("Answer in uppercase."),
                ContentBlock::tools(vec![schema("read")]),
            ], None),
            Message::new(Role::User, vec![ContentBlock::text("more")], None),
            Message::new(Role::Assistant, vec![
                attach_gemini_facet(ContentBlock::thinking("gemini reasoned"), TARGET, Some("c2ln")),
                ContentBlock::text("b"),
            ], None),
        ];
        let narrowed = messages[3].id.clone();
        let grafted = messages[2].id.clone();

        let (body, deviations) = projected(TARGET, messages);

        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be terse.");
        let declarations = body["tools"][0]["functionDeclarations"].as_array().unwrap();
        assert_eq!(declarations.len(), 1, "the head carries the set in force at the end");
        assert_eq!(declarations[0]["name"], "read");

        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 4);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[0]["parts"][0]["text"], "go");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[1]["parts"].as_array().unwrap().len(), 1, "a Claude thought never rides in the model turn");
        assert_eq!(contents[1]["parts"][0]["text"], "a");
        assert_eq!(contents[2]["role"], "user", "the Claude thought and the later system message ride as user text");
        assert_eq!(contents[2]["parts"][0]["text"], "[thinking: claude reasoned]");
        assert_eq!(contents[2]["parts"][1]["text"], "<system-message>\nAnswer in uppercase.\n</system-message>");
        assert_eq!(contents[2]["parts"][2]["text"], "more", "the user turn merges into that Content");
        assert_eq!(contents[3]["role"], "model");
        assert_eq!(contents[3]["parts"][0]["text"], "gemini reasoned");
        assert_eq!(contents[3]["parts"][0]["thought"], true);
        assert_eq!(contents[3]["parts"][0]["thoughtSignature"], "c2ln");

        assert_eq!(deviations, vec![
            Deviation { message: narrowed.clone(), block: Some(1), by: Side::Client, kind: DeviationKind::ToolsHoisted },
            Deviation { message: grafted, block: Some(0), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText },
            Deviation { message: narrowed, block: None, by: Side::Client, kind: DeviationKind::SystemDemotedToUser },
        ]);
    }

    /// One chunk of a streamed reply, in the shape the API sends it.
    fn chunk(parts: Vec<Value>, model: &str, finish_reason: Option<&str>) -> SseEvent {
        let mut candidate = json!({ "content": { "parts": parts, "role": "model" }, "index": 0 });
        if let Some(reason) = finish_reason {
            candidate["finishReason"] = json!(reason);
        }
        SseEvent {
            event_type: String::new(),
            data: json!({ "candidates": [candidate], "modelVersion": model, "responseId": "r1" }).to_string(),
        }
    }

    /// The blocks of one streamed Gemini reply: one part per chunk, with the
    /// finish reason on the last.
    fn streamed(parts: Vec<Value>, model: &str) -> Vec<ContentBlock> {
        let mut state = GeminiState::new(model);
        let mut accumulator = ri::StreamAccumulator::new();
        let last = parts.len() - 1;
        for (i, part) in parts.into_iter().enumerate() {
            let finish_reason = (i == last).then_some("STOP");
            for event in state.interpret_sse(&chunk(vec![part], model, finish_reason)) {
                accumulator.feed(&event.unwrap());
            }
        }
        accumulator.finish().content
    }

    /// A Gemini session continued on the same model: a tool-call turn, its
    /// results, and a text turn whose signature arrived on an empty part. The
    /// model's own summaries stay home, every signature goes back on the part
    /// it arrived on, and nothing it produced is a deviation.
    #[test]
    fn gemini_session_continued_on_the_same_model() {
        let tool_result = |id: &str| ContentBlock::tool_result(id, vec![ContentBlock::text("fn main() {}")], false, None);
        let messages = vec![
            Message::new(Role::System, vec![ContentBlock::tools(vec![schema("read")])], None),
            Message::new(Role::User, vec![ContentBlock::text("what is in main.rs")], None),
            Message::new(Role::Assistant, streamed(vec![
                json!({ "thought": true, "text": "**Reading the file**" }),
                json!({ "functionCall": { "name": "read", "args": { "path": "main.rs" } }, "thoughtSignature": "Y2FsbA==" }),
                json!({ "functionCall": { "name": "read", "args": { "path": "lib.rs" } } }),
            ], TARGET), None),
            Message::new(Role::User, vec![tool_result("read_r1_1"), tool_result("read_r1_2")], None),
            Message::new(Role::Assistant, streamed(vec![
                json!({ "thought": true, "text": "**Summarizing**" }),
                json!({ "text": "An empty main." }),
                json!({ "text": "", "thoughtSignature": "dGV4dA==" }),
            ], TARGET), None),
            Message::new(Role::User, vec![ContentBlock::text("and lib.rs?")], None),
            Message::new(Role::Assistant, streamed(vec![
                json!({ "thought": true, "text": "**Checking lib.rs**" }),
                json!({ "text": "", "thoughtSignature": "b25seQ==" }),
            ], TARGET), None),
            Message::new(Role::User, vec![ContentBlock::text("go on")], None),
            Message::new(Role::Assistant, vec![
                attach_gemini_facet(ContentBlock::thinking("**Stored before text signatures were kept**"), TARGET, None),
                ContentBlock::text("lib.rs is empty too."),
            ], None),
            Message::new(Role::User, vec![ContentBlock::text("thanks")], None),
        ];
        let unsigned_message = messages[8].id.clone();

        let (body, deviations) = projected(TARGET, messages);
        let contents = body["contents"].as_array().unwrap();

        assert_eq!(contents.len(), 9);
        assert_eq!(contents[1]["role"], "model");
        let calls = contents[1]["parts"].as_array().unwrap();
        assert_eq!(calls.len(), 2, "the thought summary stays home; the signature on the call carries it");
        assert_eq!(calls[0]["functionCall"]["name"], "read");
        assert_eq!(calls[0]["thoughtSignature"], "Y2FsbA==");
        assert!(calls[1].get("thoughtSignature").is_none());
        assert_eq!(contents[2]["parts"][0]["functionResponse"]["name"], "read");
        assert_eq!(contents[3]["role"], "model");
        assert_eq!(contents[3]["parts"][0]["text"], "An empty main.");
        assert_eq!(contents[3]["parts"][0]["thoughtSignature"], "dGV4dA==", "a signature on an empty trailing part goes back on the text");
        assert_eq!(contents[3]["parts"].as_array().unwrap().len(), 1);
        assert_eq!(contents[4]["parts"][0]["text"], "and lib.rs?");
        assert_eq!(contents[5]["role"], "model");
        assert_eq!(contents[5]["parts"], json!([{ "text": "", "thoughtSignature": "b25seQ==" }]), "a thought-only turn keeps its signed empty part");
        assert_eq!(contents[6]["parts"][0]["text"], "go on");
        assert_eq!(contents[7]["parts"], json!([{ "text": "lib.rs is empty too." }]));
        assert!(!body.to_string().contains("[thinking:"), "the model never reads its own summary as prose");
        assert_eq!(deviations, vec![
            Deviation { message: unsigned_message, block: Some(0), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason: DropReason::TokenAbsent } },
        ], "only the turn with no signature on the wire lost its reasoning");
    }

    /// Argon makes two parallel calls, one with an id and one without, then
    /// runs code that draws a chart, searches, and answers in text signed
    /// twice, with an empty thought part inside the answer. Its own next
    /// request sends every part back as it arrived, the chart included, and
    /// leaves out only the call id ri generated. Another Gemini model reads
    /// Argon's summary and server parts as text, and so does Argon once the
    /// search result is gone.
    #[test]
    fn parallel_calls_code_and_search_sent_back_to_their_model_and_another() {
        let calls = streamed(vec![
            json!({ "thought": true, "text": "**Planning**" }),
            json!({ "functionCall": { "id": "call_1", "name": "read", "args": { "path": "a" } }, "thoughtSignature": "Y2FsbA==" }),
            json!({ "functionCall": { "name": "read", "args": { "path": "b" } } }),
            json!({ "text": "" }),
        ], PRODUCER);
        let server_parts = vec![
            json!({ "executableCode": { "language": "PYTHON", "code": "print(1 + 1)\n", "id": "call_9" }, "thoughtSignature": "Y29kZQ==" }),
            json!({ "codeExecutionResult": { "outcome": "OUTCOME_OK", "output": "2\n", "id": "call_9" } }),
            json!({ "inlineData": { "mimeType": "image/png", "data": "cG5nLWJ5dGVz", "displayName": "plot.png" } }),
            json!({ "toolCall": { "toolType": "GOOGLE_SEARCH_WEB", "args": { "queries": ["x"] }, "id": "call_8" }, "thoughtSignature": "c2VhcmNo" }),
            json!({ "toolResponse": { "toolType": "GOOGLE_SEARCH_WEB", "response": { "search_suggestions": "<style/>" }, "id": "call_8" }, "thoughtSignature": "cmVzcA==" }),
        ];
        let mut answer_parts = server_parts.clone();
        answer_parts.extend([
            json!({ "text": "Both files ", "thought": false }),
            json!({ "thought": true, "text": "" }),
            json!({ "text": "are short.", "thoughtSignature": "bWlk" }),
            json!({ "text": " Done." }),
            json!({ "text": "", "thoughtSignature": "ZW5k" }),
        ]);
        let answer = streamed(answer_parts, PRODUCER);

        assert_eq!(calls.len(), 3, "the unsigned empty part after the calls is no block");
        assert_eq!(calls[0].kind, BlockKind::Thinking { thinking: "**Planning**".into() });
        assert_eq!(facet(&calls[0]).unwrap().model, PRODUCER);
        assert_eq!(calls[1].kind, BlockKind::ToolUse { id: "call_1".into(), name: "read".into(), input: json!({ "path": "a" }) });
        assert_eq!(facet(&calls[1]).unwrap().thought_signature.as_deref(), Some("Y2FsbA=="));
        assert_eq!(calls[2].kind, BlockKind::ToolUse { id: "read_r1_2".into(), name: "read".into(), input: json!({ "path": "b" }) });
        assert!(facet(&calls[2]).unwrap().id_generated_by_ri);

        let image_hash = ri::blob::hash_bytes(b"png-bytes");
        assert_eq!(answer.iter().map(|b| b.kind.clone()).collect::<Vec<_>>(), vec![
            BlockKind::ServerCall { name: "code_execution".into(), input: Some(json!({ "language": "PYTHON", "code": "print(1 + 1)\n" })), output: None, is_error: false },
            BlockKind::ServerCall { name: "code_execution".into(), input: None, output: Some(json!({ "outcome": "OUTCOME_OK", "output": "2\n" })), is_error: false },
            BlockKind::Blob { media_type: "image/png".into(), hash: image_hash.clone(), name: Some("plot.png".into()), size: 9 },
            BlockKind::ServerCall { name: "GOOGLE_SEARCH_WEB".into(), input: Some(json!({ "queries": ["x"] })), output: None, is_error: false },
            BlockKind::ServerCall { name: "GOOGLE_SEARCH_WEB".into(), input: None, output: Some(json!({ "search_suggestions": "<style/>" })), is_error: false },
            BlockKind::Text { text: "Both files are short.".into() },
            BlockKind::Text { text: " Done.".into() },
        ]);
        assert!(answer.iter().all(|b| facet(b).unwrap().rebuild_difference.is_none()), "every part rebuilds exactly");
        assert_eq!(facet(&answer[3]).unwrap().id.as_deref(), Some("call_8"));

        let messages = vec![
            Message::new(Role::System, vec![ContentBlock::tools(vec![schema("read")])], None),
            Message::new(Role::User, vec![ContentBlock::text("check a and b")], None),
            Message::new(Role::Assistant, calls, None),
            Message::new(Role::User, vec![
                ContentBlock::tool_result_text("call_1", "short", false, None),
                ContentBlock::tool_result_text("read_r1_2", "short", false, None),
            ], None),
            Message::new(Role::Assistant, answer.clone(), None),
            Message::new(Role::User, vec![ContentBlock::text("thanks")], None),
        ];
        let summary_message = messages[2].id.clone();
        let answer_message = messages[4].id.clone();
        let demoted_server_call = |block| Deviation { message: answer_message.clone(), block: Some(block), by: Side::Client, kind: DeviationKind::ServerCallDemotedToText };
        let mut resolved = media::ResolvedMap::new();
        resolved.insert(image_hash, media::Resolved::Inline { media_type: "image/png".into(), b64: "cG5nLWJ5dGVz".into() });
        let sent_calls = json!([
            { "functionCall": { "id": "call_1", "name": "read", "args": { "path": "a" } }, "thoughtSignature": "Y2FsbA==" },
            { "functionCall": { "name": "read", "args": { "path": "b" } } },
        ]);
        let sent_responses = json!([
            { "functionResponse": { "id": "call_1", "name": "read", "response": { "output": "short" } } },
            { "functionResponse": { "name": "read", "response": { "output": "short" } } },
        ]);
        let sent_text = [
            json!({ "text": "Both files are short.", "thoughtSignature": "bWlk" }),
            json!({ "text": " Done.", "thoughtSignature": "ZW5k" }),
        ];

        let (body, deviations) = projected_with_media(PRODUCER, messages.clone(), &resolved);
        assert_eq!(body["toolConfig"], json!({ "includeServerSideToolInvocations": true }));
        assert_eq!(body["tools"].as_array().unwrap().len(), 4, "the client functions, then search, code execution, and URL reading");
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 5);
        assert_eq!(contents[1]["parts"], sent_calls, "Argon's own summary stays home");
        assert_eq!(contents[2]["parts"], sent_responses);
        let mut sent_answer = server_parts.clone();
        sent_answer.extend(sent_text.clone());
        assert_eq!(contents[3]["parts"], Value::Array(sent_answer));
        assert_eq!(deviations, vec![]);

        let (body, deviations) = projected_with_media(TARGET, messages.clone(), &resolved);
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 5);
        assert_eq!(contents[1]["parts"], sent_calls);
        assert_eq!(contents[2]["parts"][0], json!({ "text": "[thinking: **Planning**]" }), "another model reads Argon's summary as user text");
        let mut sent_answer = vec![server_parts[2].clone()];
        sent_answer.extend(sent_text.clone());
        assert_eq!(contents[3]["parts"], Value::Array(sent_answer), "the chart stays in the model turn");
        let server_text = contents[4]["parts"].as_array().unwrap();
        assert_eq!(server_text.len(), 5);
        assert_eq!(server_text[0]["text"], "[server call: code_execution] {\"code\":\"print(1 + 1)\\n\",\"language\":\"PYTHON\"}");
        assert_eq!(server_text[4]["text"], "thanks");
        assert_eq!(deviations, vec![
            Deviation { message: summary_message, block: Some(0), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText },
            demoted_server_call(0),
            demoted_server_call(1),
            demoted_server_call(3),
            demoted_server_call(4),
        ]);

        let mut without_search_result = messages;
        without_search_result[4].content.remove(4);
        let (body, deviations) = projected_with_media(PRODUCER, without_search_result, &resolved);
        assert_eq!(body["contents"][4]["parts"].as_array().unwrap().len(), 4, "a search without its result takes every server part to text");
        assert_eq!(deviations, vec![demoted_server_call(0), demoted_server_call(1), demoted_server_call(3)]);
    }

    /// A Claude turn that searched, wrote its answer in three text blocks,
    /// and called a client tool continues on Gemini. The answer reads as one
    /// text, the search as user text, and the call as a native call with its
    /// id and the signature Gemini documents for calls it did not sign. A
    /// block only Anthropic reads is left out.
    #[test]
    fn claude_turn_with_a_search_and_a_call_continued_on_gemini() {
        let anthropic = |mut block: ContentBlock, fields: Value| {
            block.meta = Some(json!({ "anthropic-messages": fields }));
            block
        };
        let messages = vec![
            Message::new(Role::System, vec![ContentBlock::tools(vec![schema("read")])], None),
            Message::new(Role::User, vec![ContentBlock::text("go")], None),
            Message::new(Role::Assistant, vec![
                anthropic(ContentBlock::thinking("claude reasoned"), json!({ "model": "claude-opus-5-5", "signature": "c2ln" })),
                anthropic(BlockKind::ServerCall { name: "web_search".into(), input: Some(json!({ "query": "x" })), output: None, is_error: false }.into(), json!({ "model": "claude-opus-5-5", "id": "srvtoolu_1" })),
                anthropic(BlockKind::ServerCall { name: "web_search".into(), input: None, output: Some(json!([{ "title": "X" }])), is_error: false }.into(), json!({ "model": "claude-opus-5-5", "tool_use_id": "srvtoolu_1" })),
                ContentBlock::text("Found it."),
                ContentBlock::text(" "),
                ContentBlock::text("Reading."),
                ContentBlock::tool_use("toolu_1", "read", json!({ "path": "a" })),
                anthropic(BlockKind::UnparsedBlock { original_json: json!({ "type": "container_upload" }) }.into(), json!({ "model": "claude-opus-5-5" })),
            ], None),
            Message::new(Role::User, vec![ContentBlock::tool_result_text("toolu_1", "short", false, None)], None),
        ];
        let turn = messages[2].id.clone();
        let deviation = |block, kind| Deviation { message: turn.clone(), block: Some(block), by: Side::Client, kind };

        let (body, deviations) = projected(TARGET, messages);
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[1]["parts"], json!([
            { "text": "Found it. Reading." },
            { "functionCall": { "id": "toolu_1", "name": "read", "args": { "path": "a" } }, "thoughtSignature": "skip_thought_signature_validator" },
        ]));
        assert_eq!(contents[2]["parts"], json!([
            { "text": "[thinking: claude reasoned]" },
            { "text": "[server call: web_search] {\"query\":\"x\"}" },
            { "text": "[server result: web_search] [{\"title\":\"X\"}]" },
            { "functionResponse": { "id": "toolu_1", "name": "read", "response": { "output": "short" } } },
        ]));
        assert_eq!(deviations, vec![
            deviation(0, DeviationKind::ThinkingDemotedToText),
            deviation(1, DeviationKind::ServerCallDemotedToText),
            deviation(2, DeviationKind::ServerCallDemotedToText),
            deviation(7, DeviationKind::UnparsedBlockDropped),
        ]);
    }

    /// Gemini refuses one prompt outright, cuts a second reply off at the
    /// output limit after reading a page, and stops a third for safety. Each
    /// reply names its stop reason; only the refusals explain themselves.
    #[test]
    fn prompt_blocked_reply_cut_off_and_reply_stopped_for_safety() {
        let replay = |events: Vec<Value>| {
            let mut state = GeminiState::new(TARGET);
            let mut accumulator = ri::StreamAccumulator::new();
            for event in events {
                let sse = SseEvent { event_type: String::new(), data: event.to_string() };
                for event in state.interpret_sse(&sse) {
                    accumulator.feed(&event.unwrap());
                }
            }
            accumulator.finish()
        };

        let blocked = replay(vec![json!({ "promptFeedback": { "blockReason": "OTHER" }, "usageMetadata": { "promptTokenCount": 12 }, "modelVersion": TARGET })]);
        assert_eq!(blocked.stop_reason, Some(StopReason::Refusal));
        assert_eq!(blocked.content, vec![ContentBlock::error("Gemini blocked the prompt and wrote no reply (block reason [OTHER])")]);

        let cut_off = replay(vec![json!({
            "candidates": [{ "content": { "parts": [{ "text": "The page says" }], "role": "model" }, "finishReason": "MAX_TOKENS" }],
            "usageMetadata": { "promptTokenCount": 100, "toolUsePromptTokenCount": 1600, "candidatesTokenCount": 3 },
            "modelVersion": TARGET,
        })]);
        assert_eq!(cut_off.stop_reason, Some(StopReason::MaxTokens));
        assert_eq!(cut_off.content, vec![ContentBlock::text("The page says")], "the limit writes no error block");
        assert_eq!(cut_off.usage.unwrap().input_tokens, 1700, "the page Gemini read counts as input");

        let unsafe_reply = replay(vec![json!({
            "candidates": [{ "content": { "parts": [], "role": "model" }, "finishReason": "SAFETY", "finishMessage": "Blocked." }],
            "modelVersion": TARGET,
        })]);
        assert_eq!(unsafe_reply.stop_reason, Some(StopReason::Refusal));
        assert_eq!(unsafe_reply.content, vec![ContentBlock::error("Gemini stopped the reply (finish reason [SAFETY]): Blocked.")]);
    }

    /// The API reports an overload while the model is still writing its
    /// thought summary. The summary keeps what streamed, with no facet, as it
    /// would if the connection dropped.
    #[test]
    fn stream_that_breaks_inside_the_summary() {
        let mut state = GeminiState::new(TARGET);
        let mut accumulator = ri::StreamAccumulator::new();
        let overloaded = SseEvent {
            event_type: String::new(),
            data: json!({ "error": { "code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE" } }).to_string(),
        };
        let chunks = [
            chunk(vec![json!({ "thought": true, "text": "**Answer" })], TARGET, None),
            chunk(vec![json!({ "thought": true, "text": "ing**" })], TARGET, None),
            overloaded,
        ];
        let mut failed = false;
        for event in chunks.iter().flat_map(|c| state.interpret_sse(c)) {
            match event {
                Ok(event) => accumulator.feed(&event),
                Err(_) => failed = true,
            }
        }
        let content = accumulator.finish().content;

        assert!(failed, "the overload reaches the caller as an error");
        assert_eq!(content, vec![ContentBlock::thinking("**Answering**")]);
    }
}
