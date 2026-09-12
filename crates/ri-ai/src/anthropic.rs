// Anthropic provider -- self-contained implementation.
//
// Handles: model catalog, credential management, request building,
// SSE interpretation, and login flow.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;
use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::Mutex;
use tracing::error;

use ri::{
    ApiError, AuthMethod, BlobHash, ContentBlock, EventStream, LlmProvider, Message, Model, ModelCost,
    RequestOptions, Role, StreamEvent, ThinkingLevel, ToolSchema, Usage,
};
use crate::sse::{self, SseEvent, SseInterpreter};
use crate::creds::{self, CredsGuard, Credentials};
use crate::media;

fn creds_path() -> eyre::Result<PathBuf> {
    Ok(creds::ri_dir()?.join("anthropic_auth.json"))
}

fn load_creds() -> Option<Credentials> {
    creds::load(&creds_path().ok()?)
}

/// Read the Anthropic API key. `ANTHROPIC_API_KEY` wins; otherwise the OAuth
/// access token from disk. Returns `(key, is_oauth)` where `is_oauth` says
/// whether we should use the OAuth-specific headers and beta flags.
///
/// Always consults the source of truth (env + disk). There is no in-memory
/// cache to fossilize, so this is the only place that needs updating when
/// credentials change on disk.
fn read_api_key() -> (String, bool) {
    let env = std::env::var("ANTHROPIC_API_KEY").unwrap_or_default();
    if !env.is_empty() {
        let is_oauth = env.starts_with("sk-ant-oat");
        return (env, is_oauth);
    }
    if let Some(creds) = load_creds() {
        let is_oauth = creds.access_token.starts_with("sk-ant-oat");
        return (creds.access_token, is_oauth);
    }
    (String::new(), false)
}

// -- PKCE + OAuth constants --

const CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
const AUTHORIZE_URL: &str = "https://claude.ai/oauth/authorize";
const TOKEN_URL: &str = "https://console.anthropic.com/v1/oauth/token";
const REDIRECT_URI: &str = "https://console.anthropic.com/oauth/code/callback";
const SCOPES: &str = "org:create_api_key user:profile user:inference";

/// Hard cap on any OAuth token HTTP call. Refresh typically completes in
/// under a second; the cap exists so a stalled endpoint cannot hold the
/// cross-process refresh lock indefinitely.
const TOKEN_HTTP_TIMEOUT: Duration = Duration::from_secs(30);

// -- Provider struct --

pub struct AnthropicProvider {
    /// PKCE verifier and state live here across the `begin_login` ->
    /// `complete_login` HTTP round trip. Everything else -- the current
    /// access token, whether we're OAuth -- is read fresh from disk or env,
    /// so there is nothing else worth caching.
    login: Mutex<LoginInProgress>,
}

#[derive(Default)]
struct LoginInProgress {
    verifier: Option<String>,
    state: Option<String>,
}

impl AnthropicProvider {
    pub fn new() -> Self {
        Self { login: Mutex::new(LoginInProgress::default()) }
    }

    /// Return a usable Anthropic API key plus whether it's an OAuth token.
    /// If the on-disk OAuth token is past its expiry buffer, refreshes it
    /// under the shared credential lock before returning.
    async fn ensure_valid_token(&self) -> eyre::Result<(String, bool)> {
        let (api_key, is_oauth) = read_api_key();
        if api_key.is_empty() || !is_oauth {
            return Ok((api_key, is_oauth));
        }

        let creds = match load_creds() {
            Some(c) => c,
            None => return Ok((api_key, true)),
        };
        if !creds.is_expired() {
            return Ok((creds.access_token, true));
        }

        // Slow path: token is past its buffer. Serialize with other refreshers
        // via a file lock on `<creds>.json.lock`, re-check disk (a sibling may
        // have refreshed while we waited), then refresh exactly once.
        //
        // If `fresh` exists but is also expired, it means another holder wrote
        // a fresh token that has since expired -- we must refresh with that
        // (newest) refresh token, not the one we originally loaded, because
        // the one we loaded may have been consumed and rotated away.
        let guard = CredsGuard::acquire(creds_path()?).await?;
        let mut current = creds;
        if let Some(fresh) = guard.read() {
            if !fresh.is_expired() {
                return Ok((fresh.access_token, true));
            }
            current = fresh;
        }
        let refreshed = refresh_token(&current).await
            .map_err(|e| eyre::eyre!(
                "Anthropic OAuth refresh failed -- re-login required ({e})"
            ))?;
        guard.write(&refreshed).await?;
        Ok((refreshed.access_token, true))
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    fn id(&self) -> &str { "anthropic" }
    fn name(&self) -> &str { "Anthropic" }

    fn models(&self) -> Vec<Model> {
        catalog().into_iter().map(|(model, _)| model).collect()
    }

    fn is_authenticated(&self) -> bool {
        !read_api_key().0.is_empty()
    }

    fn can_logout(&self) -> bool {
        // Env-var auth cannot be logged out; only file-based OAuth.
        std::env::var("ANTHROPIC_API_KEY").unwrap_or_default().is_empty()
            && load_creds().is_some()
    }

    async fn begin_login(&self) -> eyre::Result<Option<AuthMethod>> {
        let verifier = crate::creds::generate_verifier();
        let challenge = crate::creds::challenge(&verifier);
        let login_state = crate::creds::generate_verifier();

        let mut url = reqwest::Url::parse(AUTHORIZE_URL)?;
        url.query_pairs_mut()
            .append_pair("response_type", "code")
            .append_pair("client_id", CLIENT_ID)
            .append_pair("redirect_uri", REDIRECT_URI)
            .append_pair("scope", SCOPES)
            .append_pair("code_challenge", &challenge)
            .append_pair("code_challenge_method", "S256")
            .append_pair("state", &login_state);

        let mut login = self.login.lock().await;
        login.verifier = Some(verifier);
        login.state = Some(login_state);

        Ok(Some(AuthMethod::PasteCode { url: url.to_string() }))
    }

    async fn complete_login(&self, code: &str) -> eyre::Result<()> {
        let (verifier, login_state) = {
            let mut login = self.login.lock().await;
            let v = login.verifier.take()
                .ok_or_else(|| eyre::eyre!("No login in progress"))?;
            let s = login.state.take()
                .ok_or_else(|| eyre::eyre!("No login state"))?;
            (v, s)
        };

        let (actual_code, returned_state) = match code.split_once('#') {
            Some((c, s)) => (c, Some(s)),
            None => (code, None),
        };

        if let Some(rs) = returned_state {
            if rs != login_state {
                return Err(eyre::eyre!("OAuth state mismatch"));
            }
        }

        let client = reqwest::Client::builder()
            .timeout(TOKEN_HTTP_TIMEOUT)
            .build()?;
        let response = client
            .post(TOKEN_URL)
            .json(&json!({
                "grant_type": "authorization_code",
                "client_id": CLIENT_ID,
                "code": actual_code,
                "state": returned_state.unwrap_or(&login_state),
                "redirect_uri": REDIRECT_URI,
                "code_verifier": verifier,
            }))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(eyre::eyre!("Token exchange failed ({}): {}", status, body));
        }

        let body: Value = response.json().await?;
        let creds = parse_token_response(&body)?;
        let guard = CredsGuard::acquire(creds_path()?).await?;
        guard.write(&creds).await?;
        Ok(())
    }

    async fn logout(&self) -> eyre::Result<()> {
        if !std::env::var("ANTHROPIC_API_KEY").unwrap_or_default().is_empty() {
            return Err(eyre::eyre!(
                "Anthropic auth is via ANTHROPIC_API_KEY env var -- remove it to logout"
            ));
        }
        if let Ok(path) = creds_path() {
            let _ = std::fs::remove_file(&path);
        }
        Ok(())
    }

    async fn stream(&self, opts: RequestOptions) -> Result<EventStream, ApiError> {
        let caps = capabilities(&opts.model.id).ok_or_else(|| {
            ApiError::other(format!("'{}' is not in the Anthropic catalog", opts.model.id))
        })?;
        let (api_key, is_oauth) = self.ensure_valid_token().await
            .map_err(|e| ApiError::other(format!("{e:#}")))?;
        let auth = if is_oauth { Auth::Oauth } else { Auth::ApiKey };

        let resolved = resolve_blobs(&opts).await;
        let request = build_request(&api_key, auth, &opts, caps, &resolved);
        let bytes = sse::send(request, classify_error).await?;
        let state = AnthropicState::new(is_oauth, opts.tools.to_vec());
        Ok(Box::pin(sse::drive_sse_stream(bytes, state)))
    }
}

/// One Anthropic model per row: the provider-agnostic `Model` for every other
/// layer, beside the [`Capabilities`] for this file alone. Both fields sit in
/// one row, so adding a model cannot omit its thinking shape or its beta
/// envelope. An incomplete row does not compile, and the error names the
/// missing fields.
///
/// These rows list the models reachable by this account's OAuth credential.
/// Anthropic serves a wider catalog than any one subscription can call, so a
/// request over OAuth for a model outside this list fails with a 404. The
/// `ANTHROPIC_API_KEY` path may reach models outside this list. Adding a row
/// can also invalidate [`CLAUDE_CODE_USER_AGENT`], because Anthropic
/// version-gates new models on the version in that string.
///
/// `context_window` is the size actually spendable in a request, not always the
/// size Anthropic advertises in `GET /v1/models` -- see the Sonnet 4.5 row.
fn catalog() -> Vec<(Model, Capabilities)> {
    vec![
        (
            Model {
                id: "claude-haiku-4-5-20251001".into(), name: "Claude Haiku 4.5".into(),
                reasoning: true, context_window: 200_000, max_tokens: 64_000,
                cost: ModelCost { input: 1.0, output: 5.0, cache_read: 0.1, cache_write: 1.25 },
            },
            Capabilities { thinking: ThinkingMode::Budget, mid_conversation_system: false },
        ),
        // Anthropic advertises a 1M window for Sonnet 4.5 in `GET /v1/models`,
        // but that figure is an entitlement rather than a usable size. A
        // 210k-token request is refused with
        // `prompt is too long: 210713 tokens > 200000 maximum`, and the
        // `context-1m-2025-08-07` opt-in does not lift the limit. A request can
        // spend 200k, so 200k is the size in the session gauge.
        (
            Model {
                id: "claude-sonnet-4-5-20250929".into(), name: "Claude Sonnet 4.5".into(),
                reasoning: true, context_window: 200_000, max_tokens: 64_000,
                cost: ModelCost { input: 3.0, output: 15.0, cache_read: 0.3, cache_write: 3.75 },
            },
            Capabilities { thinking: ThinkingMode::Budget, mid_conversation_system: false },
        ),
        (
            Model {
                id: "claude-sonnet-4-6".into(), name: "Claude Sonnet 4.6".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 3.0, output: 15.0, cache_read: 0.3, cache_write: 3.75 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: false },
        ),
        (
            Model {
                id: "claude-sonnet-5".into(), name: "Claude Sonnet 5".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 2.0, output: 10.0, cache_read: 0.2, cache_write: 2.5 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: true },
        ),
        (
            Model {
                id: "claude-opus-4-6".into(), name: "Claude Opus 4.6".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: false },
        ),
        (
            Model {
                id: "claude-opus-4-7".into(), name: "Claude Opus 4.7".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: false },
        ),
        (
            Model {
                id: "claude-opus-4-8".into(), name: "Claude Opus 4.8".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: true },
        ),
        (
            Model {
                id: "claude-opus-5".into(), name: "Claude Opus 5".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: true },
        ),
        // Fable is a tier above Opus and is Anthropic's most capable widely
        // released model: natively 1M-context, adaptive, with no thinking off
        // switch. Anthropic prices Fable 5.1 cache reads at a quarter of Fable
        // 5 cache reads and charges the same rates otherwise. Anthropic ships
        // the restricted model Mythos under trusted access only, and a Mythos
        // request from this account fails with a 404. A Mythos row would
        // resolve here and then fail at request time.
        (
            Model {
                id: "claude-fable-5".into(), name: "Claude Fable 5".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 10.0, output: 50.0, cache_read: 1.0, cache_write: 12.5 },
            },
            Capabilities { thinking: ThinkingMode::AdaptiveNoOff, mid_conversation_system: true },
        ),
        (
            Model {
                id: "claude-fable-5-1".into(), name: "Claude Fable 5.1".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 10.0, output: 50.0, cache_read: 0.25, cache_write: 12.5 },
            },
            Capabilities { thinking: ThinkingMode::AdaptiveNoOff, mid_conversation_system: true },
        ),
    ]
}

/// The per-model request details, different from one model to the next.
/// Everything else about a model is provider-agnostic and belongs in `Model`:
/// the window, the rate card. These two fields are Anthropic wire details, and
/// no other layer should read them.
#[derive(Clone, Copy)]
struct Capabilities {
    thinking: ThinkingMode,
    /// Whether Anthropic aligned this model with system blocks inside the
    /// message stream. Such a model takes the `mid-conversation-system` beta.
    /// ri puts all system content at the top of a request instead, so the
    /// opt-in has no effect today. Sending it keeps the request envelope equal
    /// to the alignment envelope, and mid-stream system content would then need
    /// no further opt-in.
    mid_conversation_system: bool,
}

/// Look up the catalog row for one model. Every `RequestOptions.model` is a
/// `Model` returned verbatim by `registry::resolve`, and `registry::resolve`
/// returns only rows from `catalog()`. A `None` here therefore means
/// `registry::resolve` and `catalog()` no longer match.
fn capabilities(model_id: &str) -> Option<Capabilities> {
    catalog().into_iter().find(|(m, _)| m.id == model_id).map(|(_, caps)| caps)
}

/// The image formats Claude reads. Any other `image/*` is a certain format
/// rejection, so it is surfaced as a placeholder rather than sent.
const ANTHROPIC_ACCEPTED_IMAGE: &[&str] = &["image/jpeg", "image/png", "image/gif", "image/webp"];

/// Claude rejects any image whose base64 payload exceeds 10 MiB (verified: it
/// counts the base64 length exactly -- 4*ceil(raw/3) -- and rejects a lone
/// 7.6 MiB file whose base64 is 10.2 MiB). base64 inflates raw bytes by 4/3, so
/// a raw file at or under 3/4 of that limit stays inside it. Over it -> an
/// actionable placeholder. (A separate, higher request-size limit bounds the
/// whole payload; this per-image cap does not model that aggregate.)
const ANTHROPIC_IMAGE_LIMIT: u64 = 10 * 1024 * 1024 * 3 / 4; // 7.5 MiB raw

/// Maximum raw PDF size Anthropic accepts inline as a document (~30 MB).
const ANTHROPIC_PDF_LIMIT: u64 = 30 * 1024 * 1024;

/// Claude hard-rejects (a non-retryable 400) any image whose longer side
/// exceeds this. A request carrying more than [`ANTHROPIC_MANY_IMAGES`] images
/// tightens the per-image bound to [`ANTHROPIC_CROWDED_IMAGE_DIM`]. Both bounds
/// and the 20-image threshold are verified against the live API. Images between
/// a bound and the model's native size are downscaled server-side -- not our
/// concern; we guard only the hard reject an agent would otherwise meet as a
/// dead turn.
const ANTHROPIC_IMAGE_DIM: u32 = 8000;
const ANTHROPIC_MANY_IMAGES: usize = 20;
const ANTHROPIC_CROWDED_IMAGE_DIM: u32 = 2000;

/// Capability-aware resolution pass. Claude reads jpeg/png/gif/webp images
/// (inline base64, rendered as an image block) and PDFs (inline as a document);
/// every other modality, an over-cap blob, or an image past Claude's hard pixel
/// limit becomes a placeholder. Anthropic has no upload API, so
/// inline-or-placeholder is the whole story.
async fn resolve_blobs(opts: &RequestOptions) -> media::ResolvedMap {
    let entries = media::collect_blobs(&opts.messages);
    // Claude's per-image pixel bound tightens once a request carries many images.
    let image_count = entries
        .iter()
        .filter(|(mime, _, _)| ANTHROPIC_ACCEPTED_IMAGE.contains(&mime.as_str()))
        .count();
    let dim_limit = if image_count > ANTHROPIC_MANY_IMAGES {
        ANTHROPIC_CROWDED_IMAGE_DIM
    } else {
        ANTHROPIC_IMAGE_DIM
    };

    let mut map = media::ResolvedMap::new();
    for (mime, hash, size) in entries {
        let resolved = resolve_one(opts, &mime, &hash, size, dim_limit).await;
        map.insert(hash, resolved);
    }
    map
}

/// Resolve one blob against Claude's accept rules, cheapest rejection first.
/// `dim_limit` is the request-wide per-image pixel bound decided by the caller.
async fn resolve_one(
    opts: &RequestOptions,
    mime: &str,
    hash: &BlobHash,
    size: u64,
    dim_limit: u32,
) -> media::Resolved {
    let placeholder = |reason: &str| {
        media::Resolved::Placeholder(format!(
            "[attachment {}, {} - {}]",
            mime,
            media::human_size(size),
            reason
        ))
    };
    let missing = || media::Resolved::Placeholder(format!("[missing attachment {}]", mime));

    if mime == "application/pdf" {
        if size > ANTHROPIC_PDF_LIMIT {
            return placeholder("exceeds this model's inline size limit");
        }
        return match media::read_blob_b64(&opts.blobs, hash).await {
            Some(b64) => media::Resolved::Inline { media_type: mime.to_string(), b64 },
            None => missing(),
        };
    }
    if !mime.starts_with("image/") {
        return placeholder("this model can't read it");
    }
    if !ANTHROPIC_ACCEPTED_IMAGE.contains(&mime) {
        return placeholder("Claude reads only jpeg/png/gif/webp images");
    }
    if size > ANTHROPIC_IMAGE_LIMIT {
        return placeholder(&format!(
            "exceeds Claude's {} per-image limit; recompress or downscale and re-read",
            media::human_size(ANTHROPIC_IMAGE_LIMIT)
        ));
    }

    // The bytes feed both the pixel check and the base64, so read them once. An
    // accepted format is always measurable in practice, so an unmeasurable image
    // here is a corrupt file -- inline it and let the API be the final judge.
    let Some(bytes) = media::read_blob_bytes(&opts.blobs, hash).await else {
        return missing();
    };
    if let Some((w, h)) = media::image_dimensions(&bytes) {
        if w > dim_limit || h > dim_limit {
            return placeholder(&format!(
                "{}x{} exceeds Claude's {}px dimension limit; resize to <={}px per side and re-read",
                w, h, dim_limit, dim_limit
            ));
        }
    }
    media::Resolved::Inline { media_type: mime.to_string(), b64: media::encode_b64(&bytes) }
}

// -- Token handling --

async fn refresh_token(credentials: &Credentials) -> eyre::Result<Credentials> {
    let client = reqwest::Client::builder()
        .timeout(TOKEN_HTTP_TIMEOUT)
        .build()?;
    let response = client
        .post(TOKEN_URL)
        .json(&json!({
            "grant_type": "refresh_token",
            "client_id": CLIENT_ID,
            "refresh_token": credentials.refresh_token,
        }))
        .send()
        .await?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(eyre::eyre!("Token refresh failed ({}): {}", status, body));
    }

    let body: Value = response.json().await?;
    let refresh = body["refresh_token"].as_str()
        .unwrap_or(&credentials.refresh_token)
        .to_string();

    let mut access = body["access_token"].as_str()
        .ok_or_else(|| eyre::eyre!("Missing access_token"))?
        .to_string();

    if !access.starts_with("sk-ant-oat") {
        access = format!("sk-ant-oat-{}", access);
    }

    let expires_in = body["expires_in"].as_u64().unwrap_or(3600);
    let expires = Credentials::compute_expiry(expires_in);

    Ok(Credentials { access_token: access, refresh_token: refresh, expires, project_id: None, email: None })
}

fn parse_token_response(body: &Value) -> eyre::Result<Credentials> {
    let mut access = body["access_token"].as_str()
        .ok_or_else(|| eyre::eyre!("Missing access_token"))?
        .to_string();

    if !access.starts_with("sk-ant-oat") {
        access = format!("sk-ant-oat-{}", access);
    }

    let refresh = body["refresh_token"].as_str()
        .ok_or_else(|| eyre::eyre!("Missing refresh_token"))?
        .to_string();

    let expires_in = body["expires_in"].as_u64().unwrap_or(3600);
    let expires = Credentials::compute_expiry(expires_in);

    Ok(Credentials { access_token: access, refresh_token: refresh, expires, project_id: None, email: None })
}

// -- Tool name mapping for OAuth (Claude Code compatibility) --

const CLAUDE_CODE_TOOLS: &[&str] = &[
    "Read", "Write", "Edit", "Grep", "Glob",
    "AskUserQuestion", "EnterPlanMode", "ExitPlanMode",
    "KillShell", "NotebookEdit", "Skill", "Task",
    "TaskOutput", "TodoWrite", "WebFetch", "WebSearch",
];

fn to_claude_code_name(name: &str) -> String {
    CLAUDE_CODE_TOOLS.iter()
        .find(|cc| cc.eq_ignore_ascii_case(name))
        .map(|cc| cc.to_string())
        .unwrap_or_else(|| name.to_string())
}

fn from_claude_code_name(name: &str, original_tools: &[ToolSchema]) -> String {
    original_tools.iter()
        .find(|t| t.name.eq_ignore_ascii_case(name))
        .map(|t| t.name.clone())
        .unwrap_or_else(|| name.to_string())
}

// -- Request building --

fn build_request(api_key: &str, auth: Auth, opts: &RequestOptions, caps: Capabilities, resolved: &media::ResolvedMap) -> reqwest::RequestBuilder {
    let body = build_body(opts, auth, caps, resolved);
    let url = "https://api.anthropic.com/v1/messages";

    let beta_header = assemble_betas(&opts.model.id, auth, caps).join(",");
    tracing::debug!(betas = %beta_header, "Anthropic request betas");
    tracing::trace!(url, %body, "Anthropic API request");

    let builder = reqwest::Client::new()
        .post(url)
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .header("anthropic-beta", beta_header);

    match auth {
        Auth::Oauth => builder
            .header("authorization", format!("Bearer {api_key}"))
            .header("anthropic-dangerous-direct-browser-access", "true")
            .header("user-agent", CLAUDE_CODE_USER_AGENT)
            .header("x-app", "cli")
            .body(body.to_string()),
        Auth::ApiKey => builder
            .header("x-api-key", api_key)
            .header("user-agent", RI_USER_AGENT)
            .body(body.to_string()),
    }
}

/// Which credential a request authenticates with. The OAuth path impersonates
/// Claude Code -- it carries the `claude-code`/`oauth` betas, the "You are
/// Claude Code" system prefix, and Claude Code tool names -- so the generation
/// we present must line up with the beta envelope we send. The api-key path is
/// a plain first-party client and skips all of that.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Auth {
    ApiKey,
    Oauth,
}

/// The User-Agent for impersonating Claude Code over OAuth. Anthropic
/// version-gates new models on the version number in this string: a request for
/// `claude-fable-5-1` with a User-Agent version of 2.1.250 or older is refused
/// with a 400 `claude_code_version_too_old`. Pin a real Claude Code release.
/// The beta envelope in `assemble_betas` comes from the same release, so bump
/// the two together.
const CLAUDE_CODE_USER_AGENT: &str = "claude-cli/2.1.257 (external, cli)";

/// User-Agent for direct api-key requests; ri has no reason to hide here.
const RI_USER_AGENT: &str = concat!("ri/", env!("CARGO_PKG_VERSION"));

// The `anthropic-beta` opt-ins ri knows about: each value is the literal token
// Anthropic parses, the const name is its meaning. Claude Code keeps a 26-entry
// registry, but most of those gate on a backend (bedrock/vertex/foundry) or an
// org feature-flag that ri does not have -- ri only ever talks to the
// first-party API -- so modelling them here would be machinery with nothing
// behind it. We carry exactly the ones a first-party request can earn.
const CLAUDE_CODE: &str = "claude-code-20250219";
const OAUTH_AUTH: &str = "oauth-2025-04-20";
const INTERLEAVED_THINKING: &str = "interleaved-thinking-2025-05-14";
const PROMPT_CACHING_SCOPE: &str = "prompt-caching-scope-2026-01-05";
const MID_CONVERSATION_SYSTEM: &str = "mid-conversation-system-2026-04-07";

/// Assemble the `anthropic-beta` opt-ins for one request. The set here is the
/// part of Claude Code's per-request assembler applicable to ri: first-party
/// transport only. The push order follows Claude Code, so a wire diff against
/// the real client stays small.
///
/// Two gates are computed two different ways, matching the real client in each
/// case. In Claude Code, `mid-conversation-system` comes from a per-model
/// capability, so ri reads it off the catalog row; `claude-code` comes from a
/// literal `includes("haiku")` test on the id, so ri tests the id the same way.
fn assemble_betas(model_id: &str, auth: Auth, caps: Capabilities) -> Vec<String> {
    let mut betas: Vec<String> = Vec::new();

    // `claude-code` is the opt-in for agentic-coding traffic. Claude Code omits
    // it for Haiku (`if(!o)n.push(pr)` where `o = id.includes("haiku")`, still
    // live in 2.1.257). ri sends it only while impersonating Claude Code
    // (OAuth). On that same path, `build_body` adds the "You are Claude Code"
    // system prefix.
    if auth == Auth::Oauth && !model_id.contains("haiku") {
        betas.push(CLAUDE_CODE.into());
    }
    if auth == Auth::Oauth {
        betas.push(OAUTH_AUTH.into());
    }
    // Interleaved thinking. On a first-party backend (ri is always
    // first-party) Claude Code's `tf$` reduces to "every model except the
    // claude-3 family", and no claude-3 model reaches this account, so every
    // catalog row qualifies. The `claude-haiku-4-5` carve-out alongside it
    // applies only on non-first-party backends (bedrock, vertex, gateway), and
    // ri uses none of those. This opt-in is behind Claude Code's own kill
    // switch, so interleaved thinking can be disabled without a rebuild.
    if !env_flag("DISABLE_INTERLEAVED_THINKING") {
        betas.push(INTERLEAVED_THINKING.into());
    }
    // Claude Code sends this on every first-party request, and ri is always
    // first-party. ri's body-root cache_control is honored without it, but it
    // keeps the envelope aligned with the client we impersonate.
    betas.push(PROMPT_CACHING_SCOPE.into());
    // Mid-stream system blocks. Claude Code opts in per model, not per family:
    // Sonnet 5, Opus 4.8, Opus 5, and both Fables have it, while Opus 4.6, Opus
    // 4.7, and Sonnet 4.6 do not. The gate therefore comes from the catalog
    // row, not from the id.
    if caps.mid_conversation_system {
        betas.push(MID_CONVERSATION_SYSTEM.into());
    }
    // Manual escape hatch, appended verbatim (no dedup, matching Claude Code's
    // ANTHROPIC_BETAS).
    if let Ok(extra) = std::env::var("ANTHROPIC_BETAS") {
        betas.extend(extra.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from));
    }
    betas
}

/// Whether an env kill-switch is set to a meaningful "on" value. Empty, `0`, and
/// `false` (any case) all read as off, so an accidental bare `VAR=` does not
/// silently flip behavior.
fn env_flag(key: &str) -> bool {
    std::env::var(key)
        .map(|v| {
            let v = v.trim();
            !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false")
        })
        .unwrap_or(false)
}

fn build_body(opts: &RequestOptions, auth: Auth, caps: Capabilities, resolved: &media::ResolvedMap) -> Value {
    let oauth = auth == Auth::Oauth;

    // Only emit structured tool protocol for complete call+result pairs.
    // Orphaned tool blocks from cross-provider contexts are filtered out.
    let complete = ri::complete_tool_pairs(&opts.messages);

    let messages: Vec<Value> = opts.messages.iter()
        .filter(|m| m.role != Role::System)
        .map(|m| convert_message(m, &complete, resolved))
        .collect();

    let max_tokens = opts.max_tokens
        .unwrap_or_else(|| (opts.model.max_tokens / 3).max(4096));

    let mut body = json!({
        "model": opts.model.id,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": true,
        "cache_control": { "type": "ephemeral" },
    });

    if oauth {
        let mut system_blocks = vec![
            json!({ "type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude." }),
        ];
        let system = opts.system_text();
        if !system.is_empty() {
            system_blocks.push(json!({ "type": "text", "text": system }));
        }
        body["system"] = json!(system_blocks);
    } else {
        let system = opts.system_text();
        if !system.is_empty() {
            body["system"] = json!([{ "type": "text", "text": system }]);
        }
    }

    if !opts.tools.is_empty() {
        let tools: Vec<Value> = opts.tools.iter().map(|t| {
            let name = if oauth { to_claude_code_name(&t.name) } else { t.name.clone() };
            json!({
                "name": name,
                "description": t.description,
                "input_schema": {
                    "type": "object",
                    "properties": t.parameters.get("properties").unwrap_or(&json!({})),
                    "required": t.parameters.get("required").unwrap_or(&json!([]))
                }
            })
        }).collect();
        body["tools"] = json!(tools);
    }

    if opts.model.reasoning {
        apply_thinking(&mut body, opts.thinking, caps.thinking);
    }

    body
}

/// The thinking-config shape one model accepts. Anthropic split the API in
/// February 2026: the hybrid-reasoning generation takes an adaptive effort
/// suggestion, and older models still require a hard `budget_tokens` ceiling.
/// Fable and Mythos are adaptive with no off switch -- `{"type":"disabled"}` is
/// refused with a 400 -- so they form a third mode. That 400 covers the disable
/// field only, and it is not a guarantee of a thinking block on every turn: at
/// its least effort, Fable 5.1 returns no thinking block at all for a small
/// question.
#[derive(Clone, Copy)]
enum ThinkingMode {
    Budget,
    Adaptive,
    AdaptiveNoOff,
}

/// Write the thinking configuration for a reasoning model. Off takes a
/// different form in each mode: an omitted field in the budget mode, an
/// explicit `disabled` in the adaptive mode, and least effort in the no-off
/// mode. The effort/budget maps, the disable ceiling, and the no-off 400 are
/// all verified against the live API.
fn apply_thinking(body: &mut Value, level: ThinkingLevel, mode: ThinkingMode) {
    match mode {
        ThinkingMode::Budget => {
            let budget = match level {
                ThinkingLevel::Off => return, // an absent field is no extended thinking
                ThinkingLevel::Low => 1024,
                ThinkingLevel::Medium => 4096,
                ThinkingLevel::High => 16384,
                ThinkingLevel::XHigh => 32768,
            };
            body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
        }
        ThinkingMode::Adaptive => {
            // Opus 5 thinks by default, so off must be an explicit `disabled`; the
            // older adaptive models default off and take it as a verified no-op.
            // No effort rides with it, keeping under the `effort <= high` ceiling
            // that disabling requires.
            if level == ThinkingLevel::Off {
                body["thinking"] = json!({ "type": "disabled" });
            } else {
                set_adaptive(body, adaptive_effort(level));
            }
        }
        ThinkingMode::AdaptiveNoOff => {
            // An explicit `disabled` for Fable and Mythos is refused with a
            // 400, so off becomes least effort here. An omitted field would
            // instead mean the default `high`, and `high` is the opposite of
            // off.
            if level == ThinkingLevel::Off {
                tracing::debug!("model has no thinking off switch; 'off' clamped to minimum effort");
            }
            set_adaptive(body, adaptive_effort(level));
        }
    }
}

/// The adaptive request shape. `display: "summarized"` opts into the server-side
/// reasoning summary -- required for Opus 4.7 to stream thinking at all, accepted
/// verbatim by the rest.
fn set_adaptive(body: &mut Value, effort: &str) {
    body["thinking"] = json!({ "type": "adaptive", "display": "summarized" });
    body["output_config"] = json!({ "effort": effort });
}

/// Map a thinking level to an adaptive effort. Anthropic accepts five efforts --
/// `low`, `medium`, `high`, `xhigh`, `max` -- against ri's four on-levels, so
/// `XHigh` maps to `max`, and the intermediate `xhigh` is never sent. `XHigh`
/// means the ceiling, and `max` is accepted by every adaptive model here.
/// `xhigh` is a per-model capability, absent on Opus 4.6 and Sonnet 4.6; both
/// of those models do accept `max`.
///
/// The cost of that mapping varies by family. On Claude Code's effort index the
/// top two efforts are close for Opus and Fable -- Fable is 1.74 at `xhigh`
/// against 1.91 at `max` -- and far apart for Sonnet 5, 2.41 at `xhigh` against
/// 5.59 at `max`. `XHigh` on Sonnet 5 therefore costs more than twice the
/// skipped effort.
///
/// `Off` floors to `low`. The adaptive mode resolves off to an explicit disable
/// before this point, so off arrives here only for the no-off models, and for
/// those models least effort is what off can mean.
fn adaptive_effort(level: ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off | ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High => "high",
        ThinkingLevel::XHigh => "max",
    }
}

fn convert_message(msg: &Message, complete: &std::collections::HashSet<&str>, resolved: &media::ResolvedMap) -> Value {
    let role = match msg.role {
        Role::User => "user",
        Role::Assistant => "assistant",
        // build_body hoists every Role::System into the top-level `system` field
        // and filters it out before this map, so reaching here means that
        // contract broke upstream. Surface it loudly rather than silently
        // demoting a system message to a user turn (the original bug here).
        Role::System => unreachable!("Role::System is hoisted into the top-level system field by build_body and filtered before convert_message"),
    };

    // Convert blocks, downgrading orphaned tool blocks to text.
    let content: Vec<Value> = msg.content.iter()
        .filter(|c| !matches!(c, ContentBlock::Error { .. }))
        .filter_map(|c| match c {
            ContentBlock::ToolUse { id, .. } if !complete.contains(id.as_str()) => {
                c.tool_as_text().map(|t| json!({ "type": "text", "text": t }))
            }
            ContentBlock::ToolResult { tool_use_id, .. } if !complete.contains(tool_use_id.as_str()) => {
                c.tool_as_text().map(|t| json!({ "type": "text", "text": t }))
            }
            _ => convert_content(c, resolved),
        })
        .collect();
    let has_tool_results = msg.content.iter().any(|c| {
        matches!(c, ContentBlock::ToolResult { tool_use_id, .. } if complete.contains(tool_use_id.as_str()))
    });
    let effective_role = if has_tool_results { "user" } else { role };

    json!({ "role": effective_role, "content": content })
}

/// The Anthropic wire form of one block, or `None` when Claude has nothing to
/// receive. Claude rejects a text block without non-whitespace content. Claude
/// verifies thinking only by its own signature. Thinking without one is sent
/// as labeled text, like an orphaned tool call. A blank block is left out.
fn convert_content(c: &ContentBlock, resolved: &media::ResolvedMap) -> Option<Value> {
    let value = match c {
        ContentBlock::Text { text, .. } => {
            if text.trim().is_empty() {
                return None;
            }
            json!({ "type": "text", "text": text })
        }
        ContentBlock::Thinking { thinking, replay } => match replay {
            Some(ri::ThinkingReplay::Signature(s)) => {
                json!({ "type": "thinking", "thinking": thinking, "signature": s })
            }
            // The replay is an OpenAI encrypted item, or it is absent because
            // the stream ended before the signature arrived. The label stops
            // Claude from reading the summary as its own prose.
            _ => {
                let text = thinking.trim();
                if text.is_empty() {
                    return None;
                }
                json!({ "type": "text", "text": format!("[thinking: {}]", text) })
            }
        },
        ContentBlock::Blob { hash, .. } => match resolved.get(hash) {
            // PDF inline -> document block; everything else inline -> image block.
            Some(media::Resolved::Inline { media_type, b64 }) if media_type == "application/pdf" => json!({
                "type": "document",
                "source": { "type": "base64", "media_type": "application/pdf", "data": b64 }
            }),
            Some(media::Resolved::Inline { media_type, b64 }) => json!({
                "type": "image",
                "source": { "type": "base64", "media_type": media_type, "data": b64 }
            }),
            // FileUri is not an Anthropic concept; surface as text. Placeholder
            // and a missing entry both degrade to descriptive text -- never a drop.
            Some(media::Resolved::FileUri { .. }) | None => {
                json!({ "type": "text", "text": c.as_text_or_placeholder() })
            }
            Some(media::Resolved::Placeholder(t)) => json!({ "type": "text", "text": t }),
        },
        ContentBlock::ToolUse { id, name, input, .. } => json!({
            "type": "tool_use", "id": id, "name": name, "input": input
        }),
        ContentBlock::ToolResult { tool_use_id, content, is_error, .. } => {
            let content_json: Vec<Value> = content.iter().filter_map(|b| convert_content(b, resolved)).collect();
            json!({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": content_json,
                "is_error": is_error,
            })
        }
        ContentBlock::Error { message, .. } => json!({
            "type": "text",
            "text": format!("[Error: {}]", message)
        }),
        ContentBlock::Unknown(v) => v.clone(),
    };
    Some(value)
}

/// Map an Anthropic error response to an `ApiError`. Anthropic's transient
/// failures are 429 (`rate_limit_error`), 529 (`overloaded_error`), and 5xx
/// server errors; its retry delay arrives in the `retry-after` header (passed
/// here as `retry_after_ms`). A permanent quota is a 402, not a 429, so every
/// rate limit here is a transient throttle worth retrying. Used for both the
/// HTTP response (status set) and a mid-stream `error` event (status 0, where
/// `error.type` carries the verdict).
fn classify_error(status: u16, body: &str, retry_after_ms: Option<u64>) -> ApiError {
    let error_type = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|p| p["error"]["type"].as_str().map(String::from));

    let retryable = status == 429
        || status == 529
        || (500..=599).contains(&status)
        || matches!(
            error_type.as_deref(),
            Some("rate_limit_error" | "overloaded_error" | "api_error")
        );

    let err = sse::HttpApiError { status, body: body.to_string() };
    if retryable {
        ApiError::retryable(retry_after_ms.unwrap_or(0), err)
    } else {
        ApiError::other(err)
    }
}

// -- SSE interpretation --

#[derive(Debug)]
enum AnthropicBlock {
    Text,
    Thinking,
    ToolUse { id: String },
}

struct AnthropicState {
    blocks: HashMap<usize, AnthropicBlock>,
    signatures: HashMap<usize, String>,
    usage: Usage,
    raw_usage: serde_json::Map<String, Value>,
    is_oauth: bool,
    original_tools: Vec<ToolSchema>,
}

impl AnthropicState {
    fn new(is_oauth: bool, original_tools: Vec<ToolSchema>) -> Self {
        Self {
            blocks: HashMap::new(),
            signatures: HashMap::new(),
            usage: Usage::default(),
            raw_usage: serde_json::Map::new(),
            is_oauth,
            original_tools,
        }
    }

    /// Remap Claude Code tool names back to our original names when using OAuth.
    fn remap_tool_name(&self, name: String) -> String {
        if !self.is_oauth { return name; }
        from_claude_code_name(&name, &self.original_tools)
    }
}

impl SseInterpreter for AnthropicState {
    fn interpret(&mut self, sse: &SseEvent) -> Vec<Result<StreamEvent, ApiError>> {
        let mut out = Vec::new();

        match sse.event_type.as_str() {
            "content_block_start" => {
                let parsed: Value = match serde_json::from_str(&sse.data) {
                    Ok(v) => v,
                    Err(e) => {
                        out.push(Err(ApiError::other(format!("stream parse error (content_block_start): {e}"))));
                        return out;
                    }
                };
                let block_type = parsed["content_block"]["type"].as_str().unwrap_or("");
                let index = parsed["index"].as_u64().unwrap_or(0) as usize;

                match block_type {
                    "text" => {
                        self.blocks.insert(index, AnthropicBlock::Text);
                        out.push(Ok(StreamEvent::TextStart));
                    }
                    "thinking" => {
                        self.blocks.insert(index, AnthropicBlock::Thinking);
                        out.push(Ok(StreamEvent::ThinkingStart));
                    }
                    "tool_use" => {
                        let id = parsed["content_block"]["id"].as_str().unwrap_or("").to_string();
                        let raw_name = parsed["content_block"]["name"].as_str().unwrap_or("").to_string();
                        let name = self.remap_tool_name(raw_name);
                        self.blocks.insert(index, AnthropicBlock::ToolUse { id: id.clone() });
                        out.push(Ok(StreamEvent::ToolCallStart { id, name }));
                    }
                    other => { error!("Unknown content block type: [{}]", other); }
                }
            }

            "content_block_delta" => {
                let parsed: Value = match serde_json::from_str(&sse.data) {
                    Ok(v) => v,
                    Err(e) => {
                        out.push(Err(ApiError::other(format!("stream parse error (content_block_delta): {e}"))));
                        return out;
                    }
                };
                let index = parsed["index"].as_u64().unwrap_or(0) as usize;
                let delta_type = parsed["delta"]["type"].as_str().unwrap_or("");

                match delta_type {
                    "text_delta" => {
                        let text = parsed["delta"]["text"].as_str().unwrap_or("").to_string();
                        out.push(Ok(StreamEvent::TextDelta(text)));
                    }
                    "thinking_delta" => {
                        let text = parsed["delta"]["thinking"].as_str().unwrap_or("").to_string();
                        out.push(Ok(StreamEvent::ThinkingDelta(text)));
                    }
                    "input_json_delta" => {
                        let partial = parsed["delta"]["partial_json"].as_str().unwrap_or("").to_string();
                        if let Some(AnthropicBlock::ToolUse { id }) = self.blocks.get(&index) {
                            out.push(Ok(StreamEvent::ToolCallDelta {
                                id: id.clone(),
                                json_fragment: partial,
                            }));
                        }
                    }
                    "signature_delta" => {
                        let sig = parsed["delta"]["signature"].as_str().unwrap_or("");
                        self.signatures.entry(index).or_default().push_str(sig);
                    }
                    other => { error!("Unknown delta type: [{}]", other); }
                }
            }

            "content_block_stop" => {
                let parsed: Value = match serde_json::from_str(&sse.data) {
                    Ok(v) => v,
                    Err(e) => {
                        out.push(Err(ApiError::other(format!("stream parse error (content_block_stop): {e}"))));
                        return out;
                    }
                };
                let index = parsed["index"].as_u64().unwrap_or(0) as usize;
                let sig = self.signatures.remove(&index).filter(|s| !s.is_empty());
                if let Some(block) = self.blocks.get(&index) {
                    match block {
                        AnthropicBlock::Text => out.push(Ok(StreamEvent::TextEnd { sig: sig.clone() })),
                        AnthropicBlock::Thinking => out.push(Ok(StreamEvent::ThinkingEnd {
                            replay: sig.map(ri::ThinkingReplay::Signature),
                        })),
                        AnthropicBlock::ToolUse { id } => {
                            out.push(Ok(StreamEvent::ToolCallEnd { id: id.clone(), sig }));
                        }
                    }
                }
            }

            "message_start" => {
                if let Ok(parsed) = serde_json::from_str::<Value>(&sse.data) {
                    if let Some(usage) = parsed.get("message").and_then(|m| m.get("usage")) {
                        // Anthropic reports input_tokens as non-cached only.
                        // Normalize to total prompt context (matching Gemini's promptTokenCount).
                        let base = usage["input_tokens"].as_u64().unwrap_or(0);
                        let cache_read = usage["cache_read_input_tokens"].as_u64().unwrap_or(0);
                        let cache_write = usage["cache_creation_input_tokens"].as_u64().unwrap_or(0);
                        self.usage.input_tokens = base + cache_read + cache_write;
                        self.usage.cache_read_tokens = cache_read;
                        self.usage.cache_write_tokens = cache_write;
                        // Merge all fields into raw_usage for debug display.
                        if let Some(obj) = usage.as_object() {
                            for (k, v) in obj {
                                self.raw_usage.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }

            "message_delta" => {
                if let Ok(parsed) = serde_json::from_str::<Value>(&sse.data) {
                    if let Some(usage) = parsed.get("usage") {
                        if let Some(n) = usage["output_tokens"].as_u64() { self.usage.output_tokens = n; }
                        if let Some(obj) = usage.as_object() {
                            for (k, v) in obj {
                                self.raw_usage.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }

            "ping" => {}
            "message_stop" => {
                if !self.raw_usage.is_empty() {
                    self.usage.extras = Some(Value::Object(self.raw_usage.clone()));
                }
                let u = &self.usage;
                if u.input_tokens > 0 || u.output_tokens > 0 {
                    out.push(Ok(StreamEvent::Usage(u.clone())));
                }
                out.push(Ok(StreamEvent::Done));
            }

            "error" => {
                // A mid-stream error event -- classify it with the same shared
                // policy as an HTTP error so an `overloaded_error` or
                // `rate_limit_error` here rides out like its status-code twin.
                out.push(Err(classify_error(0, &sse.data, None)));
            }

            other => { error!("Unknown SSE event type: [{}]", other); }
        }

        out
    }
}
