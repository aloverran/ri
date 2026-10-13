// Anthropic provider -- self-contained implementation.
//
// Handles: model catalog, credential management, request building,
// SSE interpretation, and login flow.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Duration;
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{json, Value};
use tokio::sync::Mutex;
use tracing::error;

use ri::{
    ApiError, AuthMethod, BlobHash, ContentBlock, Deviation, DeviationKind, DropReason, EventStream,
    LlmProvider, Message, MessageId, Model, ModelCost, RequestOptions, Role, Side, StreamEvent,
    ThinkingLevel, ThinkingReplay, ToolSchema, Usage,
};
use crate::sse::{self, SseEvent, SseInterpreter};
use crate::creds::{self, CredsGuard, Credentials};
use crate::media;
use crate::projection;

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
        let projection = project(&opts, auth, caps, &resolved);
        let request = build_request(&api_key, auth, &opts.model.id, caps, &projection);
        let bytes = sse::send(request, classify_error).await?;
        let state = AnthropicState::new(is_oauth, ri::declared_tools(&opts.messages), projection.wire);
        let made_before_sending = futures::stream::iter(
            projection.deviations.into_iter().map(|d| Ok(StreamEvent::Deviation(d))),
        );
        Ok(Box::pin(made_before_sending.chain(sse::drive_sse_stream(bytes, state))))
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
            Capabilities { thinking: ThinkingMode::Budget, mid_conversation_system: false, mid_conversation_tools: false },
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
            Capabilities { thinking: ThinkingMode::Budget, mid_conversation_system: false, mid_conversation_tools: false },
        ),
        (
            Model {
                id: "claude-sonnet-4-6".into(), name: "Claude Sonnet 4.6".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 3.0, output: 15.0, cache_read: 0.3, cache_write: 3.75 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: false, mid_conversation_tools: false },
        ),
        // Anthropic's docs list Sonnet 5 without mid-conversation system
        // messages. Claude Code's catalog lists it with them, and a live probe
        // over this account's OAuth token on 2026-09-23 obeyed one; the same
        // probe found it refuses tool change blocks with a 400.
        (
            Model {
                id: "claude-sonnet-5".into(), name: "Claude Sonnet 5".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 2.0, output: 10.0, cache_read: 0.2, cache_write: 2.5 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: true, mid_conversation_tools: false },
        ),
        (
            Model {
                id: "claude-opus-4-6".into(), name: "Claude Opus 4.6".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: false, mid_conversation_tools: false },
        ),
        // Opus 4.7 refuses a `role: "system"` message inside `messages` with a
        // 400 (verified live 2026-09-23).
        (
            Model {
                id: "claude-opus-4-7".into(), name: "Claude Opus 4.7".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: false, mid_conversation_tools: false },
        ),
        (
            Model {
                id: "claude-opus-4-8".into(), name: "Claude Opus 4.8".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: true, mid_conversation_tools: true },
        ),
        (
            Model {
                id: "claude-opus-5".into(), name: "Claude Opus 5".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 5.0, output: 25.0, cache_read: 0.5, cache_write: 6.25 },
            },
            Capabilities { thinking: ThinkingMode::Adaptive, mid_conversation_system: true, mid_conversation_tools: true },
        ),
        // Opus 5.5 thinks always: `disabled` and `enabled` are both refused
        // with a 400, and effort is the one control. It binds each thinking
        // block to the conversation that produced it (the prefix check in
        // `project`), and Anthropic serves it over OAuth only to a Claude Code
        // build of 2.1.280 or newer.
        (
            Model {
                id: "claude-opus-5-5".into(), name: "Claude Opus 5.5".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 4.0, output: 20.0, cache_read: 0.2, cache_write: 5.0 },
            },
            Capabilities { thinking: ThinkingMode::AdaptiveNoOff, mid_conversation_system: true, mid_conversation_tools: true },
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
            Capabilities { thinking: ThinkingMode::AdaptiveNoOff, mid_conversation_system: true, mid_conversation_tools: true },
        ),
        (
            Model {
                id: "claude-fable-5-1".into(), name: "Claude Fable 5.1".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 10.0, output: 50.0, cache_read: 0.25, cache_write: 12.5 },
            },
            Capabilities { thinking: ThinkingMode::AdaptiveNoOff, mid_conversation_system: true, mid_conversation_tools: true },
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
    /// Whether the model accepts a `role: "system"` message inside
    /// `messages`. A model without it takes every system message after the
    /// leading run as user text.
    mid_conversation_system: bool,
    /// Whether the model accepts `tool_addition` and `tool_removal` blocks in
    /// such a message. Sonnet 5 takes the message and refuses the blocks with
    /// a 400 (verified live 2026-09-23), so the two are separate. A model
    /// without this takes its tools only at the head of the request.
    mid_conversation_tools: bool,
}

/// Look up the catalog row for one model. Every `RequestOptions.model` is a
/// `Model` returned verbatim by `registry::resolve`, and `registry::resolve`
/// returns only rows from `catalog()`. A `None` here therefore means
/// `registry::resolve` and `catalog()` no longer match.
fn capabilities(model_id: &str) -> Option<Capabilities> {
    catalog().into_iter().find(|(m, _)| m.id == model_id).map(|(_, caps)| caps)
}

/// Whether `reader` can use a thinking block that `producer` signed. Anthropic
/// binds a signature to its producer and lets a fixed set of other models read
/// it: Fable 5.1 and Mythos 5.1 read every Claude model's blocks; Opus 5.5
/// reads Opus 5 and the earlier Opus, Sonnet, and Haiku models but no Fable or
/// Mythos; no other model reads Opus 5.5, Fable 5.1, or Mythos 5.1. Every
/// other pair is unstated in the docs, so it is sent and the API decides. A
/// block the API cannot read is dropped without an error and reported.
fn reads_thinking_from(reader: &str, producer: &str) -> bool {
    let reader = ClaudeModel::parse(reader);
    let producer = ClaudeModel::parse(producer);
    let (Some(reader), Some(producer)) = (reader, producer) else {
        return false;
    };
    if reader.reads_every_claude_model() {
        return true;
    }
    if producer.is_unreadable_by_earlier_models() {
        return false;
    }
    if producer == ClaudeModel::OPUS_5_5 {
        return reader == ClaudeModel::OPUS_5_5;
    }
    if reader == ClaudeModel::OPUS_5_5 && matches!(producer.family, "fable" | "mythos") {
        return false;
    }
    true
}

/// A Claude model id reduced to what the readability rules key on: the
/// family and the version, with any date suffix ignored.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ClaudeModel {
    family: &'static str,
    major: u32,
    minor: u32,
}

impl ClaudeModel {
    const OPUS_5_5: ClaudeModel = ClaudeModel { family: "opus", major: 5, minor: 5 };

    fn parse(id: &str) -> Option<ClaudeModel> {
        let rest = id.strip_prefix("claude-")?;
        let mut parts = rest.split('-');
        let family = match parts.next()? {
            "haiku" => "haiku",
            "sonnet" => "sonnet",
            "opus" => "opus",
            "fable" => "fable",
            "mythos" => "mythos",
            _ => return None,
        };
        let major: u32 = parts.next()?.parse().ok()?;
        // A date suffix is eight digits; a minor version is one or two.
        let minor = parts.next().filter(|p| p.len() <= 2).and_then(|p| p.parse().ok()).unwrap_or(0);
        Some(ClaudeModel { family, major, minor })
    }

    /// Fable 5.1 and Mythos 5.1 read every Claude model's blocks. This and
    /// the predicate below are two separate rows of the documented table
    /// that happen to name the same models today; each holds its own row.
    fn reads_every_claude_model(&self) -> bool {
        matches!(self.family, "fable" | "mythos") && (self.major, self.minor) >= (5, 1)
    }

    /// A Fable 5.1 or Mythos 5.1 block is read by those two models and by
    /// no earlier one.
    fn is_unreadable_by_earlier_models(&self) -> bool {
        matches!(self.family, "fable" | "mythos") && (self.major, self.minor) >= (5, 1)
    }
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

fn build_request(api_key: &str, auth: Auth, model_id: &str, caps: Capabilities, projection: &Projection) -> reqwest::RequestBuilder {
    let url = "https://api.anthropic.com/v1/messages";

    let beta_header = assemble_betas(model_id, auth, caps, projection).join(",");
    tracing::debug!(betas = %beta_header, "Anthropic request betas");
    tracing::trace!(url, body = %projection.body, "Anthropic API request");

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
            .body(projection.body.to_string()),
        Auth::ApiKey => builder
            .header("x-api-key", api_key)
            .header("user-agent", RI_USER_AGENT)
            .body(projection.body.to_string()),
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
/// `claude-opus-5-5` with a User-Agent version of 2.1.257 is refused with a 400
/// `claude_code_version_too_old` naming 2.1.280 as the floor (verified live
/// 2026-09-23). Pin a real Claude Code release. The beta envelope in
/// `assemble_betas` comes from the same release, so bump the two together.
const CLAUDE_CODE_USER_AGENT: &str = "claude-cli/2.1.280 (external, cli)";

/// User-Agent for direct api-key requests; ri has no reason to hide here.
const RI_USER_AGENT: &str = concat!("ri/", env!("CARGO_PKG_VERSION"));

// The `anthropic-beta` opt-ins ri knows about: each value is the literal token
// Anthropic parses, the const name is its meaning. Claude Code keeps a
// registry of some forty entries, but most of those gate on a backend
// (bedrock/vertex/foundry) or an org feature-flag that ri does not have -- ri
// only ever talks to the first-party API -- so modelling them here would be
// machinery with nothing behind it. We carry exactly the ones a first-party
// request can earn.
const CLAUDE_CODE: &str = "claude-code-20250219";
const OAUTH_AUTH: &str = "oauth-2025-04-20";
const INTERLEAVED_THINKING: &str = "interleaved-thinking-2025-05-14";
const PROMPT_CACHING_SCOPE: &str = "prompt-caching-scope-2026-01-05";
const MID_CONVERSATION_SYSTEM: &str = "mid-conversation-system-2026-04-07";
/// Adds `thinking.block_binding` to the request and `input_transformations`
/// to every response: the API's own list of the thinking blocks it dropped.
const THINKING_BINDING_CONTROLS: &str = "thinking-binding-controls-2026-08-01";
/// `tool_addition` and `tool_removal` blocks by reference.
const MID_CONVERSATION_TOOL_CHANGES: &str = "mid-conversation-tool-changes-2026-07-01";
/// A `tool_addition` block that carries the tool's whole definition, so a
/// tool the session did not start with never touches the `tools` array.
const INLINE_TOOLS: &str = "inline-tools-2026-09-15";

/// Assemble the `anthropic-beta` opt-ins for one request. The set here is the
/// part of Claude Code's per-request assembler applicable to ri: first-party
/// transport only. The push order follows Claude Code, so a wire diff against
/// the real client stays small.
///
/// Two gates are computed two different ways, matching the real client in each
/// case. In Claude Code, `mid-conversation-system` comes from a per-model
/// capability, so ri reads it off the catalog row; `claude-code` comes from a
/// literal `includes("haiku")` test on the id, so ri tests the id the same way.
fn assemble_betas(model_id: &str, auth: Auth, caps: Capabilities, projection: &Projection) -> Vec<String> {
    let mut betas: Vec<String> = Vec::new();

    // `claude-code` is the opt-in for agentic-coding traffic. Claude Code omits
    // it for Haiku (`if(!o)n.push(pr)` where `o = id.includes("haiku")`, still
    // live in 2.1.280). ri sends it only while impersonating Claude Code
    // (OAuth). On that same path, `project` adds the "You are Claude Code"
    // system prefix.
    if auth == Auth::Oauth && !model_id.contains("haiku") {
        betas.push(CLAUDE_CODE.into());
    }
    if auth == Auth::Oauth {
        betas.push(OAUTH_AUTH.into());
    }
    // Interleaved thinking. On a first-party backend (ri is always
    // first-party) Claude Code's gate reduces to "every model except the
    // claude-3 family", and no claude-3 model reaches this account, so every
    // catalog row qualifies. Adaptive models interleave without it, and
    // Claude Code 2.1.280 still sends it to them. This opt-in is behind Claude
    // Code's own kill switch, so interleaved thinking can be disabled without
    // a rebuild.
    if !env_flag("DISABLE_INTERLEAVED_THINKING") {
        betas.push(INTERLEAVED_THINKING.into());
    }
    // Claude Code sends this on every first-party request, and ri is always
    // first-party. ri's body-root cache_control is honored without it, but it
    // keeps the envelope aligned with the client we impersonate.
    betas.push(PROMPT_CACHING_SCOPE.into());
    // Claude Code 2.1.280 sends this on every first-party request with
    // thinking on, with `block_binding` unset. ri sets `drop_block` on the
    // same requests, so the API drops an invalid block and names it instead
    // of refusing the request.
    if projection.thinking_on {
        betas.push(THINKING_BINDING_CONTROLS.into());
    }
    // Mid-stream system blocks. Claude Code opts in per model, not per family,
    // so the gate comes from the catalog row, not from the id.
    if caps.mid_conversation_system {
        betas.push(MID_CONVERSATION_SYSTEM.into());
    }
    // Tool changes inside a system message, only on a request that carries
    // one. Claude Code gates the inline form behind a feature flag; the API
    // accepted it over this account's OAuth token (verified 2026-09-23).
    if projection.tool_changes {
        betas.push(MID_CONVERSATION_TOOL_CHANGES.into());
        betas.push(INLINE_TOOLS.into());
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

/// A context projected onto one Messages request: the body, the deviations the
/// projection made, and the map from wire position back to context position
/// so the API's own transformation report can name a context block.
struct Projection {
    body: Value,
    deviations: Vec<Deviation>,
    wire: Vec<WireMessage>,
    /// Whether the request carries `tool_addition` or `tool_removal` blocks.
    tool_changes: bool,
    /// Whether the thinking configuration leaves thinking on.
    thinking_on: bool,
}

/// One message on the wire: the context message it came from and, per wire
/// block, the index of the context block it came from.
struct WireMessage {
    source: MessageId,
    blocks: Vec<usize>,
}

/// Project a context onto the Messages API.
///
/// The leading run of system messages is the top-level `system` field. Every
/// later system message goes in place as a `role: "system"` message on a model
/// that takes one, at a position the API allows, and as user text in a system
/// envelope otherwise. The earliest `Tools` declaration is the top-level
/// `tools` array; each later one becomes `tool_removal` and `tool_addition`
/// blocks in its system message, so the array never changes across a session
/// and earlier thinking stays bound to it. When any later declaration cannot
/// go in place, the set in force at the end of the context is sent at the head
/// instead, and every displaced declaration is reported.
fn project(opts: &RequestOptions, auth: Auth, caps: Capabilities, resolved: &media::ResolvedMap) -> Projection {
    let oauth = auth == Auth::Oauth;
    let (leading, rest) = projection::split_leading_system(&opts.messages);
    // Only emit structured tool protocol for complete call+result pairs.
    // Orphaned tool blocks from cross-provider contexts are downgraded to text.
    let complete = ri::complete_tool_pairs(&opts.messages);
    let mut deviations: Vec<Deviation> = Vec::new();

    let native = native_system_positions(rest, caps.mid_conversation_system);
    let declarations = tool_declarations(&opts.messages);
    // Every declaration after the first must sit in a system message that goes
    // in place; otherwise the tool timeline collapses to its final state.
    let positional = caps.mid_conversation_tools && declarations.iter().skip(1).all(|d| {
        d.message >= leading.len()
            && opts.messages[d.message].role == Role::System
            && native[d.message - leading.len()]
    });
    let head_tools: Vec<ToolSchema> = if positional {
        declarations.first().map(|d| d.tools.clone()).unwrap_or_default()
    } else {
        for d in declarations.iter().skip(1) {
            deviations.push(Deviation { message: opts.messages[d.message].id.clone(), block: Some(d.block), by: Side::Client, kind: DeviationKind::ToolsHoisted });
        }
        ri::declared_tools(&opts.messages)
    };

    let mut messages: Vec<Value> = Vec::new();
    let mut wire: Vec<WireMessage> = Vec::new();
    let mut tool_changes = false;
    // The declaration each later one is diffed against: the head array to
    // begin with, then the previous declaration on the wire.
    let mut in_force: Option<&[ToolSchema]> = declarations.first().map(|d| d.tools.as_slice());
    for (i, msg) in rest.iter().enumerate() {
        let index = leading.len() + i;
        if msg.role != Role::System {
            let (value, blocks) = convert_message(msg, &complete, resolved, &opts.model.id, &mut deviations);
            messages.push(value);
            wire.push(WireMessage { source: msg.id.clone(), blocks });
            continue;
        }

        let text = projection::joined_text(std::slice::from_ref(msg));
        if !native[i] {
            deviations.push(Deviation { message: msg.id.clone(), block: None, by: Side::Client, kind: DeviationKind::SystemDemotedToUser });
            if text.is_empty() {
                continue;
            }
            messages.push(json!({
                "role": "user",
                "content": [{ "type": "text", "text": projection::wrap_in_system_message(&text) }],
            }));
            wire.push(WireMessage { source: msg.id.clone(), blocks: vec![0] });
            continue;
        }

        let mut content: Vec<Value> = Vec::new();
        let mut blocks: Vec<usize> = Vec::new();
        if !text.is_empty() {
            content.push(json!({ "type": "text", "text": text }));
            blocks.push(0);
        }
        if positional {
            for (b, block) in msg.content.iter().enumerate() {
                let ContentBlock::Tools { tools } = block else { continue };
                let is_head = declarations.first().is_some_and(|d| d.message == index && d.block == b);
                if !is_head {
                    let (removed, added) = changes_between(in_force.unwrap_or(&[]), tools);
                    for name in removed {
                        let wire_name = if oauth { to_claude_code_name(name) } else { name.to_string() };
                        content.push(json!({
                            "type": "tool_removal",
                            "tool": { "type": "tool_reference", "name": wire_name },
                        }));
                        blocks.push(b);
                        tool_changes = true;
                    }
                    for tool in added {
                        content.push(json!({
                            "type": "tool_addition",
                            "tool": { "type": "tool_definition", "definition": tool_json(tool, oauth) },
                        }));
                        blocks.push(b);
                        tool_changes = true;
                    }
                }
                in_force = Some(tools.as_slice());
            }
        }
        if content.is_empty() {
            continue;
        }
        messages.push(json!({ "role": "system", "content": content }));
        wire.push(WireMessage { source: msg.id.clone(), blocks });
    }

    let max_tokens = opts.max_tokens.unwrap_or(opts.model.max_tokens);

    let mut body = json!({
        "model": opts.model.id,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": true,
        "cache_control": { "type": "ephemeral" },
    });

    let system = projection::joined_text(leading);
    if oauth {
        let mut system_blocks = vec![
            json!({ "type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude." }),
        ];
        if !system.is_empty() {
            system_blocks.push(json!({ "type": "text", "text": system }));
        }
        body["system"] = json!(system_blocks);
    } else if !system.is_empty() {
        body["system"] = json!([{ "type": "text", "text": system }]);
    }

    if !head_tools.is_empty() {
        let tools: Vec<Value> = head_tools.iter().map(|t| tool_json(t, oauth)).collect();
        body["tools"] = json!(tools);
    }

    let thinking_on = opts.model.reasoning && apply_thinking(&mut body, opts.thinking, caps.thinking);

    Projection { body, deviations, wire, tool_changes, thinking_on }
}

/// For each message after the leading system run, whether a system message
/// there goes to the model as `role: "system"`. The API accepts one only
/// directly after a user turn (a tool-result turn counts) or another system
/// message, and only when an assistant turn or the end of the array follows
/// the run it belongs to. A run that fails either test is sent as user text.
/// `false` at every non-system position.
fn native_system_positions(rest: &[Message], model_accepts_system: bool) -> Vec<bool> {
    let mut native = vec![false; rest.len()];
    if !model_accepts_system {
        return native;
    }
    let mut last_wire_role: Option<Role> = None;
    let mut i = 0;
    while i < rest.len() {
        if rest[i].role != Role::System {
            last_wire_role = Some(projection::wire_role(&rest[i]));
            i += 1;
            continue;
        }
        let end = rest[i..].iter().position(|m| m.role != Role::System).map_or(rest.len(), |n| i + n);
        let follows_user = matches!(last_wire_role, Some(Role::User) | Some(Role::System));
        let precedes_assistant = rest.get(end).map_or(true, |m| projection::wire_role(m) == Role::Assistant);
        let ok = follows_user && precedes_assistant;
        for slot in &mut native[i..end] {
            *slot = ok;
        }
        last_wire_role = Some(if ok { Role::System } else { Role::User });
        i = end;
    }
    native
}

/// Where a context declares its tools: the message and block index of every
/// `Tools` block, in list order, with the set it states.
struct ToolDeclaration<'a> {
    message: usize,
    block: usize,
    tools: &'a Vec<ToolSchema>,
}

fn tool_declarations(messages: &[Message]) -> Vec<ToolDeclaration<'_>> {
    let mut out = Vec::new();
    for (message, m) in messages.iter().enumerate() {
        for (block, b) in m.content.iter().enumerate() {
            if let ContentBlock::Tools { tools } = b {
                out.push(ToolDeclaration { message, block, tools });
            }
        }
    }
    out
}

/// The changes that carry the tool set `before` to the set `after`: the names
/// no longer present, and every tool that is new or whose schema differs. A
/// tool defined again under its name replaces the earlier definition from
/// that point on.
fn changes_between<'a>(before: &'a [ToolSchema], after: &'a [ToolSchema]) -> (Vec<&'a str>, Vec<&'a ToolSchema>) {
    let removed = before
        .iter()
        .filter(|b| !after.iter().any(|a| a.name == b.name))
        .map(|b| b.name.as_str())
        .collect();
    let added = after
        .iter()
        .filter(|a| !before.iter().any(|b| b == *a))
        .collect();
    (removed, added)
}

/// The wire form of one tool definition: the same object in the `tools` array
/// and inside a `tool_addition` block. The shape is fixed, because the array
/// is part of every thinking block's bound prefix.
fn tool_json(t: &ToolSchema, oauth: bool) -> Value {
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
}

/// The thinking-config shape one model accepts. Anthropic split the API in
/// February 2026: the hybrid-reasoning generation takes an adaptive effort
/// suggestion, and older models still require a hard `budget_tokens` ceiling.
/// Opus 5.5, Fable, and Mythos are adaptive with no off switch --
/// `{"type":"disabled"}` is refused with a 400 -- so they form a third mode.
/// That 400 covers the disable field only, and it is not a guarantee of a
/// thinking block on every turn: at its least effort, Fable 5.1 returns no
/// thinking block at all for a small question, and Opus 5.5 at its default
/// effort answered a trivial one without thinking.
#[derive(Clone, Copy)]
enum ThinkingMode {
    Budget,
    Adaptive,
    AdaptiveNoOff,
}

/// Write the thinking configuration for a reasoning model and report whether
/// thinking is on. Off takes a different form in each mode: an omitted field
/// in the budget mode, an explicit `disabled` in the adaptive mode, and least
/// effort in the no-off mode. The effort/budget maps, the disable ceiling, and
/// the no-off 400 are all verified against the live API.
///
/// Every on configuration carries `block_binding` with `drop_block`: a
/// replayed thinking block whose prefix changed is dropped and reported
/// instead of failing the request, on every account. ri recombines contexts
/// freely, so that report is the normal way a context edit shows up.
fn apply_thinking(body: &mut Value, level: ThinkingLevel, mode: ThinkingMode) -> bool {
    match mode {
        ThinkingMode::Budget => {
            let budget = match level {
                ThinkingLevel::Off => return false, // an absent field is no extended thinking
                ThinkingLevel::Low => 1024,
                ThinkingLevel::Medium => 4096,
                ThinkingLevel::High => 16384,
                ThinkingLevel::XHigh => 32768,
            };
            body["thinking"] = json!({
                "type": "enabled",
                "budget_tokens": budget,
                "block_binding": { "prefix_mismatch_behavior": "drop_block" },
            });
            true
        }
        ThinkingMode::Adaptive => {
            // Opus 5 thinks by default, so off must be an explicit `disabled`; the
            // older adaptive models default off and take it as a verified no-op.
            // No effort rides with it, keeping under the `effort <= high` ceiling
            // that disabling requires.
            if level == ThinkingLevel::Off {
                body["thinking"] = json!({ "type": "disabled" });
                false
            } else {
                set_adaptive(body, adaptive_effort(level));
                true
            }
        }
        ThinkingMode::AdaptiveNoOff => {
            // An explicit `disabled` for Opus 5.5, Fable, and Mythos is refused
            // with a 400, so off becomes least effort here. An omitted field
            // would instead mean the default effort, and that is the opposite
            // of off.
            if level == ThinkingLevel::Off {
                tracing::debug!("model has no thinking off switch; 'off' clamped to minimum effort");
            }
            set_adaptive(body, adaptive_effort(level));
            true
        }
    }
}

/// The adaptive request shape. `display: "summarized"` opts into the server-side
/// reasoning summary -- required for Opus 4.7 to stream thinking at all, accepted
/// verbatim by the rest, and the only way the 5-series returns thinking text.
fn set_adaptive(body: &mut Value, effort: &str) {
    body["thinking"] = json!({
        "type": "adaptive",
        "display": "summarized",
        "block_binding": { "prefix_mismatch_behavior": "drop_block" },
    });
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

/// The wire form of one user or assistant message, with the context block
/// index behind each wire block.
fn convert_message(
    msg: &Message,
    complete: &HashSet<&str>,
    resolved: &media::ResolvedMap,
    target_model: &str,
    deviations: &mut Vec<Deviation>,
) -> (Value, Vec<usize>) {
    let role = match projection::wire_role(msg) {
        Role::Assistant => "assistant",
        // A system message never reaches here: `project` sends the leading
        // run as the system field and every later one through its own path.
        Role::User | Role::System => "user",
    };

    let mut content: Vec<Value> = Vec::new();
    let mut blocks: Vec<usize> = Vec::new();
    for (b, block) in msg.content.iter().enumerate() {
        let value = match block {
            // An error block is a note for the operator, never model input.
            ContentBlock::Error { .. } => None,
            // A declaration is carried by the request head or by a system
            // message; `project` decided which before this call.
            ContentBlock::Tools { .. } => None,
            ContentBlock::ToolUse { id, .. } if !complete.contains(id.as_str()) => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolCallDemotedToText });
                block.tool_as_text().map(|t| json!({ "type": "text", "text": t }))
            }
            ContentBlock::ToolResult { tool_use_id, .. } if !complete.contains(tool_use_id.as_str()) => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ToolResultDemotedToText });
                block.tool_as_text().map(|t| json!({ "type": "text", "text": t }))
            }
            ContentBlock::Thinking { thinking, replay, model } => {
                let outcome = wire_thinking(msg.role, target_model, thinking, replay.as_ref(), model.as_deref());
                match outcome {
                    WireThinking::Native(v) => Some(v),
                    WireThinking::Text(t) => {
                        deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText });
                        Some(json!({ "type": "text", "text": t }))
                    }
                    WireThinking::Drop(reason) => {
                        deviations.push(Deviation { message: msg.id.clone(), block: Some(b), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason } });
                        None
                    }
                }
            }
            _ => convert_content(block, resolved, msg, b, deviations),
        };
        if let Some(v) = value {
            content.push(v);
            blocks.push(b);
        }
    }

    (json!({ "role": role, "content": content }), blocks)
}

/// How one thinking block goes to the model.
enum WireThinking {
    /// The block itself, replay token included.
    Native(Value),
    /// The summary as labeled text; the token stays home.
    Text(String),
    /// Nothing: no token this model can use and no text to show.
    Drop(DropReason),
}

/// Decide the wire form of a thinking block. A signature is replayed only
/// when the block names a Claude producer the target reads; a redacted block
/// the same way, and it has no text to fall back on. An OpenAI item, a
/// foreign or unknown producer, a token-less block, and any thinking inside a
/// user-role message go as text.
///
/// A Claude block the target cannot read goes as its summary text rather
/// than as the native block the API would drop, so the model still sees the
/// earlier model's reasoning. The alternative that would keep a later round
/// trip intact -- sending every block natively and the summaries in a
/// message of their own -- is refused by Anthropic's classifier as
/// `reasoning_extraction`, and the refusal repeats on every later request
/// that carries the message (verified live 2026-09-23). The cost of text is
/// that a session that swaps models and swaps back loses the thinking
/// produced in between.
fn wire_thinking(
    role: Role,
    target_model: &str,
    thinking: &str,
    replay: Option<&ThinkingReplay>,
    producer: Option<&str>,
) -> WireThinking {
    let as_text = |reason: DropReason| match projection::thinking_as_text(thinking) {
        Some(t) => WireThinking::Text(t),
        None => WireThinking::Drop(reason),
    };
    if role != Role::Assistant {
        return as_text(DropReason::TokenAbsent);
    }
    match replay {
        Some(ThinkingReplay::Signature(sig)) | Some(ThinkingReplay::Redacted(sig)) => {
            let Some(producer) = producer.filter(|p| p.starts_with("claude-")) else {
                return as_text(DropReason::TokenAbsent);
            };
            if !reads_thinking_from(target_model, producer) {
                return as_text(DropReason::ProducerNotRead);
            }
            match replay {
                Some(ThinkingReplay::Redacted(_)) => WireThinking::Native(json!({
                    "type": "redacted_thinking", "data": sig,
                })),
                _ => WireThinking::Native(json!({
                    "type": "thinking", "thinking": thinking, "signature": sig,
                })),
            }
        }
        Some(ThinkingReplay::Encrypted(_)) | None => as_text(DropReason::TokenAbsent),
    }
}

/// The Anthropic wire form of one block, or `None` when Claude has nothing to
/// receive. Claude rejects a text block without non-whitespace content, so a
/// blank block is left out. Tool blocks and thinking blocks arrive here only
/// once `convert_message` has settled their protocol form.
fn convert_content(
    c: &ContentBlock,
    resolved: &media::ResolvedMap,
    msg: &Message,
    block: usize,
    deviations: &mut Vec<Deviation>,
) -> Option<Value> {
    let value = match c {
        ContentBlock::Text { text, .. } => {
            if text.trim().is_empty() {
                return None;
            }
            json!({ "type": "text", "text": text })
        }
        ContentBlock::Thinking { thinking, .. } => {
            // A thinking block nested inside a tool result: text is all it
            // can be there.
            deviations.push(Deviation { message: msg.id.clone(), block: Some(block), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText });
            json!({ "type": "text", "text": projection::thinking_as_text(thinking)? })
        }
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
            Some(media::Resolved::Placeholder(t)) => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                json!({ "type": "text", "text": t })
            }
            // FileUri is not an Anthropic concept; surface as text. A missing
            // entry degrades to descriptive text -- never a drop.
            Some(media::Resolved::FileUri { .. }) | None => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                json!({ "type": "text", "text": c.as_text_or_placeholder() })
            }
        },
        ContentBlock::ToolUse { id, name, input, .. } => json!({
            "type": "tool_use", "id": id, "name": name, "input": input
        }),
        ContentBlock::ToolResult { tool_use_id, content, is_error, .. } => {
            let content_json: Vec<Value> = content
                .iter()
                .filter_map(|b| convert_content(b, resolved, msg, block, deviations))
                .collect();
            json!({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": content_json,
                "is_error": is_error,
            })
        }
        ContentBlock::Error { .. } | ContentBlock::Tools { .. } => return None,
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
    /// A safety-redacted thinking block: its whole payload arrives in the
    /// start event as `data`, and it must go back to the API unchanged.
    RedactedThinking { data: String },
    ToolUse { id: String },
}

struct AnthropicState {
    blocks: HashMap<usize, AnthropicBlock>,
    signatures: HashMap<usize, String>,
    usage: Usage,
    raw_usage: serde_json::Map<String, Value>,
    is_oauth: bool,
    /// The tools in force, for mapping a Claude Code tool name back to ri's.
    declared_tools: Vec<ToolSchema>,
    /// Wire position back to context position, for the API's transformation
    /// report.
    wire: Vec<WireMessage>,
}

impl AnthropicState {
    fn new(is_oauth: bool, declared_tools: Vec<ToolSchema>, wire: Vec<WireMessage>) -> Self {
        Self {
            blocks: HashMap::new(),
            signatures: HashMap::new(),
            usage: Usage::default(),
            raw_usage: serde_json::Map::new(),
            is_oauth,
            declared_tools,
            wire,
        }
    }

    /// Remap Claude Code tool names back to our original names when using OAuth.
    fn remap_tool_name(&self, name: String) -> String {
        if !self.is_oauth { return name; }
        from_claude_code_name(&name, &self.declared_tools)
    }

    /// Turn the API's `input_transformations` array into deviations. Each
    /// entry names a wire block by path (`messages.3.content.0`) and gives a
    /// reason; the wire map turns the path back into a context message and
    /// block. An entry of a type or reason this version does not know is kept
    /// under its own word, as the docs ask.
    fn deviations_from_transformations(&self, list: &Value) -> Vec<Result<StreamEvent, ApiError>> {
        let Some(entries) = list.as_array() else { return Vec::new() };
        let mut out = Vec::new();
        for entry in entries {
            let kind = entry["type"].as_str().unwrap_or("");
            let path = entry["path"].as_str().unwrap_or("");
            let reason = entry["reason"].as_str().unwrap_or("");
            let Some((message, block)) = self.site(path) else {
                tracing::warn!("the API reported a transformation at [{}], which maps to no context message", path);
                continue;
            };
            let kind = match kind {
                "thinking_dropped" => DeviationKind::ThinkingDropped {
                    reason: match reason {
                        "prefix_binding_mismatch" => DropReason::PrefixChanged,
                        "model_binding_mismatch" => DropReason::ProducerNotRead,
                        other => DropReason::Unrecognized(other.to_string()),
                    },
                },
                "thinking_mismatch_allowed" => DeviationKind::ThinkingReadDespitePrefixChange,
                other => {
                    tracing::debug!("the API reported a transformation of unknown type [{}] at [{}]", other, path);
                    continue;
                }
            };
            out.push(Ok(StreamEvent::Deviation(Deviation { message, block, by: Side::Server, kind })));
        }
        out
    }

    /// The context message and block behind a wire path.
    fn site(&self, path: &str) -> Option<(MessageId, Option<usize>)> {
        let rest = path.strip_prefix("messages.")?;
        let (message, tail) = rest.split_once('.').unwrap_or((rest, ""));
        let message: usize = message.parse().ok()?;
        let wire = self.wire.get(message)?;
        let block = tail
            .strip_prefix("content.")
            .and_then(|b| b.parse::<usize>().ok())
            .and_then(|b| wire.blocks.get(b).copied());
        Some((wire.source.clone(), block))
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
                    "redacted_thinking" => {
                        let data = parsed["content_block"]["data"].as_str().unwrap_or("").to_string();
                        self.blocks.insert(index, AnthropicBlock::RedactedThinking { data });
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
                            replay: sig.map(ThinkingReplay::Signature),
                        })),
                        AnthropicBlock::RedactedThinking { data } => out.push(Ok(StreamEvent::ThinkingEnd {
                            replay: Some(ThinkingReplay::Redacted(data.clone())),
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
                    // The API's list of the thinking blocks it dropped from
                    // this request, present under the binding-controls beta.
                    if let Some(list) = parsed.get("message").and_then(|m| m.get("input_transformations")) {
                        out.extend(self.deviations_from_transformations(list));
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
                    // After a server-side model fallback the final delta
                    // carries the serving model's list.
                    if let Some(list) = parsed.get("input_transformations") {
                        out.extend(self.deviations_from_transformations(list));
                    }
                    // A refusal is an ordinary 200 with no content, so without
                    // this the turn would end as an empty message and no one
                    // would learn why. Retrying the same request draws the
                    // same refusal, so it is an inline error, not an ApiError.
                    match parsed["delta"]["stop_reason"].as_str() {
                        Some("refusal") => {
                            let details = &parsed["delta"]["stop_details"];
                            let category = details["category"].as_str().unwrap_or("none given");
                            let explanation = details["explanation"].as_str().unwrap_or("no explanation given");
                            tracing::warn!("the model refused the request (category [{}]): {}", category, explanation);
                            out.push(Ok(StreamEvent::Error(format!(
                                "The model refused this request (refusal category [{}]): {}",
                                category, explanation
                            ))));
                        }
                        Some("max_tokens") => {
                            tracing::warn!("the model stopped at the output token limit (stop reason [max_tokens])");
                            out.push(Ok(StreamEvent::Error(
                                "The model reached the output token limit, so this reply is cut off (stop reason [max_tokens])".into(),
                            )));
                        }
                        Some("model_context_window_exceeded") => {
                            tracing::warn!("the model stopped at the end of its context window (stop reason [model_context_window_exceeded])");
                            out.push(Ok(StreamEvent::Error(
                                "The model reached the end of its context window, so this reply is cut off (stop reason [model_context_window_exceeded])".into(),
                            )));
                        }
                        _ => {}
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

    fn signed(model: &str) -> ContentBlock {
        ContentBlock::Thinking {
            thinking: "hm".into(),
            replay: Some(ThinkingReplay::Signature("c2ln".into())),
            model: Some(model.into()),
        }
    }

    fn options(model_id: &str, messages: Vec<Message>) -> RequestOptions {
        let model = catalog().into_iter().map(|(m, _)| m).find(|m| m.id == model_id).unwrap();
        let dir = std::env::temp_dir().join("ri-anthropic-projection-test");
        RequestOptions {
            model,
            messages,
            thinking: ThinkingLevel::Medium,
            max_tokens: None,
            native_tools: false,
            blobs: Arc::new(ri::Blobs::new(dir).unwrap()),
        }
    }

    fn projected(model_id: &str, messages: Vec<Message>) -> Projection {
        let opts = options(model_id, messages);
        let caps = capabilities(model_id).unwrap();
        project(&opts, Auth::ApiKey, caps, &media::ResolvedMap::new())
    }

    /// A session that starts with a prompt and tools, runs one tool round,
    /// then narrows its tools and changes its instructions mid-way. On Opus
    /// 5.5 the head of the request stays as first sent and the changes ride
    /// in place; on Opus 4.7 the same context is flattened and reported.
    #[test]
    fn session_that_changes_tools_and_instructions_midway() {
        let messages = vec![
            system(vec![ContentBlock::text("Be terse."), ContentBlock::tools(vec![schema("read"), schema("exec")])]),
            user("go"),
            assistant(vec![signed("claude-opus-5-5"), ContentBlock::tool_use("t1", "read", json!({}))]),
            Message::new(Role::User, vec![ContentBlock::tool_result_text("t1", "ok", false, None)], None),
            system(vec![ContentBlock::text("Read-only from now on."), ContentBlock::tools(vec![schema("read")])]),
        ];

        let p = projected("claude-opus-5-5", messages.clone());
        let body = &p.body;
        assert_eq!(body["system"][0]["text"], "Be terse.");
        assert_eq!(body["tools"].as_array().unwrap().len(), 2, "head tools stay as first declared");
        let wire = body["messages"].as_array().unwrap();
        assert_eq!(wire.len(), 4);
        let last = &wire[3];
        assert_eq!(last["role"], "system");
        assert_eq!(last["content"][0]["text"], "Read-only from now on.");
        assert_eq!(last["content"][1]["type"], "tool_removal");
        assert_eq!(last["content"][1]["tool"]["name"], "exec");
        assert!(p.tool_changes);
        assert!(p.thinking_on);
        assert_eq!(body["thinking"]["block_binding"]["prefix_mismatch_behavior"], "drop_block");
        assert_eq!(wire[1]["content"][0]["type"], "thinking", "own signature replays natively");
        assert!(p.deviations.is_empty(), "{:?}", p.deviations);

        let p = projected("claude-opus-4-7", messages);
        let body = &p.body;
        assert_eq!(body["tools"].as_array().unwrap().len(), 1, "flattened to the set in force");
        let wire = body["messages"].as_array().unwrap();
        assert_eq!(wire[3]["role"], "user");
        assert!(wire[3]["content"][0]["text"].as_str().unwrap().starts_with("<system-message>"));
        assert!(!p.tool_changes);
        let kinds: Vec<&DeviationKind> = p.deviations.iter().map(|d| &d.kind).collect();
        assert!(kinds.contains(&&DeviationKind::ToolsHoisted));
        assert!(kinds.contains(&&DeviationKind::SystemDemotedToUser));
        assert!(kinds.contains(&&DeviationKind::ThinkingDemotedToText), "4.7 does not read 5.5's blocks");
    }

    /// A context grafted together from several producers: a Gemini block, an
    /// OpenAI block, a block without a producer, and a system message that
    /// lands right after an assistant turn.
    #[test]
    fn grafted_context_from_several_producers() {
        let messages = vec![
            system(vec![ContentBlock::text("Be terse.")]),
            user("go"),
            assistant(vec![signed("gemini-3.1-pro-preview"), ContentBlock::text("a")]),
            assistant(vec![
                ContentBlock::Thinking { thinking: String::new(), replay: Some(ThinkingReplay::Encrypted("{}".into())), model: Some("gpt-5.5".into()) },
                ContentBlock::text("b"),
            ]),
            system(vec![ContentBlock::text("Now be verbose.")]),
            user("more"),
            assistant(vec![ContentBlock::Thinking { thinking: "old".into(), replay: Some(ThinkingReplay::Signature("c2ln".into())), model: None }, ContentBlock::text("c")]),
        ];
        let p = projected("claude-opus-5-5", messages);
        let wire = p.body["messages"].as_array().unwrap();
        assert_eq!(wire[1]["content"][0]["text"], "[thinking: hm]", "a Gemini signature never goes to Claude");
        assert_eq!(wire[2]["content"].as_array().unwrap().len(), 1, "an empty OpenAI item is dropped");
        assert_eq!(wire[3]["role"], "user", "a system message after an assistant turn is demoted");
        assert_eq!(wire[5]["content"][0]["text"], "[thinking: old]", "an unprovenanced signature is not trusted");
        let kinds: Vec<&DeviationKind> = p.deviations.iter().map(|d| &d.kind).collect();
        assert_eq!(kinds.iter().filter(|k| ***k == DeviationKind::ThinkingDemotedToText).count(), 2);
        assert!(kinds.contains(&&DeviationKind::ThinkingDropped { reason: DropReason::TokenAbsent }));
        assert!(kinds.contains(&&DeviationKind::SystemDemotedToUser));
    }

    #[test]
    fn readability_follows_the_documented_table() {
        assert!(reads_thinking_from("claude-opus-5-5", "claude-opus-5"));
        assert!(reads_thinking_from("claude-opus-5-5", "claude-haiku-4-5-20251001"));
        assert!(reads_thinking_from("claude-opus-5-5", "claude-opus-5-5"));
        assert!(!reads_thinking_from("claude-opus-5-5", "claude-fable-5-1"));
        assert!(!reads_thinking_from("claude-opus-5-5", "claude-fable-5"));
        assert!(reads_thinking_from("claude-fable-5-1", "claude-opus-5-5"));
        assert!(reads_thinking_from("claude-fable-5-1", "claude-mythos-5-1"));
        assert!(!reads_thinking_from("claude-opus-5", "claude-opus-5-5"));
        assert!(!reads_thinking_from("claude-sonnet-5", "claude-fable-5-1"));
        assert!(reads_thinking_from("claude-sonnet-5", "claude-opus-4-8"));
        assert!(!reads_thinking_from("claude-opus-5-5", "gemini-3-flash"));
    }

    #[test]
    fn transformation_paths_map_back_to_context_blocks() {
        let m = assistant(vec![ContentBlock::Error { message: "x".into(), details: None }, signed("claude-opus-5-5")]);
        let id = m.id.clone();
        let state = AnthropicState::new(false, vec![], vec![
            WireMessage { source: MessageId::new("u"), blocks: vec![0] },
            WireMessage { source: id.clone(), blocks: vec![1] },
        ]);
        let events = state.deviations_from_transformations(&json!([
            { "type": "thinking_dropped", "path": "messages.1.content.0", "reason": "prefix_binding_mismatch" },
            { "type": "thinking_dropped", "path": "messages.9.content.0", "reason": "model_binding_mismatch" },
            { "type": "future", "path": "messages.1.content.0", "reason": "x" },
        ]));
        assert_eq!(events.len(), 1);
        match &events[0] {
            Ok(StreamEvent::Deviation(d)) => {
                assert_eq!(d.message, id);
                assert_eq!(d.block, Some(1), "wire block 0 is context block 1 (the error block was left out)");
                assert_eq!(d.by, Side::Server);
                assert_eq!(d.kind, DeviationKind::ThinkingDropped { reason: DropReason::PrefixChanged });
            }
            other => panic!("unexpected {:?}", other.as_ref().map(|_| ())),
        }
    }
}
