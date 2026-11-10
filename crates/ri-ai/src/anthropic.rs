// Anthropic provider -- self-contained implementation.
//
// Handles: model catalog, credential management, request building,
// SSE interpretation, and login flow.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::pin::Pin;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::Duration;
use async_trait::async_trait;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;

use ri::{
    ApiError, AuthMethod, BlobHash, BlockKind, ContentBlock, Deviation, DeviationKind, DropReason,
    EventStream, Facet, HasMeta, LlmProvider, Message, MessageId, Model, ModelCost, RequestOptions,
    Role, Side, StopReason, StreamEvent, ThinkingLevel, ToolSchema, Usage,
};
use crate::citations::{Citation, Citations};
use crate::sse::{self, SseEvent, SseInterpreter};
use crate::creds::{self, CredsGuard, Credentials};
use crate::json_difference::find_json_difference;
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
        let request_organization_id = look_up_organization_id(&api_key, auth).await;

        let resolved = resolve_blobs(&opts).await;
        let projection = project(&opts, auth, caps, &resolved, request_organization_id.as_deref());
        let betas = assemble_betas(&opts.model.id, auth, caps, &projection).join(",");
        tracing::debug!(betas = %betas, "Anthropic request betas");
        let request = build_request(&api_key, auth, &betas, &projection.body);
        let (headers, bytes) = sse::send(request, classify_error).await?;
        let reply_organization_id = read_organization_id_header(&headers);
        if reply_organization_id != request_organization_id {
            tracing::warn!(
                "Anthropic served the reply as organization [{}], but ri projected the request for organization [{}], \
                 so the reply's encrypted blocks record the organization that served it",
                reply_organization_id.as_deref().unwrap_or(""), request_organization_id.as_deref().unwrap_or("")
            );
        }
        if let Some(id) = &reply_organization_id {
            remember_organization_id(&api_key, id);
        }
        let state = AnthropicState::new(&opts.model.id, reply_organization_id, is_oauth, ri::declared_tools(&opts.messages), projection.wire);
        let made_before_sending = futures::stream::iter(
            projection.deviations.into_iter().map(|d| Ok(StreamEvent::Deviation(d))),
        );
        let first_request = FirstRequest { api_key, auth, betas, body: projection.body };
        Ok(Box::pin(made_before_sending.chain(stream_continuing_paused_turns(Box::pin(bytes), state, first_request))))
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
        // Fable 5.2 costs a fifth less than Fable 5.1 and keeps the same cache
        // read multiplier. Only Fable 5.2 and Mythos 5.2 read its thinking,
        // and only in the organization that produced it. Anthropic serves it
        // over OAuth only to a Claude Code build of 2.1.290 or newer (verified
        // live 2026-11-10).
        (
            Model {
                id: "claude-fable-5-2".into(), name: "Claude Fable 5.2".into(),
                reasoning: true, context_window: 1_000_000, max_tokens: 128_000,
                cost: ModelCost { input: 8.0, output: 40.0, cache_read: 0.2, cache_write: 10.0 },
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
/// it: a Fable or Mythos model of 5.1 or later reads every Claude model's
/// blocks except those of a later Fable or Mythos, and its own blocks are read
/// only by Fable and Mythos models of its version or later; Opus 5.5 reads
/// Opus 5 and the earlier Opus, Sonnet, and Haiku models but no Fable or
/// Mythos; no other model reads Opus 5.5. Every other pair is unstated in the
/// docs, so it is sent and the API decides. A block the API cannot read is
/// dropped without an error and reported. Every Fable 5.2 row was verified
/// live against Fable 5.1, Opus 5.5, Opus 5, and Fable 5 on 2026-11-10.
fn reads_thinking_from(reader: &str, producer: &str) -> bool {
    let reader = ClaudeModel::parse(reader);
    let producer = ClaudeModel::parse(producer);
    let (Some(reader), Some(producer)) = (reader, producer) else {
        return false;
    };
    match (reader.is_fable_or_mythos_5_1_or_later(), producer.is_fable_or_mythos_5_1_or_later()) {
        (true, true) => return (reader.major, reader.minor) >= (producer.major, producer.minor),
        (true, false) => return true,
        (false, true) => return false,
        (false, false) => {}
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

    /// Whether the model is a Fable or Mythos model of 5.1 or later. Such a
    /// model reads every Claude model's blocks except those of a later Fable
    /// or Mythos, and its own blocks are read only by Fable and Mythos models
    /// of its version or later.
    fn is_fable_or_mythos_5_1_or_later(&self) -> bool {
        matches!(self.family, "fable" | "mythos") && (self.major, self.minor) >= (5, 1)
    }

    /// Whether the model's thinking blocks are read only in the organization
    /// that produced them. Anthropic documents this for Fable 5.2, Mythos
    /// 5.2, Sonnet 5.5, and Haiku 5.5. Any other model's blocks go natively,
    /// so the API reports a model missing from this list the first time its
    /// blocks cross accounts.
    fn binds_thinking_to_organization(&self) -> bool {
        matches!(
            (self.family, self.major, self.minor),
            ("fable", 5, 2) | ("mythos", 5, 2) | ("sonnet", 5, 5) | ("haiku", 5, 5)
        )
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

fn build_request(api_key: &str, auth: Auth, betas: &str, body: &Value) -> reqwest::RequestBuilder {
    let url = "https://api.anthropic.com/v1/messages";
    tracing::trace!(url, body = %body, "Anthropic API request");

    let builder = reqwest::Client::new()
        .post(url)
        .header("anthropic-version", ANTHROPIC_VERSION)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .header("anthropic-beta", betas)
        .body(body.to_string());
    add_authentication_headers(builder, api_key, auth)
}

const ANTHROPIC_VERSION: &str = "2023-06-01";

fn add_authentication_headers(builder: reqwest::RequestBuilder, api_key: &str, auth: Auth) -> reqwest::RequestBuilder {
    match auth {
        Auth::Oauth => builder
            .header("authorization", format!("Bearer {api_key}"))
            .header("anthropic-dangerous-direct-browser-access", "true")
            .header("user-agent", CLAUDE_CODE_USER_AGENT)
            .header("x-app", "cli"),
        Auth::ApiKey => builder
            .header("x-api-key", api_key)
            .header("user-agent", RI_USER_AGENT),
    }
}

/// The organization each credential authenticates as, by credential. A
/// credential belongs to one organization for its whole life, so an entry
/// never goes stale, and a login to another organization is a new credential.
static ORGANIZATION_ID_BY_CREDENTIAL: LazyLock<std::sync::Mutex<HashMap<String, String>>> = LazyLock::new(Default::default);

/// How long the organization lookup may take. A stalled lookup must not
/// hold up the turn: past this, the request goes with its encrypted blocks
/// as text.
const ORGANIZATION_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

/// The organization a credential authenticates as. Only that organization
/// reads the encrypted fields of the blocks it produced, so projection needs
/// it before the request goes out. Anthropic names the organization in the
/// `anthropic-organization-id` header of every response: each reply records
/// it, and a credential no reply has named yet lists one model to read it.
/// `None` when there is no credential or the lookup fails or names none;
/// projection then sends every block with encrypted fields as text, and the
/// request still goes.
async fn look_up_organization_id(api_key: &str, auth: Auth) -> Option<String> {
    if api_key.is_empty() {
        return None;
    }
    if let Some(id) = ORGANIZATION_ID_BY_CREDENTIAL.lock().unwrap_or_else(|e| e.into_inner()).get(api_key) {
        return Some(id.clone());
    }
    let mut builder = reqwest::Client::new()
        .get("https://api.anthropic.com/v1/models?limit=1")
        .timeout(ORGANIZATION_LOOKUP_TIMEOUT)
        .header("anthropic-version", ANTHROPIC_VERSION);
    if auth == Auth::Oauth {
        builder = builder.header("anthropic-beta", OAUTH_AUTH);
    }
    let id = match sse::send(add_authentication_headers(builder, api_key, auth), classify_error).await {
        Ok((headers, _)) => read_organization_id_header(&headers),
        Err(e) => {
            tracing::warn!(
                "ri could not ask Anthropic which organization the credential belongs to, \
                 so this request sends every block with encrypted fields as text: {}",
                e.display_chain()
            );
            return None;
        }
    };
    let Some(id) = id else {
        tracing::warn!(
            "Anthropic named no organization for the credential, so ri sends every block with encrypted fields as text"
        );
        return None;
    };
    tracing::info!("The Anthropic credential authenticates as organization [{}]", id);
    remember_organization_id(api_key, &id);
    Some(id)
}

fn remember_organization_id(api_key: &str, id: &str) {
    ORGANIZATION_ID_BY_CREDENTIAL.lock().unwrap_or_else(|e| e.into_inner()).insert(api_key.to_string(), id.to_string());
}

fn read_organization_id_header(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers.get("anthropic-organization-id").and_then(|v| v.to_str().ok()).map(String::from)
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
/// 2026-09-23), and `claude-fable-5-2` names 2.1.290 (verified live
/// 2026-11-10). Pin a real Claude Code release. The beta envelope in
/// `assemble_betas` was read from 2.1.280; under this 2.1.311 string it was
/// accepted by Fable 5.2, Fable 5.1, Opus 5.5, Opus 5, and Fable 5 (verified
/// live 2026-11-10).
const CLAUDE_CODE_USER_AGENT: &str = "claude-cli/2.1.311 (external, cli)";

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
/// instead, and every displaced declaration is reported. The tools the API
/// runs on its own side follow the client tools in the array on every
/// request.
fn project(
    opts: &RequestOptions,
    auth: Auth,
    caps: Capabilities,
    resolved: &media::ResolvedMap,
    request_organization_id: Option<&str>,
) -> Projection {
    let oauth = auth == Auth::Oauth;
    let (leading, rest) = projection::split_leading_system(&opts.messages);
    // Only emit structured tool protocol for complete call+result pairs.
    // Orphaned tool blocks from cross-provider contexts are downgraded to text.
    let complete = ri::complete_tool_pairs(&opts.messages);
    let unreadable_calls = find_unreadable_server_calls(rest, request_organization_id);
    let moved_calls = find_moved_server_calls(rest, &complete, &unreadable_calls);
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
        if let Some(calls) = moved_calls.before_reply.get(&i) {
            push_moved_server_calls(calls, rest, &mut messages, &mut wire, &mut deviations);
        }
        if msg.role != Role::System {
            let (value, blocks) = convert_message(msg, i, &complete, &moved_calls, &unreadable_calls, request_organization_id, resolved, &opts.model.id, &mut deviations);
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
                let BlockKind::Tools { tools } = &block.kind else { continue };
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
    push_moved_server_calls(&moved_calls.at_end, rest, &mut messages, &mut wire, &mut deviations);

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

    let mut tools: Vec<Value> = head_tools.iter().map(|t| tool_json(t, oauth)).collect();
    tools.extend(server_tools(&declarations, oauth));
    body["tools"] = json!(tools);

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
            if let BlockKind::Tools { tools } = &b.kind {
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

/// The tools Anthropic runs on its own side, as the `tools` array declares
/// them: web search and web fetch. Every catalog model accepts both over
/// OAuth (measured 2026-10-25). `allowed_callers` keeps each call a direct
/// call of the model's: without it, Haiku 4.5 refuses these versions, and
/// the other models run search and fetch from inside code execution, which
/// ri leaves off because every code execution call failed on this account.
/// A server tool whose name a client tool also uses is left out, so the
/// client tool keeps the name.
fn server_tools(declarations: &[ToolDeclaration<'_>], oauth: bool) -> Vec<Value> {
    let tools = [
        json!({ "type": "web_search_20260318", "name": "web_search", "allowed_callers": ["direct"] }),
        json!({ "type": "web_fetch_20260318", "name": "web_fetch", "allowed_callers": ["direct"] }),
    ];
    tools
        .into_iter()
        .filter(|tool| {
            let name = tool["name"].as_str().unwrap_or("");
            let clash = declarations.iter().flat_map(|d| d.tools.iter()).find(|client| {
                let wire_name = if oauth { to_claude_code_name(&client.name) } else { client.name.clone() };
                wire_name.eq_ignore_ascii_case(name)
            });
            if let Some(client) = clash {
                tracing::warn!(
                    "the client tool [{}] has the name of Anthropic's server tool [{}], so ri leaves the server tool out of the request",
                    client.name, name
                );
            }
            clash.is_none()
        })
        .collect()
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
    message_index: usize,
    complete: &HashSet<&str>,
    moved_calls: &MovedServerCalls,
    unreadable_calls: &HashMap<String, Option<String>>,
    request_organization_id: Option<&str>,
    resolved: &media::ResolvedMap,
    target_model: &str,
    deviations: &mut Vec<Deviation>,
) -> (Value, Vec<usize>) {
    let wire_role = projection::wire_role(msg);
    let role = match wire_role {
        Role::Assistant => "assistant",
        // A system message never reaches here: `project` sends the leading
        // run as the system field and every later one through its own path.
        Role::User | Role::System => "user",
    };
    let facets: Vec<Option<AnthropicBlockFacet>> = msg
        .content
        .iter()
        .enumerate()
        .map(|(block_index, block)| projection::read_facet(block, &msg.id, block_index))
        .collect();
    let paired_in_message = paired_server_calls(msg, &facets);
    let paired = |id: &str| paired_in_message.contains(id) || moved_calls.ids_with_result_in_later_reply.contains(id);

    let mut content: Vec<Value> = Vec::new();
    let mut blocks: Vec<usize> = Vec::new();
    for (block_index, block) in msg.content.iter().enumerate() {
        let facet = facets[block_index].as_ref();
        let is_assistant = wire_role == Role::Assistant;
        let unreadable_call = facet
            .and_then(|f| f.id.as_deref().or(f.tool_use_id.as_deref()))
            .and_then(|id| unreadable_calls.get(id));
        let value = match &block.kind {
            // An error block is a note for the operator, never model input.
            BlockKind::Error { .. } => None,
            // A declaration is carried by the request head or by a system
            // message; `project` decided which before this call.
            BlockKind::Tools { .. } => None,
            BlockKind::ToolUse { id, .. } if !complete.contains(id.as_str()) => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ToolCallDemotedToText });
                block.tool_as_text().map(|t| json!({ "type": "text", "text": t }))
            }
            BlockKind::ToolResult { tool_use_id, .. } if !complete.contains(tool_use_id.as_str()) => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ToolResultDemotedToText });
                block.tool_as_text().map(|t| json!({ "type": "text", "text": t }))
            }
            BlockKind::Thinking { thinking } => {
                let unreadable = match check_thinking_is_readable_by_target_model(wire_role, target_model, facet) {
                    Err(reason) => Some((DeviationKind::ThinkingDemotedToText, reason)),
                    Ok(()) => check_thinking_is_readable_by_request_organization(facet, request_organization_id).err().map(|block_organization_id| {
                        let demoted = DeviationKind::ThinkingDemotedToTextForOrganizationMismatch {
                            block_organization_id,
                            request_organization_id: request_organization_id.map(String::from),
                        };
                        (demoted, DropReason::OrganizationMismatch)
                    }),
                };
                match unreadable {
                    None => build_wire_block_for_request(block, facet, None, msg, block_index, deviations),
                    Some((demoted, reason)) => match projection::thinking_as_text(thinking) {
                        Some(t) => {
                            deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: demoted });
                            Some(json!({ "type": "text", "text": t }))
                        }
                        None => {
                            deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason } });
                            None
                        }
                    },
                }
            }
            // Inside an assistant message the API accepts text that is only
            // whitespace, and a cited answer arrives split into such blocks,
            // so only empty text is left out there.
            BlockKind::Text { text } if is_assistant => {
                if text.is_empty() {
                    None
                } else if let Err(block_organization_id) = check_encrypted_fields_are_readable(block, facet, request_organization_id) {
                    deviations.push(Deviation {
                        message: msg.id.clone(),
                        block: Some(block_index),
                        by: Side::Client,
                        kind: DeviationKind::CitationsDroppedForOrganizationMismatch {
                            block_organization_id,
                            request_organization_id: request_organization_id.map(String::from),
                        },
                    });
                    Some(json!({ "type": "text", "text": text }))
                } else {
                    // The API requires each citation's encrypted index, which
                    // only an Anthropic facet holds. Citations another API
                    // wrote, or Anthropic's without their index, stay home.
                    let citations = projection::read_facet::<Citations>(block, &msg.id, block_index).filter(|citations| {
                        (0..citations.0.len()).all(|n| {
                            facet.is_some_and(|f| f.encrypted_fields_by_pointer.contains_key(&format!("/citations/{n}/encrypted_index")))
                        })
                    });
                    build_wire_block_for_request(block, facet, citations.as_ref(), msg, block_index, deviations)
                }
            }
            // The API refuses an image or a document in an assistant message.
            BlockKind::Blob { .. } if is_assistant => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                Some(json!({ "type": "text", "text": block.as_text_or_placeholder() }))
            }
            BlockKind::ServerCall { name, input, output, is_error } if unreadable_call.is_some() => {
                deviations.push(Deviation {
                    message: msg.id.clone(),
                    block: Some(block_index),
                    by: Side::Client,
                    kind: DeviationKind::ServerCallDemotedToTextForOrganizationMismatch {
                        block_organization_id: unreadable_call.cloned().flatten(),
                        request_organization_id: request_organization_id.map(String::from),
                    },
                });
                Some(json!({ "type": "text", "text": projection::server_call_as_text(name, input.as_ref(), output.as_ref(), *is_error) }))
            }
            BlockKind::ServerCall { .. } if moved_calls.positions.contains(&(message_index, block_index)) => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ServerCallMovedToLaterReply });
                None
            }
            BlockKind::ServerCall { .. }
                if is_assistant
                    && facet
                        .and_then(|f| f.id.as_deref().or(f.tool_use_id.as_deref()))
                        .is_some_and(|id| paired(id)) =>
            {
                build_wire_block_for_request(block, facet, None, msg, block_index, deviations)
            }
            // A call without its result: the API stopped for a client call,
            // or at the continuation cap, or the stream broke. Without the
            // last line the model would read the call as one that found
            // nothing.
            BlockKind::ServerCall { name, input, output: None, is_error: false }
                if facet.and_then(|f| f.id.as_deref()).is_some_and(|id| !paired(id)) =>
            {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ServerCallDemotedToText });
                let call = projection::server_call_as_text(name, input.as_ref(), None, false);
                Some(json!({ "type": "text", "text": format!("{call}\n[no result: Anthropic stopped before it returned a result for this call, so the call may not have run]") }))
            }
            // An unparsed block goes only to the organization that produced it.
            BlockKind::UnparsedBlock { .. }
                if is_assistant && facet.is_some() && check_encrypted_fields_are_readable(block, facet, request_organization_id).is_ok() =>
            {
                build_wire_block_for_request(block, facet, None, msg, block_index, deviations)
            }
            _ => convert_content(block, facet, resolved, msg, block_index, deviations),
        };
        if let Some(v) = value {
            content.push(v);
            blocks.push(block_index);
        }
    }

    (json!({ "role": role, "content": content }), blocks)
}

/// The Anthropic server calls that go with a later reply rather than with
/// the message that holds them.
///
/// When a reply calls a client tool beside a server tool, the API stops for
/// the client call before it runs the server call, and it runs the server
/// call at the start of the next reply. Such a call therefore goes as its
/// own assistant message right before the reply that holds its result, which
/// is the request that reply was written under. While no reply holds the
/// result, the call goes as that message at the end of the request, so the
/// API runs it now. That is right only while this request asks for the
/// reply the call belongs to: the call's message holds a client call with its
/// result, and no assistant message follows it. A model's reply and another
/// assistant message, such as a voice's note, look alike, so after either
/// the call goes as text.
struct MovedServerCalls {
    /// The (message, block) position of every call that goes elsewhere.
    positions: HashSet<(usize, usize)>,
    /// The calls that go right before the reply at a message index.
    before_reply: HashMap<usize, Vec<(usize, usize)>>,
    /// The calls that go at the end of the request.
    at_end: Vec<(usize, usize)>,
    /// The ids of the results whose call goes right before their reply.
    ids_with_result_in_later_reply: HashSet<String>,
}

/// The Anthropic server calls whose result holds encrypted fields the
/// request's organization cannot read, by call id, each with the
/// organization its result records. Such a call and its result go as text
/// wherever they stand, since the API refuses the result and a call without
/// it.
fn find_unreadable_server_calls(messages: &[Message], request_organization_id: Option<&str>) -> HashMap<String, Option<String>> {
    let mut unreadable = HashMap::new();
    for msg in messages {
        for (block_index, block) in msg.content.iter().enumerate() {
            let Some(ServerCallPart::Result(id)) = find_server_call_part(block) else { continue };
            let facet = projection::read_facet::<AnthropicBlockFacet>(block, &msg.id, block_index);
            if let Err(block_organization_id) = check_encrypted_fields_are_readable(block, facet.as_ref(), request_organization_id) {
                unreadable.insert(id, block_organization_id);
            }
        }
    }
    unreadable
}

fn find_moved_server_calls(
    messages: &[Message],
    complete: &HashSet<&str>,
    unreadable_calls: &HashMap<String, Option<String>>,
) -> MovedServerCalls {
    let mut first_result_message: HashMap<String, usize> = HashMap::new();
    for (j, msg) in messages.iter().enumerate().filter(|(_, m)| projection::wire_role(m) == Role::Assistant) {
        for block in &msg.content {
            if let Some(ServerCallPart::Result(id)) = find_server_call_part(block) {
                first_result_message.entry(id).or_insert(j);
            }
        }
    }

    let mut moved_calls = MovedServerCalls { positions: HashSet::new(), before_reply: HashMap::new(), at_end: Vec::new(), ids_with_result_in_later_reply: HashSet::new() };
    for (i, msg) in messages.iter().enumerate().filter(|(_, m)| projection::wire_role(m) == Role::Assistant) {
        let asks_for_next_reply = msg.content.iter().any(|b| matches!(&b.kind, BlockKind::ToolUse { id, .. } if complete.contains(id.as_str())))
            && messages[i + 1..].iter().all(|m| projection::wire_role(m) != Role::Assistant);
        for (b, block) in msg.content.iter().enumerate() {
            let Some(ServerCallPart::Call(id)) = find_server_call_part(block) else { continue };
            if unreadable_calls.contains_key(&id) {
                continue;
            }
            match first_result_message.get(&id) {
                Some(&j) if j > i => {
                    moved_calls.positions.insert((i, b));
                    moved_calls.before_reply.entry(j).or_default().push((i, b));
                    moved_calls.ids_with_result_in_later_reply.insert(id);
                }
                None if asks_for_next_reply => {
                    moved_calls.positions.insert((i, b));
                    moved_calls.at_end.push((i, b));
                }
                _ => {}
            }
        }
    }
    moved_calls
}

/// One half of an Anthropic server call, by the id that pairs the halves,
/// when the block is in a shape `build_wire_block` rebuilds.
enum ServerCallPart {
    Call(String),
    Result(String),
}

fn find_server_call_part(block: &ContentBlock) -> Option<ServerCallPart> {
    let BlockKind::ServerCall { input, output, .. } = &block.kind else { return None };
    let facet = block.facet::<AnthropicBlockFacet>()?.ok()?;
    match (input, output, facet.id, facet.tool_use_id) {
        (Some(_), None, Some(id), None) => Some(ServerCallPart::Call(id)),
        (None, Some(_), None, Some(id)) => Some(ServerCallPart::Result(id)),
        _ => None,
    }
}

/// Send server calls that go with a later reply, one assistant message per
/// message they came from. The API combines consecutive assistant messages
/// into one turn.
fn push_moved_server_calls(
    calls: &[(usize, usize)],
    messages: &[Message],
    request_messages: &mut Vec<Value>,
    wire: &mut Vec<WireMessage>,
    deviations: &mut Vec<Deviation>,
) {
    for group in calls.chunk_by(|a, b| a.0 == b.0) {
        let msg = &messages[group[0].0];
        let mut content = Vec::new();
        let mut blocks = Vec::new();
        for &(_, b) in group {
            let block = &msg.content[b];
            let facet = projection::read_facet::<AnthropicBlockFacet>(block, &msg.id, b);
            if let Some(wire_block) = build_wire_block_for_request(block, facet.as_ref(), None, msg, b, deviations) {
                content.push(wire_block);
                blocks.push(b);
            }
        }
        if !content.is_empty() {
            request_messages.push(json!({ "role": "assistant", "content": content }));
            wire.push(WireMessage { source: msg.id.clone(), blocks });
        }
    }
}

/// The ids of the Anthropic server calls in a message whose call and result
/// are both in it, each in a shape `build_wire_block` rebuilds. The API
/// refuses a call without its result: a turn paused at the continuation cap,
/// or a stream that broke, leaves one behind, and its pair goes as text. A
/// call the API ran in a later reply goes with that reply; see
/// `MovedServerCalls`.
fn paired_server_calls<'a>(msg: &Message, facets: &'a [Option<AnthropicBlockFacet>]) -> HashSet<&'a str> {
    let mut calls = HashSet::new();
    let mut results = HashSet::new();
    for (block, facet) in msg.content.iter().zip(facets) {
        let (BlockKind::ServerCall { input, output, .. }, Some(facet)) = (&block.kind, facet) else { continue };
        match (input, output, facet.id.as_deref(), facet.tool_use_id.as_deref()) {
            (Some(_), None, Some(id), None) => {
                calls.insert(id);
            }
            (None, Some(_), None, Some(id)) => {
                results.insert(id);
            }
            _ => {}
        }
    }
    calls.intersection(&results).copied().collect()
}

/// Whether the target model can read a thinking block as the Anthropic block
/// it was, and the reason when it cannot. It can when its message goes
/// to the API as an assistant message and its Anthropic facet holds a
/// non-empty signature or redacted data from a Claude model the target
/// reads. A block from another provider, a block without a facet, and any
/// thinking in a message that goes as a user message go as text. The
/// request's organization is checked apart from this.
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
fn check_thinking_is_readable_by_target_model(role: Role, target_model: &str, facet: Option<&AnthropicBlockFacet>) -> Result<(), DropReason> {
    if role != Role::Assistant {
        return Err(DropReason::TokenAbsent);
    }
    let holds_data = |value: &Option<String>| value.as_deref().is_some_and(|v| !v.is_empty());
    let Some(facet) = facet.filter(|f| holds_data(&f.signature) || holds_data(&f.redacted_thinking_data)) else {
        return Err(DropReason::TokenAbsent);
    };
    if !reads_thinking_from(target_model, &facet.model) {
        return Err(DropReason::ProducerNotRead);
    }
    Ok(())
}

/// Whether a thinking block's producer lets the request's organization read
/// it, and the organization the block records when it does not. A producer
/// that binds its thinking to an organization is read only there; the API
/// drops such a block from any other account.
fn check_thinking_is_readable_by_request_organization(facet: Option<&AnthropicBlockFacet>, request_organization_id: Option<&str>) -> Result<(), Option<String>> {
    let Some(facet) = facet.filter(|f| ClaudeModel::parse(&f.model).is_some_and(|m| m.binds_thinking_to_organization())) else {
        return Ok(());
    };
    check_block_organization_matches_request(facet, request_organization_id)
}

/// Whether the encrypted fields of a block can go to a request that
/// authenticates as `request_organization_id`, and the organization the
/// block records when they cannot. Only the organization that produced an
/// encrypted field reads it back, so the block's facet must record that
/// organization and it must be the request's. An unparsed block may hold
/// encrypted fields, because ri cannot see what it holds. Any other block
/// without encrypted fields goes anywhere.
fn check_encrypted_fields_are_readable(
    block: &ContentBlock,
    facet: Option<&AnthropicBlockFacet>,
    request_organization_id: Option<&str>,
) -> Result<(), Option<String>> {
    let may_hold_encrypted_fields = |f: &&AnthropicBlockFacet| {
        !f.encrypted_fields_by_pointer.is_empty() || matches!(block.kind, BlockKind::UnparsedBlock { .. })
    };
    let Some(facet) = facet.filter(may_hold_encrypted_fields) else {
        return Ok(());
    };
    check_block_organization_matches_request(facet, request_organization_id)
}

/// Whether the block's facet records the request's organization, and the
/// organization it records when it does not. A block or a request without a
/// recorded organization matches nothing.
fn check_block_organization_matches_request(facet: &AnthropicBlockFacet, request_organization_id: Option<&str>) -> Result<(), Option<String>> {
    match (facet.organization_id.as_deref(), request_organization_id) {
        (Some(block), Some(request)) if block == request => Ok(()),
        _ => Err(facet.organization_id.clone()),
    }
}

/// The block as the Anthropic content block it was. A block whose facet
/// records a rebuild difference is reported, because the form sent is ri's
/// rebuild and not what the API sent.
fn build_wire_block_for_request(
    block: &ContentBlock,
    facet: Option<&AnthropicBlockFacet>,
    citations: Option<&Citations>,
    msg: &Message,
    block_index: usize,
    deviations: &mut Vec<Deviation>,
) -> Option<Value> {
    let value = build_wire_block(&block.kind, facet, citations)?;
    if facet.is_some_and(|f| f.rebuild_difference.is_some()) {
        deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlockChangedByRebuild });
    }
    Some(value)
}

/// The Anthropic wire form of a block that does not go as the content block
/// it was, or `None` when Claude has nothing to receive: a block of a user
/// message, a block nested in a tool result, or a block of another API.
/// Claude rejects a user text block without non-whitespace content, so a
/// blank one is left out. Tool blocks arrive here only once
/// `convert_message` has settled their protocol form.
fn convert_content(
    block: &ContentBlock,
    facet: Option<&AnthropicBlockFacet>,
    resolved: &media::ResolvedMap,
    msg: &Message,
    block_index: usize,
    deviations: &mut Vec<Deviation>,
) -> Option<Value> {
    let value = match &block.kind {
        BlockKind::Text { text } => {
            if text.trim().is_empty() {
                return None;
            }
            json!({ "type": "text", "text": text })
        }
        BlockKind::Thinking { thinking } => {
            // A thinking block nested inside a tool result: text is all it
            // can be there.
            deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ThinkingDemotedToText });
            json!({ "type": "text", "text": projection::thinking_as_text(thinking)? })
        }
        BlockKind::Blob { hash, .. } => match resolved.get(hash) {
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
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                json!({ "type": "text", "text": t })
            }
            // FileUri is not an Anthropic concept; surface as text. A missing
            // entry degrades to descriptive text -- never a drop.
            Some(media::Resolved::FileUri { .. }) | None => {
                deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::BlobReplacedWithPlaceholder });
                json!({ "type": "text", "text": block.as_text_or_placeholder() })
            }
        },
        BlockKind::ToolUse { .. } => return build_wire_block_for_request(block, facet, None, msg, block_index, deviations),
        BlockKind::ToolResult { tool_use_id, content, is_error, .. } => {
            let content_json: Vec<Value> = content
                .iter()
                .filter_map(|inner| convert_content(inner, None, resolved, msg, block_index, deviations))
                .collect();
            json!({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": content_json,
                "is_error": is_error,
            })
        }
        BlockKind::ServerCall { name, input, output, is_error } => {
            deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::ServerCallDemotedToText });
            json!({ "type": "text", "text": projection::server_call_as_text(name, input.as_ref(), output.as_ref(), *is_error) })
        }
        BlockKind::UnparsedBlock { .. } => {
            deviations.push(Deviation { message: msg.id.clone(), block: Some(block_index), by: Side::Client, kind: DeviationKind::UnparsedBlockDropped });
            return None;
        }
        BlockKind::Error { .. } | BlockKind::Tools { .. } => return None,
    };
    Some(value)
}

/// What an Anthropic content block holds beyond ri's canonical kind: the
/// fields the API needs back on a later turn, and the model that wrote the
/// block. Every thinking, server, and unparsed block carries one. A text or
/// tool-use block carries one only when it has encrypted citation data or
/// its rebuild differed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct AnthropicBlockFacet {
    /// The model that served the reply, as `message_start` names it.
    model: String,
    /// The organization that served the reply, as the response's
    /// `anthropic-organization-id` header names it. Only that organization
    /// reads the block's encrypted fields back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    organization_id: Option<String>,
    /// The `signature` of a `thinking` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    signature: Option<String>,
    /// The `data` of a `redacted_thinking` block. A thinking block that
    /// holds it goes back as `redacted_thinking`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    redacted_thinking_data: Option<String>,
    /// The `id` of a `server_tool_use` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    /// The `tool_use_id` of a server tool's result block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_use_id: Option<String>,
    /// Every string field named `encrypted_*` in the block, by its JSON
    /// Pointer into the content block: the encrypted page of a search
    /// result, a citation's `encrypted_index`. Only Anthropic reads them, so
    /// they stay out of the canonical content and go back at their place.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    encrypted_fields_by_pointer: BTreeMap<String, String>,
    /// How ri's rebuild of the block differed from what the API sent, one
    /// difference per line. Each request that sends the rebuild reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rebuild_difference: Option<String>,
}

impl Facet for AnthropicBlockFacet {
    const KEY: &'static str = "anthropic-messages";
}

impl AnthropicBlockFacet {
    fn new(model: &str, organization_id: Option<&str>) -> Self {
        Self {
            model: model.to_string(),
            organization_id: organization_id.map(String::from),
            signature: None,
            redacted_thinking_data: None,
            id: None,
            tool_use_id: None,
            encrypted_fields_by_pointer: BTreeMap::new(),
            rebuild_difference: None,
        }
    }
}

/// Read one finished Anthropic content block into ri's kind, the Anthropic
/// facet, and the citations of a text block. A `server_tool_use` block and
/// each `*_tool_result` block become a server call; a block of a type ri does
/// not read is kept whole as an unparsed block.
fn parse_wire_block(wire_block: &Value, served_model: &str, organization_id: Option<&str>) -> (BlockKind, Option<AnthropicBlockFacet>, Option<Citations>) {
    let field = |name: &str| wire_block[name].as_str().unwrap_or("").to_string();
    let mut facet = AnthropicBlockFacet::new(served_model, organization_id);
    match wire_block["type"].as_str().unwrap_or("") {
        "text" => {
            let citations = parse_citations(wire_block, &mut facet);
            let facet = (!facet.encrypted_fields_by_pointer.is_empty()).then_some(facet);
            (BlockKind::Text { text: field("text") }, facet, citations)
        }
        "thinking" => {
            facet.signature = Some(field("signature")).filter(|s| !s.is_empty());
            (BlockKind::Thinking { thinking: field("thinking") }, Some(facet), None)
        }
        "redacted_thinking" => {
            facet.redacted_thinking_data = Some(field("data")).filter(|d| !d.is_empty());
            (BlockKind::Thinking { thinking: String::new() }, Some(facet), None)
        }
        "tool_use" => (
            BlockKind::ToolUse { id: field("id"), name: field("name"), input: wire_block["input"].clone() },
            None,
            None,
        ),
        "server_tool_use" => {
            facet.id = Some(field("id"));
            let kind = BlockKind::ServerCall { name: field("name"), input: Some(wire_block["input"].clone()), output: None, is_error: false };
            (kind, Some(facet), None)
        }
        result_type if result_type.ends_with("_tool_result") && result_type != "tool_result" => {
            let mut output = wire_block["content"].clone();
            take_encrypted_fields(&mut output, "/content", &mut facet.encrypted_fields_by_pointer);
            let is_error = output["type"].as_str().is_some_and(|t| t.ends_with("_error"));
            facet.tool_use_id = Some(field("tool_use_id"));
            let name = result_type.trim_end_matches("_tool_result").to_string();
            (BlockKind::ServerCall { name, input: None, output: Some(output), is_error }, Some(facet), None)
        }
        _ => (BlockKind::UnparsedBlock { original_json: wire_block.clone() }, Some(facet), None),
    }
}

/// The web citations of a text block, with each `encrypted_index` moved to
/// the facet. A citation of any other type is not read; the rebuild check
/// reports its loss.
fn parse_citations(wire_block: &Value, facet: &mut AnthropicBlockFacet) -> Option<Citations> {
    let mut citations = Vec::new();
    for citation in wire_block["citations"].as_array()?.iter().filter(|c| c["type"] == "web_search_result_location") {
        if let Some(index) = citation["encrypted_index"].as_str() {
            let pointer = format!("/citations/{}/encrypted_index", citations.len());
            facet.encrypted_fields_by_pointer.insert(pointer, index.to_string());
        }
        citations.push(Citation {
            cited_text: citation["cited_text"].as_str().unwrap_or("").to_string(),
            url: citation["url"].as_str().unwrap_or("").to_string(),
            title: citation["title"].as_str().map(String::from),
        });
    }
    (!citations.is_empty()).then_some(Citations(citations))
}

/// The Anthropic content block for a block of a kind the API sends, built
/// from the kind, the Anthropic facet, and the citations, or `None` when the
/// API has no form for it: a kind the API never sends, a thinking block
/// without a signature or redacted data, or a server call without its id.
/// Projection sends this form, and the rebuild check compares it with what
/// the API sent, so the two cannot drift apart.
fn build_wire_block(kind: &BlockKind, facet: Option<&AnthropicBlockFacet>, citations: Option<&Citations>) -> Option<Value> {
    let mut wire_block = match kind {
        BlockKind::Text { text } => {
            let mut wire_block = json!({ "type": "text", "text": text });
            if let Some(Citations(list)) = citations.filter(|c| !c.0.is_empty()) {
                let list: Vec<Value> = list
                    .iter()
                    .map(|c| {
                        json!({ "type": "web_search_result_location", "cited_text": c.cited_text, "url": c.url, "title": c.title })
                    })
                    .collect();
                wire_block["citations"] = json!(list);
            }
            wire_block
        }
        BlockKind::Thinking { thinking } => {
            let facet = facet?;
            match (facet.redacted_thinking_data.as_deref(), facet.signature.as_deref()) {
                (Some(data), _) if !data.is_empty() => json!({ "type": "redacted_thinking", "data": data }),
                (_, Some(signature)) if !signature.is_empty() => {
                    json!({ "type": "thinking", "thinking": thinking, "signature": signature })
                }
                _ => return None,
            }
        }
        BlockKind::ToolUse { id, name, input } => json!({ "type": "tool_use", "id": id, "name": name, "input": input }),
        BlockKind::ServerCall { name, input, output, .. } => {
            let facet = facet?;
            match (input, output, facet.id.as_deref(), facet.tool_use_id.as_deref()) {
                (Some(input), None, Some(id), _) => json!({ "type": "server_tool_use", "id": id, "name": name, "input": input }),
                (None, Some(output), _, Some(tool_use_id)) => {
                    json!({ "type": format!("{name}_tool_result"), "tool_use_id": tool_use_id, "content": output })
                }
                _ => return None,
            }
        }
        BlockKind::UnparsedBlock { original_json } => original_json.clone(),
        BlockKind::Tools { .. } | BlockKind::Blob { .. } | BlockKind::ToolResult { .. } | BlockKind::Error { .. } => return None,
    };
    if let Some(facet) = facet {
        restore_encrypted_fields(&mut wire_block, &facet.encrypted_fields_by_pointer);
    }
    Some(wire_block)
}

/// Move every string field named `encrypted_*` out of `value` into `taken`,
/// keyed by its JSON Pointer. `pointer` is the pointer of `value` itself.
fn take_encrypted_fields(value: &mut Value, pointer: &str, taken: &mut BTreeMap<String, String>) {
    match value {
        Value::Object(fields) => {
            let keys: Vec<String> = fields.keys().cloned().collect();
            for key in keys {
                let child = format!("{pointer}/{}", key.replace('~', "~0").replace('/', "~1"));
                if key.starts_with("encrypted_") && fields[&key].is_string() {
                    if let Some(Value::String(s)) = fields.remove(&key) {
                        taken.insert(child, s);
                    }
                } else if let Some(v) = fields.get_mut(&key) {
                    take_encrypted_fields(v, &child, taken);
                }
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                take_encrypted_fields(item, &format!("{pointer}/{i}"), taken);
            }
        }
        _ => {}
    }
}

/// Put each field `take_encrypted_fields` moved out back at its pointer. A
/// pointer whose parent object is gone is logged and skipped.
fn restore_encrypted_fields(wire_block: &mut Value, fields: &BTreeMap<String, String>) {
    for (pointer, value) in fields {
        let Some((parent, key)) = pointer.rsplit_once('/') else { continue };
        let key = key.replace("~1", "/").replace("~0", "~");
        match wire_block.pointer_mut(parent).and_then(Value::as_object_mut) {
            Some(object) => {
                object.insert(key, Value::String(value.clone()));
            }
            None => tracing::warn!(
                "ri could not put the encrypted Anthropic field [{}] back into its block, because the block has no object at [{}]",
                pointer, parent
            ),
        }
    }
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

/// How many times ri continues one paused turn before it ends the reply
/// paused.
const MAX_CONTINUATIONS: usize = 10;

/// How many times ri retries a continuation request the API refused with a
/// transient error.
const MAX_CONTINUATION_SEND_RETRIES: u64 = 3;

type ResponseBytes = Pin<Box<dyn futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send>>;

/// The parts of the first request that every continuation of a paused
/// turn reuses.
struct FirstRequest {
    api_key: String,
    auth: Auth,
    betas: String,
    body: Value,
}

/// The events of one turn, continued while the API pauses it.
///
/// Anthropic pauses a long run of server tool calls with the stop reason
/// `pause_turn`. The next request is the first request again with every
/// content block of the turn so far as a trailing assistant message, and the
/// reply goes on where it stopped: it opens with the result of the call the
/// pause left pending (verified live 2026-10-25). The caller sees one reply:
/// the blocks of every request in order, one usage record, and the last stop
/// reason. A failure after the first request ends the reply with an error
/// note and the stop reason `pause_turn`, so the earlier requests' work is
/// kept. A failure in the first request is returned as the error it is, as
/// for any turn.
fn stream_continuing_paused_turns(
    first_response: ResponseBytes,
    mut state: AnthropicState,
    first_request: FirstRequest,
) -> impl futures::Stream<Item = Result<StreamEvent, ApiError>> + Send {
    async_stream::stream! {
        let mut response = first_response;
        let mut continuations = 0;
        'requests: loop {
            let events = sse::parse_sse_events(response);
            tokio::pin!(events);
            while let Some(sse) = events.next().await {
                let interpreted = match sse {
                    Ok(sse) => state.interpret(&sse),
                    Err(e) => vec![Err(e)],
                };
                for item in interpreted {
                    match item {
                        Ok(event) => yield Ok(event),
                        Err(e) if continuations == 0 => {
                            yield Err(e);
                            return;
                        }
                        Err(e) => {
                            tracing::warn!("Anthropic failed while ri continued a paused turn, so the reply stops early: {}", e.display_chain());
                            yield Ok(StreamEvent::Error(format!(
                                "Anthropic failed while continuing this paused turn, so the reply stops early: {}",
                                e.display_chain()
                            )));
                            state.stop_reason = Some(StopReason::PauseTurn);
                            break 'requests;
                        }
                    }
                }
            }
            if continuations > 0 && state.requests_finished < state.requests_sent {
                tracing::warn!("the stream ended before Anthropic finished a continuation of a paused turn, so the reply stops early");
                yield Ok(StreamEvent::Error(
                    "The stream ended before Anthropic finished continuing this paused turn, so the reply stops early".into(),
                ));
                state.stop_reason = Some(StopReason::PauseTurn);
                break;
            }
            if !state.is_paused() {
                break;
            }
            if continuations == MAX_CONTINUATIONS {
                tracing::warn!(
                    "Anthropic paused the turn again after ri continued it {} times, so ri stops and the reply ends paused",
                    MAX_CONTINUATIONS
                );
                break;
            }
            continuations += 1;
            tracing::info!(
                "Anthropic paused the turn, so ri continues it (continuation {} of at most {})",
                continuations, MAX_CONTINUATIONS
            );
            let body = state.begin_continuation(&first_request.body);
            match send_continuation(&first_request, &body).await {
                Ok(bytes) => response = bytes,
                Err(e) => {
                    tracing::warn!("Anthropic refused to continue a paused turn, so the reply stops early: {}", e.display_chain());
                    yield Ok(StreamEvent::Error(format!(
                        "Anthropic refused to continue this paused turn, so the reply stops early: {}",
                        e.display_chain()
                    )));
                    state.stop_reason = Some(StopReason::PauseTurn);
                    break;
                }
            }
        }
        for item in state.finish() {
            yield item;
        }
    }
}

/// Send one continuation request, riding out a transient refusal with the
/// API's retry delay, or a growing delay when it names none.
async fn send_continuation(first_request: &FirstRequest, body: &Value) -> Result<ResponseBytes, ApiError> {
    let mut retries = 0;
    loop {
        let request = build_request(&first_request.api_key, first_request.auth, &first_request.betas, body);
        match sse::send(request, classify_error).await {
            Ok((_, bytes)) => return Ok(Box::pin(bytes)),
            Err(ApiError::Retryable { retry_after_ms, source }) if retries < MAX_CONTINUATION_SEND_RETRIES => {
                retries += 1;
                let delay = Duration::from_millis(retry_after_ms.max(2_000 * retries).min(60_000));
                tracing::warn!(
                    "Anthropic refused a continuation of a paused turn for now, so ri waits [{:?}] and tries again (retry {} of {}): {}",
                    delay, retries, MAX_CONTINUATION_SEND_RETRIES, source
                );
                tokio::time::sleep(delay).await;
            }
            Err(e) => return Err(e),
        }
    }
}

struct AnthropicState {
    /// Each content block the API is still sending, by its index.
    partial_wire_blocks: HashMap<usize, PartialWireBlock>,
    /// Every content block the API finished in this turn, as it sent it,
    /// for the next request of a paused turn.
    finished_wire_blocks: Vec<Value>,
    /// The model serving the reply: the requested model until
    /// `message_start` names the one that serves it.
    served_model: String,
    /// The organization serving the reply, as the first response's
    /// `anthropic-organization-id` header names it.
    organization_id: Option<String>,
    /// The usage of the latest request.
    usage: Usage,
    raw_usage: serde_json::Map<String, Value>,
    /// The output tokens of the turn's earlier requests.
    earlier_output_tokens: u64,
    /// The stop reason of the latest request that named one.
    stop_reason: Option<StopReason>,
    /// How many requests of the turn ri has sent, and how many of them the
    /// API finished with `message_stop`.
    requests_sent: usize,
    requests_finished: usize,
    is_oauth: bool,
    /// The tools in force, for mapping a Claude Code tool name back to ri's.
    declared_tools: Vec<ToolSchema>,
    /// Wire position back to context position, for the API's transformation
    /// report on the first request.
    wire: Vec<WireMessage>,
}

/// A content block the API is still sending: the `content_block` from its
/// start event with the text, thinking, signature, and citation deltas
/// applied, the input as the JSON text streamed so far, and the type of each
/// delta ri did not apply.
struct PartialWireBlock {
    wire_block: Value,
    input_json: String,
    unread_delta_types: Vec<String>,
}

impl AnthropicState {
    fn new(requested_model: &str, organization_id: Option<String>, is_oauth: bool, declared_tools: Vec<ToolSchema>, wire: Vec<WireMessage>) -> Self {
        Self {
            partial_wire_blocks: HashMap::new(),
            finished_wire_blocks: Vec::new(),
            served_model: requested_model.to_string(),
            organization_id,
            usage: Usage::default(),
            raw_usage: serde_json::Map::new(),
            earlier_output_tokens: 0,
            stop_reason: None,
            requests_sent: 1,
            requests_finished: 0,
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

    /// Whether the latest request finished with the API pausing the turn.
    fn is_paused(&self) -> bool {
        self.requests_finished == self.requests_sent && self.stop_reason == Some(StopReason::PauseTurn)
    }

    /// Ready the state for the next request of a paused turn, and return
    /// that request's body: the first request's body with every content block
    /// of the turn so far as a trailing assistant message.
    fn begin_continuation(&mut self, first_body: &Value) -> Value {
        self.earlier_output_tokens += self.usage.output_tokens;
        self.usage.output_tokens = 0;
        self.requests_sent += 1;
        self.partial_wire_blocks.clear();
        self.stop_reason = None;
        let mut body = first_body.clone();
        if let Some(messages) = body["messages"].as_array_mut() {
            messages.push(json!({ "role": "assistant", "content": self.finished_wire_blocks }));
        }
        body
    }

    /// Turn a content block the API has closed into ri's block, and check
    /// that the block rebuilds into what the API sent. A difference, or a
    /// delta ri did not apply, is logged and recorded in the facet. A client
    /// call whose input is not complete JSON becomes an error block, so no
    /// harness runs it.
    fn finish_wire_block(&mut self, partial_wire_block: PartialWireBlock) -> ContentBlock {
        let PartialWireBlock { mut wire_block, input_json, unread_delta_types } = partial_wire_block;
        let mut can_go_back = true;
        if !input_json.is_empty() {
            let input = match serde_json::from_str::<Value>(&input_json) {
                Ok(input) => input,
                Err(e) if wire_block["type"] == "tool_use" => {
                    let name = self.remap_tool_name(wire_block["name"].as_str().unwrap_or("").to_string());
                    tracing::warn!(
                        "Anthropic closed the call to [{}] while its input was not complete JSON, \
                         so ri keeps the call as an error and does not run it: {}",
                        name, e
                    );
                    let id = wire_block["id"].as_str().unwrap_or("");
                    return ContentBlock::error_for_unfinished_tool_call(id, name, input_json);
                }
                Err(e) => {
                    tracing::warn!(
                        "Anthropic closed a [{}] block while its input was not complete JSON, so ri keeps the input as text \
                         and leaves the block out of any continuation request: {}",
                        wire_block["type"].as_str().unwrap_or(""), e
                    );
                    can_go_back = false;
                    Value::String(input_json)
                }
            };
            if let Some(fields) = wire_block.as_object_mut() {
                fields.insert("input".into(), input);
            }
        }
        if can_go_back {
            self.finished_wire_blocks.push(wire_block.clone());
        }
        self.normalize_wire_block(&mut wire_block);
        let wire_type = wire_block["type"].as_str().unwrap_or("").to_string();
        let (kind, mut facet, citations) = parse_wire_block(&wire_block, &self.served_model, self.organization_id.as_deref());
        if matches!(kind, BlockKind::UnparsedBlock { .. }) {
            tracing::warn!(
                "Anthropic sent a content block of unknown type [{}], which ri keeps whole, and only Anthropic reads it back",
                wire_type
            );
        }
        let rebuilt_wire_block = build_wire_block(&kind, facet.as_ref(), citations.as_ref()).unwrap_or(Value::Null);
        let mut differences: Vec<String> = unread_delta_types
            .iter()
            .map(|t| format!("a [{t}] delta is missing from ri's form, because ri does not read that type"))
            .collect();
        differences.extend(find_json_difference(&wire_block, &rebuilt_wire_block));
        if !differences.is_empty() {
            let difference = differences.join("\n");
            tracing::warn!(
                "Anthropic sent a [{}] block that ri does not rebuild exactly, so later requests send ri's form. \
                 Each line compares what Anthropic sent (expected) with ri's form (found):\n{}",
                wire_type, difference
            );
            facet.get_or_insert_with(|| AnthropicBlockFacet::new(&self.served_model, self.organization_id.as_deref())).rebuild_difference = Some(difference);
        }
        let mut block = ContentBlock::from(kind);
        if let Some(facet) = facet {
            if let Err(e) = block.set_facet(&facet) {
                tracing::error!("ri could not store the Anthropic facet of a [{}] block: {}", wire_type, e);
            }
        }
        if let Some(citations) = citations {
            if let Err(e) = block.set_facet(&citations) {
                tracing::error!("ri could not store the citations of a [{}] block: {}", wire_type, e);
            }
        }
        block
    }

    /// Bring a block the API sent to the form ri rebuilds, where the two
    /// differ only in how they write the same thing: a direct `caller` is the
    /// default, a null field of a citation is no field, an empty or null
    /// `citations` list is no list, and a tool's name is ri's name rather
    /// than the Claude Code name sent over OAuth.
    fn normalize_wire_block(&self, wire_block: &mut Value) {
        let Some(fields) = wire_block.as_object_mut() else { return };
        if let Some(Value::Array(citations)) = fields.get_mut("citations") {
            for citation in citations.iter_mut().filter_map(Value::as_object_mut) {
                citation.retain(|key, value| key == "title" || !value.is_null());
                citation.entry("title").or_insert(Value::Null);
            }
        }
        if fields.get("citations").is_some_and(|c| c.is_null() || c.as_array().is_some_and(|a| a.is_empty())) {
            fields.remove("citations");
        }
        if fields.get("caller") == Some(&json!({ "type": "direct" })) {
            fields.remove("caller");
        }
        if fields.get("type").and_then(Value::as_str) == Some("tool_use") {
            if let Some(name) = fields.get("name").and_then(Value::as_str) {
                let name = self.remap_tool_name(name.to_string());
                fields.insert("name".into(), Value::String(name));
            }
        }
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
                        "organization_binding_mismatch" => DropReason::OrganizationMismatch,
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

/// Append streamed text to a string field of an open block. A field the
/// start event did not carry starts empty.
fn append_text_to_field(wire_block: &mut Value, field: &str, text: &str) {
    let Some(fields) = wire_block.as_object_mut() else { return };
    if let Value::String(s) = fields.entry(field).or_insert_with(|| Value::String(String::new())) {
        s.push_str(text);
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
                let index = parsed["index"].as_u64().unwrap_or(0) as usize;
                let wire_block = parsed["content_block"].clone();
                // A server block or a block of a type ri does not read
                // arrives whole, at its stop event.
                match wire_block["type"].as_str().unwrap_or("") {
                    "text" => out.push(Ok(StreamEvent::TextStart)),
                    "thinking" | "redacted_thinking" => out.push(Ok(StreamEvent::ThinkingStart)),
                    "tool_use" => {
                        let id = wire_block["id"].as_str().unwrap_or("").to_string();
                        let name = self.remap_tool_name(wire_block["name"].as_str().unwrap_or("").to_string());
                        out.push(Ok(StreamEvent::ToolCallStart { id, name }));
                    }
                    _ => {}
                }
                self.partial_wire_blocks.insert(index, PartialWireBlock { wire_block, input_json: String::new(), unread_delta_types: Vec::new() });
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
                let delta = &parsed["delta"];
                let Some(partial) = self.partial_wire_blocks.get_mut(&index) else {
                    tracing::warn!("Anthropic sent a delta for block [{}], which is not open, so ri leaves it out", index);
                    return out;
                };
                match delta["type"].as_str().unwrap_or("") {
                    "text_delta" => {
                        let text = delta["text"].as_str().unwrap_or("");
                        append_text_to_field(&mut partial.wire_block, "text", text);
                        if partial.wire_block["type"] == "text" {
                            out.push(Ok(StreamEvent::TextDelta(text.to_string())));
                        }
                    }
                    "thinking_delta" => {
                        let thinking = delta["thinking"].as_str().unwrap_or("");
                        append_text_to_field(&mut partial.wire_block, "thinking", thinking);
                        if partial.wire_block["type"] == "thinking" {
                            out.push(Ok(StreamEvent::ThinkingDelta(thinking.to_string())));
                        }
                    }
                    "input_json_delta" => {
                        let fragment = delta["partial_json"].as_str().unwrap_or("");
                        partial.input_json.push_str(fragment);
                        if partial.wire_block["type"] == "tool_use" {
                            out.push(Ok(StreamEvent::ToolCallDelta {
                                id: partial.wire_block["id"].as_str().unwrap_or("").to_string(),
                                json_fragment: fragment.to_string(),
                            }));
                        }
                    }
                    "signature_delta" => {
                        append_text_to_field(&mut partial.wire_block, "signature", delta["signature"].as_str().unwrap_or(""));
                    }
                    "citations_delta" => {
                        let citation = delta["citation"].clone();
                        if let Some(fields) = partial.wire_block.as_object_mut() {
                            match fields.entry("citations").or_insert(Value::Null) {
                                Value::Array(citations) => citations.push(citation),
                                other => *other = json!([citation]),
                            }
                        }
                    }
                    other => {
                        if !partial.unread_delta_types.iter().any(|t| t == other) {
                            partial.unread_delta_types.push(other.to_string());
                        }
                    }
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
                let Some(partial) = self.partial_wire_blocks.remove(&index) else {
                    tracing::warn!("Anthropic closed block [{}], which is not open", index);
                    return out;
                };
                out.push(Ok(StreamEvent::BlockEnd(self.finish_wire_block(partial))));
            }

            "message_start" => {
                if let Ok(parsed) = serde_json::from_str::<Value>(&sse.data) {
                    match parsed["message"]["model"].as_str() {
                        Some(served) => {
                            if served != self.served_model {
                                tracing::warn!(
                                    "Anthropic served the request with [{}] instead of the requested [{}]",
                                    served, self.served_model
                                );
                            }
                            self.served_model = served.to_string();
                        }
                        None => tracing::warn!(
                            "Anthropic named no serving model in message_start, so the reply's blocks record the requested [{}]",
                            self.served_model
                        ),
                    }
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
                    // A continuation's list names the same context blocks
                    // again, so only the first request's is read.
                    if self.requests_sent == 1 {
                        if let Some(list) = parsed.get("message").and_then(|m| m.get("input_transformations")) {
                            out.extend(self.deviations_from_transformations(list));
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
                    // After a server-side model fallback the final delta
                    // carries the serving model's list.
                    if self.requests_sent == 1 {
                        if let Some(list) = parsed.get("input_transformations") {
                            out.extend(self.deviations_from_transformations(list));
                        }
                    }
                    if let Some(word) = parsed["delta"]["stop_reason"].as_str() {
                        let reason = match word {
                            "end_turn" | "tool_use" | "stop_sequence" => StopReason::EndTurn,
                            "pause_turn" => StopReason::PauseTurn,
                            "max_tokens" | "model_context_window_exceeded" => {
                                tracing::info!("the model stopped before the end of its reply (stop reason [{}])", word);
                                StopReason::MaxTokens
                            }
                            // A refusal is an ordinary 200 with no content.
                            // Its explanation is kept as an error block,
                            // because the stop reason alone does not say why.
                            "refusal" => {
                                let details = &parsed["delta"]["stop_details"];
                                let category = details["category"].as_str().unwrap_or("none given");
                                let explanation = details["explanation"].as_str().unwrap_or("no explanation given");
                                tracing::warn!("the model refused the request (category [{}]): {}", category, explanation);
                                out.push(Ok(StreamEvent::Error(format!(
                                    "The model refused this request (refusal category [{}]): {}",
                                    category, explanation
                                ))));
                                StopReason::Refusal
                            }
                            other => {
                                tracing::warn!("Anthropic ended the reply with the stop reason [{}], which ri does not know", other);
                                StopReason::Unrecognized(other.to_string())
                            }
                        };
                        self.stop_reason = Some(reason);
                    }
                }
            }

            "ping" => {}
            "message_stop" => self.requests_finished += 1,

            "error" => {
                // A mid-stream error event -- classify it with the same shared
                // policy as an HTTP error so an `overloaded_error` or
                // `rate_limit_error` here rides out like its status-code twin.
                out.push(Err(classify_error(0, &sse.data, None)));
            }

            other => tracing::warn!("Anthropic sent a stream event of unknown type [{}], which ri ignores", other),
        }

        out
    }

    /// The end of the turn: one usage record with the output of every
    /// request, the stop reason, and `Done`. Nothing when no request was
    /// finished, because the stream broke before the reply was complete.
    fn finish(&mut self) -> Vec<Result<StreamEvent, ApiError>> {
        if self.requests_finished == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut usage = self.usage.clone();
        usage.output_tokens += self.earlier_output_tokens;
        if !self.raw_usage.is_empty() {
            usage.extras = Some(Value::Object(self.raw_usage.clone()));
        }
        if usage.input_tokens > 0 || usage.output_tokens > 0 {
            out.push(Ok(StreamEvent::Usage(usage)));
        }
        match &self.stop_reason {
            Some(reason) => out.push(Ok(StreamEvent::StopReason(reason.clone()))),
            None => tracing::warn!("Anthropic finished the reply without a stop reason"),
        }
        out.push(Ok(StreamEvent::Done));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const ORGANIZATION_ID: &str = "8a77cc76-674b-42cb-8221-e8099561404b";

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
        let mut block = ContentBlock::thinking("hm");
        block
            .set_facet(&AnthropicBlockFacet { signature: Some("c2ln".into()), ..AnthropicBlockFacet::new(model, Some(ORGANIZATION_ID)) })
            .unwrap();
        block
    }

    fn attach_meta(mut block: ContentBlock, meta: Value) -> ContentBlock {
        block.meta = Some(meta);
        block
    }

    fn attach_anthropic_facet(mut block: ContentBlock, facet: AnthropicBlockFacet) -> ContentBlock {
        block.set_facet(&facet).unwrap();
        block
    }

    fn options(model_id: &str, messages: Vec<Message>) -> RequestOptions {
        let model = catalog().into_iter().map(|(m, _)| m).find(|m| m.id == model_id).unwrap();
        let dir = std::env::temp_dir().join("ri-anthropic-projection-test");
        RequestOptions {
            model,
            messages,
            thinking: ThinkingLevel::Medium,
            max_tokens: None,
            blobs: Arc::new(ri::Blobs::new(dir).unwrap()),
        }
    }

    /// The names of the client tools in a request's `tools` array.
    fn client_tool_names(body: &Value) -> Vec<&str> {
        body["tools"].as_array().unwrap().iter().filter(|t| t.get("type").is_none()).map(|t| t["name"].as_str().unwrap()).collect()
    }

    fn projected(model_id: &str, messages: Vec<Message>) -> Projection {
        let opts = options(model_id, messages);
        let caps = capabilities(model_id).unwrap();
        project(&opts, Auth::ApiKey, caps, &media::ResolvedMap::new(), Some(ORGANIZATION_ID))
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
        assert_eq!(client_tool_names(body), vec!["read", "exec"], "head tools stay as first declared");
        let server_tools: Vec<&Value> = body["tools"].as_array().unwrap().iter().skip(2).collect();
        assert_eq!(server_tools, vec![
            &json!({ "type": "web_search_20260318", "name": "web_search", "allowed_callers": ["direct"] }),
            &json!({ "type": "web_fetch_20260318", "name": "web_fetch", "allowed_callers": ["direct"] }),
        ]);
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
        assert_eq!(client_tool_names(body), vec!["read"], "flattened to the set in force");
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
    /// OpenAI block, a Claude block whose facet lost its model, a system
    /// message that lands right after an assistant turn, and two Fable 5.2
    /// turns, one from another account.
    #[test]
    fn grafted_context_from_several_producers() {
        let messages = vec![
            system(vec![ContentBlock::text("Be terse."), ContentBlock::tools(vec![schema("web_fetch")])]),
            user("go"),
            assistant(vec![
                attach_meta(ContentBlock::thinking("hm"), json!({ "gemini-generate-content": { "thought_signature": "c2ln", "model": "gemini-3.1-pro-preview" } })),
                ContentBlock::text("a"),
            ]),
            assistant(vec![
                attach_meta(ContentBlock::thinking(""), json!({ "openai-responses": { "encrypted_content": "gAAA", "model": "gpt-5.5" } })),
                ContentBlock::text("b"),
            ]),
            system(vec![ContentBlock::text("Now be verbose.")]),
            user("more"),
            assistant(vec![
                attach_meta(ContentBlock::thinking("old"), json!({ "anthropic-messages": { "signature": "c2ln" } })),
                ContentBlock::text("c"),
            ]),
            assistant(vec![signed("claude-opus-5-5"), ContentBlock::tool_result_text("toolu_9", "ok", false, None)]),
            assistant(vec![
                attach_anthropic_facet(
                    ContentBlock::thinking("elsewhere"),
                    AnthropicBlockFacet { signature: Some("c2ln".into()), ..AnthropicBlockFacet::new("claude-fable-5-2", Some("another-organization")) },
                ),
                ContentBlock::text("d"),
            ]),
            assistant(vec![signed("claude-fable-5-2"), ContentBlock::text("e")]),
        ];
        let p = projected("claude-fable-5-2", messages);
        let tool_names: Vec<&str> = p.body["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(tool_names, vec!["web_fetch", "web_search"], "the client tool keeps its name, and the server tool of that name is left out");
        let wire = p.body["messages"].as_array().unwrap();
        assert_eq!(wire[1]["content"][0]["text"], "[thinking: hm]", "a Gemini signature never goes to Claude");
        assert_eq!(wire[2]["content"].as_array().unwrap().len(), 1, "an empty OpenAI item is dropped");
        assert_eq!(wire[3]["role"], "user", "a system message after an assistant turn is demoted");
        assert_eq!(wire[5]["content"][0]["text"], "[thinking: old]", "a facet without its model does not parse, so its signature stays home");
        assert_eq!(wire[6]["role"], "user", "an assistant message holding a tool result goes as a user message");
        assert_eq!(wire[6]["content"][0]["text"], "[thinking: hm]", "so its signed thinking goes as text");
        assert_eq!(wire[7]["content"][0]["text"], "[thinking: elsewhere]", "another account's Fable 5.2 thinking goes as text");
        assert_eq!(wire[8]["content"][0]["type"], "thinking", "this account's Fable 5.2 thinking goes as itself");
        let kinds: Vec<&DeviationKind> = p.deviations.iter().map(|d| &d.kind).collect();
        assert_eq!(kinds.iter().filter(|k| ***k == DeviationKind::ThinkingDemotedToText).count(), 3);
        assert!(kinds.contains(&&DeviationKind::ThinkingDemotedToTextForOrganizationMismatch {
            block_organization_id: Some("another-organization".into()),
            request_organization_id: Some(ORGANIZATION_ID.into()),
        }));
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
        assert!(reads_thinking_from("claude-fable-5-2", "claude-fable-5-1"));
        assert!(reads_thinking_from("claude-fable-5-2", "claude-opus-5-5"));
        assert!(reads_thinking_from("claude-mythos-5-2", "claude-fable-5-2"));
        assert!(!reads_thinking_from("claude-fable-5-1", "claude-fable-5-2"));
        assert!(!reads_thinking_from("claude-mythos-5-1", "claude-fable-5-2"));
        assert!(!reads_thinking_from("claude-opus-5-5", "claude-fable-5-2"));
        assert!(!reads_thinking_from("claude-fable-5", "claude-fable-5-2"));
        assert!(!reads_thinking_from("claude-opus-5-5", "gemini-3-flash"));
    }

    #[test]
    fn transformation_paths_map_back_to_context_blocks() {
        let m = assistant(vec![ContentBlock::error("x"), signed("claude-opus-5-5")]);
        let id = m.id.clone();
        let state = AnthropicState::new("claude-opus-5-5", Some(ORGANIZATION_ID.into()), false, vec![], vec![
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

    /// The reply of one streamed request over OAuth: a signed thinking block,
    /// a redacted one, text, a direct call under its Claude Code name, and a
    /// call with a caller ri does not model.
    const STREAMED_REPLY: &str = r#"event: message_start
data: {"type":"message_start","message":{"model":"claude-opus-5-5","id":"msg_1","type":"message","role":"assistant","content":[],"usage":{"input_tokens":10,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}

event: ping
data: {"type": "ping"}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Two cities"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":", two calls."}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"EtgECrgB"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"EmwKAhgB"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":"","citations":[]}}

event: content_block_delta
data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Checking both."}}

event: content_block_stop
data: {"type":"content_block_stop","index":2}

event: content_block_start
data: {"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_1","name":"Read","input":{},"caller":{"type":"direct"}}}

event: content_block_delta
data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"pa"}}

event: content_block_delta
data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"ris\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":3}

event: content_block_start
data: {"type":"content_block_start","index":4,"content_block":{"type":"tool_use","id":"toolu_2","name":"Read","input":{},"caller":{"type":"code_execution_20250825","tool_id":"srvtoolu_1"}}}

event: content_block_delta
data: {"type":"content_block_delta","index":4,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"rome\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":4}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":40}}

event: message_stop
data: {"type":"message_stop"}

"#;

    fn streamed(sse: &str, requested_model: &str, declared_tools: Vec<ToolSchema>) -> ri::Reply {
        let mut parser = sse::SseParser::new();
        let mut events = parser.feed(sse.as_bytes());
        events.extend(parser.flush());
        let mut state = AnthropicState::new(requested_model, Some(ORGANIZATION_ID.into()), true, declared_tools, Vec::new());
        let mut accumulator = ri::StreamAccumulator::new();
        for event in &events {
            for e in state.interpret(event) {
                accumulator.feed(&e.unwrap());
            }
        }
        for e in state.finish() {
            accumulator.feed(&e.unwrap());
        }
        accumulator.finish()
    }

    /// A streamed reply with every block type ri reads goes back to the model
    /// that wrote it as Anthropic sent it, except the call with a caller ri
    /// does not model, which goes in ri's form and is reported. An older
    /// model gets the thinking as text and nothing of the redacted block.
    #[test]
    fn streamed_reply_sent_back_to_its_model_and_an_older_one() {
        let reply = streamed(STREAMED_REPLY, "claude-opus-5-5", vec![schema("read")]);
        assert_eq!(reply.stop_reason, Some(StopReason::EndTurn), "a stop for client calls ends the turn");
        let kinds: Vec<serde_json::Value> = reply.content.iter().map(|b| serde_json::to_value(&b.kind).unwrap()).collect();
        assert_eq!(kinds, vec![
            json!({ "type": "thinking", "thinking": "Two cities, two calls." }),
            json!({ "type": "thinking", "thinking": "" }),
            json!({ "type": "text", "text": "Checking both." }),
            json!({ "type": "tool_use", "id": "toolu_1", "name": "read", "input": { "path": "paris" } }),
            json!({ "type": "tool_use", "id": "toolu_2", "name": "read", "input": { "path": "rome" } }),
        ]);
        let facets: Vec<Option<AnthropicBlockFacet>> = reply.content.iter().map(|b| b.facet().map(Result::unwrap)).collect();
        assert_eq!(facets[0].as_ref().unwrap().signature.as_deref(), Some("EtgECrgB"));
        assert_eq!(facets[0].as_ref().unwrap().model, "claude-opus-5-5");
        assert_eq!(facets[1].as_ref().unwrap().redacted_thinking_data.as_deref(), Some("EmwKAhgB"));
        assert!(facets[2].is_none() && facets[3].is_none(), "text and a direct call rebuild exactly, so they carry no facet");
        let difference = facets[4].as_ref().unwrap().rebuild_difference.as_deref().unwrap();
        assert!(difference.starts_with("[/caller] is missing"), "{difference}");

        let results = Message::new(Role::User, vec![
            ContentBlock::tool_result_text("toolu_1", "18 C", false, None),
            ContentBlock::tool_result_text("toolu_2", "21 C", false, None),
        ], None);
        let reply_message = assistant(reply.content);
        let reply_id = reply_message.id.clone();
        let messages = vec![user("weather?"), reply_message, results];

        let p = projected("claude-opus-5-5", messages.clone());
        assert_eq!(p.body["messages"][1]["content"], json!([
            { "type": "thinking", "thinking": "Two cities, two calls.", "signature": "EtgECrgB" },
            { "type": "redacted_thinking", "data": "EmwKAhgB" },
            { "type": "text", "text": "Checking both." },
            { "type": "tool_use", "id": "toolu_1", "name": "read", "input": { "path": "paris" } },
            { "type": "tool_use", "id": "toolu_2", "name": "read", "input": { "path": "rome" } },
        ]));
        assert_eq!(p.deviations, vec![Deviation { message: reply_id.clone(), block: Some(4), by: Side::Client, kind: DeviationKind::BlockChangedByRebuild }]);

        let p = projected("claude-opus-5", messages);
        assert_eq!(p.body["messages"][1]["content"][0], json!({ "type": "text", "text": "[thinking: Two cities, two calls.]" }));
        assert_eq!(p.body["messages"][1]["content"].as_array().unwrap().len(), 4, "the redacted block has no text to fall back on");
        let kinds: Vec<&DeviationKind> = p.deviations.iter().map(|d| &d.kind).collect();
        assert_eq!(kinds, vec![
            &DeviationKind::ThinkingDemotedToText,
            &DeviationKind::ThinkingDropped { reason: DropReason::ProducerNotRead },
            &DeviationKind::BlockChangedByRebuild,
        ]);
    }

    /// A stream that breaks inside a call keeps what came before it, and the
    /// half-sent call becomes an error that never runs.
    #[test]
    fn stream_that_breaks_inside_a_call() {
        let cut = STREAMED_REPLY.split("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":3}").next().unwrap();
        let reply = streamed(cut, "claude-opus-5-5", vec![schema("read")]);
        assert_eq!(reply.content.len(), 4);
        match &reply.content[3].kind {
            BlockKind::Error { details: Some(details), .. } => {
                assert_eq!(details["tool_use_id"], "toolu_1");
                assert_eq!(details["partial_arguments"], "{\"path\": \"paris\"}");
            }
            other => panic!("expected an error block, got {other:?}"),
        }
    }

    const ANSWER_CUT_OFF_INSIDE_A_CALL: &str = r#"event: message_start
data: {"type":"message_start","message":{"model":"claude-opus-5-5","id":"msg_2","type":"message","role":"assistant","content":[],"usage":{"input_tokens":10,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":"","citations":null}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://example.com","title":"Example","cited_text":"Rust 1.99.1","encrypted_index":"Eo8BCioIAhgB"}}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Rust 1.99.1 is the latest."}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"emphasis_delta","level":2}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"redacted_thinking","data":""}}

event: content_block_stop
data: {"type":"content_block_stop","index":2}

event: content_block_start
data: {"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_3","name":"Read","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"ro"}}

event: content_block_stop
data: {"type":"content_block_stop","index":3}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":4096}}

event: message_stop
data: {"type":"message_stop"}

"#;

    /// An answer whose text cites a search result and carries a delta ri
    /// does not read, then a redacted block without data, cut off by the
    /// token limit inside a call. The empty text block is left out, the cited
    /// text keeps its citation and records the unread delta, so it goes back
    /// in ri's form with a report, the redacted block never goes back
    /// without its data, and the call Anthropic closed with half its input
    /// becomes an error that never runs. The cut-off itself is the stop
    /// reason, not an error block.
    #[test]
    fn answer_with_a_citation_cut_off_inside_a_call() {
        let reply = streamed(ANSWER_CUT_OFF_INSIDE_A_CALL, "claude-opus-5-5", vec![schema("read")]);
        assert_eq!(serde_json::to_value(&reply.content[0].kind).unwrap(), json!({ "type": "text", "text": "Rust 1.99.1 is the latest." }));
        assert_eq!(reply.stop_reason, Some(StopReason::MaxTokens));
        let facet = reply.content[0].facet::<AnthropicBlockFacet>().unwrap().unwrap();
        let difference = facet.rebuild_difference.unwrap();
        assert_eq!(difference, "a [emphasis_delta] delta is missing from ri's form, because ri does not read that type");
        assert_eq!(facet.encrypted_fields_by_pointer.get("/citations/0/encrypted_index").map(String::as_str), Some("Eo8BCioIAhgB"));
        let citations = reply.content[0].facet::<Citations>().unwrap().unwrap();
        assert_eq!(citations.0, vec![Citation { cited_text: "Rust 1.99.1".into(), url: "https://example.com".into(), title: Some("Example".into()) }]);
        let redacted = reply.content[1].facet::<AnthropicBlockFacet>().unwrap().unwrap();
        assert!(redacted.redacted_thinking_data.is_none() && redacted.rebuild_difference.is_some(), "{redacted:?}");
        match &reply.content[2].kind {
            BlockKind::Error { details: Some(details), .. } => {
                assert_eq!(details["tool"], "read");
                assert_eq!(details["partial_arguments"], "{\"path\": \"ro");
            }
            other => panic!("expected an error block, got {other:?}"),
        }
        assert!(!reply.content.iter().any(|b| matches!(b.kind, BlockKind::ToolUse { .. })), "the cut-off call must not run");
        assert_eq!(reply.content.len(), 3, "the token limit writes no error block of its own");

        let reply_message = assistant(reply.content);
        let reply_id = reply_message.id.clone();
        let p = projected("claude-opus-5-5", vec![user("latest rust?"), reply_message]);
        assert_eq!(p.body["messages"][1]["content"], json!([{
            "type": "text",
            "text": "Rust 1.99.1 is the latest.",
            "citations": [{ "type": "web_search_result_location", "url": "https://example.com", "title": "Example", "cited_text": "Rust 1.99.1", "encrypted_index": "Eo8BCioIAhgB" }],
        }]));
        assert_eq!(p.deviations, vec![
            Deviation { message: reply_id.clone(), block: Some(0), by: Side::Client, kind: DeviationKind::BlockChangedByRebuild },
            Deviation { message: reply_id, block: Some(1), by: Side::Client, kind: DeviationKind::ThinkingDropped { reason: DropReason::TokenAbsent } },
        ]);
    }

    /// The first request of a turn that searches, answers with a citation
    /// split across blocks, starts a fetch, and is paused by the API.
    const PAUSED_SEARCH: &str = r#"event: message_start
data: {"type":"message_start","message":{"model":"claude-opus-5-5","id":"msg_3","type":"message","role":"assistant","content":[],"usage":{"input_tokens":100,"output_tokens":1},"input_transformations":[]}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\": \"rust\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","title":"Rust","url":"https://rust-lang.org","encrypted_content":"RW5jcnlwdGVk","page_age":null}],"caller":{"type":"direct"}}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Rust is "}}

event: content_block_stop
data: {"type":"content_block_stop","index":2}

event: content_block_start
data: {"type":"content_block_start","index":3,"content_block":{"citations":[],"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":3,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","cited_text":"fast","url":"https://rust-lang.org","title":"Rust","encrypted_index":"SW5kZXg="}}}

event: content_block_delta
data: {"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"fast"}}

event: content_block_stop
data: {"type":"content_block_stop","index":3}

event: content_block_start
data: {"type":"content_block_start","index":4,"content_block":{"type":"text","text":" "}}

event: content_block_stop
data: {"type":"content_block_stop","index":4}

event: content_block_start
data: {"type":"content_block_start","index":5,"content_block":{"type":"server_tool_use","id":"srvtoolu_2","name":"web_fetch","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":5,"delta":{"type":"input_json_delta","partial_json":"{\"url\":\"https://rust-lang.org\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":5}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"pause_turn"},"usage":{"output_tokens":50}}

event: message_stop
data: {"type":"message_stop"}

"#;

    /// The continuation of `PAUSED_SEARCH`: the fetch's result, a block of a
    /// type ri does not know, and the end of the answer.
    const CONTINUED_SEARCH: &str = r#"event: message_start
data: {"type":"message_start","message":{"model":"claude-opus-5-5","id":"msg_4","type":"message","role":"assistant","content":[],"usage":{"input_tokens":300,"output_tokens":1},"input_transformations":[{"type":"thinking_dropped","path":"messages.0.content.0","reason":"prefix_binding_mismatch"}]}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"web_fetch_tool_result","tool_use_id":"srvtoolu_2","content":{"type":"web_fetch_result","url":"https://rust-lang.org","content":{"type":"document","source":{"type":"text","media_type":"text/plain","data":"Rust page"}}},"caller":{"type":"direct"}}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"container_upload","file_id":"file_1"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":"Done."}}

event: content_block_stop
data: {"type":"content_block_stop","index":2}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":20}}

event: message_stop
data: {"type":"message_stop"}

"#;

    /// A paused turn continued once. The next request is the first body with
    /// every block so far as Anthropic sent it, the reply is one record of
    /// both requests, and its server blocks, citations, whitespace, and
    /// unknown block go back to Claude as they arrived. A reply cut before
    /// the pending fetch got its result sends that fetch as text, because the
    /// API refuses a call without its result.
    #[test]
    fn search_answer_with_a_paused_fetch() {
        let user_message = user("is rust fast?");
        let first_body = json!({ "model": "claude-opus-5-5", "messages": [{ "role": "user", "content": [{ "type": "text", "text": "is rust fast?" }] }] });
        let mut state = AnthropicState::new("claude-opus-5-5", Some(ORGANIZATION_ID.into()), true, vec![], vec![WireMessage { source: user_message.id.clone(), blocks: vec![0] }]);
        let mut accumulator = ri::StreamAccumulator::new();
        let mut feed = |state: &mut AnthropicState, sse: &str| {
            let mut parser = sse::SseParser::new();
            for event in parser.feed(sse.as_bytes()) {
                for e in state.interpret(&event) {
                    accumulator.feed(&e.unwrap());
                }
            }
        };
        feed(&mut state, PAUSED_SEARCH);
        assert!(state.is_paused());
        let body = state.begin_continuation(&first_body);
        let sent = body["messages"][1].clone();
        assert_eq!(sent["role"], "assistant");
        assert_eq!(sent["content"].as_array().unwrap().len(), 6, "every block of the paused request goes back");
        assert_eq!(sent["content"][0]["input"], json!({ "query": "rust" }));
        assert_eq!(sent["content"][1]["caller"], json!({ "type": "direct" }), "blocks go back as Anthropic sent them");
        feed(&mut state, CONTINUED_SEARCH);
        for e in state.finish() {
            accumulator.feed(&e.unwrap());
        }
        let reply = accumulator.finish();

        assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
        let usage = reply.usage.as_ref().unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (300, 70), "the last prompt, and the output of both requests");
        assert!(reply.deviations.is_empty(), "a continuation's transformation report names the same blocks again: {:?}", reply.deviations);
        let kinds: Vec<Value> = reply.content.iter().map(|b| serde_json::to_value(&b.kind).unwrap()).collect();
        assert_eq!(kinds, vec![
            json!({ "type": "server_call", "name": "web_search", "input": { "query": "rust" }, "is_error": false }),
            json!({ "type": "server_call", "name": "web_search", "output": [{ "type": "web_search_result", "title": "Rust", "url": "https://rust-lang.org", "page_age": null }], "is_error": false }),
            json!({ "type": "text", "text": "Rust is " }),
            json!({ "type": "text", "text": "fast" }),
            json!({ "type": "text", "text": " " }),
            json!({ "type": "server_call", "name": "web_fetch", "input": { "url": "https://rust-lang.org" }, "is_error": false }),
            json!({ "type": "server_call", "name": "web_fetch", "output": { "type": "web_fetch_result", "url": "https://rust-lang.org", "content": { "type": "document", "source": { "type": "text", "media_type": "text/plain", "data": "Rust page" } } }, "is_error": false }),
            json!({ "type": "unparsed_block", "original_json": { "type": "container_upload", "file_id": "file_1" } }),
            json!({ "type": "text", "text": "Done." }),
        ]);
        let facets: Vec<Option<AnthropicBlockFacet>> = reply.content.iter().map(|b| b.facet().map(Result::unwrap)).collect();
        assert!(facets.iter().flatten().all(|f| f.rebuild_difference.is_none()), "{facets:?}");
        assert_eq!(facets[1].as_ref().unwrap().encrypted_fields_by_pointer.get("/content/0/encrypted_content").map(String::as_str), Some("RW5jcnlwdGVk"));

        let reply_message = assistant(reply.content.clone());
        let p = projected("claude-haiku-4-5-20251001", vec![user_message.clone(), reply_message]);
        let mut expected: Vec<Value> = sent["content"].as_array().unwrap().clone();
        expected.extend(serde_json::from_str::<Vec<Value>>(r#"[
            {"type":"web_fetch_tool_result","tool_use_id":"srvtoolu_2","content":{"type":"web_fetch_result","url":"https://rust-lang.org","content":{"type":"document","source":{"type":"text","media_type":"text/plain","data":"Rust page"}}}},
            {"type":"container_upload","file_id":"file_1"},
            {"type":"text","text":"Done."}
        ]"#).unwrap());
        for block in &mut expected {
            block.as_object_mut().unwrap().remove("caller");
        }
        assert_eq!(p.body["messages"][1]["content"], json!(expected), "any Claude model gets the blocks as they arrived");
        assert!(p.deviations.is_empty(), "{:?}", p.deviations);

        let cut = assistant(reply.content[..6].to_vec());
        let cut_id = cut.id.clone();
        let p = projected("claude-opus-5-5", vec![user_message, cut]);
        let sent = p.body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(sent[0]["type"], "server_tool_use", "the search still pairs with its result");
        assert_eq!(sent[5], json!({ "type": "text", "text": "[server call: web_fetch] {\"url\":\"https://rust-lang.org\"}\n[no result: Anthropic stopped before it returned a result for this call, so the call may not have run]" }));
        assert_eq!(p.deviations, vec![Deviation { message: cut_id, block: Some(5), by: Side::Client, kind: DeviationKind::ServerCallDemotedToText }]);
    }

    /// Blocks only another API can read: a Gemini search, a Gemini block of a
    /// type ri does not know, an image Gemini drew, and text Gemini cited.
    /// Claude gets the search as text, nothing of the unknown block, the
    /// image as a placeholder, because an assistant message cannot hold one,
    /// and the cited text without its citations.
    #[test]
    fn answer_from_another_api_with_a_search_and_an_image() {
        let gemini = |kind: BlockKind| attach_meta(ContentBlock::from(kind), json!({ "gemini-generate-content": { "model": "gemini-4-argon" } }));
        let reply = assistant(vec![
            gemini(BlockKind::ServerCall { name: "GOOGLE_SEARCH_WEB".into(), input: Some(json!({ "queries": ["rust"] })), output: Some(json!({ "search_suggestions": "<div/>" })), is_error: false }),
            gemini(BlockKind::UnparsedBlock { original_json: json!({ "videoMetadata": {} }) }),
            ContentBlock::blob("image/png", BlobHash::new("0000"), Some("chart.png".into()), 10),
            attach_meta(ContentBlock::text("Here."), json!({ "citations": [{ "cited_text": "Rust", "url": "https://rust-lang.org" }] })),
        ]);
        let reply_id = reply.id.clone();
        let p = projected("claude-opus-5-5", vec![user("chart rust?"), reply]);
        let sent = p.body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[0]["text"], "[server call: GOOGLE_SEARCH_WEB] {\"queries\":[\"rust\"]}\n[server result: GOOGLE_SEARCH_WEB] {\"search_suggestions\":\"<div/>\"}");
        assert_eq!(sent[1]["type"], "text");
        assert_eq!(sent[2], json!({ "type": "text", "text": "Here." }));
        let kinds: Vec<&DeviationKind> = p.deviations.iter().map(|d| &d.kind).collect();
        assert_eq!(kinds, vec![&DeviationKind::ServerCallDemotedToText, &DeviationKind::UnparsedBlockDropped, &DeviationKind::BlobReplacedWithPlaceholder]);
        assert!(p.deviations.iter().all(|d| d.message == reply_id));
    }

    /// A reply that calls a client tool beside a web fetch, as Opus does.
    /// The API stops for the client call before it runs the fetch and runs
    /// it at the start of the next reply. So the fetch goes at the end of the
    /// request that asks for that reply, and later right before the reply
    /// that holds its result, whatever stands between. Once another
    /// assistant message follows without the result, the API will not run
    /// the fetch, and it goes as text.
    #[test]
    fn fetch_called_beside_a_client_tool() {
        let fetch_call = attach_anthropic_facet(
            ContentBlock::from(BlockKind::ServerCall { name: "web_fetch".into(), input: Some(json!({ "url": "https://releases.rs/" })), output: None, is_error: false }),
            AnthropicBlockFacet { id: Some("srvtoolu_1".into()), ..AnthropicBlockFacet::new("claude-opus-5-5", Some(ORGANIZATION_ID)) },
        );
        let fetch_result = attach_anthropic_facet(
            ContentBlock::from(BlockKind::ServerCall { name: "web_fetch".into(), input: None, output: Some(json!({ "type": "web_fetch_result", "url": "https://releases.rs/" })), is_error: false }),
            AnthropicBlockFacet { tool_use_id: Some("srvtoolu_1".into()), ..AnthropicBlockFacet::new("claude-opus-5-5", Some(ORGANIZATION_ID)) },
        );
        let question = user("fetch releases.rs and read /etc/hostname");
        let paired_reply = assistant(vec![fetch_call, ContentBlock::tool_use("toolu_1", "read", json!({ "path": "/etc/hostname" }))]);
        let client_result = Message::new(Role::User, vec![ContentBlock::tool_result_text("toolu_1", "brain", false, None)], None);
        let reminder = user("<system-reminder>time: now</system-reminder>");
        let voice_note = assistant(vec![ContentBlock::text("[Voice: Notes] Check the beta date too.")]);
        let next_reply = assistant(vec![fetch_result, ContentBlock::text("Stable is 1.99.1.")]);
        let moved = Deviation { message: paired_reply.id.clone(), block: Some(0), by: Side::Client, kind: DeviationKind::ServerCallMovedToLaterReply };
        let types = |message: &Value| -> Vec<String> { message["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap().to_string()).collect() };

        for model in ["claude-opus-5-5", "claude-haiku-4-5-20251001"] {
            let p = projected(model, vec![question.clone(), paired_reply.clone(), client_result.clone(), reminder.clone()]);
            let sent = p.body["messages"].as_array().unwrap();
            assert_eq!(types(&sent[1]), ["tool_use"]);
            assert_eq!(sent.last().unwrap()["role"], "assistant");
            assert_eq!(types(sent.last().unwrap()), ["server_tool_use"], "{model} runs the fetch now");
            assert_eq!(p.deviations, vec![moved.clone()]);
        }

        let p = projected("claude-opus-5-5", vec![question.clone(), paired_reply.clone(), client_result.clone(), reminder.clone(), voice_note.clone(), next_reply, user("thanks")]);
        let sent = p.body["messages"].as_array().unwrap();
        assert_eq!(types(&sent[1]), ["tool_use"]);
        assert_eq!(types(&sent[4]), ["text"], "the voice's note stays where it was");
        assert_eq!(types(&sent[5]), ["server_tool_use"]);
        assert_eq!(types(&sent[6]), ["web_fetch_tool_result", "text"]);
        assert_eq!(p.deviations, vec![moved]);

        let p = projected("claude-opus-5-5", vec![question, paired_reply.clone(), client_result, reminder, voice_note]);
        let sent = p.body["messages"].as_array().unwrap();
        assert_eq!(sent[1]["content"][0]["text"], "[server call: web_fetch] {\"url\":\"https://releases.rs/\"}\n[no result: Anthropic stopped before it returned a result for this call, so the call may not have run]");
        assert_eq!(p.deviations, vec![Deviation { message: paired_reply.id.clone(), block: Some(0), by: Side::Client, kind: DeviationKind::ServerCallDemotedToText }]);
    }
}
