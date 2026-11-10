//! LLM provider contract.
//!
//! Defines the abstractions for LLM backends: model metadata, the provider
//! trait, request/error types, and auth flow descriptions. Higher layers
//! (ri-ai) implement `LlmProvider` for each backend (Anthropic, Gemini, etc).

use std::pin::Pin;
use std::{fmt, str::FromStr};

use async_trait::async_trait;
use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::model::{Message, MessageId};
use crate::stream::StreamEvent;

/// An LLM model with its capabilities and pricing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub reasoning: bool,
    pub context_window: usize,
    /// The model's limit on output tokens in one request.
    pub max_tokens: usize,
    pub cost: ModelCost,
}

/// Per-million-token pricing for a model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCost {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Off,
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh")]
    XHigh,
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        })
    }
}

impl FromStr for ThinkingLevel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            other => Err(format!("unknown thinking level '{}'", other)),
        }
    }
}

/// Provider-agnostic options for a single LLM request.
///
/// The system prompt is the leading run of `Role::System` messages in
/// `messages`, and the tool set is whatever the messages declare through
/// `BlockKind::Tools`. Both therefore live in the context a provider
/// sends, so a request is a pure function of its messages, the model, and
/// the knobs below. A provider declares the tools its API runs on its own
/// side, such as web search, on every request.
pub struct RequestOptions {
    pub model: Model,
    pub messages: Vec<Message>,
    pub thinking: ThinkingLevel,
    /// The caller's cap on output tokens for one request. `None` means no cap
    /// from the caller. A provider then omits the field, or sends
    /// `Model::max_tokens` if its API requires a value.
    pub max_tokens: Option<usize>,
    /// The global blob store. Lives alongside the `messages` that carry
    /// `Blob` refs, so a provider can resolve a content address to bytes
    /// only for the blobs a request will actually transmit.
    pub blobs: std::sync::Arc<crate::blob::Blobs>,
}

/// One place where the model did not read the context as written.
///
/// A provider projects a context onto its wire format, and the projection
/// is not always the identity: a thinking block from another provider has no
/// replayable token, a system message may sit where the model takes no
/// system role, an orphaned tool call cannot be sent as protocol. The API can
/// change the input too, and Anthropic reports those changes back. Each such
/// change is one `Deviation`, yielded on the event stream and kept beside
/// the assistant message it produced, so a session can be read back with
/// the knowledge of what its model did and did not see.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Deviation {
    /// The context message the deviation applies to.
    pub message: MessageId,
    /// The index of the block within that message, when one block is meant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<usize>,
    pub by: Side,
    pub kind: DeviationKind,
}

/// Which side of the wire changed the input: the provider before sending,
/// or the API after.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Client,
    Server,
}

/// What became of the block a deviation applies to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DeviationKind {
    /// The thinking text was sent as a text block, without the facet data
    /// that would let the model read it as thinking.
    ThinkingDemotedToText,
    /// The thinking text was sent as a text block, because its producer
    /// binds its thinking to the organization that produced it, and the
    /// request authenticates as another. `block_organization_id` is `None`
    /// when the block does not record one.
    ThinkingDemotedToTextForOrganizationMismatch { block_organization_id: Option<String>, request_organization_id: Option<String> },
    /// The thinking block did not reach the model.
    ThinkingDropped { reason: DropReason },
    /// The block failed the API's prefix check, but the API let the model
    /// read it (an account where the check is not enforced).
    ThinkingReadDespitePrefixChange,
    /// A system message was sent as a user message with a system envelope.
    SystemDemotedToUser,
    /// A tool call without a result was sent as text.
    ToolCallDemotedToText,
    /// A tool result without a call was sent as text.
    ToolResultDemotedToText,
    /// A `Tools` declaration could not be sent at its position, so the set in
    /// force at the end of the context was sent at the head of the request.
    ToolsHoisted,
    /// A blob the model cannot take was sent as its placeholder text.
    BlobReplacedWithPlaceholder,
    /// The block went to its own API in ri's rebuilt form, which differed
    /// from what the API sent when the block was parsed. The provider's
    /// facet on the block records the difference.
    BlockChangedByRebuild,
    /// A server call was sent as labeled text, because the target cannot
    /// take it as its own API's block.
    ServerCallDemotedToText,
    /// A server call was sent with the later reply that holds its result,
    /// because the API ran it at the start of that reply.
    ServerCallMovedToLaterReply,
    /// A block of a type its provider does not read was left out, because
    /// only the API that sent it can take it back.
    UnparsedBlockDropped,
    /// A server call and its result were sent as labeled text, because the
    /// result's encrypted fields are readable only by the organization that
    /// ran the call, and the request authenticates as another.
    /// `block_organization_id` is `None` when the block does not record one.
    ServerCallDemotedToTextForOrganizationMismatch { block_organization_id: Option<String>, request_organization_id: Option<String> },
    /// A text block was sent without its citations, because their encrypted
    /// indexes are readable only by the organization that wrote them, and
    /// the request authenticates as another. `block_organization_id` is
    /// `None` when the block does not record one.
    CitationsDroppedForOrganizationMismatch { block_organization_id: Option<String>, request_organization_id: Option<String> },
    /// The API served the request with a different model than requested.
    ModelSubstituted { served: String },
}

/// Why a thinking block did not reach the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum DropReason {
    /// Something before the block changed since it was produced.
    PrefixChanged,
    /// The target model does not read blocks from the block's producer.
    ProducerNotRead,
    /// The block's producer binds its thinking to the organization that
    /// produced it, and the request authenticates as another.
    OrganizationMismatch,
    /// The block has no text and no token this provider can replay.
    TokenAbsent,
    /// A reason this version does not know; the API's own word is kept.
    Unrecognized(String),
}

type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// An error from an LLM provider. The one actionable distinction is whether the
/// caller should retry: `Retryable` carries the provider's requested delay for
/// the backoff policy to act on. Everything else flows through `Other`
/// transparently, preserving the full source chain for diagnostics.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    /// A transient failure worth riding out with backoff: rate limits (429),
    /// provider overload (Anthropic 529), transient server errors (500/502/503),
    /// dropped connections. `retry_after_ms` is the provider's requested floor --
    /// from a `retry-after` header or a body hint, or 0 when none was given --
    /// which the retry policy clamps and schedules around. The specific wire
    /// cause survives in `source` for diagnostics (`display_chain`).
    #[error("retryable provider error, retry after {retry_after_ms}ms")]
    Retryable {
        retry_after_ms: u64,
        source: BoxError,
    },

    #[error(transparent)]
    Other(BoxError),
}

impl ApiError {
    pub fn other(source: impl Into<BoxError>) -> Self {
        Self::Other(source.into())
    }

    /// Construct a transient error the caller should retry after at least
    /// `retry_after_ms` (pass 0 when the provider gave no hint).
    pub fn retryable(retry_after_ms: u64, source: impl Into<BoxError>) -> Self {
        Self::Retryable { retry_after_ms, source: source.into() }
    }

    /// Walk the full source chain into a single string for logging or persistence.
    pub fn display_chain(&self) -> String {
        use std::error::Error;
        let mut chain = self.to_string();
        let mut current = self.source();
        while let Some(cause) = current {
            chain.push_str(": ");
            chain.push_str(&cause.to_string());
            current = cause.source();
        }
        chain
    }
}

pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send>>;

/// How a provider authenticates. The CLI interprets this
/// and drives the appropriate interactive flow.
pub enum AuthMethod {
    /// User visits URL, pastes back a code (e.g. Anthropic OAuth).
    PasteCode { url: String },
    /// CLI starts a local HTTP server, user visits URL via browser (e.g. Google OAuth).
    LocalCallback { url: String, port: u16, path: String },
    /// User types a value into a text field (e.g. API key).
    TextInput { prompt: String, placeholder: String },
    /// User opens the URL on any device and enters the code; the provider
    /// polls until the code is approved (e.g. ChatGPT Codex).
    DeviceCode { verification_uri: String, user_code: String },
}

/// The trait that LLM providers implement. Used as `dyn LlmProvider`
/// (hence `#[async_trait]` for object safety).
#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn id(&self) -> &str;
    fn name(&self) -> &str;
    fn models(&self) -> Vec<Model>;
    fn is_authenticated(&self) -> bool;

    /// Human-readable label for the authenticated account (e.g. email).
    /// Returns None when not authenticated or when the provider has no
    /// account identity (like API-key-only providers).
    fn account_label(&self) -> Option<String> { None }

    /// Whether stored credentials can be removed. False when auth comes
    /// from an environment variable rather than a credential file.
    fn can_logout(&self) -> bool;

    /// Start a login flow. Returns an AuthMethod describing what
    /// the user needs to do, or None if login is not supported.
    async fn begin_login(&self) -> eyre::Result<Option<AuthMethod>>;

    /// Complete a login flow with the code/callback from the user.
    async fn complete_login(&self, response: &str) -> eyre::Result<()>;

    /// Complete a `DeviceCode` login: block until the provider reports the
    /// code approved, then store credentials.
    async fn complete_device_login(&self) -> eyre::Result<()> {
        Err(eyre::eyre!("{} does not log in by device code", self.name()))
    }

    /// Remove stored credentials and clear in-memory auth state.
    async fn logout(&self) -> eyre::Result<()>;

    /// Stream a response from the LLM.
    async fn stream(&self, opts: RequestOptions) -> Result<EventStream, ApiError>;
}
