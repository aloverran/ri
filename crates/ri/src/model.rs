//! Core data model: the three primitive atoms.
//!
//! ri-core is a database. Its primitives are pure in-memory atoms with no
//! knowledge of storage:
//!
//! - **Message**: an immutable content blob (role + content blocks).
//! - **Context**: an immutable ordered list of message references plus
//!   parent links. Contexts form a DAG through their parents.
//! - **Ref**: a mutable named pointer to a context. The branch analog.
//!
//! All three share the same shape: `{id, structural essentials, meta}`.
//! `meta` is an open JSON payload accessed through the `Facet` trait --
//! applications attach their own typed schemas without negotiating with
//! core.
//!
//! The LLM API is `f(context.messages) -> Message`. Everything else is
//! algebra on contexts: creating them, composing them, pointing refs at
//! them.

use std::borrow::Borrow;
use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde::de::DeserializeOwned;
use uuid::Uuid;

use crate::blob::BlobHash;

// String newtypes for message, context, and ref identifiers.
// Separate types so the compiler catches mix-ups.

macro_rules! string_id {
    ($name:ident, $prefix:expr, $doc:expr) => {
        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(s: impl Into<String>) -> Self { Self(s.into()) }
            pub fn as_str(&self) -> &str { &self.0 }

            /// Mint a fresh id with this primitive's type prefix.
            pub fn generate() -> Self { Self(format!("{}_{}", $prefix, gen_obj_body())) }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.0) }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str { &self.0 }
        }

        impl Borrow<str> for $name {
            fn borrow(&self) -> &str { &self.0 }
        }

        impl From<String> for $name {
            fn from(s: String) -> Self { Self(s) }
        }

        impl From<&str> for $name {
            fn from(s: &str) -> Self { Self(s.to_string()) }
        }

        impl From<&String> for $name {
            fn from(s: &String) -> Self { Self(s.clone()) }
        }
    };
}

string_id!(MessageId, "msg", "Unique identifier for a message in the pool. Generated IDs carry a `msg_` type prefix (e.g. `msg_2604_b31b6d48c79e`); the prefix is generation-time convention, leaving the ID opaque to the rest of the system.");
string_id!(ContextId, "ctx", "Unique identifier for a context in the history DAG. Generated IDs carry a `ctx_` type prefix (e.g. `ctx_2604_ef8acc68fb72`); the prefix is generation-time convention, leaving the ID opaque to the rest of the system.");
string_id!(RefId, "ref", "Unique identifier for a ref (named pointer to a context). Generated IDs carry a `ref_` type prefix (e.g. `ref_2604_ef8acc68fb72`). Legacy session files load with their original slug as the RefId; the prefix is generation-time convention, not a parse target.");

/// Immutable content blob. The atomic unit of the system.
///
/// Messages live in the pool and are referenced by ID from contexts.
/// They carry no provenance -- that belongs to the context that
/// introduced them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub id: MessageId,
    pub role: Role,
    pub content: Vec<ContentBlock>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

impl Message {
    /// Build a new message with a freshly minted id.
    pub fn new(role: Role, content: Vec<ContentBlock>, meta: Option<serde_json::Value>) -> Self {
        Self { id: MessageId::generate(), role, content, meta }
    }

    /// Short human-readable summary for git-log style session views.
    pub fn summarize(&self) -> String {
        let role_tag = match self.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };

        if self.content.is_empty() {
            return format!("[{}] (empty)", role_tag);
        }

        let fixed_len = role_tag.len() + 3; // "[" + role + "] "
        let content_budget = SUMMARY_WIDTH.saturating_sub(fixed_len);
        let content_summary = summarize_blocks(&self.content, content_budget);
        format!("[{}] {}", role_tag, content_summary)
    }

    /// Full human-readable rendering for readMessage output.
    ///
    /// Unlike `summarize()` (which targets ~150 chars), this shows the complete
    /// text content of every block. A block facet shows its short values in
    /// full and only the size of each long one, so opaque provider data never
    /// blows up context windows.
    pub fn display(&self) -> String {
        let role_tag = match self.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };

        let mut out = format!("MESSAGE {}\nrole: {}\n", self.id, role_tag);

        if let Some(meta) = &self.meta {
            out.push_str("meta: ");
            out.push_str(&serde_json::to_string(meta).unwrap_or_default());
            out.push('\n');
        }

        for block in &self.content {
            out.push('\n');
            display_block(&mut out, block);
        }

        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

/// A typed piece of content within a message: its canonical kind, plus an
/// open `meta` for facets.
///
/// The kind is ri's own form of the content, which every provider reads.
/// `meta` carries facets, such as a provider's record of the fields its API
/// needs back on a later turn. Core never reads block meta. A block without
/// meta serializes exactly as its kind alone, so the field costs nothing on
/// disk until a facet is set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContentBlock {
    #[serde(flatten)]
    pub kind: BlockKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

/// The canonical content of a block, stored under the block's `type` tag.
///
/// Text and thinking may be empty when a facet carries the block's data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BlockKind {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    /// The tool set in force from this message onward. The last `Tools` block
    /// in list order is the declared set; a list with none declares no tools.
    /// Normally carried by a `Role::System` message, written by the agent loop
    /// at the point where its executable set stopped matching the declared
    /// one, so a provider can replay tool changes positionally instead of
    /// rewriting the head of every request.
    Tools {
        tools: Vec<crate::tool::ToolSchema>,
    },
    Blob {
        media_type: String,
        hash: BlobHash,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        size: u64,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        #[serde(rename = "toolUseId")]
        tool_use_id: String,
        content: Vec<ContentBlock>,
        #[serde(default)]
        is_error: bool,
        /// Structured data for UI rendering. Not sent to the LLM.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<serde_json::Value>,
    },
    Error {
        message: String,
        /// Structured diagnostic data for UI rendering (model, timestamp, raw API response, etc).
        /// Same pattern as ToolResult's details: carried for the frontend, not sent to the LLM.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<serde_json::Value>,
    },
    /// A call the API ran on its own side within the reply, such as a web
    /// search, or that call's result. The model asked for it, the API ran
    /// it, and no harness answers it. A call and its result may be one
    /// block or two, as the API sent them.
    ServerCall {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input: Option<serde_json::Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<serde_json::Value>,
        #[serde(default)]
        is_error: bool,
    },
    /// A block of a type its provider does not read, kept exactly as the API
    /// sent it. Only that API can take it back.
    UnparsedBlock {
        original_json: serde_json::Value,
    },
}

impl From<BlockKind> for ContentBlock {
    fn from(kind: BlockKind) -> Self {
        Self { kind, meta: None }
    }
}

impl ContentBlock {
    pub fn text(s: impl Into<String>) -> Self {
        BlockKind::Text { text: s.into() }.into()
    }

    pub fn thinking(s: impl Into<String>) -> Self {
        BlockKind::Thinking { thinking: s.into() }.into()
    }

    /// A declaration of the tool set in force from this point onward.
    pub fn tools(tools: Vec<crate::tool::ToolSchema>) -> Self {
        BlockKind::Tools { tools }.into()
    }

    /// A reference to a binary blob in the content-addressed store. Carries
    /// the content address plus enough metadata (`media_type`, optional
    /// `name`, `size`) to render a placeholder without ever touching the
    /// bytes.
    pub fn blob(media_type: impl Into<String>, hash: BlobHash, name: Option<String>, size: u64) -> Self {
        BlockKind::Blob { media_type: media_type.into(), hash, name, size }.into()
    }

    pub fn tool_use(id: impl Into<String>, name: impl Into<String>, input: serde_json::Value) -> Self {
        BlockKind::ToolUse { id: id.into(), name: name.into(), input }.into()
    }

    pub fn tool_result(tool_use_id: impl Into<String>, content: Vec<ContentBlock>, is_error: bool, details: Option<serde_json::Value>) -> Self {
        BlockKind::ToolResult { tool_use_id: tool_use_id.into(), content, is_error, details }.into()
    }

    pub fn tool_result_text(tool_use_id: impl Into<String>, text: impl Into<String>, is_error: bool, details: Option<serde_json::Value>) -> Self {
        Self::tool_result(tool_use_id, vec![ContentBlock::text(text)], is_error, details)
    }

    pub fn error(s: impl Into<String>) -> Self {
        BlockKind::Error { message: s.into(), details: None }.into()
    }

    pub fn error_with_details(s: impl Into<String>, details: serde_json::Value) -> Self {
        BlockKind::Error { message: s.into(), details: Some(details) }.into()
    }

    /// The error block for a tool call the response ended before the model
    /// finished. It holds the arguments as far as they arrived. The model
    /// never finished the call, so the call must not run, and it is not a
    /// `ToolUse`.
    pub fn error_for_unfinished_tool_call(id: impl Into<String>, name: impl Into<String>, partial_arguments: impl Into<String>) -> Self {
        let name = name.into();
        Self::error_with_details(
            format!("The response ended before the call to [{name}] was complete, so the call was not run."),
            serde_json::json!({ "tool_use_id": id.into(), "tool": name, "partial_arguments": partial_arguments.into() }),
        )
    }

    /// Text representation of a tool block for contexts where structured
    /// tool protocol can't be emitted (orphaned call/result pairs crossing
    /// provider boundaries). Returns None for non-tool blocks.
    pub fn tool_as_text(&self) -> Option<String> {
        match &self.kind {
            BlockKind::ToolUse { name, input, .. } => {
                Some(format!("[tool call: {}({})]", name, input))
            }
            BlockKind::ToolResult { content, is_error, .. } => {
                // Render every inner block (this is the design's third flatten
                // site): a Blob with no text becomes its `[attachment ...]`
                // placeholder rather than vanishing. Genuinely-empty results
                // (no blocks / all-empty) still collapse to None so empty tool
                // results keep skipping.
                let text: String = content.iter()
                    .map(|b| b.as_text_or_placeholder())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if text.is_empty() { return None; }
                let label = if *is_error { "tool error" } else { "tool output" };
                Some(format!("[{}: {}]", label, text))
            }
            _ => None,
        }
    }

    /// Flatten this block to plain text for sites that can carry nothing
    /// else (a tool-result crossing a text-only provider boundary). Text
    /// passes through verbatim; a `Blob` becomes a human placeholder so it
    /// is *surfaced, never silently swallowed*; anything else falls back to
    /// `summarize()`. This is the exception path, not the norm -- the norm
    /// is to inject the actual bytes.
    pub fn as_text_or_placeholder(&self) -> String {
        match &self.kind {
            BlockKind::Text { text } => text.clone(),
            BlockKind::Blob { media_type, name, size, .. } => {
                blob_placeholder(media_type, name.as_deref(), *size)
            }
            _ => self.summarize(),
        }
    }

    pub fn summarize(&self) -> String {
        match &self.kind {
            BlockKind::Text { text } => {
                truncate_with_ellipsis(text, SUMMARY_WIDTH)
            }
            BlockKind::Thinking { thinking } => {
                let tag = "[thinking] ";
                let body = truncate_with_ellipsis(thinking, SUMMARY_WIDTH - tag.len());
                format!("{tag}{body}")
            }
            BlockKind::Blob { .. } => {
                self.as_text_or_placeholder()
            }
            BlockKind::ToolUse { name, input, .. } => {
                let tag = format!("[tool: {name}] ");
                let body = truncate_with_ellipsis(&input.to_string(), SUMMARY_WIDTH.saturating_sub(tag.len()));
                format!("{tag}{body}")
            }
            BlockKind::ToolResult { is_error, content, .. } => {
                let tag = if *is_error { "[tool error] " } else { "[tool result] " };
                let inner: String = content.iter().map(|b| match &b.kind {
                    BlockKind::Text { text } => text.as_str(),
                    _ => "",
                }).collect::<Vec<_>>().join(" ");
                let body = truncate_with_ellipsis(&inner, SUMMARY_WIDTH - tag.len());
                format!("{tag}{body}")
            }
            BlockKind::Error { message, .. } => {
                let tag = "[error] ";
                let body = truncate_with_ellipsis(message, SUMMARY_WIDTH - tag.len());
                format!("{tag}{body}")
            }
            BlockKind::Tools { tools } => {
                let tag = "[tools] ";
                let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
                let body = if names.is_empty() { "(none)".to_string() } else { names.join(", ") };
                format!("{tag}{}", truncate_with_ellipsis(&body, SUMMARY_WIDTH - tag.len()))
            }
            BlockKind::ServerCall { name, input, output, is_error } => {
                let tag = match (output, is_error) {
                    (_, true) => format!("[server error: {name}] "),
                    (Some(_), false) => format!("[server result: {name}] "),
                    (None, false) => format!("[server call: {name}] "),
                };
                let shown = output.as_ref().or(input.as_ref()).map(|v| v.to_string()).unwrap_or_default();
                let body = truncate_with_ellipsis(&shown, SUMMARY_WIDTH.saturating_sub(tag.len()));
                format!("{tag}{body}")
            }
            BlockKind::UnparsedBlock { original_json } => {
                let block_type = original_json.get("type").and_then(|t| t.as_str()).unwrap_or("untyped");
                format!("[unparsed {block_type} block]")
            }
        }
    }
}

/// The text of `blocks`, one string per run of adjacent text blocks, each
/// run's texts joined with nothing between them. A provider can split one
/// answer into many adjacent text blocks, so a reader of text reads runs.
pub fn text_runs(blocks: &[ContentBlock]) -> Vec<String> {
    let mut runs: Vec<String> = Vec::new();
    let mut run_open = false;
    for block in blocks {
        match &block.kind {
            BlockKind::Text { text } => {
                if run_open {
                    runs.last_mut().expect("an open run has a string").push_str(text);
                } else {
                    runs.push(text.clone());
                    run_open = true;
                }
            }
            _ => run_open = false,
        }
    }
    runs
}

/// A copy of `value` with every string longer than `max_chars` characters
/// cut to that length and marked with its full length. For showing API data
/// such as a fetched web page where its whole size does not fit.
pub fn shorten_long_strings(value: &serde_json::Value, max_chars: usize) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::String(s) => match s.char_indices().nth(max_chars) {
            None => value.clone(),
            Some((cut, _)) => {
                let total = s.chars().count();
                Value::String(format!("{}... [shortened from {total} characters]", &s[..cut]))
            }
        },
        Value::Array(items) => Value::Array(items.iter().map(|v| shorten_long_strings(v, max_chars)).collect()),
        Value::Object(fields) => Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), shorten_long_strings(v, max_chars))).collect(),
        ),
        other => other.clone(),
    }
}

/// Format a content block for full-content readMessage display. Facet
/// values are API data, often opaque and large, so a long value shows only
/// its size.
fn display_block(out: &mut String, block: &ContentBlock) {
    match &block.kind {
        BlockKind::Text { text } => {
            out.push_str("--- text ---\n");
            out.push_str(text);
            out.push('\n');
        }
        BlockKind::Thinking { thinking } => {
            out.push_str("--- thinking ---\n");
            out.push_str(thinking);
            out.push('\n');
        }
        BlockKind::Tools { tools } => {
            out.push_str("--- tools ---\n");
            if tools.is_empty() {
                out.push_str("(none)\n");
            }
            for t in tools {
                out.push_str(&format!("{}: {}\n", t.name, t.description));
            }
        }
        BlockKind::Blob { media_type, size, .. } => {
            out.push_str(&format!("--- attachment ({}, {}) ---\n", media_type, format_byte_size(*size)));
        }
        BlockKind::ToolUse { name, input, .. } => {
            out.push_str(&format!("--- tool_use: {} ---\n", name));
            out.push_str(&serde_json::to_string_pretty(input).unwrap_or_default());
            out.push('\n');
        }
        BlockKind::ToolResult { tool_use_id, content, is_error, .. } => {
            let label = if *is_error { "tool_error" } else { "tool_result" };
            out.push_str(&format!("--- {} (call {}) ---\n", label, tool_use_id));
            for inner in content {
                if let BlockKind::Text { text } = &inner.kind {
                    out.push_str(text);
                    out.push('\n');
                }
            }
        }
        BlockKind::Error { message, details } => {
            out.push_str(&format!("--- error ---\n{}\n", message));
            if let Some(d) = details {
                out.push_str(&format!("details: {}\n", serde_json::to_string_pretty(d).unwrap_or_default()));
            }
        }
        BlockKind::ServerCall { name, input, output, is_error } => {
            let label = if *is_error { "server_error" } else { "server_call" };
            out.push_str(&format!("--- {label}: {name} ---\n"));
            for (part, value) in [("input", input), ("output", output)] {
                if let Some(value) = value {
                    let shown = shorten_long_strings(value, MAX_SHOWN_SERVER_STRING_CHARS);
                    out.push_str(&format!("{part}: {}\n", serde_json::to_string_pretty(&shown).unwrap_or_default()));
                }
            }
        }
        BlockKind::UnparsedBlock { original_json } => {
            let block_type = original_json.get("type").and_then(|t| t.as_str()).unwrap_or("untyped");
            out.push_str(&format!("--- unparsed {block_type} block ({}) ---\n", format_byte_size(original_json.to_string().len() as u64)));
        }
    }
    match &block.meta {
        None => {}
        Some(serde_json::Value::Object(facets)) => {
            for (key, value) in facets {
                out.push_str(&format!("(facet {key}: {})\n", describe_facet(value)));
            }
        }
        Some(other) => {
            out.push_str(&format!("(meta that is not an object: {})\n", describe_facet_value(other)));
        }
    }
}

/// One facet on one line: each field with its value, or with only its size
/// when the value is long. Ids and model names show in full, while a token
/// such as a signature shows as its size.
fn describe_facet(facet: &serde_json::Value) -> String {
    match facet {
        serde_json::Value::Object(fields) => fields
            .iter()
            .map(|(name, value)| format!("{name} {}", describe_facet_value(value)))
            .collect::<Vec<_>>()
            .join(", "),
        other => describe_facet_value(other),
    }
}

fn describe_facet_value(value: &serde_json::Value) -> String {
    let json = value.to_string();
    if json.chars().count() <= MAX_SHOWN_FACET_VALUE_CHARS {
        json
    } else {
        format!("<{}>", format_byte_size(json.len() as u64))
    }
}

const MAX_SHOWN_FACET_VALUE_CHARS: usize = 160;

/// A server call's input and output show in full except for long strings,
/// such as the text of a fetched page.
const MAX_SHOWN_SERVER_STRING_CHARS: usize = 500;

fn format_byte_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{}B", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

/// The single source of truth for how a blob renders as text when its
/// bytes can't be carried. `pub(crate)` so providers reuse the exact same
/// wording at their flatten sites. Example output:
/// `[attachment audio/mpeg "clip.mp3", 3.2MB]`.
pub(crate) fn blob_placeholder(media_type: &str, name: Option<&str>, size: u64) -> String {
    match name {
        Some(name) => format!("[attachment {} \"{}\", {}]", media_type, name, format_byte_size(size)),
        None => format!("[attachment {}, {}]", media_type, format_byte_size(size)),
    }
}

// -- Tool pair analysis --

/// Compute which tool call IDs form complete call+result pairs in a message list.
///
/// A ToolUse block in message N depends on a ToolResult block in message N+1.
/// When messages are cherry-picked or forwarded across provider boundaries,
/// these pairs can be split. Provider projection layers use this to decide
/// which tool blocks can be emitted as structured protocol and which must
/// be demoted or skipped.
pub fn complete_tool_pairs<'a>(messages: &'a [Message]) -> HashSet<&'a str> {
    let mut calls = HashSet::new();
    let mut results = HashSet::new();

    for msg in messages {
        for block in &msg.content {
            match &block.kind {
                BlockKind::ToolUse { id, .. } => { calls.insert(id.as_str()); }
                BlockKind::ToolResult { tool_use_id, .. } => { results.insert(tool_use_id.as_str()); }
                _ => {}
            }
        }
    }

    calls.intersection(&results).copied().collect()
}

/// The tool set in force at the end of a message list: the tools of the last
/// [`BlockKind::Tools`] block in list order, or none when no message
/// declares any. Each declaration states the whole set, so this is a lookup,
/// not an accumulation. Providers send this set to a model that takes tools
/// only at the head of a request; the agent loop compares it with its
/// executable set to decide whether to declare again.
pub fn declared_tools(messages: &[Message]) -> Vec<crate::tool::ToolSchema> {
    messages
        .iter()
        .rev()
        .flat_map(|m| m.content.iter().rev())
        .find_map(|b| match &b.kind {
            BlockKind::Tools { tools } => Some(tools.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

/// An immutable object: an ordered list of message references, parent
/// links, and metadata. The fundamental unit of the system alongside
/// Message.
///
/// Resolved against the pool, `messages` gives you `Vec<Message>` --
/// what you hand to the LLM. Parent links form a DAG. A session is
/// just a pointer to a context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Context {
    pub id: ContextId,
    pub messages: Vec<MessageId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parents: Vec<ContextId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

impl Context {
    /// Build a new context with a freshly minted id.
    pub fn new(
        messages: Vec<MessageId>,
        parents: Vec<ContextId>,
        meta: Option<serde_json::Value>,
    ) -> Self {
        Self { id: ContextId::generate(), messages, parents, meta }
    }
}

/// A named mutable pointer to a context. Refs are the branch analog:
/// where a message/context is immutable content, a ref is a moving
/// target you point at whatever context is "current". The application
/// decides what "current" means.
///
/// Refs are the minimum viable pointer. Application state -- display
/// name, cwd, parent ref, host -- lives in `meta` via facets. This keeps
/// the primitive neutral: chat, memory banks, and whatever comes next all
/// attach their own typed payloads without touching core. The ref's
/// creation and last-write wall-clocks are not application state -- the
/// store stamps them and the pool exposes them (`Pool::ref_created_at`,
/// `Pool::ref_ts`), so they stay off the struct.
///
/// On disk, every write appends a full snapshot line. Last line per
/// RefId wins on load.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ref {
    pub id: RefId,
    pub head: ContextId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

impl Ref {
    /// Build a new ref with a freshly minted id.
    pub fn new(head: ContextId, meta: Option<serde_json::Value>) -> Self {
        Self { id: RefId::generate(), head, meta }
    }

    /// Build a ref with a caller-chosen id rather than a minted one. Used
    /// when the id must be known before the ref is written -- e.g. naming
    /// a storage segment after it.
    pub fn with_id(id: RefId, head: ContextId) -> Self {
        Self { id, head, meta: None }
    }

    /// Swap the head pointer, keeping id and meta unchanged. Useful in
    /// read-modify-write update flows: `store.get_ref(&id)?.with_head(ctx)`.
    pub fn with_head(mut self, head: ContextId) -> Self {
        self.head = head;
        self
    }

    /// Attach or replace a facet payload.
    pub fn with_facet<F: Facet>(mut self, f: &F) -> Result<Self, serde_json::Error> {
        self.set_facet(f)?;
        Ok(self)
    }
}

/// Typed access layer over `meta`. A facet is a strongly-typed payload
/// an application attaches under its own key -- ri-core never knows or
/// cares what's in there.
///
/// Keys form private namespaces owned by the defining crate. Two
/// applications can attach independent facets to the same atom without
/// negotiating with each other.
pub trait Facet: Serialize + DeserializeOwned + Sized {
    /// Key under `meta` where this facet's data lives.
    const KEY: &'static str;
}

/// Atoms that carry an optional `meta` payload. Messages, content blocks,
/// contexts, and refs all qualify; typed facet access is via `facet::<F>()`
/// / `set_facet`.
///
/// The `meta` shape on disk is an open JSON object. Facet extraction
/// returns `Option<Result<F, _>>`: outer `None` means the facet key
/// isn't present; `Some(Err)` means the key is present but can't be
/// parsed as `F` (a canary worth surfacing rather than swallowing).
pub trait HasMeta {
    fn meta(&self) -> Option<&serde_json::Value>;
    fn meta_mut(&mut self) -> &mut Option<serde_json::Value>;

    /// Pull a facet out of meta. Returns `None` if the key isn't
    /// present; `Some(Err)` if the key is present but malformed.
    fn facet<F: Facet>(&self) -> Option<Result<F, serde_json::Error>> {
        let v = self.meta()?.get(F::KEY)?;
        Some(serde_json::from_value(v.clone()))
    }

    /// Store a facet under its key, replacing any previous value at
    /// that key. Other keys are preserved.
    fn set_facet<F: Facet>(&mut self, f: &F) -> Result<(), serde_json::Error> {
        let value = serde_json::to_value(f)?;
        let meta = self.meta_mut();
        match meta {
            Some(serde_json::Value::Object(map)) => {
                map.insert(F::KEY.to_string(), value);
            }
            _ => {
                let mut map = serde_json::Map::new();
                map.insert(F::KEY.to_string(), value);
                *meta = Some(serde_json::Value::Object(map));
            }
        }
        Ok(())
    }

    /// Drop a facet's key from meta. The delete half of the facet
    /// vocabulary, paired with `set_facet`: an application unsets a
    /// facet without reaching through `meta_mut` and re-encoding meta's
    /// physical shape itself. Other keys are preserved; a missing key
    /// (or absent / non-object meta) is a no-op.
    fn remove_facet<F: Facet>(&mut self) {
        if let Some(serde_json::Value::Object(map)) = self.meta_mut() {
            map.remove(F::KEY);
        }
    }
}

impl HasMeta for Message {
    fn meta(&self) -> Option<&serde_json::Value> { self.meta.as_ref() }
    fn meta_mut(&mut self) -> &mut Option<serde_json::Value> { &mut self.meta }
}

impl HasMeta for ContentBlock {
    fn meta(&self) -> Option<&serde_json::Value> { self.meta.as_ref() }
    fn meta_mut(&mut self) -> &mut Option<serde_json::Value> { &mut self.meta }
}

impl HasMeta for Context {
    fn meta(&self) -> Option<&serde_json::Value> { self.meta.as_ref() }
    fn meta_mut(&mut self) -> &mut Option<serde_json::Value> { &mut self.meta }
}

impl HasMeta for Ref {
    fn meta(&self) -> Option<&serde_json::Value> { self.meta.as_ref() }
    fn meta_mut(&mut self) -> &mut Option<serde_json::Value> { &mut self.meta }
}

// -- Supporting types --

/// Token usage from one turn.
///
/// A turn is usually one request. When the API pauses a turn and the
/// provider continues it with further requests, the turn's usage is one
/// record: the input and cache counts are those of the last request's
/// prompt, which holds every earlier request's prompt and output, and the
/// output count is the sum over every request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    /// Raw provider-specific usage data for debug display.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extras: Option<serde_json::Value>,
}

/// Why the model stopped producing a reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The model finished its turn, possibly with tool calls for the harness
    /// to run.
    EndTurn,
    /// The reply ended while the API had a long turn paused, so the reply is
    /// the turn as far as it went. A provider that continues paused turns
    /// reports this only when it stopped continuing.
    PauseTurn,
    /// The reply reached the output token limit and is cut off.
    MaxTokens,
    /// The model or the API declined to answer.
    Refusal,
    /// A reason this version does not know; the API's own word is kept.
    Unrecognized(String),
}

/// Build the body shared by all type-prefixed object IDs: `{YYMM}_{12 hex}`.
///
/// The two-digit year + month prefix gives temporal context at a glance.
/// Twelve hex characters (48 bits of randomness) are collision-safe to
/// well beyond 200k objects per month.
fn gen_obj_body() -> String {
    let now = chrono::Utc::now();
    let hex = &Uuid::new_v4().simple().to_string()[..12];
    format!("{}_{}", now.format("%y%m"), hex)
}

// Summarization helpers (private)

/// Target width for single-block summaries. Tagged blocks subtract their
/// prefix length from this budget so the total stays consistent.
const SUMMARY_WIDTH: usize = 150;

/// Summarize a message's blocks within `budget` characters. A run of
/// adjacent text blocks summarizes as one text, because a provider can split
/// one answer into many adjacent text blocks.
fn summarize_blocks(blocks: &[ContentBlock], budget: usize) -> String {
    let mut summaries: Vec<String> = Vec::new();
    let mut text_run: Option<String> = None;
    for block in blocks {
        match &block.kind {
            BlockKind::Text { text } => text_run.get_or_insert_with(String::new).push_str(text),
            _ => {
                if let Some(run) = text_run.take() {
                    summaries.push(truncate_with_ellipsis(&run, SUMMARY_WIDTH));
                }
                summaries.push(block.summarize());
            }
        }
    }
    if let Some(run) = text_run {
        summaries.push(truncate_with_ellipsis(&run, SUMMARY_WIDTH));
    }
    if summaries.len() == 1 {
        return truncate_with_ellipsis(&summaries[0], budget);
    }
    let separator_cost = (summaries.len() - 1) * 3;
    let per_block = budget.saturating_sub(separator_cost) / summaries.len();
    let parts: Vec<String> = summaries.iter().map(|s| truncate_with_ellipsis(s, per_block)).collect();
    parts.join(" | ")
}

fn truncate_with_ellipsis(s: &str, max_chars: usize) -> String {
    let s = s.trim();
    // Fast path: for ASCII strings, byte length == char count.
    if s.len() <= max_chars && s.is_ascii() {
        return s.to_string();
    }
    let char_count = s.chars().count();
    if char_count <= max_chars {
        return s.to_string();
    }
    let cut: String = s.chars().take(max_chars).collect();
    // Search the last 30 chars for a space to break at, avoiding mid-word cuts.
    const WORD_BREAK_WINDOW: usize = 30;
    let search_start = cut.char_indices()
        .rev()
        .nth(WORD_BREAK_WINDOW - 1)
        .map_or(0, |(i, _)| i);
    if let Some(pos) = cut[search_start..].rfind(' ') {
        format!("{}...", &cut[..search_start + pos])
    } else {
        format!("{}...", cut)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct ProviderFacet {
        signature: String,
    }

    impl Facet for ProviderFacet {
        const KEY: &'static str = "some-api";
    }

    #[test]
    fn message_lines_from_before_and_after_block_meta() {
        let line = r#"{"id":"msg_a","role":"assistant","content":[{"type":"text","text":"hi"},{"type":"tool_use","id":"t1","name":"read","input":{"path":"a"}}]}"#;
        let message: Message = serde_json::from_str(line).unwrap();
        assert_eq!(serde_json::to_string(&message).unwrap(), line, "a block without meta keeps the form it had before blocks carried meta");

        let mut block = ContentBlock::thinking("");
        block.set_facet(&ProviderFacet { signature: "sig".into() }).unwrap();
        let stored = serde_json::to_string(&block).unwrap();
        assert_eq!(stored, r#"{"type":"thinking","thinking":"","meta":{"some-api":{"signature":"sig"}}}"#);
        let loaded: ContentBlock = serde_json::from_str(&stored).unwrap();
        assert_eq!(loaded.facet::<ProviderFacet>().unwrap().unwrap(), ProviderFacet { signature: "sig".into() });

        let old_shape = json!({"type": "thinking", "thinking": "t", "replay": {"type": "signature", "value": "s"}, "model": "m"});
        let loaded: ContentBlock = serde_json::from_value(old_shape).unwrap();
        assert!(matches!(&loaded.kind, BlockKind::Thinking { thinking } if thinking == "t"));
        assert!(loaded.meta.is_none(), "fields of the old shape load as nothing");

        for unreadable in [json!({"type": "future_type", "data": 1}), json!({"type": "text"}), json!({"type": "text", "text": 42})] {
            assert!(serde_json::from_value::<ContentBlock>(unreadable.clone()).is_err(), "{unreadable} parsed");
        }

        let call: ContentBlock = BlockKind::ServerCall { name: "web_search".into(), input: Some(json!({"query": "q"})), output: None, is_error: false }.into();
        assert_eq!(serde_json::to_string(&call).unwrap(), r#"{"type":"server_call","name":"web_search","input":{"query":"q"},"is_error":false}"#);
        let unparsed: ContentBlock = BlockKind::UnparsedBlock { original_json: json!({"type": "future_type"}) }.into();
        assert_eq!(serde_json::to_string(&unparsed).unwrap(), r#"{"type":"unparsed_block","original_json":{"type":"future_type"}}"#);
        assert_eq!(serde_json::to_value(StopReason::Unrecognized("x".into())).unwrap(), json!({"unrecognized": "x"}));
    }

    #[test]
    fn answer_split_around_citations_with_a_fetched_page() {
        let page = "word ".repeat(400);
        let message = Message::new(Role::Assistant, vec![
            BlockKind::ServerCall { name: "web_fetch".into(), input: Some(json!({"url": "u"})), output: Some(json!({"text": page})), is_error: false }.into(),
            ContentBlock::text("Rust is "),
            ContentBlock::text("a language"),
            ContentBlock::text("."),
            BlockKind::ServerCall { name: "web_search".into(), input: Some(json!({"query": "q"})), output: None, is_error: false }.into(),
            ContentBlock::text("See above."),
        ], None);
        assert_eq!(text_runs(&message.content), vec!["Rust is a language.", "See above."]);
        let summary = message.summarize();
        assert!(summary.contains(" | Rust is a language. | "), "{summary}");
        let display = message.display();
        assert!(display.contains("[shortened from 2000 characters]"), "{display}");
        assert!(display.len() < 1000, "{display}");
    }
}
