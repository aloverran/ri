//! The pieces of projecting a context onto a provider request that every
//! provider shares: where the system prompt ends, how a system message reads
//! when the model takes no system role, how a foreign thinking block reads as
//! text, and how a block's facet is read.
//!
//! A provider owns the rest of its projection, because the rest is its wire
//! format: which role a message takes, which blocks are protocol, which
//! facet fields it can send back.

use ri::{BlockKind, ContentBlock, Facet, HasMeta, Message, MessageId, Role};

/// Split a message list into the leading run of `Role::System` messages and
/// everything after it. The leading run is the request's system prompt; a
/// system message after it is positional.
pub fn split_leading_system(messages: &[Message]) -> (&[Message], &[Message]) {
    let end = messages.iter().position(|m| m.role != Role::System).unwrap_or(messages.len());
    messages.split_at(end)
}

/// The text of a run of messages: every non-blank text block, in order,
/// joined with blank lines. Blank blocks are left out because Claude rejects
/// a text block without non-whitespace content.
pub fn joined_text(messages: &[Message]) -> String {
    let parts: Vec<&str> = messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|b| match &b.kind {
            BlockKind::Text { text } if !text.trim().is_empty() => Some(text.as_str()),
            _ => None,
        })
        .collect();
    parts.join("\n\n")
}

/// Wrap a system message's text for a model that takes no system role, so
/// it goes as user text that still names the authority it carried and the
/// model can tell an operator instruction from the end user's prose.
pub fn wrap_in_system_message(text: &str) -> String {
    format!("<system-message>\n{}\n</system-message>", text.trim())
}

/// How a thinking block reads when its provider facet cannot go to this model:
/// the summary as labeled text, or nothing when there is no summary. The
/// label stops the model from reading the summary as its own prose.
pub fn thinking_as_text(thinking: &str) -> Option<String> {
    let text = thinking.trim();
    if text.is_empty() {
        None
    } else {
        Some(format!("[thinking: {}]", text))
    }
}

/// The role a message takes on the wire. Providers put tool results in the
/// user turn, so an assistant-role message that carries one is a user turn.
pub fn wire_role(message: &Message) -> Role {
    let carries_result = message
        .content
        .iter()
        .any(|b| matches!(b.kind, BlockKind::ToolResult { .. }));
    if carries_result { Role::User } else { message.role }
}

/// A facet of one block in a context message, read for projection. A facet
/// that does not parse reads as absent, so the block goes as it would to a
/// model without that facet. The warning names the message and the block,
/// because only a bug or an old format writes such a facet.
pub fn read_facet<F: Facet>(block: &ContentBlock, message: &MessageId, block_index: usize) -> Option<F> {
    match block.facet::<F>()? {
        Ok(facet) => Some(facet),
        Err(e) => {
            tracing::warn!(
                "Block [{}] of message [{}] has a [{}] facet that does not parse, so the block goes without it: {}",
                block_index, message, F::KEY, e
            );
            None
        }
    }
}
