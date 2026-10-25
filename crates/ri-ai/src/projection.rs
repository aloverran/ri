//! The pieces of projecting a context onto a provider request that every
//! provider shares: where the system prompt ends, how a system message reads
//! when the model takes no system role, how a foreign thinking block or server
//! call reads as text, how another API's split text reads as one text, and how
//! a block's facet is read.
//!
//! A provider owns the rest of its projection, because the rest is its wire
//! format: which role a message takes, which blocks are protocol, which
//! facet fields it can send back.

use std::borrow::Cow;

use serde_json::Value;

use ri::{BlockKind, ContentBlock, Facet, HasMeta, Message, MessageId, Role};

/// The longest string a server call keeps when it reads as text. A fetched
/// page or a search result can run to hundreds of thousands of characters,
/// and a model that did not make the call needs its gist, not all of it.
const MAX_SERVER_CALL_STRING_CHARS_AS_TEXT: usize = 20_000;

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

/// How a server call reads for a model whose API did not run it: the call,
/// its result, or both as labeled lines of JSON, with every string longer
/// than 20,000 characters shortened. The label tells the model that the
/// assistant's API ran the call, not the model itself.
pub fn server_call_as_text(name: &str, input: Option<&Value>, output: Option<&Value>, is_error: bool) -> String {
    let shown = |v: &Value| ri::shorten_long_strings(v, MAX_SERVER_CALL_STRING_CHARS_AS_TEXT).to_string();
    let mut lines = Vec::new();
    if let Some(input) = input {
        lines.push(format!("[server call: {name}] {}", shown(input)));
    }
    match (output, is_error) {
        (Some(output), true) => lines.push(format!("[server error: {name}] {}", shown(output))),
        (None, true) => lines.push(format!("[server error: {name}]")),
        (Some(output), false) => lines.push(format!("[server result: {name}] {}", shown(output))),
        (None, false) if lines.is_empty() => lines.push(format!("[server call: {name}]")),
        (None, false) => {}
    }
    lines.join("\n")
}

/// The blocks of a message as they go to an API other than the one that split
/// its text, each paired with the index of its first block in the message.
///
/// An API may split one answer into many adjacent text blocks, as Anthropic
/// does around each citation, some holding only a space. Another API would
/// read each block as a separate text, and would lose the blank ones. So in
/// an assistant message, each run of adjacent text blocks without an `F`
/// facet becomes one text block without meta, its texts run together. A run
/// of one block, and every other block, stays as it is.
pub fn join_foreign_text_runs<F: Facet>(message: &Message) -> Vec<(usize, Cow<'_, ContentBlock>)> {
    let joins = |block: &ContentBlock| {
        message.role == Role::Assistant
            && matches!(block.kind, BlockKind::Text { .. })
            && block.meta.as_ref().and_then(|meta| meta.get(F::KEY)).is_none()
    };
    let mut joined: Vec<(usize, Cow<'_, ContentBlock>)> = Vec::new();
    let mut previous_joins = false;
    for (block_index, block) in message.content.iter().enumerate() {
        let block_joins = joins(block);
        match joined.last_mut() {
            Some((_, run)) if block_joins && previous_joins => {
                let run = run.to_mut();
                run.meta = None;
                if let (BlockKind::Text { text: run_text }, BlockKind::Text { text }) = (&mut run.kind, &block.kind) {
                    run_text.push_str(text);
                }
            }
            _ => joined.push((block_index, Cow::Borrowed(block))),
        }
        previous_joins = block_joins;
    }
    joined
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use serde_json::json;

    #[derive(Serialize, Deserialize)]
    struct TargetFacet {
        signature: String,
    }

    impl Facet for TargetFacet {
        const KEY: &'static str = "target-api";
    }

    fn block_with_meta(kind: BlockKind, meta: Value) -> ContentBlock {
        let mut block = ContentBlock::from(kind);
        block.meta = Some(meta);
        block
    }

    #[test]
    fn cited_answer_with_a_search_sent_to_another_api() {
        let page = "word ".repeat(6_000);
        let answer = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::text("Rust is "),
                block_with_meta(
                    BlockKind::Text { text: "memory safe".into() },
                    json!({ "citations": [{ "cited_text": "safe", "url": "https://rust-lang.org" }] }),
                ),
                ContentBlock::text(" "),
                ContentBlock::text("and fast."),
                BlockKind::ServerCall {
                    name: "web_fetch".into(),
                    input: Some(json!({ "url": "https://rust-lang.org" })),
                    output: Some(json!({ "page": page })),
                    is_error: false,
                }
                .into(),
                block_with_meta(BlockKind::Text { text: "Signed.".into() }, json!({ "target-api": { "signature": "c2ln" } })),
                ContentBlock::text("After."),
                ContentBlock::text(" More."),
            ],
            None,
        );

        let joined = join_foreign_text_runs::<TargetFacet>(&answer);
        let shown: Vec<(usize, &BlockKind, bool)> =
            joined.iter().map(|(i, b)| (*i, &b.kind, b.meta.is_some())).collect();
        assert_eq!(shown.len(), 4);
        assert_eq!(shown[0], (0, &BlockKind::Text { text: "Rust is memory safe and fast.".into() }, false));
        assert!(matches!(shown[1], (4, BlockKind::ServerCall { .. }, false)));
        assert_eq!(shown[2], (5, &BlockKind::Text { text: "Signed.".into() }, true));
        assert_eq!(shown[3], (6, &BlockKind::Text { text: "After. More.".into() }, false));

        let question = Message::new(Role::User, answer.content[..4].to_vec(), None);
        assert_eq!(join_foreign_text_runs::<TargetFacet>(&question).len(), 4);

        let BlockKind::ServerCall { name, input, output, is_error } = &answer.content[4].kind else { unreachable!() };
        let text = server_call_as_text(name, input.as_ref(), output.as_ref(), *is_error);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], r#"[server call: web_fetch] {"url":"https://rust-lang.org"}"#);
        assert!(lines[1].starts_with(r#"[server result: web_fetch] {"page":"word word"#));
        assert!(lines[1].ends_with(r#"... [shortened from 30000 characters]"}"#));
        assert_eq!(server_call_as_text("web_search", None, Some(&json!("too_many_requests")), true), r#"[server error: web_search] "too_many_requests""#);
    }
}
