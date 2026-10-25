//! The amendment every harness loop makes to a resolved context before it
//! hands the messages to a provider, kept here so ri-web and ri-cli make it
//! the same way.

use ri::{ContentBlock, Message, Role, ToolSchema};

/// The message that declares a loop's executable tool set: a `Role::System`
/// message holding one `Tools` block, or `None` when the context already
/// declares exactly these tools. The caller appends and persists the
/// message, so the set is part of the context from that point on and every
/// later request replays it in place instead of rewriting the head of the
/// request.
pub fn create_tool_declaration(messages: &[Message], executable: &[ToolSchema]) -> Option<Message> {
    if ri::declared_tools(messages) == executable {
        return None;
    }
    Some(Message::new(
        Role::System,
        vec![ContentBlock::tools(executable.to_vec())],
        Some(serde_json::json!({ "kind": "tools" })),
    ))
}
