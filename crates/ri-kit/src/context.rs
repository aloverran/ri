//! The two amendments every harness loop makes to a resolved context before
//! it hands the messages to a provider, kept here so ri-web and ri-cli make
//! them the same way.

use ri::{ContentBlock, Message, Role, ToolSchema};

/// The message that declares a loop's executable tool set: a `Role::System`
/// message holding one `ContentBlock::Tools`, or `None` when the context
/// already declares exactly these tools. The caller appends and persists the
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

/// Fill the producer of every thinking block that has none from the message's
/// `meta.model`, the id every loop records on the assistant messages it
/// writes. Blocks written before `ContentBlock::Thinking` carried a `model`
/// rely on this before a provider decides whether their replay token can go
/// back to the model.
pub fn fill_missing_thinking_models_from_meta(messages: &mut [Message]) {
    for message in messages.iter_mut() {
        let Some(model) = message
            .meta
            .as_ref()
            .and_then(|m| m.get("model"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
        else {
            continue;
        };
        for block in &mut message.content {
            if let ContentBlock::Thinking { model: producer @ None, .. } = block {
                *producer = Some(model.clone());
            }
        }
    }
}
