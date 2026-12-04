//! Where a message list can be cut. A cut keeps a prefix of the list,
//! through a named last message, and never ends that prefix between a tool
//! call and the results that answer it.

use ri::{BlockKind, Message, MessageId, Pool};

/// Why a cut cannot be placed at the named message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutError {
    /// The message is not in the list.
    NotFound,
    /// The message occurs more than once, so the list has no single place
    /// to cut.
    Ambiguous { occurrences: usize },
}

/// The index of the last message a cut at `last_kept_message_id` keeps, so
/// the kept prefix is `messages[..=index]`.
///
/// The cut starts at the named message and moves forward while the next
/// message answers a tool call in the current one. Providers send tool
/// protocol only for complete pairs (`ri::complete_tool_pairs`), so a call
/// kept without its results would reach the model as text. A call whose
/// results never reached the next message, such as a cancelled run's, splits
/// nothing and moves nothing.
pub fn find_last_kept_index(
    pool: &Pool,
    messages: &[MessageId],
    last_kept_message_id: &MessageId,
) -> Result<usize, CutError> {
    let mut positions = (0..messages.len()).filter(|&index| &messages[index] == last_kept_message_id);
    let named_index = positions.next().ok_or(CutError::NotFound)?;
    let later_occurrences = positions.count();
    if later_occurrences > 0 {
        return Err(CutError::Ambiguous { occurrences: later_occurrences + 1 });
    }

    let mut last_kept_index = named_index;
    while let (Some(current_message_id), Some(next_message_id)) =
        (messages.get(last_kept_index), messages.get(last_kept_index + 1))
    {
        let (Some(current_message), Some(next_message)) =
            (pool.get_message(current_message_id), pool.get_message(next_message_id))
        else {
            tracing::warn!(
                "cut stays after message [{}]: [{}] or [{}] is missing from the pool, so the cut \
                 cannot tell whether it splits a tool call from its result",
                current_message_id, current_message_id, next_message_id
            );
            break;
        };
        if !answers_tool_call(&next_message, &current_message) {
            break;
        }
        last_kept_index += 1;
    }
    if last_kept_index != named_index {
        tracing::info!(
            "cut moved forward {} message(s) so tool call/result pairs stay together",
            last_kept_index - named_index
        );
    }
    Ok(last_kept_index)
}

/// Whether `next` holds a result answering a tool call in `current`.
fn answers_tool_call(next: &Message, current: &Message) -> bool {
    next.content.iter().any(|block| match &block.kind {
        BlockKind::ToolResult { tool_use_id, .. } => current.content.iter().any(|call| {
            matches!(&call.kind, BlockKind::ToolUse { id, .. } if id == tool_use_id)
        }),
        _ => false,
    })
}
