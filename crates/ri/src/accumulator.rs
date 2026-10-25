//! Accumulates StreamEvents into a finished reply.
//!
//! Pure state machine with no I/O. Feed it stream events as they arrive;
//! call finish() when the stream ends to get the completed content blocks,
//! the usage, and every deviation the provider reported.

use crate::model::{BlockKind, ContentBlock, StopReason, Usage};
use crate::provider::Deviation;
use crate::stream::StreamEvent;

/// Accumulates streaming LLM events into a finished reply.
///
/// The provider builds each finished block and sends it in a `BlockEnd`, so
/// the accumulator collects those in order. A text or thinking block with no
/// text and no meta holds nothing, so the accumulator leaves it out. It
/// follows the Start and Delta events only to keep a partial block, for a
/// stream that ends before the provider finishes the block it was sending.
///
/// Used internally by `ri_ai::Turn`, but also available directly for
/// custom streaming scenarios that bypass `Turn`.
#[derive(Default)]
pub struct StreamAccumulator {
    partial_block: Option<PartialBlock>,
    content: Vec<ContentBlock>,
    usage: Option<Usage>,
    stop_reason: Option<StopReason>,
    deviations: Vec<Deviation>,
}

/// A finished turn: the assistant content, the token usage the provider
/// reported, why the model stopped, and every place the model did not read
/// the context as written. `stop_reason` is `None` when the stream ended
/// before the provider named a reason.
pub struct Reply {
    pub content: Vec<ContentBlock>,
    pub usage: Option<Usage>,
    pub stop_reason: Option<StopReason>,
    pub deviations: Vec<Deviation>,
}

/// The block the deltas are filling, as far as it streamed.
enum PartialBlock {
    Text(String),
    Thinking(String),
    ToolCall { id: String, name: String, arguments: String },
}

impl StreamAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a stream event into the accumulator.
    pub fn feed(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::TextStart => self.open_partial_block(PartialBlock::Text(String::new())),
            StreamEvent::ThinkingStart => self.open_partial_block(PartialBlock::Thinking(String::new())),
            StreamEvent::ToolCallStart { id, name } => self.open_partial_block(PartialBlock::ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: String::new(),
            }),
            StreamEvent::TextDelta(delta)
            | StreamEvent::ThinkingDelta(delta)
            | StreamEvent::ToolCallDelta { json_fragment: delta, .. } => self.append_to_partial_block(delta),
            StreamEvent::BlockEnd(block) => {
                self.partial_block = None;
                let holds_nothing = block.meta.is_none()
                    && matches!(&block.kind, BlockKind::Text { text } | BlockKind::Thinking { thinking: text } if text.is_empty());
                if !holds_nothing {
                    self.content.push(block.clone());
                }
            }
            StreamEvent::Deviation(d) => self.deviations.push(d.clone()),
            StreamEvent::Usage(u) => self.usage = Some(u.clone()),
            StreamEvent::StopReason(reason) => {
                self.close_partial_block();
                self.stop_reason = Some(reason.clone());
            }
            StreamEvent::Error(e) => {
                self.close_partial_block();
                self.content.push(ContentBlock::error(e));
            }
            StreamEvent::Done => {}
        }
    }

    /// Consume the accumulator, keeping any block the stream broke inside,
    /// and return the finished reply.
    pub fn finish(mut self) -> Reply {
        self.close_partial_block();
        Reply { content: self.content, usage: self.usage, stop_reason: self.stop_reason, deviations: self.deviations }
    }

    fn open_partial_block(&mut self, block: PartialBlock) {
        if self.partial_block.is_some() {
            tracing::error!(
                "A stream opened a block while another was still open. Providers stream one block at a \
                 time, so the open block's partial content is lost if the stream breaks."
            );
        }
        self.partial_block = Some(block);
    }

    fn append_to_partial_block(&mut self, delta: &str) {
        match &mut self.partial_block {
            Some(PartialBlock::Text(buf) | PartialBlock::Thinking(buf) | PartialBlock::ToolCall { arguments: buf, .. }) => {
                buf.push_str(delta);
            }
            None => tracing::error!(
                "A stream delta arrived with no block open, so it is kept only in the provider's finished \
                 block. Providers open each block with a start event before its deltas."
            ),
        }
    }

    /// Keep what a broken stream left of the block it was sending. Text and
    /// thinking keep what streamed, with no facets. A tool call becomes an
    /// error block holding its arguments as far as they streamed: the model
    /// never finished the call, so it must not run.
    fn close_partial_block(&mut self) {
        let block = match self.partial_block.take() {
            None => return,
            Some(PartialBlock::Text(text)) if !text.is_empty() => ContentBlock::text(text),
            Some(PartialBlock::Thinking(thinking)) if !thinking.is_empty() => ContentBlock::thinking(thinking),
            Some(PartialBlock::Text(_) | PartialBlock::Thinking(_)) => return,
            Some(PartialBlock::ToolCall { id, name, arguments }) => ContentBlock::error_for_unfinished_tool_call(id, name, arguments),
        };
        self.content.push(block);
    }
}
