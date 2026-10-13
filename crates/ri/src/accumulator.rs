//! Accumulates StreamEvents into ContentBlocks.
//!
//! Pure state machine with no I/O. Feed it stream events as they arrive;
//! call finish() when the stream ends to get the completed content blocks,
//! the usage, and every deviation the provider reported.

use std::collections::HashMap;

use crate::model::{ContentBlock, Usage};
use crate::provider::Deviation;
use crate::stream::StreamEvent;

/// In-progress tool call being assembled from streaming deltas.
struct PendingToolCall {
    name: String,
    json_buf: String,
}

/// Accumulates streaming LLM events into completed content blocks.
///
/// Used internally by `ri_ai::Turn`, but also available directly for
/// custom streaming scenarios that bypass `Turn`.
pub struct StreamAccumulator {
    /// The id of the model answering. Stamped on every thinking block, so the
    /// block records its producer and a later request can tell whether the
    /// replay token is meaningful to the model it goes to.
    model: String,
    text_buf: String,
    thinking_buf: String,
    tool_calls: HashMap<String, PendingToolCall>,
    content: Vec<ContentBlock>,
    usage: Option<Usage>,
    deviations: Vec<Deviation>,
}

/// A finished turn: the assistant content, the token usage the provider
/// reported, and every place the model did not read the context as written.
pub struct Reply {
    pub content: Vec<ContentBlock>,
    pub usage: Option<Usage>,
    pub deviations: Vec<Deviation>,
}

impl StreamAccumulator {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            text_buf: String::new(),
            thinking_buf: String::new(),
            tool_calls: HashMap::new(),
            content: Vec::new(),
            usage: None,
            deviations: Vec::new(),
        }
    }

    /// Feed a stream event into the accumulator.
    pub fn feed(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::TextStart => { self.text_buf.clear(); }
            StreamEvent::TextDelta(d) => { self.text_buf.push_str(d); }
            StreamEvent::TextEnd { sig } => {
                // Gemini can put a turn's `thoughtSignature` on a text part
                // with no visible text, so a signed empty block is kept: it
                // is the only replay token for that turn's reasoning.
                if !self.text_buf.is_empty() || sig.is_some() {
                    self.content.push(ContentBlock::Text {
                        text: std::mem::take(&mut self.text_buf),
                        sig: sig.clone(),
                    });
                }
            }
            StreamEvent::ThinkingStart => { self.thinking_buf.clear(); }
            StreamEvent::ThinkingDelta(d) => { self.thinking_buf.push_str(d); }
            StreamEvent::ThinkingEnd { replay } => {
                // A thinking block holds two payloads: the readable text and
                // the replay token. Either alone is enough to keep the block.
                // An OpenAI reasoning item often arrives with encrypted
                // content and no summary, and a Claude block with display
                // omitted arrives with a signature and no text. Dropping
                // either loses that reasoning on every later turn.
                if !self.thinking_buf.is_empty() || replay.is_some() {
                    self.content.push(ContentBlock::Thinking {
                        thinking: std::mem::take(&mut self.thinking_buf),
                        replay: replay.clone(),
                        model: Some(self.model.clone()),
                    });
                }
            }
            StreamEvent::ToolCallStart { id, name } => {
                self.tool_calls.insert(id.clone(), PendingToolCall {
                    name: name.clone(),
                    json_buf: String::new(),
                });
            }
            StreamEvent::ToolCallDelta { id, json_fragment } => {
                if let Some(tc) = self.tool_calls.get_mut(id) {
                    tc.json_buf.push_str(json_fragment);
                }
            }
            StreamEvent::ToolCallEnd { id, sig } => {
                if let Some(tc) = self.tool_calls.remove(id) {
                    let input: serde_json::Value = serde_json::from_str(&tc.json_buf)
                        .unwrap_or_else(|_| serde_json::json!({
                            "error": "Invalid JSON from model",
                            "partial": tc.json_buf,
                        }));
                    self.content.push(ContentBlock::ToolUse {
                        id: id.clone(),
                        name: tc.name,
                        input,
                        sig: sig.clone(),
                    });
                }
            }
            StreamEvent::Deviation(d) => { self.deviations.push(d.clone()); }
            StreamEvent::Usage(u) => { self.usage = Some(u.clone()); }
            StreamEvent::Error(e) => {
                self.content.push(ContentBlock::error(e));
            }
            StreamEvent::Done => {}
        }
    }

    /// Consume the accumulator, flushing any incomplete buffers, and return
    /// the finished reply.
    pub fn finish(mut self) -> Reply {
        if !self.text_buf.is_empty() {
            self.content.push(ContentBlock::text(self.text_buf));
        }
        if !self.thinking_buf.is_empty() {
            self.content.push(ContentBlock::Thinking {
                thinking: self.thinking_buf,
                replay: None,
                model: Some(self.model.clone()),
            });
        }
        for (id, tc) in self.tool_calls {
            let input = serde_json::from_str(&tc.json_buf)
                .unwrap_or_else(|_| serde_json::json!({
                    "error": "Interrupted",
                    "partial": tc.json_buf,
                }));
            self.content.push(ContentBlock::tool_use(id, tc.name, input));
        }
        Reply { content: self.content, usage: self.usage, deviations: self.deviations }
    }
}
