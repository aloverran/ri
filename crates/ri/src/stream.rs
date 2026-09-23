//! Streaming protocol for LLM responses.
//!
//! `StreamEvent` is the normalized incremental form of content blocks as they
//! arrive from a provider. A TextStart/Delta/End sequence accumulates into a
//! `ContentBlock::Text`, and so on. The `StreamAccumulator` handles this
//! conversion.

use crate::model::{ThinkingReplay, Usage};
use crate::provider::Deviation;

/// Normalized event emitted by LLM providers during response streaming.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextStart,
    TextDelta(String),
    TextEnd { sig: Option<String> },
    ThinkingStart,
    ThinkingDelta(String),
    ThinkingEnd { replay: Option<ThinkingReplay> },
    ToolCallStart { id: String, name: String },
    ToolCallDelta { id: String, json_fragment: String },
    ToolCallEnd { id: String, sig: Option<String> },
    /// One place where the model did not read the context as written. A
    /// provider yields the changes it made itself before the first response
    /// event, and the changes the API reported as they arrive.
    Deviation(Deviation),
    Usage(Usage),
    Done,
    Error(String),
}
