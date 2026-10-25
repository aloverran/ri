//! Streaming protocol for LLM responses.
//!
//! `StreamEvent` is the normalized incremental form of a reply as it arrives
//! from a provider. The Start and Delta events carry the reply live, for
//! display. Each `BlockEnd` carries a finished block, which the provider
//! builds from what the API sent. The `StreamAccumulator` collects the
//! finished blocks into a `Reply`.

use crate::model::{ContentBlock, StopReason, Usage};
use crate::provider::Deviation;

/// Normalized event emitted by LLM providers during response streaming.
///
/// A provider streams one block at a time: a Start event, its deltas, then
/// the `BlockEnd` that closes it. A block that arrives whole has only its
/// `BlockEnd`. A provider sends `StopReason` once, after the reply's last
/// block.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextStart,
    TextDelta(String),
    ThinkingStart,
    ThinkingDelta(String),
    ToolCallStart { id: String, name: String },
    ToolCallDelta { id: String, json_fragment: String },
    /// One finished block: the canonical kind plus the provider's facets.
    BlockEnd(ContentBlock),
    /// One place where the model did not read the context as written. A
    /// provider yields the changes it made itself before the first response
    /// event, and the changes the API reported as they arrive.
    Deviation(Deviation),
    Usage(Usage),
    StopReason(StopReason),
    Done,
    Error(String),
}
