//! A single LLM turn: call the provider and accumulate the response.
//!
//! `Turn` wraps the provider's event stream and an internal `StreamAccumulator`.
//! The caller polls events with `next()` (for real-time display or logging),
//! then calls `finish()` to extract the completed reply.

use futures::StreamExt;
use tracing::Instrument;
use ri::{ApiError, EventStream, LlmProvider, Reply, RequestOptions, StreamAccumulator, StreamEvent};

/// A single LLM turn in progress.
///
/// Wraps the streaming response and accumulates content blocks internally.
/// Call `next()` repeatedly to drive the stream, then `finish()` to get
/// the assembled result.
///
/// Carries a tracing span that covers the turn's lifetime -- from the
/// initial API call through streaming to finish. The span is entered
/// on each async poll via `.instrument()`, never held across awaits.
pub struct Turn {
    stream: EventStream,
    acc: StreamAccumulator,
    span: tracing::Span,
}

impl Turn {
    /// Start a turn by calling the provider.
    pub async fn start(
        provider: &dyn LlmProvider,
        opts: RequestOptions,
    ) -> Result<Self, ApiError> {
        let span = tracing::info_span!(
            "llm_turn",
            provider = provider.id(),
            model = %opts.model.id,
        );
        let stream = provider.stream(opts).instrument(span.clone()).await?;
        Ok(Self {
            stream,
            acc: StreamAccumulator::new(),
            span,
        })
    }

    /// Poll the next stream event. Each event is also fed to the internal
    /// accumulator. Returns None when the stream is exhausted.
    pub async fn next(&mut self) -> Option<Result<StreamEvent, ApiError>> {
        let item = self.stream.next().instrument(self.span.clone()).await?;
        if let Ok(ref event) = item {
            self.acc.feed(event);
        }
        Some(item)
    }

    /// Consume the turn and return the accumulated reply. Call after the
    /// stream is exhausted (next() returned None).
    pub fn finish(self) -> Reply {
        let span = self.span;
        let reply = self.acc.finish();
        if let Some(ref u) = reply.usage {
            tracing::info!(
                parent: &span,
                "Turn complete ({} in, {} out, {} cache read, {} cache write)",
                u.input_tokens, u.output_tokens,
                u.cache_read_tokens, u.cache_write_tokens,
            );
        }
        for d in &reply.deviations {
            let site = match d.block {
                Some(b) => format!("[{}] block {}", d.message, b),
                None => format!("[{}]", d.message),
            };
            // The API drops a thinking block on every request after its
            // prefix changed. That drop is expected, so it logs at debug.
            let is_thinking_dropped_for_prefix_change = matches!(d.kind, ri::DeviationKind::ThinkingDropped { reason: ri::DropReason::PrefixChanged });
            match d.by {
                ri::Side::Server if is_thinking_dropped_for_prefix_change => tracing::debug!(
                    parent: &span, "the API changed the input at {}: {:?}", site, d.kind
                ),
                ri::Side::Server => tracing::warn!(
                    parent: &span, "the API changed the input at {}: {:?}", site, d.kind
                ),
                ri::Side::Client => tracing::debug!(
                    parent: &span, "the provider changed the input at {}: {:?}", site, d.kind
                ),
            }
        }
        reply
    }
}
