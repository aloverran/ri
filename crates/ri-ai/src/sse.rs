// Shared SSE (Server-Sent Events) parser and event stream driver.
//
// Both Anthropic and Gemini use standard SSE framing:
//   event: <type>\n      (optional -- Gemini omits this)
//   data: <payload>\n
//   \n                   (blank line = event boundary)
//
// This module handles the wire format. Each provider implements
// `SseInterpreter` to translate payloads into normalized StreamEvents.
// `drive_sse_stream` wires the parser to an interpreter, producing
// an EventStream.

use std::fmt;

use futures::StreamExt;
use ri::{ApiError, StreamEvent};

// -- HTTP error type --

/// A provider error carrying the status code and raw response body so
/// diagnostics survive the `BoxError` journey through `ApiError`. The one error
/// carrier for every provider -- HTTP responses (status set) and mid-stream
/// `error` events (status 0, code recovered from the body).
#[derive(Debug)]
pub struct HttpApiError {
    pub status: u16,
    pub body: String,
}

impl fmt::Display for HttpApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Pretty-print if the body is valid JSON; proxies and CDNs may
        // return HTML or plain text during outages, so fall back to raw.
        let pretty = serde_json::from_str::<serde_json::Value>(&self.body)
            .ok()
            .and_then(|v| serde_json::to_string_pretty(&v).ok())
            .unwrap_or_else(|| self.body.clone());

        // A mid-stream error event has no HTTP status (0); omit the prefix then.
        let prefix = if self.status == 0 {
            String::new()
        } else {
            format!("HTTP {}: ", self.status)
        };

        if let Some(error) = serde_json::from_str::<serde_json::Value>(&self.body)
            .ok()
            .as_ref()
            .and_then(|p| p.get("error"))
        {
            let error_type = error["type"].as_str().unwrap_or("unknown");
            let message = error["message"].as_str().unwrap_or(&self.body);
            return write!(f, "{}{}: {}\n\nRaw response:\n{}", prefix, error_type, message, pretty);
        }

        write!(f, "{}\n\nRaw response:\n{}", prefix.trim_end_matches(": "), pretty)
    }
}

impl std::error::Error for HttpApiError {}

// -- HTTP dispatch --

/// Send a request and return its response headers and SSE byte stream, or
/// turn a failure into an `ApiError`. Transport failures (no HTTP response, or a dropped connection)
/// are generic and handled here; an HTTP error response is handed to the
/// provider's `classify` closure -- only the provider knows its own error shape.
/// The standard `retry-after` header (a generic HTTP signal) is parsed and
/// passed along as a hint the provider may use or override from its own body.
pub async fn send(
    builder: reqwest::RequestBuilder,
    classify: impl FnOnce(u16, &str, Option<u64>) -> ApiError,
) -> Result<(reqwest::header::HeaderMap, impl futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send), ApiError> {
    let response = builder.send().await
        .map_err(classify_transport_error)?;
    let status = response.status().as_u16();

    if status >= 400 {
        let retry_after = retry_after_header_ms(response.headers());
        let body = response.text().await.unwrap_or_default();
        return Err(classify(status, &body, retry_after));
    }

    Ok((response.headers().clone(), response.bytes_stream()))
}

/// Classify a transport-level failure -- the request never produced an HTTP
/// status, or the connection dropped mid-stream. Generic, not provider-specific:
/// timeouts and broken connections are transient (the request simply didn't
/// complete), so a fresh retry usually succeeds; a request we failed to build is
/// our own bug and fatal.
fn classify_transport_error(err: reqwest::Error) -> ApiError {
    if err.is_timeout() || err.is_connect() || err.is_body() || err.is_decode() {
        ApiError::retryable(0, err)
    } else {
        ApiError::other(err)
    }
}

/// Parse the standard `retry-after` (seconds) / `retry-after-ms` (milliseconds)
/// HTTP headers into milliseconds. Generic HTTP plumbing -- the provider's
/// `classify` receives this as a hint.
fn retry_after_header_ms(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    if let Some(ms) = headers.get("retry-after-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        return Some(ms);
    }
    headers.get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|secs| secs * 1000)
}

// -- SSE parsing --

pub struct SseEvent {
    pub event_type: String,
    pub data: String,
}

/// Splits a response body into SSE events. It takes the body's bytes as
/// the network delivers them, so a chunk may end inside a `\r\n` pair or
/// inside a multi-byte character; it decodes an event only once the blank
/// line that ends it has arrived.
pub struct SseParser {
    unnormalized: Vec<u8>,
    buffer: Vec<u8>,
}

impl SseParser {
    pub fn new() -> Self {
        Self { unnormalized: Vec::new(), buffer: Vec::new() }
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.unnormalized.extend_from_slice(chunk);
        let held_back = usize::from(self.unnormalized.last() == Some(&b'\r'));
        let ready = self.unnormalized.len() - held_back;
        let ready_bytes: Vec<u8> = self.unnormalized.drain(..ready).collect();
        append_with_lf_line_endings(&mut self.buffer, &ready_bytes);

        let mut events = Vec::new();
        while let Some(pos) = self.buffer.windows(2).position(|w| w == b"\n\n") {
            let block: Vec<u8> = self.buffer.drain(..pos + 2).collect();
            if let Some(event) = parse_block(&String::from_utf8_lossy(&block[..pos])) {
                events.push(event);
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<SseEvent> {
        let rest = std::mem::take(&mut self.unnormalized);
        append_with_lf_line_endings(&mut self.buffer, &rest);
        let block = std::mem::take(&mut self.buffer);
        let block = String::from_utf8_lossy(&block);
        if block.trim().is_empty() {
            return Vec::new();
        }
        parse_block(&block).into_iter().collect()
    }
}

fn append_with_lf_line_endings(buffer: &mut Vec<u8>, bytes: &[u8]) {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            i += 1;
        }
        buffer.push(bytes[i]);
        i += 1;
    }
}

/// Trait for SSE payload interpreters. Each provider implements this
/// to translate raw SSE events into normalized StreamEvents.
pub trait SseInterpreter: Send {
    fn interpret(&mut self, sse: &SseEvent) -> Vec<Result<StreamEvent, ApiError>>;
    /// Called after all SSE data has been consumed. Emit trailing events
    /// (e.g. usage/done if the stream ended without an explicit stop signal).
    fn finish(&mut self) -> Vec<Result<StreamEvent, ApiError>> { Vec::new() }
}

/// Convert a byte stream (from an HTTP response) into a stream of
/// normalized StreamEvents by parsing SSE frames and interpreting
/// them with the given interpreter.
pub fn drive_sse_stream(
    bytes: impl futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send + 'static,
    mut interpreter: impl SseInterpreter + 'static,
) -> impl futures::Stream<Item = Result<StreamEvent, ApiError>> + Send {
    async_stream::stream! {
        let events = parse_sse_events(bytes);
        tokio::pin!(events);
        while let Some(sse) = events.next().await {
            match sse {
                Ok(sse) => {
                    for event in interpreter.interpret(&sse) {
                        yield event;
                    }
                }
                Err(e) => {
                    yield Err(e);
                    return;
                }
            }
        }
        for event in interpreter.finish() {
            yield event;
        }
    }
}

/// The SSE events of one response body, in order. A transport failure ends
/// the stream with its classified error.
pub fn parse_sse_events(
    bytes: impl futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send + 'static,
) -> impl futures::Stream<Item = Result<SseEvent, ApiError>> + Send {
    async_stream::stream! {
        let mut parser = SseParser::new();
        tokio::pin!(bytes);

        while let Some(chunk) = bytes.next().await {
            match chunk {
                Ok(data) => {
                    for sse in parser.feed(&data) {
                        yield Ok(sse);
                    }
                }
                Err(e) => {
                    yield Err(classify_transport_error(e));
                    return;
                }
            }
        }

        for sse in parser.flush() {
            yield Ok(sse);
        }
    }
}

fn parse_block(block: &str) -> Option<SseEvent> {
    let mut event_type = String::new();
    let mut data = String::new();

    for line in block.lines() {
        let line = line.trim();
        if line.starts_with(':') {
            continue; // SSE comment
        }
        if let Some(rest) = line.strip_prefix("event:") {
            event_type = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(rest.trim_start());
        }
    }

    if event_type.is_empty() && data.is_empty() {
        return None;
    }

    Some(SseEvent { event_type, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_style() {
        let mut p = SseParser::new();
        let events = p.feed(b"event: message_start\ndata: {\"type\":\"message\"}\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "message_start");
        assert_eq!(events[0].data, "{\"type\":\"message\"}");
    }

    #[test]
    fn gemini_style() {
        let mut p = SseParser::new();
        let events = p.feed(b"data: {\"candidates\":[{}]}\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "");
        assert_eq!(events[0].data, "{\"candidates\":[{}]}");
    }

    #[test]
    fn partial_chunks() {
        let mut p = SseParser::new();
        assert!(p.feed(b"event: ping\n").is_empty());
        assert!(p.feed(b"data: {}\n").is_empty());
        let events = p.feed(b"\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "ping");
    }

    #[test]
    fn multi_data_lines() {
        let mut p = SseParser::new();
        let events = p.feed(b"data: line1\ndata: line2\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "line1\nline2");
    }

    #[test]
    fn gemini_stream_split_inside_a_separator_and_a_character() {
        let body = "data: {\"text\":\"caf\u{e9} \u{1f980}\"}\r\n\r\ndata: {\"n\":2}\r\n\r\n".as_bytes();
        for split in 0..=body.len() {
            let mut p = SseParser::new();
            let mut events = p.feed(&body[..split]);
            events.extend(p.feed(&body[split..]));
            events.extend(p.flush());
            let data: Vec<&str> = events.iter().map(|e| e.data.as_str()).collect();
            assert_eq!(data, ["{\"text\":\"caf\u{e9} \u{1f980}\"}", "{\"n\":2}"], "split at byte {split}");
        }
    }

    #[test]
    fn crlf_handling() {
        let mut p = SseParser::new();
        let events = p.feed(b"event: test\r\ndata: ok\r\n\r\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "test");
    }
}
