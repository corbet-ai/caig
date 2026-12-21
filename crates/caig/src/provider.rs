//! Provider adapters behind one trait, plus the deterministic offline
//! provider used without any network or secret.
//!
//! The API key, when a real adapter needs one, arrives only as the
//! `Option<&str>` argument: the CLI reads it from the environment variable
//! named by `--key-env`. No key enters argv, a file, a log, or an error.

use crate::error::GatewayError;
use crate::types::{ContentPart, Request, Response, StreamEvent, Usage};

/// One provider behind a single call shape, in both modes.
pub trait Provider {
    /// Complete `req` in one response.
    fn complete(&self, req: &Request, key: Option<&str>) -> Result<Response, GatewayError>;

    /// Stream `req`, calling `sink` once per emitted event.
    fn stream(
        &self,
        req: &Request,
        key: Option<&str>,
        sink: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), GatewayError>;
}

/// The deterministic offline provider: a canned reply, no network, no key.
#[derive(Debug, Clone)]
pub struct OfflineProvider {
    /// The canned reply text served in both modes.
    pub reply: String,
}

impl OfflineProvider {
    /// An offline provider serving `reply`.
    pub fn new(reply: impl Into<String>) -> Self {
        Self {
            reply: reply.into(),
        }
    }
}

impl Provider for OfflineProvider {
    fn complete(&self, _req: &Request, _key: Option<&str>) -> Result<Response, GatewayError> {
        Ok(Response {
            text: self.reply.clone(),
            content: vec![ContentPart::Text {
                text: self.reply.clone(),
            }],
            stop_reason: Some("end_turn".to_string()),
            stop_sequence: None,
            usage: Usage::default(),
            model_reported: None,
            request_id: None,
        })
    }

    fn stream(
        &self,
        _req: &Request,
        _key: Option<&str>,
        sink: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), GatewayError> {
        for chunk in text_chunks(&self.reply, 16) {
            sink(StreamEvent::TextDelta { text: chunk });
        }
        sink(StreamEvent::UsageUpdate {
            usage: Usage::default(),
        });
        sink(StreamEvent::Done {
            stop_reason: Some("end_turn".to_string()),
            stop_sequence: None,
        });
        Ok(())
    }
}

/// Split `text` into pieces of at most `max_chars` characters, cut only on
/// char boundaries.
fn text_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut count = 0usize;
    for ch in text.chars() {
        current.push(ch);
        count += 1;
        if count >= max_chars {
            chunks.push(std::mem::take(&mut current));
            count = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Frame one raw SSE line: return the `data:` payload, and `None` for blank
/// lines, comment/keep-alive lines (`:`-prefixed), and the non-data fields
/// (`event:`, `id:`, `retry:`). Adapters map the payload to a
/// [`StreamEvent`]; `[DONE]` carries no event.
pub fn parse_sse_line(line: &str) -> Option<StreamEvent> {
    let payload = sse_data_payload(line)?;
    if payload.trim() == "[DONE]" {
        return None;
    }
    None
}

/// The `data:` payload of one SSE line, under the framing rules of
/// [`parse_sse_line`]. Adapters that map payloads themselves (slice 04)
/// call this directly.
pub fn sse_data_payload(line: &str) -> Option<&str> {
    // Tolerate a line ending as either `\n` or `\r\n` (or a lone trailing
    // `\r`): strip the `\n` first so the `\r` of a CRLF ending is exposed.
    let line = line.strip_suffix('\n').unwrap_or(line);
    let line = line.strip_suffix('\r').unwrap_or(line);
    if line.is_empty() || line.starts_with(':') {
        return None;
    }
    let payload = line.strip_prefix("data:")?;
    Some(payload.strip_prefix(' ').unwrap_or(payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_complete_returns_the_canned_reply() {
        let provider = OfflineProvider::new("hello offline world");
        let response = provider
            .complete(&Request::default_for_test(), None)
            .expect("offline complete");
        assert_eq!(response.text, "hello offline world");
        assert_eq!(
            response.content,
            vec![ContentPart::Text {
                text: "hello offline world".to_string()
            }]
        );
        assert_eq!(response.stop_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn offline_stream_chunks_then_usage_then_done() {
        let provider = OfflineProvider::new("0123456789abcdef-XYZ");
        let mut events = Vec::new();
        provider
            .stream(&Request::default_for_test(), None, &mut |event| {
                events.push(event)
            })
            .expect("offline stream");
        assert_eq!(events.len(), 4);
        assert_eq!(
            events[0],
            StreamEvent::TextDelta {
                text: "0123456789abcdef".to_string()
            }
        );
        assert_eq!(
            events[1],
            StreamEvent::TextDelta {
                text: "-XYZ".to_string()
            }
        );
        assert_eq!(
            events[2],
            StreamEvent::UsageUpdate {
                usage: Usage::default()
            }
        );
        assert!(matches!(events[3], StreamEvent::Done { .. }));
    }

    #[test]
    fn chunks_never_split_a_char() {
        let mut chunks = text_chunks("héllo wörld héllo", 4);
        assert!(chunks.iter().all(|c| c.chars().count() <= 4));
        assert_eq!(chunks.concat(), "héllo wörld héllo");
        chunks = text_chunks("", 16);
        assert!(chunks.is_empty());
    }

    #[test]
    fn sse_framing_skips_non_data_lines() {
        assert_eq!(parse_sse_line(": keep-alive"), None);
        assert_eq!(parse_sse_line(""), None);
        assert_eq!(parse_sse_line("event: message"), None);
        assert_eq!(parse_sse_line("id: 7"), None);
        assert_eq!(parse_sse_line("retry: 100"), None);
        assert_eq!(parse_sse_line("data: [DONE]"), None);
        // A data payload maps to an event in the adapters, not here.
        assert_eq!(parse_sse_line("data: {\"type\":\"ping\"}"), None);
        assert_eq!(sse_data_payload("data: hello"), Some("hello"));
        assert_eq!(sse_data_payload("data:hello"), Some("hello"));
        assert_eq!(sse_data_payload("data:  x"), Some(" x"));
        assert_eq!(sse_data_payload("data: [DONE]"), Some("[DONE]"));
        assert_eq!(sse_data_payload("data: hello\r\n"), Some("hello"));
        assert_eq!(sse_data_payload("data: hello\n"), Some("hello"));
        assert_eq!(sse_data_payload("data: hello\r"), Some("hello"));
        assert_eq!(sse_data_payload("data: [DONE]\r\n"), Some("[DONE]"));
    }
}
