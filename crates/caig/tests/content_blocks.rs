//! Thinking blocks, documents and URLs: what each provider carries, what it
//! refuses, and that thinking comes back byte for byte.

use std::io::{Cursor, Read};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use caig::anthropic::{self, AnthropicProvider, HttpReply, HttpTransport};
use caig::openai_compat::OpenAiCompatProvider;
use caig::{ContentPart, GatewayError, Provider, Request, StreamEvent, openai_compat};
use serde_json::{Value, json};

/// Answers every post with one canned body.
struct Canned(Mutex<String>);

impl HttpTransport for Canned {
    fn post(
        &self,
        _url: &str,
        _headers: &[(String, String)],
        _body: &Value,
    ) -> Result<HttpReply, GatewayError> {
        let body = self.0.lock().expect("lock").clone().into_bytes();
        Ok(HttpReply {
            status: 200,
            headers: Vec::new(),
            body: Box::new(Cursor::new(body)) as Box<dyn Read + Send>,
        })
    }
}

fn answering(body: &str) -> AnthropicProvider {
    AnthropicProvider::with_transport(
        "https://unused.invalid",
        Duration::from_secs(5),
        Box::new(Canned(Mutex::new(body.to_string()))),
    )
}

fn request(role: &str, parts: Value) -> Request {
    serde_json::from_value(json!({"model": "m", "messages": [{"role": role, "content": parts}]}))
        .expect("request")
}

/// Text that survives only if nothing trims, escapes or re-encodes it.
const THOUGHT: &str = "  first\n\"second\" \\ \u{e9}\u{2028}\t";
const SIGNATURE: &str = "EqQBCkYIAx+/abc==";

fn thinking_parts() -> Value {
    json!([
        {"type": "thinking", "thinking": THOUGHT, "signature": SIGNATURE},
        {"type": "redacted_thinking", "data": "Ey4+/=="}
    ])
}

#[test]
fn thinking_blocks_go_back_to_anthropic_unchanged() {
    let body =
        anthropic::request_body(&request("assistant", thinking_parts()), false).expect("anthropic");
    assert_eq!(body["messages"][0]["content"], thinking_parts());
}

#[test]
fn thinking_blocks_of_a_reply_are_kept_unchanged() {
    let reply = json!({"content": thinking_parts(), "stop_reason": "end_turn"}).to_string();
    let response = answering(&reply)
        .complete(&Request::default_for_test(), Some("test-key"))
        .expect("reply");
    assert_eq!(response.text, "");
    assert_eq!(
        serde_json::to_value(&response.content).expect("serialize"),
        thinking_parts()
    );
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

#[test]
fn a_streamed_thinking_block_ends_with_its_whole_signature() {
    let (head, tail) = SIGNATURE.split_at(7);
    let body = sse(&[
        json!({"type": "content_block_start", "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0,
            "delta": {"type": "thinking_delta", "thinking": THOUGHT}}),
        json!({"type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": head}}),
        json!({"type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": tail}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1,
            "content_block": {"type": "redacted_thinking", "data": "Ey4+/=="}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2,
            "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "message_stop"}),
    ]);
    let mut events = Vec::new();
    answering(&body)
        .stream(&Request::default_for_test(), Some("test-key"), &mut |e| {
            events.push(e)
        })
        .expect("stream");
    assert_eq!(
        serde_json::to_value(&events).expect("serialize"),
        json!([
            {"type": "thinking_delta", "text": THOUGHT},
            {"type": "thinking_signature", "signature": SIGNATURE},
            {"type": "redacted_thinking", "data": "Ey4+/=="},
            {"type": "done"}
        ])
    );
    let back: Vec<StreamEvent> =
        serde_json::from_value(serde_json::to_value(&events).expect("serialize")).expect("events");
    assert_eq!(back, events);
}

fn media_parts() -> Value {
    json!([
        {"type": "image_url", "url": "https://example.com/a.png?sig=a%40b&at=@x"},
        {"type": "document", "media_type": "application/pdf", "data_b64": "JVBERg==",
            "title": "a.pdf"},
        {"type": "document_url", "url": "http://example.com:8080/b.pdf"}
    ])
}

#[test]
fn images_and_documents_reach_the_anthropic_wire() {
    let body = anthropic::request_body(&request("user", media_parts()), false).expect("anthropic");
    assert_eq!(
        body["messages"][0]["content"],
        json!([
            {"type": "image", "source": {"type": "url",
                "url": "https://example.com/a.png?sig=a%40b&at=@x"}},
            {"type": "document", "title": "a.pdf", "source": {"type": "base64",
                "media_type": "application/pdf", "data": "JVBERg=="}},
            {"type": "document", "source": {"type": "url",
                "url": "http://example.com:8080/b.pdf"}}
        ])
    );
    // A tool result may hold them too.
    let result = json!([{"type": "tool_result", "tool_use_id": "c1", "content": media_parts()}]);
    let body = anthropic::request_body(&request("tool", result), false).expect("tool result");
    assert_eq!(
        body["messages"][0]["content"][0]["content"][1]["type"],
        "document"
    );
}

#[test]
fn an_image_url_and_a_document_reach_the_openai_wire() {
    let parts = json!([media_parts()[0], media_parts()[1]]);
    let body = openai_compat::request_body(&request("user", parts), false).expect("openai");
    assert_eq!(
        body["messages"][0]["content"],
        json!([
            {"type": "image_url",
                "image_url": {"url": "https://example.com/a.png?sig=a%40b&at=@x"}},
            {"type": "file", "file": {"filename": "a.pdf",
                "file_data": "data:application/pdf;base64,JVBERg=="}}
        ])
    );
}

#[test]
fn what_openai_compat_cannot_take_is_refused() {
    let thinking = thinking_parts();
    let media = media_parts();
    let cases = [
        ("assistant", json!([thinking[0]])),
        ("assistant", json!([thinking[1]])),
        ("user", json!([thinking[0]])),
        ("user", json!([media[2]])),
        ("assistant", json!([media[0]])),
        ("assistant", json!([media[1]])),
        ("system", json!([media[0]])),
    ];
    for (role, parts) in cases {
        let refused = openai_compat::request_body(&request(role, parts.clone()), false);
        assert_eq!(refused, Err(GatewayError::Unsupported), "{role} {parts}");
    }
}

#[test]
fn a_url_with_login_details_or_no_web_address_is_refused_by_both() {
    for url in [
        "https://user:pw@example.com/a",
        "https://user@example.com/a",
        "HTTPS://user:pw@example.com/a",
        "http:///user:pw@example.com/a",
        "http://\\/user:pw@example.com/a",
        "http://example.com\\@other.example/a",
        "ftp://example.com/a",
        "file:///etc/hostname",
        "data:text/plain,x",
        "//example.com/a",
        "http://:80/a",
        "https://:443",
        "example.com/a",
        "https://exa mple.com/a",
        " https://example.com/a",
        "https://example.com/a\n",
        "",
    ] {
        for kind in ["image_url", "document_url"] {
            let req = request("user", json!([{"type": kind, "url": url}]));
            let refused = Err(GatewayError::Unsupported);
            assert_eq!(
                anthropic::request_body(&req, false),
                refused,
                "{kind} {url:?}"
            );
            assert_eq!(
                openai_compat::request_body(&req, false),
                refused,
                "{kind} {url:?}"
            );
        }
    }
}

#[test]
fn a_thinking_block_takes_no_cache_breakpoint() {
    let mut req = request("assistant", thinking_parts());
    for part in [0, 1] {
        req.cache = serde_json::from_value(json!([{"at": "part", "message": 0, "part": part}]))
            .expect("breakpoint");
        assert_eq!(
            anthropic::request_body(&req, false),
            Err(GatewayError::Unsupported)
        );
    }
}

#[test]
fn debug_shows_lengths_only() {
    let parts: Vec<ContentPart> = [thinking_parts(), media_parts()]
        .iter()
        .flat_map(|list| list.as_array().expect("array").clone())
        .map(|part| serde_json::from_value(part).expect("part"))
        .collect();
    let events = [
        StreamEvent::ThinkingSignature {
            signature: SIGNATURE.to_string(),
        },
        StreamEvent::RedactedThinking {
            data: "Ey4+/==".to_string(),
        },
    ];
    let shown = format!("{parts:?} {events:?}");
    for secret in ["second", SIGNATURE, "Ey4+", "example.com", "JVBER", "a.pdf"] {
        assert!(!shown.contains(secret), "{secret} in {shown}");
    }
}

/// Counts the posts it is asked to make, and makes none.
struct Counting(Arc<Mutex<usize>>);

impl HttpTransport for Counting {
    fn post(
        &self,
        _url: &str,
        _headers: &[(String, String)],
        _body: &Value,
    ) -> Result<HttpReply, GatewayError> {
        *self.0.lock().expect("lock") += 1;
        Err(GatewayError::Network)
    }
}

/// The library refuses by itself, not only the command before it.
#[test]
fn a_provider_sends_no_key_over_plain_http_to_another_machine() {
    let posts = Arc::new(Mutex::new(0));
    let endpoint = "http://provider.invalid";
    let wait = Duration::from_secs(5);
    let providers: [Box<dyn Provider>; 2] = [
        Box::new(AnthropicProvider::with_transport(
            endpoint,
            wait,
            Box::new(Counting(posts.clone())),
        )),
        Box::new(OpenAiCompatProvider::with_transport(
            endpoint,
            wait,
            Box::new(Counting(posts.clone())),
        )),
    ];
    let req = Request::default_for_test();
    for provider in providers {
        assert_eq!(
            provider.complete(&req, Some("test-key")),
            Err(GatewayError::Unsupported)
        );
        assert_eq!(
            provider.stream(&req, Some("test-key"), &mut |_| {}),
            Err(GatewayError::Unsupported)
        );
    }
    assert_eq!(*posts.lock().expect("lock"), 0);
}

/// The reply was HTTP 200: a status nobody sent must not reach a journal.
#[test]
fn a_streamed_error_of_no_recognised_type_has_no_status() {
    let anthropic = sse(&[json!({"type": "error", "error": {"type": "a_new_error"}})]);
    let openai = sse(&[json!({"error": {"type": "a_new_error"}})]);
    let providers: [Box<dyn Provider>; 2] = [
        Box::new(answering(&anthropic)),
        Box::new(OpenAiCompatProvider::with_transport(
            "https://unused.invalid",
            Duration::from_secs(5),
            Box::new(Canned(Mutex::new(openai))),
        )),
    ];
    for provider in providers {
        let err = provider
            .stream(&Request::default_for_test(), Some("test-key"), &mut |_| {})
            .expect_err("an error event");
        assert_eq!(err, GatewayError::Provider { status: None });
        assert_eq!(err.to_error_info().http_status, None);
        assert_eq!(
            serde_json::to_value(&err).expect("serialize"),
            json!({"kind": "provider"})
        );
    }
}
