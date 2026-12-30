//! Offline wire tests for the Anthropic Messages adapter: request body
//! shape, non-streaming reply mapping, error classification, and the
//! streaming event sequence — all against a mock transport. No network
//! and no real key anywhere.

use std::io::{Cursor, Read};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use caig::anthropic::{
    DEFAULT_ENDPOINT, HttpReply, HttpTransport, map_complete_response, request_body,
};
use caig::{
    AnthropicProvider, ContentPart, GatewayError, Message, Provider, Request, Role, StreamEvent,
    ToolDef, Usage,
};

/// A provider-shaped key assembled from pieces on separate lines, so no
/// single source line carries a key-shaped literal (RULES.md).
fn test_key() -> String {
    let part_a = "sk";
    let part_b = "-ant-api03-";
    let part_c = "test-only-not-a-";
    let part_d = "real-key-0123456789";
    format!("{part_a}{part_b}{part_c}{part_d}")
}

/// One recorded transport call.
type RecordedCall = (String, Vec<(String, String)>, serde_json::Value);

/// What the mock transport last saw, and what it answers.
struct Seen {
    calls: Vec<RecordedCall>,
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

/// A canned-reply transport recording every call.
struct MockTransport(Arc<Mutex<Seen>>);

impl HttpTransport for MockTransport {
    fn post(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &serde_json::Value,
    ) -> Result<HttpReply, GatewayError> {
        let mut seen = self.0.lock().expect("mock lock");
        seen.calls
            .push((url.to_string(), headers.to_vec(), body.clone()));
        Ok(HttpReply {
            status: seen.status,
            headers: seen.headers.clone(),
            body: Box::new(Cursor::new(seen.body.clone())) as Box<dyn Read + Send>,
        })
    }
}

fn provider_with(
    status: u16,
    headers: Vec<(String, String)>,
    body: &str,
) -> (AnthropicProvider, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen {
        calls: Vec::new(),
        status,
        headers,
        body: body.as_bytes().to_vec(),
    }));
    let provider = AnthropicProvider::with_transport(
        "https://example.invalid",
        Duration::from_secs(5),
        Box::new(MockTransport(seen.clone())),
    );
    (provider, seen)
}

fn full_request() -> Request {
    Request {
        model: "test-model".to_string(),
        system: Some("be brief".to_string()),
        messages: vec![
            Message {
                role: Role::User,
                content: vec![
                    ContentPart::Text {
                        text: "what is this?".to_string(),
                    },
                    ContentPart::Image {
                        media_type: "image/png".to_string(),
                        data_b64: "iVBORw==".to_string(),
                    },
                ],
            },
            Message {
                role: Role::Assistant,
                content: vec![ContentPart::ToolUse {
                    id: "call-1".to_string(),
                    name: "lookup".to_string(),
                    input: serde_json::json!({"key": "value"}),
                }],
            },
            Message {
                role: Role::Tool,
                content: vec![ContentPart::ToolResult {
                    tool_use_id: "call-1".to_string(),
                    content: vec![ContentPart::Text {
                        text: "found".to_string(),
                    }],
                    is_error: false,
                }],
            },
        ],
        max_tokens: None,
        temperature: None,
        tools: vec![ToolDef {
            name: "lookup".to_string(),
            description: "look a key up".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
            strict: None,
        }],
        stream: false,
        metadata: Default::default(),
        ..Default::default()
    }
}

#[test]
fn request_body_shape_max_tokens_default_system_image_tools_stream() {
    let body = request_body(&full_request(), true).expect("body");
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["max_tokens"], 4096, "max_tokens defaults when omitted");
    assert_eq!(body["system"], "be brief", "system extracted to top level");
    assert_eq!(body["stream"], true);

    let messages = body["messages"].as_array().expect("messages array");
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["role"], "user");
    let image = &messages[0]["content"][1];
    assert_eq!(image["type"], "image");
    assert_eq!(image["source"]["type"], "base64");
    assert_eq!(image["source"]["media_type"], "image/png");
    assert_eq!(image["source"]["data"], "iVBORw==", "base64 passes through");
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[1]["content"][0]["type"], "tool_use");
    assert_eq!(messages[1]["content"][0]["id"], "call-1");
    assert_eq!(
        messages[2]["role"], "user",
        "tool results travel in a user turn"
    );
    assert_eq!(messages[2]["content"][0]["type"], "tool_result");
    assert_eq!(messages[2]["content"][0]["tool_use_id"], "call-1");

    let tools = body["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "lookup");
    assert_eq!(tools[0]["description"], "look a key up");
    assert_eq!(tools[0]["input_schema"]["type"], "object");
    assert_eq!(
        tools[0]["input_schema"]["required"],
        serde_json::json!(["key"])
    );
}

#[test]
fn request_body_keeps_explicit_max_tokens_and_omits_empty_tools() {
    let mut req = Request::default_for_test();
    req.max_tokens = Some(128);
    req.system = Some("sys".to_string());
    // A caller-supplied system-role message joins the top-level field.
    req.messages.push(Message {
        role: Role::System,
        content: vec![ContentPart::Text {
            text: "second system note".to_string(),
        }],
    });
    let body = request_body(&req, false).expect("body");
    assert_eq!(body["max_tokens"], 128);
    assert_eq!(body["stream"], false);
    assert!(body.get("tools").is_none(), "empty tools omitted");
    assert_eq!(body["system"], "sys\n\nsecond system note");
    assert_eq!(
        body["messages"].as_array().expect("messages").len(),
        1,
        "system-role message is not sent as a message"
    );
}

const SUCCESS_BODY: &str = r#"{"id":"msg_1","type":"message","role":"assistant","model":"test-model","content":[{"type":"text","text":"Hello, "},{"type":"text","text":"world"},{"type":"tool_use","id":"call-9","name":"lookup","input":{"key":"value"}}],"stop_reason":"tool_use","usage":{"input_tokens":11,"output_tokens":7,"cache_read_input_tokens":3,"cache_creation_input_tokens":5}}"#;

#[test]
fn complete_maps_success_body_text_content_usage_and_key_headers() {
    let (provider, seen) = provider_with(200, Vec::new(), SUCCESS_BODY);
    let key = test_key();
    let response = provider
        .complete(&full_request(), Some(&key))
        .expect("complete");
    assert_eq!(response.text, "Hello, world");
    assert_eq!(response.content.len(), 3);
    assert_eq!(response.stop_reason.as_deref(), Some("tool_use"));
    assert_eq!(response.model_reported.as_deref(), Some("test-model"));
    assert_eq!(response.request_id.as_deref(), Some("msg_1"));
    assert_eq!(
        response.usage,
        Usage {
            tokens_in: Some(11),
            tokens_out: Some(7),
            tokens_cached: Some(3),
            tokens_cache_written: Some(5),
            cost: None,
        }
    );

    let seen = seen.lock().expect("mock lock");
    assert_eq!(seen.calls.len(), 1);
    let (url, headers, body) = &seen.calls[0];
    assert_eq!(url, "https://example.invalid/v1/messages");
    assert!(
        headers.iter().any(|(n, v)| n == "x-api-key" && v == &key),
        "key sent only as x-api-key header: {headers:?}"
    );
    assert!(
        headers
            .iter()
            .any(|(n, v)| n == "anthropic-version" && v == "2023-06-01"),
        "version header: {headers:?}"
    );
    assert_eq!(body["stream"], false);
}

#[test]
fn missing_key_is_auth_before_any_request() {
    let (provider, seen) = provider_with(200, Vec::new(), SUCCESS_BODY);
    let err = provider
        .complete(&full_request(), None)
        .expect_err("no key must fail");
    assert_eq!(err, GatewayError::Auth);
    assert_eq!(err.kind(), "auth");
    let err = provider
        .complete(&full_request(), Some(""))
        .expect_err("empty key must fail");
    assert_eq!(err, GatewayError::Auth);
    let mut events = Vec::new();
    let err = provider
        .stream(&full_request(), None, &mut |e| events.push(e))
        .expect_err("no key must fail");
    assert_eq!(err, GatewayError::Auth);
    assert!(seen.lock().expect("mock lock").calls.is_empty());
    assert!(events.is_empty());
}

const PAYMENT_BODY: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"billing detail that must not leak"}}"#;
const RATE_BODY: &str = r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down detail that must not leak"}}"#;
const OVERLOADED_BODY: &str = r#"{"type":"error","error":{"type":"overloaded_error","message":"over capacity detail that must not leak"}}"#;

#[test]
fn payment_required_body_maps_by_status_402() {
    let (provider, _seen) = provider_with(402, Vec::new(), PAYMENT_BODY);
    let err = provider
        .complete(&full_request(), Some(&test_key()))
        .expect_err("402 fails");
    assert_eq!(err, GatewayError::PaymentRequired);
    assert_eq!(err.kind(), "payment_required");
    assert!(err.is_exhaustion());
}

#[test]
fn rate_limited_body_maps_by_status_429_with_retry_after() {
    let headers = vec![("retry-after".to_string(), "42".to_string())];
    let (provider, _seen) = provider_with(429, headers, RATE_BODY);
    let err = provider
        .complete(&full_request(), Some(&test_key()))
        .expect_err("429 fails");
    assert_eq!(
        err,
        GatewayError::RateLimited {
            retry_after_secs: Some(42)
        }
    );
    assert_eq!(err.kind(), "rate_limit");
}

#[test]
fn overloaded_error_body_maps_to_rate_limited_without_retry_after() {
    let (provider, _seen) = provider_with(529, Vec::new(), OVERLOADED_BODY);
    let err = provider
        .complete(&full_request(), Some(&test_key()))
        .expect_err("529 overloaded fails");
    assert_eq!(
        err,
        GatewayError::RateLimited {
            retry_after_secs: None
        }
    );
    assert_eq!(err.kind(), "rate_limit");
}

#[test]
fn auth_and_other_statuses_map_without_provider_text() {
    let body = r#"{"type":"error","error":{"type":"authentication_error","message":"bad credential detail"}}"#;
    let (provider, _seen) = provider_with(401, Vec::new(), body);
    let err = provider
        .complete(&full_request(), Some(&test_key()))
        .expect_err("401 fails");
    assert_eq!(err, GatewayError::Auth);
    assert_eq!(err.kind(), "auth");

    let (provider, _seen) = provider_with(500, Vec::new(), body);
    let err = provider
        .complete(&full_request(), Some(&test_key()))
        .expect_err("500 fails");
    assert_eq!(err, GatewayError::Provider { status: Some(500) });
    assert_eq!(err.kind(), "provider");
}

#[test]
fn malformed_success_body_is_unparsable_with_length_only() {
    let err = map_complete_response(200, &[], b"not json at all").expect_err("malformed");
    assert_eq!(err, GatewayError::Unparsable { len: 15 });
    assert_eq!(err.kind(), "unparsable");
}

const SSE_TRANSCRIPT: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":11,\"cache_read_input_tokens\":3,\"cache_creation_input_tokens\":5,\"output_tokens\":1}}}\n",
    "\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n",
    "\n",
    "event: ping\n",
    "data: {\"type\":\"ping\"}\n",
    "\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello, \"}}\n",
    "\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"world\"}}\n",
    "\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"pondering\"}}\n",
    "\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call-7\",\"name\":\"lookup\",\"input\":{}}}\n",
    "\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"key\\\":\\\"va\"}}\n",
    "\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":19}}\n",
    "\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n",
    "\n",
);

#[test]
fn streaming_maps_deltas_usage_and_done_and_ignores_ping() {
    let (provider, seen) = provider_with(200, Vec::new(), SSE_TRANSCRIPT);
    let mut events = Vec::new();
    provider
        .stream(&full_request(), Some(&test_key()), &mut |e| events.push(e))
        .expect("stream");
    assert_eq!(
        events,
        vec![
            StreamEvent::Started {
                model_reported: Some("test-model".to_string()),
                request_id: Some("msg_1".to_string()),
            },
            StreamEvent::TextDelta {
                text: "Hello, ".to_string()
            },
            StreamEvent::TextDelta {
                text: "world".to_string()
            },
            StreamEvent::ThinkingDelta {
                text: "pondering".to_string()
            },
            StreamEvent::ToolUseStart {
                id: "call-7".to_string(),
                name: "lookup".to_string()
            },
            StreamEvent::ToolInputDelta {
                id: "call-7".to_string(),
                partial_json: "{\"key\":\"va".to_string(),
            },
            StreamEvent::UsageUpdate {
                usage: Usage {
                    tokens_in: Some(11),
                    tokens_out: Some(19),
                    tokens_cached: Some(3),
                    tokens_cache_written: Some(5),
                    cost: None,
                }
            },
            StreamEvent::Done {
                stop_reason: Some("tool_use".to_string()),
                stop_sequence: None,
            },
        ]
    );
    let seen = seen.lock().expect("mock lock");
    assert_eq!(seen.calls[0].2["stream"], true);
}

#[test]
fn crlf_stream_lines_do_not_leak_into_the_payload() {
    // A malformed payload over CRLF: the Unparsable length counts the
    // payload only ("not-json"), never the line ending it arrived with.
    let (provider, _seen) = provider_with(200, Vec::new(), "data: not-json\r\n\r\n");
    let err = provider
        .stream(&full_request(), Some(&test_key()), &mut |_| {})
        .expect_err("malformed CRLF payload fails the stream");
    assert_eq!(err, GatewayError::Unparsable { len: 8 });

    // A well-formed payload over CRLF still maps to its event.
    let (provider, _seen) =
        provider_with(200, Vec::new(), "data: {\"type\":\"message_stop\"}\r\n\r\n");
    let mut events = Vec::new();
    provider
        .stream(&full_request(), Some(&test_key()), &mut |e| events.push(e))
        .expect("CRLF stream");
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
}

#[test]
fn streaming_error_event_is_a_structured_gateway_error() {
    let body = concat!(
        "event: error\n",
        "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"detail that must not leak\"}}\n",
        "\n",
    );
    let (provider, _seen) = provider_with(200, Vec::new(), body);
    let err = provider
        .stream(&full_request(), Some(&test_key()), &mut |_| {})
        .expect_err("error event fails the stream");
    assert_eq!(
        err,
        GatewayError::RateLimited {
            retry_after_secs: None
        }
    );
}

#[test]
fn streaming_error_status_body_is_classified_before_reading_sse() {
    let (provider, _seen) = provider_with(429, Vec::new(), RATE_BODY);
    let err = provider
        .stream(&full_request(), Some(&test_key()), &mut |_| {})
        .expect_err("429 fails");
    assert_eq!(
        err,
        GatewayError::RateLimited {
            retry_after_secs: None
        }
    );
}

#[test]
fn default_endpoint_is_the_public_host() {
    assert_eq!(DEFAULT_ENDPOINT, "https://api.anthropic.com");
    let provider = AnthropicProvider::default();
    assert_eq!(provider.endpoint, DEFAULT_ENDPOINT);
    assert_eq!(provider.timeout, Duration::from_secs(600));
}

#[test]
fn an_image_in_a_system_message_is_refused_not_dropped() {
    let mut req = Request::default_for_test();
    req.messages.insert(
        0,
        Message {
            role: Role::System,
            content: vec![ContentPart::Image {
                media_type: "image/png".to_string(),
                data_b64: "iVBORw==".to_string(),
            }],
        },
    );
    let (provider, seen) = provider_with(200, Vec::new(), "{}");

    let outcome = provider.complete(&req, Some(&test_key()));

    assert_eq!(outcome.map(|_| ()), Err(GatewayError::Unsupported));
    assert!(seen.lock().expect("mock lock").calls.is_empty());
}

#[test]
fn a_streamed_stop_sequence_is_reported_with_the_end() {
    let sse = concat!(
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"stop_sequence\",\"stop_sequence\":\"END\"}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let (provider, _) = provider_with(200, Vec::new(), sse);
    let mut events = Vec::new();
    provider
        .stream(
            &Request::default_for_test(),
            Some(&test_key()),
            &mut |event| events.push(event),
        )
        .expect("stream");

    assert_eq!(
        events.last(),
        Some(&StreamEvent::Done {
            stop_reason: Some("stop_sequence".to_string()),
            stop_sequence: Some("END".to_string()),
        })
    );
}

#[test]
fn stream_rejects_unterminated_empty_and_non_sse_replies() {
    let raw_error = r#"{"type":"error","error":{"type":"overloaded_error"}}"#;
    let truncated = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
    );
    for (body, expected) in [
        ("", GatewayError::Unparsable { len: 0 }),
        ("<html>502</html>", GatewayError::Unparsable { len: 16 }),
        (
            raw_error,
            GatewayError::Unparsable {
                len: raw_error.len(),
            },
        ),
        (
            truncated,
            GatewayError::Unparsable {
                len: truncated.len(),
            },
        ),
    ] {
        let (provider, _) = provider_with(200, Vec::new(), body);
        let err = provider
            .stream(&full_request(), Some(&test_key()), &mut |_| {})
            .expect_err("unterminated or non-SSE stream must fail");
        assert_eq!(err, expected, "body: {body:?}");
    }
    let (provider, _) = provider_with(302, Vec::new(), "");
    let err = provider
        .stream(&full_request(), Some(&test_key()), &mut |_| {})
        .expect_err("302 must fail");
    assert_eq!(err, GatewayError::Provider { status: Some(302) });
}

#[test]
fn overloaded_error_preserves_retry_after_header() {
    for status in [529, 429] {
        let headers = vec![("Retry-After".to_string(), "30".to_string())];
        let (provider, _) = provider_with(status, headers, OVERLOADED_BODY);
        let err = provider
            .complete(&full_request(), Some(&test_key()))
            .expect_err("overloaded fails");
        assert_eq!(
            err,
            GatewayError::RateLimited {
                retry_after_secs: Some(30)
            },
            "status {status}"
        );
    }
}

#[test]
fn streaming_error_object_without_top_level_type_fails() {
    let body = concat!(
        "data: {\"error\":{\"type\":\"overloaded_error\",\"message\":\"detail\"}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let (provider, _) = provider_with(200, Vec::new(), body);
    let err = provider
        .stream(&full_request(), Some(&test_key()), &mut |_| {})
        .expect_err("error object must fail stream");
    assert_eq!(
        err,
        GatewayError::RateLimited {
            retry_after_secs: None
        }
    );
}

#[test]
fn http_200_error_body_is_classified_by_error_object() {
    for (headers, body, expected) in [
        (
            vec![],
            r#"{"type":"error","error":{"type":"authentication_error"}}"#,
            GatewayError::Auth,
        ),
        (
            vec![("Retry-After".to_string(), "15".to_string())],
            r#"{"type":"error","error":{"type":"rate_limit_error"}}"#,
            GatewayError::RateLimited {
                retry_after_secs: Some(15),
            },
        ),
        (
            vec![("Retry-After".to_string(), "10".to_string())],
            r#"{"type":"error","error":{"type":"overloaded_error"}}"#,
            GatewayError::RateLimited {
                retry_after_secs: Some(10),
            },
        ),
        (
            vec![],
            r#"{"type":"error","error":{"type":"api_error"}}"#,
            GatewayError::Provider { status: None },
        ),
    ] {
        let err = map_complete_response(200, &headers, body.as_bytes()).expect_err("error body");
        assert_eq!(err, expected, "body: {body}");
    }
}

#[test]
fn an_unreported_cache_write_count_is_unknown_and_zero_stays_zero() {
    for (extra, expected) in [("", None), (r#","cache_creation_input_tokens":0"#, Some(0))] {
        let body: &'static str = Box::leak(
            SUCCESS_BODY
                .replace(r#","cache_creation_input_tokens":5"#, extra)
                .into_boxed_str(),
        );
        let (provider, _) = provider_with(200, Vec::new(), body);
        let response = provider
            .complete(&full_request(), Some(&test_key()))
            .expect("complete");
        assert_eq!(response.usage.tokens_cache_written, expected);
    }
}
