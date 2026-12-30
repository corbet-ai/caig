//! Offline wire tests for the OpenAI-compatible adapter: request body
//! shape, non-streaming reply mapping, error classification, the streaming
//! event sequence, and keyless operation against the mock transport. No
//! network and no real key anywhere.

use std::io::{Cursor, Read};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use caig::openai_compat::{HttpReply, HttpTransport, map_complete_response, request_body};
use caig::{
    ContentPart, GatewayError, Message, OpenAiCompatProvider, Provider, Request, Role, StreamEvent,
    ToolDef, Usage,
};

/// A provider-shaped key assembled from pieces on separate lines, so no
/// single source line carries a key-shaped literal (RULES.md).
fn test_key() -> String {
    let part_a = "sk";
    let part_b = "-proj-";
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
) -> (OpenAiCompatProvider, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen {
        calls: Vec::new(),
        status,
        headers,
        body: body.as_bytes().to_vec(),
    }));
    let provider = OpenAiCompatProvider::with_transport(
        "http://127.0.0.1:8080",
        Duration::from_secs(5),
        Box::new(MockTransport(seen.clone())),
    );
    (provider, seen)
}

fn full_request() -> Request {
    Request {
        model: "local-model".to_string(),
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
fn request_body_plain_text_is_a_string() {
    let req = Request::default_for_test();
    let body = request_body(&req, false).expect("body");
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"], "hello");
    assert_eq!(body["stream"], false);
}

#[test]
fn request_body_image_part_switches_to_parts_array_with_data_url() {
    let body = request_body(&full_request(), false).expect("body");
    // Index 0 is the leading system message.
    let content = body["messages"][1]["content"]
        .as_array()
        .expect("parts array when an image is present");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[0]["text"], "what is this?");
    assert_eq!(content[1]["type"], "image_url");
    assert_eq!(
        content[1]["image_url"]["url"],
        "data:image/png;base64,iVBORw=="
    );
}

#[test]
fn request_body_maps_tools_and_tool_messages() {
    let body = request_body(&full_request(), false).expect("body");
    let tools = body["tools"].as_array().expect("tools array");
    assert_eq!(tools[0]["type"], "function");
    assert_eq!(tools[0]["function"]["name"], "lookup");
    assert_eq!(tools[0]["function"]["description"], "look a key up");
    assert_eq!(tools[0]["function"]["parameters"]["type"], "object");

    let messages = body["messages"].as_array().expect("messages");
    // system, user, assistant, tool
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[0]["content"], "be brief");
    assert_eq!(messages[2]["role"], "assistant");
    assert_eq!(messages[2]["content"], serde_json::Value::Null);
    assert_eq!(messages[2]["tool_calls"][0]["id"], "call-1");
    assert_eq!(messages[2]["tool_calls"][0]["type"], "function");
    assert_eq!(messages[2]["tool_calls"][0]["function"]["name"], "lookup");
    assert_eq!(
        messages[2]["tool_calls"][0]["function"]["arguments"],
        "{\"key\":\"value\"}"
    );
    assert_eq!(messages[3]["role"], "tool");
    assert_eq!(messages[3]["tool_call_id"], "call-1");
    assert_eq!(messages[3]["content"], "found");
}

#[test]
fn request_body_stream_options_only_when_streaming() {
    let req = Request::default_for_test();
    assert!(
        request_body(&req, false)
            .expect("body")
            .get("stream_options")
            .is_none()
    );
    let body = request_body(&req, true).expect("body");
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
}

#[test]
fn request_body_omits_max_tokens_when_unset_and_keeps_it_when_set() {
    let mut req = Request::default_for_test();
    assert!(
        request_body(&req, false)
            .expect("body")
            .get("max_tokens")
            .is_none()
    );
    req.max_tokens = Some(128);
    assert_eq!(request_body(&req, false).expect("body")["max_tokens"], 128);
}

const STRING_BODY: &str = r#"{"id":"chatcmpl-1","model":"local-model","choices":[{"index":0,"message":{"role":"assistant","content":"Hello there"},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":3}}}"#;

#[test]
fn complete_maps_string_content_and_usage() {
    let (provider, seen) = provider_with(200, Vec::new(), STRING_BODY);
    let response = provider
        .complete(&full_request(), Some(&test_key()))
        .expect("complete");
    assert_eq!(response.text, "Hello there");
    assert_eq!(response.stop_reason.as_deref(), Some("stop"));
    assert_eq!(response.model_reported.as_deref(), Some("local-model"));
    assert_eq!(response.request_id.as_deref(), Some("chatcmpl-1"));
    assert_eq!(
        response.usage,
        Usage {
            tokens_in: Some(8),
            tokens_out: Some(7),
            tokens_cached: Some(3),
            tokens_cache_written: None,
            cost: None,
        }
    );

    let seen = seen.lock().expect("mock lock");
    let (url, headers, body) = &seen.calls[0];
    assert_eq!(url, "http://127.0.0.1:8080/v1/chat/completions");
    assert!(
        headers
            .iter()
            .any(|(n, v)| n == "authorization" && v == &format!("Bearer {}", test_key())),
        "key sent only as the Authorization header: {headers:?}"
    );
    assert_eq!(body["stream"], false);
}

#[test]
fn complete_is_keyless_without_a_key() {
    let (provider, seen) = provider_with(200, Vec::new(), STRING_BODY);
    for key in [None, Some("")] {
        let response = provider
            .complete(&full_request(), key)
            .expect("keyless complete");
        assert_eq!(response.text, "Hello there");
    }
    let (stream_provider, stream_seen) = provider_with(200, Vec::new(), SSE_TRANSCRIPT);
    let mut events = Vec::new();
    stream_provider
        .stream(&full_request(), None, &mut |e| events.push(e))
        .expect("keyless stream");
    assert!(!events.is_empty());
    let seen = seen.lock().expect("mock lock");
    let stream_seen = stream_seen.lock().expect("mock lock");
    assert_eq!(seen.calls.len(), 2);
    assert_eq!(stream_seen.calls.len(), 1);
    assert!(
        seen.calls
            .iter()
            .chain(stream_seen.calls.iter())
            .all(|(_, headers, _)| !headers.iter().any(|(n, _)| n == "authorization")),
        "no Authorization header without a key"
    );
}

const PARTS_BODY: &str = r#"{"id":"chatcmpl-2","model":"local-model","choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"text","text":"Look: "},{"type":"text","text":"done"}],"tool_calls":[{"id":"call-9","type":"function","function":{"name":"lookup","arguments":"{\"key\":\"value\"}"}}]},"finish_reason":"tool_calls"}]}"#;

#[test]
fn complete_maps_parts_content_and_tool_calls() {
    let (provider, _seen) = provider_with(200, Vec::new(), PARTS_BODY);
    let response = provider.complete(&full_request(), None).expect("complete");
    assert_eq!(response.text, "Look: done");
    assert_eq!(
        response.content,
        vec![
            ContentPart::Text {
                text: "Look: ".to_string()
            },
            ContentPart::Text {
                text: "done".to_string()
            },
            ContentPart::ToolUse {
                id: "call-9".to_string(),
                name: "lookup".to_string(),
                input: serde_json::json!({"key": "value"}),
            },
        ]
    );
    assert_eq!(response.stop_reason.as_deref(), Some("tool_calls"));
}

#[test]
fn complete_without_usage_leaves_every_counter_none() {
    let body = r#"{"id":"x","choices":[{"message":{"content":"hi"},"finish_reason":"stop"}]}"#;
    let (provider, _seen) = provider_with(200, Vec::new(), body);
    let response = provider.complete(&full_request(), None).expect("complete");
    assert_eq!(response.usage, Usage::default());
}

const SSE_TRANSCRIPT: &str = concat!(
    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello, \"},\"finish_reason\":null}]}\n",
    "\n",
    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"},\"finish_reason\":null}]}\n",
    "\n",
    ": keep-alive\n",
    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-7\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"key\\\":\"}}]},\"finish_reason\":null}]}\n",
    "\n",
    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"va\\\"}\"}}]},\"finish_reason\":null}]}\n",
    "\n",
    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n",
    "\n",
    "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":19,\"prompt_tokens_details\":{\"cached_tokens\":3}}}\n",
    "\n",
    "data: [DONE]\n",
    "\n",
);

#[test]
fn streaming_maps_deltas_tool_fragments_usage_and_done() {
    let (provider, seen) = provider_with(200, Vec::new(), SSE_TRANSCRIPT);
    let mut events = Vec::new();
    provider
        .stream(&full_request(), None, &mut |e| events.push(e))
        .expect("stream");
    assert_eq!(
        events,
        vec![
            StreamEvent::Started {
                model_reported: None,
                request_id: Some("c1".to_string()),
            },
            StreamEvent::TextDelta {
                text: "Hello, ".to_string()
            },
            StreamEvent::TextDelta {
                text: "world".to_string()
            },
            StreamEvent::ToolUseStart {
                id: "call-7".to_string(),
                name: "lookup".to_string()
            },
            StreamEvent::ToolInputDelta {
                id: "call-7".to_string(),
                partial_json: "{\"key\":".to_string()
            },
            StreamEvent::ToolInputDelta {
                id: "call-7".to_string(),
                partial_json: "\"va\"}".to_string()
            },
            StreamEvent::UsageUpdate {
                usage: Usage {
                    tokens_in: Some(8),
                    tokens_out: Some(19),
                    tokens_cached: Some(3),
                    tokens_cache_written: None,
                    cost: None,
                }
            },
            StreamEvent::Done {
                stop_reason: Some("tool_calls".to_string()),
                stop_sequence: None,
            },
        ]
    );
    let seen = seen.lock().expect("mock lock");
    assert_eq!(seen.calls[0].2["stream"], true);
}

#[test]
fn error_bodies_map_by_status_and_code_without_provider_text() {
    let message = "fixture message detail that must not leak";
    // (status, response headers, error body, expected kind)
    type ErrorCase = (u16, Vec<(String, String)>, String, GatewayError);
    let cases: Vec<ErrorCase> = vec![
        (
            401,
            Vec::new(),
            format!(
                r#"{{"error":{{"message":"{message}","type":"invalid_request_error","code":"invalid_api_key"}}}}"#
            ),
            GatewayError::Auth,
        ),
        (
            429,
            vec![("retry-after".to_string(), "42".to_string())],
            format!(
                r#"{{"error":{{"message":"{message}","type":"rate_limit_error","code":"rate_limit_exceeded"}}}}"#
            ),
            GatewayError::RateLimited {
                retry_after_secs: Some(42),
            },
        ),
        (
            429,
            Vec::new(),
            format!(
                r#"{{"error":{{"message":"{message}","type":"insufficient_quota","code":"insufficient_quota"}}}}"#
            ),
            GatewayError::QuotaExceeded,
        ),
        (
            503,
            Vec::new(),
            format!(r#"{{"error":{{"message":"{message}","type":null,"code":null}}}}"#),
            GatewayError::Provider { status: Some(503) },
        ),
    ];
    for (status, headers, body, expected) in cases {
        let (provider, _seen) = provider_with(status, headers, &body);
        let err = provider
            .complete(&full_request(), None)
            .expect_err("error reply fails");
        assert_eq!(err, expected, "status {status}");
        assert!(
            !err.to_string().contains(message),
            "no provider text: {err}"
        );
        assert!(
            !format!("{err:?}").contains(message),
            "no provider text: {err:?}"
        );
    }
}

#[test]
fn crlf_stream_lines_do_not_leak_into_the_payload() {
    // A malformed payload over CRLF: the Unparsable length counts the
    // payload only ("not-json"), never the line ending it arrived with.
    let (provider, _seen) = provider_with(200, Vec::new(), "data: not-json\r\n\r\n");
    let err = provider
        .stream(&full_request(), None, &mut |_| {})
        .expect_err("malformed CRLF payload fails the stream");
    assert_eq!(err, GatewayError::Unparsable { len: 8 });
}

#[test]
fn insufficient_quota_streams_as_quota_exceeded() {
    let body = concat!(
        "data: {\"error\":{\"message\":\"fixture message detail\",\"type\":\"insufficient_quota\",\"code\":\"insufficient_quota\"}}\n",
        "\n",
    );
    let (provider, _seen) = provider_with(200, Vec::new(), body);
    let err = provider
        .stream(&full_request(), None, &mut |_| {})
        .expect_err("error chunk fails the stream");
    assert_eq!(err, GatewayError::QuotaExceeded);
}

#[test]
fn malformed_success_body_is_unparsable_with_length_only() {
    let err = map_complete_response(200, &[], b"not json at all").expect_err("malformed");
    assert_eq!(err, GatewayError::Unparsable { len: 15 });
    assert_eq!(err.kind(), "unparsable");
}

fn text(value: &str) -> ContentPart {
    ContentPart::Text {
        text: value.to_string(),
    }
}

fn image() -> ContentPart {
    ContentPart::Image {
        media_type: "image/png".to_string(),
        data_b64: "iVBORw==".to_string(),
    }
}

fn tool_use() -> ContentPart {
    ContentPart::ToolUse {
        id: "call-2".to_string(),
        name: "lookup".to_string(),
        input: serde_json::json!({}),
    }
}

fn tool_result(content: Vec<ContentPart>) -> ContentPart {
    ContentPart::ToolResult {
        tool_use_id: "call-1".to_string(),
        content,
        is_error: false,
    }
}

/// Send one message through the provider: what went on the wire as
/// `messages`, or the refusal, which must have sent nothing.
fn wire_messages(role: Role, content: Vec<ContentPart>) -> Result<serde_json::Value, GatewayError> {
    let mut req = Request::default_for_test();
    req.messages = vec![Message { role, content }];
    let (provider, seen) = provider_with(200, Vec::new(), STRING_BODY);
    let outcome = provider.complete(&req, None);
    let seen = seen.lock().expect("mock lock");
    match outcome {
        Ok(_) => Ok(seen.calls[0].2["messages"].clone()),
        Err(err) => {
            assert!(seen.calls.is_empty(), "a refused request was sent");
            Err(err)
        }
    }
}

#[test]
fn a_tool_result_in_a_user_message_is_carried() {
    let found = tool_result(vec![text("found")]);
    let answered = serde_json::json!(
        {"role": "tool", "tool_call_id": "call-1", "content": "found"}
    );

    let messages = wire_messages(Role::User, vec![found.clone()]).expect("results only");
    assert_eq!(messages, serde_json::json!([answered]));

    let messages =
        wire_messages(Role::User, vec![found, text("and now?")]).expect("results then text");
    assert_eq!(
        messages,
        serde_json::json!([answered, {"role": "user", "content": "and now?"}])
    );
}

#[test]
fn several_text_parts_stay_apart() {
    let two = || vec![text("first"), text("second")];
    let parts = serde_json::json!([
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"}
    ]);
    for role in [Role::User, Role::Assistant] {
        let messages = wire_messages(role, two()).expect("text parts");
        assert_eq!(messages[0]["content"], parts, "{role:?}");
    }
    let messages = wire_messages(Role::Tool, vec![tool_result(two())]).expect("result parts");
    assert_eq!(messages[0]["content"], parts);
}

#[test]
fn an_image_in_a_tool_result_is_refused() {
    for role in [Role::Tool, Role::User] {
        let result = tool_result(vec![text("see"), image()]);
        assert_eq!(
            wire_messages(role, vec![result]),
            Err(GatewayError::Unsupported),
            "{role:?}"
        );
    }
}

#[test]
fn a_part_the_wire_cannot_carry_is_refused_not_dropped() {
    let cases = [
        (Role::User, vec![tool_use()]),
        // A `tool` message cannot follow the turn's other parts.
        (Role::User, vec![text("first"), tool_result(vec![])]),
        (Role::Assistant, vec![image()]),
        (Role::Assistant, vec![tool_result(vec![])]),
        (Role::Tool, vec![text("loose")]),
        (Role::Tool, vec![tool_result(vec![tool_use()])]),
        (Role::System, vec![image()]),
    ];
    for (role, content) in cases {
        let shown = format!("{role:?} {content:?}");
        assert_eq!(
            wire_messages(role, content),
            Err(GatewayError::Unsupported),
            "{shown}"
        );
    }
}

#[test]
fn numbers_reach_the_wire_as_they_were_written() {
    let numbers = [
        "123456789012345678901234567890",
        "-9223372036854775809",
        "100000000000000000000.5",
        "115792089237316195423570985008687907853269984665640564039457584007913129639935",
    ];
    let [big, low, fine, maximum] = numbers;
    let text = format!(
        r#"{{"model":"m","temperature":0.7,
        "messages":[{{"role":"assistant","content":[{{"type":"tool_use","id":"c","name":"f",
            "input":{{"big":{big},"low":{low},"fine":{fine}}}}}]}}],
        "tools":[{{"name":"f","description":"d","input_schema":{{"maximum":{maximum}}}}}]}}"#
    );
    let req: Request = serde_json::from_str(&text).expect("request");

    for body in [
        request_body(&req, false).expect("openai-compat"),
        caig::anthropic::request_body(&req, false).expect("anthropic"),
    ] {
        let sent = body.to_string();
        for number in numbers {
            assert!(sent.contains(number), "{number}: {sent}");
        }
        assert!(sent.contains(r#""temperature":0.7,"#), "{sent}");
    }

    // The same for the arguments of a call the model makes.
    let reply = format!(
        r#"{{"choices":[{{"message":{{"tool_calls":[{{"id":"c","function":{{"name":"f","arguments":"{{\"big\":{big}}}"}}}}]}}}}]}}"#
    );
    let response = map_complete_response(200, &[], reply.as_bytes()).expect("reply");
    let out = serde_json::to_string(&response).expect("response");
    assert!(out.contains(big), "{out}");
}

#[test]
fn numbers_in_tagged_types_still_decode() {
    let events = [
        StreamEvent::UsageUpdate {
            usage: Usage {
                tokens_in: Some(11),
                tokens_out: Some(7),
                tokens_cached: Some(3),
                tokens_cache_written: None,
                cost: Some(0.000125),
            },
        },
        StreamEvent::Error {
            error: GatewayError::RateLimited {
                retry_after_secs: Some(7),
            },
        },
    ];
    for event in events {
        let line = serde_json::to_string(&event).expect("encode");
        let back: StreamEvent = serde_json::from_str(&line).expect(&line);
        assert_eq!(back, event, "{line}");
    }
}

#[test]
fn stream_rejects_unterminated_empty_and_non_sse_replies() {
    let raw_error = r#"{"error":{"code":"insufficient_quota"}}"#;
    let truncated = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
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
            .stream(&full_request(), None, &mut |_| {})
            .expect_err("unterminated or non-SSE stream must fail");
        assert_eq!(err, expected, "body: {body:?}");
    }
    let (provider, _) = provider_with(302, Vec::new(), "");
    let err = provider
        .stream(&full_request(), None, &mut |_| {})
        .expect_err("302 must fail");
    assert_eq!(err, GatewayError::Provider { status: Some(302) });
}

/// A server that forgets `[DONE]` has still given its whole answer.
#[test]
fn a_finished_answer_without_the_end_mark_is_done() {
    let body =
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n";
    let (provider, _) = provider_with(200, Vec::new(), body);
    let mut events = Vec::new();
    provider
        .stream(&full_request(), None, &mut |event| events.push(event))
        .expect("a finished answer");
    assert!(
        matches!(events.last(), Some(StreamEvent::Done { stop_reason: Some(reason), .. }) if reason == "stop"),
        "{events:?}"
    );
}

#[test]
fn missing_message_and_refusal_are_not_empty_successes() {
    for body in [
        r#"{"choices":[{"text":"hello"}]}"#,
        r#"{"choices":[{}]}"#,
        r#"{"choices":[{"message":"not-an-object"}]}"#,
    ] {
        let err = map_complete_response(200, &[], body.as_bytes()).expect_err("bad shape");
        assert_eq!(
            err,
            GatewayError::Unparsable { len: body.len() },
            "body: {body}"
        );
    }
    let refusal =
        r#"{"choices":[{"message":{"content":null,"refusal":"denied"},"finish_reason":"stop"}]}"#;
    let err = map_complete_response(200, &[], refusal.as_bytes()).expect_err("refusal");
    assert_eq!(err, GatewayError::Provider { status: None });
    assert!(!err.to_string().contains("denied"));
    assert!(!format!("{err:?}").contains("denied"));

    for ok_body in [
        r#"{"choices":[{"message":{"content":"ok","refusal":null},"finish_reason":"stop"}]}"#,
        r#"{"choices":[{"message":{"content":"ok","refusal":""},"finish_reason":"stop"}]}"#,
    ] {
        let resp = map_complete_response(200, &[], ok_body.as_bytes()).expect("ok reply");
        assert_eq!(resp.text, "ok");
    }

    let sse = "data: {\"choices\":[{\"delta\":{\"refusal\":\"denied\"}}]}\n\ndata: [DONE]\n\n";
    let (provider, _) = provider_with(200, Vec::new(), sse);
    let err = provider
        .stream(&full_request(), None, &mut |_| {})
        .expect_err("streamed refusal");
    assert_eq!(err, GatewayError::Provider { status: None });
}

#[test]
fn http_200_error_body_is_classified_by_error_object() {
    for (headers, body, expected) in [
        (
            vec![],
            r#"{"error":{"type":"authentication_error"}}"#,
            GatewayError::Auth,
        ),
        (
            vec![],
            r#"{"error":{"code":"invalid_api_key"}}"#,
            GatewayError::Auth,
        ),
        (
            vec![("Retry-After".to_string(), "15".to_string())],
            r#"{"error":{"code":"rate_limit_exceeded"}}"#,
            GatewayError::RateLimited {
                retry_after_secs: Some(15),
            },
        ),
        (
            vec![],
            r#"{"error":{"code":"insufficient_quota"}}"#,
            GatewayError::QuotaExceeded,
        ),
        (
            vec![],
            r#"{"error":{"type":"unknown_err"}}"#,
            GatewayError::Provider { status: None },
        ),
    ] {
        let err = map_complete_response(200, &headers, body.as_bytes()).expect_err("error body");
        assert_eq!(err, expected, "body: {body}");
    }
}

#[test]
fn usage_excludes_cached_tokens_across_complete_and_stream_chunks() {
    for (usage_json, expected) in [
        (
            r#"{"prompt_tokens":11,"completion_tokens":7}"#,
            Usage {
                tokens_in: Some(11),
                tokens_out: Some(7),
                tokens_cached: None,
                tokens_cache_written: None,
                cost: None,
            },
        ),
        (
            r#"{"prompt_tokens":11,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":0}}"#,
            Usage {
                tokens_in: Some(11),
                tokens_out: Some(7),
                tokens_cached: Some(0),
                tokens_cache_written: None,
                cost: None,
            },
        ),
        (
            r#"{"prompt_tokens":3,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":5}}"#,
            Usage {
                tokens_in: Some(0),
                tokens_out: Some(7),
                tokens_cached: Some(5),
                tokens_cache_written: None,
                cost: None,
            },
        ),
        (
            r#"{"prompt_tokens_details":{"cached_tokens":3}}"#,
            Usage {
                tokens_in: None,
                tokens_out: None,
                tokens_cached: Some(3),
                tokens_cache_written: None,
                cost: None,
            },
        ),
    ] {
        let body = format!(
            r#"{{"choices":[{{"message":{{"content":"ok"}},"finish_reason":"stop"}}],"usage":{usage_json}}}"#
        );
        let resp = map_complete_response(200, &[], body.as_bytes()).expect("complete reply");
        assert_eq!(resp.usage, expected, "usage: {usage_json}");
    }

    for chunks in [
        // prompt_tokens before cached_tokens
        vec![
            r#"{"prompt_tokens":11}"#,
            r#"{"prompt_tokens_details":{"cached_tokens":3},"completion_tokens":7}"#,
        ],
        // both in chunk 1, later chunk repeats prompt_tokens without details
        vec![
            r#"{"prompt_tokens":11,"prompt_tokens_details":{"cached_tokens":3}}"#,
            r#"{"prompt_tokens":11,"completion_tokens":7}"#,
        ],
        // cached_tokens before prompt_tokens
        vec![
            r#"{"prompt_tokens_details":{"cached_tokens":3}}"#,
            r#"{"prompt_tokens":11,"completion_tokens":7}"#,
        ],
    ] {
        let mut body = String::new();
        for usage in &chunks {
            body.push_str(&format!("data: {{\"choices\":[],\"usage\":{usage}}}\n\n"));
        }
        body.push_str("data: [DONE]\n\n");
        let (provider, _) = provider_with(200, Vec::new(), &body);
        let mut last_usage = None;
        provider
            .stream(&full_request(), None, &mut |event| {
                if let StreamEvent::UsageUpdate { usage } = event {
                    last_usage = Some(usage);
                }
            })
            .expect("stream");
        assert_eq!(
            last_usage,
            Some(Usage {
                tokens_in: Some(8),
                tokens_out: Some(7),
                tokens_cached: Some(3),
                tokens_cache_written: None,
                cost: None,
            }),
            "chunks: {chunks:?}"
        );
    }
}
