//! Round-trip tests for the provider-neutral request/response types and
//! the streaming event model.

use std::collections::BTreeMap;

use caig::{
    ContentPart, GatewayError, Message, Request, Response, Role, StreamEvent, ToolDef, Usage,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let json = serde_json::to_string(value).expect("serialise value");
    let back: T = serde_json::from_str(&json).expect("deserialise value");
    assert_eq!(&back, value);
    back
}

fn full_request() -> Request {
    let mut metadata = BTreeMap::new();
    metadata.insert("order_id".to_string(), "order-1".to_string());
    metadata.insert("offer".to_string(), "offer-1".to_string());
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
                        // A two-byte PNG signature, base64-encoded by hand
                        // here as test data — not a credential.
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
        max_tokens: Some(128),
        temperature: serde_json::Number::from_f64(0.5),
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
        stream: true,
        metadata,
        ..Default::default()
    }
}

#[test]
fn request_with_all_part_kinds_round_trips() {
    let request = full_request();
    let back = round_trip(&request);
    assert_eq!(back.messages[0].role, Role::User);
    assert_eq!(back.messages[1].role, Role::Assistant);
    assert_eq!(back.messages[2].role, Role::Tool);
    assert!(matches!(
        back.messages[0].content[1],
        ContentPart::Image { .. }
    ));
    assert!(matches!(
        back.messages[1].content[0],
        ContentPart::ToolUse { .. }
    ));
    assert!(matches!(
        back.messages[2].content[0],
        ContentPart::ToolResult { .. }
    ));
    assert_eq!(back.tools.len(), 1);
    assert!(back.stream);
}

#[test]
fn request_default_for_test_round_trips() {
    let request = Request::default_for_test();
    assert_eq!(request.model, "test-model");
    assert_eq!(request.messages.len(), 1);
    assert_eq!(request.messages[0].role, Role::User);
    round_trip(&request);
}

#[test]
fn empty_tools_are_omitted_and_decode_as_empty() {
    // Pinned choice: an empty `tools` vec is omitted from the wire shape
    // (`skip_serializing_if = "Vec::is_empty"`), and a request without the
    // field decodes back to an empty vec.
    let request = Request::default_for_test();
    let json = serde_json::to_string(&request).expect("serialise request");
    assert!(!json.contains("\"tools\""), "empty tools omitted: {json}");
    assert!(!json.contains("\"stream\""), "unset stream omitted: {json}");
    let back: Request = serde_json::from_str(&json).expect("deserialise request");
    assert!(back.tools.is_empty());
    assert!(!back.stream);

    let bare = r#"{"model":"m","messages":[]}"#;
    let decoded: Request = serde_json::from_str(bare).expect("deserialise bare request");
    assert!(decoded.tools.is_empty());
    assert!(!decoded.stream);
    assert!(decoded.metadata.is_empty());
    assert_eq!(decoded.system, None);
    assert_eq!(decoded.max_tokens, None);
    assert_eq!(decoded.temperature, None);
}

#[test]
fn a_reply_tolerates_unknown_fields() {
    let json = r#"{"text":"a","future_field":42,
        "content":[{"type":"text","text":"a","citations":[]}]}"#;
    let decoded: Response = serde_json::from_str(json).expect("deserialise response");
    assert_eq!(decoded.text, "a");
    assert_eq!(decoded.content.len(), 1);
}

#[test]
fn usage_default_serialises_absent_counters_as_null() {
    let usage = Usage::default();
    let value = serde_json::to_value(&usage).expect("serialise usage");
    assert_eq!(value["tokens_in"], serde_json::Value::Null);
    assert_eq!(value["tokens_out"], serde_json::Value::Null);
    assert_eq!(value["tokens_cached"], serde_json::Value::Null);
    assert_eq!(value["tokens_cache_written"], serde_json::Value::Null);
    assert_eq!(value["cost"], serde_json::Value::Null);
    round_trip(&usage);
}

#[test]
fn response_round_trips() {
    let response = Response {
        text: "answer".to_string(),
        content: vec![
            ContentPart::Text {
                text: "answer".to_string(),
            },
            ContentPart::ToolUse {
                id: "call-2".to_string(),
                name: "lookup".to_string(),
                input: serde_json::json!({"key": "value"}),
            },
        ],
        stop_reason: Some("tool_use".to_string()),
        stop_sequence: None,
        usage: Usage {
            tokens_in: Some(11),
            tokens_out: Some(7),
            tokens_cached: Some(3),
            tokens_cache_written: None,
            cost: Some(0.25),
        },
        model_reported: Some("reported-model".to_string()),
        request_id: Some("req-1".to_string()),
    };
    round_trip(&response);

    let minimal = Response {
        text: String::new(),
        content: Vec::new(),
        stop_reason: None,
        stop_sequence: None,
        usage: Usage::default(),
        model_reported: None,
        request_id: None,
    };
    round_trip(&minimal);
}

#[test]
fn every_stream_event_variant_round_trips() {
    let events = vec![
        StreamEvent::TextDelta {
            text: "chunk".to_string(),
        },
        StreamEvent::ThinkingDelta {
            text: "thinking".to_string(),
        },
        StreamEvent::ToolUseStart {
            id: "call-3".to_string(),
            name: "lookup".to_string(),
        },
        StreamEvent::ToolInputDelta {
            id: "call-3".to_string(),
            partial_json: "{\"ke".to_string(),
        },
        StreamEvent::UsageUpdate {
            usage: Usage {
                tokens_in: Some(5),
                tokens_out: Some(2),
                tokens_cached: None,
                tokens_cache_written: None,
                cost: None,
            },
        },
        StreamEvent::Done {
            stop_reason: Some("end_turn".to_string()),
            stop_sequence: None,
        },
        StreamEvent::Done {
            stop_reason: None,
            stop_sequence: None,
        },
        StreamEvent::Error {
            error: GatewayError::RateLimited {
                retry_after_secs: Some(30),
            },
        },
        StreamEvent::Error {
            error: GatewayError::Provider { status: Some(503) },
        },
        StreamEvent::Error {
            error: GatewayError::Unparsable { len: 12 },
        },
    ];
    for event in &events {
        round_trip(event);
    }
    // One wire shape pinned: the internally tagged `type` discriminator.
    let text_delta = serde_json::to_string(&events[0]).expect("serialise TextDelta");
    assert!(
        text_delta.contains("\"type\":\"text_delta\""),
        "{text_delta}"
    );
}

#[test]
fn usage_written_before_the_cache_write_counter_still_reads() {
    let usage: Usage = serde_json::from_str(r#"{"tokens_in":1,"tokens_cached":2}"#).expect("old");
    assert_eq!(usage.tokens_cache_written, None);
}
