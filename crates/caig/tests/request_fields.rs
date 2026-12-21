//! Request settings beyond the basics: each is carried to the wire of a
//! provider that has a place for it, and refused by the one that has none.
//! Requests are decoded from JSON, as the command reads them.

use caig::{GatewayError, Request, anthropic, openai_compat};
use serde_json::{Value, json};

/// A request with one assistant tool call and its result, plus `extra`.
fn request(extra: Value) -> Request {
    let mut value = json!({
        "model": "m",
        "system": "be brief",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "look it up"}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "lookup", "input": {}}
            ]},
            {"role": "tool", "content": [{"type": "tool_result", "tool_use_id": "c1",
                "content": [{"type": "text", "text": "found"}]}]}
        ],
        "tools": [{"name": "lookup", "description": "look a key up",
            "input_schema": {"type": "object"}}]
    });
    for (name, field) in extra.as_object().expect("an object") {
        value[name] = field.clone();
    }
    serde_json::from_value(value).expect("request")
}

#[test]
fn settings_both_providers_have_reach_both_wires() {
    let schema = json!({"type": "object", "additionalProperties": false});
    let mut req = request(json!({
        "stop_sequences": ["END"],
        "top_p": 0.9,
        "effort": "low",
        "tool_choice": {"type": "tool", "name": "lookup", "disable_parallel_tool_use": true},
        "output_schema": schema,
        "service_tier": "auto",
        "user_id": "u-1"
    }));
    req.tools = request(
        json!({"tools": [{"name": "lookup", "description": "look a key up",
        "input_schema": {"type": "object"}, "strict": true}]}),
    )
    .tools;

    let body = anthropic::request_body(&req, false).expect("anthropic");
    assert_eq!(body["stop_sequences"], json!(["END"]));
    assert_eq!(body["top_p"], json!(0.9));
    assert_eq!(
        body["output_config"],
        json!({"effort": "low", "format": {"type": "json_schema", "schema": schema}})
    );
    assert_eq!(
        body["tool_choice"],
        json!({"type": "tool", "name": "lookup", "disable_parallel_tool_use": true})
    );
    assert_eq!(body["tools"][0]["strict"], true);
    assert_eq!(body["service_tier"], "auto");
    assert_eq!(body["metadata"], json!({"user_id": "u-1"}));

    let body = openai_compat::request_body(&req, false).expect("openai-compat");
    assert_eq!(body["stop"], json!(["END"]));
    assert_eq!(body["top_p"], json!(0.9));
    assert_eq!(body["reasoning_effort"], "low");
    assert_eq!(
        body["response_format"],
        json!({"type": "json_schema",
            "json_schema": {"name": "response", "schema": schema, "strict": true}})
    );
    assert_eq!(
        body["tool_choice"],
        json!({"type": "function", "function": {"name": "lookup"}})
    );
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["tools"][0]["function"]["strict"], true);
    assert_eq!(body["service_tier"], "auto");
    assert_eq!(body["user"], "u-1");
}

#[test]
fn tool_choice_words_are_translated() {
    for (choice, anthropic_wire, openai_wire) in [
        (
            json!({"type": "auto"}),
            json!({"type": "auto"}),
            json!("auto"),
        ),
        (
            json!({"type": "any"}),
            json!({"type": "any"}),
            json!("required"),
        ),
        (
            json!({"type": "none"}),
            json!({"type": "none"}),
            json!("none"),
        ),
    ] {
        let req = request(json!({"tool_choice": choice}));
        let body = anthropic::request_body(&req, false).expect("anthropic");
        assert_eq!(body["tool_choice"], anthropic_wire);
        let body = openai_compat::request_body(&req, false).expect("openai-compat");
        assert_eq!(body["tool_choice"], openai_wire);
        assert!(body.get("parallel_tool_calls").is_none());
    }
}

#[test]
fn settings_only_the_messages_api_has_are_carried_there_and_refused_elsewhere() {
    let cases = [
        (
            "thinking",
            json!({"type": "enabled", "budget_tokens": 2048}),
        ),
        (
            "thinking",
            json!({"type": "adaptive", "display": "summarized"}),
        ),
        ("thinking", json!({"type": "disabled"})),
        ("thinking", json!({"type": "between_tools"})),
        ("top_k", json!(40)),
        ("container", json!("container_1")),
        ("inference_geo", json!("us")),
    ];
    for (name, value) in cases {
        let req = request(json!({ name: value }));
        let body = anthropic::request_body(&req, false).expect("anthropic");
        assert_eq!(body[name], value, "{name}");
        assert_eq!(
            openai_compat::request_body(&req, false),
            Err(GatewayError::Unsupported),
            "{name} {value}"
        );
    }
}

#[test]
fn a_failed_tool_result_is_marked_or_refused() {
    let mut value = serde_json::to_value(request(json!({}))).expect("encode");
    value["messages"][2]["content"][0]["is_error"] = json!(true);
    let req: Request = serde_json::from_value(value).expect("request");

    let body = anthropic::request_body(&req, false).expect("anthropic");
    assert_eq!(body["messages"][2]["content"][0]["is_error"], true);
    assert_eq!(
        openai_compat::request_body(&req, false),
        Err(GatewayError::Unsupported)
    );

    // A result that did not fail says nothing on either wire.
    let body = anthropic::request_body(&request(json!({})), false).expect("anthropic");
    assert!(body["messages"][2]["content"][0].get("is_error").is_none());
}

#[test]
fn cache_breakpoints_land_on_the_block_they_name() {
    let req = request(json!({"cache": [
        {"at": "system"},
        {"at": "tool", "index": 0, "ttl": "1h"},
        {"at": "part", "message": 2, "part": 0}
    ]}));
    let body = anthropic::request_body(&req, false).expect("anthropic");
    let mark = json!({"type": "ephemeral"});
    assert_eq!(
        body["system"],
        json!([{"type": "text", "text": "be brief", "cache_control": mark}])
    );
    assert_eq!(
        body["tools"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert_eq!(body["messages"][2]["content"][0]["cache_control"], mark);
    assert!(
        body["messages"][0]["content"][0]
            .get("cache_control")
            .is_none()
    );
    assert_eq!(
        openai_compat::request_body(&req, false),
        Err(GatewayError::Unsupported)
    );

    // A breakpoint that names nothing is refused, not ignored.
    for nowhere in [
        json!({"at": "tool", "index": 1}),
        json!({"at": "part", "message": 9, "part": 0}),
        json!({"at": "part", "message": 0, "part": 1}),
    ] {
        let req = request(json!({"cache": [nowhere]}));
        assert_eq!(
            anthropic::request_body(&req, false),
            Err(GatewayError::Unsupported),
            "{nowhere}"
        );
    }
    let mut req = request(json!({"cache": [{"at": "system"}]}));
    req.system = None;
    assert_eq!(
        anthropic::request_body(&req, false),
        Err(GatewayError::Unsupported)
    );
}

#[test]
fn the_stop_sequence_that_fired_is_reported() {
    let body = br#"{"content":[{"type":"text","text":"a"}],"stop_reason":"stop_sequence","stop_sequence":"END"}"#;
    let response = anthropic::map_complete_response(200, &[], body).expect("reply");
    let value = serde_json::to_value(&response).expect("encode");
    assert_eq!(value["stop_sequence"], "END");
}

#[test]
fn a_request_with_every_setting_survives_its_own_encoding() {
    let req = request(json!({
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
        "top_p": 0.5,
        "top_k": 5,
        "cache": [{"at": "part", "message": 0, "part": 0}]
    }));
    let text = serde_json::to_string(&req).expect("encode");
    let back: Request = serde_json::from_str(&text).expect(&text);
    assert_eq!(back, req);
    for name in ["thinking", "tool_choice", "top_p", "top_k", "cache"] {
        assert!(text.contains(&format!("\"{name}\":")), "{name}: {text}");
    }
}
