//! A request field this crate does not know is refused by name, at any depth,
//! before anything is sent.

use std::io::Write;
use std::process::{Command, Stdio};

use caig::{ContentPart, Request};
use serde_json::{Value, json};

/// A request using every object a request can hold.
fn full() -> Value {
    json!({
        "model": "m",
        "system": "s",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "t"},
                {"type": "image", "media_type": "image/png", "data_b64": "AA=="},
                {"type": "image_url", "url": "https://example.com/a.png"},
                {"type": "document", "media_type": "application/pdf", "data_b64": "AA==", "title": "a"},
                {"type": "document_url", "url": "https://example.com/a.pdf", "title": "a"}
            ]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t", "signature": "s"},
                {"type": "redacted_thinking", "data": "d"},
                {"type": "tool_use", "id": "c", "name": "n", "input": {"any_name": 1}}
            ]},
            {"role": "tool", "content": [
                {"type": "tool_result", "tool_use_id": "c", "is_error": true,
                    "content": [{"type": "text", "text": "t"}]}
            ]}
        ],
        "tools": [{"name": "n", "description": "d", "strict": true,
            "input_schema": {"any_name": 1}}],
        "tool_choice": {"type": "none"},
        "thinking": {"type": "disabled"},
        "output_schema": {"any_name": 1},
        "metadata": {"any_name": "v"},
        "container": {"any_name": 1},
        "cache": [{"at": "system", "ttl": "1h"}, {"at": "tool", "index": 0},
            {"at": "part", "message": 0, "part": 0}]
    })
}

/// Every object in `value` that is this crate's own, as a JSON pointer: all
/// but the free-form ones.
fn own_objects(value: &Value, at: String, found: &mut Vec<String>) {
    const FREE: [&str; 5] = [
        "input",
        "input_schema",
        "output_schema",
        "metadata",
        "container",
    ];
    match value {
        Value::Object(map) => {
            found.push(at.clone());
            for (name, field) in map {
                if !FREE.contains(&name.as_str()) {
                    own_objects(field, format!("{at}/{name}"), found);
                }
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                own_objects(item, format!("{at}/{index}"), found);
            }
        }
        _ => {}
    }
}

#[test]
fn an_unknown_field_is_refused_by_name_in_every_object() {
    serde_json::from_value::<Request>(full()).expect("the full request reads");
    let mut objects = Vec::new();
    own_objects(&full(), String::new(), &mut objects);
    assert_eq!(objects.len(), 20, "{objects:?}");
    for pointer in &objects {
        let mut request = full();
        request.pointer_mut(pointer).expect("object")["inference_goe"] = json!("eu");
        let err = serde_json::from_value::<Request>(request)
            .expect_err(&format!("accepted at {pointer:?}"));
        assert!(
            err.to_string().contains("unknown field `inference_goe`"),
            "{pointer:?}: {err}"
        );
    }
    // Unit variants of the other tagged settings.
    for extra in [
        json!({"thinking": {"type": "between_tools", "inference_goe": 1}}),
        json!({"tool_choice": {"type": "any", "inference_goe": 1}}),
    ] {
        let mut request = full();
        for (name, field) in extra.as_object().expect("object") {
            request[name] = field.clone();
        }
        assert!(
            serde_json::from_value::<Request>(request).is_err(),
            "{extra}"
        );
    }
}

#[test]
fn a_request_still_refuses_a_field_given_twice() {
    let text = r#"{"model":"m","messages":[{"role":"user",
        "content":[{"type":"text","text":"a","text":"b"}]}]}"#;
    let err = serde_json::from_str::<Request>(text).expect_err("duplicate");
    assert!(err.to_string().contains("duplicate field"), "{err}");
}

/// Fails to compile when a part is added, so that [`full`] and the request's
/// copy of the parts get it.
#[test]
fn every_content_part_is_in_the_full_request() {
    let request: Request = serde_json::from_value(full()).expect("request");
    let mut seen = [false; 9];
    for part in request.messages.iter().flat_map(|m| &m.content) {
        seen[match part {
            ContentPart::Text { .. } => 0,
            ContentPart::Image { .. } => 1,
            ContentPart::ImageUrl { .. } => 2,
            ContentPart::Document { .. } => 3,
            ContentPart::DocumentUrl { .. } => 4,
            ContentPart::Thinking { .. } => 5,
            ContentPart::RedactedThinking { .. } => 6,
            ContentPart::ToolUse { .. } => 7,
            ContentPart::ToolResult { .. } => 8,
        }] = true;
    }
    assert_eq!(seen, [true; 9]);
}

/// The command's stderr for `request`, which must be a usage error with no
/// answer.
fn refused(request: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .arg("complete")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(request.as_bytes())
        .expect("write");
    let out = child.wait_with_output().expect("wait");
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    String::from_utf8(out.stderr).expect("utf-8")
}

#[test]
fn the_command_names_the_field_and_answers_nothing() {
    for request in [
        r#"{"model":"m","messages":[],"inference_goe":"a value not to echo"}"#,
        r#"{"model":"m","messages":[{"role":"user","content":[
            {"type":"text","text":"t","inference_goe":"a value not to echo"}]}]}"#,
    ] {
        assert_eq!(
            refused(request),
            "caig: unknown request field \"inference_goe\"\n"
        );
    }
}

#[test]
fn a_field_name_is_shown_escaped_and_cut() {
    let name = format!("\u{1b}[31m\nred{}", "x".repeat(500));
    let request = json!({"model": "m", "messages": [], name: 1}).to_string();
    let shown = refused(&request);
    assert_eq!(shown.lines().count(), 1, "{shown:?}");
    assert!(!shown.contains('\u{1b}'), "{shown:?}");
    assert!(shown.len() < 120, "{shown:?}");
}
