//! The harness/secret boundary, proven end to end:
//!
//! 1. a key reaches only the provider HTTP header — never argv, stdout,
//!    stderr, or an error, including on failure;
//! 2. `Debug` of the public request/response types redacts text bodies to
//!    lengths;
//! 3. a request file carrying a key-shaped field is refused with kind
//!    `unsupported` before any provider call;
//! 4. `--key-env` naming `PATH`/`HOME` (or nothing) is a usage error.
//!
//! No real key anywhere: the fake key is assembled from pieces on separate
//! lines (`let part_a = ...`), so no single source line is key-shaped.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

use caig::{
    ContentPart, GatewayError, Message, Request, Response, Role, StreamEvent, ToolDef, Usage,
};

/// A provider-shaped fake key assembled from pieces on separate lines
/// (RULES.md): each `let part_...` line is a declared assembly site.
fn boundary_key() -> String {
    let part_a = "sk";
    let part_b = "-ant-api03-";
    let part_c = "boundary-test-";
    let part_d = "0000000000";
    format!("{part_a}{part_b}{part_c}{part_d}")
}

const CANNED_REPLY: &str = r#"{"id":"msg_boundary","type":"message","role":"assistant","content":[{"type":"text","text":"boundary answer"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}"#;

/// A one-shot HTTP server on localhost: it records the raw request bytes and
/// answers a canned Messages reply, so a child run exercises the real
/// transport without any network.
fn spawn_canned_server() -> (u16, Arc<Mutex<Vec<u8>>>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
    let port = listener.local_addr().expect("local addr").port();
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_in_thread = Arc::clone(&recorded);
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept one connection");
        // Read headers and the full body so the check covers the entire HTTP
        // request, not just the header block.
        let mut reader = BufReader::new(stream);
        let mut buf = Vec::new();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            let read = reader.read_line(&mut line).expect("read request header");
            if read == 0 || line == "\r\n" {
                buf.extend_from_slice(line.as_bytes());
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_length = value.trim().parse().expect("parse content-length");
            }
            buf.extend_from_slice(line.as_bytes());
        }
        let mut body = vec![0u8; content_length];
        reader.read_exact(&mut body).expect("read request body");
        buf.extend_from_slice(&body);
        *recorded_in_thread.lock().expect("recorded lock") = buf;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            CANNED_REPLY.len(),
            CANNED_REPLY
        );
        reader
            .get_mut()
            .write_all(response.as_bytes())
            .expect("write response");
    });
    (port, recorded, handle)
}

/// A listener that only records whether anything connected: used to prove a
/// refused request makes no provider call.
fn spawn_recording_listener() -> (u16, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
    let port = listener.local_addr().expect("local addr").port();
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    (port, listener)
}

fn assert_no_connection(listener: &TcpListener) {
    match listener.accept() {
        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {}
        Ok(_) => panic!("a provider call was made"),
        Err(err) => panic!("unexpected accept error: {err}"),
    }
}

fn run_child(args: &[&str], stdin: &str, envs: &[(&str, &str)]) -> (Option<i32>, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .args(args)
        .envs(envs.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn caig");
    // Drop stdin before waiting: `wait_with_output` waits for every pipe
    // writer to close, and the child's stdin is one of them.
    {
        let mut pipe = child.stdin.take().expect("stdin");
        // A usage error may exit before reading the request.
        let _ = pipe.write_all(stdin.as_bytes());
    }
    let out = child.wait_with_output().expect("wait for caig");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Run the child with stdin held open and nothing written: a correct run
/// rejects an invalid `--key-env` before reading stdin, so it exits while
/// stdin is still open (and unwritten). Returns `None` for the exit code
/// when the child had to be killed after the deadline.
fn run_child_with_open_stdin(args: &[&str]) -> (Option<i32>, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn caig");
    let _stdin_stays_open = child.stdin.take().expect("stdin");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if child.try_wait().expect("try_wait").is_some() {
            break;
        }
        if std::time::Instant::now() >= deadline {
            child.kill().expect("kill blocked child");
            let _ = child.wait();
            return (None, String::new(), String::new());
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let out = child.wait_with_output().expect("wait for caig");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

const REQUEST_JSON: &str = r#"{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]}"#;

#[test]
fn the_key_reaches_only_the_provider_header() {
    let key = boundary_key();
    let (port, recorded, server) = spawn_canned_server();
    let endpoint = format!("http://127.0.0.1:{port}");
    let args = [
        "complete",
        "--provider",
        "anthropic",
        "--endpoint",
        &endpoint,
        "--key-env",
        "BOUNDARY_TEST_KEY",
    ];
    // argv carries only the variable name, never the key.
    assert!(!args.iter().any(|arg| arg.contains(&key)));
    let (code, stdout, stderr) = run_child(&args, REQUEST_JSON, &[("BOUNDARY_TEST_KEY", &key)]);
    server.join().expect("server thread");
    assert_eq!(code, Some(0), "stderr: {stderr}");
    assert!(!stdout.contains(&key), "stdout leaked the key: {stdout}");
    assert!(!stderr.contains(&key), "stderr leaked the key: {stderr}");
    let response: Response = serde_json::from_str(stdout.trim()).expect("parse Response");
    assert_eq!(response.text, "boundary answer");

    let raw = recorded.lock().expect("recorded lock").clone();
    let raw_text = String::from_utf8_lossy(&raw);
    assert_eq!(
        raw_text.matches(&key).count(),
        1,
        "the key must appear exactly once, in the header"
    );
    let key_line = raw_text
        .lines()
        .find(|line| line.contains(&key))
        .expect("key line");
    assert!(
        key_line.to_ascii_lowercase().starts_with("x-api-key:"),
        "key outside the x-api-key header: {key_line}"
    );
}

#[test]
fn a_failed_call_leaks_no_key() {
    let key = boundary_key();
    // Port 1 on localhost: nothing listens there (and a non-root user cannot
    // bind it), so connecting fails and the call fails with a transport kind;
    // the key must still not surface anywhere.
    let endpoint = "http://127.0.0.1:1";
    let (code, stdout, stderr) = run_child(
        &[
            "complete",
            "--provider",
            "anthropic",
            "--endpoint",
            endpoint,
            "--key-env",
            "BOUNDARY_TEST_KEY",
        ],
        REQUEST_JSON,
        &[("BOUNDARY_TEST_KEY", &key)],
    );
    assert_eq!(code, Some(1), "stderr: {stderr}");
    assert!(!stdout.contains(&key), "stdout leaked the key: {stdout}");
    assert!(!stderr.contains(&key), "stderr leaked the key: {stderr}");
    assert!(
        stderr.contains("\"kind\""),
        "structured kind expected: {stderr}"
    );
}

#[test]
fn debug_of_request_redacts_text_bodies() {
    let secret_text = "pasted-secret-value-never-printed";
    let request = Request {
        model: "test-model".to_string(),
        system: Some(secret_text.to_string()),
        messages: vec![Message {
            role: Role::User,
            content: vec![ContentPart::Text {
                text: secret_text.to_string(),
            }],
        }],
        max_tokens: None,
        temperature: None,
        tools: Vec::new(),
        stream: false,
        metadata: Default::default(),
        ..Default::default()
    };
    let shown = format!("{request:?}");
    assert!(!shown.contains(secret_text), "Debug leaked text: {shown}");
    assert!(
        shown.contains(&format!("<{} chars>", secret_text.chars().count())),
        "Debug should show the length: {shown}"
    );
    assert!(shown.contains("system_len"), "{shown}");

    // Tool definitions and tool inputs are bodies too: a key pasted into a
    // description, a schema example, or a tool input must not print.
    let with_tool = Request {
        tools: vec![ToolDef {
            name: "lookup".to_string(),
            description: secret_text.to_string(),
            input_schema: serde_json::json!({"type": "object", "example": secret_text}),
            strict: None,
        }],
        messages: vec![Message {
            role: Role::Assistant,
            content: vec![ContentPart::ToolUse {
                id: "call-1".to_string(),
                name: "lookup".to_string(),
                input: serde_json::json!({"q": secret_text}),
            }],
        }],
        ..request
    };
    let shown = format!("{with_tool:?}");
    assert!(
        !shown.contains(secret_text),
        "Debug leaked tool text: {shown}"
    );
}

#[test]
fn debug_of_response_and_stream_events_redacts_text_bodies() {
    let secret_text = "response-secret-never-printed";
    let response = Response {
        text: secret_text.to_string(),
        content: vec![ContentPart::Text {
            text: secret_text.to_string(),
        }],
        stop_reason: Some("end_turn".to_string()),
        stop_sequence: None,
        usage: Usage::default(),
        model_reported: None,
        request_id: None,
    };
    let shown = format!("{response:?}");
    assert!(!shown.contains(secret_text), "Debug leaked text: {shown}");
    assert!(shown.contains("text_len"), "{shown}");

    let events = [
        StreamEvent::TextDelta {
            text: secret_text.to_string(),
        },
        StreamEvent::ThinkingDelta {
            text: secret_text.to_string(),
        },
        StreamEvent::ToolInputDelta {
            id: "call-1".to_string(),
            partial_json: secret_text.to_string(),
        },
        StreamEvent::Error {
            error: GatewayError::Auth,
        },
    ];
    for event in &events {
        let shown = format!("{event:?}");
        assert!(!shown.contains(secret_text), "Debug leaked text: {shown}");
    }
}

#[test]
fn a_request_file_with_a_key_field_is_refused_before_any_call() {
    for field in ["api_key", "x-api-key", "Authorization", "authorization"] {
        let request = format!(r##"{{"model":"m","messages":[],"{field}":"should-not-be-used"}}"##);
        let file = tempfile::NamedTempFile::new().expect("request file");
        std::fs::write(file.path(), &request).expect("write request file");
        let (port, listener) = spawn_recording_listener();
        let endpoint = format!("http://127.0.0.1:{port}");
        let (code, stdout, stderr) = run_child(
            &[
                "complete",
                "--request",
                &file.path().to_string_lossy(),
                "--provider",
                "anthropic",
                "--endpoint",
                &endpoint,
            ],
            "",
            &[("ANTHROPIC_API_KEY", "unused")],
        );
        assert_eq!(code, Some(1), "{field}: stderr: {stderr}");
        assert_eq!(stderr.trim(), r#"{"kind":"unsupported"}"#, "{field}");
        assert!(stdout.is_empty(), "{field}: unexpected stdout: {stdout}");
        assert_no_connection(&listener);
    }
}

#[test]
fn invalid_key_env_is_rejected_before_reading_stdin() {
    for name in ["PATH", "HOME", ""] {
        // Stdin stays open with nothing written: reaching this assertion
        // (exit 2, quickly) proves validation preceded the stdin read.
        let (code, _stdout, stderr) =
            run_child_with_open_stdin(&["complete", "--provider", "anthropic", "--key-env", name]);
        assert_eq!(
            code,
            Some(2),
            "--key-env {name:?} must exit 2 before reading stdin: {stderr}"
        );
    }
}

#[test]
fn key_env_naming_path_home_or_nothing_is_a_usage_error() {
    for name in ["PATH", "HOME", ""] {
        let (code, _stdout, stderr) = run_child(
            &["complete", "--provider", "anthropic", "--key-env", name],
            REQUEST_JSON,
            &[],
        );
        assert_eq!(code, Some(2), "--key-env {name:?}: stderr: {stderr}");
    }
}
