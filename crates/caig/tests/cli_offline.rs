//! End-to-end tests of the `caig` binary in offline mode: both modes print
//! the canned reply with no network and no secret read.

use std::io::Write;
use std::process::{Command, Stdio};

use caig::{Request, Response, StreamEvent};

const REQUEST_JSON: &str = r#"{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]}"#;

fn run_cli(args: &[&str], stdin: &str) -> (bool, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .args(args)
        .env("DEFINITELY_UNSET_VAR_XYZ", "")
        .env_remove("DEFINITELY_UNSET_VAR_XYZ")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn caig");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(stdin.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait for caig");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn complete_prints_the_fixture_reply() {
    let fixture = tempfile::NamedTempFile::new().expect("fixture file");
    std::fs::write(fixture.path(), "canned offline reply").expect("write fixture");
    let fixture_arg = fixture.path().to_string_lossy().into_owned();

    let (ok, stdout, _stderr) = run_cli(
        &[
            "complete",
            "--provider",
            "offline",
            "--fixture",
            &fixture_arg,
        ],
        REQUEST_JSON,
    );
    assert!(ok, "complete should succeed");
    let response: Response = serde_json::from_str(stdout.trim()).expect("parse Response");
    assert_eq!(response.text, "canned offline reply");
    assert_eq!(response.stop_reason.as_deref(), Some("end_turn"));
}

#[test]
fn stream_prints_ndjson_ending_in_done() {
    let (ok, stdout, _stderr) = run_cli(&["stream"], REQUEST_JSON);
    assert!(ok, "stream should succeed");
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(lines.len() >= 2, "expected at least 2 events: {lines:?}");
    let events: Vec<StreamEvent> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("parse StreamEvent"))
        .collect();
    assert!(matches!(events[0], StreamEvent::TextDelta { .. }));
    assert!(matches!(events.last().unwrap(), StreamEvent::Done { .. }));
}

#[test]
fn malformed_request_exits_2() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .arg("complete")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn caig");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"not json")
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait for caig");
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn unset_key_env_still_succeeds_offline() {
    let (ok, stdout, _stderr) = run_cli(
        &[
            "complete",
            "--provider",
            "offline",
            "--key-env",
            "DEFINITELY_UNSET_VAR_XYZ",
        ],
        REQUEST_JSON,
    );
    assert!(ok, "offline must not read any secret");
    let response: Response = serde_json::from_str(stdout.trim()).expect("parse Response");
    assert_eq!(response.text, "(offline)");
}

#[test]
fn request_json_reads_the_shared_type() {
    let request: Request = serde_json::from_str(REQUEST_JSON).expect("parse Request");
    assert_eq!(request.model, "test-model");
}
