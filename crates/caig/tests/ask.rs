//! `caig ask` against a provider on this machine: what is sent, what is printed, and that no half
//! answer passes for a whole one.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

/// What the provider does after it has read the request.
enum Reply {
    /// Answer with this status line, further headers and body, then close.
    With(&'static str, String),
    /// Keep the connection open and say nothing.
    Silence,
}

struct Request {
    head: String,
    body: Value,
}

fn provider(reply: Reply) -> (String, Receiver<Request>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let (sent, seen) = mpsc::channel();
    thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let mut reader = BufReader::new(stream);
        let (mut head, mut length) = (String::new(), 0);
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("head");
            if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = n.trim().parse().expect("length");
            }
            if line.trim().is_empty() {
                break;
            }
            head.push_str(&line);
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).expect("body");
        let body = serde_json::from_slice(&body).expect("JSON");
        sent.send(Request { head, body }).expect("record");
        match reply {
            Reply::With(status, rest) => {
                let text = format!("HTTP/1.1 {status}\r\nconnection: close\r\n{rest}");
                reader.get_mut().write_all(text.as_bytes()).expect("reply");
            }
            Reply::Silence => thread::sleep(Duration::from_secs(30)),
        }
    });
    (url, seen)
}

/// A stream that says `words` and ends for `reason`.
fn stream(words: &[&str], reason: &str) -> Reply {
    let mut events = vec![serde_json::json!({
        "type": "message_start",
        "message": { "id": "msg_7", "model": "real-model-2", "usage": { "input_tokens": 43 } },
    })];
    events.push(serde_json::json!({
        "type": "content_block_delta", "delta": { "type": "thinking_delta", "thinking": "hm" },
    }));
    events.extend(words.iter().map(|text| {
        serde_json::json!({
            "type": "content_block_delta", "delta": { "type": "text_delta", "text": text },
        })
    }));
    events.push(serde_json::json!({
        "type": "message_delta", "delta": { "stop_reason": reason }, "usage": { "output_tokens": 9 },
    }));
    events.push(serde_json::json!({ "type": "message_stop" }));
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    Reply::With(
        "200 OK",
        format!("content-type: text/event-stream\r\n\r\n{body}"),
    )
}

fn ask(url: &str, more: &[&str], question: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .args(["ask", "--endpoint", url, "--model", "some-model"])
        .args(["--key-env", "CAIG_TEST_KEY"])
        .args(more)
        .env_clear()
        .env("CAIG_TEST_KEY", "not-a-key")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn caig");
    // A usage error may end it before it reads.
    let _ = child
        .stdin
        .take()
        .expect("stdin")
        .write_all(question.as_bytes());
    child.wait_with_output().expect("wait for caig")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn the_question_goes_out_with_its_files_and_the_answer_comes_back_alone() {
    let dir = tempfile::tempdir().expect("folder");
    std::fs::write(dir.path().join("notes.md"), "Eggs, milk.").expect("write");
    let inputs = dir.path().to_str().expect("path");
    // The blank lines at the front are what is left of a thinking that was cut out.
    let (url, seen) = provider(stream(&["\n\nTwo ", "things."], "end_turn"));
    let more = [
        "--inputs",
        inputs,
        "--header",
        "X-Conversation: 12",
        "--max-tokens",
        "500",
    ];
    let out = ask(&url, &more, "How many things are on the list?\n");
    assert_eq!(
        (out.status.code(), text(&out.stdout), text(&out.stderr)),
        (Some(0), "Two things.\n".into(), String::new())
    );
    let request = seen.recv().expect("a request");
    let head = request.head.to_ascii_lowercase();
    assert!(head.starts_with("post /v1/messages "), "{head}");
    assert!(head.contains("x-conversation: 12\r\n"), "{head}");
    assert!(head.contains("x-api-key: not-a-key\r\n"), "{head}");
    assert!(head.contains("user-agent: caig/"), "{head}");
    assert_eq!(request.body["model"], "some-model");
    assert_eq!(request.body["max_tokens"], 500);
    assert_eq!(request.body["stream"], true);
    let parts = &request.body["messages"][0]["content"];
    let sent = parts[0]["text"].as_str().expect("the file");
    assert!(sent.contains("notes.md\">\nEggs, milk.\n</file>"), "{sent}");
    assert_eq!(parts[1]["text"], "How many things are on the list?\n");
    assert_eq!(parts.as_array().map(Vec::len), Some(2));
}

#[test]
fn as_json_it_says_who_answered_and_what_it_took() {
    let (url, _seen) = provider(stream(&["Yes."], "end_turn"));
    let out = ask(&url, &["--json"], "Is it?");
    assert_eq!(out.status.code(), Some(0));
    let line: Value = serde_json::from_slice(&out.stdout).expect("one JSON line");
    assert_eq!(
        (&line["result"], &line["is_error"]),
        (&"Yes.".into(), &false.into())
    );
    assert_eq!(line["usage"]["input_tokens"], 43);
    assert_eq!(line["modelUsage"]["real-model-2"]["outputTokens"], 9);
    assert_eq!(line["request_id"], "msg_7");
}

#[test]
fn an_answer_that_was_cut_off_is_an_error() {
    let (url, _seen) = provider(stream(&["<svg width="], "max_tokens"));
    let out = ask(&url, &["--json"], "Draw a circle.");
    assert_eq!(out.status.code(), Some(1));
    assert!(
        text(&out.stderr).contains("cut off"),
        "{}",
        text(&out.stderr)
    );
    let line: Value = serde_json::from_slice(&out.stdout).expect("one JSON line");
    assert_eq!(
        (&line["is_error"], &line["error"]["type"]),
        (&true.into(), &"cut_off".into())
    );
}

#[test]
fn a_provider_that_says_nothing_is_given_up() {
    let (url, _seen) = provider(Reply::Silence);
    let started = Instant::now();
    let out = ask(&url, &["--silent-secs", "1"], "Are you there?");
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
    assert_eq!((out.status.code(), text(&out.stdout)), (Some(1), "".into()));
    assert!(
        text(&out.stderr).contains("timed out"),
        "{}",
        text(&out.stderr)
    );
}

#[test]
fn too_many_requests_are_told_apart_with_the_time_to_wait() {
    let body =
        r#"{"type":"error","error":{"type":"rate_limit_error","message":"words of theirs"}}"#;
    let reply = format!(
        "retry-after: 7\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    );
    let (url, _seen) = provider(Reply::With("429 Too Many Requests", reply));
    let out = ask(&url, &["--json"], "Again?");
    assert_eq!(out.status.code(), Some(1));
    let line: Value = serde_json::from_slice(&out.stdout).expect("one JSON line");
    assert_eq!(
        (&line["error"]["code"], &line["retry_after"]),
        (&429.into(), &7.into())
    );
    let all = text(&out.stdout) + &text(&out.stderr);
    assert!(!all.contains("words of theirs"), "{all}");
}

#[test]
fn what_cannot_be_asked_is_said_before_anything_is_sent() {
    let nowhere = "http://127.0.0.1:1";
    let empty = ask(nowhere, &[], " \n");
    assert_eq!(empty.status.code(), Some(2));
    assert!(text(&empty.stderr).contains("no question"));
    // A key in an argument could be read by everybody here; it is not repeated either.
    let key = ask(
        nowhere,
        &["--header", "Authorization: Bearer abc123"],
        "Hi?",
    );
    assert_eq!(key.status.code(), Some(2));
    let said = text(&key.stderr);
    assert!(
        said.contains("--key-env") && !said.contains("abc123"),
        "{said}"
    );
}
