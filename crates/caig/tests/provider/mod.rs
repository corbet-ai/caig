//! A provider on this machine for the tests of the commands: it notes what it is sent and gives
//! the replies it was told to, one for each call.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

use serde_json::Value;

/// What the provider does after it has read a request.
pub enum Reply {
    /// Answer with this status line, further headers and body, then close.
    With(&'static str, String),
    /// Keep the connection open and say nothing.
    #[allow(dead_code, reason = "not every command is tested against silence")]
    Silence,
}

pub struct Request {
    pub head: String,
    /// `null` for a request without a body.
    pub body: Value,
}

/// The address of a provider that gives `replies` one after the other, and what it was sent. A
/// call beyond the last reply finds nobody there.
pub fn provider(replies: impl IntoIterator<Item = Reply>) -> (String, Receiver<Request>) {
    let replies: Vec<Reply> = replies.into_iter().collect();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let (sent, seen) = mpsc::channel();
    thread::spawn(move || {
        for reply in replies {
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
            let body = match body.as_slice() {
                [] => Value::Null,
                json => serde_json::from_slice(json).expect("JSON"),
            };
            sent.send(Request { head, body }).expect("record");
            match reply {
                Reply::With(status, rest) => {
                    let text = format!("HTTP/1.1 {status}\r\nconnection: close\r\n{rest}");
                    reader.get_mut().write_all(text.as_bytes()).expect("reply");
                }
                Reply::Silence => thread::sleep(Duration::from_secs(30)),
            }
        }
    });
    (url, seen)
}

/// Run `caig` with `args`, `words` on its standard input, and a key under the name `key_env`.
pub fn caig(key_env: &str, args: &[&str], words: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .args(args)
        .env_clear()
        .env(key_env, "not-a-key")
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
        .write_all(words.as_bytes());
    child.wait_with_output().expect("wait for caig")
}

pub fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}
