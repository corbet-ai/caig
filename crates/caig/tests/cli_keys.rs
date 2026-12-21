//! `--key-id`/`--keys`: the key's environment variable is looked up in a
//! `caik` registry, and its value reaches the provider's header only.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use tempfile::TempDir;

const REQUEST: &str =
    r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#;

const REGISTRY: &str = r#"
[[keys]]
id = "local-main"
kind = "api-key"
holder = { env = { name = "CAIG_TEST_KEY" } }

[[keys]]
id = "in-sops"
kind = "api-key"
holder = { sops_path = { path = "holder/place.yml" } }

[[keys]]
id = "a-certificate"
kind = "certificate"
holder = { env = { name = "CAIG_TEST_CERT" } }

[[keys]]
id = "shadows-path"
kind = "api-key"
holder = { env = { name = "PATH" } }
"#;

fn registry(dir: &TempDir, text: &str) -> PathBuf {
    let path = dir.path().join("keys.toml");
    std::fs::write(&path, text).expect("write registry");
    path
}

fn caig(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_caig"))
        .args(args)
        .env_clear()
        .envs(envs.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn caig");
    // A usage error may exit before reading the request.
    let _ = child
        .stdin
        .take()
        .expect("stdin")
        .write_all(REQUEST.as_bytes());
    child.wait_with_output().expect("wait for caig")
}

/// A provider that records one request head and refuses the credential.
fn refusing_provider() -> (String, Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let (sent, head) = mpsc::channel();
    thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let mut reader = BufReader::new(stream);
        let mut lines = String::new();
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("read head");
            if line == "\r\n" || line.is_empty() {
                break;
            }
            let line = line.to_ascii_lowercase();
            if let Some(value) = line.strip_prefix("content-length:") {
                length = value.trim().parse().expect("length");
            }
            lines.push_str(&line);
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).expect("read body");
        sent.send(lines).expect("report");
        reader
            .get_mut()
            .write_all(
                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .expect("reply");
    });
    (url, head)
}

#[test]
fn key_id_names_the_variable_the_provider_header_is_read_from() {
    let dir = TempDir::new().unwrap();
    let keys = registry(&dir, REGISTRY);
    for (provider, header) in [
        ("openai-compat", "authorization: bearer from-registry\r\n"),
        ("anthropic", "x-api-key: from-registry\r\n"),
    ] {
        let (url, head) = refusing_provider();
        let out = caig(
            &[
                "complete",
                "--provider",
                provider,
                "--endpoint",
                &url,
                "--key-id",
                "local-main",
                "--keys",
                keys.to_str().unwrap(),
            ],
            &[
                ("CAIG_TEST_KEY", "from-registry"),
                ("ANTHROPIC_API_KEY", "from-default"),
            ],
        );
        assert_eq!(out.status.code(), Some(1), "{provider}: {out:?}");
        let head = head.recv().expect("a request reached the provider");
        assert!(head.contains(header), "{provider}: {head}");
        assert!(!format!("{out:?}").contains("from-registry"), "{out:?}");
    }
}

#[test]
fn a_key_id_that_gives_no_variable_is_a_usage_error_that_says_why() {
    let dir = TempDir::new().unwrap();
    let keys = registry(&dir, REGISTRY);
    let keys = keys.to_str().unwrap();
    for (id, why) in [
        ("absent", "no such key"),
        ("in-sops", "sops_path"),
        ("a-certificate", "not an API key or OAuth token"),
    ] {
        let out = caig(&["complete", "--key-id", id, "--keys", keys], &[]);
        assert_eq!(out.status.code(), Some(2), "{id}: {out:?}");
        assert!(out.stdout.is_empty(), "{id}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(why), "{id}: {stderr}");
        assert!(!stderr.contains("holder/place.yml"), "{id}: {stderr}");
    }
    let out = caig(
        &["complete", "--key-id", "shadows-path", "--keys", keys],
        &[],
    );
    assert_eq!(out.status.code(), Some(2), "{out:?}");
}

#[test]
fn an_invalid_registry_is_a_usage_error_without_its_values() {
    let dir = TempDir::new().unwrap();
    let keys = registry(
        &dir,
        "[[keys]]\nid = \"a\"\nkind = \"api-key\"\nholder = { env = { name = \"lower_case\" } }\n",
    );
    let out = caig(
        &[
            "complete",
            "--key-id",
            "a",
            "--keys",
            keys.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("invalid-env-name"), "{stderr}");
    assert!(!stderr.contains("lower_case"), "{stderr}");
}

#[test]
fn key_id_needs_keys_and_excludes_key_env() {
    let dir = TempDir::new().unwrap();
    let keys = registry(&dir, REGISTRY);
    let keys = keys.to_str().unwrap();
    for args in [
        &["complete", "--key-id", "local-main"][..],
        &["complete", "--keys", keys],
        &[
            "complete",
            "--key-id",
            "local-main",
            "--keys",
            keys,
            "--key-env",
            "OTHER",
        ],
    ] {
        let out = caig(args, &[]);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {out:?}");
    }
    // A key that resolves changes nothing offline: no secret is read.
    let out = caig(&["complete", "--key-id", "local-main", "--keys", keys], &[]);
    assert!(out.status.success(), "{out:?}");
}
