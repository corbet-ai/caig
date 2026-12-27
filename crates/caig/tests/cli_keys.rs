//! `--key-id`/`--keys`: the key's environment variable is looked up in a
//! `caik` registry, and its value reaches the header of the endpoint only:
//! no redirect is followed, and a named key that is absent stops the call.

use std::ffi::OsStr;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpListener;
use std::os::unix::ffi::OsStrExt;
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
    let envs: Vec<_> = envs
        .iter()
        .map(|(name, value)| (*name, OsStr::new(value)))
        .collect();
    caig_os(args, &envs)
}

fn caig_os(args: &[&str], envs: &[(&str, &OsStr)]) -> Output {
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
    replying_provider("HTTP/1.1 401 Unauthorized".to_string())
}

/// A provider that records one request head and answers with `status_and_headers`.
fn replying_provider(status_and_headers: String) -> (String, Receiver<String>) {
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
        let reply =
            format!("{status_and_headers}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        reader.get_mut().write_all(reply.as_bytes()).expect("reply");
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

/// A server nothing may talk to: `check` fails on any connection made so far.
struct Bystander(TcpListener);

impl Bystander {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.set_nonblocking(true).expect("nonblocking");
        Self(listener)
    }

    fn url(&self) -> String {
        format!("http://{}", self.0.local_addr().expect("address"))
    }

    fn check(&self, case: &str) {
        match self.0.accept() {
            Err(err) if err.kind() == ErrorKind::WouldBlock => {}
            other => panic!("{case}: a connection was made: {other:?}"),
        }
    }
}

#[test]
fn a_redirect_is_an_error_and_is_never_followed() {
    for provider in ["openai-compat", "anthropic"] {
        for mode in ["complete", "stream"] {
            for status in [301, 302, 303, 307, 308] {
                let case = format!("{provider} {mode} {status}");
                let other = Bystander::new();
                let (url, head) = replying_provider(format!(
                    "HTTP/1.1 {status} Moved\r\nLocation: {}/elsewhere",
                    other.url()
                ));
                let out = caig(
                    &[
                        mode,
                        "--provider",
                        provider,
                        "--endpoint",
                        &url,
                        "--key-env",
                        "CAIG_TEST_KEY",
                        "--timeout-secs",
                        "5",
                    ],
                    &[("CAIG_TEST_KEY", "not-a-real-value")],
                );
                head.recv().expect("a request reached the endpoint");
                other.check(&case);
                assert_eq!(out.status.code(), Some(1), "{case}: {out:?}");
                assert!(out.stdout.is_empty(), "{case}: {out:?}");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert_eq!(stderr.trim(), r#"{"kind":"provider"}"#, "{case}");
            }
        }
    }
}

#[test]
fn a_key_named_by_id_and_absent_stops_before_anything_is_sent() {
    let dir = TempDir::new().unwrap();
    let keys = registry(&dir, REGISTRY);
    let keys = keys.to_str().unwrap();
    let values = [
        ("unset", None),
        ("empty", Some(OsStr::new(""))),
        ("not UTF-8", Some(OsStr::from_bytes(b"k\xff"))),
    ];
    for provider in ["openai-compat", "anthropic"] {
        for mode in ["complete", "stream"] {
            for (name, value) in values {
                let case = format!("{provider} {mode} {name}");
                let endpoint = Bystander::new();
                let envs: Vec<_> = value
                    .map(|value| ("CAIG_TEST_KEY", value))
                    .into_iter()
                    .collect();
                let out = caig_os(
                    &[
                        mode,
                        "--provider",
                        provider,
                        "--endpoint",
                        &endpoint.url(),
                        "--key-id",
                        "local-main",
                        "--keys",
                        keys,
                        "--timeout-secs",
                        "2",
                    ],
                    &envs,
                );
                endpoint.check(&case);
                assert_eq!(out.status.code(), Some(1), "{case}: {out:?}");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert_eq!(stderr.trim(), r#"{"kind":"auth"}"#, "{case}");
            }
        }
    }
}

#[test]
fn a_key_goes_over_plain_http_to_this_machine_only() {
    // `.invalid` never resolves; 192.0.2.1 is a documentation address.
    for endpoint in [
        "http://provider.invalid",
        "HTTP://192.0.2.1:9",
        "http://127.0.0.1@192.0.2.1:9",
        "http://localhost.invalid",
        "provider.invalid:9",
    ] {
        for provider in ["anthropic", "openai-compat"] {
            let args = [
                "complete",
                "--provider",
                provider,
                "--endpoint",
                endpoint,
                "--key-env",
                "CAIG_TEST_KEY",
            ];
            let out = caig(&args, &[("CAIG_TEST_KEY", "not-a-real-value")]);
            let shown = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(2), "{provider} {endpoint}: {shown}");
            assert!(
                shown.contains("over https"),
                "{provider} {endpoint}: {shown}"
            );
            assert!(!shown.contains("not-a-real"), "{shown}");
        }
    }
}

#[test]
fn a_call_to_this_machine_takes_no_proxy() {
    for provider in ["anthropic", "openai-compat"] {
        let (endpoint, head) = refusing_provider();
        let proxy = Bystander::new();
        let proxy_url = proxy.url();
        let args = [
            "complete",
            "--provider",
            provider,
            "--endpoint",
            &endpoint,
            "--key-env",
            "CAIG_TEST_KEY",
            "--timeout-secs",
            "10",
        ];
        let out = caig(
            &args,
            &[
                ("CAIG_TEST_KEY", "not-a-real-value"),
                ("HTTP_PROXY", &proxy_url),
                ("http_proxy", &proxy_url),
                ("ALL_PROXY", &proxy_url),
            ],
        );
        // The proxy first: had it been used, the endpoint would hear nothing.
        proxy.check(provider);
        assert_eq!(out.status.code(), Some(1), "{provider}");
        let lines = head
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the endpoint was called");
        assert!(lines.contains("not-a-real-value"), "{provider}: {lines}");
    }
}

#[test]
fn an_invalid_registry_does_not_echo_key_id() {
    let dir = TempDir::new().unwrap();
    let cases = [
        (
            "invalid-env-name",
            "[[keys]]\nid = \"prod-anthropic\"\nkind = \"api-key\"\nholder = { env = { name = \"lower_case\" } }\n",
        ),
        (
            "duplicate-id",
            "[[keys]]\nid = \"prod-anthropic\"\nkind = \"api-key\"\nholder = { env = { name = \"KEY_ONE\" } }\n[[keys]]\nid = \"prod-anthropic\"\nkind = \"api-key\"\nholder = { env = { name = \"KEY_TWO\" } }\n",
        ),
        (
            "invalid-rotation",
            "[[keys]]\nid = \"prod-anthropic\"\nkind = \"api-key\"\nholder = { env = { name = \"KEY_ONE\" } }\nrotation = { interval_days = 0 }\n",
        ),
    ];
    for (kind, text) in cases {
        let keys = registry(&dir, text);
        let out = caig(
            &[
                "complete",
                "--key-id",
                "prod-anthropic",
                "--keys",
                keys.to_str().unwrap(),
            ],
            &[],
        );
        assert_eq!(out.status.code(), Some(2), "{kind}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(kind), "{kind}: {stderr}");
        assert!(!stderr.contains("prod-anthropic"), "{kind}: {stderr}");
    }
}

#[test]
fn non_utf8_key_env_for_openai_compat_fails_with_auth_without_sending() {
    for mode in ["complete", "stream"] {
        let endpoint = Bystander::new();
        let out = caig_os(
            &[
                mode,
                "--provider",
                "openai-compat",
                "--endpoint",
                &endpoint.url(),
                "--key-env",
                "CAIG_TEST_KEY",
                "--timeout-secs",
                "2",
            ],
            &[("CAIG_TEST_KEY", OsStr::from_bytes(b"k\xff"))],
        );
        endpoint.check(mode);
        assert_eq!(out.status.code(), Some(1), "{mode}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(stderr.trim(), r#"{"kind":"auth"}"#, "{mode}");
    }
}
