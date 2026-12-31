//! `caig ask`: one question in words, with the files it speaks of, and one answer.
//!
//! `complete` and `stream` carry a request that somebody built. Whoever only has a text would have
//! to build one, put the files into it, keep the pieces of a stream together and tell an answer
//! from half of one. That is done here, once.
//!
//! An answer comes back whole or not at all. One that was cut off, refused by a filter or came
//! without a word is an error, because it looks like an answer: whoever stores it as a file finds
//! out much later. The answer is streamed inside, although it is printed at the end: a long one
//! leaves a plain request silent for minutes, and proxies on the way end silent connections.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use caih::ErrorKind;
use serde_json::{Value, json};

use crate::cli::{AccessArgs, CliProvider, Exit, Line, exit_gateway, exit_success, exit_usage};
use crate::error::GatewayError;
use crate::types::{ContentPart, Message, Request, Role, StreamEvent, Usage};

/// The most all input files may weigh together. Providers take about 32 MB in one request, and
/// base64 makes a third more of a picture.
const MAX_INPUT_BYTES: u64 = 20 * 1024 * 1024;

/// Flags of `caig ask`.
#[derive(Debug, clap::Args)]
pub struct AskArgs {
    /// The model to ask, by the provider's own name.
    #[arg(long)]
    pub model: String,

    /// A folder with the files the question speaks of: texts, pictures (PNG, JPEG, GIF, WebP) and
    /// PDFs. They go along under their names. A folder that is not there holds no files.
    #[arg(long, value_name = "DIR")]
    pub inputs: Option<PathBuf>,

    /// The most tokens the answer may take, the model's thinking included.
    #[arg(long, value_name = "TOKENS", default_value_t = 32_000)]
    pub max_tokens: u32,

    /// Give up when the provider sends nothing at all for this long. Its signs of life count, so
    /// a model may think for longer than this.
    #[arg(long, value_name = "SECONDS", default_value_t = 90)]
    pub silent_secs: u64,

    /// Print one JSON line in the form of Claude Code's `--output-format json` (`result`,
    /// `is_error`, `usage`), for an error too, and not the answer alone.
    #[arg(long)]
    pub json: bool,

    #[command(flatten)]
    pub access: AccessArgs,
}

/// What came back.
#[derive(Debug, Default)]
pub(crate) struct Reply {
    pub(crate) text: String,
    pub(crate) usage: Usage,
    pub(crate) stop_reason: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) request_id: Option<String>,
}

/// Why there is no answer: a kind for programs, the HTTP status it stands for, and words for
/// people. No number stands in the words: `caih` reads what a starter says and would take a 402
/// that counts tokens for a bill.
#[derive(Debug)]
pub(crate) struct Fault {
    pub(crate) kind: ErrorKind,
    pub(crate) code: Option<u16>,
    pub(crate) words: String,
    pub(crate) retry_after_secs: Option<u64>,
}

impl Fault {
    pub(crate) fn new(kind: ErrorKind, words: &str) -> Self {
        Fault {
            kind,
            code: None,
            words: words.to_owned(),
            retry_after_secs: None,
        }
    }
}

impl From<&GatewayError> for Fault {
    fn from(err: &GatewayError) -> Self {
        let info = err.to_error_info();
        let (code, words) = match err {
            GatewayError::Auth => (
                Some(401),
                "the key was refused or is missing (unauthorized)",
            ),
            GatewayError::RateLimited { .. } => (Some(429), "too many requests for now"),
            GatewayError::PaymentRequired => (Some(402), "payment required"),
            GatewayError::QuotaExceeded => (None, "the quota is used up"),
            GatewayError::Network | GatewayError::Transport => {
                (None, "network error: no connection, or it broke off")
            }
            GatewayError::Provider { status } => (*status, "the provider failed or turned it down"),
            GatewayError::Unparsable { .. } => (None, "the reply could not be read"),
            GatewayError::Unsupported => (None, "not sent: this provider takes no such request"),
        };
        // A reply nobody can read is the provider's failure. "Unparsable" would say it of ours: that
        // is what `caih` calls the output of a program it cannot read.
        let kind = match err {
            GatewayError::Unparsable { .. } => ErrorKind::ProviderError,
            _ => info.kind,
        };
        Fault {
            kind,
            code,
            words: words.to_owned(),
            retry_after_secs: info.retry_after_secs,
        }
    }
}

/// Ask, print, and say by the exit code whether there is an answer: `0` yes, `1` no, `2` when
/// nothing could be sent.
pub(crate) fn run(args: &AskArgs) -> ExitCode {
    let say = |reply: &Reply, fault: Option<&Fault>| print("ask", args.json, reply, fault);
    let (request, line) = match prepare(args) {
        Ok(ready) => ready,
        Err(Exit::Usage) => return exit_usage(),
        Err(Exit::Gateway(err)) => return say(&Reply::default(), Some(&(&err).into())),
    };
    match ask(line, request, Duration::from_secs(args.silent_secs)) {
        Ok(reply) => say(&reply, fault_of(&reply).as_ref()),
        Err(fault) => say(&Reply::default(), Some(&fault)),
    }
}

/// The request and the way to the provider.
fn prepare(args: &AskArgs) -> Result<(Request, Line), Exit> {
    let usage = |why: String| {
        let _ = writeln!(io::stderr(), "caig ask: {why}");
        Exit::Usage
    };
    // Settled before the question is read: what cannot be sent need not be typed first.
    let key_env = args.access.key_name()?;
    let mut content = match &args.inputs {
        Some(dir) => files(dir).map_err(usage)?,
        None => Vec::new(),
    };
    let mut question = String::new();
    io::stdin()
        .read_to_string(&mut question)
        .map_err(|e| usage(format!("the question on standard input: {e}")))?;
    if question.trim().is_empty() {
        return Err(usage("there is no question on standard input".into()));
    }
    // The files first and what to do with them last: read in this order it is still fresh.
    content.push(ContentPart::Text { text: question });
    let request = Request {
        model: args.model.clone(),
        messages: vec![Message {
            role: Role::User,
            content,
        }],
        max_tokens: Some(args.max_tokens),
        stream: true,
        ..Request::default()
    };
    let line = args.access.open(CliProvider::Anthropic, key_env)?;
    Ok((request, line))
}

/// Send `request` and put the answer together. The call runs beside this function, which only
/// watches how long the provider has been silent: a read that waits cannot be stopped from
/// outside, and one that never ends would hold its caller for the whole timeout.
fn ask(line: Line, request: Request, silent: Duration) -> Result<Reply, Fault> {
    let heard = line.heard.clone();
    let (tell, told) = mpsc::channel();
    thread::spawn(move || {
        let _ = tell.send(collect(&line, &request));
    });
    loop {
        let left = silent.saturating_sub(heard.silent_for());
        if left.is_zero() {
            let words = "timed out: the provider sent nothing for too long";
            return Err(Fault::new(ErrorKind::NetworkError, words));
        }
        match told.recv_timeout(left) {
            Ok(reply) => return reply.map_err(|err| (&err).into()),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err((&GatewayError::Transport).into()),
        }
    }
}

fn collect(line: &Line, request: &Request) -> Result<Reply, GatewayError> {
    let mut reply = Reply::default();
    line.provider
        .stream(request, line.key.as_deref(), &mut |event| match event {
            StreamEvent::Started {
                model_reported,
                request_id,
            } => {
                reply.model = model_reported;
                reply.request_id = request_id;
            }
            StreamEvent::TextDelta { text } => reply.text.push_str(&text),
            StreamEvent::UsageUpdate { usage } => reply.usage = usage,
            StreamEvent::Done { stop_reason, .. } => reply.stop_reason = stop_reason,
            // Thinking is not part of the answer, and no tools are offered.
            _ => {}
        })?;
    // Where a provider cuts the thinking out of the text, blank lines stay at the front. An SVG
    // or XML file must not begin with one.
    let blank = reply.text.len() - reply.text.trim_start_matches(['\r', '\n']).len();
    reply.text.drain(..blank);
    Ok(reply)
}

/// Why a reply that arrived in full is no answer; `None` when it is one.
fn fault_of(reply: &Reply) -> Option<Fault> {
    match reply.stop_reason.as_deref() {
        // The limit asked for, or a lower one of the provider: both happen.
        Some("max_tokens" | "length" | "model_context_window_exceeded") => Some(Fault::new(
            ErrorKind::CutOff,
            "the answer was cut off before its end",
        )),
        Some("refusal" | "content_filter") => Some(Fault::new(
            ErrorKind::Refused,
            "a filter of the provider refused the question or the answer",
        )),
        _ if reply.text.trim().is_empty() => Some(Fault::new(
            ErrorKind::Empty,
            "the answer came without a word",
        )),
        _ => None,
    }
}

/// Print what `caig COMMAND` has to say, and end with `0` when that is an answer.
pub(crate) fn print(command: &str, json: bool, reply: &Reply, fault: Option<&Fault>) -> ExitCode {
    let mut out = if json {
        in_json(reply, fault).to_string()
    } else {
        reply.text.clone()
    };
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if let Some(fault) = fault {
        let _ = writeln!(io::stderr(), "caig {command}: {}", fault.words);
    }
    let mut stdout = io::stdout().lock();
    let printed = stdout
        .write_all(out.as_bytes())
        .and_then(|()| stdout.flush());
    if fault.is_none() && printed.is_ok() {
        exit_success()
    } else {
        exit_gateway()
    }
}

/// The form of Claude Code's `--output-format json`, as far as `caih` reads it: a starter that
/// ends in `caig ask` is read like one that ends in Claude Code.
fn in_json(reply: &Reply, fault: Option<&Fault>) -> Value {
    let usage = &reply.usage;
    let mut line = json!({
        "type": "result",
        "subtype": if fault.is_some() { "error" } else { "success" },
        "is_error": fault.is_some(),
        "result": reply.text,
        "stop_reason": reply.stop_reason,
        "request_id": reply.request_id,
        "usage": {
            "input_tokens": usage.tokens_in,
            "output_tokens": usage.tokens_out,
            "cache_read_input_tokens": usage.tokens_cached,
            "cache_creation_input_tokens": usage.tokens_cache_written,
        },
    });
    if let Some(model) = &reply.model {
        line["modelUsage"] = json!({
            model: { "inputTokens": usage.tokens_in, "outputTokens": usage.tokens_out },
        });
    }
    if let Some(fault) = fault {
        line["error"] = json!({ "type": fault.kind, "code": fault.code, "message": fault.words });
        if let Some(secs) = fault.retry_after_secs {
            line["retry_after"] = json!(secs);
        }
    }
    line
}

/// The files of `dir` and the folders in it as parts of the question, by name, each under the
/// name the question knows it by: the path as it was given here.
fn files(dir: &Path) -> Result<Vec<ContentPart>, String> {
    let mut parts = Vec::new();
    let mut left = MAX_INPUT_BYTES;
    match std::fs::symlink_metadata(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", dir.display())),
        Ok(meta) if meta.is_dir() => folder(dir, &mut parts, &mut left)?,
        Ok(_) => return Err(format!("{}: not a folder", dir.display())),
    }
    Ok(parts)
}

fn folder(dir: &Path, parts: &mut Vec<ContentPart>, left: &mut u64) -> Result<(), String> {
    let at = |path: &Path, why: &dyn std::fmt::Display| format!("{}: {why}", path.display());
    let mut paths = std::fs::read_dir(dir)
        .and_then(|entries| {
            entries
                .map(|entry| Ok(entry?.path()))
                .collect::<io::Result<Vec<_>>>()
        })
        .map_err(|e| at(dir, &e))?;
    paths.sort();
    for path in paths {
        let meta = std::fs::symlink_metadata(&path).map_err(|e| at(&path, &e))?;
        if meta.is_dir() {
            folder(&path, parts, left)?;
            continue;
        }
        // A link could lead to any file of this account, and what it leads to would be sent away.
        if !meta.is_file() {
            return Err(at(&path, &"neither a plain file nor a folder"));
        }
        *left = left.checked_sub(meta.len()).ok_or_else(|| {
            format!(
                "the input files are over {} MB together",
                MAX_INPUT_BYTES / 1024 / 1024
            )
        })?;
        let bytes = std::fs::read(&path).map_err(|e| at(&path, &e))?;
        let name = path.to_string_lossy();
        parts.extend(part(&name, bytes).ok_or_else(|| {
            at(
                &path,
                &"neither a text, a picture nor a PDF, so it cannot be sent along",
            )
        })?);
    }
    Ok(())
}

/// One file as parts. Its own bytes say what it is; the ending of a name can be wrong, and a
/// provider refuses a picture under the wrong type.
fn part(name: &str, bytes: Vec<u8>) -> Option<Vec<ContentPart>> {
    let picture = match bytes.as_slice() {
        [0x89, b'P', b'N', b'G', ..] => Some("image/png"),
        [0xff, 0xd8, 0xff, ..] => Some("image/jpeg"),
        [b'G', b'I', b'F', b'8', ..] => Some("image/gif"),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => Some("image/webp"),
        _ => None,
    };
    if let Some(media_type) = picture {
        return Some(vec![
            // A picture has no field for its name.
            ContentPart::Text {
                text: format!("{name}:"),
            },
            ContentPart::Image {
                media_type: media_type.to_owned(),
                data_b64: STANDARD.encode(bytes),
            },
        ]);
    }
    if bytes.starts_with(b"%PDF-") {
        return Some(vec![ContentPart::Document {
            media_type: "application/pdf".to_owned(),
            data_b64: STANDARD.encode(bytes),
            title: Some(name.to_owned()),
        }]);
    }
    let text = String::from_utf8(bytes)
        .ok()
        .filter(|t| !t.contains('\0'))?;
    let name = name.replace('"', "'");
    Some(vec![ContentPart::Text {
        text: format!("<file name=\"{name}\">\n{text}\n</file>"),
    }])
}

#[cfg(test)]
mod tests {
    use super::*;
    use caih::harness::{Output, parse};
    use caih::proc::Outcome;

    /// What `caih` makes of a starter that ends like this.
    fn read(reply: &Reply, fault: Option<&Fault>) -> (caih::Parsed, Option<ErrorKind>) {
        let stdout = in_json(reply, fault).to_string();
        let parsed = parse(Output::ClaudeJson, &stdout);
        let out = Outcome {
            code: Some(i32::from(fault.is_some())),
            stdout,
            stderr: fault.map_or(String::new(), |f| format!("caig ask: {}\n", f.words)),
            timed_out: false,
            seconds: 0.1,
        };
        let kind = caih::error::classify_outcome(&out, parsed.error).map(|info| info.kind);
        (parsed, kind)
    }

    #[test]
    fn an_answer_is_read_like_one_of_claude_code() {
        let reply = Reply {
            text: "Hello".into(),
            usage: Usage {
                tokens_in: Some(43),
                tokens_out: Some(235),
                tokens_cached: Some(7),
                ..Usage::default()
            },
            stop_reason: Some("end_turn".into()),
            model: Some("big/model-1:free".into()),
            request_id: Some("msg_1".into()),
        };
        assert!(fault_of(&reply).is_none());
        let (parsed, kind) = read(&reply, None);
        assert_eq!((parsed.response.as_str(), kind), ("Hello", None));
        assert_eq!((parsed.tokens_in, parsed.tokens_out), (Some(43), Some(235)));
        assert_eq!(parsed.tokens_cached, Some(7));
        assert_eq!(parsed.model.as_deref(), Some("big/model-1:free"));
    }

    #[test]
    fn every_failure_keeps_its_kind_on_the_way_through_caih() {
        let limited = GatewayError::RateLimited {
            retry_after_secs: Some(7),
        };
        let provider = |status| GatewayError::Provider { status };
        for (err, want) in [
            (GatewayError::Auth, ErrorKind::AuthError),
            (limited.clone(), ErrorKind::RateLimit),
            (GatewayError::PaymentRequired, ErrorKind::PaymentRequired),
            (GatewayError::QuotaExceeded, ErrorKind::QuotaExceeded),
            (GatewayError::Network, ErrorKind::NetworkError),
            (GatewayError::Transport, ErrorKind::NetworkError),
            (provider(Some(500)), ErrorKind::ProviderError),
            (provider(None), ErrorKind::ProviderError),
            (
                GatewayError::Unparsable { len: 429 },
                ErrorKind::ProviderError,
            ),
            // Never sent: it must not count against anybody.
            (GatewayError::Unsupported, ErrorKind::Unsupported),
        ] {
            let (_, kind) = read(&Reply::default(), Some(&(&err).into()));
            assert_eq!(kind, Some(want), "{err:?}");
        }
        let (parsed, _) = read(&Reply::default(), Some(&(&limited).into()));
        assert_eq!(parsed.retry_after_secs, Some(7));
    }

    #[test]
    fn half_an_answer_is_none() {
        let ended = |text: &str, reason: Option<&str>| {
            let reply = Reply {
                text: text.into(),
                stop_reason: reason.map(str::to_owned),
                ..Reply::default()
            };
            fault_of(&reply).map(|fault| fault.kind)
        };
        assert_eq!(ended("whole", Some("end_turn")), None);
        assert_eq!(ended("whole", Some("stop")), None);
        // Some providers name no reason.
        assert_eq!(ended("whole", None), None);
        assert_eq!(ended("<svg", Some("max_tokens")), Some(ErrorKind::CutOff));
        assert_eq!(ended("<svg", Some("length")), Some(ErrorKind::CutOff));
        assert_eq!(ended("I", Some("refusal")), Some(ErrorKind::Refused));
        assert_eq!(ended(" \n", Some("end_turn")), Some(ErrorKind::Empty));
    }

    #[test]
    fn files_go_along_under_the_names_the_question_uses() {
        let dir = tempfile::tempdir().unwrap();
        let inputs = dir.path().join("inputs");
        assert_eq!(files(&inputs), Ok(Vec::new()), "no folder, no files");
        std::fs::create_dir_all(inputs.join("sub")).unwrap();
        std::fs::write(inputs.join("b.md"), "# B").unwrap();
        // A picture under the wrong ending is still sent as what it is.
        std::fs::write(inputs.join("a.png"), b"\xff\xd8\xff\xe0jpeg").unwrap();
        std::fs::write(inputs.join("sub/c.pdf"), b"%PDF-1.7").unwrap();
        let shown = |part: &ContentPart| match part {
            ContentPart::Text { text } => text.clone(),
            ContentPart::Image { media_type, .. } => media_type.clone(),
            ContentPart::Document { title, .. } => title.clone().unwrap(),
            other => panic!("{other:?}"),
        };
        let at = |name: &str| inputs.join(name).to_string_lossy().into_owned();
        let got: Vec<String> = files(&inputs).unwrap().iter().map(shown).collect();
        assert_eq!(
            got,
            [
                format!("{}:", at("a.png")),
                "image/jpeg".to_owned(),
                format!("<file name=\"{}\">\n# B\n</file>", at("b.md")),
                at("sub/c.pdf"),
            ]
        );
    }

    #[test]
    fn what_cannot_be_sent_along_is_named_and_nothing_is_sent() {
        let dir = tempfile::tempdir().unwrap();
        let refused = |name: &str| {
            let why = files(dir.path()).unwrap_err();
            assert!(why.contains(name), "{why}");
            std::fs::remove_file(dir.path().join(name)).unwrap();
        };
        std::fs::write(dir.path().join("song.ogg"), b"OggS\0\0").unwrap();
        refused("song.ogg");
        std::os::unix::fs::symlink("/etc/hostname", dir.path().join("link.txt")).unwrap();
        refused("link.txt");
        let file = std::fs::File::create(dir.path().join("big.txt")).unwrap();
        file.set_len(MAX_INPUT_BYTES + 1).unwrap();
        assert!(files(dir.path()).unwrap_err().contains("over 20 MB"));
    }
}
