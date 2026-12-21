//! The `caig` command line: one `Request` in, one `Response` (or one
//! `StreamEvent` per line when streaming) out.
//!
//! Exit codes: `0` success; `2` usage or parse error; `1` gateway error.
//! A gateway error is reported on stderr as `{"kind":"..."}` holding the
//! stable kind only — never provider free text, and never a key. The key,
//! when a provider needs one, is read only from the environment variable
//! named by `--key-env`; it never enters argv, a file, or a log.

use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use crate::error::GatewayError;
use crate::provider::{OfflineProvider, Provider};
use crate::types::Request;

/// Process exit codes of the `caig` binary.
pub fn exit_success() -> ExitCode {
    ExitCode::from(0)
}

/// A gateway call failed; the structured kind went to stderr.
pub fn exit_gateway() -> ExitCode {
    ExitCode::from(1)
}

/// Usage error or unparseable request.
pub fn exit_usage() -> ExitCode {
    ExitCode::from(2)
}

/// Built-in offline reply (served without `--fixture`).
const DEFAULT_OFFLINE_REPLY: &str = "(offline)";

/// Where direct model calls enter: a `Request` JSON in (stdin or
/// `--request FILE`) and either one `Response` JSON object or, for
/// `stream`, one `StreamEvent` JSON object per line out.
#[derive(Debug, Parser)]
#[command(name = "caig", version)]
pub struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Complete the request and print one `Response` JSON object.
    Complete(CallArgs),
    /// Stream the request; print one `StreamEvent` JSON object per line.
    Stream(CallArgs),
}

/// The provider to call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliProvider {
    /// Deterministic canned reply from a local fixture; no network, no key.
    Offline,
}

/// Flags shared by `complete` and `stream`.
#[derive(Debug, clap::Args)]
pub struct CallArgs {
    /// Read the `Request` JSON from this file instead of stdin.
    #[arg(long)]
    pub request: Option<PathBuf>,

    /// The provider to call.
    #[arg(long, value_enum, default_value_t = CliProvider::Offline)]
    pub provider: CliProvider,

    /// The provider endpoint URL. Operator-supplied data, accepted and
    /// recorded; the offline provider does not use it.
    #[arg(long)]
    pub endpoint: Option<String>,

    /// Name of the environment variable holding the API key. The key itself
    /// is read only from that variable, never from argv; the offline
    /// provider ignores this flag and reads no secret.
    #[arg(long = "key-env")]
    pub key_env: Option<String>,

    /// Per-call timeout in seconds.
    #[arg(long = "timeout-secs", default_value_t = 600)]
    pub timeout_secs: u64,

    /// Offline reply text file. Defaults to a built-in `(offline)` reply.
    #[arg(long)]
    pub fixture: Option<PathBuf>,
}

/// Run the CLI and return the process exit code.
pub fn run() -> ExitCode {
    match Cli::try_parse() {
        Ok(cli) => cli.run(),
        Err(err) => {
            let _ = err.print();
            // clap renders `--help`/`--version` as errors; keep 0 for those.
            if err.use_stderr() {
                exit_usage()
            } else {
                exit_success()
            }
        }
    }
}

impl Cli {
    fn run(self) -> ExitCode {
        let (args, streaming) = match self.command {
            Cmd::Complete(args) => (args, false),
            Cmd::Stream(args) => (args, true),
        };
        match execute(&args, streaming) {
            Ok(()) => exit_success(),
            Err(Exit::Usage) => exit_usage(),
            Err(Exit::Gateway(err)) => {
                let _ = writeln!(io::stderr(), "{}", gateway_error_json(&err));
                exit_gateway()
            }
        }
    }
}

/// How a run failed, at the granularity the exit codes need.
enum Exit {
    Usage,
    Gateway(GatewayError),
}

fn execute(args: &CallArgs, streaming: bool) -> Result<(), Exit> {
    // Accepted and recorded; the offline provider does not use the endpoint.
    let _endpoint = args.endpoint.as_deref();
    let _timeout_secs = args.timeout_secs;

    let mut req = read_request(args.request.as_deref()).map_err(|_| Exit::Usage)?;
    if streaming {
        req.stream = true;
    }

    let reply = load_reply(args.fixture.as_deref()).map_err(|_| Exit::Usage)?;
    let provider = OfflineProvider::new(reply);

    // The key is read only from the named environment variable, and only for
    // providers that need one; the offline provider reads no secret, so an
    // unset `--key-env` name never fails here. Later providers add their
    // arms alongside `Offline` (which is why this is a match, not an `if`).
    #[allow(unreachable_patterns)]
    let key: Option<String> = match args.provider {
        CliProvider::Offline => None,
        _ => args
            .key_env
            .as_deref()
            .map(|name| std::env::var(name).unwrap_or_default())
            .filter(|value| !value.is_empty()),
    };

    let mut stdout = io::BufWriter::new(io::stdout());
    let result = if streaming {
        let mut write_err = false;
        let res = provider.stream(&req, key.as_deref(), &mut |event| {
            if write_line(&mut stdout, &event).is_err() {
                write_err = true;
            }
        });
        if write_err {
            Err(GatewayError::Transport)
        } else {
            res
        }
    } else {
        match provider.complete(&req, key.as_deref()) {
            Ok(response) => write_line(&mut stdout, &response).map_err(|_| GatewayError::Transport),
            Err(err) => Err(err),
        }
    };
    if stdout.flush().is_err() && result.is_ok() {
        return Err(Exit::Gateway(GatewayError::Transport));
    }
    result.map_err(Exit::Gateway)
}

fn gateway_error_json(err: &GatewayError) -> String {
    serde_json::json!({ "kind": err.kind() }).to_string()
}

fn write_line<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> io::Result<()> {
    let line = serde_json::to_string(value).map_err(io::Error::other)?;
    out.write_all(line.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

/// Read and parse the `Request` JSON from `path`, or from stdin when `None`.
fn read_request(path: Option<&std::path::Path>) -> Result<Request, Box<dyn std::error::Error>> {
    let text = match path {
        Some(path) => std::fs::read_to_string(path)?,
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
    };
    Ok(serde_json::from_str(&text)?)
}

/// The offline reply: the fixture file when given, else the built-in text.
fn load_reply(fixture: Option<&std::path::Path>) -> Result<String, Box<dyn std::error::Error>> {
    match fixture {
        Some(path) => Ok(std::fs::read_to_string(path)?),
        None => Ok(DEFAULT_OFFLINE_REPLY.to_string()),
    }
}
