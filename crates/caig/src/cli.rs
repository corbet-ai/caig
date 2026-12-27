//! The `caig` command line: one `Request` in, one `Response` (or one
//! `StreamEvent` per line when streaming) out.
//!
//! Exit codes: `0` success; `2` usage or parse error; `1` gateway error.
//! A gateway error is reported on stderr as `{"kind":"..."}` holding the
//! stable kind only — never provider free text, and never a key. The key,
//! when a provider needs one, is read only from the environment variable
//! named by `--key-env`, or by the `caik` key that `--key-id` picks from the
//! `--keys` registry; it never enters argv, a file, or a log.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use caik::{Holder, KeyKind, Registry};
use clap::{Parser, Subcommand, ValueEnum};

use crate::anthropic::{AnthropicProvider, DEFAULT_ENDPOINT, key_may_go_to};
use crate::error::GatewayError;
use crate::openai_compat::OpenAiCompatProvider;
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
    /// Direct Anthropic Messages API call; the key comes from the
    /// environment variable named by `--key-env` (default
    /// `ANTHROPIC_API_KEY`).
    Anthropic,
    /// Direct OpenAI-compatible Chat Completions call (local runtimes such
    /// as llama.cpp, vLLM, LM Studio); `--endpoint` is required and the key
    /// is optional (named by `--key-env`; an unset variable means keyless).
    OpenaiCompat,
}

/// The default `--key-env` name for the Anthropic provider when the flag
/// is absent.
const ANTHROPIC_KEY_ENV_DEFAULT: &str = "ANTHROPIC_API_KEY";

/// Flags shared by `complete` and `stream`.
#[derive(Debug, clap::Args)]
pub struct CallArgs {
    /// Read the `Request` JSON from this file instead of stdin.
    #[arg(long)]
    pub request: Option<PathBuf>,

    /// The provider to call.
    #[arg(long, value_enum, default_value_t = CliProvider::Offline)]
    pub provider: CliProvider,

    /// The provider endpoint URL. Operator data; the offline provider does
    /// not use it, the Anthropic provider defaults to its public Messages
    /// endpoint when this flag is absent, and `--provider openai-compat`
    /// requires it (there is no default host to guess).
    #[arg(long)]
    pub endpoint: Option<String>,

    /// Name of the environment variable holding the API key. The key itself
    /// is read only from that variable, never from argv; the offline
    /// provider ignores this flag and reads no secret. For `--provider
    /// anthropic` it defaults to `ANTHROPIC_API_KEY` when the flag is
    /// absent. For `--provider openai-compat` there is no default and an
    /// unset variable means keyless: the request goes out without an
    /// `Authorization` header (local runtimes need none).
    #[arg(long = "key-env")]
    pub key_env: Option<String>,

    /// Id of a key in the `--keys` registry, in place of `--key-env`: the
    /// environment variable its holder names is the one read. Only an API key
    /// or OAuth token held in the environment can be used.
    #[arg(long = "key-id", requires = "keys", conflicts_with = "key_env")]
    pub key_id: Option<String>,

    /// The `caik` registry file (`keys.toml`) that `--key-id` is looked up in.
    #[arg(long, requires = "key_id")]
    pub keys: Option<PathBuf>,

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
    // Settle the key's variable name before reading the request: an invalid
    // one exits 2 immediately, without waiting on stdin.
    let key_env = match (&args.key_id, &args.keys) {
        (Some(id), Some(registry)) => Some(key_env_of(registry, id).map_err(|why| {
            let _ = writeln!(io::stderr(), "caig: {why}");
            Exit::Usage
        })?),
        _ => args.key_env.clone(),
    };
    if let Some(name) = key_env.as_deref() {
        check_key_env_name(name)?;
    }
    let request_text = read_request_text(args.request.as_deref()).map_err(|_| Exit::Usage)?;
    // Keys enter only via `--key-env`: a request carrying a key-shaped field
    // is refused before any provider is built or called.
    reject_key_fields(&request_text).map_err(Exit::Gateway)?;
    let mut req: Request = serde_json::from_str(&request_text).map_err(|err| {
        // Only the name of an unknown field is shown: the other messages of
        // the parser can quote a value of the request. The name is the
        // caller's text, so it is quoted and cut.
        let err = err.to_string();
        if let Some(name) = err
            .strip_prefix("unknown field `")
            .and_then(|rest| rest.split_once('`'))
            .map(|(name, _)| name)
        {
            let shown: String = name.chars().take(SHOWN_NAME_MAX).collect();
            let _ = writeln!(io::stderr(), "caig: unknown request field {shown:?}");
        }
        Exit::Usage
    })?;
    if streaming {
        req.stream = true;
    }

    let timeout = std::time::Duration::from_secs(args.timeout_secs);
    // The key is read only from the named environment variable, and only for
    // providers that need one; the offline provider reads no secret, so an
    // unset `--key-env` name never fails there. Each provider chooses its
    // own default variable name when `--key-env` is absent (anthropic:
    // `ANTHROPIC_API_KEY`).
    let provider: Box<dyn Provider> = match args.provider {
        CliProvider::Offline => {
            let reply = load_reply(args.fixture.as_deref()).map_err(|_| Exit::Usage)?;
            Box::new(OfflineProvider::new(reply))
        }
        CliProvider::Anthropic => {
            let endpoint = args
                .endpoint
                .as_deref()
                .unwrap_or(DEFAULT_ENDPOINT)
                .to_string();
            Box::new(AnthropicProvider::new(endpoint, timeout))
        }
        CliProvider::OpenaiCompat => Box::new(
            OpenAiCompatProvider::try_new(args.endpoint.as_deref(), timeout)
                .map_err(Exit::Gateway)?,
        ),
    };
    let key_env_default = match args.provider {
        CliProvider::Offline | CliProvider::OpenaiCompat => None,
        CliProvider::Anthropic => Some(ANTHROPIC_KEY_ENV_DEFAULT),
    };
    let key: Option<String> = match (args.provider, key_env_default) {
        (CliProvider::Offline, _) => None,
        (_, Some(default_name)) => {
            let name = key_env.as_deref().unwrap_or(default_name);
            std::env::var(name).ok().filter(|value| !value.is_empty())
        }
        (_, None) => match key_env.as_deref() {
            None => None,
            Some(name) => match std::env::var(name) {
                Ok(value) if !value.is_empty() => Some(value),
                Ok(_) | Err(std::env::VarError::NotPresent) => None,
                Err(std::env::VarError::NotUnicode(_)) => {
                    return Err(Exit::Gateway(GatewayError::Auth));
                }
            },
        },
    };
    // A key named by id must be there; only `--key-env` may go without.
    if key.is_none() && args.key_id.is_some() && !matches!(args.provider, CliProvider::Offline) {
        return Err(Exit::Gateway(GatewayError::Auth));
    }
    // The providers refuse this too; here the reason can be said.
    if key.is_some()
        && args
            .endpoint
            .as_deref()
            .is_some_and(|endpoint| !key_may_go_to(endpoint))
    {
        let _ = writeln!(
            io::stderr(),
            "caig: a key is sent over https, or over http to this machine only"
        );
        return Err(Exit::Usage);
    }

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

/// Read the `Request` JSON text from `path`, or from stdin when `None`.
fn read_request_text(path: Option<&std::path::Path>) -> Result<String, Box<dyn std::error::Error>> {
    match path {
        Some(path) => Ok(std::fs::read_to_string(path)?),
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Ok(buf)
        }
    }
}

/// The most characters of an unknown field's name that are shown.
const SHOWN_NAME_MAX: usize = 64;

/// The top-level request fields that would smuggle a key in: keys enter only
/// via `--key-env`. Matched case-sensitively on the exact names, as the
/// brief states.
const KEY_SHAPED_FIELDS: [&str; 4] = ["api_key", "x-api-key", "Authorization", "authorization"];

/// Refuse a request whose top-level object carries a key-shaped field, with
/// [`GatewayError::Unsupported`]. Text that is not a JSON object is left for
/// the `Request` parse to reject as a usage error.
fn reject_key_fields(text: &str) -> Result<(), GatewayError> {
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(text) else {
        return Ok(());
    };
    if map
        .keys()
        .any(|name| KEY_SHAPED_FIELDS.contains(&name.as_str()))
    {
        return Err(GatewayError::Unsupported);
    }
    Ok(())
}

/// The environment variable the `caik` registry at `path` names for key `id`.
/// A failure says what is wrong without echoing the id, a holder path or any
/// other value.
fn key_env_of(path: &Path, id: &str) -> Result<String, String> {
    let registry = Registry::load(path).map_err(|err| format!("--keys: {}", err.kind))?;
    let key = registry
        .keys
        .into_iter()
        .find(|key| key.id == id)
        .ok_or("--key-id: no such key in the registry")?;
    if !matches!(key.kind, KeyKind::ApiKey | KeyKind::OauthToken) {
        return Err("--key-id: the key is not an API key or OAuth token".to_string());
    }
    match key.holder {
        Holder::EnvVar { name } => Ok(name),
        other => Err(format!(
            "--key-id: the key is held in a {}; caig reads keys from the environment only",
            other.location_kind()
        )),
    }
}

/// Refuse a `--key-env` name that is empty or shadows what a process needs to
/// run (`PATH`, `HOME`), as a usage error.
fn check_key_env_name(name: &str) -> Result<(), Exit> {
    if name.is_empty() || name == "PATH" || name == "HOME" {
        return Err(Exit::Usage);
    }
    Ok(())
}

/// The offline reply: the fixture file when given, else the built-in text.
fn load_reply(fixture: Option<&std::path::Path>) -> Result<String, Box<dyn std::error::Error>> {
    match fixture {
        Some(path) => Ok(std::fs::read_to_string(path)?),
        None => Ok(DEFAULT_OFFLINE_REPLY.to_string()),
    }
}
