//! `caig speak`: a text in, a sound file out. `caig voices`: who can speak it.
//!
//! The voices are those of the Gemini API, the only provider known here so far. Its models speak a
//! text word for word, so how it should sound is said apart from it (`--manner`): a direction that
//! stands in the text is read aloud.
//!
//! A voice is always named. The provider would choose one itself, but it does not say which, so
//! nobody could ask for the same again.
//!
//! Every call says `store: false`. Without it the provider keeps the text and the sound for a day,
//! with a paid account for 55.

use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use caih::ErrorKind;
use serde_json::{Value, json};

use crate::anthropic::{
    HttpReply, HttpTransport as _, UreqTransport, key_may_go_to, read_bounded, retry_after_secs,
};
use crate::ask::{Fault, Reply, print};
use crate::cli::{check_key_env_name, exit_usage};
use crate::error::GatewayError;
use crate::types::Usage;

/// The longest delay that is waited for. The free share allows a few calls a minute, so a series of
/// short texts meets that limit as a matter of course, and an order that failed for it would only
/// be given again. A longer delay is the caller's to decide.
const WAITED_FOR: u64 = 65;

/// How often one text is sent at most.
const TRIES: u32 = 4;

/// The most one reply may weigh. An hour of speech is 230 MB as it is sent, and no model speaks
/// that long in one go; a broken peer must not fill the memory.
const MAX_REPLY_BYTES: usize = 256 * 1024 * 1024;

/// Voices in one page of the list, the most the provider gives.
const PAGE: &str = "1000";

/// Where the voices are, and which key opens them.
#[derive(Debug, clap::Args)]
pub struct VoiceAccess {
    /// The address of the provider.
    #[arg(long, default_value = "https://generativelanguage.googleapis.com")]
    pub endpoint: String,

    /// Name of the environment variable that holds the key. The key itself is never an argument,
    /// since everybody on this machine can read one.
    #[arg(long = "key-env", default_value = "GEMINI_API_KEY")]
    pub key_env: String,

    /// Time for one call, in seconds. Twelve minutes of speech took one minute.
    #[arg(long = "timeout-secs", default_value_t = 600)]
    pub timeout_secs: u64,
}

/// Flags of `caig speak`.
#[derive(Debug, clap::Args)]
pub struct SpeakArgs {
    /// The model that speaks, by the provider's own name.
    #[arg(long)]
    pub model: String,

    /// The sound file to write, as WAV. One that is there already is left alone.
    #[arg(long, value_name = "FILE")]
    pub out: PathBuf,

    /// Who speaks, by the name in `caig voices`. For a talk between two people give it twice, as
    /// SPEAKER=NAME; every turn of the text then begins with its speaker and a colon.
    #[arg(long, required = true, value_name = "NAME")]
    pub voice: Vec<String>,

    /// What language it is, such as de-CH. Without it the provider finds out by itself, which it
    /// cannot for a text of numbers.
    #[arg(long)]
    pub language: Option<String>,

    /// How it should sound, in a few words, such as "calm and friendly". This is not spoken. Most
    /// texts need none, and a long description makes a voice wander.
    #[arg(long, value_name = "WORDS")]
    pub manner: Option<String>,

    /// Print one JSON line in the form of Claude Code's `--output-format json`, for an error too.
    #[arg(long)]
    pub json: bool,

    #[command(flatten)]
    pub access: VoiceAccess,
}

/// Flags of `caig voices`.
#[derive(Debug, clap::Args)]
pub struct VoicesArgs {
    /// Only voices of this language, such as de or de-CH. Those that speak every language stay in.
    #[arg(long)]
    pub language: Option<String>,

    /// Print a JSON array with all the provider says of each voice.
    #[arg(long)]
    pub json: bool,

    #[command(flatten)]
    pub access: VoiceAccess,
}

/// The way to the provider.
struct Line {
    http: UreqTransport,
    endpoint: String,
    headers: Vec<(String, String)>,
}

impl VoiceAccess {
    fn open(&self) -> Result<Line, Fault> {
        if check_key_env_name(&self.key_env).is_err() {
            let words = "not sent: --key-env names no variable that could hold a key";
            return Err(Fault::new(ErrorKind::Unsupported, words));
        }
        if !key_may_go_to(&self.endpoint) {
            let words = "not sent: a key goes over https, or over http to this machine only";
            return Err(Fault::new(ErrorKind::Unsupported, words));
        }
        let key = std::env::var(&self.key_env)
            .ok()
            .filter(|key| !key.is_empty())
            .ok_or(&GatewayError::Auth)?;
        Ok(Line {
            http: UreqTransport::new(Duration::from_secs(self.timeout_secs)),
            endpoint: self.endpoint.trim_end_matches('/').to_owned(),
            headers: vec![("x-goog-api-key".to_owned(), key)],
        })
    }
}

/// Speak the text on standard input: exit code `0` when the file is there, `1` when it is not,
/// `2` when nothing could be sent.
pub(crate) fn run(args: &SpeakArgs) -> ExitCode {
    let refuse = |why: String| {
        let _ = writeln!(io::stderr(), "caig speak: {why}");
        exit_usage()
    };
    // Settled first: an order spent on a file that cannot be written is lost.
    if args.out.exists() {
        return refuse(format!("{} is there already", args.out.display()));
    }
    let folder = args.out.parent().filter(|dir| !dir.as_os_str().is_empty());
    if folder.is_some_and(|dir| !dir.is_dir()) {
        return refuse(format!("{}: there is no folder for it", args.out.display()));
    }
    let mut text = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut text) {
        return refuse(format!("the text on standard input: {e}"));
    }
    if text.trim().is_empty() {
        return refuse("there is no text on standard input".to_owned());
    }
    let body = match request(args, text.trim()) {
        Ok(body) => body,
        Err(why) => return refuse(why),
    };
    let (reply, fault) = match speak(args, &body) {
        Ok(spoken) => match std::fs::File::create_new(&args.out)
            .and_then(|mut file| file.write_all(&spoken.wav))
        {
            Ok(()) => (spoken.reply, None),
            Err(e) => return refuse(format!("{}: {e}", args.out.display())),
        },
        Err(fault) => (Reply::default(), Some(fault)),
    };
    print("speak", args.json, &reply, fault.as_ref())
}

/// A sound file, and what is told about it.
#[derive(Debug)]
struct Spoken {
    wav: Vec<u8>,
    reply: Reply,
}

fn speak(args: &SpeakArgs, body: &Value) -> Result<Spoken, Fault> {
    let line = args.access.open()?;
    let url = format!("{}/v1beta/interactions", line.endpoint);
    let mut tries = 1;
    loop {
        let (status, headers, bytes) = read(line.http.post(&url, &line.headers, body))?;
        if (200..300).contains(&status) {
            let mut spoken = spoken_in(&bytes)?;
            spoken.reply.text = args.out.display().to_string();
            return Ok(spoken);
        }
        let fault = refusal(status, &headers, &bytes, &args.voice);
        match fault.retry_after_secs {
            Some(delay)
                if fault.kind == ErrorKind::RateLimit && delay <= WAITED_FOR && tries < TRIES =>
            {
                tries += 1;
                thread::sleep(Duration::from_secs(delay));
            }
            _ => return Err(fault),
        }
    }
}

fn request(args: &SpeakArgs, text: &str) -> Result<Value, String> {
    let speakers = speakers(&args.voice)?;
    let turns = match speakers.as_slice() {
        [(None, _)] => vec![(None, text.to_owned())],
        _ => turns(text, &speakers)?,
    };
    let manner = args.manner.as_deref().map(str::trim).unwrap_or_default();
    let turns: Vec<Value> = turns
        .into_iter()
        .map(|(who, words)| {
            let mut about = serde_json::Map::new();
            if let Some(who) = who {
                about.insert("speaker".to_owned(), who.into());
            }
            // The same words with every turn: what changes from turn to turn makes a voice wander.
            if !manner.is_empty() {
                about.insert("style".to_owned(), manner.into());
            }
            let mut turn = json!({"type": "text", "text": words});
            if !about.is_empty() {
                about.insert("type".to_owned(), "speech_metadata".into());
                turn["annotations"] = json!([about]);
            }
            turn
        })
        .collect();
    let voices: Vec<Value> = speakers
        .iter()
        .map(|(who, voice)| {
            let mut speaker = json!({"voice": voice});
            if let Some(who) = who {
                speaker["speaker"] = (*who).into();
            }
            if let Some(language) = &args.language {
                speaker["language"] = language.as_str().into();
            }
            speaker
        })
        .collect();
    // One speaker is a list of one, two are an object: the provider's form.
    let voices = match speakers.as_slice() {
        [(None, _)] => json!(voices),
        _ => json!({"speakers": voices}),
    };
    Ok(json!({
        "model": args.model,
        "store": false,
        "input": [{"type": "user_input", "content": turns}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": voices},
    }))
}

/// A speaker as the text calls them, `None` when there is only one, and their voice.
type Speaker<'a> = (Option<&'a str>, &'a str);

/// The speakers in `--voice`: one name, or two as SPEAKER=NAME. More the provider does not take.
fn speakers(voices: &[String]) -> Result<Vec<Speaker<'_>>, String> {
    let speakers: Vec<Speaker> = voices
        .iter()
        .map(|voice| match voice.split_once('=') {
            Some((who, voice)) => (Some(who.trim()), voice.trim()),
            None => (None, voice.trim()),
        })
        .collect();
    let named = |(who, voice): &Speaker| who.is_none_or(|who| !who.is_empty()) && !voice.is_empty();
    match speakers.as_slice() {
        [one @ (None, _)] if named(one) => Ok(speakers),
        [one @ (Some(a), _), two @ (Some(b), _)] if a != b && named(one) && named(two) => {
            Ok(speakers)
        }
        _ => Err("--voice is one NAME, or SPEAKER=NAME for each of two people".to_owned()),
    }
}

/// The turns of a talk. A line that begins with a speaker and a colon begins one; every other line
/// goes on with the turn before it, so a colon in the middle of a text is no speaker.
fn turns<'a>(
    text: &str,
    speakers: &[Speaker<'a>],
) -> Result<Vec<(Option<&'a str>, String)>, String> {
    let mut turns: Vec<(Option<&str>, String)> = Vec::new();
    for line in text.lines() {
        let begun = speakers.iter().find_map(|(who, _)| {
            let words = line.trim_start().strip_prefix((*who)?)?;
            Some((*who, words.trim_start().strip_prefix(':')?))
        });
        match (begun, turns.last_mut()) {
            (Some((who, words)), _) => turns.push((who, words.trim().to_owned())),
            (None, Some((_, words))) => {
                words.push('\n');
                words.push_str(line);
            }
            (None, None) => {
                let names: Vec<&str> = speakers.iter().filter_map(|(who, _)| *who).collect();
                return Err(format!(
                    "the text has to begin with who speaks: {}",
                    names.join(": or ") + ":"
                ));
            }
        }
    }
    for (_, words) in &mut turns {
        *words = words.trim().to_owned();
    }
    turns.retain(|(_, words)| !words.is_empty());
    for (who, _) in speakers {
        if !turns.iter().any(|(speaking, _)| speaking == who) {
            let who = who.unwrap_or_default();
            return Err(format!(
                "{who} says nothing: no line begins with \"{who}:\""
            ));
        }
    }
    Ok(turns)
}

type Answer = (u16, Vec<(String, String)>, Vec<u8>);

/// The whole reply. One that breaks off on the way is no reply.
fn read(reply: Result<HttpReply, GatewayError>) -> Result<Answer, Fault> {
    let mut reply = reply.map_err(|err| Fault::from(&err))?;
    let bytes = read_bounded(&mut *reply.body, MAX_REPLY_BYTES).map_err(|err| Fault::from(&err))?;
    Ok((reply.status, reply.headers, bytes))
}

/// The sound in a reply. A text that was spoken in part only is an error, because its file looks
/// like a whole one.
fn spoken_in(bytes: &[u8]) -> Result<Spoken, Fault> {
    let unreadable = || Fault::from(&GatewayError::Unparsable { len: bytes.len() });
    let reply: Value = serde_json::from_slice(bytes).map_err(|_| unreadable())?;
    match reply["status"].as_str() {
        Some("completed") => {}
        Some("incomplete" | "requires_continuation") => {
            let words = "the sound was cut off before the end of the text: give it in parts";
            return Err(Fault::new(ErrorKind::CutOff, words));
        }
        _ => return Err(Fault::from(&GatewayError::Provider { status: None })),
    }
    let sound = reply["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|step| step["type"] == "model_output")
        .filter_map(|step| step["content"].as_array())
        .flatten()
        .rfind(|part| part["type"] == "audio");
    let Some(sound) = sound else {
        return Err(Fault::new(ErrorKind::Empty, "no sound came back"));
    };
    let wav = sound["data"]
        .as_str()
        .and_then(|data| STANDARD.decode(data).ok())
        .filter(|wav| wav.starts_with(b"RIFF") && wav.get(8..12) == Some(b"WAVE"))
        .ok_or_else(unreadable)?;
    let usage = &reply["usage"];
    Ok(Spoken {
        wav,
        reply: Reply {
            usage: Usage {
                tokens_in: usage["total_input_tokens"].as_u64(),
                tokens_out: usage["total_output_tokens"].as_u64(),
                ..Usage::default()
            },
            model: reply["model"].as_str().map(str::to_owned),
            ..Reply::default()
        },
    })
}

/// Why the provider turned a call down. Its own words are searched for what they name and never
/// repeated: they are not ours, and a caller reads numbers in them as a cause.
fn refusal(status: u16, headers: &[(String, String)], body: &[u8], voices: &[String]) -> Fault {
    let said = String::from_utf8_lossy(body).to_ascii_lowercase();
    let mut fault = Fault::from(&match status {
        401 | 403 => GatewayError::Auth,
        402 => GatewayError::PaymentRequired,
        429 => GatewayError::RateLimited {
            retry_after_secs: retry_after_secs(headers),
        },
        status => GatewayError::Provider {
            status: Some(status),
        },
    });
    // "limit: 3 requests per minute" and "limit: 10 requests per day" come under one status, and
    // only the first is worth waiting for.
    if status == 429 && said.contains("per day") {
        fault.kind = ErrorKind::QuotaExceeded;
        fault.code = None;
        fault.words = "the free calls of the day are used up".to_owned();
    }
    if status == 400 && said.contains("no matching speaker voice") {
        let words = format!(
            "this model has no voice {} for that language: `caig voices` lists those it has",
            voices.join(" or ")
        );
        fault = Fault::new(ErrorKind::Unsupported, &words);
    }
    if status == 404 {
        fault.words = "the provider has no model of that name".to_owned();
    }
    fault
}

/// Print the voices: `0` when there are some, `1` when they could not be read.
pub(crate) fn voices(args: &VoicesArgs) -> ExitCode {
    let voices = match listed(args) {
        Ok(voices) => voices,
        Err(fault) => return print("voices", false, &Reply::default(), Some(&fault)),
    };
    let text = if args.json {
        format!("{:#}", Value::from(voices))
    } else {
        table(&voices)
    };
    let reply = Reply {
        text,
        ..Reply::default()
    };
    print("voices", false, &reply, None)
}

fn listed(args: &VoicesArgs) -> Result<Vec<Value>, Fault> {
    let line = args.access.open()?;
    let mut voices = Vec::new();
    let mut page = String::new();
    loop {
        let mut query = vec![("page_size", PAGE)];
        if !page.is_empty() {
            query.push(("page_token", &page));
        }
        let url = format!("{}/v1beta/voices", line.endpoint);
        let (status, headers, bytes) = read(line.http.get(&url, &query, &line.headers))?;
        if !(200..300).contains(&status) {
            return Err(refusal(status, &headers, &bytes, &[]));
        }
        let mut reply: Value = serde_json::from_slice(&bytes)
            .map_err(|_| Fault::from(&GatewayError::Unparsable { len: bytes.len() }))?;
        if let Value::Array(more) = reply["voices"].take() {
            voices.extend(more);
        }
        match reply["next_page_token"].as_str() {
            // The same page again would never end.
            Some(next) if !next.is_empty() && next != page => page = next.to_owned(),
            _ => break,
        }
    }
    if let Some(language) = &args.language {
        voices.retain(|voice| speaks(voice, language));
    }
    if voices.is_empty() {
        let words = "there is no voice for that language";
        return Err(Fault::new(ErrorKind::Empty, words));
    }
    Ok(voices)
}

/// Whether a voice belongs to every language. The provider's own are named after the one they
/// speak (`de-ch-podcaster-1`); the others, such as `kore` or one made to order, are not.
fn speaks_all(voice: &Value) -> bool {
    let id = voice["id"].as_str().unwrap_or_default();
    let language = voice["language_code"].as_str().unwrap_or_default();
    language.is_empty()
        || !id
            .to_ascii_lowercase()
            .starts_with(&format!("{}-", language.to_ascii_lowercase()))
}

/// Whether a voice speaks `language`: `de` stands for every German, `de-CH` for one.
fn speaks(voice: &Value, language: &str) -> bool {
    let of_voice = voice["language_code"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let wanted = language.to_ascii_lowercase();
    speaks_all(voice) || of_voice == wanted || of_voice.starts_with(&format!("{wanted}-"))
}

/// One line for each voice, those of one language first.
fn table(voices: &[Value]) -> String {
    let said = |voice: &Value, field: &str| voice[field].as_str().unwrap_or("-").to_owned();
    let mut rows: Vec<[String; 5]> = voices
        .iter()
        .map(|voice| {
            [
                said(voice, "id"),
                if speaks_all(voice) {
                    "all".to_owned()
                } else {
                    said(voice, "language_code")
                },
                said(voice, "gender"),
                said(voice, "pitch"),
                said(voice, "description"),
            ]
        })
        .collect();
    rows.sort_by(|a, b| (a[1] == "all", &a[1], &a[0]).cmp(&(b[1] == "all", &b[1], &b[0])));
    let heads = ["voice", "language", "gender", "pitch", "description"].map(str::to_owned);
    rows.insert(0, heads);
    let width = |column: usize| {
        let longest = rows.iter().map(|row| row[column].chars().count()).max();
        longest.unwrap_or(0)
    };
    let widths = [width(0), width(1), width(2), width(3)];
    let mut out = String::new();
    for [id, language, gender, pitch, description] in &rows {
        out.push_str(&format!(
            "{id:0$}  {language:1$}  {gender:2$}  {pitch:3$}  {description}\n",
            widths[0], widths[1], widths[2], widths[3],
        ));
    }
    out
}
