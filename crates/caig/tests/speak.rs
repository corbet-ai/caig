//! `caig speak` and `caig voices` against a provider on this machine: what is sent, what is
//! written, and that no half text passes for a whole one.

mod provider;

use std::path::Path;
use std::process::Output;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use provider::{Reply, caig, provider, text};
use serde_json::{Value, json};

/// The start of a WAV file, as far as it is looked at.
const WAV: &[u8] = b"RIFF\x04\0\0\0WAVEsound";

fn with(status: &'static str, headers: &str, body: &Value) -> Reply {
    let body = body.to_string();
    let length = body.len();
    Reply::With(
        status,
        format!("{headers}content-length: {length}\r\n\r\n{body}"),
    )
}

/// A reply whose sound is `wav`, in the state `status`.
fn spoken(status: &str, wav: &[u8]) -> Reply {
    let sound = json!({"type": "audio", "mime_type": "audio/wav", "data": STANDARD.encode(wav)});
    with(
        "200 OK",
        "",
        &json!({
            "status": status,
            "model": "voice-model-2",
            "usage": {"total_input_tokens": 12, "total_output_tokens": 85},
            "steps": [
                {"type": "thought", "content": [{"type": "text", "text": "hm"}]},
                {"type": "model_output", "content": [sound]},
            ],
        }),
    )
}

fn limited(delay: &str, limit: &str) -> Reply {
    with(
        "429 Too Many Requests",
        &format!("retry-after: {delay}\r\n"),
        &json!({"error": {
            "code": "too_many_requests",
            "message": format!("Rate limit exceeded for model m (limit: {limit} on Free Tier)."),
        }}),
    )
}

/// `caig speak` as `kore`, or as whom `more` names.
fn speak(url: &str, out: &Path, more: &[&str], words: &str) -> Output {
    let out = out.to_str().expect("path");
    let mut args = vec![
        "speak",
        "--endpoint",
        url,
        "--model",
        "voice-model",
        "--out",
        out,
    ];
    if !more.contains(&"--voice") {
        args.extend(["--voice", "kore"]);
    }
    args.extend(more);
    caig("GEMINI_API_KEY", &args, words)
}

/// The one JSON line of `--json`.
fn line(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).expect("one JSON line")
}

#[test]
fn a_text_goes_out_alone_and_comes_back_as_a_file() {
    let dir = tempfile::tempdir().expect("folder");
    let file = dir.path().join("hello.wav");
    let (url, seen) = provider([spoken("completed", WAV)]);
    let more = ["--language", "de-CH", "--manner", "calm", "--json"];
    let out = speak(&url, &file, &more, "Guten Tag.\n");
    assert_eq!(
        (out.status.code(), text(&out.stderr)),
        (Some(0), String::new())
    );
    assert_eq!(std::fs::read(&file).expect("the sound"), WAV);
    let said = line(&out);
    assert_eq!(said["result"], file.to_str().expect("path"));
    assert_eq!(said["usage"]["output_tokens"], 85);
    assert_eq!(said["modelUsage"]["voice-model-2"]["inputTokens"], 12);

    let request = seen.recv().expect("a request");
    let head = request.head.to_ascii_lowercase();
    assert!(head.starts_with("post /v1beta/interactions "), "{head}");
    assert!(head.contains("x-goog-api-key: not-a-key\r\n"), "{head}");
    let body = request.body;
    assert_eq!(
        (&body["model"], &body["store"]),
        (&"voice-model".into(), &false.into())
    );
    let words = &body["input"][0]["content"][0];
    assert_eq!(
        words["text"], "Guten Tag.",
        "nothing beside the text is spoken"
    );
    assert_eq!(words["annotations"][0]["style"], "calm");
    let speaker = &body["generation_config"]["speech_config"][0];
    assert_eq!(speaker, &json!({"voice": "kore", "language": "de-CH"}));
}

#[test]
fn what_nobody_asked_for_is_not_sent() {
    let dir = tempfile::tempdir().expect("folder");
    let (url, seen) = provider([spoken("completed", WAV)]);
    let file = dir.path().join("a.wav");
    let out = speak(&url, &file, &["--manner", " "], "Note: hello.");
    assert_eq!(text(&out.stdout), format!("{}\n", file.display()));
    let body = seen.recv().expect("a request").body;
    // With one voice a colon is a part of the text like any other.
    let words = json!([{"type": "text", "text": "Note: hello."}]);
    assert_eq!(body["input"][0]["content"], words);
    let voice = json!([{"voice": "kore"}]);
    assert_eq!(body["generation_config"]["speech_config"], voice);
}

#[test]
fn two_people_talk_in_one_file() {
    let dir = tempfile::tempdir().expect("folder");
    let (url, seen) = provider([spoken("completed", WAV)]);
    let more = [
        "--voice",
        "Anna=kore",
        "--voice",
        "Ben=puck",
        "--manner",
        "dry",
    ];
    let talk = "Anna: Two things: tea\nand milk.\n\nBen: Annabelle: no.\nAnna: Oh.\n";
    let out = speak(&url, &dir.path().join("a.wav"), &more, talk);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let body = seen.recv().expect("a request").body;
    let turn = |who: &str, words: &str| {
        let about = json!({"type": "speech_metadata", "speaker": who, "style": "dry"});
        json!({"type": "text", "text": words, "annotations": [about]})
    };
    assert_eq!(
        body["input"][0]["content"],
        json!([
            turn("Anna", "Two things: tea\nand milk."),
            turn("Ben", "Annabelle: no."),
            turn("Anna", "Oh."),
        ])
    );
    assert_eq!(
        body["generation_config"]["speech_config"],
        json!({"speakers": [
            {"speaker": "Anna", "voice": "kore"},
            {"speaker": "Ben", "voice": "puck"},
        ]})
    );
}

#[test]
fn a_talk_that_does_not_fit_its_speakers_is_not_sent() {
    let dir = tempfile::tempdir().expect("folder");
    let two = ["--voice", "Anna=kore", "--voice", "Ben=puck"];
    for (voices, words, why) in [
        (&two[..], "Hello.\nAnna: Hi.\nBen: Hi.", "Anna: or Ben:"),
        (
            &two[..],
            "Anna: Hi, Ben: are you there?",
            "Ben says nothing",
        ),
        (
            &["--voice", "kore", "--voice", "puck"][..],
            "Hi.",
            "SPEAKER=NAME",
        ),
        (&["--voice", "Anna=kore"][..], "Anna: Hi.", "SPEAKER=NAME"),
        (
            &["--voice", "A=kore", "--voice", "A=puck"][..],
            "A: Hi.",
            "SPEAKER=NAME",
        ),
        (&["--voice", ""][..], "Hi.", "one NAME"),
    ] {
        let out = speak(
            "http://127.0.0.1:1",
            &dir.path().join("a.wav"),
            voices,
            words,
        );
        let said = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{said}");
        assert!(said.contains(why), "{said}");
    }
}

#[test]
fn half_a_text_is_an_error_and_leaves_no_file() {
    let dir = tempfile::tempdir().expect("folder");
    for (reply, kind) in [
        (spoken("incomplete", WAV), "cut_off"),
        (spoken("failed", WAV), "provider_error"),
        (spoken("completed", b"<html>"), "provider_error"),
        (with("200 OK", "", &json!({"status": "completed"})), "empty"),
    ] {
        let (url, _seen) = provider([reply]);
        let file = dir.path().join("half.wav");
        let out = speak(&url, &file, &["--json"], "A long story.");
        assert_eq!(
            (out.status.code(), &line(&out)["error"]["type"]),
            (Some(1), &kind.into())
        );
        assert!(!file.exists(), "{kind}");
    }
}

#[test]
fn a_limit_of_the_minute_is_waited_for() {
    let dir = tempfile::tempdir().expect("folder");
    let file = dir.path().join("a.wav");
    let (url, seen) = provider([
        limited("1", "3 requests per minute"),
        spoken("completed", WAV),
    ]);
    let started = Instant::now();
    let out = speak(&url, &file, &[], "Hello.");
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(seen.iter().count(), 2);
}

#[test]
fn a_limit_of_the_day_is_told_with_its_end() {
    let dir = tempfile::tempdir().expect("folder");
    // Only what is worth waiting for is waited for: a longer delay is told at once as well.
    for (reply, kind, delay) in [
        (
            limited("57421", "10 requests per day"),
            "quota_exceeded",
            57421,
        ),
        (limited("9", "10 requests per day"), "quota_exceeded", 9),
        (limited("600", "3 requests per minute"), "rate_limit", 600),
    ] {
        let (url, _seen) = provider([reply]);
        let out = speak(&url, &dir.path().join("a.wav"), &["--json"], "Hello.");
        let said = line(&out);
        assert_eq!(
            (&said["error"]["type"], &said["retry_after"]),
            (&kind.into(), &delay.into())
        );
        let all = text(&out.stdout) + &text(&out.stderr);
        assert!(!all.contains("Free Tier"), "words of theirs: {all}");
    }
}

#[test]
fn a_voice_that_is_not_there_is_named_with_where_to_look() {
    let dir = tempfile::tempdir().expect("folder");
    let message = "No matching speaker voice found for name: nobody and language:";
    let reply = json!({"error": {"code": "invalid_request", "message": message}});
    let (url, _seen) = provider([with("400 Bad Request", "", &reply)]);
    let more = ["--voice", "nobody"];
    let out = speak(&url, &dir.path().join("a.wav"), &more, "Hello.");
    let said = text(&out.stderr);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        said.contains("nobody") && said.contains("caig voices"),
        "{said}"
    );
}

#[test]
fn nothing_is_sent_for_a_sound_that_could_not_be_kept() {
    let dir = tempfile::tempdir().expect("folder");
    let nowhere = "http://127.0.0.1:1";
    let old = dir.path().join("old.wav");
    std::fs::write(&old, "mine").expect("write");
    let missing = dir.path().join("no/such/folder/a.wav");
    for (file, words, why) in [
        (&old, "Hello.", "there already"),
        (&missing, "Hello.", "no folder"),
        (&dir.path().join("a.wav"), " \n", "no text"),
    ] {
        let out = speak(nowhere, file, &[], words);
        let said = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{said}");
        assert!(said.contains(why), "{said}");
    }
    assert_eq!(std::fs::read(&old).expect("still there"), b"mine");
    // Over plain http to another machine the key could be read on the way.
    let out = speak(
        "http://voices.example.org",
        &dir.path().join("a.wav"),
        &[],
        "Hello.",
    );
    assert!(text(&out.stderr).contains("https"), "{}", text(&out.stderr));
}

fn voice(id: &str, language: &str, description: &str) -> Value {
    json!({
        "id": id, "language_code": language, "gender": "female", "pitch": "low",
        "description": description,
    })
}

#[test]
fn the_voices_of_all_pages_are_listed_and_those_for_every_language_stay_in() {
    let pages = || {
        [
            with(
                "200 OK",
                "",
                &json!({
                    "voices": [
                        voice("kore", "en-US", "Firm."),
                        voice("de-de-teacher-1", "de-DE", "A teacher from Hamburg."),
                    ],
                    "next_page_token": "more",
                }),
            ),
            with(
                "200 OK",
                "",
                &json!({
                    "voices": [
                        voice("de-ch-podcaster-1", "de-CH", "A host from Chur."),
                        voice("en-us-host-1", "en-US", "A host."),
                    ],
                }),
            ),
        ]
    };
    let list = |url: &str, more: &[&str]| {
        let start = ["voices", "--endpoint", url];
        caig("GEMINI_API_KEY", &[&start, more].concat(), "")
    };
    let (url, seen) = provider(pages());
    let out = list(&url, &["--language", "de"]);
    let table = text(&out.stdout);
    let ids: Vec<&str> = table
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert_eq!(
        ids,
        ["voice", "de-ch-podcaster-1", "de-de-teacher-1", "kore"]
    );
    assert!(table.contains("all"), "{table}");
    let heads: Vec<String> = seen.iter().map(|request| request.head).collect();
    assert!(
        heads[0].starts_with("GET /v1beta/voices?page_size=1000 "),
        "{heads:?}"
    );
    assert!(heads[1].contains("page_token=more"), "{heads:?}");

    let (url, _seen) = provider(pages());
    let out = list(&url, &["--language", "de-ch", "--json"]);
    let all: Value = serde_json::from_slice(&out.stdout).expect("a JSON array");
    assert_eq!(all.as_array().map(Vec::len), Some(2));
    assert_eq!(all[1]["description"], "A host from Chur.");
}
