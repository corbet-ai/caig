# caig — Gateway

`caig` is letter `g` of the `cai` family: **Gateway (all direct calls,
streaming and non-text included)**. It owns direct API calls to model
providers — building a request, sending it, and returning a structured
response or a structured error. Streaming and non-text content (images,
tool use) are part of the contract from the start.

## What it is not

- Not `caih` (harnesses and sessions): `caih` launches worker processes;
  `caig` makes direct API calls and never spawns a worker.
- Not `caim` (matching): `caim` decides which offers fill an order;
  `caig` only executes a call against an offer the caller already picked.
- Not `caik` (key storage): `caig` holds no credentials. Keys arrive from
  the environment or from `caik` at call time.

## Flow position

The `cai` flow is `order -> matching -> orchestrator picks -> slot -> run`.
Direct calls enter at the run step: the orchestrator has picked an offer,
a slot is reserved, and the run issues its model calls through this
gateway.

## Ask

```bash
echo "Which of these are vegetables?" |
  caig ask --endpoint https://api.example.org --key-env EXAMPLE_KEY --model some-model --inputs notes/
```

One question in plain words on standard input, one answer on standard output. The files of
`--inputs` go along under their names: texts, pictures (PNG, JPEG, GIF, WebP) and PDFs; anything
else, a link included, stops the call before anything is sent. `--provider openai-compat` speaks the
Chat Completions API instead of the Anthropic Messages API; `--header 'NAME: VALUE'` adds a header a
provider asks for (never a key).

An answer comes back whole or not at all: one that was cut off at `--max-tokens`, refused by a filter
or came without a word is an error (exit 1), and so is a provider that sends nothing for
`--silent-secs`. With `--json` the outcome is one line in the form of Claude Code's
`--output-format json`, for an error too, with the model that really answered and the tokens it took.

`caig complete` and `caig stream` take a whole request as JSON instead, for everything `ask` has no
flag for.

## Speak

```bash
caig voices --language de
caig speak --model gemini-3.8-flash-tts --voice de-ch-podcaster-2 --out greeting.wav <<< "Guten Tag."
caig speak --model gemini-3.8-flash-tts --voice Anna=kore --voice Ben=puck --out talk.wav < talk.txt
```

A text on standard input, a sound file out, spoken by the Gemini API; the key is in `GEMINI_API_KEY`
(or the variable `--key-env` names). Every word of the text is heard, so how it should sound is said
apart from it: `--manner "calm and friendly"`. For a talk between two people each gets a voice, and
every turn of the text begins with its speaker and a colon.

A voice is always named: the provider would choose one, but not say which. `caig voices` lists them
all, with `--json` as an array with everything the provider says of each.

A key of a project without a payment method costs nothing and has a small number of calls a minute
and a day. A limit of the minute is waited for; the one of the day ends the command with the kind
`quota_exceeded` and the seconds until the next day begins (`retry_after`). The text and the sound
are not kept by the provider (`store: false`).

The provider calls a sound complete although sentences are missing when a text is longer than its
model can speak in one go (about ten minutes). Nothing in the reply shows it, so keep to that length,
or compare the words of the finished file with the text.

## Build and check

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release --locked -p caig
```

## Security invariants

- No keys in this repository: credentials come from the environment or
  `caik`, never from files here.
- No free text in errors: failures are structured kinds (see
  `GatewayError::kind`); provider prose never enters an error value.
- Caller-chosen model id: the model comes from a `cai` offer supplied by
  the caller; this crate never picks a model itself.

## Security boundary

- The API key reaches only the provider HTTP header (`x-api-key`,
  `Authorization: Bearer …` for OpenAI-compatible endpoints, or `x-goog-api-key` for
  `speak` and `voices`). It never
  appears in argv, stdout, stderr, or an error — including on gateway failure
  (exit 1), where stderr carries only the structured kind. The key is named by
  `--key-env` and read from the environment; it is never taken from the
  request file.
- `--key-id <id> --keys <keys.toml>` names the variable through a
  [`caik`](https://git.corbet.ch/corbet-ai/caik) registry instead of
  `--key-env`: the key's `env` holder gives the name, and the value is still
  read from the environment only. An unknown id, an invalid registry, a key
  held elsewhere (`sops_path`, `file`) or one that is not an API key or OAuth
  token is a usage error (exit 2) that names no value of the registry. For a
  live provider, a named variable that is unset, empty or not UTF-8 is kind
  `auth` (exit 1) and nothing is sent, also for an OpenAI-compatible endpoint.
- No redirect is followed, so the key and the request reach the endpoint
  only: a 3xx reply is kind `provider` (exit 1).
- A key is sent over `https`, or over `http` to this machine (`localhost`, a
  loopback address) only; otherwise nothing is sent (the command: exit 2; the
  library: `unsupported`). A call to this machine takes no proxy; other calls
  follow `HTTP(S)_PROXY`, so without a key a plain `http` request is readable
  there.
- A request can also set `stop_sequences`, `top_p`, `top_k`, `tool_choice`,
  `thinking`, `effort`, `output_schema`, `service_tier`, `inference_geo`,
  `container`, `user_id`, `cache` breakpoints, a tool's `strict` and a tool
  result's `is_error`. The OpenAI-compatible adapter refuses as `unsupported`
  what its API has no field for: `thinking`, `top_k`, `container`,
  `inference_geo`, `cache` and `is_error: true`.
- Besides text, images, tool calls and results, a message can hold
  `image_url`, `document`, `document_url`, `thinking` and
  `redacted_thinking` parts. A reply keeps its thinking blocks, and they and
  their signatures go back byte for byte; a stream sends a block's signature
  as `thinking_signature` when the block ends. The OpenAI-compatible adapter
  takes `image_url` and `document` in user messages and refuses the others
  as `unsupported`.
- A URL in a request is passed on to the provider and never fetched by
  `caig`. One that is not `http(s)` with a host, or that holds login
  details, is `unsupported`.
- `GatewayError::to_error_info` gives a failure as
  [`caih`](https://git.corbet.ch/corbet-ai/caih)'s `ErrorInfo`, for journals,
  with the HTTP status, the retry delay and the length where there is one. A
  streamed error of no recognised type has no status.
- Numbers in a request and in a reply's tool arguments go through without
  rounding (serde_json's `arbitrary_precision`, which Cargo also
  turns on for every other user of serde_json in the same build).
- An OpenAI-compatible request is sent whole or not at all: a part the Chat
  Completions API cannot hold (an image in a tool result or an assistant
  message, a tool call in a user message, a tool result after other parts of
  its turn) is refused with kind `unsupported` before the provider is called.
- A request field `caig` does not know is refused, at any depth, before
  anything is sent: a usage error (exit 2) that names the field, so that a
  misspelt setting is never read as "not set". The free-form objects (a tool
  input or schema, `output_schema`, `metadata`, `container`) are not looked
  into. Replies may carry fields `caig` does not know.
- A request file carrying a top-level `api_key`, `x-api-key`,
  `Authorization`, or `authorization` field is refused with kind
  `unsupported` (exit 1) before any provider is called. `--key-env`
  naming an empty value, `PATH`, or `HOME` is a usage error (exit 2).
- `Debug` output for `Request`, `Message`, `ContentPart`, `Response`,
  `StreamEvent`, and `ToolDef` redacts text bodies to lengths (character
  or byte counts). A caller who pasted a key into a message, a tool input,
  or a tool description will not see it printed by `{:?}`.
- Errors carry no free text: each `GatewayError` variant maps to a stable
  kind string and at most a numeric detail (a status, a retry delay, a
  byte length). No variant carries a provider message body.
- No secret-shaped literal belongs on any source line. Tests that need a
  provider-shaped key assemble it at run time from pieces on separate
  lines, so the full string exists only in memory; a real secret never
  belongs in this repository at all.

## Licence

LGPL-3.0-only WITH LGPL-3.0-linking-exception. See `LICENSE` and
`LICENSES/`.
