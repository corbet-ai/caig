//! The OpenAI-compatible Chat Completions adapter: a direct call to
//! `POST {endpoint}/v1/chat/completions`, in both modes, behind the
//! [`Provider`](crate::provider::Provider) trait.
//!
//! This wire shape is the de-facto standard of local runtimes (llama.cpp,
//! vLLM, LM Studio) as well as of the hosted OpenAI API, so it is the first
//! vendor-neutral adapter. The endpoint is operator data with no default:
//! constructing the provider without one fails with
//! [`GatewayError::Unsupported`], never a guessed host.
//!
//! Wire contract: header `Authorization: Bearer <key>` only when a key
//! exists (a local runtime is typically keyless), `content-type:
//! application/json`; body `model`, `messages`, optional `max_tokens` and
//! `temperature`, `tools` (function shape), `stream`, and
//! `stream_options: { include_usage: true }` when streaming. Replies map
//! `choices[0].message.content` (string or parts), `tool_calls`,
//! `finish_reason` and `usage`; streamed deltas map to
//! [`StreamEvent`]s until `data: [DONE]`.
//!
//! The HTTP leg is the [`HttpTransport`] seam from the Messages adapter
//! (slice 04), so tests inject canned replies without a network; error
//! classification reuses the same fixed [`GatewayError`] kinds and never
//! surfaces provider prose.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::BufReader;
use std::time::Duration;

use serde_json::{Map, Value, json};

pub use crate::anthropic::{HttpReply, HttpTransport};
use crate::anthropic::{
    UreqTransport, key_may_go_to, read_bounded, read_line_bounded, retry_after_secs,
};
use crate::error::GatewayError;
use crate::provider::{Provider, sse_data_payload};
use crate::types::{
    ContentPart, Message, Request, Response, StreamEvent, ToolChoice, Usage, passable_url,
};

/// Default per-call timeout for the provider, matching the CLI default.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// Cap on a non-streaming reply body read into memory.
const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;

/// Cap on one streamed SSE line, so a hostile or broken peer cannot make
/// the line buffer grow without bound.
const MAX_STREAM_LINE_BYTES: usize = 1024 * 1024;

/// The OpenAI-compatible provider: direct calls to
/// `POST /v1/chat/completions` on `endpoint`, with `timeout` bounding each
/// call.
pub struct OpenAiCompatProvider {
    /// The endpoint base URL (no trailing path); `/v1/chat/completions`
    /// is appended per call.
    pub endpoint: String,
    /// Per-call timeout, handed to the default transport at construction.
    pub timeout: Duration,
    transport: Box<dyn HttpTransport>,
}

impl fmt::Debug for OpenAiCompatProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Never renders a key: the provider holds none between calls.
        f.debug_struct("OpenAiCompatProvider")
            .field("endpoint", &self.endpoint)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl OpenAiCompatProvider {
    /// A provider for `endpoint`, or [`GatewayError::Unsupported`] when the
    /// operator named no endpoint: there is no default host to guess.
    pub fn try_new(
        endpoint: Option<impl Into<String>>,
        timeout: Duration,
    ) -> Result<Self, GatewayError> {
        let endpoint: String = endpoint.ok_or(GatewayError::Unsupported)?.into();
        if endpoint.is_empty() {
            return Err(GatewayError::Unsupported);
        }
        Ok(Self::new(endpoint, timeout))
    }

    /// A provider calling `endpoint` over the production `ureq` transport.
    pub fn new(endpoint: impl Into<String>, timeout: Duration) -> Self {
        Self::with_transport(endpoint, timeout, Box::new(UreqTransport::new(timeout)))
    }

    /// A provider calling `endpoint` over an injected `transport` (tests).
    pub fn with_transport(
        endpoint: impl Into<String>,
        timeout: Duration,
        transport: Box<dyn HttpTransport>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            timeout,
            transport,
        }
    }

    fn completions_url(&self) -> String {
        format!(
            "{}/v1/chat/completions",
            self.endpoint.trim_end_matches('/')
        )
    }

    /// Send one request. The key is optional here: an absent or empty key
    /// sends no `Authorization` header (a local runtime needs none).
    fn send(
        &self,
        req: &Request,
        key: Option<&str>,
        stream: bool,
    ) -> Result<HttpReply, GatewayError> {
        let mut headers = vec![("content-type".to_string(), "application/json".to_string())];
        let url = self.completions_url();
        if let Some(key) = key.filter(|value| !value.is_empty()) {
            if !key_may_go_to(&url) {
                return Err(GatewayError::Unsupported);
            }
            headers.push(("authorization".to_string(), format!("Bearer {key}")));
        }
        self.transport
            .post(&url, &headers, &request_body(req, stream)?)
    }
}

impl Provider for OpenAiCompatProvider {
    fn complete(&self, req: &Request, key: Option<&str>) -> Result<Response, GatewayError> {
        let mut reply = self.send(req, key, false)?;
        let bytes = read_bounded(&mut reply.body, MAX_BODY_BYTES)?;
        map_complete_response(reply.status, &reply.headers, &bytes)
    }

    fn stream(
        &self,
        req: &Request,
        key: Option<&str>,
        sink: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), GatewayError> {
        let mut reply = self.send(req, key, true)?;
        if !(200..300).contains(&reply.status) {
            // An error reply is a JSON error body, not an SSE stream.
            let bytes = read_bounded(&mut reply.body, MAX_BODY_BYTES)?;
            return Err(map_http_error(reply.status, &reply.headers, &bytes));
        }
        let mut reader = BufReader::new(reply.body);
        let mut state = StreamState::default();
        let mut bytes_seen = 0usize;
        while let Some(line) = read_line_bounded(&mut reader, MAX_STREAM_LINE_BYTES)? {
            bytes_seen += line.len();
            let Some(payload) = sse_data_payload(&line) else {
                continue;
            };
            let payload = payload.trim();
            if payload == "[DONE]" {
                sink(StreamEvent::Done {
                    stop_reason: state.stop_reason.clone(),
                    stop_sequence: None,
                });
                return Ok(());
            }
            handle_stream_payload(payload, &mut state, sink)?;
        }
        // Some servers close the stream without `[DONE]`. With a finish reason the answer
        // is whole; without one it was cut off, or it never was a stream.
        if state.stop_reason.is_some() {
            sink(StreamEvent::Done {
                stop_reason: state.stop_reason.clone(),
                stop_sequence: None,
            });
            return Ok(());
        }
        Err(GatewayError::Unparsable { len: bytes_seen })
    }
}

/// Build the Chat Completions request body for `req`. Pure and
/// unit-tested.
///
/// Every part of the request is either carried or the request is refused
/// with [`GatewayError::Unsupported`]; none is left out.
///
/// - System material (the `system` field plus `role: system` messages)
///   becomes one leading `system` message, joined with blank lines. A system
///   message holding anything but text is refused.
/// - Text is a plain string `content` when it is one part; several parts stay
///   separate entries of the parts array. An image switches a user message to
///   the parts array, as a `data:` URL.
/// - Assistant tool calls become `tool_calls`. An image or a tool result in
///   an assistant message is refused.
/// - Tool results become `tool` messages keyed by `tool_call_id`, from a
///   `tool` message or from the start of a user message. A `tool` message
///   takes text only, so an image in a result is refused, as is a result that
///   follows other parts of its turn.
/// - `max_tokens` is sent only when the caller set one (optional on this
///   API); `tools` only when offered; `stream_options` only when
///   streaming.
pub fn request_body(req: &Request, stream: bool) -> Result<Value, GatewayError> {
    // Settings this API has no field for.
    if req.thinking.is_some()
        || req.top_k.is_some()
        || req.container.is_some()
        || req.inference_geo.is_some()
        || !req.cache.is_empty()
    {
        return Err(GatewayError::Unsupported);
    }
    let mut system_parts: Vec<String> = Vec::new();
    if let Some(system) = &req.system
        && !system.is_empty()
    {
        system_parts.push(system.clone());
    }
    let mut messages: Vec<Value> = Vec::new();
    for message in &req.messages {
        match message.role {
            crate::types::Role::System => {
                let texts = texts_of(&message.content).ok_or(GatewayError::Unsupported)?;
                system_parts.extend(
                    texts
                        .into_iter()
                        .filter(|text| !text.is_empty())
                        .map(str::to_string),
                );
            }
            crate::types::Role::User => messages.extend(user_messages(message)?),
            crate::types::Role::Assistant => messages.push(assistant_message(message)?),
            crate::types::Role::Tool => {
                for part in &message.content {
                    messages.push(tool_message(part)?);
                }
            }
        }
    }
    if !system_parts.is_empty() {
        messages.insert(
            0,
            json!({ "role": "system", "content": system_parts.join("\n\n") }),
        );
    }

    let mut body = Map::new();
    body.insert("model".to_string(), json!(req.model));
    body.insert("messages".to_string(), Value::Array(messages));
    if let Some(max_tokens) = req.max_tokens {
        body.insert("max_tokens".to_string(), json!(max_tokens));
    }
    if let Some(temperature) = &req.temperature {
        body.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(top_p) = &req.top_p {
        body.insert("top_p".to_string(), json!(top_p));
    }
    if !req.stop_sequences.is_empty() {
        body.insert("stop".to_string(), json!(req.stop_sequences));
    }
    if let Some(effort) = &req.effort {
        body.insert("reasoning_effort".to_string(), json!(effort));
    }
    if let Some(schema) = &req.output_schema {
        body.insert(
            "response_format".to_string(),
            json!({
                "type": "json_schema",
                "json_schema": { "name": "response", "schema": schema, "strict": true },
            }),
        );
    }
    if let Some(choice) = &req.tool_choice {
        let (value, one_at_a_time) = match choice {
            ToolChoice::Auto {
                disable_parallel_tool_use,
            } => (json!("auto"), *disable_parallel_tool_use),
            ToolChoice::Any {
                disable_parallel_tool_use,
            } => (json!("required"), *disable_parallel_tool_use),
            ToolChoice::Tool {
                name,
                disable_parallel_tool_use,
            } => (
                json!({ "type": "function", "function": { "name": name } }),
                *disable_parallel_tool_use,
            ),
            ToolChoice::None => (json!("none"), false),
        };
        body.insert("tool_choice".to_string(), value);
        if one_at_a_time {
            body.insert("parallel_tool_calls".to_string(), json!(false));
        }
    }
    if let Some(tier) = &req.service_tier {
        body.insert("service_tier".to_string(), json!(tier));
    }
    if let Some(user_id) = &req.user_id {
        body.insert("user".to_string(), json!(user_id));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|tool| {
                let mut function = json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                });
                if let Some(strict) = tool.strict {
                    function["strict"] = json!(strict);
                }
                json!({ "type": "function", "function": function })
            })
            .collect();
        body.insert("tools".to_string(), Value::Array(tools));
    }
    body.insert("stream".to_string(), json!(stream));
    if stream {
        body.insert(
            "stream_options".to_string(),
            json!({ "include_usage": true }),
        );
    }
    Ok(Value::Object(body))
}

/// The texts of a part list, when every part is text.
fn texts_of(parts: &[ContentPart]) -> Option<Vec<&str>> {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

/// `content` for text parts: none is the empty string, one is that string,
/// several stay separate entries.
fn text_value(texts: &[&str]) -> Value {
    match texts {
        [] => json!(""),
        [text] => json!(text),
        _ => texts
            .iter()
            .map(|text| json!({ "type": "text", "text": text }))
            .collect(),
    }
}

/// One user turn: its leading tool results as `tool` messages, which this
/// API wants directly after the calls, then the other parts as the `user`
/// message.
fn user_messages(message: &Message) -> Result<Vec<Value>, GatewayError> {
    let results = message
        .content
        .iter()
        .take_while(|part| matches!(part, ContentPart::ToolResult { .. }))
        .count();
    let (results, rest) = message.content.split_at(results);
    let mut values = results
        .iter()
        .map(tool_message)
        .collect::<Result<Vec<_>, _>>()?;
    if results.is_empty() || !rest.is_empty() {
        values.push(json!({ "role": "user", "content": content_value(rest)? }));
    }
    Ok(values)
}

/// A user message's `content`: text as [`text_value`], otherwise the parts
/// array (`text`, `image_url` and `file` entries). Anything else is refused:
/// this API takes no thinking blocks and no document by URL.
fn content_value(parts: &[ContentPart]) -> Result<Value, GatewayError> {
    if let Some(texts) = texts_of(parts) {
        return Ok(text_value(&texts));
    }
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => Ok(json!({ "type": "text", "text": text })),
            ContentPart::Image {
                media_type,
                data_b64,
            } => Ok(json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{media_type};base64,{data_b64}") },
            })),
            ContentPart::ImageUrl { url } => Ok(json!({
                "type": "image_url",
                "image_url": { "url": passable_url(url)? },
            })),
            ContentPart::Document {
                media_type,
                data_b64,
                title,
            } => Ok(json!({
                "type": "file",
                "file": {
                    "filename": title.as_deref().unwrap_or("document"),
                    "file_data": format!("data:{media_type};base64,{data_b64}"),
                },
            })),
            ContentPart::DocumentUrl { .. }
            | ContentPart::Thinking { .. }
            | ContentPart::RedactedThinking { .. }
            | ContentPart::ToolUse { .. }
            | ContentPart::ToolResult { .. } => Err(GatewayError::Unsupported),
        })
        .collect()
}

/// One assistant message: its text as `content` (null when it only calls
/// tools) plus any `tool_calls`.
fn assistant_message(message: &Message) -> Result<Value, GatewayError> {
    let mut texts: Vec<&str> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    for part in &message.content {
        match part {
            ContentPart::Text { text } => texts.push(text),
            ContentPart::ToolUse { id, name, input } => tool_calls.push(json!({
                "id": id,
                "type": "function",
                "function": { "name": name, "arguments": input.to_string() },
            })),
            ContentPart::Image { .. }
            | ContentPart::ImageUrl { .. }
            | ContentPart::Document { .. }
            | ContentPart::DocumentUrl { .. }
            | ContentPart::Thinking { .. }
            | ContentPart::RedactedThinking { .. }
            | ContentPart::ToolResult { .. } => {
                return Err(GatewayError::Unsupported);
            }
        }
    }
    let mut value = Map::new();
    value.insert("role".to_string(), json!("assistant"));
    if !tool_calls.is_empty() && texts.iter().all(|text| text.is_empty()) {
        value.insert("content".to_string(), Value::Null);
    } else {
        value.insert("content".to_string(), text_value(&texts));
    }
    if !tool_calls.is_empty() {
        value.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }
    Ok(Value::Object(value))
}

/// The `tool` message for one tool result, keyed by the call id it answers.
/// Any other part, and a result holding more than text, is refused.
fn tool_message(part: &ContentPart) -> Result<Value, GatewayError> {
    // This API has no way to say that a call failed.
    let ContentPart::ToolResult {
        tool_use_id,
        content,
        is_error: false,
    } = part
    else {
        return Err(GatewayError::Unsupported);
    };
    let texts = texts_of(content).ok_or(GatewayError::Unsupported)?;
    Ok(json!({
        "role": "tool",
        "tool_call_id": tool_use_id,
        "content": text_value(&texts),
    }))
}

/// Provider usage on the wire (`prompt_tokens`, `completion_tokens`,
/// `prompt_tokens_details.cached_tokens`) as neutral [`Usage`]; absent
/// counters stay `None`. `prompt_tokens` includes `cached_tokens`, so
/// `cached_tokens` is subtracted to match [`Usage::tokens_in`].
fn usage_from_value(value: &Value) -> Usage {
    let prompt_tokens = value.get("prompt_tokens").and_then(Value::as_u64);
    let tokens_cached = value
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64);
    Usage {
        tokens_in: prompt_tokens.map(|total| total.saturating_sub(tokens_cached.unwrap_or(0))),
        tokens_out: value.get("completion_tokens").and_then(Value::as_u64),
        tokens_cached,
        tokens_cache_written: None,
        cost: None,
    }
}

/// Classify an HTTP reply: an `insufficient_quota` error code is quota
/// exhaustion whatever the status, then 401/403 → auth, 402 → payment
/// required, 429 → rate limited (with any `retry-after`), everything else
/// → provider with its status.
fn map_http_error(status: u16, headers: &[(String, String)], body: &[u8]) -> GatewayError {
    if let Ok(value) = serde_json::from_slice::<Value>(body)
        && error_code(&value) == Some("insufficient_quota")
    {
        return GatewayError::QuotaExceeded;
    }
    match status {
        401 | 403 => GatewayError::Auth,
        402 => GatewayError::PaymentRequired,
        429 => GatewayError::RateLimited {
            retry_after_secs: retry_after_secs(headers),
        },
        other => GatewayError::Provider {
            status: Some(other),
        },
    }
}

/// The `error.code` of a parsed reply, when it carries an error object.
fn error_code(value: &Value) -> Option<&str> {
    value
        .get("error")
        .and_then(|error| error.get("code"))
        .and_then(Value::as_str)
}

/// Map a non-streaming reply body to a [`Response`], or classify the
/// failure. A malformed success body is [`GatewayError::Unparsable`] with
/// the byte length only.
pub fn map_complete_response(
    status: u16,
    headers: &[(String, String)],
    body: &[u8],
) -> Result<Response, GatewayError> {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(_) => {
            return Err(if !(200..300).contains(&status) {
                map_http_error(status, headers, body)
            } else {
                GatewayError::Unparsable { len: body.len() }
            });
        }
    };
    if !(200..300).contains(&status) {
        return Err(map_http_error(status, headers, body));
    }
    if let Some(error) = parsed.get("error").filter(|error| error.is_object()) {
        return Err(match stream_error(error) {
            GatewayError::RateLimited { .. } => GatewayError::RateLimited {
                retry_after_secs: retry_after_secs(headers),
            },
            other => other,
        });
    }
    let Some(choice) = parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
    else {
        return Err(GatewayError::Unparsable { len: body.len() });
    };
    let Some(message) = choice.get("message").and_then(Value::as_object) else {
        return Err(GatewayError::Unparsable { len: body.len() });
    };
    let mut content: Vec<ContentPart> = Vec::new();
    if let Some(value) = message.get("content") {
        content.extend(content_from_value(value));
    }
    if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
        content.extend(tool_calls.iter().filter_map(tool_use_from_value));
    }
    if content.is_empty()
        && message
            .get("refusal")
            .and_then(Value::as_str)
            .is_some_and(|refusal| !refusal.is_empty())
    {
        return Err(GatewayError::Provider { status: None });
    }
    let text: String = content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    Ok(Response {
        text,
        content,
        stop_reason: choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::to_string),
        // This API does not say which stop text fired.
        stop_sequence: None,
        usage: parsed
            .get("usage")
            .map_or_else(Usage::default, usage_from_value),
        model_reported: parsed
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string),
        request_id: parsed.get("id").and_then(Value::as_str).map(str::to_string),
    })
}

/// Reply `message.content` as neutral parts: a bare string is one text
/// part; an array keeps its `text` entries and skips the rest.
fn content_from_value(value: &Value) -> Vec<ContentPart> {
    match value {
        Value::String(text) => vec![ContentPart::Text { text: text.clone() }],
        Value::Array(parts) => parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
            .map(|part| ContentPart::Text {
                text: part
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// One reply `tool_calls[]` entry as a [`ContentPart::ToolUse`]. The
/// arguments string is JSON by contract; anything else is kept verbatim as
/// a JSON string rather than dropped.
fn tool_use_from_value(call: &Value) -> Option<ContentPart> {
    let function = call.get("function");
    let arguments = function
        .and_then(|function| function.get("arguments"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let input = if arguments.is_empty() {
        json!({})
    } else {
        serde_json::from_str(arguments).unwrap_or_else(|_| json!(arguments))
    };
    Some(ContentPart::ToolUse {
        id: call
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        name: function
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        input,
    })
}

/// State carried across one stream: usage merged from chunks, the last
/// `finish_reason`, tool-call ids by fragment index, and the ids already
/// announced.
#[derive(Default)]
struct StreamState {
    usage: Usage,
    prompt_tokens: Option<u64>,
    stop_reason: Option<String>,
    tool_ids: HashMap<u64, String>,
    started: HashSet<String>,
    /// Whether [`StreamEvent::Started`] was sent: every chunk repeats what it holds.
    saw_start: bool,
}

impl StreamState {
    fn merge_usage(&mut self, value: &Value) {
        if let Some(prompt_tokens) = value.get("prompt_tokens").and_then(Value::as_u64) {
            self.prompt_tokens = Some(prompt_tokens);
        }
        if let Some(tokens_out) = value.get("completion_tokens").and_then(Value::as_u64) {
            self.usage.tokens_out = Some(tokens_out);
        }
        if let Some(cached) = value
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
        {
            self.usage.tokens_cached = Some(cached);
        }
        self.usage.tokens_in = self
            .prompt_tokens
            .map(|total| total.saturating_sub(self.usage.tokens_cached.unwrap_or(0)));
    }
}

/// Map one SSE `data:` payload to stream events. Unknown chunk fields are
/// ignored; an `error` object is a returned [`GatewayError`], classified
/// without any provider prose.
fn handle_stream_payload(
    payload: &str,
    state: &mut StreamState,
    sink: &mut dyn FnMut(StreamEvent),
) -> Result<(), GatewayError> {
    let value: Value = serde_json::from_str(payload)
        .map_err(|_| GatewayError::Unparsable { len: payload.len() })?;
    if let Some(error) = value.get("error").filter(|error| error.is_object()) {
        return Err(stream_error(error));
    }
    if !state.saw_start {
        state.saw_start = true;
        let named = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_owned);
        sink(StreamEvent::Started {
            model_reported: named("model"),
            request_id: named("id"),
        });
    }
    if let Some(choices) = value.get("choices").and_then(Value::as_array) {
        for choice in choices {
            if let Some(delta) = choice.get("delta") {
                if delta
                    .get("refusal")
                    .and_then(Value::as_str)
                    .is_some_and(|refusal| !refusal.is_empty())
                {
                    return Err(GatewayError::Provider { status: None });
                }
                if let Some(text) = delta.get("content").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    sink(StreamEvent::TextDelta {
                        text: text.to_string(),
                    });
                }
                if let Some(fragments) = delta.get("tool_calls").and_then(Value::as_array) {
                    for fragment in fragments {
                        handle_tool_fragment(fragment, state, sink);
                    }
                }
            }
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                state.stop_reason = Some(reason.to_string());
            }
        }
    }
    if let Some(usage) = value.get("usage").filter(|usage| usage.is_object()) {
        state.merge_usage(usage);
        sink(StreamEvent::UsageUpdate {
            usage: state.usage.clone(),
        });
    }
    Ok(())
}

/// One streamed `tool_calls[]` fragment: the first fragment of a call id
/// announces the call, every argument fragment feeds its input.
fn handle_tool_fragment(
    fragment: &Value,
    state: &mut StreamState,
    sink: &mut dyn FnMut(StreamEvent),
) {
    let index = fragment.get("index").and_then(Value::as_u64).unwrap_or(0);
    if let Some(id) = fragment
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    {
        state.tool_ids.insert(index, id.to_string());
    }
    let id = state.tool_ids.get(&index).cloned().unwrap_or_default();
    let function = fragment.get("function");
    if !id.is_empty() && state.started.insert(id.clone()) {
        sink(StreamEvent::ToolUseStart {
            id: id.clone(),
            name: function
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        });
    }
    if let Some(arguments) = function
        .and_then(|function| function.get("arguments"))
        .and_then(Value::as_str)
        && !arguments.is_empty()
    {
        sink(StreamEvent::ToolInputDelta {
            id,
            partial_json: arguments.to_string(),
        });
    }
}

/// Classify a streamed `error` object by its code and type.
fn stream_error(error: &Value) -> GatewayError {
    let code = error.get("code").and_then(Value::as_str);
    let kind = error.get("type").and_then(Value::as_str);
    if code == Some("insufficient_quota") {
        return GatewayError::QuotaExceeded;
    }
    if kind == Some("authentication_error") || code == Some("invalid_api_key") {
        return GatewayError::Auth;
    }
    if matches!(kind, Some("rate_limit_error" | "rate_limit_exceeded"))
        || code == Some("rate_limit_exceeded")
    {
        return GatewayError::RateLimited {
            retry_after_secs: None,
        };
    }
    // Anything unrecognised: a provider failure with no status; the provider
    // strings themselves are never propagated.
    GatewayError::Provider { status: None }
}

/// The default timeout, exposed for the CLI's documentation.
pub fn default_timeout() -> Duration {
    DEFAULT_TIMEOUT
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Message, Role};

    #[test]
    fn no_endpoint_is_unsupported() {
        let err = OpenAiCompatProvider::try_new(None::<String>, DEFAULT_TIMEOUT)
            .expect_err("no endpoint must fail");
        assert_eq!(err, GatewayError::Unsupported);
        assert_eq!(err.kind(), "unsupported");
    }

    #[test]
    fn empty_endpoint_is_unsupported() {
        let err = OpenAiCompatProvider::try_new(Some(String::new()), DEFAULT_TIMEOUT)
            .expect_err("empty endpoint must fail");
        assert_eq!(err, GatewayError::Unsupported);
        assert_eq!(err.kind(), "unsupported");
    }

    #[test]
    fn an_endpoint_is_accepted_and_the_url_is_appended() {
        let provider = OpenAiCompatProvider::try_new(
            Some("http://127.0.0.1:8080/".to_string()),
            DEFAULT_TIMEOUT,
        )
        .expect("endpoint given");
        assert_eq!(
            provider.completions_url(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
    }

    #[test]
    fn max_tokens_is_optional_and_stream_options_only_when_streaming() {
        let req = Request::default_for_test();
        let body = request_body(&req, false).expect("body");
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("stream_options").is_none());
        assert_eq!(body["messages"][0]["content"], "hello");
        let body = request_body(&req, true).expect("body");
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn system_material_leads_the_message_list() {
        let mut req = Request::default_for_test();
        req.system = Some("be brief".to_string());
        req.messages.insert(
            0,
            Message {
                role: Role::System,
                content: vec![ContentPart::Text {
                    text: "second".to_string(),
                }],
            },
        );
        let body = request_body(&req, false).expect("body");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "be brief\n\nsecond");
        assert_eq!(body["messages"].as_array().expect("messages").len(), 2);
    }
}
