//! The Anthropic Messages adapter: a direct call to
//! `POST {endpoint}/v1/messages`, in both modes, behind the
//! [`Provider`](crate::provider::Provider) trait.
//!
//! Wire contract (public Messages API): headers `x-api-key`,
//! `anthropic-version: 2023-06-01` and `content-type: application/json`;
//! body `model`, `max_tokens` (required by the API), `system`, `messages`,
//! `tools`, `stream`. The key arrives only as the `Option<&str>` argument
//! and is sent only as the `x-api-key` header; a missing key fails with
//! [`GatewayError::Auth`] before any request. No provider free text ever
//! enters an error: failures map to the fixed [`GatewayError`] kinds.
//!
//! The HTTP leg sits behind [`HttpTransport`] so tests inject a canned
//! reply without a network or a dev server; the production transport is
//! [`UreqTransport`]. SSE framing reuses
//! [`sse_data_payload`](crate::provider::sse_data_payload) from slice 03.

use std::collections::HashMap;
use std::fmt;
use std::io::{BufRead, BufReader, Read};
use std::time::Duration;

use serde_json::{Map, Value, json};
use ureq::tls::{RootCerts, TlsConfig};

use crate::error::GatewayError;
use crate::provider::Provider;
use crate::types::{
    CacheBreakpoint, ContentPart, Request, Response, Role, StreamEvent, ToolDef, Usage,
    passable_url,
};

/// The public Messages endpoint host. Overriding it stays operator data
/// (the CLI `--endpoint` flag); no private host belongs here.
pub const DEFAULT_ENDPOINT: &str = "https://api.anthropic.com";

/// The `anthropic-version` header value every Messages call sends.
const API_VERSION: &str = "2023-06-01";

/// `max_tokens` sent when the caller set no limit: the API requires the
/// field, so an omission would otherwise be a provider-side 400.
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Default per-call timeout for the provider, matching the CLI default.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// How long connecting may take, encryption included. A provider that is away is told apart from
/// one that thinks for long: only the second is worth the whole timeout of a call. Generous, for
/// a machine under full load.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);

/// Cap on a non-streaming reply body read into memory.
const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;

/// Cap on one streamed SSE line, so a hostile or broken peer cannot make
/// the line buffer grow without bound.
const MAX_STREAM_LINE_BYTES: usize = 1024 * 1024;

/// One HTTP reply as the adapter consumes it: a status, the response
/// headers (name/value pairs), and the body as a reader — fully buffered
/// for `complete`, read line by line for `stream`.
pub struct HttpReply {
    /// The HTTP status code.
    pub status: u16,
    /// Response headers as `(name, value)` pairs.
    pub headers: Vec<(String, String)>,
    /// The response body.
    pub body: Box<dyn Read + Send>,
}

/// The HTTP leg of an adapter call, behind a trait so tests inject canned
/// replies. `body` is the already-built JSON request value; an `Err` is a
/// transport failure (no provider answer existed).
pub trait HttpTransport: Send + Sync {
    /// POST `body` as JSON to `url` with `headers`, returning the reply.
    fn post(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> Result<HttpReply, GatewayError>;
}

/// Whether `uri` names this machine: `localhost` or a loopback address.
fn is_this_machine(uri: &ureq::http::Uri) -> bool {
    uri.host().is_some_and(|host| {
        let host = host.trim_start_matches('[').trim_end_matches(']');
        host.eq_ignore_ascii_case("localhost")
            || host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|address| address.is_loopback())
    })
}

/// Whether a key may be sent to `url`: over `https`, or over `http` to this
/// machine only. Over `http` anywhere else a proxy or the network reads it.
pub(crate) fn key_may_go_to(url: &str) -> bool {
    url.parse::<ureq::http::Uri>()
        .is_ok_and(|uri| match uri.scheme_str() {
            Some("https") => true,
            Some("http") => is_this_machine(&uri),
            _ => false,
        })
}

/// The production transport: `ureq`, configured so 4xx/5xx replies come
/// back as replies (with bodies) for the adapter to classify, instead of
/// as opaque transport errors. A redirect is never followed, so the key and
/// the request reach the endpoint only; a 3xx reply is a
/// [`GatewayError::Provider`] error. A call to this machine takes no proxy;
/// the others follow `HTTP(S)_PROXY`. A certificate counts when this machine
/// trusts it, so an endpoint with a certificate of one's own works too.
pub struct UreqTransport {
    agent: ureq::Agent,
}

impl UreqTransport {
    /// A transport whose calls time out after `timeout`.
    pub fn new(timeout: Duration) -> Self {
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(timeout))
            .timeout_connect(Some(CONNECT_TIMEOUT))
            // Some providers turn the default name of a library away.
            .user_agent(concat!("caig/", env!("CARGO_PKG_VERSION")))
            .tls_config(
                TlsConfig::builder()
                    .root_certs(RootCerts::PlatformVerifier)
                    .build(),
            )
            .build();
        Self {
            agent: ureq::Agent::new_with_config(config),
        }
    }
}

/// `request` as it goes out: past any proxy when it stays on this machine, and with `headers`.
fn addressed<B>(
    request: ureq::RequestBuilder<B>,
    url: &str,
    headers: &[(String, String)],
) -> ureq::RequestBuilder<B> {
    let mut request = request;
    if url
        .parse::<ureq::http::Uri>()
        .is_ok_and(|uri| is_this_machine(&uri))
    {
        request = request.config().proxy(None).build();
    }
    for (name, value) in headers {
        request = request.header(name.as_str(), value.as_str());
    }
    request
}

/// What came back, whatever its status. A redirect is an error: it is never followed.
fn reply_of(response: ureq::http::Response<ureq::Body>) -> Result<HttpReply, GatewayError> {
    let status = response.status().as_u16();
    if (300..400).contains(&status) {
        return Err(GatewayError::Provider {
            status: Some(status),
        });
    }
    let headers: Vec<(String, String)> = response
        .headers()
        .iter()
        .map(|(name, value)| {
            (
                name.to_string(),
                String::from_utf8_lossy(value.as_bytes()).into_owned(),
            )
        })
        .collect();
    let (_, body) = response.into_parts();
    Ok(HttpReply {
        status,
        headers,
        body: Box::new(body.into_reader()),
    })
}

impl UreqTransport {
    /// GET `url` with `query` and `headers`. Not part of [`HttpTransport`]: a model is only ever
    /// posted to, and what a provider lists is read by the commands alone.
    pub(crate) fn get(
        &self,
        url: &str,
        query: &[(&str, &str)],
        headers: &[(String, String)],
    ) -> Result<HttpReply, GatewayError> {
        let request = addressed(self.agent.get(url), url, headers);
        let response = request
            .query_pairs(query.iter().copied())
            .call()
            .map_err(|_| GatewayError::Network)?;
        reply_of(response)
    }
}

impl fmt::Debug for UreqTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UreqTransport").finish_non_exhaustive()
    }
}

impl HttpTransport for UreqTransport {
    fn post(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> Result<HttpReply, GatewayError> {
        let response = addressed(self.agent.post(url), url, headers)
            .send_json(body)
            .map_err(|_| GatewayError::Network)?;
        reply_of(response)
    }
}

/// The Anthropic Messages provider: direct calls to `POST /v1/messages`
/// on `endpoint`, with `timeout` bounding each call.
pub struct AnthropicProvider {
    /// The endpoint base URL (no trailing path); `/v1/messages` is
    /// appended per call.
    pub endpoint: String,
    /// Per-call timeout, handed to the default transport at construction.
    pub timeout: Duration,
    transport: Box<dyn HttpTransport>,
}

impl fmt::Debug for AnthropicProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Never renders a key: the provider holds none between calls.
        f.debug_struct("AnthropicProvider")
            .field("endpoint", &self.endpoint)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl Default for AnthropicProvider {
    fn default() -> Self {
        Self::new(DEFAULT_ENDPOINT, DEFAULT_TIMEOUT)
    }
}

impl AnthropicProvider {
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

    fn messages_url(&self) -> String {
        format!("{}/v1/messages", self.endpoint.trim_end_matches('/'))
    }

    /// Send one request; the key requirement is enforced here so both
    /// modes fail with [`GatewayError::Auth`] before any request.
    fn send(
        &self,
        req: &Request,
        key: Option<&str>,
        stream: bool,
    ) -> Result<HttpReply, GatewayError> {
        let key = key
            .filter(|value| !value.is_empty())
            .ok_or(GatewayError::Auth)?;
        let url = self.messages_url();
        if !key_may_go_to(&url) {
            return Err(GatewayError::Unsupported);
        }
        let headers = vec![
            ("x-api-key".to_string(), key.to_string()),
            ("anthropic-version".to_string(), API_VERSION.to_string()),
            ("content-type".to_string(), "application/json".to_string()),
        ];
        self.transport
            .post(&url, &headers, &request_body(req, stream)?)
    }
}

impl Provider for AnthropicProvider {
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
            let Some(payload) = crate::provider::sse_data_payload(&line) else {
                continue;
            };
            if payload.trim() == "[DONE]" {
                continue;
            }
            handle_stream_payload(payload, &mut state, sink)?;
        }
        if !state.saw_done {
            return Err(GatewayError::Unparsable { len: bytes_seen });
        }
        Ok(())
    }
}

/// Build the Messages request body for `req`. Pure and unit-tested.
///
/// - `max_tokens` defaults to 4096 when the caller omitted it.
/// - System material (the `system` field plus any `role: system`
///   messages) is extracted to the top-level `system` field, joined with
///   blank lines; the API takes no system role. A system message holding
///   anything but text is refused with [`GatewayError::Unsupported`].
/// - A `role: tool` message becomes a `user` message holding its
///   `tool_result` blocks, the shape the API expects.
/// - `tools` is omitted when empty; `stream` is always stated.
pub fn request_body(req: &Request, stream: bool) -> Result<Value, GatewayError> {
    let mut system_parts: Vec<String> = Vec::new();
    if let Some(system) = &req.system
        && !system.is_empty()
    {
        system_parts.push(system.clone());
    }
    let mut messages: Vec<Value> = Vec::new();
    // Where each request message went, for cache breakpoints.
    let mut placed: Vec<Option<usize>> = Vec::new();
    for message in &req.messages {
        placed.push((message.role != Role::System).then_some(messages.len()));
        match message.role {
            Role::System => {
                for part in &message.content {
                    let ContentPart::Text { text } = part else {
                        return Err(GatewayError::Unsupported);
                    };
                    if !text.is_empty() {
                        system_parts.push(text.clone());
                    }
                }
            }
            Role::User | Role::Assistant | Role::Tool => {
                let role = if message.role == Role::Assistant {
                    "assistant"
                } else {
                    // Tool results travel in a user turn on the wire.
                    "user"
                };
                messages.push(json!({
                    "role": role,
                    "content": message
                        .content
                        .iter()
                        .map(content_part_value)
                        .collect::<Result<Vec<_>, _>>()?,
                }));
            }
        }
    }

    let mut body = Map::new();
    body.insert("model".to_string(), json!(req.model));
    body.insert(
        "max_tokens".to_string(),
        json!(req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
    );
    if !system_parts.is_empty() {
        body.insert("system".to_string(), json!(system_parts.join("\n\n")));
    }
    if let Some(temperature) = &req.temperature {
        body.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(top_p) = &req.top_p {
        body.insert("top_p".to_string(), json!(top_p));
    }
    if let Some(top_k) = req.top_k {
        body.insert("top_k".to_string(), json!(top_k));
    }
    if !req.stop_sequences.is_empty() {
        body.insert("stop_sequences".to_string(), json!(req.stop_sequences));
    }
    if let Some(thinking) = &req.thinking {
        body.insert("thinking".to_string(), json!(thinking));
    }
    let mut output = Map::new();
    if let Some(effort) = &req.effort {
        output.insert("effort".to_string(), json!(effort));
    }
    if let Some(schema) = &req.output_schema {
        output.insert(
            "format".to_string(),
            json!({ "type": "json_schema", "schema": schema }),
        );
    }
    if !output.is_empty() {
        body.insert("output_config".to_string(), Value::Object(output));
    }
    if let Some(choice) = &req.tool_choice {
        body.insert("tool_choice".to_string(), json!(choice));
    }
    if let Some(tier) = &req.service_tier {
        body.insert("service_tier".to_string(), json!(tier));
    }
    if let Some(geo) = &req.inference_geo {
        body.insert("inference_geo".to_string(), json!(geo));
    }
    if let Some(container) = &req.container {
        body.insert("container".to_string(), container.clone());
    }
    if let Some(user_id) = &req.user_id {
        body.insert("metadata".to_string(), json!({ "user_id": user_id }));
    }
    body.insert("messages".to_string(), Value::Array(messages));
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|tool: &ToolDef| {
                let mut value = json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                });
                if let Some(strict) = tool.strict {
                    value["strict"] = json!(strict);
                }
                value
            })
            .collect();
        body.insert("tools".to_string(), Value::Array(tools));
    }
    body.insert("stream".to_string(), json!(stream));
    let mut body = Value::Object(body);
    for breakpoint in &req.cache {
        mark_cached(&mut body, breakpoint, &placed)?;
    }
    Ok(body)
}

/// Put `cache_control` on the block `breakpoint` names. One that names no
/// block, a block already marked, or a thinking block (which takes no mark)
/// is refused.
fn mark_cached(
    body: &mut Value,
    breakpoint: &CacheBreakpoint,
    placed: &[Option<usize>],
) -> Result<(), GatewayError> {
    let (block, ttl) = match breakpoint {
        CacheBreakpoint::System { ttl } => {
            // A plain string takes no mark: send the system material as a
            // text block.
            if let Some(system) = body.get_mut("system")
                && let Some(text) = system.as_str()
            {
                *system = json!([{ "type": "text", "text": text }]);
            }
            (body.pointer_mut("/system/0"), ttl)
        }
        CacheBreakpoint::Tool { index, ttl } => (
            body.get_mut("tools")
                .and_then(|tools| tools.get_mut(*index)),
            ttl,
        ),
        CacheBreakpoint::Part { message, part, ttl } => (
            placed
                .get(*message)
                .copied()
                .flatten()
                .and_then(|at| body.get_mut("messages")?.get_mut(at))
                .and_then(|message| message.get_mut("content")?.get_mut(*part)),
            ttl,
        ),
    };
    let block = block
        .and_then(Value::as_object_mut)
        .filter(|block| {
            !block.contains_key("cache_control")
                && !matches!(
                    block.get("type").and_then(Value::as_str),
                    Some("thinking" | "redacted_thinking")
                )
        })
        .ok_or(GatewayError::Unsupported)?;
    let mut mark = json!({ "type": "ephemeral" });
    if let Some(ttl) = ttl {
        mark["ttl"] = json!(ttl);
    }
    block.insert("cache_control".to_string(), mark);
    Ok(())
}

/// One content part on the wire.
fn content_part_value(part: &ContentPart) -> Result<Value, GatewayError> {
    Ok(match part {
        ContentPart::Text { text } => json!({ "type": "text", "text": text }),
        ContentPart::Image {
            media_type,
            data_b64,
        } => json!({
            "type": "image",
            "source": { "type": "base64", "media_type": media_type, "data": data_b64 },
        }),
        ContentPart::ImageUrl { url } => json!({
            "type": "image",
            "source": { "type": "url", "url": passable_url(url)? },
        }),
        ContentPart::Document {
            media_type,
            data_b64,
            title,
        } => document_value(
            json!({ "type": "base64", "media_type": media_type, "data": data_b64 }),
            title.as_deref(),
        ),
        ContentPart::DocumentUrl { url, title } => document_value(
            json!({ "type": "url", "url": passable_url(url)? }),
            title.as_deref(),
        ),
        ContentPart::Thinking {
            thinking,
            signature,
        } => json!({ "type": "thinking", "thinking": thinking, "signature": signature }),
        ContentPart::RedactedThinking { data } => {
            json!({ "type": "redacted_thinking", "data": data })
        }
        ContentPart::ToolUse { id, name, input } => json!({
            "type": "tool_use", "id": id, "name": name, "input": input,
        }),
        ContentPart::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => {
            let mut value = json!({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": content
                    .iter()
                    .map(content_part_value)
                    .collect::<Result<Vec<_>, _>>()?,
            });
            if *is_error {
                value["is_error"] = json!(true);
            }
            value
        }
    })
}

/// A `document` block around `source`.
fn document_value(source: Value, title: Option<&str>) -> Value {
    let mut value = json!({ "type": "document", "source": source });
    if let Some(title) = title {
        value["title"] = json!(title);
    }
    value
}

/// One reply content block as a provider-neutral part. Blocks the neutral
/// model cannot hold (server-tool results) are skipped, never rendered as
/// text.
fn content_part_from_value(block: &Value) -> Option<ContentPart> {
    match block.get("type")?.as_str()? {
        "text" => Some(ContentPart::Text {
            text: block
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        }),
        "thinking" => Some(ContentPart::Thinking {
            thinking: string_at(block, "thinking"),
            signature: string_at(block, "signature"),
        }),
        "redacted_thinking" => Some(ContentPart::RedactedThinking {
            data: string_at(block, "data"),
        }),
        "tool_use" => Some(ContentPart::ToolUse {
            id: block
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            name: block
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            input: block.get("input").cloned().unwrap_or_else(|| json!({})),
        }),
        _ => None,
    }
}

/// The string at `key`, or empty.
fn string_at(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// Provider usage on the wire (`input_tokens`, `output_tokens`,
/// `cache_read_input_tokens`, `cache_creation_input_tokens`) as neutral
/// [`Usage`]; absent counters stay `None`. `input_tokens` counts neither the
/// tokens read from the cache nor those written to it.
fn usage_from_value(value: &Value) -> Usage {
    Usage {
        tokens_in: value.get("input_tokens").and_then(Value::as_u64),
        tokens_out: value.get("output_tokens").and_then(Value::as_u64),
        tokens_cached: value.get("cache_read_input_tokens").and_then(Value::as_u64),
        tokens_cache_written: value
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64),
        cost: None,
    }
}

/// The `retry-after` header (seconds) when present and parseable.
pub(crate) fn retry_after_secs(headers: &[(String, String)]) -> Option<u64> {
    headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("retry-after"))
        .and_then(|(_, value)| value.trim().parse::<u64>().ok())
}

/// Classify an HTTP reply: an `overloaded_error` body is rate limiting
/// whatever the status, then 401/403 → auth, 402 → payment required,
/// 429 → rate limited (with any `retry-after`), everything else →
/// provider with its status.
fn map_http_error(status: u16, headers: &[(String, String)], body: &[u8]) -> GatewayError {
    if let Ok(value) = serde_json::from_slice::<Value>(body)
        && error_type(&value) == Some("overloaded_error")
    {
        return GatewayError::RateLimited {
            retry_after_secs: retry_after_secs(headers),
        };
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

/// The `error.type` of a parsed reply, when it carries an error object.
fn error_type(value: &Value) -> Option<&str> {
    value
        .get("error")
        .and_then(|error| error.get("type"))
        .and_then(Value::as_str)
}

/// Map a non-streaming reply body to a [`Response`], or classify the
/// failure. A malformed success body is
/// [`GatewayError::Unparsable`] with the byte length only.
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
    if parsed.get("error").is_some_and(Value::is_object) {
        return Err(match stream_error(&parsed) {
            GatewayError::RateLimited { .. } => GatewayError::RateLimited {
                retry_after_secs: retry_after_secs(headers),
            },
            other => other,
        });
    }
    let Some(blocks) = parsed.get("content").and_then(Value::as_array) else {
        return Err(GatewayError::Unparsable { len: body.len() });
    };
    let content: Vec<ContentPart> = blocks.iter().filter_map(content_part_from_value).collect();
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
        stop_reason: parsed
            .get("stop_reason")
            .and_then(Value::as_str)
            .map(str::to_string),
        stop_sequence: parsed
            .get("stop_sequence")
            .and_then(Value::as_str)
            .map(str::to_string),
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

/// Read `reader` to the end, refusing more than `max` bytes. An IO
/// failure is a transport failure: [`GatewayError::Network`].
pub(crate) fn read_bounded(reader: &mut dyn Read, max: usize) -> Result<Vec<u8>, GatewayError> {
    let mut bytes = Vec::new();
    reader
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| GatewayError::Network)?;
    if bytes.len() > max {
        return Err(GatewayError::Unparsable { len: bytes.len() });
    }
    Ok(bytes)
}

/// Read one `\n`-terminated line (with its terminator still attached —
/// the SSE payload extractor strips `\n` and any preceding `\r`), or
/// `None` at clean EOF. A line past `max` bytes fails instead of growing
/// the buffer without bound.
pub(crate) fn read_line_bounded(
    reader: &mut BufReader<Box<dyn Read + Send>>,
    max: usize,
) -> Result<Option<String>, GatewayError> {
    let mut line: Vec<u8> = Vec::new();
    loop {
        let available = reader.fill_buf().map_err(|_| GatewayError::Network)?;
        if available.is_empty() {
            break;
        }
        match available.iter().position(|byte| *byte == b'\n') {
            Some(pos) => {
                line.extend_from_slice(&available[..=pos]);
                reader.consume(pos + 1);
                break;
            }
            None => {
                line.extend_from_slice(available);
                let consumed = available.len();
                reader.consume(consumed);
            }
        }
        if line.len() > max {
            return Err(GatewayError::Unparsable { len: line.len() });
        }
    }
    if line.is_empty() {
        return Ok(None);
    }
    if line.len() > max {
        return Err(GatewayError::Unparsable { len: line.len() });
    }
    let text = String::from_utf8(line.clone())
        .map_err(|_| GatewayError::Unparsable { len: line.len() })?;
    Ok(Some(text))
}

/// State carried across one stream: usage merged from `message_start`
/// (input/cache counters) and `message_delta` (output counter), the stop
/// reason from the last `message_delta`, and tool-call ids by block index
/// so input deltas can name their call.
#[derive(Default)]
struct StreamState {
    usage: Usage,
    stop_reason: Option<String>,
    stop_sequence: Option<String>,
    tool_ids: HashMap<u64, String>,
    /// The signature of each open thinking block, by block index.
    signatures: HashMap<u64, String>,
    saw_done: bool,
}

impl StreamState {
    fn merge_usage(&mut self, value: &Value) {
        let seen = usage_from_value(value);
        if seen.tokens_in.is_some() {
            self.usage.tokens_in = seen.tokens_in;
        }
        if seen.tokens_out.is_some() {
            self.usage.tokens_out = seen.tokens_out;
        }
        if seen.tokens_cached.is_some() {
            self.usage.tokens_cached = seen.tokens_cached;
        }
        if seen.tokens_cache_written.is_some() {
            self.usage.tokens_cache_written = seen.tokens_cache_written;
        }
    }
}

/// Map one SSE `data:` payload to stream events. `ping` and unknown event
/// types are ignored; an `error` event is a returned [`GatewayError`],
/// classified from its `error.type` without any provider prose.
fn handle_stream_payload(
    payload: &str,
    state: &mut StreamState,
    sink: &mut dyn FnMut(StreamEvent),
) -> Result<(), GatewayError> {
    let value: Value = serde_json::from_str(payload)
        .map_err(|_| GatewayError::Unparsable { len: payload.len() })?;
    if value.get("error").is_some_and(Value::is_object) {
        return Err(stream_error(&value));
    }
    let Some(kind) = value.get("type").and_then(Value::as_str) else {
        return Ok(());
    };
    match kind {
        "ping" => Ok(()),
        "message_start" => {
            if let Some(usage) = value.pointer("/message/usage") {
                state.merge_usage(usage);
            }
            let named = |at: &str| value.pointer(at).and_then(Value::as_str).map(str::to_owned);
            sink(StreamEvent::Started {
                model_reported: named("/message/model"),
                request_id: named("/message/id"),
            });
            Ok(())
        }
        "content_block_start" => {
            let Some(block) = value.get("content_block") else {
                return Ok(());
            };
            let index = value.get("index").and_then(Value::as_u64).unwrap_or(0);
            match block.get("type").and_then(Value::as_str) {
                Some("tool_use") => {
                    let id = string_at(block, "id");
                    state.tool_ids.insert(index, id.clone());
                    sink(StreamEvent::ToolUseStart {
                        id,
                        name: string_at(block, "name"),
                    });
                }
                Some("thinking") => {
                    let text = string_at(block, "thinking");
                    if !text.is_empty() {
                        sink(StreamEvent::ThinkingDelta { text });
                    }
                    state
                        .signatures
                        .insert(index, string_at(block, "signature"));
                }
                Some("redacted_thinking") => sink(StreamEvent::RedactedThinking {
                    data: string_at(block, "data"),
                }),
                _ => {}
            }
            Ok(())
        }
        "content_block_delta" => {
            let delta = value.get("delta");
            let delta_type = delta
                .and_then(|d| d.get("type"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            match delta_type {
                "text_delta" => sink(StreamEvent::TextDelta {
                    text: delta
                        .and_then(|d| d.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                }),
                "thinking_delta" => sink(StreamEvent::ThinkingDelta {
                    text: delta
                        .and_then(|d| d.get("thinking"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                }),
                "input_json_delta" => {
                    let index = value.get("index").and_then(Value::as_u64).unwrap_or(0);
                    sink(StreamEvent::ToolInputDelta {
                        id: state.tool_ids.get(&index).cloned().unwrap_or_default(),
                        partial_json: delta
                            .and_then(|d| d.get("partial_json"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    });
                }
                // Held until the block ends.
                "signature_delta" => {
                    let index = value.get("index").and_then(Value::as_u64).unwrap_or(0);
                    if let Some(delta) = delta {
                        state
                            .signatures
                            .entry(index)
                            .or_default()
                            .push_str(&string_at(delta, "signature"));
                    }
                }
                // Anything new: no neutral event.
                _ => {}
            }
            Ok(())
        }
        "content_block_stop" => {
            let index = value.get("index").and_then(Value::as_u64).unwrap_or(0);
            if let Some(signature) = state.signatures.remove(&index)
                && !signature.is_empty()
            {
                sink(StreamEvent::ThinkingSignature { signature });
            }
            Ok(())
        }
        "message_delta" => {
            if let Some(usage) = value.get("usage") {
                state.merge_usage(usage);
            }
            if let Some(stop) = value.pointer("/delta/stop_reason").and_then(Value::as_str) {
                state.stop_reason = Some(stop.to_string());
            }
            if let Some(stop) = value
                .pointer("/delta/stop_sequence")
                .and_then(Value::as_str)
            {
                state.stop_sequence = Some(stop.to_string());
            }
            sink(StreamEvent::UsageUpdate {
                usage: state.usage.clone(),
            });
            Ok(())
        }
        "message_stop" => {
            state.saw_done = true;
            sink(StreamEvent::Done {
                stop_reason: state.stop_reason.clone(),
                stop_sequence: state.stop_sequence.clone(),
            });
            Ok(())
        }
        "error" => Err(stream_error(&value)),
        _ => Ok(()),
    }
}

/// Classify a streaming `error` event by its `error.type`.
fn stream_error(value: &Value) -> GatewayError {
    match error_type(value) {
        Some("overloaded_error" | "rate_limit_error") => GatewayError::RateLimited {
            retry_after_secs: None,
        },
        Some("authentication_error" | "permission_error") => GatewayError::Auth,
        Some("not_found_error") => GatewayError::Provider { status: Some(404) },
        Some("invalid_request_error") => GatewayError::Provider { status: Some(400) },
        // api_error and anything unrecognised: a provider failure with no
        // status; the type string itself is never propagated.
        _ => GatewayError::Provider { status: None },
    }
}
