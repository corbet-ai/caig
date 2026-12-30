//! Provider-neutral request and response types, and the streaming event
//! model shared by every provider adapter.
//!
//! These types mirror what `cai` already records per attempt (response
//! text, `tokens_in`/`tokens_out`/`tokens_cached`/`tokens_cache_written`, `cost`, and a structured
//! error) without importing `cai`: `caig` stays a leaf crate. A `None`
//! counter in [`Usage`] means "the provider did not report it"; values are
//! never invented here.
//!
//! Decoding a reply tolerates fields this crate does not know (a provider may
//! add fields over time). Decoding a [`Request`] refuses them by name, at any
//! depth: a misspelt setting must not be read as "not set".

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::GatewayError;

/// One part of a message's content: text, an image, a document, the model's
/// thinking, a tool call it made, or the result handed back to a tool call.
///
/// A URL in a part is passed on to the provider and never fetched here; one
/// that is not plain `http(s)`, or holds login details, is refused.
///
/// `Debug` is hand-written and redacted: a text body prints as its
/// character count and image data as its byte length, because a caller may
/// have pasted a key into either. A tool input prints as its serialized
/// length for the same reason. Ids and names keep their normal debug form.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Plain text content.
    Text {
        /// The text itself.
        text: String,
    },
    /// An image, carried as base64-encoded bytes plus its media type.
    Image {
        /// The image media type, for example `image/png`.
        media_type: String,
        /// The image bytes, base64-encoded.
        data_b64: String,
    },
    /// An image the provider reads from a URL.
    ImageUrl {
        /// Where the image is.
        url: String,
    },
    /// A document, for example a PDF, carried as base64-encoded bytes.
    Document {
        /// The document media type, for example `application/pdf`.
        media_type: String,
        /// The document bytes, base64-encoded.
        data_b64: String,
        /// The document's title or file name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    /// A document the provider reads from a URL.
    DocumentUrl {
        /// Where the document is.
        url: String,
        /// The document's title or file name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    /// A block of the model's thinking. Hand it back unchanged: the provider
    /// checks `signature` against it.
    Thinking {
        /// The thinking text; empty when the provider left it out.
        thinking: String,
        /// The provider's signature over the block.
        signature: String,
    },
    /// Thinking the provider returned encrypted. Hand it back unchanged.
    RedactedThinking {
        /// The encrypted block.
        data: String,
    },
    /// A tool call the model asked to make.
    ToolUse {
        /// The id the model gave this call.
        id: String,
        /// The name of the tool to call.
        name: String,
        /// The tool's input, as JSON.
        input: serde_json::Value,
    },
    /// The result of a tool call, handed back to the model.
    ToolResult {
        /// The id of the [`ContentPart::ToolUse`] this answers.
        tool_use_id: String,
        /// The result content parts, in order.
        content: Vec<ContentPart>,
        /// Whether the tool call failed.
        #[serde(default, skip_serializing_if = "is_unset")]
        is_error: bool,
    },
}

impl fmt::Debug for ContentPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContentPart::Text { text } => f
                .debug_tuple("Text")
                .field(&format_args!("<{} chars>", text.chars().count()))
                .finish(),
            ContentPart::Image {
                media_type,
                data_b64,
            } => f
                .debug_struct("Image")
                .field("media_type", media_type)
                .field("data_b64_len", &data_b64.len())
                .finish(),
            ContentPart::ImageUrl { url } => f
                .debug_struct("ImageUrl")
                .field("url_len", &url.len())
                .finish(),
            ContentPart::Document {
                media_type,
                data_b64,
                title,
            } => f
                .debug_struct("Document")
                .field("media_type", media_type)
                .field("data_b64_len", &data_b64.len())
                .field("title_len", &title.as_ref().map(String::len))
                .finish(),
            ContentPart::DocumentUrl { url, title } => f
                .debug_struct("DocumentUrl")
                .field("url_len", &url.len())
                .field("title_len", &title.as_ref().map(String::len))
                .finish(),
            ContentPart::Thinking {
                thinking,
                signature,
            } => f
                .debug_struct("Thinking")
                .field("thinking_len", &thinking.len())
                .field("signature_len", &signature.len())
                .finish(),
            ContentPart::RedactedThinking { data } => f
                .debug_struct("RedactedThinking")
                .field("data_len", &data.len())
                .finish(),
            ContentPart::ToolUse { id, name, input } => f
                .debug_struct("ToolUse")
                .field("id", id)
                .field("name", name)
                .field(
                    "input_len",
                    &serde_json::to_string(input).map_or(0, |s| s.len()),
                )
                .finish(),
            ContentPart::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => f
                .debug_struct("ToolResult")
                .field("tool_use_id", tool_use_id)
                .field("content", content)
                .field("is_error", is_error)
                .finish(),
        }
    }
}

/// [`ContentPart`] as a request reads it: the same parts, and no other field.
#[derive(Deserialize)]
#[serde(
    remote = "ContentPart",
    tag = "type",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum RequestPart {
    Text {
        text: String,
    },
    Image {
        media_type: String,
        data_b64: String,
    },
    ImageUrl {
        url: String,
    },
    Document {
        media_type: String,
        data_b64: String,
        title: Option<String>,
    },
    DocumentUrl {
        url: String,
        title: Option<String>,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(deserialize_with = "request_parts")]
        content: Vec<ContentPart>,
        #[serde(default)]
        is_error: bool,
    },
}

fn request_parts<'de, D: serde::Deserializer<'de>>(input: D) -> Result<Vec<ContentPart>, D::Error> {
    #[derive(Deserialize)]
    struct Part(#[serde(with = "RequestPart")] ContentPart);
    Ok(Vec::<Part>::deserialize(input)?
        .into_iter()
        .map(|part| part.0)
        .collect())
}

// `serde` ignores extra fields beside a tagged unit variant, so these two
// enums are read through a copy whose unit variants are empty structs.

#[derive(Deserialize)]
#[serde(
    remote = "ToolChoice",
    tag = "type",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum StrictToolChoice {
    Auto {
        #[serde(default)]
        disable_parallel_tool_use: bool,
    },
    Any {
        #[serde(default)]
        disable_parallel_tool_use: bool,
    },
    Tool {
        name: String,
        #[serde(default)]
        disable_parallel_tool_use: bool,
    },
    None {},
}

impl<'de> Deserialize<'de> for ToolChoice {
    fn deserialize<D: serde::Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        StrictToolChoice::deserialize(input)
    }
}

#[derive(Deserialize)]
#[serde(
    remote = "Thinking",
    tag = "type",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum StrictThinking {
    Enabled {
        budget_tokens: u32,
        display: Option<String>,
    },
    Disabled {},
    Adaptive {
        display: Option<String>,
    },
    BetweenTools {},
}

impl<'de> Deserialize<'de> for Thinking {
    fn deserialize<D: serde::Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        StrictThinking::deserialize(input)
    }
}

/// The role of one message in a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// A system instruction message.
    System,
    /// A message from the user.
    User,
    /// A message from the assistant.
    Assistant,
    /// A tool result message.
    Tool,
}

/// One message in a request: a role plus its content parts.
///
/// `Debug` is hand-written and redacted (see [`ContentPart`]).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    /// Who produced this message.
    pub role: Role,
    /// The content parts, in order.
    #[serde(deserialize_with = "request_parts")]
    pub content: Vec<ContentPart>,
}

impl fmt::Debug for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Message")
            .field("role", &self.role)
            .field("content", &self.content)
            .finish()
    }
}

/// A tool the model may call.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolDef {
    /// The tool's name.
    pub name: String,
    /// What the tool does, for the model.
    pub description: String,
    /// The JSON schema of the tool's input.
    pub input_schema: serde_json::Value,
    /// Whether the provider must hold the input to the schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl fmt::Debug for ToolDef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolDef")
            .field("name", &self.name)
            .field("description_len", &self.description.len())
            .field(
                "input_schema_len",
                &serde_json::to_string(&self.input_schema).map_or(0, |s| s.len()),
            )
            .finish()
    }
}

/// `url`, if it may be passed on to a provider: `http` or `https` with a host
/// and no login details. The URL is never fetched here.
pub(crate) fn passable_url(url: &str) -> Result<&str, GatewayError> {
    let plain = url
        .parse::<ureq::http::Uri>()
        .ok()
        .filter(|uri| matches!(uri.scheme_str(), Some("http" | "https")))
        .and_then(|uri| {
            let named = uri.host().is_some_and(|host| !host.is_empty());
            uri.authority().map(|a| named && !a.as_str().contains('@'))
        });
    if plain == Some(true) {
        Ok(url)
    } else {
        Err(GatewayError::Unsupported)
    }
}

/// `true` when a `stream` flag is unset, so it is omitted from the wire
/// shape instead of emitted as `false`.
fn is_unset(flag: &bool) -> bool {
    !*flag
}

/// How the model may use the offered tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoice {
    /// The model decides.
    Auto {
        /// At most one tool call in the reply.
        #[serde(default, skip_serializing_if = "is_unset")]
        disable_parallel_tool_use: bool,
    },
    /// The model must call a tool.
    Any {
        /// At most one tool call in the reply.
        #[serde(default, skip_serializing_if = "is_unset")]
        disable_parallel_tool_use: bool,
    },
    /// The model must call the named tool.
    Tool {
        /// The tool's name.
        name: String,
        /// At most one tool call in the reply.
        #[serde(default, skip_serializing_if = "is_unset")]
        disable_parallel_tool_use: bool,
    },
    /// The model must not call a tool.
    None,
}

/// The thinking setting, in the Messages API's words. Which of these a model
/// accepts is the provider's answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Thinking {
    /// Think within a token budget.
    Enabled {
        /// The most tokens to spend thinking.
        budget_tokens: u32,
        /// How thinking is shown, for example `summarized` or `omitted`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display: Option<String>,
    },
    /// Do not think.
    Disabled,
    /// The model decides how much to think.
    Adaptive {
        /// How thinking is shown, for example `summarized` or `omitted`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display: Option<String>,
    },
    /// Think only between tool calls.
    BetweenTools,
}

/// A prompt cache breakpoint: the request is cached up to and including the
/// block it names. `ttl` is the provider's duration word, for example `1h`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "at", rename_all = "snake_case")]
pub enum CacheBreakpoint {
    /// After the system material.
    System {
        /// How long the entry lives.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttl: Option<String>,
    },
    /// After a tool definition.
    Tool {
        /// Its position in `tools`.
        index: usize,
        /// How long the entry lives.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttl: Option<String>,
    },
    /// After a content part of a message that is not a system message.
    Part {
        /// The message's position in `messages`.
        message: usize,
        /// The part's position in that message's content.
        part: usize,
        /// How long the entry lives.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttl: Option<String>,
    },
}

/// A gateway request. The model id is chosen by the caller from a `cai`
/// offer and is never selected here.
///
/// `Debug` is hand-written and redacted: the system instruction and every
/// message body print as lengths, never text (see [`ContentPart`]).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// The model to call, chosen by the caller from a `cai` offer — never
    /// selected by this crate.
    pub model: String,
    /// The system instruction, when the caller supplied one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// The messages to send, in order.
    pub messages: Vec<Message>,
    /// The most output tokens to generate, when the caller set a limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// The sampling temperature, when the caller set one: the number as
    /// written, so that `0.7` is sent as `0.7`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<serde_json::Number>,
    /// The tools the model may call; empty means no tools offered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDef>,
    /// Whether the caller wants the answer streamed.
    #[serde(default, skip_serializing_if = "is_unset")]
    pub stream: bool,
    /// Caller correlation data (for example an order id and the offer it
    /// matched); never secrets.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
    /// The end user the call is made for. Unlike `metadata`, this is sent to
    /// the provider: give an opaque id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    /// Texts that end the answer when the model writes one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    /// Nucleus sampling, as written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<serde_json::Number>,
    /// Sample from the `top_k` likeliest tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// How the model may use `tools`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// The thinking setting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
    /// How hard the model should work, for example `low` or `high`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// A JSON schema the answer must follow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<serde_json::Value>,
    /// The provider's service tier word.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Where inference must run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
    /// A container to run in: an id, or the provider's object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<serde_json::Value>,
    /// Prompt cache breakpoints.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cache: Vec<CacheBreakpoint>,
}

impl fmt::Debug for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Request")
            .field("model", &self.model)
            .field("system_len", &self.system.as_ref().map(String::len))
            .field("messages", &self.messages)
            .field("max_tokens", &self.max_tokens)
            .field("temperature", &self.temperature)
            .field("tools", &self.tools)
            .field("stream", &self.stream)
            .field("metadata", &self.metadata)
            .field("user_id_len", &self.user_id.as_ref().map(String::len))
            .field("stop_sequences", &self.stop_sequences.len())
            .field("top_p", &self.top_p)
            .field("top_k", &self.top_k)
            .field("tool_choice", &self.tool_choice)
            .field("thinking", &self.thinking)
            .field("effort", &self.effort)
            .field("output_schema", &self.output_schema.is_some())
            .field("service_tier", &self.service_tier)
            .field("inference_geo", &self.inference_geo)
            .field("container", &self.container.is_some())
            .field("cache", &self.cache)
            .finish()
    }
}

impl Request {
    /// A minimal valid request for tests: `model = "test-model"` and one
    /// user text message. Never use it for a real call.
    pub fn default_for_test() -> Self {
        Self {
            model: "test-model".to_string(),
            system: None,
            messages: vec![Message {
                role: Role::User,
                content: vec![ContentPart::Text {
                    text: "hello".to_string(),
                }],
            }],
            ..Self::default()
        }
    }
}

/// Provider-reported usage. A `None` counter means the provider did not
/// report it; values are never invented here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    /// Input tokens not taken from or written to the cache, when the provider
    /// reported them.
    pub tokens_in: Option<u64>,
    /// Output tokens, when the provider reported them.
    pub tokens_out: Option<u64>,
    /// Cached input tokens, when the provider reported them.
    pub tokens_cached: Option<u64>,
    /// Input tokens written to the cache, when the provider reported them. They
    /// are priced apart from other input tokens.
    #[serde(default)]
    pub tokens_cache_written: Option<u64>,
    /// Cost, when the provider reported it.
    #[serde(default, deserialize_with = "float")]
    pub cost: Option<f64>,
}

/// Read an optional float through [`serde_json::Number`]. Inside a tagged
/// enum (a [`StreamEvent`]) serde buffers the value first, and with
/// `arbitrary_precision` a buffered fraction no longer reads as `f64`.
fn float<'de, D: serde::Deserializer<'de>>(input: D) -> Result<Option<f64>, D::Error> {
    Ok(Option::<serde_json::Number>::deserialize(input)?.and_then(|number| number.as_f64()))
}

/// A gateway response.
///
/// `Debug` is hand-written and redacted: the response text and every content
/// part body print as lengths, never text (see [`ContentPart`]).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    /// The response text.
    pub text: String,
    /// The response content parts, in order.
    pub content: Vec<ContentPart>,
    /// Why the model stopped, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    /// The stop sequence that ended the answer, when one did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    /// Provider-reported usage.
    #[serde(default)]
    pub usage: Usage,
    /// The model the provider said it served, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_reported: Option<String>,
    /// The provider's request id, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

impl fmt::Debug for Response {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Response")
            .field("text_len", &self.text.len())
            .field("content", &self.content)
            .field("stop_reason", &self.stop_reason)
            .field(
                "stop_sequence_len",
                &self.stop_sequence.as_ref().map(String::len),
            )
            .field("usage", &self.usage)
            .field("model_reported", &self.model_reported)
            .field("request_id", &self.request_id)
            .finish()
    }
}

/// One event from a streamed response. `ThinkingDelta` is typed here but
/// dropped by callers unless they opt in to seeing it.
///
/// `Debug` is hand-written and redacted: text, thinking and tool-input
/// chunks print as lengths, never text.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// The provider took the request.
    Started {
        /// The model it says it serves, when it says so. Behind a router this
        /// is the one that was picked.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_reported: Option<String>,
        /// The provider's request id, when it reported one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
    },
    /// A chunk of response text.
    TextDelta {
        /// The text chunk.
        text: String,
    },
    /// A chunk of the model's thinking text.
    ThinkingDelta {
        /// The thinking text chunk.
        text: String,
    },
    /// The signature of a thinking block, sent once when the block ends; its
    /// text is the `thinking_delta`s since the block before.
    ThinkingSignature {
        /// The provider's signature over the block.
        signature: String,
    },
    /// Thinking the provider returned encrypted.
    RedactedThinking {
        /// The encrypted block.
        data: String,
    },
    /// The model started calling a tool.
    ToolUseStart {
        /// The id of the tool call.
        id: String,
        /// The name of the tool being called.
        name: String,
    },
    /// A chunk of a tool call's input JSON, still being generated.
    ToolInputDelta {
        /// The id of the tool call.
        id: String,
        /// The partial JSON chunk.
        partial_json: String,
    },
    /// Provider-reported usage, updated so far.
    UsageUpdate {
        /// The usage reported so far.
        usage: Usage,
    },
    /// The response finished.
    Done {
        /// Why the model stopped, when it reported one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_reason: Option<String>,
        /// The stop sequence that ended the answer, when one did.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_sequence: Option<String>,
    },
    /// The stream failed with a structured gateway error.
    Error {
        /// The structured error.
        error: GatewayError,
    },
}

impl fmt::Debug for StreamEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StreamEvent::Started {
                model_reported,
                request_id,
            } => f
                .debug_struct("Started")
                .field("model_reported", model_reported)
                .field("request_id", request_id)
                .finish(),
            StreamEvent::TextDelta { text } => f
                .debug_struct("TextDelta")
                .field("text_len", &text.len())
                .finish(),
            StreamEvent::ThinkingDelta { text } => f
                .debug_struct("ThinkingDelta")
                .field("text_len", &text.len())
                .finish(),
            StreamEvent::ThinkingSignature { signature } => f
                .debug_struct("ThinkingSignature")
                .field("signature_len", &signature.len())
                .finish(),
            StreamEvent::RedactedThinking { data } => f
                .debug_struct("RedactedThinking")
                .field("data_len", &data.len())
                .finish(),
            StreamEvent::ToolUseStart { id, name } => f
                .debug_struct("ToolUseStart")
                .field("id", id)
                .field("name", name)
                .finish(),
            StreamEvent::ToolInputDelta { id, partial_json } => f
                .debug_struct("ToolInputDelta")
                .field("id", id)
                .field("partial_json_len", &partial_json.len())
                .finish(),
            StreamEvent::UsageUpdate { usage } => {
                f.debug_struct("UsageUpdate").field("usage", usage).finish()
            }
            StreamEvent::Done {
                stop_reason,
                stop_sequence,
            } => f
                .debug_struct("Done")
                .field("stop_reason", stop_reason)
                .field(
                    "stop_sequence_len",
                    &stop_sequence.as_ref().map(String::len),
                )
                .finish(),
            StreamEvent::Error { error } => f.debug_struct("Error").field("error", error).finish(),
        }
    }
}
