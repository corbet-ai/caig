//! Provider-neutral request and response types, and the streaming event
//! model shared by every provider adapter.
//!
//! These types mirror what `cai` already records per attempt (response
//! text, `tokens_in`/`tokens_out`/`tokens_cached`, `cost`, and a structured
//! error) without importing `cai`: `caig` stays a leaf crate. A `None`
//! counter in [`Usage`] means "the provider did not report it"; values are
//! never invented here.
//!
//! Decoding tolerates fields this crate does not know (a provider may add
//! fields over time); encoding is strict on the fields emitted here.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::GatewayError;

/// One part of a message's content: text, an image, a tool call the model
/// made, or the result handed back to a tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    },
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// Who produced this message.
    pub role: Role,
    /// The content parts, in order.
    pub content: Vec<ContentPart>,
}

/// A tool the model may call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    /// The tool's name.
    pub name: String,
    /// What the tool does, for the model.
    pub description: String,
    /// The JSON schema of the tool's input.
    pub input_schema: serde_json::Value,
}

/// `true` when a `stream` flag is unset, so it is omitted from the wire
/// shape instead of emitted as `false`.
fn is_unset(flag: &bool) -> bool {
    !*flag
}

/// A gateway request. The model id is chosen by the caller from a `cai`
/// offer and is never selected here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// The sampling temperature, when the caller set one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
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
            max_tokens: None,
            temperature: None,
            tools: Vec::new(),
            stream: false,
            metadata: BTreeMap::new(),
        }
    }
}

/// Provider-reported usage. A `None` counter means the provider did not
/// report it; values are never invented here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    /// Input tokens, when the provider reported them.
    pub tokens_in: Option<u64>,
    /// Output tokens, when the provider reported them.
    pub tokens_out: Option<u64>,
    /// Cached input tokens, when the provider reported them.
    pub tokens_cached: Option<u64>,
    /// Cost, when the provider reported it.
    pub cost: Option<f64>,
}

/// A gateway response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    /// The response text.
    pub text: String,
    /// The response content parts, in order.
    pub content: Vec<ContentPart>,
    /// Why the model stopped, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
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

/// One event from a streamed response. `ThinkingDelta` is typed here but
/// dropped by callers unless they opt in to seeing it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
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
    },
    /// The stream failed with a structured gateway error.
    Error {
        /// The structured error.
        error: GatewayError,
    },
}
