//! Provider-neutral request and response types (stub).
//!
//! The full type definitions — `Request`, `Response`, `Message`, `Role`,
//! `ContentPart`, `ToolDef`, `Usage`, and the streaming event model — arrive
//! with the next slice of this chain. Until then this module carries only a
//! minimal `Request` so the crate compiles and its smoke test can round-trip
//! it through JSON. The caller-chosen model id and the one user text message
//! below are test fixtures, not defaults a real call may rely on.

use serde::{Deserialize, Serialize};

/// One part of a message's content: text (the full non-text shapes arrive
/// with the full type definitions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Plain text content.
    Text { text: String },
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

/// A minimal gateway request: the caller-chosen model id and the messages to
/// send. The full request shape (system prompt, tools, streaming, limits)
/// arrives with the full type definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Request {
    /// The model to call, chosen by the caller from a `cai` offer — never
    /// selected by this crate.
    pub model: String,
    /// The messages to send, in order.
    pub messages: Vec<Message>,
}

impl Request {
    /// A minimal valid request for tests: `model = "test-model"` and one
    /// user text message. Never use it for a real call.
    pub fn default_for_test() -> Self {
        Self {
            model: "test-model".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: vec![ContentPart::Text {
                    text: "hello".to_string(),
                }],
            }],
        }
    }
}

/// A tool the model may call. Stub: the full definition arrives with the full
/// type definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    /// The tool's name.
    pub name: String,
    /// What the tool does, for the model.
    pub description: String,
    /// The JSON schema of the tool's input.
    pub input_schema: serde_json::Value,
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

/// A gateway response. Stub: the full definition arrives with the full type
/// definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    /// The response text.
    pub text: String,
    /// The response content parts, in order.
    pub content: Vec<ContentPart>,
    /// Why the model stopped, when it reported one.
    pub stop_reason: Option<String>,
    /// Provider-reported usage.
    pub usage: Usage,
    /// The model the provider said it served, when it reported one.
    pub model_reported: Option<String>,
    /// The provider's request id, when it reported one.
    pub request_id: Option<String>,
}
