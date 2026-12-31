//! `caig`: Gateway (all direct calls, streaming and non-text included).
//!
//! Letter `g` of the `cai` family. This crate owns direct API calls to model
//! providers: it builds a request from caller-supplied parts, sends it, and
//! returns a structured response or a structured error. Streaming and
//! non-text content (images, tool use) are part of the contract from the
//! start, not add-ons.
//!
//! Boundary with `caih`: harnesses and sessions launch worker processes;
//! `caig` owns direct API calls. A harness run never passes through here, and
//! a direct call never spawns a worker process.
//!
//! Hard rules:
//!
//! - No credential storage. Keys come from the environment or from `caik`,
//!   never from files in this repository.
//! - No model names chosen here. The caller supplies the model id from a
//!   `cai` offer; this crate only carries it into the request.
//! - Structured errors only. Error values carry a fixed kind (and, where
//!   relevant, a status code, a retry delay, or a byte length) — never free
//!   text from a provider.

pub mod anthropic;
mod ask;
pub mod cli;
pub mod error;
pub mod openai_compat;
pub mod provider;
mod speak;
pub mod types;

pub use anthropic::AnthropicProvider;
pub use error::GatewayError;
pub use openai_compat::OpenAiCompatProvider;
pub use provider::{OfflineProvider, Provider};
pub use types::{
    CacheBreakpoint, ContentPart, Message, Request, Response, Role, StreamEvent, Thinking,
    ToolChoice, ToolDef, Usage,
};
