//! Stream one completion that does not call tools.

use std::borrow::Cow;
use std::ops::ControlFlow;
use std::sync::Arc;

use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use serde::Deserialize;
use serde_json::value::RawValue;
use std::collections::BTreeMap;
use std::pin::Pin;
use tracing::instrument;

use std::time::Instant;

use crate::events::{ProcessEvent, ProcessEventKind, StatusEmitter, emit_safe};
use crate::guardrails::{GuardrailError, GuardrailOutcome, GuardrailRegistry, GuardrailStage};
use crate::hooks::{HookContext, HookRegistry, HookStage};
use crate::http::{
    Error as HttpError, HttpClient,
    sse::{HeartbeatAction, HeartbeatWatch, SseCallbackError, SseParser},
};
use crate::openai::{ChatCompletionChunk, ChatMessage, MessageContent, ToolCall};
use crate::proto;

use super::dispatch::*;
use super::error::*;
use super::options::*;
use super::provider::*;

mod complete;
mod fast;
mod opt;
mod types;

pub(crate) use complete::push_early_stream_tool;
pub use complete::stream_complete;
pub use fast::parse_fast_chat_delta;
pub(crate) use fast::try_parse_fast_chat_chunk;
pub(crate) use opt::{emit_reasoning_delta, heartbeat_stall};
pub(crate) use types::{FastChatChunk, FastChatChunkResult, FastChunkChoice};

// ---------------------------------------------------------------------------
// Streaming chat completion (SSE / stream: true)
// ---------------------------------------------------------------------------

/// Outcome of a streaming completion (no tool-call loop).
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    /// Full accumulated assistant content.
    pub content: String,
    /// `finish_reason` from the final chunk.
    pub finish_reason: Option<String>,
    /// Usage reported by the final chunk (only when `stream_options.include_usage = true`).
    pub usage: Option<proto::Usage>,
    /// Correlation ID for this request (UUID v4 auto-generated if not supplied by caller).
    pub request_id: String,
}

#[derive(Default)]
pub(crate) enum FastChoices<'a> {
    #[default]
    Empty,
    One(FastChunkChoice<'a>),
    Multiple,
}

#[cfg(test)]
mod fast_chunk_tests;
