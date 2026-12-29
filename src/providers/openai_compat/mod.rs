//! OpenAI-compatible chat API (OpenAI, Groq, xAI, OpenRouter, RunInfra, Vercel, Amazon Bedrock).

use std::collections::HashMap;

use secrecy::ExposeSecret;
use serde::Deserialize;
use serde::Serialize;
use serde_json::{Value, json};

use crate::chat::reasoning::{normalize_reasoning_effort_str, supports_chat_sampling_params};
use crate::http::join_base_url;
use crate::openai::{
    ChatCompletionResponse, ChatTool, MessageContent, OpenAiWireMessage, ReasoningTrace,
    ResponseFormat, StopSequence, StreamOptions, ToolCall, ToolChoice, openai_wire_messages_ref,
    provider_blocks_from_chat_json, reasoning_items_from_output,
};

use super::adapter::{
    LlmProvider, NormalizedCompletion, NormalizedResponse, ProviderParseError, ProviderRequest,
    ProviderRequestBytes, ProviderRequestContext, ProviderResponsesBody,
    ProviderResponsesBytesContext, ProviderResponsesContext, encode_request_bytes,
    encode_request_value,
};
use super::anthropic::{CacheControlRef, EPHEMERAL_CACHE_CONTROL, has_cached_blocks};
use super::credentials::api_key_id;
use super::model_ref::wire_model_id;
use super::provider_id::ProviderId;
use super::rate_limit::RateLimitKey;

mod meta;
mod open_ai_compat_provider;
mod types;

type ChatExtraPrep = (
    Option<String>,
    Option<StreamOptions>,
    HashMap<String, Value>,
    Option<u32>,
    bool,
);

#[derive(Debug, Clone, Copy)]
pub struct OpenAiCompatProvider {
    provider: ProviderId,
}

#[cfg(test)]
mod tests;
