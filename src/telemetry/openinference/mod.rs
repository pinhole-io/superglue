//! OpenInference attributes on OpenTelemetry spans.
//!
//! OpenTelemetry moves the spans. [OpenInference](https://github.com/Arize-ai/openinference/blob/main/spec/semantic_conventions.md)
//! names what an LLM span means. This module writes those names when the `otlp`
//! feature is on.
//!
//! Payload text follows [`ScrubMode`] from [`super::init_tracing`]. The default
//! is [`ScrubMode::Redact`]. Roles, tool names, model ids, and token counts stay
//! visible. Tool arguments and tool results are always redacted.
//!
//! `data:` URLs are replaced with `[data-uri]` in every mode. Each string
//! attribute is capped at 16_384 characters.

#[cfg(feature = "otlp")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::openai::ChatMessage;
#[cfg(any(test, feature = "otlp"))]
use crate::openai::{ContentPart, MessageContent};
use crate::proto;
use crate::tools::ToolSpec;

use super::scrub::ScrubMode;

mod attribute;

#[cfg(feature = "otlp")]
use attribute::ActiveSpan;
#[cfg(any(test, feature = "otlp"))]
use attribute::push_parts;
pub(crate) use attribute::{
    GuardSpan, fail_current, set_input_text, set_output_text, set_usage, tag_agent, tag_chain,
    tag_llm, tag_tool,
};
#[cfg(test)]
pub(crate) use attribute::{agent_attributes, guardrail_attributes, tool_attributes};
#[cfg(any(test, feature = "otlp"))]
#[cfg(test)]
pub(crate) use attribute::{llm_request_attributes, llm_response_attributes};

/// Required on every OpenInference span.
pub const SPAN_KIND: &str = "openinference.span.kind";

const MAX_CHARS: usize = 16_384;

const MIME_TEXT: &str = "text/plain";

#[cfg(feature = "otlp")]
static TRACING_INIT_WITHOUT_OTLP: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "otlp")]
pub(crate) fn mark_otlp_disabled() {
    TRACING_INIT_WITHOUT_OTLP.store(true, Ordering::Relaxed);
}

#[cfg(feature = "otlp")]
pub(crate) fn mark_otlp_enabled() {
    TRACING_INIT_WITHOUT_OTLP.store(false, Ordering::Relaxed);
}

#[cfg(feature = "otlp")]
pub(crate) fn is_otlp_active() -> bool {
    !TRACING_INIT_WITHOUT_OTLP.load(Ordering::Relaxed) && tracing::dispatcher::has_been_set()
}

#[cfg(not(feature = "otlp"))]
pub(crate) fn is_otlp_active() -> bool {
    false
}

/// OpenInference `openinference.span.kind` values used by this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpanKind {
    Llm,
    Chain,
    Tool,
    Agent,
    Guardrail,
}

impl SpanKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Llm => "LLM",
            Self::Chain => "CHAIN",
            Self::Tool => "TOOL",
            Self::Agent => "AGENT",
            Self::Guardrail => "GUARDRAIL",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AttrValue {
    Str(String),
    Int(i64),
    Float(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Attr {
    pub key: String,
    pub value: AttrValue,
}

/// Sampling fields copied onto `llm.invocation_parameters`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct InvocationParams<'a> {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_completion_tokens: Option<u32>,
    pub reasoning_effort: Option<&'a str>,
    pub seed: Option<i64>,
}

/// One model call to record as an `LLM` span.
pub(crate) struct LlmStart<'a> {
    pub session_id: &'a str,
    pub model_name: &'a str,
    pub provider: &'a str,
    pub messages: &'a [ChatMessage],
    pub tools: Option<&'a [ToolSpec]>,
    pub params: &'a InvocationParams<'a>,
}

/// Fields known after the provider returns.
#[cfg(any(test, feature = "otlp"))]
pub(crate) struct LlmFinish<'a> {
    pub model_name: &'a str,
    pub provider: &'a str,
    pub finish_reason: Option<&'a str>,
    pub usage: Option<&'a proto::Usage>,
    pub output: &'a ChatMessage,
}

static PAYLOAD_SCRUB: AtomicU8 = AtomicU8::new(0);

pub(crate) fn set_payload_scrub(mode: ScrubMode) {
    let code = match mode {
        ScrubMode::Redact => 0,
        ScrubMode::Hash => 1,
        ScrubMode::Allow => 2,
    };
    PAYLOAD_SCRUB.store(code, Ordering::Relaxed);
}

fn payload_mode() -> ScrubMode {
    match PAYLOAD_SCRUB.load(Ordering::Relaxed) {
        1 => ScrubMode::Hash,
        2 => ScrubMode::Allow,
        _ => ScrubMode::Redact,
    }
}

fn str_attr(key: impl Into<String>, value: impl Into<String>) -> Attr {
    Attr {
        key: key.into(),
        value: AttrValue::Str(value.into()),
    }
}

fn int_attr(key: impl Into<String>, value: i64) -> Attr {
    Attr {
        key: key.into(),
        value: AttrValue::Int(value),
    }
}

fn float_attr(key: impl Into<String>, value: f64) -> Attr {
    Attr {
        key: key.into(),
        value: AttrValue::Float(value),
    }
}

fn truncate(value: &str) -> String {
    match value.char_indices().nth(MAX_CHARS) {
        None => value.to_string(),
        Some((idx, _)) => {
            let mut out = String::with_capacity(idx + '…'.len_utf8());
            out.push_str(&value[..idx]);
            out.push('…');
            out
        }
    }
}

fn hash_text(value: &str) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    format!("[HASH:{:08x}]", hasher.finish() as u32)
}

fn sensitive(value: &str, mode: ScrubMode) -> String {
    match mode {
        ScrubMode::Redact => "[REDACTED]".to_string(),
        ScrubMode::Hash => hash_text(value),
        ScrubMode::Allow => truncate(value),
    }
}

#[cfg(any(test, feature = "otlp"))]
fn scrub_image_url(url: &str, mode: ScrubMode) -> String {
    if url.starts_with("data:") {
        return "[data-uri]".to_string();
    }
    sensitive(url, mode)
}

#[cfg(any(test, feature = "otlp"))]
pub(crate) fn invocation_json(params: &InvocationParams<'_>) -> String {
    let mut map = serde_json::Map::new();
    if let Some(value) = params.temperature {
        map.insert("temperature".into(), serde_json::json!(value));
    }
    if let Some(value) = params.top_p {
        map.insert("top_p".into(), serde_json::json!(value));
    }
    if let Some(value) = params.max_completion_tokens {
        map.insert("max_tokens".into(), serde_json::json!(value));
    }
    if let Some(value) = params.reasoning_effort {
        map.insert("reasoning_effort".into(), serde_json::json!(value));
    }
    if let Some(value) = params.seed {
        map.insert("seed".into(), serde_json::json!(value));
    }
    serde_json::Value::Object(map).to_string()
}

fn push_session(attrs: &mut Vec<Attr>, session_id: &str) {
    if !session_id.is_empty() {
        attrs.push(str_attr("session.id", session_id));
    }
}

fn push_usage(attrs: &mut Vec<Attr>, usage: &proto::Usage) {
    attrs.push(int_attr(
        "llm.token_count.prompt",
        i64::from(usage.prompt_tokens),
    ));
    attrs.push(int_attr(
        "llm.token_count.completion",
        i64::from(usage.completion_tokens),
    ));
    attrs.push(int_attr(
        "llm.token_count.total",
        i64::from(usage.total_tokens),
    ));
    if let Some(cached) = usage.cached_tokens {
        attrs.push(int_attr(
            "llm.token_count.prompt_details.cache_read",
            i64::from(cached),
        ));
    }
    if let Some(reasoning) = usage.reasoning_tokens {
        attrs.push(int_attr(
            "llm.token_count.completion_details.reasoning",
            i64::from(reasoning),
        ));
    }
    if let Some(cost) = usage.cost_usd {
        attrs.push(float_attr("llm.cost.total", cost));
    }
}

#[cfg(any(test, feature = "otlp"))]
fn push_message(
    attrs: &mut Vec<Attr>,
    prefix: &str,
    index: usize,
    msg: &ChatMessage,
    mode: ScrubMode,
) {
    let base = format!("{prefix}.{index}.message");
    attrs.push(str_attr(format!("{base}.role"), msg.role.clone()));
    if let Some(name) = &msg.name {
        attrs.push(str_attr(format!("{base}.name"), name.clone()));
    }
    if let Some(id) = &msg.tool_call_id {
        attrs.push(str_attr(format!("{base}.tool_call_id"), id.clone()));
    }
    let content_mode = if msg.role == "tool" {
        ScrubMode::Redact
    } else {
        mode
    };
    match msg.content.as_ref() {
        Some(MessageContent::Text(text)) => {
            attrs.push(str_attr(
                format!("{base}.content"),
                sensitive(text, content_mode),
            ));
        }
        Some(MessageContent::Parts(parts)) => push_parts(attrs, &base, parts, content_mode),
        None => {
            if let Some(refusal) = &msg.refusal {
                attrs.push(str_attr(
                    format!("{base}.content"),
                    sensitive(refusal, content_mode),
                ));
            }
        }
    }
    if let Some(calls) = &msg.tool_calls {
        for (call_index, call) in calls.iter().enumerate() {
            let call_base = format!("{base}.tool_calls.{call_index}.tool_call");
            if !call.id.is_empty() {
                attrs.push(str_attr(format!("{call_base}.id"), call.id.clone()));
            }
            attrs.push(str_attr(
                format!("{call_base}.function.name"),
                call.function.name.clone(),
            ));
            attrs.push(str_attr(
                format!("{call_base}.function.arguments"),
                "[REDACTED]",
            ));
        }
    }
}

/// Child `ChatCompletion` span for one model call.
///
/// The span starts when [`LlmSpan::begin_chat`] runs and ends when this value
/// drops. Call `finish` after a response, or [`LlmSpan::fail`] on an error.
/// A drop without either call marks the span as an error when `otlp` is on.
pub(crate) struct LlmSpan {
    #[cfg(feature = "otlp")]
    inner: Option<ActiveSpan>,
}

#[cfg(test)]
mod tests;
