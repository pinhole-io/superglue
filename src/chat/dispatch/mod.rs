//! Run one tool call and shape its result.

use super::SharedToolLoopGuard;
use super::file_locks;
use std::collections::HashSet;
use std::sync::Arc;
#[cfg(feature = "code")]
use std::sync::{
    Mutex as StdMutex,
    atomic::{AtomicU32, Ordering},
};

#[cfg(feature = "code")]
use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::time::{Duration, sleep};
use tracing::instrument;

use crate::cancel::CancellationToken;
use crate::events::{ProcessEvent, ProcessEventKind, StatusEmitter, emit_safe};
use crate::hooks::{HookContext, HookRegistry, HookStage};
use crate::openai::{ChatMessage, MessageContent, ToolCall};
use crate::tools::{
    CODE_TOOL_NAME, CodeLimits, OnToolError, ToolContextPolicy, ToolInvokeError, ToolRegistry,
    ToolRetryPolicy,
};
#[cfg(feature = "code")]
use crate::tools::{
    CodeInvokeError, CodeToolInvoker, execute_code_with_invoker, source_from_arguments,
};

use super::error::*;

mod dispatch_invoker;

pub(crate) use dispatch_invoker::dispatch_one;

/// Invoke a tool, retrying on [`ToolInvokeError::HandlerFailed`] according to `policy`.
pub(crate) async fn invoke_with_policy(
    tool: &std::sync::Arc<dyn crate::tools::Tool>,
    name: &str,
    arguments: Value,
    policy: &ToolRetryPolicy,
) -> Result<Value, ToolInvokeError> {
    let result = tool.call(arguments.clone()).await;

    match result {
        Ok(v) => {
            metrics::counter!(crate::telemetry::metrics::TOOL_CALLS_TOTAL, "tool_name" => name.to_string()).increment(1);
            Ok(v)
        }
        Err(err) => match &err {
            ToolInvokeError::HandlerFailed { message, .. } => {
                metrics::counter!(crate::telemetry::metrics::TOOL_CALLS_ERRORS, "tool_name" => name.to_string(), "error_kind" => "handler_failed").increment(1);
                match &policy.on_error {
                    OnToolError::FailFast => Err(err),
                    OnToolError::Skip => {
                        tracing::warn!(tool = name, error = %message, "tool failed (skip policy)");
                        Ok(json!({
                            "ok": false,
                            "error": message,
                        }))
                    }
                    OnToolError::Retry {
                        max,
                        initial_delay_ms,
                    } => {
                        let mut delay = *initial_delay_ms;
                        for attempt in 1..=*max {
                            tracing::warn!(
                                tool = name,
                                attempt,
                                max,
                                delay_ms = delay,
                                "tool failed, retrying"
                            );
                            sleep(Duration::from_millis(delay)).await;
                            delay = delay.saturating_mul(2);

                            match tool.call(arguments.clone()).await {
                                Ok(v) => {
                                    metrics::counter!(crate::telemetry::metrics::TOOL_CALLS_TOTAL, "tool_name" => name.to_string()).increment(1);
                                    return Ok(v);
                                }
                                Err(ToolInvokeError::HandlerFailed { .. }) if attempt < *max => {
                                    continue;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        Err(err)
                    }
                }
            }
            _ => {
                metrics::counter!(crate::telemetry::metrics::TOOL_CALLS_ERRORS, "tool_name" => name.to_string(), "error_kind" => "other").increment(1);
                Err(err)
            }
        },
    }
}

pub(crate) fn truncate_bytes(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &value[..end])
}

/// Bound a process-event field so a large tool payload stays out of the log.
fn metadata_preview(text: &str) -> String {
    const MAX_CHARS: usize = 500;
    let mut chars = text.chars();
    let preview: String = chars.by_ref().take(MAX_CHARS).collect();
    if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    }
}

/// Truncate tool-result text before it is appended to chat history.
pub(crate) fn truncate_tool_result(content: String, max_chars: usize) -> String {
    if max_chars == 0 || content.len() <= max_chars {
        return content;
    }
    format!("{}…\n[truncated]", truncate_bytes(&content, max_chars))
}

/// Shared environment for [`dispatch_one`] and early-stream tool dispatch.
#[derive(Clone)]
pub(crate) struct DispatchCtx<'a> {
    pub hooks: &'a HookRegistry,
    pub registry: &'a ToolRegistry,
    pub status_emitter: Option<&'a Arc<StatusEmitter>>,
    pub request_id: &'a str,
    pub round: u32,
    pub model: &'a str,
    pub emit_start: bool,
    pub tool_result_max_chars: usize,
    pub loop_guard: Option<&'a SharedToolLoopGuard>,
    pub cancel: Option<&'a CancellationToken>,
    pub code_allowlist: Option<Arc<HashSet<String>>>,
    pub code_limits: CodeLimits,
}

/// Names the model may call. The list is sorted and capped so a bad call stays small.
pub(crate) async fn available_tool_names(registry: &ToolRegistry) -> String {
    const MAX_NAMES: usize = 32;
    let specs = registry.list_specs().await;
    let mut names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    if names.is_empty() {
        return "(none)".to_string();
    }
    if names.len() <= MAX_NAMES {
        return names.join(", ");
    }
    format!("{}, …", names[..MAX_NAMES].join(", "))
}

pub(crate) fn chat_error_class(error: &ChatError) -> &'static str {
    match error.root_cause() {
        ChatError::Http(_) => "http",
        ChatError::Serde(_) => "serialization",
        ChatError::Tool(_) => "tool",
        ChatError::Hook(_) => "hook",
        ChatError::Guardrail(_) => "guardrail",
        ChatError::NoChoice => "no_choice",
        ChatError::EmptyResponse => "empty_response",
        ChatError::MaxToolRounds(_) => "max_tool_rounds",
        ChatError::Cancelled => "cancelled",
        ChatError::Credentials(_) => "credentials",
        ChatError::UnsupportedProvider(_) => "unsupported_provider",
        ChatError::UnsupportedModelCapability(_) => "unsupported_model_capability",
        ChatError::Api(_) => "api",
        ChatError::Object(_) => "object",
        ChatError::PartialTurn { .. } => "partial_turn",
    }
}

async fn emit_tool_start(
    ctx: &DispatchCtx<'_>,
    tool_name: &str,
    tool_call_id: &str,
    raw_arguments: &str,
    parent_tool_call_id: Option<&str>,
) {
    if ctx.emit_start
        && let Some(emitter) = ctx.status_emitter
    {
        let mut ev = ProcessEvent::new(ProcessEventKind::ToolCallStart, ctx.request_id, ctx.model);
        ev.round = ctx.round;
        ev.metadata
            .insert("tool_name".to_string(), tool_name.to_string());
        ev.metadata
            .insert("tool_call_id".to_string(), tool_call_id.to_string());
        ev.metadata.insert(
            "arguments".to_string(),
            metadata_preview(raw_arguments.trim()),
        );
        if let Some(parent) = parent_tool_call_id {
            ev.metadata
                .insert("nested_in_code".to_string(), "true".to_string());
            ev.metadata
                .insert("parent_tool_call_id".to_string(), parent.to_string());
        }
        emit_safe(Some(emitter), ev).await;
    }
}

async fn emit_tool_end(
    ctx: &DispatchCtx<'_>,
    tool_name: &str,
    tool_call_id: &str,
    exec_result: &Result<String, ChatError>,
    parent_tool_call_id: Option<&str>,
) {
    if let Some(emitter) = ctx.status_emitter {
        let mut ev = ProcessEvent::new(ProcessEventKind::ToolCallEnd, ctx.request_id, ctx.model);
        ev.round = ctx.round;
        ev.metadata
            .insert("tool_name".to_string(), tool_name.to_string());
        ev.metadata
            .insert("tool_call_id".to_string(), tool_call_id.to_string());
        if let Some(parent) = parent_tool_call_id {
            ev.metadata
                .insert("nested_in_code".to_string(), "true".to_string());
            ev.metadata
                .insert("parent_tool_call_id".to_string(), parent.to_string());
        }
        match exec_result {
            Ok(content) => {
                ev.metadata.insert("outcome".to_string(), "ok".to_string());
                ev.metadata
                    .insert("result".to_string(), metadata_preview(content));
            }
            Err(err) => {
                ev.error_type = Some(chat_error_class(err).to_string());
                ev.metadata
                    .insert("outcome".to_string(), "error".to_string());
            }
        }
        emit_safe(Some(emitter), ev).await;
    }

    if let Err(err) = exec_result {
        crate::telemetry::openinference::fail_current(chat_error_class(err));
    }
}

async fn run_pre_tool_hooks(
    hooks: &HookRegistry,
    tool_name: &str,
    tool_call_id: &str,
    raw_arguments: &str,
    parent_tool_call_id: Option<&str>,
) -> Result<(String, Option<String>), ChatError> {
    if hooks.is_empty_for(&HookStage::PreTool).await {
        return Ok((raw_arguments.trim().to_string(), None));
    }
    let mut pre_ctx = HookContext::with_meta(
        HookStage::PreTool,
        raw_arguments.trim(),
        "tool_name",
        tool_name,
    );
    pre_ctx
        .metadata
        .insert("tool_call_id".into(), json!(tool_call_id));
    if let Some(parent) = parent_tool_call_id {
        pre_ctx
            .metadata
            .insert("nested_in_code".into(), json!(true));
        pre_ctx
            .metadata
            .insert("parent_tool_call_id".into(), json!(parent));
    }
    let pre_ctx = hooks.run(HookStage::PreTool, pre_ctx).await?;
    if pre_ctx.metadata.get("tool_skip").and_then(|v| v.as_bool()) == Some(true) {
        let skip_result = pre_ctx
            .metadata
            .get("tool_skip_result")
            .and_then(|v| v.as_str())
            .unwrap_or("{\"ok\":false,\"error\":\"tool call blocked by hook\"}");
        return Ok((pre_ctx.content, Some(skip_result.to_string())));
    }
    Ok((pre_ctx.content, None))
}

#[cfg(feature = "code")]
struct DispatchCodeInvoker<'a> {
    ctx: DispatchCtx<'a>,
    parent_tool_call_id: &'a str,
    nested_seq: AtomicU32,
    fatal_error: StdMutex<Option<ChatError>>,
}
