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

async fn run_post_tool_hooks(
    hooks: &HookRegistry,
    tool_name: &str,
    tool_call_id: &str,
    raw_arguments: &str,
    context_policy: ToolContextPolicy,
    result_json: &str,
    parent_tool_call_id: Option<&str>,
) -> Result<String, ChatError> {
    if hooks.is_empty_for(&HookStage::PostTool).await {
        return Ok(result_json.to_string());
    }
    let mut post_ctx =
        HookContext::with_meta(HookStage::PostTool, result_json, "tool_name", tool_name);
    post_ctx
        .metadata
        .insert("context_policy".into(), json!(context_policy.as_str()));
    post_ctx
        .metadata
        .insert("tool_call_id".into(), json!(tool_call_id));
    post_ctx
        .metadata
        .insert("arguments".into(), json!(raw_arguments.trim()));
    if let Some(parent) = parent_tool_call_id {
        post_ctx
            .metadata
            .insert("nested_in_code".into(), json!(true));
        post_ctx
            .metadata
            .insert("parent_tool_call_id".into(), json!(parent));
    }
    let post_ctx = hooks.run(HookStage::PostTool, post_ctx).await?;
    if post_ctx.content != result_json
        && post_ctx.content.contains("notepad_ref")
        && let Some(offload_ref) = serde_json::from_str::<Value>(&post_ctx.content)
            .ok()
            .and_then(|value| {
                value
                    .get("notepad_ref")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| {
                        value
                            .get("notepad_refs")
                            .and_then(Value::as_array)
                            .and_then(|refs| refs.first())
                            .and_then(|reference| reference.get("notepad_ref"))
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    })
            })
    {
        tracing::info!(
            tool = %tool_name,
            source_chars = result_json.chars().count(),
            stub_chars = post_ctx.content.chars().count(),
            entry_id = %offload_ref,
            "tool result offloaded to notepad"
        );
    }
    Ok(post_ctx.content)
}

async fn invoke_registered_tool(
    ctx: &DispatchCtx<'_>,
    tool_name: &str,
    tool_call_id: &str,
    raw_arguments: &str,
    args: Value,
    parent_tool_call_id: Option<&str>,
) -> Result<Result<String, ToolInvokeError>, ChatError> {
    let (tool, policy) = match ctx.registry.resolve_invocation(tool_name).await {
        Ok(pair) => pair,
        Err(err @ ToolInvokeError::UnknownTool { .. }) => return Ok(Err(err)),
        Err(err) => return Err(ChatError::Tool(err)),
    };

    if let Some(guard) = ctx.loop_guard
        && file_locks::is_file_mutating_tool(tool_name)
    {
        let key_hash = super::loop_guard::args_hash(&args);
        let mut g = guard.lock().await;
        if let Some(suppressed) = g.check_suppressed_hashed(tool_name, key_hash) {
            return Ok(Ok(suppressed));
        }
    }

    // Serialize same-file mutations so concurrent edits in one round cannot
    // invalidate each other's anchors.
    let _file_guard = file_locks::acquire_file_lock(tool_name, &args).await;

    let result = match ctx.cancel {
        Some(token) => {
            tokio::select! {
                biased;
                () = token.cancelled() => return Err(ChatError::Cancelled),
                result = invoke_with_policy(&tool, tool_name, args, &policy) => result,
            }
        }
        None => invoke_with_policy(&tool, tool_name, args, &policy).await,
    };

    let value = match result {
        Ok(v) => v,
        Err(err) => return Ok(Err(err)),
    };
    let result_json = serde_json::to_string(&value)?;
    let content = run_post_tool_hooks(
        ctx.hooks,
        tool_name,
        tool_call_id,
        raw_arguments,
        tool.context_policy(),
        &result_json,
        parent_tool_call_id,
    )
    .await?;
    Ok(Ok(content))
}

#[cfg(feature = "code")]
struct DispatchCodeInvoker<'a> {
    ctx: DispatchCtx<'a>,
    parent_tool_call_id: &'a str,
    nested_seq: AtomicU32,
    fatal_error: StdMutex<Option<ChatError>>,
}

#[cfg(feature = "code")]
impl<'a> DispatchCodeInvoker<'a> {
    fn new(ctx: DispatchCtx<'a>, parent_tool_call_id: &'a str) -> Self {
        Self {
            ctx,
            parent_tool_call_id,
            nested_seq: AtomicU32::new(1),
            fatal_error: StdMutex::new(None),
        }
    }

    fn record_fatal(&self, err: ChatError) -> CodeInvokeError {
        let message = err.to_string();
        if let Ok(mut guard) = self.fatal_error.lock()
            && guard.is_none()
        {
            *guard = Some(err);
        }
        CodeInvokeError::Fatal(message)
    }

    fn take_fatal(&self) -> Option<ChatError> {
        self.fatal_error
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
    }
}

#[cfg(feature = "code")]
#[async_trait]
impl CodeToolInvoker for DispatchCodeInvoker<'_> {
    async fn invoke(&self, name: &str, args: Value) -> Result<Value, CodeInvokeError> {
        let seq = self.nested_seq.fetch_add(1, Ordering::Relaxed);
        let nested_id = format!("{}:code:{seq}", self.parent_tool_call_id);
        let raw_args = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());

        crate::telemetry::openinference::tag_tool(self.ctx.request_id, name, &nested_id);
        emit_tool_start(
            &self.ctx,
            name,
            &nested_id,
            &raw_args,
            Some(self.parent_tool_call_id),
        )
        .await;

        let exec_result: Result<String, ChatError> = async {
            let (pre_content, skipped) = run_pre_tool_hooks(
                self.ctx.hooks,
                name,
                &nested_id,
                &raw_args,
                Some(self.parent_tool_call_id),
            )
            .await?;
            if let Some(skip_result) = skipped {
                return Ok(skip_result);
            }

            let parsed_args: Value = {
                let raw = pre_content.trim();
                if raw.is_empty() {
                    Value::Object(Default::default())
                } else {
                    serde_json::from_str(raw).map_err(|e| {
                        ChatError::Tool(ToolInvokeError::handler(
                            format!("PreTool hook produced invalid JSON arguments: {e}"),
                            Some("invalid_hook_args".into()),
                        ))
                    })?
                }
            };

            match invoke_registered_tool(
                &self.ctx,
                name,
                &nested_id,
                &raw_args,
                parsed_args,
                Some(self.parent_tool_call_id),
            )
            .await?
            {
                Ok(content) => Ok(content),
                Err(err) => Err(ChatError::Tool(err)),
            }
        }
        .await;

        emit_tool_end(
            &self.ctx,
            name,
            &nested_id,
            &exec_result,
            Some(self.parent_tool_call_id),
        )
        .await;

        match exec_result {
            Ok(content) => {
                let value: Value = serde_json::from_str(&content)
                    .unwrap_or_else(|_| Value::String(content.clone()));
                if value.get("ok").and_then(Value::as_bool) == Some(false) {
                    let msg = value
                        .get("error")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or(content);
                    return Err(CodeInvokeError::ToolFailed(msg));
                }
                Ok(value)
            }
            Err(err @ (ChatError::Hook(_) | ChatError::Cancelled)) => Err(self.record_fatal(err)),
            Err(ChatError::Tool(err)) => Err(CodeInvokeError::ToolFailed(err.to_string())),
            Err(err) => Err(CodeInvokeError::ToolFailed(err.to_string())),
        }
    }
}

/// Dispatch a single `"function"` tool call through the full pre/post hook pipeline.
///
/// Returns the [`ChatMessage`] with `role="tool"` that should be appended to the
/// conversation history. Called concurrently for all tool calls in a single round
/// via [`futures_util::future::join_all`].
#[instrument(
    skip(tc, ctx),
    fields(tool.name = %tc.function.name, tool.id = %tc.id)
)]
pub(crate) async fn dispatch_one(
    tc: &ToolCall,
    ctx: DispatchCtx<'_>,
) -> Result<ChatMessage, ChatError> {
    let tool_name = tc.function.name.clone();
    crate::telemetry::openinference::tag_tool(ctx.request_id, &tool_name, &tc.id);
    emit_tool_start(&ctx, &tool_name, &tc.id, &tc.function.arguments, None).await;

    let exec_result: Result<String, ChatError> = async {
        let (pre_content, skipped) =
            run_pre_tool_hooks(ctx.hooks, &tool_name, &tc.id, &tc.function.arguments, None).await?;
        if let Some(skip_result) = skipped {
            return Ok(skip_result);
        }

        // If the LLM's argument JSON was truncated (e.g. by token limits), return a
        // soft error as a tool result so the model can retry rather than killing the turn.
        // An empty arguments string is treated as `{}` because some models omit braces for
        // no-parameter tools.
        let args: Value = {
            let raw = pre_content.trim();
            if raw.is_empty() {
                Value::Object(Default::default())
            } else {
                match serde_json::from_str(raw) {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::warn!(
                            tool = %tc.function.name,
                            error = %e,
                            "malformed tool-call JSON — returning error to model"
                        );
                        return Ok(serde_json::to_string(&serde_json::json!({
                            "ok": false,
                            "error": format!("tool call arguments were not valid JSON ({e}). \
                                Please retry with complete, well-formed JSON arguments.")
                        }))?);
                    }
                }
            }
        };

        if tc.function.name == CODE_TOOL_NAME {
            let Some(allowlist) = ctx.code_allowlist.as_deref() else {
                return Ok(serde_json::to_string(&json!({
                    "ok": false,
                    "error": "code is only available after request_tools in tool_mode=code"
                }))?);
            };
            #[cfg(not(feature = "code"))]
            {
                let _ = (allowlist, &ctx.code_limits);
                return Ok(serde_json::to_string(&json!({
                    "ok": false,
                    "error": "tool mode `code` is unavailable in this build; enable SuperGlue feature `code`"
                }))?);
            }
            #[cfg(feature = "code")]
            {
                let source = match source_from_arguments(&args) {
                    Ok(source) => source,
                    Err(err) => {
                        if ctx.cancel.is_some_and(CancellationToken::is_cancelled) {
                            return Err(ChatError::Cancelled);
                        }
                        return Ok(serde_json::to_string(&json!({
                            "ok": false,
                            "error": err.to_string(),
                        }))?);
                    }
                };
                let invoker = DispatchCodeInvoker::new(ctx.clone(), &tc.id);
                let result_json = match execute_code_with_invoker(
                    &source,
                    allowlist,
                    &invoker,
                    ctx.code_limits.clone(),
                    ctx.cancel,
                )
                .await
                {
                    Ok(value) => serde_json::to_string(&value)?,
                    Err(err) => {
                        if let Some(fatal) = invoker.take_fatal() {
                            return Err(fatal);
                        }
                        if ctx.cancel.is_some_and(CancellationToken::is_cancelled) {
                            return Err(ChatError::Cancelled);
                        }
                        serde_json::to_string(&json!({
                            "ok": false,
                            "error": err.to_string(),
                        }))?
                    }
                };
                return run_post_tool_hooks(
                    ctx.hooks,
                    &tc.function.name,
                    &tc.id,
                    &tc.function.arguments,
                    ToolContextPolicy::OffloadWhenLarge,
                    &result_json,
                    None,
                )
                .await;
            }
        }

        match invoke_registered_tool(
            &ctx,
            &tc.function.name,
            &tc.id,
            &tc.function.arguments,
            args,
            None,
        )
        .await?
        {
            Ok(content) => Ok(content),
            Err(ToolInvokeError::UnknownTool { name }) => {
                let available = available_tool_names(ctx.registry).await;
                tracing::warn!(
                    tool = %name,
                    "unknown tool; the model can choose another tool"
                );
                Ok(serde_json::to_string(&json!({
                    "ok": false,
                    "error": format!("unknown tool: {name}. Available tools: {available}"),
                }))?)
            }
            Err(err) => Err(ChatError::Tool(err)),
        }
    }
    .await;

    emit_tool_end(&ctx, &tool_name, &tc.id, &exec_result, None).await;

    let content = truncate_tool_result(exec_result?, ctx.tool_result_max_chars);
    Ok(ChatMessage {
        role: "tool".to_string(),
        content: Some(MessageContent::Text(content)),
        tool_calls: None,
        tool_call_id: Some(tc.id.clone()),
        name: Some(tool_name),
        refusal: None,
        provider_blocks: None,
    })
}
