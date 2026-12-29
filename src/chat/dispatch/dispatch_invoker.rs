use super::*;

pub(super) async fn run_post_tool_hooks(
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

pub(super) async fn invoke_registered_tool(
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
        let key_hash = super::super::loop_guard::args_hash(&args);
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
impl<'a> DispatchCodeInvoker<'a> {
    pub(super) fn new(ctx: DispatchCtx<'a>, parent_tool_call_id: &'a str) -> Self {
        Self {
            ctx,
            parent_tool_call_id,
            nested_seq: AtomicU32::new(1),
            fatal_error: StdMutex::new(None),
        }
    }

    pub(super) fn record_fatal(&self, err: ChatError) -> CodeInvokeError {
        let message = err.to_string();
        if let Ok(mut guard) = self.fatal_error.lock()
            && guard.is_none()
        {
            *guard = Some(err);
        }
        CodeInvokeError::Fatal(message)
    }

    pub(super) fn take_fatal(&self) -> Option<ChatError> {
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
