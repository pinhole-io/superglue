use super::*;

pub(crate) type StdResult<T, E> = std::result::Result<T, E>;

// ---------------------------------------------------------------------------
// JSON threadsafe callbacks (args object in, result object out; sync or async on JS side)
// ---------------------------------------------------------------------------

/// JS returns `Promise<serde_json::Value>` so napi awaits the Promise. Using `Value` alone
/// would coerce a returned Promise object to JSON without awaiting, and later rejections/throws
/// become unhandled (see napi-rs ThreadsafeFunction + `serde_json::Value::from_napi_value`).
///
/// `Weak = true`: threadsafe functions do not keep the Node event loop running after the script
/// finishes (same issue as std `ThreadsafeFunction` default otherwise — tools/hooks would require Ctrl+C).
pub(crate) type JsonCallback =
    ThreadsafeFunction<Value, Promise<Value>, Value, Status, true, true, 0>;

/// Process event callback: receives a JSON event object.
pub(crate) type StatusCallback = ThreadsafeFunction<Value, (), Value, Status, true, true, 0>;

pub(crate) fn process_event_to_value(event: &ProcessEvent) -> Value {
    let usage = event
        .usage
        .as_ref()
        .map(superglue::usage_to_json)
        .unwrap_or(Value::Null);
    json!({
        "kind": event.kind.as_str(),
        "request_id": event.request_id,
        "round": event.round,
        "model": event.model,
        "tool_call_count": event.tool_call_count,
        "usage": usage,
        "estimated_cost_usd": event.estimated_cost_usd,
        "error_type": event.error_type,
        "metadata": event.metadata,
        "timestamp_ms": event.timestamp_ms,
    })
}

pub(crate) struct JsStatusSubscriber {
    pub(crate) callback: StatusCallback,
}

#[async_trait]
impl StatusSubscriber for JsStatusSubscriber {
    async fn on_event(&self, event: ProcessEvent) {
        let v = process_event_to_value(&event);
        self.callback
            .call(Ok(v), ThreadsafeFunctionCallMode::NonBlocking);
    }
}

impl Default for StatusEmitterJs {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn finalize_call_options(
    base: &ChatOptions,
    request_id: Option<String>,
    reasoning_effort: Option<String>,
) -> ChatOptions {
    let mut options = base.clone();
    options.request_id = request_id;
    if let Some(re) = reasoning_effort {
        options.reasoning_effort = Some(re);
    }
    options
}

/// JS guardrail callbacks `(stageStr, content)` → allow string or structured result.
pub(crate) type GuardrailCallback =
    ThreadsafeFunction<(String, String), Value, (String, String), Status, true, true, 0>;

pub(crate) struct JsDictTool {
    pub(crate) spec: ToolSpec,
    pub(crate) callback: JsonCallback,
}

#[async_trait]
impl Tool for JsDictTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    async fn call(&self, arguments: Value) -> StdResult<Value, ToolInvokeError> {
        match self.callback.call_async(Ok(arguments)).await {
            Ok(promise) => promise
                .await
                .map_err(|e| ToolInvokeError::handler(e.to_string(), None)),
            Err(e) => Err(ToolInvokeError::handler(e.to_string(), None)),
        }
    }
}

pub(crate) struct JsHook {
    pub(crate) callback: JsonCallback,
    pub(crate) name: String,
}

#[async_trait]
impl HookHandler for JsHook {
    async fn execute(&self, ctx: HookContext) -> StdResult<HookContext, HookError> {
        let stage_str = match ctx.stage {
            HookStage::PreCompletion => "pre_completion",
            HookStage::PostCompletion => "post_completion",
            HookStage::PreTool => "pre_tool",
            HookStage::PostTool => "post_tool",
            HookStage::OnRetry => "on_retry",
            HookStage::PreBatchItem => "pre_batch_item",
            HookStage::PostBatchItem => "post_batch_item",
        };
        let meta = match serde_json::to_value(&ctx.metadata) {
            Ok(v) => v,
            Err(e) => return Err(HookError::new(&self.name, e.to_string())),
        };
        let ctx_obj = json!({
            "stage": stage_str,
            "content": ctx.content,
            "metadata": meta,
        });
        let result = match self.callback.call_async(Ok(ctx_obj)).await {
            Ok(promise) => match promise.await {
                Ok(v) => v,
                Err(e) => return Err(HookError::new(&self.name, e.to_string())),
            },
            Err(e) => return Err(HookError::new(&self.name, e.to_string())),
        };

        let new_content: Option<String> = if result.is_null() {
            None
        } else if let Some(s) = result.as_str() {
            Some(s.to_string())
        } else if let Some(obj) = result.as_object() {
            obj.get("content")
                .and_then(|v| v.as_str())
                .map(String::from)
        } else {
            None
        };

        let content = new_content.unwrap_or(ctx.content);
        Ok(HookContext {
            stage: ctx.stage,
            content,
            metadata: ctx.metadata,
        })
    }
}

pub(crate) enum JsGuardrailStageFilter {
    Input,
    Output,
}

pub(crate) struct JsGuardrail {
    pub(crate) callback: Arc<GuardrailCallback>,
    pub(crate) stage_filter: JsGuardrailStageFilter,
    pub(crate) name: String,
}

#[async_trait]
impl GuardrailHandler for JsGuardrail {
    async fn check(&self, stage: GuardrailStage, content: &str) -> GuardrailOutcome {
        let applies = matches!(
            (&self.stage_filter, &stage),
            (JsGuardrailStageFilter::Input, GuardrailStage::Input)
                | (JsGuardrailStageFilter::Output, GuardrailStage::Output)
        );
        if !applies {
            return GuardrailOutcome::Allow(content.to_string());
        }

        let stage_str = match stage {
            GuardrailStage::Input => "input",
            GuardrailStage::Output => "output",
        };
        let content_owned = content.to_string();
        let name = self.name.clone();

        match self
            .callback
            .call_async(Ok((stage_str.to_string(), content_owned.clone())))
            .await
        {
            Ok(v) => {
                if v.is_null() {
                    GuardrailOutcome::Allow(content_owned)
                } else if let Some(s) = v.as_str() {
                    GuardrailOutcome::Allow(s.to_string())
                } else {
                    GuardrailOutcome::Allow(content_owned)
                }
            }
            Err(e) => GuardrailOutcome::Block(format!("{name}: {e}")),
        }
    }
}

pub(crate) fn tool_error_to_napi(e: ToolInvokeError) -> Error {
    Error::from_reason(e.to_string())
}

pub(crate) fn chat_messages_from_value(messages: Value) -> Result<Vec<ChatMessage>> {
    serde_json::from_value(messages).map_err(|e| {
        Error::from_reason(format!(
            "messages must be JSON-serializable OpenAI-style message objects: {e}"
        ))
    })
}

pub(crate) fn completion_outcome_to_js(outcome: CompletionOutcome) -> Result<CompletionOutcomeJs> {
    let usage = outcome.usage.as_ref().map(superglue::usage_to_json);
    let messages =
        serde_json::to_value(&outcome.messages).map_err(|e| Error::from_reason(e.to_string()))?;
    Ok(CompletionOutcomeJs {
        content: outcome.content,
        rounds: outcome.rounds,
        usage,
        request_id: outcome.request_id,
        model_used: outcome.model_used,
        messages,
    })
}

pub(crate) fn effective_http(
    base: &Arc<HttpClient>,
    timeout_secs: Option<i64>,
    connect_timeout_secs: Option<i64>,
) -> Result<Arc<HttpClient>> {
    if timeout_secs.is_none() && connect_timeout_secs.is_none() {
        return Ok(Arc::clone(base));
    }
    let t = timeout_secs
        .map(|s| Duration::from_secs(s.max(0) as u64))
        .unwrap_or(base.config.timeout);
    let ct = connect_timeout_secs
        .map(|s| Duration::from_secs(s.max(0) as u64))
        .unwrap_or(base.config.connect_timeout);
    base.clone_with_timeouts(t, ct)
        .map(Arc::new)
        .map_err(|e| Error::from_reason(e.to_string()))
}

pub(crate) fn stream_outcome_to_js(o: StreamOutcome) -> StreamOutcomeJs {
    let usage = o.usage.as_ref().map(superglue::usage_to_json);
    StreamOutcomeJs {
        content: o.content,
        finish_reason: o.finish_reason,
        usage,
        request_id: o.request_id,
    }
}

pub(crate) struct ClientState {
    pub(crate) options: ChatOptions,
    pub(crate) registry: Arc<ToolRegistry>,
    pub(crate) hooks: Arc<HookRegistry>,
    pub(crate) guardrails: Arc<GuardrailRegistry>,
    pub(crate) http: Arc<HttpClient>,
    pub(crate) max_upload_bytes: usize,
    pub(crate) mcp_sessions: Mutex<Vec<Arc<McpSession>>>,
}

pub(crate) fn file_purpose_from_str(s: &str) -> StdResult<FilePurpose, Error> {
    match s {
        "assistants" => Ok(FilePurpose::Assistants),
        "user_data" => Ok(FilePurpose::UserData),
        "batch" => Ok(FilePurpose::Batch),
        other => Err(Error::from_reason(format!("unknown file purpose: {other}"))),
    }
}

pub(crate) fn provider_credentials_from_map(
    api_keys: &HashMap<String, String>,
) -> superglue::providers::ProviderCredentials {
    let mut creds = superglue::providers::ProviderCredentials::from_env();
    for (name, key) in api_keys {
        if let Some(pid) = provider_id_from_str(name) {
            creds.insert_key(pid, key);
        }
    }
    creds
}

pub(crate) fn provider_qps_from_map(map: &HashMap<String, u32>) -> HashMap<ProviderId, u32> {
    let mut out = HashMap::new();
    for (name, qps) in map {
        if let Some(pid) = provider_id_from_str(name) {
            out.insert(pid, *qps);
        }
    }
    out
}
