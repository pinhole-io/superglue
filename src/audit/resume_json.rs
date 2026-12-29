use super::chat_proto::chat_message_from_proto;
use super::*;

/// Rehydrate a [`ResumeContext`] from a stored [`proto::RunRecord`].
///
/// Caller must supply credentials separately (records never store secrets).
pub fn resume_context_from_record(
    record: &proto::RunRecord,
    mut options: ChatOptions,
) -> Result<ResumeContext, ResumeError> {
    let raw = record
        .options_json
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or(ResumeError::MissingOptions)?;
    let stored: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| ResumeError::InvalidOptions(e.to_string()))?;
    if let Some(model) = stored.get("model").and_then(|v| v.as_str()) {
        options.model = model.to_string();
    }
    if let Some(n) = stored.get("max_tool_rounds").and_then(|v| v.as_u64()) {
        options.max_tool_rounds = n as u32;
    }
    if let Some(sp) = stored.get("system_prompt").and_then(|v| v.as_str()) {
        options.system_prompt = Some(sp.to_string());
    }
    if let Some(re) = stored.get("reasoning_effort").and_then(|v| v.as_str()) {
        options.reasoning_effort = Some(re.to_string());
    }
    if let Some(extra) = stored.get("extra_json")
        && extra.is_object()
    {
        options.extra_json = Some(extra.clone());
    }
    if let Some(model) = &record.model_used
        && !model.is_empty()
    {
        options.model = model.clone();
    }

    Ok(ResumeContext {
        messages: record
            .messages
            .iter()
            .cloned()
            .map(chat_message_from_proto)
            .collect(),
        previous_response_id: record.previous_response_id.clone(),
        options,
    })
}

/// Serialize options (without secrets) for storage in audit records.
#[must_use]
pub fn options_snapshot(options: &ChatOptions) -> String {
    let mut snapshot = serde_json::json!({
        "model": options.model,
        "max_tool_rounds": options.max_tool_rounds,
        "system_prompt": options.system_prompt,
        "reasoning_effort": options.reasoning_effort,
        "reasoning_summary": options.reasoning_summary,
    });
    if let Some(extra) = &options.extra_json {
        snapshot["extra_json"] = extra.clone();
    }
    snapshot.to_string()
}

/// Export a run record as JSON for durable replay files.
pub fn export_record_json(record: &proto::RunRecord) -> String {
    format!(
        r#"{{"request_id":{},"options_json":{},"model_used":{},"previous_response_id":{},"started_at_ms":{},"finished_at_ms":{}}}"#,
        serde_json::to_string(&record.request_id).unwrap_or_default(),
        record
            .options_json
            .as_ref()
            .map(|s| serde_json::to_string(s).unwrap_or_default())
            .unwrap_or_else(|| "null".to_string()),
        record
            .model_used
            .as_ref()
            .map(|s| serde_json::to_string(s).unwrap_or_default())
            .unwrap_or_else(|| "null".to_string()),
        record
            .previous_response_id
            .as_ref()
            .map(|s| serde_json::to_string(s).unwrap_or_default())
            .unwrap_or_else(|| "null".to_string()),
        record.started_at_ms,
        record.finished_at_ms,
    )
}

/// Import a run record from JSON (metadata-only replay helper).
pub fn import_record_json(s: &str) -> Result<proto::RunRecord, serde_json::Error> {
    let v: serde_json::Value = serde_json::from_str(s)?;
    Ok(proto::RunRecord {
        request_id: v
            .get("request_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        messages: vec![],
        hook_events: vec![],
        outcome: None,
        started_at_ms: v.get("started_at_ms").and_then(|x| x.as_i64()).unwrap_or(0),
        finished_at_ms: v
            .get("finished_at_ms")
            .and_then(|x| x.as_i64())
            .unwrap_or(0),
        process_events: vec![],
        options_json: v
            .get("options_json")
            .and_then(|x| x.as_str())
            .map(str::to_string),
        model_used: v
            .get("model_used")
            .and_then(|x| x.as_str())
            .map(str::to_string),
        previous_response_id: v
            .get("previous_response_id")
            .and_then(|x| x.as_str())
            .map(str::to_string),
    })
}

/// Continue a Responses run from a stored record (uses last user message when present).
pub async fn resume_response(
    http: &HttpClient,
    registry: &crate::tools::ToolRegistry,
    hooks: &crate::hooks::HookRegistry,
    guardrails: &crate::guardrails::GuardrailRegistry,
    record: &proto::RunRecord,
    options: ChatOptions,
) -> Result<responses::ResponseOutcome, responses::ResponseError> {
    let ctx = resume_context_from_record(record, options)
        .map_err(|e| responses::ResponseError::Chat(crate::chat::ChatError::Api(format!("{e}"))))?;
    let mut opts = ctx.options;
    if let Some(id) = ctx.previous_response_id {
        let mut extra = match opts.extra_json.clone() {
            Some(serde_json::Value::Object(map)) => serde_json::Value::Object(map),
            _ => json!({}),
        };
        if let serde_json::Value::Object(ref mut map) = extra {
            map.insert("previous_response_id".into(), json!(id));
        }
        opts.extra_json = Some(extra);
    }
    if !ctx.messages.is_empty()
        && ctx
            .messages
            .iter()
            .any(|m| m.role == "assistant" || m.role == "tool")
    {
        return responses::complete_from_messages(
            http,
            registry,
            hooks,
            guardrails,
            ctx.messages,
            &opts,
        )
        .await;
    }
    let user_message = ctx
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text())
        .unwrap_or("")
        .to_string();
    responses::complete_with_tools(http, registry, hooks, guardrails, user_message, &opts).await
}
