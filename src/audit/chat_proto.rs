use super::*;

impl RunRecorder {
    /// Persist a completed chat turn into the configured [`AuditStore`].
    pub async fn record_chat_completion(
        &self,
        outcome: &CompletionOutcome,
        options: &ChatOptions,
        started_at_ms: i64,
    ) {
        let messages: Vec<proto::ChatMessage> =
            outcome.messages.iter().map(chat_message_to_proto).collect();
        self.finish_with_metadata(
            outcome.request_id.clone(),
            messages,
            completion_outcome_to_proto(outcome),
            started_at_ms,
            now_ms(),
            FinishMetadata {
                options_json: Some(options_snapshot(options)),
                model_used: Some(outcome.model_used.clone()),
                previous_response_id: None,
            },
        )
        .await;
    }

    /// Persist a completed Responses turn into the configured [`AuditStore`].
    pub async fn record_response_completion(
        &self,
        outcome: &responses::ResponseOutcome,
        options: &ChatOptions,
        started_at_ms: i64,
    ) {
        let messages: Vec<proto::ChatMessage> =
            outcome.messages.iter().map(chat_message_to_proto).collect();
        self.finish_with_metadata(
            outcome.request_id.clone(),
            messages,
            response_outcome_to_proto(outcome),
            started_at_ms,
            now_ms(),
            FinishMetadata {
                options_json: Some(options_snapshot(options)),
                model_used: Some(outcome.model_used.clone()),
                previous_response_id: if outcome.id.is_empty() {
                    None
                } else {
                    Some(outcome.id.clone())
                },
            },
        )
        .await;
    }

    pub(super) fn record_process_event(&self, event: ProcessEvent) {
        let proto_event = proto::ProcessEvent {
            kind: process_kind_to_proto(event.kind) as i32,
            request_id: event.request_id,
            round: event.round,
            model: event.model,
            tool_call_count: event.tool_call_count,
            usage: event.usage,
            estimated_cost_usd: event.estimated_cost_usd,
            error_type: event.error_type,
            timestamp_ms: event.timestamp_ms,
            metadata: event.metadata,
        };
        if let Ok(mut guard) = self.process_events.try_write() {
            let bucket = guard.entry(proto_event.request_id.clone()).or_default();
            push_capped(bucket, proto_event, self.max_process_events);
        }
    }
}

#[must_use]
pub fn chat_message_to_proto(m: &ChatMessage) -> proto::ChatMessage {
    let tool_calls = m
        .tool_calls
        .as_ref()
        .map(|tcs| {
            tcs.iter()
                .map(|tc| proto::ToolCall {
                    id: tc.id.clone(),
                    kind: tc.kind.clone(),
                    function: Some(proto::FunctionCall {
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                    }),
                })
                .collect()
        })
        .unwrap_or_default();
    proto::ChatMessage {
        role: m.role.clone(),
        content: m
            .content
            .as_ref()
            .and_then(|c| c.as_text())
            .map(str::to_string),
        tool_calls,
        tool_call_id: m.tool_call_id.clone(),
        name: m.name.clone(),
        refusal: m.refusal.clone(),
        provider_blocks_json: m
            .provider_blocks
            .as_ref()
            .and_then(|blocks| serde_json::to_string(blocks).ok()),
    }
}

#[must_use]
pub fn completion_outcome_to_proto(o: &CompletionOutcome) -> proto::CompletionOutcome {
    proto::CompletionOutcome {
        content: o.content.clone(),
        rounds: o.rounds,
        usage: o.usage,
        finish_reason: o.finish_reason.clone(),
    }
}

#[must_use]
pub fn response_outcome_to_proto(o: &responses::ResponseOutcome) -> proto::CompletionOutcome {
    proto::CompletionOutcome {
        content: o.content.clone(),
        rounds: o.rounds,
        usage: o.usage,
        finish_reason: None,
    }
}

pub(super) fn chat_message_from_proto(p: proto::ChatMessage) -> ChatMessage {
    use crate::openai::{FunctionCall, MessageContent, ToolCall};
    let tool_calls = if p.tool_calls.is_empty() {
        None
    } else {
        Some(
            p.tool_calls
                .into_iter()
                .map(|tc| ToolCall {
                    id: tc.id,
                    kind: tc.kind,
                    function: FunctionCall {
                        name: tc
                            .function
                            .as_ref()
                            .map(|f| f.name.clone())
                            .unwrap_or_default(),
                        arguments: tc
                            .function
                            .as_ref()
                            .map(|f| f.arguments.clone())
                            .unwrap_or_else(|| "{}".to_string()),
                    },
                })
                .collect(),
        )
    };
    ChatMessage {
        role: p.role,
        content: p.content.map(MessageContent::Text),
        tool_calls,
        tool_call_id: p.tool_call_id,
        name: p.name,
        refusal: p.refusal,
        provider_blocks: p
            .provider_blocks_json
            .as_ref()
            .and_then(|s| serde_json::from_str(s).ok()),
    }
}

/// Continue a chat run from a stored record.
pub async fn resume_chat(
    http: &HttpClient,
    registry: &crate::tools::ToolRegistry,
    hooks: &crate::hooks::HookRegistry,
    guardrails: &crate::guardrails::GuardrailRegistry,
    record: &proto::RunRecord,
    options: ChatOptions,
) -> Result<crate::chat::CompletionOutcome, crate::chat::ChatError> {
    let ctx = resume_context_from_record(record, options)
        .map_err(|e| crate::chat::ChatError::Api(format!("{e}")))?;
    complete_with_tools(
        http,
        registry,
        hooks,
        guardrails,
        ctx.messages,
        &ctx.options,
    )
    .await
}
