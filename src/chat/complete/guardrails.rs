//! Input and output guardrails for a completion turn.

use super::turn::{CompletionTurn, last_user_message};
use crate::chat::error::{ChatError, credentials_for, fail_partial, output_block_should_regen};
use crate::chat::options::{
    CompletionOutcome, into_conversation_messages_for_client, terminal_assistant_for_history,
};
use crate::chat::provider::{ProviderChatCall, provider_chat_post_normalized};
use crate::guardrails::{GuardrailError, GuardrailOutcome, GuardrailRegistry, GuardrailStage};
use crate::openai::{ChatMessage, MessageContent};
use crate::proto;
use crate::providers::NormalizedCompletion;

/// Apply input guardrails to the last user message.
pub(super) async fn apply_input_guardrails(
    guardrails: &GuardrailRegistry,
    messages: &mut [ChatMessage],
    injected_prefix: usize,
) -> Result<(), ChatError> {
    if !guardrails.input_is_empty().await {
        let last_user = last_user_message(messages);

        let (outcome, guard_name) = guardrails.run_input(&last_user).await;
        match outcome {
            GuardrailOutcome::Allow(transformed) => {
                if transformed != last_user
                    && let Some(msg) = messages.iter_mut().rev().find(|m| m.role == "user")
                {
                    msg.content = Some(MessageContent::Text(transformed));
                }
            }
            GuardrailOutcome::Block(reason) => {
                return Err(fail_partial(
                    ChatError::Guardrail(GuardrailError::new(
                        GuardrailStage::Input,
                        guard_name,
                        reason,
                    )),
                    messages,
                    injected_prefix,
                ));
            }
        }
    }
    Ok(())
}

impl CompletionTurn<'_> {
    /// Run output guardrails on the terminal response and build the turn outcome.
    pub(super) async fn finish(
        &mut self,
        msg: ChatMessage,
        normalized: &NormalizedCompletion,
        mut model_used: String,
    ) -> Result<CompletionOutcome, ChatError> {
        let options = self.options;
        let guardrails = self.guardrails;
        let usage = self.accumulated_usage;
        let content = normalized.content.clone();
        let finish_reason = normalized.finish_reason.clone();

        // --- Output guardrails: retry loop ---
        if guardrails.output_is_empty().await {
            self.messages.push(msg);
            return Ok(self.outcome(content, usage, finish_reason, model_used));
        }

        let text = content.clone().unwrap_or_default();
        let saved_content = content;
        let saved_finish = finish_reason;
        let max_retries = guardrails.max_output_retries;

        let (outcome, guard_name) = guardrails.run_output(&text).await;
        match outcome {
            GuardrailOutcome::Allow(transformed) => {
                let final_content = if transformed == text {
                    saved_content
                } else {
                    Some(transformed)
                };
                self.messages
                    .push(terminal_assistant_for_history(&msg, &final_content));
                Ok(self.outcome(final_content, usage, saved_finish, model_used))
            }
            GuardrailOutcome::Block(reason) => {
                if !output_block_should_regen(self.http, options, &text, &reason).await {
                    tracing::warn!(
                        target: super::TRACE_TARGET,
                        guard = %guard_name,
                        "output guardrail block skipped regen"
                    );
                    self.messages
                        .push(terminal_assistant_for_history(&msg, &saved_content));
                    Ok(self.outcome(saved_content, usage, saved_finish, model_used))
                } else if max_retries > 0 {
                    self.messages.push(msg);
                    self.messages.push(ChatMessage::text(
                        "user",
                        format!(
                            "Your previous response was rejected by a content policy ({reason}). \
                             Please revise it."
                        ),
                    ));
                    if self.api_calls >= options.max_tool_rounds {
                        return Err(self.output_block(guard_name, reason));
                    }
                    self.api_calls += 1;
                    let credentials = credentials_for(options);
                    let request_messages = self.turn_context.apply(&self.messages);
                    let (normalized, model_ref) = provider_chat_post_normalized(ProviderChatCall {
                        http: self.http,
                        credentials: &credentials,
                        messages: &request_messages,
                        tool_specs: None,
                        chat_tools: None,
                        chat_tools_raw: None,
                        options,
                        request_id: &self.request_id,
                        round: self.api_calls,
                    })
                    .await
                    .map_err(|e| self.fail(e))?;
                    model_used = model_ref.raw.clone();
                    let retry_text = normalized.content.clone().unwrap_or_default();
                    let (out2, gn2) = guardrails.run_output(&retry_text).await;
                    match out2 {
                        GuardrailOutcome::Allow(t) => {
                            let retry_msg = ChatMessage {
                                role: "assistant".to_string(),
                                content: Some(MessageContent::Text(retry_text)),
                                tool_calls: None,
                                tool_call_id: None,
                                name: None,
                                refusal: None,
                                provider_blocks: None,
                            };
                            let final_content = Some(t);
                            self.messages
                                .push(terminal_assistant_for_history(&retry_msg, &final_content));
                            Ok(self.outcome(final_content, usage, saved_finish, model_used))
                        }
                        GuardrailOutcome::Block(r2) => Err(self.output_block(gn2, r2)),
                    }
                } else {
                    Err(self.output_block(guard_name, reason))
                }
            }
        }
    }

    fn outcome(
        &mut self,
        content: Option<String>,
        usage: Option<proto::Usage>,
        finish_reason: Option<String>,
        model_used: String,
    ) -> CompletionOutcome {
        let client_messages = into_conversation_messages_for_client(
            std::mem::take(&mut self.messages),
            self.injected_prefix,
            0,
        );
        CompletionOutcome {
            content,
            rounds: self.api_calls,
            usage,
            finish_reason,
            request_id: self.request_id.clone(),
            messages: client_messages,
            model_used,
        }
    }

    fn output_block(&self, guard_name: String, reason: String) -> ChatError {
        metrics::counter!(crate::telemetry::metrics::COMPLETIONS_ERRORS, "model" => self.options.model.clone(), "error_kind" => "guardrail").increment(1);
        self.fail(ChatError::Guardrail(GuardrailError::new(
            GuardrailStage::Output,
            guard_name,
            reason,
        )))
    }
}
