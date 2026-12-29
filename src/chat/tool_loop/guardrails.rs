//! Input and output guardrails for a streaming turn.

use super::turn::{StreamTurn, last_user_message};
use crate::chat::error::{ChatError, fail_partial};
use crate::guardrails::{GuardrailError, GuardrailOutcome, GuardrailRegistry, GuardrailStage};
use crate::openai::{ChatMessage, MessageContent};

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

impl StreamTurn<'_> {
    /// Apply output guardrails to the final assistant text.
    pub(super) async fn apply_output_guardrails(
        &self,
        mut final_content: String,
    ) -> Result<String, ChatError> {
        if !self.guardrails.output_is_empty().await {
            let (out_outcome, guard_name) = self.guardrails.run_output(&final_content).await;
            match out_outcome {
                GuardrailOutcome::Allow(transformed) => {
                    final_content = transformed;
                }
                GuardrailOutcome::Block(reason) => {
                    return Err(self.fail(ChatError::Guardrail(GuardrailError::new(
                        GuardrailStage::Output,
                        guard_name,
                        reason,
                    ))));
                }
            }
        }
        Ok(final_content)
    }
}
