//! Run a chat turn until the model stops calling tools.

use std::time::Instant;

use tracing::instrument;

use super::error::ChatError;
use super::estimate_context_chars;
use super::options::{ChatOptions, CompletionOutcome};
use crate::guardrails::GuardrailRegistry;
use crate::hooks::HookRegistry;
use crate::http::HttpClient;
use crate::openai::ChatMessage;
use crate::tools::ToolRegistry;

mod guardrails;
mod tools;
mod turn;

use turn::{CompletionTurn, assistant_message};

/// Keeps events from the child modules under this module's tracing target.
const TRACE_TARGET: &str = module_path!();

// ---------------------------------------------------------------------------
// complete_with_tools
// ---------------------------------------------------------------------------

/// Run OpenAI-style chat completions with tools: calls `POST /v1/chat/completions` until the model
/// returns an assistant message without tool calls or [`ChatOptions::max_tool_rounds`] is exceeded.
///
/// **Input guardrails** run on the last user message before the first LLM call.
/// **Output guardrails** run on the final assistant text with a retry loop
/// (up to [`GuardrailRegistry::max_output_retries`]).
#[instrument(
    skip(http, registry, hooks, guardrails, caller_messages, options),
    fields(model = %options.model)
)]
pub async fn complete_with_tools(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    caller_messages: Vec<ChatMessage>,
    options: &ChatOptions,
) -> Result<CompletionOutcome, ChatError> {
    let start = Instant::now();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    tracing::info!(
        request_id = %request_id,
        model = %options.model,
        "complete_with_tools started"
    );
    crate::telemetry::openinference::tag_chain(&request_id);
    metrics::counter!(crate::telemetry::metrics::COMPLETIONS_TOTAL, "model" => options.model.clone()).increment(1);

    let mut turn = CompletionTurn::start(
        http,
        registry,
        hooks,
        guardrails,
        caller_messages,
        options,
        request_id,
    )
    .await?;
    // One automatic re-request when a provider returns a blank round (Groq flake).
    let mut empty_round_retries: u32 = 0;

    if let Some(token) = &options.cancel
        && token.is_cancelled()
    {
        return Err(ChatError::Cancelled);
    }

    let outcome = loop {
        if turn.api_calls >= options.max_tool_rounds {
            metrics::counter!(crate::telemetry::metrics::COMPLETIONS_ERRORS, "model" => options.model.clone(), "error_kind" => "max_tool_rounds").increment(1);
            return Err(turn.fail(ChatError::MaxToolRounds(options.max_tool_rounds)));
        }
        turn.api_calls += 1;
        if let Some(logger) = &options.context_event_logger {
            logger.log(format!(
                "context round={} messages={} chars={}",
                turn.api_calls,
                turn.messages.len(),
                estimate_context_chars(&turn.messages),
            ));
        }
        tracing::info!(
            round = turn.api_calls,
            request_id = %turn.request_id,
            "llm_completion_round"
        );

        let last_user_cache = turn.prepare_round().await?;
        let (normalized, model_used) = turn.call_model().await?;
        let msg = assistant_message(&normalized);
        turn.record_model_result(&normalized, &model_used).await?;

        if !normalized.tool_calls.is_empty() {
            turn.run_tool_round(msg, &normalized.tool_calls, last_user_cache)
                .await?;
            continue;
        }

        // --- Terminal response: extract content ---
        let content_empty = normalized
            .content
            .as_ref()
            .is_none_or(|s| s.trim().is_empty());
        if content_empty {
            if empty_round_retries < 1 {
                empty_round_retries += 1;
                // Don't burn a max_tool_rounds slot on a blank provider response.
                turn.api_calls = turn.api_calls.saturating_sub(1);
                tracing::warn!(
                    request_id = %turn.request_id,
                    model = %model_used,
                    finish_reason = ?normalized.finish_reason,
                    "empty LLM round (no content, no tool calls) — retrying once"
                );
                continue;
            }
            tracing::warn!(
                request_id = %turn.request_id,
                model = %model_used,
                finish_reason = ?normalized.finish_reason,
                "empty LLM round after retry — failing turn"
            );
            return Err(turn.fail(ChatError::EmptyResponse));
        }

        break turn.finish(msg, &normalized, model_used).await?;
    };

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    metrics::histogram!(crate::telemetry::metrics::COMPLETION_DURATION_MS, "model" => outcome.model_used.clone()).record(elapsed_ms);
    tracing::info!(
        request_id = %outcome.request_id,
        model = %outcome.model_used,
        rounds = outcome.rounds,
        elapsed_ms,
        "complete_with_tools finished"
    );
    crate::telemetry::openinference::set_output_text(outcome.content.as_deref().unwrap_or(""));

    Ok(outcome)
}
