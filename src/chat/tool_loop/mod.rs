//! Stream a completion that can call tools.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tokio::time::{Duration, sleep};
use tracing::instrument;

use super::error::{ChatError, should_retry_stalled_stream_round};
use super::new_tool_loop_guard;
use super::options::{
    ChatOptions, into_conversation_messages_for_client, log_prefix_guard, notify_llm_payload,
};
use super::provider::{
    ProviderChatCall, begin_llm, finish_llm_round, oi_params, provider_chat_stream,
};
use crate::guardrails::GuardrailRegistry;
use crate::hooks::HookRegistry;
use crate::http::HttpClient;
use crate::openai::ChatMessage;
use crate::proto;
use crate::tools::ToolRegistry;

mod guardrails;
mod stream_round;
mod stream_tool;
mod tools;
mod turn;

use stream_round::StreamRound;
use stream_tool::StreamToolFut;
pub(crate) use stream_tool::tool_round_closes;
pub use stream_tool::{
    RoundBoundary, StreamCallbacks, StreamToolHandlers, StreamToolOutcome,
    stream_complete_with_tools,
};
use turn::{StreamServices, StreamTurn, assistant_message};

/// Stream a tool loop and allow bounded messages at each safe round boundary.
pub async fn stream_complete_with_tools_at_boundary<FO, FR>(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    caller_messages: Vec<ChatMessage>,
    options: &ChatOptions,
    handlers: StreamToolHandlers<FO, FR>,
) -> Result<StreamToolOutcome, ChatError>
where
    FO: FnMut(String) + Send,
    FR: FnMut(String) + Send,
{
    let StreamToolHandlers {
        callbacks,
        round_boundary,
    } = handlers;
    let StreamCallbacks {
        mut on_delta,
        mut on_reasoning_delta,
    } = callbacks;
    let start = Instant::now();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    tracing::info!(
        request_id = %request_id,
        model = %options.model,
        "stream_complete_with_tools started"
    );
    crate::telemetry::openinference::tag_chain(&request_id);

    let loop_guard = new_tool_loop_guard();
    let services = StreamServices {
        http,
        registry,
        hooks,
        guardrails,
        options,
        request_id: &request_id,
        loop_guard: &loop_guard,
    };
    let mut turn = StreamTurn::start(services, caller_messages).await?;
    // One automatic re-request when a provider returns a blank round (Groq flake).
    let mut empty_round_retries: u32 = 0;
    // Re-request the same round when the HTTP stream dies before the first token.
    let mut stall_retries: u32 = 0;

    loop {
        if turn.api_calls >= options.max_tool_rounds {
            if options.answer_after_tool_cap && !turn.closing && turn.api_calls > 0 {
                turn.closing = true;
            } else {
                return Err(turn.fail(ChatError::MaxToolRounds(options.max_tool_rounds)));
            }
        }
        turn.api_calls += 1;

        let last_user_cache = turn.prepare_round().await?;

        let tool_specs = if turn.closing {
            None
        } else {
            turn.active_set.specs_for_llm()
        };
        let chat_tools = if turn.closing {
            None
        } else {
            turn.active_set.chat_tools_for_llm()
        };
        let chat_tools_raw = if turn.closing {
            None
        } else {
            turn.active_set.chat_tools_raw_for_llm()
        };
        log_prefix_guard(options, tool_specs, &mut turn.last_prefix_hash);
        let request_messages = turn.turn_context.apply(&turn.messages);
        notify_llm_payload(options, turn.api_calls, &request_id, &request_messages);

        let requested = crate::providers::parse_model_ref(&options.model);
        let params = oi_params(options);
        let llm = begin_llm(
            &request_id,
            &requested.model,
            requested.provider.as_str(),
            &request_messages,
            tool_specs,
            &params,
        );
        let (mut byte_stream, model_ref) = match provider_chat_stream(ProviderChatCall {
            http,
            credentials: &turn.credentials,
            messages: &request_messages,
            tool_specs,
            chat_tools,
            chat_tools_raw,
            options,
            request_id: &request_id,
            round: turn.api_calls,
        })
        .await
        {
            Ok(stream) => stream,
            Err(e) => {
                llm.fail(&e.to_string());
                if should_retry_stalled_stream_round(&e, stall_retries, "", false) {
                    stall_retries += 1;
                    turn.api_calls = turn.api_calls.saturating_sub(1);
                    tracing::warn!(
                        request_id = %request_id,
                        model = %options.model,
                        attempt = stall_retries,
                        error = %e,
                        "LLM stream failed before first token — retrying round"
                    );
                    sleep(Duration::from_millis(400)).await;
                    continue;
                }
                return Err(turn.fail(e));
            }
        };
        let model_used = model_ref.raw.clone();
        let is_anthropic = model_ref.provider == crate::providers::ProviderId::Anthropic
            && !turn.credentials.uses_gateway();

        let mut stream_round = StreamRound::new(&turn, is_anthropic, stall_retries);
        let retry_stalled_round = stream_round
            .consume(
                &mut byte_stream,
                &turn.messages,
                &mut on_delta,
                &mut on_reasoning_delta,
            )
            .await?;

        if retry_stalled_round {
            stall_retries += 1;
            turn.api_calls = turn.api_calls.saturating_sub(1);
            tracing::warn!(
                request_id = %request_id,
                model = %options.model,
                attempt = stall_retries,
                "LLM stream stalled before first token — retrying round"
            );
            sleep(Duration::from_millis(400)).await;
            continue;
        }

        let (round, completed_tools) = stream_round.finish(&turn.messages).await?;
        finish_llm_round(
            &llm,
            &model_ref,
            &round.content,
            &round.tool_calls,
            round.finish_reason.as_deref(),
            round.usage.as_ref(),
        );
        turn.record_round(&round, &model_used).await?;

        // Groq (and some weaker models) intermittently finish with stop + empty
        // content and no tool_calls. Retry the same messages once before failing.
        if round.content.trim().is_empty() && round.tool_calls.is_empty() {
            if empty_round_retries < 1 {
                empty_round_retries += 1;
                // Don't burn a max_tool_rounds slot on a blank provider response.
                turn.api_calls = turn.api_calls.saturating_sub(1);
                tracing::warn!(
                    request_id = %request_id,
                    model = %model_used,
                    finish_reason = ?round.finish_reason,
                    "empty LLM round (no content, no tool calls) — retrying once"
                );
                continue;
            }
            tracing::warn!(
                request_id = %request_id,
                model = %model_used,
                finish_reason = ?round.finish_reason,
                "empty LLM round after retry — failing turn"
            );
            return Err(turn.fail(ChatError::EmptyResponse));
        }

        let msg = assistant_message(&round);

        if !turn.closing && !round.tool_calls.is_empty() {
            turn.run_tool_round(
                msg,
                &round,
                last_user_cache,
                completed_tools,
                round_boundary.as_ref(),
            )
            .await?;
            continue;
        }

        let final_finish = round.finish_reason;
        let final_usage = turn.accumulated_usage;
        turn.messages.push(msg);

        let final_content = turn.apply_output_guardrails(round.content).await?;

        let client_messages = into_conversation_messages_for_client(
            std::mem::take(&mut turn.messages),
            turn.injected_prefix,
            0,
        );
        let outcome = StreamToolOutcome {
            content: final_content,
            finish_reason: final_finish,
            usage: final_usage,
            request_id: request_id.clone(),
            rounds: turn.api_calls,
            model_used,
            messages: client_messages,
        };

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            request_id = %outcome.request_id,
            model = %outcome.model_used,
            rounds = outcome.rounds,
            elapsed_ms,
            "stream_complete_with_tools finished"
        );
        crate::telemetry::openinference::set_output_text(&outcome.content);
        return Ok(outcome);
    }
}

#[cfg(test)]
mod tests;
