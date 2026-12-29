//! Tool routing and tool results for one streamed round.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::turn::{StreamTurn, last_user_message};
use super::{RoundBoundary, tool_round_closes};
use crate::chat::dispatch::dispatch_one;
use crate::chat::error::ChatError;
use crate::chat::{condense_tool_round, resolve_tool_route, user_context_for_route};
use crate::events::{ProcessEvent, ProcessEventKind, emit_safe};
use crate::openai::{ChatMessage, MessageContent, ToolCall};
use crate::providers::StreamRoundOutcome;
use crate::tools::{ToolMode, is_router_call, router_call_id_from_calls, router_query_from_calls};

impl StreamTurn<'_> {
    /// Route tools or append the tool results of `round` to the transcript.
    pub(super) async fn run_tool_round(
        &mut self,
        msg: ChatMessage,
        round: &StreamRoundOutcome,
        last_user_cache: Option<String>,
        mut completed_tools: BTreeMap<String, ChatMessage>,
        round_boundary: Option<&RoundBoundary>,
    ) -> Result<(), ChatError> {
        if self.active_set.has_router() && is_router_call(&round.tool_calls) {
            self.route_tools(msg, &round.tool_calls, last_user_cache)
                .await;
            return Ok(());
        }

        self.messages.push(msg);

        let function_tcs: Vec<_> = round
            .tool_calls
            .iter()
            .filter(|tc| tc.kind == "function")
            .collect();

        // If the model's output was cut short by the token limit, the tool-call
        // arguments are truncated and cannot be parsed. Return a soft error for
        // each pending call so the model knows to retry with smaller arguments.
        if round.finish_reason.as_deref() == Some("length") {
            self.messages
                .extend(function_tcs.into_iter().map(truncated_tool_result));
            return Ok(());
        }

        if completed_tools.len() == function_tcs.len() && !function_tcs.is_empty() {
            for tc in function_tcs {
                if let Some(msg) = completed_tools.remove(&tc.id) {
                    self.messages.push(msg);
                }
            }
        } else {
            let dispatch_ctx = self.dispatch_ctx();
            let results = futures_util::future::join_all(
                function_tcs
                    .iter()
                    .map(|tc| dispatch_one(tc, dispatch_ctx.clone())),
            )
            .await;
            for r in results {
                let result = r.map_err(|e| self.fail(e))?;
                self.messages.push(result);
            }
        }

        if tool_round_closes(&self.messages) {
            self.closing = true;
        }
        let options = self.options;
        if let Some(store) = &options.image_store {
            let store = store.lock().await;
            let _ = crate::images::attach_vision_from_tool_results(&mut self.messages, &store);
        }

        if options.condense_tool_messages {
            condense_tool_round(
                &mut self.messages,
                options.aaak_tool_condensing,
                options.context_block_provider.as_ref(),
                options.context_event_logger.as_ref(),
            );
        }
        if let Some(boundary) = round_boundary {
            let injected = boundary().await?;
            self.messages.extend(injected);
        }
        Ok(())
    }

    async fn route_tools(
        &mut self,
        msg: ChatMessage,
        tool_calls: &[ToolCall],
        last_user_cache: Option<String>,
    ) {
        let options = self.options;
        let query = router_query_from_calls(tool_calls).unwrap_or_else(|| {
            last_user_cache.unwrap_or_else(|| last_user_message(&self.messages))
        });
        let user_context = user_context_for_route(&self.messages, &query);
        let matched = resolve_tool_route(
            self.http,
            &self.credentials,
            &user_context,
            self.active_set.dynamic_specs(),
            self.route_model,
            options,
            self.request_id,
        )
        .await;
        let catalog = (self.active_set.mode() == ToolMode::Code)
            .then(|| self.active_set.route_catalog(&matched));
        let router_call_id = router_call_id_from_calls(tool_calls);
        self.active_set.apply_route(matched);
        if self.active_set.mode() == ToolMode::Code {
            self.stream_code_allowlist = Some(Arc::new(self.active_set.code_allowlist()));
        }
        if options.status_emitter.is_some() {
            let matched_names: Vec<String> = if self.active_set.mode() == ToolMode::Code {
                self.active_set.code_allowlist().into_iter().collect()
            } else {
                self.active_set
                    .specs_for_llm()
                    .unwrap_or(&[])
                    .iter()
                    .filter(|s| !s.static_tool && s.name != crate::tools::ROUTER_TOOL_NAME)
                    .map(|s| s.name.clone())
                    .collect()
            };
            emit_safe(options.status_emitter.as_ref(), {
                let mut ev = ProcessEvent::new(
                    ProcessEventKind::ToolRoute,
                    self.request_id,
                    self.route_model,
                );
                ev.round = self.api_calls;
                ev.metadata.insert("route_query".to_string(), query.clone());
                ev.metadata
                    .insert("matched_tools".to_string(), matched_names.join(","));
                ev
            })
            .await;
        }
        if let Some(catalog) = catalog {
            self.messages.push(msg);
            self.messages.push(ChatMessage {
                role: "tool".to_string(),
                content: Some(MessageContent::Text(
                    serde_json::to_string(&catalog).unwrap_or_else(|_| "{}".into()),
                )),
                tool_calls: None,
                tool_call_id: router_call_id,
                name: Some(crate::tools::ROUTER_TOOL_NAME.to_string()),
                refusal: None,
                provider_blocks: None,
            });
        }
    }
}

fn truncated_tool_result(tc: &ToolCall) -> ChatMessage {
    let error_content = serde_json::to_string(&serde_json::json!({
        "ok": false,
        "error": format!(
            "Your output was cut off by the model's token limit before the \
             tool-call arguments were complete. The tool '{}' did not run. \
             Please retry using smaller arguments — write one file at a time, \
             use edit_file for large changes, or split large content into \
             multiple smaller write_file calls.",
            tc.function.name
        )
    }))
    .unwrap_or_else(|_| r#"{"ok":false,"error":"output truncated"}"#.to_string());
    ChatMessage {
        role: "tool".to_string(),
        content: Some(MessageContent::Text(error_content)),
        tool_calls: None,
        tool_call_id: Some(tc.id.clone()),
        name: Some(tc.function.name.clone()),
        refusal: None,
        provider_blocks: None,
    }
}
