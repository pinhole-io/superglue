//! Tool routing and tool dispatch for one completion round.

use std::sync::Arc;

use super::turn::{CompletionTurn, last_user_message};
use crate::chat::dispatch::{DispatchCtx, dispatch_one};
use crate::chat::error::ChatError;
use crate::chat::{condense_tool_round, resolve_tool_route, transition, user_context_for_route};
use crate::events::{ProcessEvent, ProcessEventKind, emit_safe};
use crate::openai::{ChatMessage, MessageContent, ToolCall};
use crate::tools::{ToolMode, is_router_call, router_call_id_from_calls, router_query_from_calls};

impl CompletionTurn<'_> {
    /// Route tools or run the tool calls of `msg`, then append the results.
    pub(super) async fn run_tool_round(
        &mut self,
        msg: ChatMessage,
        tool_calls: &[ToolCall],
        last_user_cache: Option<String>,
    ) -> Result<(), ChatError> {
        let function_tcs: Vec<_> = tool_calls
            .iter()
            .filter(|tc| tc.kind == "function")
            .collect();

        if self.active_set.has_router() && is_router_call(tool_calls) {
            self.route_tools(msg, tool_calls, last_user_cache).await;
            return Ok(());
        }

        let options = self.options;
        let round_start = self.messages.len();
        self.messages.push(msg);

        // Run tool handlers concurrently on this process (order of `tool` messages follows `tool_calls`).
        tracing::info!(
            target: super::TRACE_TARGET,
            count = function_tcs.len(),
            request_id = %self.request_id,
            "tool_calls_batch"
        );
        let code_allowlist = (self.active_set.mode() == ToolMode::Code && self.active_set.routed)
            .then(|| Arc::new(self.active_set.code_allowlist()));
        let ctx = DispatchCtx {
            hooks: self.hooks,
            registry: self.registry,
            status_emitter: options.status_emitter.as_ref(),
            request_id: &self.request_id,
            round: self.api_calls,
            model: &options.model,
            emit_start: true,
            tool_result_max_chars: options.tool_result_max_chars,
            loop_guard: Some(&self.loop_guard),
            cancel: options.cancel.as_ref(),
            code_allowlist,
            code_limits: options.code_limits.clone(),
        };
        let results = futures_util::future::join_all(
            function_tcs.iter().map(|tc| dispatch_one(tc, ctx.clone())),
        )
        .await;
        for r in results {
            let result = r.map_err(|e| self.fail(e))?;
            self.messages.push(result);
        }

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
        transition::emit_messages(
            options.transition_log.as_ref(),
            &self.request_id,
            &self.messages[round_start..],
        )
        .await;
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
            &self.request_id,
        )
        .await;
        let catalog = (self.active_set.mode() == ToolMode::Code)
            .then(|| self.active_set.route_catalog(&matched));
        let router_call_id = router_call_id_from_calls(tool_calls);
        self.active_set.apply_route(matched);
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
                &self.request_id,
                self.route_model,
            );
            ev.round = self.api_calls;
            ev.metadata.insert("route_query".to_string(), query.clone());
            ev.metadata
                .insert("matched_tools".to_string(), matched_names.join(","));
            ev
        })
        .await;
        if let Some(catalog) = catalog {
            let round_start = self.messages.len();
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
            transition::emit_messages(
                options.transition_log.as_ref(),
                &self.request_id,
                &self.messages[round_start..],
            )
            .await;
        }
    }
}
