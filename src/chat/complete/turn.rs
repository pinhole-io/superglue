//! State and model-call steps of one [`super::complete_with_tools`] turn.

use crate::chat::error::{ChatError, credentials_for, fail_partial};
use crate::chat::options::{
    ChatOptions, TurnContext, conversation_messages_for_client, log_prefix_guard,
    notify_llm_payload, prepend_system_messages, refresh_available_tools,
};
use crate::chat::provider::{
    ProviderChatCall, http_error_type, last_user_text, observation_hook_ctx,
    provider_chat_post_normalized,
};
use crate::chat::{
    SharedToolLoopGuard, SummarizeMessagesCall, maybe_summarize_messages, new_tool_loop_guard,
    transition,
};
use crate::costing::apply_resolved_cost_usd;
use crate::events::{ProcessEvent, ProcessEventKind, emit_safe};
use crate::guardrails::GuardrailRegistry;
use crate::hooks::{HookRegistry, HookStage};
use crate::http::HttpClient;
use crate::openai::{ChatMessage, MessageContent};
use crate::proto;
use crate::providers::{NormalizedCompletion, ProviderCredentials};
use crate::tools::{ActiveToolSet, DEFAULT_TOOL_ROUTE_MODEL, ToolRegistry, ToolSpec};

/// Borrowed services and mutable progress of one completion turn.
pub(super) struct CompletionTurn<'a> {
    pub(super) http: &'a HttpClient,
    pub(super) registry: &'a ToolRegistry,
    pub(super) hooks: &'a HookRegistry,
    pub(super) guardrails: &'a GuardrailRegistry,
    pub(super) options: &'a ChatOptions,
    pub(super) request_id: String,
    pub(super) credentials: ProviderCredentials,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) injected_prefix: usize,
    pub(super) turn_context: TurnContext,
    pub(super) api_calls: u32,
    last_prompt_tokens: Option<u32>,
    pub(super) accumulated_usage: Option<proto::Usage>,
    pub(super) loop_guard: SharedToolLoopGuard,
    last_prefix_hash: Option<u64>,
    all_specs: Vec<ToolSpec>,
    pub(super) active_set: ActiveToolSet,
    pub(super) route_model: &'a str,
}

impl<'a> CompletionTurn<'a> {
    /// Build the transcript, run input guardrails, and load the tool set.
    pub(super) async fn start(
        http: &'a HttpClient,
        registry: &'a ToolRegistry,
        hooks: &'a HookRegistry,
        guardrails: &'a GuardrailRegistry,
        caller_messages: Vec<ChatMessage>,
        options: &'a ChatOptions,
        request_id: String,
    ) -> Result<Self, ChatError> {
        let credentials = credentials_for(options);

        // Prepend system prompt if configured.
        let mut messages: Vec<ChatMessage> = Vec::with_capacity(caller_messages.len() + 1);
        let injected_prefix = prepend_system_messages(options, &mut messages);
        messages.extend(caller_messages);
        let turn_context = TurnContext::new(options, &messages);
        crate::telemetry::openinference::set_input_text(&last_user_text(&messages));

        // --- Input guardrails: run on the last user message before first LLM call ---
        super::guardrails::apply_input_guardrails(guardrails, &mut messages, injected_prefix)
            .await?;

        let loop_guard = new_tool_loop_guard();
        transition::emit_start(
            options.transition_log.as_ref(),
            &request_id,
            &conversation_messages_for_client(&messages, injected_prefix, 0),
        )
        .await;

        let (all_specs, specs_rev) = registry.list_specs_with_revision().await;
        let mut active_set = ActiveToolSet::new(all_specs.clone(), options.tool_mode);
        active_set.registry_revision = Some(specs_rev);
        active_set.restore_routed_from_messages(&messages);
        let route_model = options
            .tool_route_model
            .as_deref()
            .unwrap_or(DEFAULT_TOOL_ROUTE_MODEL);

        Ok(Self {
            http,
            registry,
            hooks,
            guardrails,
            options,
            request_id,
            credentials,
            messages,
            injected_prefix,
            turn_context,
            api_calls: 0,
            last_prompt_tokens: None,
            accumulated_usage: None,
            loop_guard,
            last_prefix_hash: None,
            all_specs,
            active_set,
            route_model,
        })
    }

    /// Attach the transcript so far to `error`.
    pub(super) fn fail(&self, error: ChatError) -> ChatError {
        fail_partial(error, &self.messages, self.injected_prefix)
    }

    /// Run the pre-completion hook, summarize context, and announce the model call.
    ///
    /// Returns the last user text when the pre-completion hook read it.
    pub(super) async fn prepare_round(&mut self) -> Result<Option<String>, ChatError> {
        let options = self.options;

        // --- PreCompletion hook (observation only) ---
        let mut last_user_cache: Option<String> = None;
        if !self.hooks.is_empty_for(&HookStage::PreCompletion).await {
            let last_user = last_user_message(&self.messages);
            last_user_cache = Some(last_user.clone());
            self.hooks
                .run(
                    HookStage::PreCompletion,
                    observation_hook_ctx(
                        HookStage::PreCompletion,
                        last_user,
                        &self.request_id,
                        self.api_calls,
                        &options.model,
                    ),
                )
                .await
                .map_err(|e| self.fail(ChatError::Hook(e)))?;
        }

        let len_before_summary = self.messages.len();
        let summarized = maybe_summarize_messages(
            &mut self.messages,
            SummarizeMessagesCall {
                http: self.http,
                credentials: &self.credentials,
                config: &options.summarize_context,
                aaak_enabled: options.aaak_compression_enabled,
                aaak_model: options.aaak_compression_model.as_deref(),
                summarize_model: &options.model,
                options,
                request_id: &self.request_id,
                last_prompt_tokens: self.last_prompt_tokens,
            },
        )
        .await
        .map_err(|e| self.fail(e))?;
        if summarized {
            self.turn_context
                .rebase_after_summary(len_before_summary, &self.messages);
        }

        if options.status_emitter.is_some() {
            emit_safe(options.status_emitter.as_ref(), {
                let mut ev = ProcessEvent::new(
                    ProcessEventKind::LlmCallStart,
                    &self.request_id,
                    &options.model,
                );
                ev.round = self.api_calls;
                ev
            })
            .await;
        }

        Ok(last_user_cache)
    }

    /// Send the current transcript to the model with the active tools.
    pub(super) async fn call_model(&mut self) -> Result<(NormalizedCompletion, String), ChatError> {
        let options = self.options;
        refresh_available_tools(
            self.registry,
            &mut self.all_specs,
            &mut self.active_set,
            options.tool_mode,
        )
        .await;
        let tool_specs = self.active_set.specs_for_llm();
        let chat_tools = self.active_set.chat_tools_for_llm();
        let chat_tools_raw = self.active_set.chat_tools_raw_for_llm();
        log_prefix_guard(options, tool_specs, &mut self.last_prefix_hash);
        let request_messages = self.turn_context.apply(&self.messages);
        notify_llm_payload(options, self.api_calls, &self.request_id, &request_messages);

        let (normalized, model_ref) = match provider_chat_post_normalized(ProviderChatCall {
            http: self.http,
            credentials: &self.credentials,
            messages: &request_messages,
            tool_specs,
            chat_tools,
            chat_tools_raw,
            options,
            request_id: &self.request_id,
            round: self.api_calls,
        })
        .await
        {
            Ok(pair) => pair,
            Err(e) => {
                if options.status_emitter.is_some() {
                    let mut ev = ProcessEvent::new(
                        ProcessEventKind::LlmCallError,
                        &self.request_id,
                        &options.model,
                    );
                    ev.round = self.api_calls;
                    ev.error_type = Some(http_error_type(&e));
                    emit_safe(options.status_emitter.as_ref(), ev).await;
                }
                return Err(self.fail(e));
            }
        };
        Ok((normalized, model_ref.raw.clone()))
    }

    /// Record usage, announce the end of the model call, and run the post-completion hook.
    pub(super) async fn record_model_result(
        &mut self,
        normalized: &NormalizedCompletion,
        model_used: &str,
    ) -> Result<(), ChatError> {
        let tool_call_count = normalized
            .tool_calls
            .iter()
            .filter(|tc| tc.kind == "function")
            .count() as u32;
        let mut usage_proto = normalized.usage;
        if let Some(ref u) = usage_proto {
            if u.prompt_tokens > 0 {
                self.last_prompt_tokens = Some(u.prompt_tokens);
            }
            self.accumulated_usage = Some(crate::usage::accumulate_usage(
                self.accumulated_usage.as_ref(),
                u,
            ));
        }
        let estimated_cost = usage_proto
            .as_mut()
            .map(|u| apply_resolved_cost_usd(model_used, u, u.cost_usd));

        emit_safe(self.options.status_emitter.as_ref(), {
            let mut ev =
                ProcessEvent::new(ProcessEventKind::LlmCallEnd, &self.request_id, model_used);
            ev.round = self.api_calls;
            ev.tool_call_count = tool_call_count;
            ev.usage = usage_proto;
            ev.estimated_cost_usd = estimated_cost;
            ev
        })
        .await;

        // --- PostCompletion hook (observation only) ---
        if !self.hooks.is_empty_for(&HookStage::PostCompletion).await {
            let assistant_text = normalized.content.clone().unwrap_or_default();
            self.hooks
                .run(
                    HookStage::PostCompletion,
                    observation_hook_ctx(
                        HookStage::PostCompletion,
                        assistant_text,
                        &self.request_id,
                        self.api_calls,
                        model_used,
                    ),
                )
                .await
                .map_err(|e| self.fail(ChatError::Hook(e)))?;
        }
        Ok(())
    }
}

/// Text of the last user message, or an empty string.
pub(super) fn last_user_message(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text().map(str::to_string))
        .unwrap_or_default()
}

/// Assistant transcript row for a model response.
pub(super) fn assistant_message(normalized: &NormalizedCompletion) -> ChatMessage {
    ChatMessage {
        role: "assistant".to_string(),
        content: normalized.content.clone().map(MessageContent::Text),
        tool_calls: if normalized.tool_calls.is_empty() {
            None
        } else {
            Some(normalized.tool_calls.clone())
        },
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: normalized.provider_blocks.clone(),
    }
}
