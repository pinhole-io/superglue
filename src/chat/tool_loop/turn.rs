//! State and round steps of one [`super::stream_complete_with_tools_at_boundary`] turn.

use std::collections::HashSet;
use std::sync::Arc;

use crate::chat::dispatch::DispatchCtx;
use crate::chat::error::{ChatError, credentials_for, fail_partial};
use crate::chat::options::{
    ChatOptions, TurnContext, prepend_system_messages, refresh_available_tools,
};
use crate::chat::provider::{last_user_text, observation_hook_ctx};
use crate::chat::{SharedToolLoopGuard, SummarizeMessagesCall, maybe_summarize_messages};
use crate::costing::apply_resolved_cost_usd;
use crate::events::{ProcessEvent, ProcessEventKind, emit_safe};
use crate::guardrails::GuardrailRegistry;
use crate::hooks::{HookRegistry, HookStage};
use crate::http::HttpClient;
use crate::openai::{ChatMessage, MessageContent};
use crate::proto;
use crate::providers::{ProviderCredentials, StreamRoundOutcome};
use crate::tools::{ActiveToolSet, DEFAULT_TOOL_ROUTE_MODEL, ToolMode, ToolRegistry, ToolSpec};

/// Borrowed services and mutable progress of one streaming turn.
pub(super) struct StreamTurn<'a> {
    pub(super) http: &'a HttpClient,
    pub(super) registry: &'a ToolRegistry,
    pub(super) hooks: &'a HookRegistry,
    pub(super) guardrails: &'a GuardrailRegistry,
    pub(super) options: &'a ChatOptions,
    pub(super) request_id: &'a str,
    pub(super) credentials: ProviderCredentials,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) injected_prefix: usize,
    pub(super) turn_context: TurnContext,
    pub(super) api_calls: u32,
    last_prompt_tokens: Option<u32>,
    pub(super) accumulated_usage: Option<proto::Usage>,
    loop_guard: &'a SharedToolLoopGuard,
    pub(super) last_prefix_hash: Option<u64>,
    all_specs: Vec<ToolSpec>,
    pub(super) active_set: ActiveToolSet,
    pub(super) closing: bool,
    pub(super) stream_code_allowlist: Option<Arc<HashSet<String>>>,
    pub(super) route_model: &'a str,
}

/// Services borrowed for the whole streaming turn.
pub(super) struct StreamServices<'a> {
    pub(super) http: &'a HttpClient,
    pub(super) registry: &'a ToolRegistry,
    pub(super) hooks: &'a HookRegistry,
    pub(super) guardrails: &'a GuardrailRegistry,
    pub(super) options: &'a ChatOptions,
    pub(super) request_id: &'a str,
    pub(super) loop_guard: &'a SharedToolLoopGuard,
}

impl<'a> StreamTurn<'a> {
    /// Build the transcript, run input guardrails, and load the tool set.
    pub(super) async fn start(
        services: StreamServices<'a>,
        caller_messages: Vec<ChatMessage>,
    ) -> Result<Self, ChatError> {
        let StreamServices {
            http,
            registry,
            hooks,
            guardrails,
            options,
            request_id,
            loop_guard,
        } = services;
        let credentials = credentials_for(options);

        let mut messages: Vec<ChatMessage> = Vec::with_capacity(caller_messages.len() + 1);
        let injected_prefix = prepend_system_messages(options, &mut messages);
        messages.extend(caller_messages);
        let turn_context = TurnContext::new(options, &messages);
        crate::telemetry::openinference::set_input_text(&last_user_text(&messages));

        super::guardrails::apply_input_guardrails(guardrails, &mut messages, injected_prefix)
            .await?;

        let (all_specs, specs_rev) = registry.list_specs_with_revision().await;
        let mut active_set = ActiveToolSet::new(all_specs.clone(), options.tool_mode);
        active_set.registry_revision = Some(specs_rev);
        active_set.restore_routed_from_messages(&messages);
        let stream_code_allowlist = code_allowlist_for(&active_set);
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
            closing: false,
            stream_code_allowlist,
            route_model,
        })
    }

    /// Attach the transcript so far to `error`.
    pub(super) fn fail(&self, error: ChatError) -> ChatError {
        fail_partial(error, &self.messages, self.injected_prefix)
    }

    /// Run the pre-completion hook, summarize context, announce the call, and refresh tools.
    ///
    /// Returns the last user text when the pre-completion hook read it.
    pub(super) async fn prepare_round(&mut self) -> Result<Option<String>, ChatError> {
        let options = self.options;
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
                        self.request_id,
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
                request_id: self.request_id,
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
                    self.request_id,
                    &options.model,
                );
                ev.round = self.api_calls;
                ev
            })
            .await;
        }

        if refresh_available_tools(
            self.registry,
            &mut self.all_specs,
            &mut self.active_set,
            options.tool_mode,
        )
        .await
        {
            self.stream_code_allowlist = code_allowlist_for(&self.active_set);
        }

        Ok(last_user_cache)
    }

    /// Dispatch context for the tools of the current round.
    pub(super) fn dispatch_ctx(&self) -> DispatchCtx<'a> {
        let options = self.options;
        DispatchCtx {
            hooks: self.hooks,
            registry: self.registry,
            status_emitter: options.status_emitter.as_ref(),
            request_id: self.request_id,
            round: self.api_calls,
            model: &options.model,
            emit_start: true,
            tool_result_max_chars: options.tool_result_max_chars,
            loop_guard: Some(self.loop_guard),
            cancel: options.cancel.as_ref(),
            code_allowlist: self.stream_code_allowlist.clone(),
            code_limits: options.code_limits.clone(),
        }
    }

    /// Announce the end of the model call, record usage, and run the post-completion hook.
    pub(super) async fn record_round(
        &mut self,
        round: &StreamRoundOutcome,
        model_used: &str,
    ) -> Result<(), ChatError> {
        let options = self.options;
        if options.status_emitter.is_some() {
            let tool_call_count = round
                .tool_calls
                .iter()
                .filter(|tc| tc.kind == "function")
                .count() as u32;
            emit_safe(options.status_emitter.as_ref(), {
                let mut ev =
                    ProcessEvent::new(ProcessEventKind::LlmCallEnd, self.request_id, model_used);
                ev.round = self.api_calls;
                ev.tool_call_count = tool_call_count;
                ev.usage = round.usage;
                ev.estimated_cost_usd = ev
                    .usage
                    .as_mut()
                    .map(|u| apply_resolved_cost_usd(model_used, u, u.cost_usd));
                ev
            })
            .await;
        }

        if let Some(ref u) = round.usage {
            if u.prompt_tokens > 0 {
                self.last_prompt_tokens = Some(u.prompt_tokens);
            }
            self.accumulated_usage = Some(crate::usage::accumulate_usage(
                self.accumulated_usage.as_ref(),
                u,
            ));
        }

        if !self.hooks.is_empty_for(&HookStage::PostCompletion).await {
            self.hooks
                .run(
                    HookStage::PostCompletion,
                    observation_hook_ctx(
                        HookStage::PostCompletion,
                        round.content.clone(),
                        self.request_id,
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

fn code_allowlist_for(active_set: &ActiveToolSet) -> Option<Arc<HashSet<String>>> {
    (active_set.mode() == ToolMode::Code && active_set.routed)
        .then(|| Arc::new(active_set.code_allowlist()))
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

/// Assistant transcript row for a streamed round.
pub(super) fn assistant_message(round: &StreamRoundOutcome) -> ChatMessage {
    ChatMessage {
        role: "assistant".to_string(),
        content: if round.content.is_empty() {
            None
        } else {
            Some(MessageContent::Text(round.content.clone()))
        },
        tool_calls: if round.tool_calls.is_empty() {
            None
        } else {
            Some(round.tool_calls.clone())
        },
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: round.provider_blocks.clone(),
    }
}
