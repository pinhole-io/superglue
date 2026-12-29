#![deny(clippy::all)]

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use napi::Status;
use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;

mod guardrail;

use guardrail::{
    ClientState, GuardrailCallback, JsDictTool, JsGuardrail, JsGuardrailStageFilter, JsHook,
    JsStatusSubscriber, JsonCallback, StatusCallback, chat_messages_from_value,
    completion_outcome_to_js, effective_http, file_purpose_from_str, finalize_call_options,
    provider_credentials_from_map, provider_qps_from_map, stream_outcome_to_js, tool_error_to_napi,
};

use serde_json::{Value, json};
use superglue::agents::{AgentEngine as SgAgentEngine, AgentSpec};
use superglue::batch::{BatchConfig, BatchRequest, ErrorStrategy, batch_complete};
use superglue::chat::{
    ChatOptions, CompletionOutcome, StreamCallbacks, StreamOutcome, complete_with_tools,
    stream_complete, stream_complete_with_tools,
};
use superglue::client::{
    BindingBootstrapConfig, ClientBuildError, bootstrap_from_parts, provider_id_from_str,
};
use superglue::events::{ProcessEvent, StatusEmitter as SgStatusEmitter, StatusSubscriber};
use superglue::fallback::ModelFallbackChain;
use superglue::files::{self, FilePurpose};
use superglue::guardrails::{
    BlocklistAction, BlocklistGuardrail, GuardrailConfig, GuardrailHandler, GuardrailOutcome,
    GuardrailRegistry, GuardrailStage, LengthStrategy, MaxLengthGuardrail, PiiRedactGuardrail,
};
use superglue::hooks::{
    HookConfig, HookContext, HookError, HookErrorStrategy, HookHandler, HookRegistry, HookStage,
};
use superglue::http::{ClientConfig, HttpClient, RetryPolicy};
use superglue::mcp::{McpHttpConfig, McpSession, McpStdioConfig};
use superglue::openai::ChatMessage;
use superglue::providers::ProviderId;
use superglue::responses::{
    complete_with_tools as complete_response_with_tools, stream_response as stream_response_api,
};
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

mod voice;

use voice::{VoiceEventJs, VoiceSession};

mod agent;

pub use agent::{
    AgentEngineInit, AgentSpecInit, AgentSpecJs, BatchRequestJs, BatchResponseJs, BatchResultJs,
    Client, ClientInit, CompletionOutcomeJs, Conversation, JsAgentEngine, ResponseOutcomeJs,
    ResponseStreamOutcomeJs, StatusEmitterJs, StreamOutcomeJs, UploadedFileJs, version_string,
};

mod complete_stream;
mod file;
mod guardrail_register;
mod register_connect;

#[napi]
impl StatusEmitterJs {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(SgStatusEmitter::new()),
        }
    }

    #[napi]
    pub fn subscribe(&self, callback: StatusCallback) {
        let subscriber = Arc::new(JsStatusSubscriber { callback });
        let inner = Arc::clone(&self.inner);
        napi::bindgen_prelude::block_on(async move {
            inner
                .subscribe(subscriber as Arc<dyn StatusSubscriber>)
                .await;
        });
    }
}

#[napi]
impl AgentSpecJs {
    #[napi(constructor)]
    pub fn new(name: String, persona: String, init: Option<AgentSpecInit>) -> Self {
        let init = init.unwrap_or_default();
        let mut spec = AgentSpec::new(name, persona)
            .with_model(init.model.unwrap_or_default())
            .with_max_tool_rounds(init.max_tool_rounds.unwrap_or(16));
        spec.max_output_retries = init.max_output_retries.unwrap_or(3);
        spec.reasoning_effort = init.reasoning_effort;
        if let Some(g) = init.goals {
            spec.goals = g;
        }
        if let Some(c) = init.constraints {
            spec.constraints = c;
        }
        if let Some(sp) = init.system_prompt {
            spec = spec.with_system_prompt(sp);
        }
        Self { inner: spec }
    }

    #[napi(getter)]
    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[napi(getter)]
    pub fn persona(&self) -> String {
        self.inner.persona.clone()
    }

    #[napi(getter)]
    pub fn goals(&self) -> Vec<String> {
        self.inner.goals.clone()
    }

    #[napi(getter)]
    pub fn constraints(&self) -> Vec<String> {
        self.inner.constraints.clone()
    }

    #[napi(getter)]
    pub fn model(&self) -> String {
        self.inner.model.clone()
    }

    #[napi(getter)]
    pub fn max_tool_rounds(&self) -> u32 {
        self.inner.max_tool_rounds
    }

    #[napi(getter)]
    pub fn max_output_retries(&self) -> u32 {
        self.inner.max_output_retries
    }

    #[napi(getter)]
    pub fn reasoning_effort(&self) -> Option<String> {
        self.inner.reasoning_effort.clone()
    }

    #[napi]
    pub fn compile_system_prompt(&self) -> String {
        self.inner.compile_system_prompt()
    }
}

#[napi]
impl Conversation {
    #[napi(constructor)]
    pub fn new(client: &Client) -> Self {
        let c = &client.inner;
        Self {
            state: Arc::clone(c),
            turns: std::sync::Mutex::new(Vec::new()),
        }
    }

    #[napi]
    pub fn push_user(&self, text: String) -> Result<()> {
        let mut g = self
            .turns
            .lock()
            .map_err(|e| Error::from_reason(e.to_string()))?;
        g.push(ChatMessage::text("user", text));
        Ok(())
    }

    #[napi]
    pub fn push_assistant_text(&self, text: String) -> Result<()> {
        let mut g = self
            .turns
            .lock()
            .map_err(|e| Error::from_reason(e.to_string()))?;
        g.push(ChatMessage::text("assistant", text));
        Ok(())
    }

    #[napi(getter)]
    pub fn messages(&self) -> Result<Value> {
        let g = self
            .turns
            .lock()
            .map_err(|e| Error::from_reason(e.to_string()))?;
        serde_json::to_value(&*g).map_err(|e| Error::from_reason(e.to_string()))
    }

    #[napi]
    pub async fn complete(
        &self,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<CompletionOutcomeJs> {
        let msgs = self
            .turns
            .lock()
            .map_err(|e| Error::from_reason(e.to_string()))?
            .clone();
        let http = effective_http(&self.state.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.state.registry);
        let hooks = Arc::clone(&self.state.hooks);
        let guardrails = Arc::clone(&self.state.guardrails);
        let options = finalize_call_options(&self.state.options, request_id, reasoning_effort);

        let outcome = complete_with_tools(&http, &registry, &hooks, &guardrails, msgs, &options)
            .await
            .map_err(|e| Error::from_reason(e.to_string()))?;

        {
            let mut g = self
                .turns
                .lock()
                .map_err(|e| Error::from_reason(e.to_string()))?;
            *g = outcome.messages.clone();
        }
        completion_outcome_to_js(outcome)
    }
}
