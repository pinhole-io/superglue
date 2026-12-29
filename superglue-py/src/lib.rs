//! Python extension: superglue
//!
//! Rust-side [`tracing`] output is initialised when this native module loads (idempotent).
//! Set the `RUST_LOG` environment variable before importing (for example `RUST_LOG=info` or
//! `RUST_LOG=superglue=debug`) to control log verbosity; see the `tracing-subscriber`
//! `EnvFilter` documentation for filter syntax.
//!
//! # Quick-start
//!
//! ```python
//! import superglue
//!
//! client = superglue.Client(
//!     api_key="sk-...",
//!     model="gpt-5.4-nano-2026-03-17-mini",
//!     system_prompt="You are a helpful assistant.",
//! )
//!
//! def get_weather(args: dict) -> dict:
//!     return {"temp": 22, "unit": "C"}
//!
//! client.register_tool(
//!     name="get_weather",
//!     description="Get current weather for a location.",
//!     parameters={"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]},
//!     fn=get_weather,
//! )
//!
//! result = client.complete("What is the weather in Paris?")
//! print(result.content)
//! print(result.usage)
//! ```

use std::sync::{Arc, Mutex, OnceLock};

use secrecy::SecretString;

use async_trait::async_trait;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::Value;
use tokio::runtime::Runtime;

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::time::Duration;

use superglue::agents::{AgentEngine, AgentSpec};
use superglue::batch::{BatchConfig, BatchRequest, ErrorStrategy, batch_complete};
use superglue::chat::{
    ChatOptions, CompletionOutcome, StreamCallbacks, StreamOutcome, complete_with_tools,
    stream_complete, stream_complete_with_tools,
};
use superglue::client::{
    BindingBootstrapConfig, ClientBuildError, bootstrap_from_parts, provider_id_from_str,
};
use superglue::events::{ProcessEvent, ProcessEventKind, StatusEmitter, StatusSubscriber};
use superglue::fallback::ModelFallbackChain;
use superglue::files::{self, FilePurpose};
use superglue::graph::{Graph, GraphSpec};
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
use superglue::responses::{
    ResponseOutcome, ResponseStreamOutcome, complete_with_tools as complete_response_with_tools,
    stream_response as stream_response_api,
};
use superglue::telemetry::{TelemetryConfig, init_tracing};
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

mod json_bridge;
mod voice;

mod kwarg;
mod outcome;
mod python;

use kwarg::{
    AGENT_ENGINE_KWARGS, AGENT_SPEC_KWARGS, CLIENT_KWARGS, file_purpose_from_str,
    finalize_call_options, graph_client, graph_from_py, kwargs_get, kwargs_or,
    provider_credentials_from_api_keys, provider_qps_from_map, reject_unknown_kwargs,
};
use outcome::{
    completion_outcome_to_py, effective_http, py_str_dict, response_outcome_to_py,
    response_stream_outcome_to_py, stream_outcome_to_py,
};
use python::{
    PyGuardrailStageFilter, PythonDictTool, PythonGuardrail, PythonHook, PythonStatusSubscriber,
    chat_messages_to_py_any, py_to_chat_messages, runtime, tool_error_to_py,
};

mod outcome_batch;

use outcome_batch::{
    PyAgentEngine, PyAgentSpec, PyBatchRequest, PyBatchResponse, PyBatchResult, PyClient,
    PyCompletionOutcome, PyConversation, PyResponseOutcome, PyResponseStreamOutcome,
    PyStatusEmitter, PyStreamOutcome, PyUploadedFile, version,
};

mod agent;
mod batch_conversation;
mod py_agent_engine;
mod py_client;

#[pymethods]
impl PyCompletionOutcome {
    fn __repr__(&self) -> String {
        format!(
            "CompletionOutcome(content={:?}, rounds={}, usage={:?}, request_id={:?}, messages=<list>)",
            self.content,
            self.rounds,
            self.usage.as_ref().map(|_| "<dict>"),
            self.request_id,
        )
    }
}

#[pymethods]
impl PyStreamOutcome {
    fn __repr__(&self) -> String {
        format!(
            "StreamOutcome(content={:?}, finish_reason={:?}, usage={}, request_id={:?})",
            self.content,
            self.finish_reason,
            if self.usage.is_some() {
                "<dict>"
            } else {
                "None"
            },
            self.request_id,
        )
    }
}

#[pymethods]
impl PyStatusEmitter {
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(StatusEmitter::new()),
        }
    }

    fn subscribe(&self, py: Python<'_>, callback: Py<PyAny>) -> PyResult<()> {
        let subscriber = Arc::new(PythonStatusSubscriber {
            callback: Arc::new(callback.clone_ref(py)),
        });
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            runtime().block_on(inner.subscribe(subscriber as Arc<dyn StatusSubscriber>))
        });
        Ok(())
    }
}

#[pymodule(gil_used = false)]
fn _superglue(m: &Bound<'_, PyModule>) -> PyResult<()> {
    init_tracing(TelemetryConfig::default());

    m.add_class::<PyUploadedFile>()?;
    m.add_class::<PyClient>()?;
    m.add_class::<voice::PyVoiceSession>()?;
    m.add_class::<PyConversation>()?;
    m.add_class::<PyCompletionOutcome>()?;
    m.add_class::<PyStreamOutcome>()?;
    m.add_class::<PyResponseOutcome>()?;
    m.add_class::<PyResponseStreamOutcome>()?;
    m.add_class::<PyBatchRequest>()?;
    m.add_class::<PyBatchResult>()?;
    m.add_class::<PyBatchResponse>()?;
    m.add_class::<PyAgentSpec>()?;
    m.add_class::<PyAgentEngine>()?;
    m.add_class::<PyStatusEmitter>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
