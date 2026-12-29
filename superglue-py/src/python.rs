use super::outcome::process_event_to_py;
use super::*;

pub(crate) static RUNTIME: OnceLock<Runtime> = OnceLock::new();

pub(crate) fn runtime() -> &'static Runtime {
    RUNTIME.get_or_init(|| Runtime::new().expect("tokio runtime"))
}

// ---------------------------------------------------------------------------
// Tool adapter: Python callable receiving/returning dicts
// ---------------------------------------------------------------------------

/// Wraps a Python `def fn(args: dict) -> dict` as a Rust [`Tool`].
///
/// The binding handles JSON serialization so callers never touch JSON strings.
pub(crate) struct PythonDictTool {
    pub(crate) spec: ToolSpec,
    pub(crate) callback: Arc<Py<PyAny>>,
}

#[async_trait]
impl Tool for PythonDictTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let cb = Arc::clone(&self.callback);
        tokio::task::spawn_blocking(move || {
            Python::attach(|py| {
                let args_py = json_bridge::json_to_py(py, &arguments)
                    .map_err(|e| ToolInvokeError::handler(format!("args to python: {e}"), None))?;
                let result = cb
                    .call1(py, (args_py,))
                    .map_err(|e| ToolInvokeError::handler(format!("python call: {e}"), None))?;
                json_bridge::py_to_json(result.bind(py).clone())
                    .map_err(|e| ToolInvokeError::handler(format!("result to json: {e}"), None))
            })
        })
        .await
        .map_err(|e| ToolInvokeError::handler(format!("task join: {e}"), None))?
    }
}

pub(crate) fn tool_error_to_py(e: ToolInvokeError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

// ---------------------------------------------------------------------------
// Guardrail adapter: Python callable receiving content string, returning str or None
// ---------------------------------------------------------------------------

/// Which pipeline side a PythonGuardrail applies to.
#[derive(Clone)]
pub(crate) enum PyGuardrailStageFilter {
    Input,
    Output,
    Both,
}

/// Wraps a Python callable as a Rust [`GuardrailHandler`].
///
/// The Python function receives `(content: str) -> str | None`:
/// - Return `None` or the same string → allow unchanged.
/// - Return a different string → allow with transformation.
/// - Raise any exception → block (the exception message becomes the reason).
pub(crate) struct PythonGuardrail {
    pub(crate) callback: Arc<Py<PyAny>>,
    pub(crate) stage_filter: PyGuardrailStageFilter,
    pub(crate) name: String,
}

#[async_trait]
impl GuardrailHandler for PythonGuardrail {
    async fn check(&self, stage: GuardrailStage, content: &str) -> GuardrailOutcome {
        let applies = matches!(
            (&self.stage_filter, &stage),
            (PyGuardrailStageFilter::Both, _)
                | (PyGuardrailStageFilter::Input, GuardrailStage::Input)
                | (PyGuardrailStageFilter::Output, GuardrailStage::Output)
        );
        if !applies {
            return GuardrailOutcome::Allow(content.to_string());
        }

        let cb = Arc::clone(&self.callback);
        let content_owned = content.to_string();
        let name = self.name.clone();

        let stage_str = match stage {
            GuardrailStage::Input => "input",
            GuardrailStage::Output => "output",
        };

        tokio::task::spawn_blocking(move || {
            Python::attach(
                |py| match cb.call1(py, (stage_str, content_owned.as_str())) {
                    Ok(result) => {
                        if result.is_none(py) {
                            GuardrailOutcome::Allow(content_owned)
                        } else if let Ok(s) = result.extract::<String>(py) {
                            GuardrailOutcome::Allow(s)
                        } else {
                            GuardrailOutcome::Allow(content_owned)
                        }
                    }
                    Err(e) => GuardrailOutcome::Block(format!("{}: {}", name, e)),
                },
            )
        })
        .await
        .unwrap_or_else(|e| GuardrailOutcome::Block(format!("spawn_blocking error: {e}")))
    }
}

// ---------------------------------------------------------------------------
// Hook adapter: Python callable receiving/returning a context dict
// ---------------------------------------------------------------------------

/// Wraps a Python callable as a Rust [`HookHandler`].
///
/// The Python function receives a dict with keys:
///   - `stage` (str): hook stage name
///   - `content` (str): stage-specific payload
///   - `metadata` (dict): additional key-value pairs
///
/// It should return either:
///   - `None` / `str`: replaces `content` (None = no change)
///   - A dict with a `"content"` key
pub(crate) struct PythonHook {
    pub(crate) callback: Arc<Py<PyAny>>,
    pub(crate) name: String,
}

#[async_trait]
impl HookHandler for PythonHook {
    async fn execute(&self, ctx: HookContext) -> Result<HookContext, HookError> {
        let cb = Arc::clone(&self.callback);
        let name = self.name.clone();

        tokio::task::spawn_blocking(move || {
            Python::attach(|py| {
                let meta_dict = pyo3::types::PyDict::new(py);
                for (k, v) in &ctx.metadata {
                    let py_v = json_bridge::json_to_py(py, v)
                        .map_err(|e| HookError::new(&name, format!("metadata to python: {e}")))?;
                    meta_dict
                        .set_item(k, py_v)
                        .map_err(|e| HookError::new(&name, e.to_string()))?;
                }

                // Build the stage name string
                let stage_str = match ctx.stage {
                    HookStage::PreCompletion => "pre_completion",
                    HookStage::PostCompletion => "post_completion",
                    HookStage::PreTool => "pre_tool",
                    HookStage::PostTool => "post_tool",
                    HookStage::OnRetry => "on_retry",
                    HookStage::PreBatchItem => "pre_batch_item",
                    HookStage::PostBatchItem => "post_batch_item",
                };

                // Assemble context dict: {"stage": str, "content": str, "metadata": dict}
                let ctx_dict = pyo3::types::PyDict::new(py);
                ctx_dict
                    .set_item("stage", stage_str)
                    .map_err(|e| HookError::new(&name, e.to_string()))?;
                ctx_dict
                    .set_item("content", ctx.content.as_str())
                    .map_err(|e| HookError::new(&name, e.to_string()))?;
                ctx_dict
                    .set_item("metadata", meta_dict)
                    .map_err(|e| HookError::new(&name, e.to_string()))?;

                // Call the Python function
                let result = cb
                    .call1(py, (ctx_dict,))
                    .map_err(|e| HookError::new(&name, format!("python call: {e}")))?;

                // Interpret the return value
                let new_content: Option<String> = if result.is_none(py) {
                    None
                } else if let Ok(s) = result.extract::<String>(py) {
                    Some(s)
                } else if let Ok(d) = result.bind(py).cast::<pyo3::types::PyDict>() {
                    d.get_item("content")
                        .ok()
                        .flatten()
                        .and_then(|v| v.extract::<String>().ok())
                } else {
                    None
                };

                let content = new_content.unwrap_or(ctx.content);
                Ok(HookContext {
                    stage: ctx.stage,
                    content,
                    metadata: ctx.metadata,
                })
            })
        })
        .await
        .map_err(|e| HookError::new("spawn_blocking", e.to_string()))?
    }
}

/// Return the caller's `Arc<HttpClient>` unchanged, or build a derived one with
/// overridden timeouts when either `timeout_secs` / `connect_timeout_secs` is set.
pub(crate) fn py_to_chat_messages(obj: &Bound<'_, PyAny>) -> PyResult<Vec<ChatMessage>> {
    let value = json_bridge::py_to_json(obj.clone())?;
    serde_json::from_value(value).map_err(|e| {
        PyValueError::new_err(format!(
            "messages must be a sequence of JSON-serializable OpenAI-style message dicts: {e}"
        ))
    })
}

pub(crate) fn chat_messages_to_py_any(py: Python<'_>, msgs: &[ChatMessage]) -> PyResult<Py<PyAny>> {
    Ok(json_bridge::to_py(py, msgs)?.unbind())
}

pub(crate) struct PythonStatusSubscriber {
    pub(crate) callback: Arc<Py<PyAny>>,
}

#[async_trait]
impl StatusSubscriber for PythonStatusSubscriber {
    async fn on_event(&self, event: ProcessEvent) {
        let callback = Arc::clone(&self.callback);
        let _ = tokio::task::spawn_blocking(move || {
            Python::attach(|py| {
                if let Ok(dict) = process_event_to_py(py, &event) {
                    let _ = callback.call1(py, (dict,));
                }
            });
        })
        .await;
    }
}
