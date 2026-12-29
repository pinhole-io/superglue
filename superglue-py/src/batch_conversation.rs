use super::*;

#[pymethods]
impl PyConversation {
    #[new]
    fn new(client: &Bound<'_, PyClient>) -> PyResult<Self> {
        let c = client.borrow();
        Ok(Self {
            options: c.options.clone(),
            registry: Arc::clone(&c.registry),
            hooks: Arc::clone(&c.hooks),
            guardrails: Arc::clone(&c.guardrails),
            http: Arc::clone(&c.http),
            turns: Mutex::new(Vec::new()),
        })
    }

    fn push_user(&self, text: String) -> PyResult<()> {
        let mut g = self
            .turns
            .lock()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        g.push(ChatMessage::text("user", text));
        Ok(())
    }

    /// Append a plain assistant text message (e.g. hand-written protocol text).
    fn push_assistant_text(&self, text: String) -> PyResult<()> {
        let mut g = self
            .turns
            .lock()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        g.push(ChatMessage::text("assistant", text));
        Ok(())
    }

    /// Caller-visible messages as a list of dicts (JSON-compatible).
    #[getter]
    fn messages(&self) -> PyResult<Py<PyAny>> {
        Python::attach(|py| {
            let g = self
                .turns
                .lock()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            chat_messages_to_py_any(py, &g)
        })
    }

    /// Run the tool loop for the buffered messages and replace the buffer with
    /// ``outcome.messages`` from the completion result.
    #[pyo3(signature = (timeout_secs=None, connect_timeout_secs=None, request_id=None))]
    fn complete(
        &self,
        py: Python<'_>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyCompletionOutcome> {
        let msgs = self
            .turns
            .lock()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .clone();
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let mut options = self.options.clone();
        options.request_id = request_id;

        #[cfg(not(Py_GIL_DISABLED))]
        let outcome = {
            unsafe {
                let tstate = pyo3::ffi::PyEval_SaveThread();
                let result = runtime()
                    .block_on(complete_with_tools(
                        &http,
                        &registry,
                        &hooks,
                        &guardrails,
                        msgs,
                        &options,
                    ))
                    .map_err(|e| e.to_string());
                pyo3::ffi::PyEval_RestoreThread(tstate);
                result
            }
            .map_err(PyRuntimeError::new_err)?
        };

        #[cfg(Py_GIL_DISABLED)]
        let outcome = runtime()
            .block_on(complete_with_tools(
                &http,
                &registry,
                &hooks,
                &guardrails,
                msgs,
                &options,
            ))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        {
            let mut g = self
                .turns
                .lock()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            *g = outcome.messages.clone();
        }
        completion_outcome_to_py(py, outcome)
    }

    fn __repr__(&self) -> String {
        let n = self.turns.lock().map(|g| g.len()).unwrap_or(0);
        format!("Conversation(messages={n})")
    }
}

#[pymethods]
impl PyBatchRequest {
    #[new]
    #[pyo3(signature = (prompt, id=None, system_prompt=None))]
    fn new(prompt: String, id: Option<String>, system_prompt: Option<String>) -> Self {
        PyBatchRequest {
            prompt,
            id,
            system_prompt,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "BatchRequest(prompt={:?}, id={:?}, system_prompt={:?})",
            self.prompt, self.id, self.system_prompt
        )
    }
}

#[pymethods]
impl PyBatchResult {
    fn __repr__(&self) -> String {
        format!(
            "BatchResult(id={:?}, success={}, content={:?}, error={:?})",
            self.id, self.success, self.content, self.error
        )
    }
}

#[pymethods]
impl PyBatchResponse {
    fn __repr__(&self) -> String {
        format!(
            "BatchResponse(total={}, successful={}, failed={}, elapsed={:.2}s)",
            self.total_requests, self.successful, self.failed, self.elapsed_secs
        )
    }
}
