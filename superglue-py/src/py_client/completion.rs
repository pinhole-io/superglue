use super::*;

impl PyClient {
    pub(super) fn complete_object_impl(
        &self,
        user_message: String,
        schema: Bound<'_, PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let py = schema.py();
        let schema_value = json_bridge::py_to_json(schema)?;
        let format: superglue::openai::JsonSchemaFormat = serde_json::from_value(schema_value)
            .map_err(|_| PyValueError::new_err("object schema is invalid"))?;
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let options = finalize_call_options(
            &self.options,
            &self.status_emitter,
            request_id,
            reasoning_effort,
        );

        let value = py
            .detach(move || {
                runtime().block_on(superglue::structured::complete_object(
                    &http,
                    &registry,
                    &hooks,
                    &guardrails,
                    &user_message,
                    &format,
                    &options,
                ))
            })
            .map(|object| object.value)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(json_bridge::json_to_py(py, &value)?.unbind())
    }

    pub(super) fn run_agent_impl(
        &self,
        py: Python<'_>,
        spec: &PyAgentSpec,
        user_message: String,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyCompletionOutcome> {
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);

        let engine = AgentEngine::new(spec.inner.clone())
            .with_hooks(Arc::clone(&hooks))
            .with_guardrails(Arc::clone(&guardrails));

        // Build options from the client's base options, letting the spec override the model.
        let mut opts = self.options.clone();
        if !spec.inner.model.is_empty() {
            opts.model = spec.inner.model.clone();
        }
        opts.max_tool_rounds = spec.inner.max_tool_rounds;
        opts.request_id = request_id;

        #[cfg(not(Py_GIL_DISABLED))]
        let outcome = {
            unsafe {
                let tstate = pyo3::ffi::PyEval_SaveThread();
                let result = runtime()
                    .block_on(engine.run(&http, &registry, user_message, &opts))
                    .map_err(|e| e.to_string());
                pyo3::ffi::PyEval_RestoreThread(tstate);
                result
            }
            .map_err(PyRuntimeError::new_err)?
        };

        #[cfg(Py_GIL_DISABLED)]
        let outcome = runtime()
            .block_on(engine.run(&http, &registry, user_message, &opts))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        completion_outcome_to_py(py, outcome)
    }

    pub(super) fn complete_impl(
        &self,
        py: Python<'_>,
        user_message: String,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> PyResult<PyCompletionOutcome> {
        let messages = vec![ChatMessage::text("user", user_message)];

        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let options = finalize_call_options(
            &self.options,
            &self.status_emitter,
            request_id,
            reasoning_effort,
        );

        // With the GIL (classic Python): release it before blocking so that tool
        // callbacks running in spawn_blocking can re-acquire it via Python::attach.
        // With free-threaded Python (Py_GIL_DISABLED): no GIL exists, call directly.
        #[cfg(not(Py_GIL_DISABLED))]
        let outcome = {
            // SAFETY: SaveThread/RestoreThread are called symmetrically. No Python
            // objects are accessed while the GIL is released; tool callbacks
            // re-acquire it themselves inside spawn_blocking via Python::attach.
            unsafe {
                let tstate = pyo3::ffi::PyEval_SaveThread();
                let result = runtime()
                    .block_on(complete_with_tools(
                        &http,
                        &registry,
                        &hooks,
                        &guardrails,
                        messages,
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
                messages,
                &options,
            ))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        completion_outcome_to_py(py, outcome)
    }

    pub(super) fn complete_messages_impl(
        &self,
        py: Python<'_>,
        messages: Bound<'_, PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyCompletionOutcome> {
        let rust_messages = py_to_chat_messages(&messages)?;
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let options = finalize_call_options(&self.options, &self.status_emitter, request_id, None);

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
                        rust_messages,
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
                rust_messages,
                &options,
            ))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        completion_outcome_to_py(py, outcome)
    }

    pub(super) fn stream_impl(
        &self,
        py: Python<'_>,
        user_message: String,
        on_token: Py<PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyStreamOutcome> {
        let messages = vec![ChatMessage::text("user", user_message)];
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let mut options = self.options.clone();
        options.request_id = request_id;
        let callback = Arc::new(on_token);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let registry = Arc::clone(&self.registry);

        // Deltas arrive from an async Tokio task but Python::attach must be
        // called from a real OS thread (not Tokio's async polling context).
        // We route deltas through a channel to a spawn_blocking thread and
        // drain available tokens per GIL acquisition.
        let run_stream = move || {
            let cb = Arc::clone(&callback);
            async move {
                let has_tools = !registry.is_empty().await;
                let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();

                let consumer = tokio::task::spawn_blocking(move || {
                    while let Some(first) = rx.blocking_recv() {
                        Python::attach(|py| {
                            let _ = cb.call1(py, (first,));
                            while let Ok(next) = rx.try_recv() {
                                let _ = cb.call1(py, (next,));
                            }
                        });
                    }
                });

                let on_delta = move |delta: String| {
                    let _ = tx.send(delta);
                };
                let stream_result = if has_tools {
                    stream_complete_with_tools(
                        &http,
                        &registry,
                        &hooks,
                        &guardrails,
                        messages,
                        &options,
                        StreamCallbacks::new(on_delta, |_| {}),
                    )
                    .await
                    .map(|o| StreamOutcome {
                        content: o.content,
                        finish_reason: o.finish_reason,
                        usage: o.usage,
                        request_id: o.request_id,
                    })
                } else {
                    stream_complete(&http, &hooks, &guardrails, messages, &options, on_delta).await
                };

                let _ = consumer.await;
                stream_result
            }
        };

        let outcome = py
            .detach(move || runtime().block_on(run_stream()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(stream_outcome_to_py(py, outcome))
    }

    pub(super) fn complete_response_impl(
        &self,
        py: Python<'_>,
        user_message: String,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> PyResult<PyResponseOutcome> {
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let options = finalize_call_options(
            &self.options,
            &self.status_emitter,
            request_id,
            reasoning_effort,
        );

        let outcome = py
            .detach(move || {
                runtime().block_on(complete_response_with_tools(
                    &http,
                    &registry,
                    &hooks,
                    &guardrails,
                    user_message,
                    &options,
                ))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(response_outcome_to_py(py, outcome))
    }

    pub(super) fn stream_response_impl(
        &self,
        py: Python<'_>,
        user_message: String,
        on_token: Py<PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyResponseStreamOutcome> {
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let mut options = self.options.clone();
        options.request_id = request_id;
        options.status_emitter = self.status_emitter.clone();
        let callback = Arc::new(on_token);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);

        let run_stream = move || {
            let cb = Arc::clone(&callback);
            async move {
                let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
                let consumer = tokio::task::spawn_blocking(move || {
                    while let Some(first) = rx.blocking_recv() {
                        Python::attach(|py| {
                            let _ = cb.call1(py, (first,));
                            while let Ok(next) = rx.try_recv() {
                                let _ = cb.call1(py, (next,));
                            }
                        });
                    }
                });
                let on_delta = move |delta: String| {
                    let _ = tx.send(delta);
                };
                let stream_result = stream_response_api(
                    &http,
                    &hooks,
                    &guardrails,
                    user_message,
                    &options,
                    on_delta,
                )
                .await;
                let _ = consumer.await;
                stream_result
            }
        };

        let outcome = py
            .detach(move || runtime().block_on(run_stream()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(response_stream_outcome_to_py(py, outcome))
    }
}
