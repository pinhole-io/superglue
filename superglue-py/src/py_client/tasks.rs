use super::*;

impl PyClient {
    pub(super) fn system_one_impl(
        &self,
        py: Python<'_>,
        state: Bound<'_, PyAny>,
        questions: Bound<'_, PyAny>,
        model: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let state_value = json_bridge::py_to_json(state)?;
        let questions_value = json_bridge::py_to_json(questions)?;
        let request = superglue::systemone::request_from_parts(state_value, questions_value, model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let creds = superglue::chat::credentials_for(&self.options);
        let http = Arc::clone(&self.http);
        let response = py
            .detach(move || {
                runtime().block_on(superglue::systemone::system_one(&http, &creds, request))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(json_bridge::to_py(py, &response)?.unbind())
    }

    pub(super) fn decisions_impl(
        &self,
        py: Python<'_>,
        input: Bound<'_, PyAny>,
        questions: Bound<'_, PyAny>,
        model: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let input_value = json_bridge::py_to_json(input)?;
        let questions_value = json_bridge::py_to_json(questions)?;
        let request = superglue::decisions::request_from_parts(input_value, questions_value, model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let creds = superglue::chat::credentials_for(&self.options);
        let http = Arc::clone(&self.http);
        let response = py
            .detach(move || {
                runtime().block_on(superglue::decisions::decisions(&http, &creds, request))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(json_bridge::to_py(py, &response)?.unbind())
    }

    pub(super) fn judge_impl(
        &self,
        py: Python<'_>,
        config: Bound<'_, PyAny>,
        state: Bound<'_, PyAny>,
        items: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let config_value = json_bridge::py_to_json(config)?;
        let config = superglue::judge::JudgeConfig::from_value(config_value)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let state_value = json_bridge::py_to_json(state)?;
        let state: superglue::systemone::State = serde_json::from_value(state_value)
            .map_err(|_| PyValueError::new_err("judge state is invalid"))?;
        let items = match items {
            Some(items) => {
                let items_value = json_bridge::py_to_json(items)?;
                serde_json::from_value::<Vec<superglue::judge::JudgeItem>>(items_value)
                    .map_err(|_| PyValueError::new_err("judge items are invalid"))?
            }
            None => Vec::new(),
        };
        let creds = superglue::chat::credentials_for(&self.options);
        let http = Arc::clone(&self.http);
        let verdict = py
            .detach(move || {
                runtime().block_on(superglue::judge::run(
                    &http,
                    &creds,
                    &config,
                    superglue::judge::JudgeInput { state, items },
                    superglue::judge::JudgeOverrides::default(),
                ))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(json_bridge::to_py(py, &verdict)?.unbind())
    }

    pub(super) fn run_graph_impl(
        &self,
        py: Python<'_>,
        spec: Bound<'_, PyAny>,
        input: Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (graph, input) = graph_from_py(&spec, &input)?;
        let client = graph_client(self);
        let value = py
            .detach(move || runtime().block_on(client.run_graph(&graph, input)))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(json_bridge::json_to_py(py, &value)?.unbind())
    }

    pub(super) fn run_graph_traced_impl(
        &self,
        py: Python<'_>,
        spec: Bound<'_, PyAny>,
        input: Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (graph, input) = graph_from_py(&spec, &input)?;
        let client = graph_client(self);
        let run = py
            .detach(move || runtime().block_on(client.run_graph_traced(&graph, input)))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let payload = serde_json::json!({
            "value": run.value(),
            "mermaid": run.mermaid(),
        });
        Ok(json_bridge::json_to_py(py, &payload)?.unbind())
    }

    pub(super) fn transcribe_impl(
        &self,
        py: Python<'_>,
        filename: String,
        audio: Bound<'_, PyAny>,
        provider: &str,
    ) -> PyResult<Py<PyAny>> {
        let bytes: Vec<u8> = audio
            .extract()
            .map_err(|_| PyValueError::new_err("audio bytes are invalid"))?;
        let creds = superglue::providers::ProviderCredentials::from_env();
        let http = Arc::clone(&self.http);
        let value = py
            .detach(move || {
                runtime().block_on(superglue::audio::transcribe_value(
                    &http, &creds, provider, &filename, bytes,
                ))
            })
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(json_bridge::json_to_py(py, &value)?.unbind())
    }

    pub(super) fn batch_impl(
        &self,
        py: Python<'_>,
        requests: Vec<PyRef<'_, PyBatchRequest>>,
        max_concurrent: usize,
        error_strategy: &str,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
    ) -> PyResult<PyBatchResponse> {
        let strategy = error_strategy.parse::<ErrorStrategy>().map_err(|_| {
            PyValueError::new_err(format!(
                "invalid error_strategy {error_strategy:?}; expected 'continue', 'skip', or 'fail_fast'"
            ))
        })?;

        let batch_requests: Vec<BatchRequest> = requests
            .iter()
            .map(|r| {
                let mut br = BatchRequest::new(r.prompt.clone());
                br.id = r.id.clone();
                br.system_prompt = r.system_prompt.clone();
                br
            })
            .collect();

        let config = BatchConfig {
            max_concurrent,
            error_strategy: strategy,
            timeout: timeout_secs.map(Duration::from_secs),
            connect_timeout: connect_timeout_secs.map(Duration::from_secs),
            cancel: None,
        };

        let http = Arc::clone(&self.http);
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let options = self.options.clone();

        #[cfg(not(Py_GIL_DISABLED))]
        let response = {
            // SAFETY: symmetric SaveThread/RestoreThread; no Python objects accessed while released.
            unsafe {
                let tstate = pyo3::ffi::PyEval_SaveThread();
                let result = runtime()
                    .block_on(batch_complete(
                        http,
                        registry,
                        hooks,
                        guardrails,
                        batch_requests,
                        &options,
                        config,
                    ))
                    .map_err(|e| e.to_string());
                pyo3::ffi::PyEval_RestoreThread(tstate);
                result
            }
            .map_err(PyRuntimeError::new_err)?
        };

        #[cfg(Py_GIL_DISABLED)]
        let response = runtime()
            .block_on(batch_complete(
                http,
                registry,
                hooks,
                guardrails,
                batch_requests,
                &options,
                config,
            ))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        // Convert results (GIL is held here).
        let results: Vec<Py<PyBatchResult>> = response
            .results
            .into_iter()
            .map(|r| {
                let usage_py = r.usage.map(|u| {
                    let dict = pyo3::types::PyDict::new(py);
                    dict.set_item("prompt_tokens", u.prompt_tokens).ok();
                    dict.set_item("completion_tokens", u.completion_tokens).ok();
                    dict.set_item("total_tokens", u.total_tokens).ok();
                    dict.unbind().into_any()
                });
                Py::new(
                    py,
                    PyBatchResult {
                        id: r.id,
                        success: r.success,
                        content: r.content,
                        error: r.error,
                        rounds: r.rounds,
                        usage: usage_py,
                        elapsed_secs: r.elapsed_secs,
                    },
                )
                .unwrap()
            })
            .collect();

        let total_usage_py = response.total_usage.map(|u| {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("prompt_tokens", u.prompt_tokens).ok();
            dict.set_item("completion_tokens", u.completion_tokens).ok();
            dict.set_item("total_tokens", u.total_tokens).ok();
            dict.unbind().into_any()
        });

        Ok(PyBatchResponse {
            results,
            total_requests: response.total_requests,
            successful: response.successful,
            failed: response.failed,
            elapsed_secs: response.elapsed_secs,
            total_usage: total_usage_py,
        })
    }
}
