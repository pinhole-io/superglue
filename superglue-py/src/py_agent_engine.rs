use super::*;

#[pymethods]
impl PyAgentEngine {
    #[new]
    #[pyo3(signature = (spec, api_key, **kwargs))]
    fn new(
        spec: &PyAgentSpec,
        api_key: String,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        reject_unknown_kwargs(kwargs, AGENT_ENGINE_KWARGS)?;
        let base_url: String = kwargs_or(kwargs, "base_url", "https://api.openai.com".to_string())?;
        let model: String = kwargs_or(kwargs, "model", "gpt-5.4-nano-2026-03-17-mini".to_string())?;
        let max_retries: u32 = kwargs_or(kwargs, "max_retries", 3)?;
        let retry_initial_delay_ms: u64 = kwargs_or(kwargs, "retry_initial_delay_ms", 1000)?;
        let retry_max_delay_ms: u64 = kwargs_or(kwargs, "retry_max_delay_ms", 6000)?;
        let retry_multiplier: f64 = kwargs_or(kwargs, "retry_multiplier", 3.0)?;
        let requests_per_second: Option<u32> = kwargs_get(kwargs, "requests_per_second")?;
        let timeout_secs: u64 = kwargs_or(kwargs, "timeout_secs", 60)?;
        let connect_timeout_secs: u64 = kwargs_or(kwargs, "connect_timeout_secs", 30)?;
        let pool_max_idle_per_host: usize = kwargs_or(kwargs, "pool_max_idle_per_host", 50)?;
        let pool_idle_timeout_secs: Option<u64> = kwargs_get(kwargs, "pool_idle_timeout_secs")?;
        let reasoning_effort: Option<String> = kwargs_get(kwargs, "reasoning_effort")?;
        let status_emitter: Option<PyStatusEmitter> = kwargs_get(kwargs, "status_emitter")?;
        let cfg = ClientConfig {
            retry: RetryPolicy {
                max_retries,
                initial_interval_ms: retry_initial_delay_ms,
                max_interval_ms: retry_max_delay_ms,
                multiplier: retry_multiplier,
            },
            quota_per_second: requests_per_second.and_then(NonZeroU32::new),
            timeout: Duration::from_secs(timeout_secs),
            connect_timeout: Duration::from_secs(connect_timeout_secs),
            pool_max_idle_per_host,
            pool_idle_timeout: pool_idle_timeout_secs.map(Duration::from_secs),
            ..ClientConfig::default()
        };
        let http = HttpClient::new(cfg).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        let effective_model = if spec.inner.model.is_empty() {
            model
        } else {
            spec.inner.model.clone()
        };

        let guardrails = Arc::new(
            GuardrailRegistry::new().with_max_output_retries(spec.inner.max_output_retries),
        );

        Ok(PyAgentEngine {
            spec: spec.inner.clone(),
            base_options: ChatOptions {
                api_key: SecretString::from(api_key),
                model: effective_model,
                base_url,
                max_tool_rounds: spec.inner.max_tool_rounds,
                reasoning_effort: reasoning_effort.or(spec.inner.reasoning_effort.clone()),
                ..Default::default()
            },
            registry: Arc::new(ToolRegistry::new()),
            hooks: Arc::new(HookRegistry::new()),
            guardrails,
            http: Arc::new(http),
            status_emitter: status_emitter.map(|e| e.inner),
        })
    }

    // --- Tool registration (same API as PyClient) ---

    #[pyo3(signature = (name, description, parameters, r#fn, static_tool = false))]
    fn register_tool(
        &self,
        py: Python<'_>,
        name: String,
        description: String,
        parameters: Bound<'_, PyAny>,
        r#fn: Py<PyAny>,
        static_tool: bool,
    ) -> PyResult<()> {
        let parameters_schema = json_bridge::py_to_json(parameters)?;
        let spec = ToolSpec {
            name,
            description: Some(description),
            parameters_schema,
            static_tool,
        };
        let callback = Arc::new(r#fn.clone_ref(py));
        let tool = Arc::new(PythonDictTool { spec, callback }) as Arc<dyn Tool>;
        let registry = Arc::clone(&self.registry);
        py.detach(move || runtime().block_on(registry.register(tool)))
            .map_err(tool_error_to_py)
    }

    /// Register a lifecycle hook on this agent engine.
    #[pyo3(signature = (stage, handler, name="hook", error_strategy="skip"))]
    fn register_hook(
        &self,
        py: Python<'_>,
        stage: &str,
        handler: Py<PyAny>,
        name: &str,
        error_strategy: &str,
    ) -> PyResult<()> {
        let hook_stage = stage.parse::<HookStage>().map_err(|_| {
            PyValueError::new_err(format!(
                "invalid stage {stage:?}; expected one of: pre_completion, post_completion, \
                 pre_tool, post_tool, on_retry, pre_batch_item, post_batch_item"
            ))
        })?;
        let strategy = error_strategy.parse::<HookErrorStrategy>().map_err(|_| {
            PyValueError::new_err(format!(
                "invalid error_strategy {error_strategy:?}; expected 'skip' or 'abort'"
            ))
        })?;
        let python_hook = PythonHook {
            callback: Arc::new(handler.clone_ref(py)),
            name: name.to_string(),
        };
        let config = HookConfig {
            name: name.to_string(),
            error_strategy: strategy,
            handler: Arc::new(python_hook),
        };
        let hooks = Arc::clone(&self.hooks);
        py.detach(move || runtime().block_on(hooks.add(hook_stage, config)));
        Ok(())
    }

    /// Register a guardrail on this agent engine.
    #[pyo3(signature = (handler, stage="both", name="guardrail"))]
    fn register_guardrail(
        &self,
        py: Python<'_>,
        handler: Py<PyAny>,
        stage: &str,
        name: &str,
    ) -> PyResult<()> {
        let stages: Vec<GuardrailStage> = match stage {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let cb = Arc::new(handler.clone_ref(py));
        let guardrails = Arc::clone(&self.guardrails);
        let name_s = name.to_string();
        py.detach(move || {
            runtime().block_on(async {
                for s in &stages {
                    let filter = if stages.len() == 2 {
                        PyGuardrailStageFilter::Both
                    } else {
                        match s {
                            GuardrailStage::Input => PyGuardrailStageFilter::Input,
                            GuardrailStage::Output => PyGuardrailStageFilter::Output,
                        }
                    };
                    let g = Arc::new(PythonGuardrail {
                        callback: Arc::clone(&cb),
                        stage_filter: filter,
                        name: name_s.clone(),
                    }) as Arc<dyn GuardrailHandler>;
                    let config = GuardrailConfig {
                        name: name_s.clone(),
                        handler: g,
                    };
                    match s {
                        GuardrailStage::Input => guardrails.add_input(config).await,
                        GuardrailStage::Output => guardrails.add_output(config).await,
                    }
                }
            });
        });
        Ok(())
    }

    // --- Execution ---

    /// Run a single-turn completion with the agent's compiled system prompt.
    ///
    /// Args:
    ///   user_message (str): The user's message.
    ///   timeout_secs (int | None): Override request timeout for this call.
    ///   connect_timeout_secs (int | None): Override connect timeout for this call.
    ///
    /// Returns:
    ///   CompletionOutcome
    #[pyo3(signature = (user_message, timeout_secs=None, connect_timeout_secs=None, request_id=None, reasoning_effort=None))]
    fn run(
        &self,
        py: Python<'_>,
        user_message: String,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> PyResult<PyCompletionOutcome> {
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);

        let engine = AgentEngine::new(self.spec.clone())
            .with_hooks(hooks)
            .with_guardrails(guardrails);

        let opts = finalize_call_options(
            &self.base_options,
            &self.status_emitter,
            request_id,
            reasoning_effort,
        );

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

    /// Run a streaming completion with the agent's compiled system prompt.
    ///
    /// Args:
    ///   user_message (str): The user's message.
    ///   on_token (callable): Called with each content token as it arrives.
    ///   timeout_secs (int | None): Override request timeout.
    ///   connect_timeout_secs (int | None): Override connect timeout.
    ///
    /// Returns:
    ///   StreamOutcome
    #[pyo3(signature = (user_message, on_token, timeout_secs=None, connect_timeout_secs=None, request_id=None))]
    fn stream(
        &self,
        py: Python<'_>,
        user_message: String,
        on_token: Py<PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyStreamOutcome> {
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let callback = Arc::new(on_token);
        let mut opts = self.base_options.clone();
        opts.request_id = request_id;
        let spec = self.spec.clone();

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
                let engine = AgentEngine::new(spec)
                    .with_hooks(hooks)
                    .with_guardrails(guardrails);
                let stream_result = engine.stream(&http, user_message, &opts, on_delta).await;
                let _ = consumer.await;
                stream_result
            }
        };

        #[cfg(not(Py_GIL_DISABLED))]
        let stream_outcome = {
            unsafe {
                let tstate = pyo3::ffi::PyEval_SaveThread();
                let result = runtime().block_on(run_stream()).map_err(|e| e.to_string());
                pyo3::ffi::PyEval_RestoreThread(tstate);
                result
            }
            .map_err(PyRuntimeError::new_err)?
        };

        #[cfg(Py_GIL_DISABLED)]
        let stream_outcome = runtime()
            .block_on(run_stream())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        let usage_py = stream_outcome.usage.map(|u| {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("prompt_tokens", u.prompt_tokens).ok();
            dict.set_item("completion_tokens", u.completion_tokens).ok();
            dict.set_item("total_tokens", u.total_tokens).ok();
            dict.unbind().into_any()
        });
        Ok(PyStreamOutcome {
            content: stream_outcome.content,
            finish_reason: stream_outcome.finish_reason,
            usage: usage_py,
            request_id: stream_outcome.request_id,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "AgentEngine(name={:?}, model={:?})",
            self.spec.name, self.spec.model
        )
    }
}
