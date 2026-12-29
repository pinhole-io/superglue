use super::*;

impl PyClient {
    pub(super) fn new_impl(api_key: String, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        reject_unknown_kwargs(kwargs, CLIENT_KWARGS)?;
        let model: String = kwargs_or(kwargs, "model", "gpt-5.4-nano-2026-03-17-mini".to_string())?;
        let base_url: String = kwargs_or(kwargs, "base_url", "https://api.openai.com".to_string())?;
        let system_prompt: Option<String> = kwargs_get(kwargs, "system_prompt")?;
        let max_tool_rounds: u32 = kwargs_or(kwargs, "max_tool_rounds", 16)?;
        let max_retries: u32 = kwargs_or(kwargs, "max_retries", 3)?;
        let retry_initial_delay_ms: u64 = kwargs_or(kwargs, "retry_initial_delay_ms", 1000)?;
        let retry_max_delay_ms: u64 = kwargs_or(kwargs, "retry_max_delay_ms", 6000)?;
        let retry_multiplier: f64 = kwargs_or(kwargs, "retry_multiplier", 3.0)?;
        let requests_per_second: Option<u32> = kwargs_get(kwargs, "requests_per_second")?;
        let timeout_secs: u64 = kwargs_or(kwargs, "timeout_secs", 60)?;
        let connect_timeout_secs: u64 = kwargs_or(kwargs, "connect_timeout_secs", 30)?;
        let max_output_retries: u32 = kwargs_or(kwargs, "max_output_retries", 3)?;
        let pool_max_idle_per_host: usize = kwargs_or(kwargs, "pool_max_idle_per_host", 50)?;
        let pool_idle_timeout_secs: Option<u64> = kwargs_get(kwargs, "pool_idle_timeout_secs")?;
        let reasoning_effort: Option<String> = kwargs_get(kwargs, "reasoning_effort")?;
        let status_emitter: Option<PyStatusEmitter> = kwargs_get(kwargs, "status_emitter")?;
        let model_fallback_models: Option<Vec<String>> =
            kwargs_get(kwargs, "model_fallback_models")?;
        let api_keys: Option<Bound<'_, PyDict>> = kwargs_get(kwargs, "api_keys")?;
        let requests_per_second_for: Option<Bound<'_, PyDict>> =
            kwargs_get(kwargs, "requests_per_second_for")?;
        let max_upload_bytes: Option<usize> = kwargs_get(kwargs, "max_upload_bytes")?;
        let tool_mode: String = kwargs_or(kwargs, "tool_mode", "standard".to_string())?;
        let tool_route_model: Option<String> = kwargs_get(kwargs, "tool_route_model")?;
        let condense_tool_messages: bool = kwargs_or(kwargs, "condense_tool_messages", false)?;
        let aaak_tool_condensing: bool = kwargs_or(kwargs, "aaak_tool_condensing", false)?;
        let summarize_context_enabled: bool =
            kwargs_or(kwargs, "summarize_context_enabled", false)?;
        let summarize_context_threshold: usize =
            kwargs_or(kwargs, "summarize_context_threshold", 20)?;
        let summarize_context_keep_recent: usize =
            kwargs_or(kwargs, "summarize_context_keep_recent", 12)?;
        let aaak_compression_enabled: bool = kwargs_or(kwargs, "aaak_compression_enabled", false)?;
        let aaak_compression_model: Option<String> = kwargs_get(kwargs, "aaak_compression_model")?;
        let api_keys_map = api_keys
            .map(|d| py_str_dict(&d))
            .transpose()?
            .unwrap_or_default();
        let provider_creds = if api_keys_map.is_empty() {
            None
        } else {
            Some(provider_credentials_from_api_keys(&api_keys_map))
        };
        let qps_for_map = if let Some(d) = requests_per_second_for {
            let m = py_str_dict(&d)?;
            let mut out: HashMap<String, u32> = HashMap::new();
            for (k, v) in m {
                let n: u32 = v
                    .parse()
                    .map_err(|_| PyValueError::new_err(format!("invalid qps for {k}: {v}")))?;
                out.insert(k, n);
            }
            out
        } else {
            HashMap::new()
        };

        let model_fallback = model_fallback_models.and_then(|models| {
            if models.is_empty() {
                None
            } else {
                Some(ModelFallbackChain::new(models))
            }
        });

        let status_emitter_arc = status_emitter.map(|e| e.inner);

        let bootstrap = bootstrap_from_parts(BindingBootstrapConfig {
            api_key,
            base_url,
            model,
            system_prompt,
            max_tool_rounds,
            max_retries,
            retry_initial_delay_ms,
            retry_max_delay_ms,
            retry_multiplier,
            requests_per_second,
            timeout: Duration::from_secs(timeout_secs),
            connect_timeout: Duration::from_secs(connect_timeout_secs),
            max_output_retries,
            pool_max_idle_per_host,
            pool_idle_timeout: pool_idle_timeout_secs.map(Duration::from_secs),
            reasoning_effort,
            status_emitter: status_emitter_arc.clone(),
            model_fallback,
            provider_credentials: provider_creds,
            provider_qps: provider_qps_from_map(&qps_for_map),
            max_upload_bytes: max_upload_bytes.unwrap_or_else(files::default_max_upload_bytes),
        })
        .map_err(|e: ClientBuildError| PyRuntimeError::new_err(e.to_string()))?;

        let mut options = bootstrap.options;
        options.tool_mode = superglue::tools::ToolMode::parse(&tool_mode);
        options.tool_route_model = tool_route_model;
        options.condense_tool_messages = condense_tool_messages;
        options.aaak_tool_condensing = aaak_tool_condensing;
        options.summarize_context = superglue::context::SummarizeContextConfig {
            enabled: summarize_context_enabled,
            threshold: summarize_context_threshold,
            keep_recent: summarize_context_keep_recent,
            max_chars: 800_000,
            ..superglue::context::SummarizeContextConfig::default()
        };
        options.aaak_compression_enabled = aaak_compression_enabled;
        options.aaak_compression_model = aaak_compression_model;

        Ok(Self {
            options,
            registry: Arc::new(ToolRegistry::new()),
            hooks: Arc::new(HookRegistry::new()),
            guardrails: Arc::new(
                GuardrailRegistry::new().with_max_output_retries(max_output_retries),
            ),
            http: Arc::new(bootstrap.http),
            status_emitter: status_emitter_arc,
            max_upload_bytes: bootstrap.max_upload_bytes,
            mcp_sessions: Mutex::new(Vec::new()),
        })
    }

    pub(super) fn upload_file_impl(
        &self,
        py: Python<'_>,
        path: String,
        purpose: &str,
        provider: Option<String>,
    ) -> PyResult<PyUploadedFile> {
        let purpose = file_purpose_from_str(purpose)?;
        let provider_id = provider
            .as_deref()
            .and_then(provider_id_from_str)
            .or_else(|| Some(superglue::providers::parse_model_ref(&self.options.model).provider))
            .expect("model provider");
        let creds = superglue::chat::credentials_for(&self.options);
        let http = Arc::clone(&self.http);
        let max_upload_bytes = self.max_upload_bytes;
        let uploaded = py
            .detach(move || {
                runtime().block_on(files::upload_file(
                    &http,
                    &creds,
                    provider_id,
                    std::path::Path::new(&path),
                    purpose,
                    max_upload_bytes,
                ))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyUploadedFile {
            provider: uploaded.provider.to_string(),
            file_id: uploaded.file_id,
            filename: uploaded.filename,
            bytes: uploaded.bytes,
            purpose: uploaded.purpose.as_openai_str().to_string(),
        })
    }

    pub(super) fn message_with_file_bytes_impl(
        py: Python<'_>,
        filename: String,
        file_bytes: &[u8],
        text: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let msg = files::message_with_file_bytes(text.as_deref(), &filename, file_bytes);
        Ok(json_bridge::to_py(py, &msg)?.unbind())
    }

    pub(super) fn register_tool_impl(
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

    pub(super) fn register_hook_impl(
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

    pub(super) fn tools_registry_ptr_impl(&self) -> u64 {
        Arc::as_ptr(&self.registry) as u64
    }

    pub(super) fn hooks_registry_ptr_impl(&self) -> u64 {
        Arc::as_ptr(&self.hooks) as u64
    }

    pub(super) fn voice_connect_impl(
        &self,
        py: Python<'_>,
        config: Bound<'_, PyAny>,
        on_event: Py<PyAny>,
    ) -> PyResult<voice::PyVoiceSession> {
        voice::connect(
            py,
            superglue::chat::credentials_for(&self.options),
            config,
            on_event,
        )
    }

    pub(super) fn connect_mcp_stdio_impl(
        &self,
        py: Python<'_>,
        command: String,
        args: Option<Vec<String>>,
        env: Option<HashMap<String, String>>,
        prefix: Option<String>,
    ) -> PyResult<()> {
        let registry = Arc::clone(&self.registry);
        let session = py
            .detach(move || {
                runtime().block_on(async move {
                    let session = McpSession::connect_stdio(McpStdioConfig {
                        command,
                        args: args.unwrap_or_default(),
                        env,
                        label: prefix.clone(),
                    })
                    .await?;
                    session.register_tools(&registry, prefix.as_deref()).await?;
                    Ok::<_, superglue::mcp::McpError>(session)
                })
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        self.mcp_sessions.lock().unwrap().push(session);
        Ok(())
    }

    pub(super) fn connect_mcp_http_impl(
        &self,
        py: Python<'_>,
        url: String,
        prefix: Option<String>,
    ) -> PyResult<()> {
        let registry = Arc::clone(&self.registry);
        let session = py
            .detach(move || {
                runtime().block_on(async move {
                    let session = McpSession::connect_http(McpHttpConfig {
                        url,
                        label: prefix.clone(),
                        auth_header: None,
                        custom_headers: Default::default(),
                    })
                    .await?;
                    session.register_tools(&registry, prefix.as_deref()).await?;
                    Ok::<_, superglue::mcp::McpError>(session)
                })
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        self.mcp_sessions.lock().unwrap().push(session);
        Ok(())
    }
}
