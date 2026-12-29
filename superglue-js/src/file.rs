use super::*;

#[napi]
impl Client {
    #[napi(constructor)]
    pub fn new(
        api_key: String,
        #[napi(ts_arg_type = "string | undefined")] model: Option<String>,
        init: Option<ClientInit>,
        status_emitter: Option<&StatusEmitterJs>,
    ) -> Result<Self> {
        let init = init.unwrap_or_default();
        let base_url = init.base_url;
        let system_prompt = init.system_prompt;
        let max_tool_rounds = init.max_tool_rounds;
        let max_retries = init.max_retries;
        let retry_initial_delay_ms = init.retry_initial_delay_ms;
        let retry_max_delay_ms = init.retry_max_delay_ms;
        let retry_multiplier = init.retry_multiplier;
        let requests_per_second = init.requests_per_second;
        let timeout_secs = init.timeout_secs;
        let connect_timeout_secs = init.connect_timeout_secs;
        let max_output_retries = init.max_output_retries;
        let pool_max_idle_per_host = init.pool_max_idle_per_host;
        let pool_idle_timeout_secs = init.pool_idle_timeout_secs;
        let reasoning_effort = init.reasoning_effort;
        let model_fallback_models = init.model_fallback_models;
        let api_keys = init.api_keys;
        let requests_per_second_for = init.requests_per_second_for;
        let max_upload_bytes = init.max_upload_bytes;
        let tool_mode = init.tool_mode;
        let tool_route_model = init.tool_route_model;
        let condense_tool_messages = init.condense_tool_messages;
        let aaak_tool_condensing = init.aaak_tool_condensing;
        let summarize_context_enabled = init.summarize_context_enabled;
        let summarize_context_threshold = init.summarize_context_threshold;
        let summarize_context_keep_recent = init.summarize_context_keep_recent;
        let aaak_compression_enabled = init.aaak_compression_enabled;
        let aaak_compression_model = init.aaak_compression_model;
        let max_retries = max_retries.unwrap_or(3);
        let retry_initial_delay_ms = retry_initial_delay_ms.unwrap_or(1000);
        let retry_max_delay_ms = retry_max_delay_ms.unwrap_or(6000);
        let retry_multiplier = retry_multiplier.unwrap_or(3.0);
        let max_output_retries = max_output_retries.unwrap_or(3);
        let status_emitter_arc = status_emitter.map(|e| Arc::clone(&e.inner));
        let model_fallback = model_fallback_models.and_then(|models| {
            if models.is_empty() {
                None
            } else {
                Some(ModelFallbackChain::new(models))
            }
        });
        let provider_creds = api_keys
            .filter(|m| !m.is_empty())
            .map(|m| provider_credentials_from_map(&m));

        let bootstrap = bootstrap_from_parts(BindingBootstrapConfig {
            api_key,
            base_url: base_url.unwrap_or_else(|| "https://api.openai.com".to_string()),
            model: model.unwrap_or_else(|| "gpt-5.4-nano-2026-03-17-mini".to_string()),
            system_prompt,
            max_tool_rounds: max_tool_rounds.unwrap_or(16),
            max_retries,
            retry_initial_delay_ms: u64::from(retry_initial_delay_ms),
            retry_max_delay_ms: u64::from(retry_max_delay_ms),
            retry_multiplier,
            requests_per_second,
            timeout: Duration::from_secs(timeout_secs.unwrap_or(60).max(0) as u64),
            connect_timeout: Duration::from_secs(connect_timeout_secs.unwrap_or(30).max(0) as u64),
            max_output_retries,
            pool_max_idle_per_host: pool_max_idle_per_host.unwrap_or(50) as usize,
            pool_idle_timeout: pool_idle_timeout_secs.map(|s| Duration::from_secs(s.max(0) as u64)),
            reasoning_effort,
            status_emitter: status_emitter_arc,
            model_fallback,
            provider_credentials: provider_creds,
            provider_qps: provider_qps_from_map(&requests_per_second_for.unwrap_or_default()),
            max_upload_bytes: max_upload_bytes
                .map(|b| b as usize)
                .unwrap_or_else(files::default_max_upload_bytes),
        })
        .map_err(|e: ClientBuildError| Error::from_reason(e.to_string()))?;

        let mut options = bootstrap.options;
        options.tool_mode = tool_mode
            .as_deref()
            .map(superglue::tools::ToolMode::parse)
            .unwrap_or_default();
        options.tool_route_model = tool_route_model;
        options.condense_tool_messages = condense_tool_messages.unwrap_or(false);
        options.aaak_tool_condensing = aaak_tool_condensing.unwrap_or(false);
        options.summarize_context = superglue::context::SummarizeContextConfig {
            enabled: summarize_context_enabled.unwrap_or(false),
            threshold: summarize_context_threshold.unwrap_or(20) as usize,
            keep_recent: summarize_context_keep_recent.unwrap_or(12) as usize,
            max_chars: 800_000,
            ..superglue::context::SummarizeContextConfig::default()
        };
        options.aaak_compression_enabled = aaak_compression_enabled.unwrap_or(false);
        options.aaak_compression_model = aaak_compression_model;

        Ok(Self {
            inner: Arc::new(ClientState {
                options,
                registry: Arc::new(ToolRegistry::new()),
                hooks: Arc::new(HookRegistry::new()),
                guardrails: Arc::new(
                    GuardrailRegistry::new().with_max_output_retries(max_output_retries),
                ),
                http: Arc::new(bootstrap.http),
                max_upload_bytes: bootstrap.max_upload_bytes,
                mcp_sessions: Mutex::new(Vec::new()),
            }),
        })
    }

    #[napi]
    pub async fn upload_file(
        &self,
        path: String,
        purpose: Option<String>,
        provider: Option<String>,
    ) -> Result<UploadedFileJs> {
        let purpose = file_purpose_from_str(purpose.as_deref().unwrap_or("user_data"))?;
        let provider_id = provider
            .as_deref()
            .and_then(provider_id_from_str)
            .unwrap_or_else(|| {
                superglue::providers::parse_model_ref(&self.inner.options.model).provider
            });
        let creds = superglue::chat::credentials_for(&self.inner.options);
        let uploaded = files::upload_file(
            &self.inner.http,
            &creds,
            provider_id,
            std::path::Path::new(&path),
            purpose,
            self.inner.max_upload_bytes,
        )
        .await
        .map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(UploadedFileJs {
            provider: uploaded.provider.to_string(),
            file_id: uploaded.file_id,
            filename: uploaded.filename,
            bytes: uploaded.bytes as u32,
            purpose: uploaded.purpose.as_openai_str().to_string(),
        })
    }

    #[napi]
    pub fn message_with_file_bytes(
        filename: String,
        file_bytes: Buffer,
        text: Option<String>,
    ) -> Result<Value> {
        let msg = files::message_with_file_bytes(text.as_deref(), &filename, file_bytes.as_ref());
        serde_json::to_value(msg).map_err(|e| Error::from_reason(e.to_string()))
    }

    #[napi]
    pub async fn batch(
        &self,
        requests: Vec<BatchRequestJs>,
        max_concurrent: Option<u32>,
        error_strategy: Option<String>,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
    ) -> Result<BatchResponseJs> {
        let strategy = error_strategy
            .as_deref()
            .unwrap_or("continue")
            .parse::<ErrorStrategy>()
            .map_err(|_| {
                Error::from_reason(
                    "invalid error_strategy; expected 'continue', 'skip', or 'fail_fast'"
                        .to_string(),
                )
            })?;

        let batch_requests: Vec<BatchRequest> = requests
            .into_iter()
            .map(|r| {
                let mut br = BatchRequest::new(r.prompt);
                br.id = r.id;
                br.system_prompt = r.system_prompt;
                br
            })
            .collect();

        let config = BatchConfig {
            max_concurrent: max_concurrent.unwrap_or(5) as usize,
            error_strategy: strategy,
            timeout: timeout_secs.map(|s| Duration::from_secs(s.max(0) as u64)),
            connect_timeout: connect_timeout_secs.map(|s| Duration::from_secs(s.max(0) as u64)),
            cancel: None,
        };

        let http = Arc::clone(&self.inner.http);
        let registry = Arc::clone(&self.inner.registry);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);
        let options = self.inner.options.clone();

        let response = batch_complete(
            http,
            registry,
            hooks,
            guardrails,
            batch_requests,
            &options,
            config,
        )
        .await
        .map_err(|e| Error::from_reason(e.to_string()))?;

        let results: Vec<BatchResultJs> = response
            .results
            .into_iter()
            .map(|r| {
                let usage = r.usage.as_ref().map(superglue::usage_to_json);
                BatchResultJs {
                    id: r.id,
                    success: r.success,
                    content: r.content,
                    error: r.error,
                    rounds: r.rounds,
                    usage,
                    elapsed_secs: r.elapsed_secs,
                }
            })
            .collect();

        let total_usage = response.total_usage.as_ref().map(superglue::usage_to_json);

        Ok(BatchResponseJs {
            total_requests: response.total_requests as u32,
            successful: response.successful as u32,
            failed: response.failed as u32,
            elapsed_secs: response.elapsed_secs,
            total_usage,
            results,
        })
    }
}

#[napi]
impl JsAgentEngine {
    #[napi(constructor)]
    pub fn new(
        spec: &AgentSpecJs,
        api_key: String,
        init: Option<AgentEngineInit>,
        status_emitter: Option<&StatusEmitterJs>,
    ) -> Result<Self> {
        let init = init.unwrap_or_default();
        let base_url = init.base_url;
        let model = init.model;
        let max_retries = init.max_retries;
        let retry_initial_delay_ms = init.retry_initial_delay_ms;
        let retry_max_delay_ms = init.retry_max_delay_ms;
        let retry_multiplier = init.retry_multiplier;
        let requests_per_second = init.requests_per_second;
        let timeout_secs = init.timeout_secs;
        let connect_timeout_secs = init.connect_timeout_secs;
        let pool_max_idle_per_host = init.pool_max_idle_per_host;
        let pool_idle_timeout_secs = init.pool_idle_timeout_secs;
        let reasoning_effort = init.reasoning_effort;
        let max_retries = max_retries.unwrap_or(3);
        let cfg = ClientConfig {
            retry: RetryPolicy {
                max_retries,
                initial_interval_ms: u64::from(retry_initial_delay_ms.unwrap_or(1000)),
                max_interval_ms: u64::from(retry_max_delay_ms.unwrap_or(6000)),
                multiplier: retry_multiplier.unwrap_or(3.0),
            },
            quota_per_second: requests_per_second.and_then(NonZeroU32::new),
            timeout: Duration::from_secs(timeout_secs.unwrap_or(60).max(0) as u64),
            connect_timeout: Duration::from_secs(connect_timeout_secs.unwrap_or(30).max(0) as u64),
            pool_max_idle_per_host: pool_max_idle_per_host.unwrap_or(50) as usize,
            pool_idle_timeout: pool_idle_timeout_secs.map(|s| Duration::from_secs(s.max(0) as u64)),
            ..ClientConfig::default()
        };
        let http = HttpClient::new(cfg).map_err(|e| Error::from_reason(e.to_string()))?;

        let effective_model = if spec.inner.model.is_empty() {
            model.unwrap_or_else(|| "gpt-5.4-nano-2026-03-17-mini".to_string())
        } else {
            spec.inner.model.clone()
        };

        let guardrails = Arc::new(
            GuardrailRegistry::new().with_max_output_retries(spec.inner.max_output_retries),
        );

        let status_emitter_arc = status_emitter.map(|e| Arc::clone(&e.inner));
        let effective_reasoning = reasoning_effort.or_else(|| spec.inner.reasoning_effort.clone());
        let mut base_options = ChatOptions::new(
            base_url.as_deref().unwrap_or("https://api.openai.com"),
            api_key,
            effective_model,
        );
        base_options.reasoning_effort = effective_reasoning;
        base_options.status_emitter = status_emitter_arc;

        Ok(Self {
            spec: spec.inner.clone(),
            base_options,
            registry: Arc::new(ToolRegistry::new()),
            hooks: Arc::new(HookRegistry::new()),
            guardrails,
            http: Arc::new(http),
        })
    }

    #[napi]
    pub async fn run(
        &self,
        user_message: String,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
    ) -> Result<CompletionOutcomeJs> {
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.registry);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);

        let engine = SgAgentEngine::new(self.spec.clone())
            .with_hooks(hooks)
            .with_guardrails(guardrails);

        let opts = finalize_call_options(&self.base_options, request_id, None);

        let outcome = engine
            .run(&http, &registry, user_message, &opts)
            .await
            .map_err(|e| Error::from_reason(e.to_string()))?;
        completion_outcome_to_js(outcome)
    }
}
