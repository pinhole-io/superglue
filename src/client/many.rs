use super::*;

impl ClientBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Build a [`Client`].
    ///
    /// # Errors
    ///
    /// Returns [`ClientBuildError`] if `api_key` is missing or the HTTP client fails to construct.
    pub fn build(self) -> Result<Client, ClientBuildError> {
        let bootstrap = bootstrap_from_parts(BindingBootstrapConfig {
            api_key: self
                .api_key
                .filter(|k| !k.is_empty())
                .ok_or(ClientBuildError::MissingApiKey)?,
            base_url: self.base_url,
            model: self.model,
            system_prompt: self.system_prompt,
            max_tool_rounds: self.max_tool_rounds,
            max_retries: self.max_retries,
            retry_initial_delay_ms: self.retry_initial_delay_ms,
            retry_max_delay_ms: self.retry_max_delay_ms,
            retry_multiplier: self.retry_multiplier,
            requests_per_second: self.requests_per_second,
            timeout: self.timeout,
            connect_timeout: self.connect_timeout,
            max_output_retries: self.max_output_retries,
            pool_max_idle_per_host: self.pool_max_idle_per_host,
            pool_idle_timeout: self.pool_idle_timeout,
            reasoning_effort: self.reasoning_effort,
            status_emitter: self.status_emitter,
            model_fallback: self.model_fallback,
            provider_credentials: self.provider_credentials,
            provider_qps: self.provider_qps,
            max_upload_bytes: self.max_upload_bytes,
        })?;
        let max_output_retries = self.max_output_retries;
        let mut options = bootstrap.options;
        options.tool_mode = self.tool_mode;
        options.tool_route_model = self.tool_route_model;
        options.code_limits = self.code_limits;
        options.condense_tool_messages = self.condense_tool_messages;
        options.aaak_tool_condensing = self.aaak_tool_condensing;
        options.summarize_context = self.summarize_context;
        options.aaak_compression_enabled = self.aaak_compression_enabled;
        options.aaak_compression_model = self.aaak_compression_model;
        if let Some(max_chars) = self.tool_result_max_chars {
            options.tool_result_max_chars = max_chars;
        }

        let audit = self.audit_store.map(|store| ClientAudit {
            recorder: Arc::new(RunRecorder::new(store)),
            ready: tokio::sync::OnceCell::new(),
        });

        Ok(Client {
            inner: Arc::new(ClientInner {
                options,
                registry: Arc::new(ToolRegistry::new()),
                hooks: Arc::new(HookRegistry::new()),
                guardrails: Arc::new(
                    GuardrailRegistry::new().with_max_output_retries(max_output_retries),
                ),
                http: Arc::new(bootstrap.http),
                max_upload_bytes: bootstrap.max_upload_bytes,
                audit,
                #[cfg(feature = "mcp")]
                mcp_sessions: Mutex::new(Vec::new()),
            }),
        })
    }
}

impl Client {
    /// Generate vectors for multiple inputs with an OpenAI-compatible embedding model.
    pub async fn embed_many(
        &self,
        model: impl Into<String>,
        inputs: Vec<String>,
        dimensions: Option<usize>,
    ) -> Result<crate::embeddings::EmbeddingOutcome, crate::embeddings::EmbedError> {
        let credentials = crate::chat::credentials_for(&self.inner.options);
        crate::embeddings::embed(
            &self.inner.http,
            &credentials,
            crate::embeddings::EmbeddingRequest {
                model: model.into(),
                input: crate::embeddings::EmbeddingInput::Texts(inputs),
                dimensions,
            },
        )
        .await
    }
}
