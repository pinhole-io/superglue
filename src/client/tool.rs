use super::*;

impl ClientBuilder {
    pub fn max_tool_rounds(mut self, n: u32) -> Self {
        self.max_tool_rounds = n;
        self
    }

    pub fn max_retries(mut self, n: u32) -> Self {
        self.max_retries = n;
        self
    }

    pub fn retry_initial_delay_ms(mut self, ms: u64) -> Self {
        self.retry_initial_delay_ms = ms;
        self
    }

    pub fn retry_max_delay_ms(mut self, ms: u64) -> Self {
        self.retry_max_delay_ms = ms;
        self
    }

    pub fn retry_multiplier(mut self, m: f64) -> Self {
        self.retry_multiplier = m;
        self
    }

    /// Set API key for a specific provider (overrides env for that provider).
    pub fn api_key_for(
        mut self,
        provider: crate::providers::ProviderId,
        key: impl Into<String>,
    ) -> Self {
        let mut creds = self.provider_credentials.unwrap_or_else(|| {
            let mut c = crate::providers::ProviderCredentials::from_env();
            c.replace_openai_key_from_constructor(
                self.api_key.as_deref().unwrap_or(""),
                Some(&self.base_url),
            );
            c
        });
        creds.insert_key(provider, key);
        self.provider_credentials = Some(creds);
        self
    }

    /// Set base URL for a specific provider (overrides the default).
    pub fn base_url_for(
        mut self,
        provider: crate::providers::ProviderId,
        url: impl Into<String>,
    ) -> Self {
        let mut creds = self.provider_credentials.unwrap_or_else(|| {
            let mut c = crate::providers::ProviderCredentials::from_env();
            c.replace_openai_key_from_constructor(
                self.api_key.as_deref().unwrap_or(""),
                Some(&self.base_url),
            );
            c
        });
        creds.insert_base_url(provider, url);
        self.provider_credentials = Some(creds);
        self
    }

    /// Per-provider default QPS when a new API-key bucket is created.
    pub fn requests_per_second_for(
        mut self,
        provider: crate::providers::ProviderId,
        qps: u32,
    ) -> Self {
        self.provider_qps.insert(provider, qps);
        self
    }

    pub fn max_upload_bytes(mut self, bytes: usize) -> Self {
        self.max_upload_bytes = bytes;
        self
    }

    pub fn requests_per_second(mut self, qps: u32) -> Self {
        self.requests_per_second = Some(qps);
        self
    }

    pub fn timeout(mut self, d: Duration) -> Self {
        self.timeout = d;
        self
    }

    pub fn connect_timeout(mut self, d: Duration) -> Self {
        self.connect_timeout = d;
        self
    }

    pub fn max_output_retries(mut self, n: u32) -> Self {
        self.max_output_retries = n;
        self
    }

    pub fn pool_max_idle_per_host(mut self, n: usize) -> Self {
        self.pool_max_idle_per_host = n;
        self
    }

    pub fn pool_idle_timeout(mut self, d: Duration) -> Self {
        self.pool_idle_timeout = Some(d);
        self
    }

    pub fn reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    pub fn status_emitter(mut self, emitter: Arc<StatusEmitter>) -> Self {
        self.status_emitter = Some(emitter);
        self
    }

    /// Tool exposure mode (`standard`, `dynamic`, or `code`).
    pub fn tool_mode(mut self, mode: ToolMode) -> Self {
        self.tool_mode = mode;
        self
    }

    pub fn tool_route_model(mut self, model: impl Into<String>) -> Self {
        self.tool_route_model = Some(model.into());
        self
    }

    pub fn code_limits(mut self, limits: CodeLimits) -> Self {
        self.code_limits = limits;
        self
    }

    pub fn condense_tool_messages(mut self, enabled: bool) -> Self {
        self.condense_tool_messages = enabled;
        self
    }

    pub fn aaak_tool_condensing(mut self, enabled: bool) -> Self {
        self.aaak_tool_condensing = enabled;
        self
    }

    pub fn summarize_context(mut self, config: SummarizeContextConfig) -> Self {
        self.summarize_context = config;
        self
    }

    pub fn aaak_compression_enabled(mut self, enabled: bool) -> Self {
        self.aaak_compression_enabled = enabled;
        self
    }

    pub fn aaak_compression_model(mut self, model: impl Into<String>) -> Self {
        self.aaak_compression_model = Some(model.into());
        self
    }

    pub fn tool_result_max_chars(mut self, max_chars: usize) -> Self {
        self.tool_result_max_chars = Some(max_chars);
        self
    }

    /// Ordered model fallback chain (primary first). Applied after per-request HTTP retries.
    pub fn model_fallback_chain(
        mut self,
        models: Vec<String>,
        policy: Option<FallbackPolicy>,
    ) -> Self {
        let chain = match policy {
            Some(p) => ModelFallbackChain::new(models).with_policy(p),
            None => ModelFallbackChain::new(models),
        };
        self.model_fallback = Some(chain);
        self
    }

    /// Attach an audit store. Unary chat and Responses turns are recorded automatically.
    ///
    /// Each loop step is appended while the turn runs, so a crashed turn can resume.
    pub fn audit(mut self, store: Arc<dyn AuditStore>) -> Self {
        self.audit_store = Some(store);
        self
    }
}

impl Client {
    /// Build a client from handles a binding already owns.
    ///
    /// The graph runner uses this so a binding can run a spec on its own
    /// tools, hooks, and guardrails. Audit stays empty. The binding records
    /// audit on its own complete path.
    #[must_use]
    pub fn from_parts(
        options: ChatOptions,
        registry: Arc<ToolRegistry>,
        hooks: Arc<HookRegistry>,
        guardrails: Arc<GuardrailRegistry>,
        http: Arc<HttpClient>,
    ) -> Self {
        Self {
            inner: Arc::new(ClientInner {
                options,
                registry,
                hooks,
                guardrails,
                http,
                max_upload_bytes: crate::files::default_max_upload_bytes(),
                audit: None,
                #[cfg(feature = "mcp")]
                mcp_sessions: Mutex::new(Vec::new()),
            }),
        }
    }

    #[must_use]
    pub fn builder() -> ClientBuilder {
        ClientBuilder::new()
    }

    /// Build from `OPENAI_API_KEY`, `OPENAI_MODEL`, and `OPENAI_BASE_URL`.
    ///
    /// # Errors
    ///
    /// Returns [`ClientBuildError`] if the API key is unset or the client fails to construct.
    pub fn from_env() -> Result<Self, ClientBuildError> {
        let api_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
        let model = std::env::var("OPENAI_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());
        let base_url =
            std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| DEFAULT_BASE_URL.to_string());
        Client::builder()
            .api_key(api_key)
            .model(model)
            .base_url(base_url)
            .build()
    }

    /// Register a tool implementation.
    pub async fn register_tool(
        &self,
        tool: Arc<dyn Tool>,
    ) -> Result<(), crate::tools::ToolInvokeError> {
        self.inner.registry.register(tool).await
    }

    /// Register a lifecycle hook.
    pub async fn register_hook(&self, stage: HookStage, config: HookConfig) {
        self.inner.hooks.add(stage, config).await;
    }

    pub(crate) async fn invoke_tool(
        &self,
        name: &str,
        arguments: Value,
    ) -> Result<Value, ToolInvokeError> {
        self.inner.registry.invoke(name, arguments).await
    }

    /// Evaluate `request` with TypeSafe System One.
    pub async fn system_one(
        &self,
        request: crate::systemone::SystemOneRequest,
    ) -> Result<crate::systemone::SystemOneResponse, crate::systemone::SystemOneError> {
        let credentials = crate::chat::credentials_for(&self.inner.options);
        crate::systemone::system_one(&self.inner.http, &credentials, request).await
    }

    /// Evaluate `request` with the OpenAI Decisions API.
    pub async fn decisions(
        &self,
        request: crate::decisions::DecisionRequest,
    ) -> Result<crate::decisions::DecisionResponse, crate::decisions::DecisionError> {
        let credentials = crate::chat::credentials_for(&self.inner.options);
        crate::decisions::decisions(&self.inner.http, &credentials, request).await
    }

    /// Run `config` against `input` and return the mapped verdict.
    pub async fn judge(
        &self,
        config: &crate::judge::JudgeConfig,
        input: crate::judge::JudgeInput,
    ) -> Result<crate::judge::Verdict, crate::judge::JudgeError> {
        let credentials = crate::chat::credentials_for(&self.inner.options);
        crate::judge::run(
            &self.inner.http,
            &credentials,
            config,
            input,
            crate::judge::JudgeOverrides::default(),
        )
        .await
    }

    /// Generate one vector with an embedding model.
    pub async fn embed(
        &self,
        model: impl Into<String>,
        input: impl Into<String>,
        dimensions: Option<usize>,
    ) -> Result<crate::embeddings::EmbeddingOutcome, crate::embeddings::EmbedError> {
        let credentials = crate::chat::credentials_for(&self.inner.options);
        crate::embeddings::embed(
            &self.inner.http,
            &credentials,
            crate::embeddings::EmbeddingRequest {
                model: model.into(),
                input: crate::embeddings::EmbeddingInput::Text(input.into()),
                dimensions,
            },
        )
        .await
    }
}
