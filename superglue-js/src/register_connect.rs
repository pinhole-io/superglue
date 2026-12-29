use super::*;

#[napi]
impl Client {
    /// Register a tool: `callback` receives JSON args and returns a JSON object (or Promise of).
    #[napi]
    pub async fn register_tool(
        &self,
        name: String,
        description: String,
        parameters: Value,
        callback: JsonCallback,
        static_tool: Option<bool>,
    ) -> Result<()> {
        let spec = ToolSpec {
            name,
            description: Some(description),
            parameters_schema: parameters,
            static_tool: static_tool.unwrap_or(false),
        };
        let tool = Arc::new(JsDictTool { spec, callback }) as Arc<dyn Tool>;
        self.inner
            .registry
            .register(tool)
            .await
            .map_err(tool_error_to_napi)
    }

    #[napi]
    pub async fn register_hook(
        &self,
        stage: String,
        handler: JsonCallback,
        #[napi(ts_arg_type = "string | undefined")] name: Option<String>,
        error_strategy: Option<String>,
    ) -> Result<()> {
        let hook_stage = stage.parse::<HookStage>().map_err(|_| {
            Error::from_reason(format!(
                "invalid stage {stage:?}; expected pre_completion, post_completion, pre_tool, post_tool, on_retry, pre_batch_item, post_batch_item"
            ))
        })?;
        let strategy = error_strategy
            .as_deref()
            .unwrap_or("skip")
            .parse::<HookErrorStrategy>()
            .map_err(|_| {
                Error::from_reason("invalid error_strategy; expected 'skip' or 'abort'".to_string())
            })?;
        let js_hook = JsHook {
            callback: handler,
            name: name.clone().unwrap_or_else(|| "hook".to_string()),
        };
        let config = HookConfig {
            name: name.unwrap_or_else(|| "hook".to_string()),
            error_strategy: strategy,
            handler: Arc::new(js_hook),
        };
        self.inner.hooks.add(hook_stage, config).await;
        Ok(())
    }

    #[napi(js_name = "toolsRegistryPtr")]
    pub fn tools_registry_ptr(&self) -> i64 {
        Arc::as_ptr(&self.inner.registry) as i64
    }

    #[napi(js_name = "hooksRegistryPtr")]
    pub fn hooks_registry_ptr(&self) -> i64 {
        Arc::as_ptr(&self.inner.hooks) as i64
    }

    /// Open a realtime voice session with this client's credentials.
    ///
    /// `config` holds `provider` (`"openai"` or `"xai"`), `model`, `voice`, `instructions`,
    /// `sample_rate`, `server_vad`, `base_url`, and `tools`. It never holds an API key.
    /// OpenAI needs a realtime `model`. `onEvent` receives `{ event, audio }`.
    #[napi]
    pub async fn voice_connect(
        &self,
        #[napi(ts_arg_type = "Record<string, unknown>")] config: Value,
        on_event: ThreadsafeFunction<VoiceEventJs, ()>,
    ) -> Result<VoiceSession> {
        voice::connect(
            superglue::chat::credentials_for(&self.inner.options),
            config,
            on_event,
        )
        .await
    }

    #[napi]
    pub async fn system_one(
        &self,
        #[napi(ts_arg_type = "unknown")] state: Value,
        #[napi(ts_arg_type = "Record<string, unknown>")] questions: Value,
        model: Option<String>,
    ) -> Result<Value> {
        let request = superglue::systemone::request_from_parts(state, questions, model)
            .map_err(|e| Error::from_reason(e.to_string()))?;
        let creds = superglue::chat::credentials_for(&self.inner.options);
        let response = superglue::systemone::system_one(&self.inner.http, &creds, request)
            .await
            .map_err(|e| Error::from_reason(e.to_string()))?;
        serde_json::to_value(response).map_err(|e| Error::from_reason(e.to_string()))
    }

    /// Evaluate `input` with the OpenAI Decisions API.
    ///
    /// `questions` is a list of `{ type, name, instructions }`.
    /// A question type is `predicate`, `choice`, or `score`.
    #[napi]
    pub async fn decisions(
        &self,
        #[napi(ts_arg_type = "unknown")] input: Value,
        #[napi(ts_arg_type = "Array<Record<string, unknown>>")] questions: Value,
        model: Option<String>,
    ) -> Result<Value> {
        let request = superglue::decisions::request_from_parts(input, questions, model)
            .map_err(|e| Error::from_reason(e.to_string()))?;
        let creds = superglue::chat::credentials_for(&self.inner.options);
        let response = superglue::decisions::decisions(&self.inner.http, &creds, request)
            .await
            .map_err(|e| Error::from_reason(e.to_string()))?;
        serde_json::to_value(response).map_err(|e| Error::from_reason(e.to_string()))
    }

    /// Run a judge config and return the mapped verdict.
    ///
    /// `config` names the questions, the thresholds, and each output value.
    /// `items` supplies `{ id, options?, levels? }` for a repeat template.
    #[napi]
    pub async fn judge(
        &self,
        #[napi(ts_arg_type = "Record<string, unknown>")] config: Value,
        #[napi(ts_arg_type = "unknown")] state: Value,
        #[napi(ts_arg_type = "Array<Record<string, unknown>> | undefined | null")] items: Option<
            Value,
        >,
    ) -> Result<Value> {
        let config: superglue::judge::JudgeConfig = serde_json::from_value(config)
            .map_err(|_| Error::from_reason("judge config is invalid"))?;
        config
            .validate()
            .map_err(|err| Error::from_reason(err.to_string()))?;
        let state: superglue::systemone::State = serde_json::from_value(state)
            .map_err(|_| Error::from_reason("judge state is invalid"))?;
        let items = match items {
            None => Vec::new(),
            Some(value) if value.is_null() => Vec::new(),
            Some(value) => serde_json::from_value(value)
                .map_err(|_| Error::from_reason("judge items are invalid"))?,
        };
        let creds = superglue::chat::credentials_for(&self.inner.options);
        let verdict = superglue::judge::run(
            &self.inner.http,
            &creds,
            &config,
            superglue::judge::JudgeInput { state, items },
            superglue::judge::JudgeOverrides::default(),
        )
        .await
        .map_err(|err| Error::from_reason(err.to_string()))?;
        serde_json::to_value(verdict).map_err(|err| Error::from_reason(err.to_string()))
    }

    /// Run a graph spec and return the JSON value at the output path.
    #[napi]
    pub async fn run_graph(
        &self,
        #[napi(ts_arg_type = "Record<string, unknown>")] spec: Value,
        #[napi(ts_arg_type = "Record<string, unknown>")] input: Value,
    ) -> Result<Value> {
        let spec = superglue::graph::GraphSpec::from_value(spec)
            .map_err(|err| Error::from_reason(err.to_string()))?;
        let graph = superglue::graph::Graph::from_spec(spec)
            .map_err(|err| Error::from_reason(err.to_string()))?;
        let client = superglue::Client::from_parts(
            self.inner.options.clone(),
            Arc::clone(&self.inner.registry),
            Arc::clone(&self.inner.hooks),
            Arc::clone(&self.inner.guardrails),
            Arc::clone(&self.inner.http),
        );
        client
            .run_graph(&graph, input)
            .await
            .map_err(|err| Error::from_reason(err.to_string()))
    }

    /// Run a graph and return `{ value, mermaid }`.
    ///
    /// `mermaid` is a flowchart of this run. A solid arrow was followed.
    /// A dotted arrow was not. The text does not include prompts or written values.
    #[napi]
    pub async fn run_graph_traced(
        &self,
        #[napi(ts_arg_type = "Record<string, unknown>")] spec: Value,
        #[napi(ts_arg_type = "Record<string, unknown>")] input: Value,
    ) -> Result<Value> {
        let spec = superglue::graph::GraphSpec::from_value(spec)
            .map_err(|err| Error::from_reason(err.to_string()))?;
        let graph = superglue::graph::Graph::from_spec(spec)
            .map_err(|err| Error::from_reason(err.to_string()))?;
        let client = superglue::Client::from_parts(
            self.inner.options.clone(),
            Arc::clone(&self.inner.registry),
            Arc::clone(&self.inner.hooks),
            Arc::clone(&self.inner.guardrails),
            Arc::clone(&self.inner.http),
        );
        let run = client
            .run_graph_traced(&graph, input)
            .await
            .map_err(|err| Error::from_reason(err.to_string()))?;
        Ok(json!({
            "value": run.value(),
            "mermaid": run.mermaid(),
        }))
    }

    /// Transcribe audio bytes. The key comes from the provider environment variable.
    ///
    /// `filename` is a plain file name. A path is rejected.
    /// `provider` is `xai` (default), `openai`, or `groq`.
    /// The result is `{provider, model, text, words}`.
    #[napi]
    pub async fn transcribe(
        &self,
        filename: String,
        audio: Buffer,
        provider: Option<String>,
    ) -> Result<Value> {
        let provider = provider.unwrap_or_else(|| "xai".to_string());
        let creds = superglue::providers::ProviderCredentials::from_env();
        superglue::audio::transcribe_value(
            &self.inner.http,
            &creds,
            &provider,
            &filename,
            audio.to_vec(),
        )
        .await
        .map_err(|err| Error::from_reason(err.to_string()))
    }

    #[napi]
    pub async fn connect_mcp_stdio(
        &self,
        command: String,
        args: Option<Vec<String>>,
        env: Option<HashMap<String, String>>,
        prefix: Option<String>,
    ) -> Result<()> {
        let registry = Arc::clone(&self.inner.registry);
        let session = McpSession::connect_stdio(McpStdioConfig {
            command,
            args: args.unwrap_or_default(),
            env,
            label: prefix.clone(),
        })
        .await
        .map_err(|e| Error::from_reason(e.to_string()))?;
        session
            .register_tools(&registry, prefix.as_deref())
            .await
            .map_err(|e| Error::from_reason(e.to_string()))?;
        self.inner.mcp_sessions.lock().unwrap().push(session);
        Ok(())
    }

    #[napi]
    pub async fn connect_mcp_http(&self, url: String, prefix: Option<String>) -> Result<()> {
        let registry = Arc::clone(&self.inner.registry);
        let session = McpSession::connect_http(McpHttpConfig {
            url,
            label: prefix.clone(),
            auth_header: None,
            custom_headers: Default::default(),
        })
        .await
        .map_err(|e| Error::from_reason(e.to_string()))?;
        session
            .register_tools(&registry, prefix.as_deref())
            .await
            .map_err(|e| Error::from_reason(e.to_string()))?;
        self.inner.mcp_sessions.lock().unwrap().push(session);
        Ok(())
    }
}

#[napi]
impl JsAgentEngine {
    #[napi]
    pub async fn register_tool(
        &self,
        name: String,
        description: String,
        parameters: Value,
        callback: JsonCallback,
        static_tool: Option<bool>,
    ) -> Result<()> {
        let spec = ToolSpec {
            name,
            description: Some(description),
            parameters_schema: parameters,
            static_tool: static_tool.unwrap_or(false),
        };
        let tool = Arc::new(JsDictTool { spec, callback }) as Arc<dyn Tool>;
        self.registry
            .register(tool)
            .await
            .map_err(tool_error_to_napi)
    }

    #[napi]
    pub async fn register_hook(
        &self,
        stage: String,
        handler: JsonCallback,
        name: Option<String>,
        error_strategy: Option<String>,
    ) -> Result<()> {
        let hook_stage = stage
            .parse::<HookStage>()
            .map_err(|_| Error::from_reason(format!("invalid stage {stage:?}")))?;
        let strategy = error_strategy
            .as_deref()
            .unwrap_or("skip")
            .parse::<HookErrorStrategy>()
            .map_err(|_| Error::from_reason("invalid error_strategy".to_string()))?;
        let js_hook = JsHook {
            callback: handler,
            name: name.clone().unwrap_or_else(|| "hook".to_string()),
        };
        let config = HookConfig {
            name: name.unwrap_or_else(|| "hook".to_string()),
            error_strategy: strategy,
            handler: Arc::new(js_hook),
        };
        self.hooks.add(hook_stage, config).await;
        Ok(())
    }
}
