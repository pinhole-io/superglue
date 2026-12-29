use super::*;

impl Client {
    #[cfg(feature = "mcp")]
    /// Connect an MCP server over stdio and register its tools into this client's registry.
    pub async fn connect_mcp_stdio(
        &self,
        command: impl Into<String>,
        args: Vec<String>,
        env: Option<std::collections::HashMap<String, String>>,
        prefix: Option<String>,
    ) -> Result<Arc<crate::mcp::McpSession>, crate::mcp::McpError> {
        let session = crate::mcp::McpSession::connect_stdio(crate::mcp::McpStdioConfig {
            command: command.into(),
            args,
            env,
            label: prefix.clone(),
        })
        .await?;
        session
            .register_tools(&self.inner.registry, prefix.as_deref())
            .await?;
        self.inner
            .mcp_sessions
            .lock()
            .await
            .push(Arc::clone(&session));
        Ok(session)
    }

    #[cfg(feature = "mcp")]
    /// Connect an MCP server over streamable HTTP and register its tools.
    pub async fn connect_mcp_http(
        &self,
        url: impl Into<String>,
        prefix: Option<String>,
    ) -> Result<Arc<crate::mcp::McpSession>, crate::mcp::McpError> {
        let session = crate::mcp::McpSession::connect_http(crate::mcp::McpHttpConfig {
            url: url.into(),
            label: prefix.clone(),
            auth_header: None,
            custom_headers: HashMap::new(),
        })
        .await?;
        session
            .register_tools(&self.inner.registry, prefix.as_deref())
            .await?;
        self.inner
            .mcp_sessions
            .lock()
            .await
            .push(Arc::clone(&session));
        Ok(session)
    }

    #[cfg(feature = "mcp")]
    /// Close an MCP session and remove it from the client's tracked list.
    pub async fn close_mcp(
        &self,
        session: Arc<crate::mcp::McpSession>,
    ) -> Result<(), crate::mcp::McpError> {
        session.close().await?;
        self.inner
            .mcp_sessions
            .lock()
            .await
            .retain(|s| !Arc::ptr_eq(s, &session));
        Ok(())
    }

    /// Run many prompts concurrently.
    pub async fn batch(
        &self,
        requests: Vec<BatchRequest>,
        config: BatchConfig,
    ) -> Result<BatchResponse, BatchError> {
        let http = if config.timeout.is_some() || config.connect_timeout.is_some() {
            effective_http(&self.inner.http, config.timeout, config.connect_timeout)
                .map_err(|e| BatchError::Internal(e.to_string()))?
        } else {
            Arc::clone(&self.inner.http)
        };
        batch_complete(
            http,
            Arc::clone(&self.inner.registry),
            Arc::clone(&self.inner.hooks),
            Arc::clone(&self.inner.guardrails),
            requests,
            &self.inner.options,
            config,
        )
        .await
    }

    /// Run an agent spec against a user message.
    pub async fn run_agent(
        &self,
        spec: AgentSpec,
        user_message: impl Into<String>,
        call: CallOptions,
    ) -> Result<CompletionOutcome, ChatError> {
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let registry = Arc::clone(&self.inner.registry);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);

        let mut opts = finalize_call_options(&self.inner.options, &call);
        if !spec.model.is_empty() {
            opts.model = spec.model.clone();
        }
        opts.max_tool_rounds = spec.max_tool_rounds;
        if let Some(re) = &spec.reasoning_effort {
            opts.reasoning_effort = Some(re.clone());
        }
        opts.request_id = call.request_id;
        attach_transition_log(&self.inner, &mut opts);

        self.ensure_audit_ready().await;
        let started_at_ms = now_ms();

        let engine = AgentEngine::new(spec)
            .with_hooks(hooks)
            .with_guardrails(guardrails);

        let result = engine.run(&http, &registry, user_message, &opts).await;
        record_chat_audit(&self.inner, &result, &opts, started_at_ms).await;
        result
    }

    /// Run `graph` with `input`. `input` is a JSON object.
    ///
    /// The run checks [`ChatOptions::cancel`] between waves. An in-flight node
    /// finishes with that call. A cancelled token stops the next wave.
    pub async fn run_graph(&self, graph: &Graph, input: Value) -> Result<Value, GraphError> {
        graph.execute_value(self, input, 0).await
    }

    /// Run `graph` and return the output plus a Mermaid flowchart of the run.
    ///
    /// The flowchart names each node and whether it ran.
    /// A solid arrow was followed. A dotted arrow was not.
    /// Route labels are the spec check, not the value the node wrote.
    pub async fn run_graph_traced(
        &self,
        graph: &Graph,
        input: Value,
    ) -> Result<GraphRun, GraphError> {
        graph.execute(self, input, 0).await
    }

    pub(crate) fn is_graph_cancelled(&self) -> bool {
        self.inner
            .options
            .cancel
            .as_ref()
            .is_some_and(|token| token.is_cancelled())
    }
}
