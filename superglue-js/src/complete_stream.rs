use super::*;

#[napi]
impl Client {
    /// Complete one turn and return a JSON object that matches `schema`.
    ///
    /// `schema` is `{ name, schema, description?, strict? }`.
    /// A bad schema fails before any provider call. A bad object retries once.
    #[napi]
    pub async fn complete_object(
        &self,
        user_message: String,
        #[napi(ts_arg_type = "Record<string, unknown>")] schema: Value,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<Value> {
        let format: superglue::openai::JsonSchemaFormat = serde_json::from_value(schema)
            .map_err(|_| Error::from_reason("object schema is invalid"))?;
        let http = effective_http(&self.inner.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.inner.registry);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);
        let options = finalize_call_options(&self.inner.options, request_id, reasoning_effort);
        let object = superglue::structured::complete_object(
            &http,
            &registry,
            &hooks,
            &guardrails,
            &user_message,
            &format,
            &options,
        )
        .await
        .map_err(|err| Error::from_reason(err.to_string()))?;
        Ok(object.value)
    }

    #[napi]
    pub async fn complete(
        &self,
        user_message: String,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<CompletionOutcomeJs> {
        let messages = vec![ChatMessage::text("user", user_message)];
        let http = effective_http(&self.inner.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.inner.registry);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);
        let options = finalize_call_options(&self.inner.options, request_id, reasoning_effort);

        let outcome =
            complete_with_tools(&http, &registry, &hooks, &guardrails, messages, &options)
                .await
                .map_err(|e| Error::from_reason(e.to_string()))?;
        completion_outcome_to_js(outcome)
    }

    /// gluellm-compatible alias for [`Client::complete`].
    #[napi]
    pub async fn response(
        &self,
        user_message: String,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<CompletionOutcomeJs> {
        self.complete(
            user_message,
            timeout_secs,
            connect_timeout_secs,
            request_id,
            reasoning_effort,
        )
        .await
    }

    #[napi]
    pub async fn complete_messages(
        &self,
        messages: Value,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<CompletionOutcomeJs> {
        let rust_messages = chat_messages_from_value(messages)?;
        let http = effective_http(&self.inner.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.inner.registry);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);
        let options = finalize_call_options(&self.inner.options, request_id, reasoning_effort);

        let outcome = complete_with_tools(
            &http,
            &registry,
            &hooks,
            &guardrails,
            rust_messages,
            &options,
        )
        .await
        .map_err(|e| Error::from_reason(e.to_string()))?;
        completion_outcome_to_js(outcome)
    }

    #[napi]
    pub async fn stream(
        &self,
        user_message: String,
        on_token: ThreadsafeFunction<String, ()>,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<StreamOutcomeJs> {
        let messages = vec![ChatMessage::text("user", user_message)];
        let http = effective_http(&self.inner.http, timeout_secs, connect_timeout_secs)?;
        let options = finalize_call_options(&self.inner.options, request_id, reasoning_effort);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);
        let registry = Arc::clone(&self.inner.registry);
        let has_tools = !registry.is_empty().await;

        let on_delta = move |delta: String| {
            let _ = on_token.call(Ok(delta), ThreadsafeFunctionCallMode::NonBlocking);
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

        let outcome = stream_result.map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(stream_outcome_to_js(outcome))
    }

    #[napi]
    pub async fn complete_response(
        &self,
        user_message: String,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<ResponseOutcomeJs> {
        let http = effective_http(&self.inner.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.inner.registry);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);
        let options = finalize_call_options(&self.inner.options, request_id, reasoning_effort);
        let outcome = complete_response_with_tools(
            &http,
            &registry,
            &hooks,
            &guardrails,
            user_message,
            &options,
        )
        .await
        .map_err(|e| Error::from_reason(e.to_string()))?;
        let usage = outcome.usage.as_ref().map(superglue::usage_to_json);
        Ok(ResponseOutcomeJs {
            id: outcome.id,
            content: outcome.content,
            rounds: outcome.rounds,
            usage,
            request_id: outcome.request_id,
            model_used: outcome.model_used,
        })
    }

    #[napi]
    pub async fn stream_response(
        &self,
        user_message: String,
        on_token: ThreadsafeFunction<String, ()>,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
    ) -> Result<ResponseStreamOutcomeJs> {
        let http = effective_http(&self.inner.http, timeout_secs, connect_timeout_secs)?;
        let mut options = self.inner.options.clone();
        options.request_id = request_id;
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);

        let on_delta = move |delta: String| {
            let _ = on_token.call(Ok(delta), ThreadsafeFunctionCallMode::NonBlocking);
        };

        let stream_result =
            stream_response_api(&http, &hooks, &guardrails, user_message, &options, on_delta).await;

        let outcome = stream_result.map_err(|e| Error::from_reason(e.to_string()))?;
        let usage = outcome.usage.as_ref().map(superglue::usage_to_json);
        Ok(ResponseStreamOutcomeJs {
            id: outcome.id,
            content: outcome.content,
            usage,
            request_id: outcome.request_id,
            model_used: outcome.model_used,
        })
    }
}

#[napi]
impl JsAgentEngine {
    #[napi]
    pub async fn stream(
        &self,
        user_message: String,
        on_token: ThreadsafeFunction<String, ()>,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
    ) -> Result<StreamOutcomeJs> {
        let http = effective_http(&self.http, timeout_secs, connect_timeout_secs)?;
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);
        let opts = finalize_call_options(&self.base_options, request_id, None);
        let spec = self.spec.clone();

        let on_delta = move |delta: String| {
            let _ = on_token.call(Ok(delta), ThreadsafeFunctionCallMode::NonBlocking);
        };

        let engine = SgAgentEngine::new(spec)
            .with_hooks(hooks)
            .with_guardrails(guardrails);
        let stream_result = engine.stream(&http, user_message, &opts, on_delta).await;

        let outcome = stream_result.map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(stream_outcome_to_js(outcome))
    }
}
