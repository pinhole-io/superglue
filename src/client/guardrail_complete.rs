use super::*;

impl Client {
    /// Register a custom guardrail on input and/or output stages.
    pub async fn register_guardrail(
        &self,
        stages: &[GuardrailStage],
        name: impl Into<String>,
        handler: Arc<dyn GuardrailHandler>,
    ) {
        let name = name.into();
        let guardrails = Arc::clone(&self.inner.guardrails);
        for stage in stages {
            let config = GuardrailConfig {
                name: name.clone(),
                handler: Arc::clone(&handler),
            };
            match stage {
                GuardrailStage::Input => guardrails.add_input(config).await,
                GuardrailStage::Output => guardrails.add_output(config).await,
            }
        }
    }

    /// Built-in regex blocklist guardrail.
    pub async fn add_blocklist_guardrail(
        &self,
        patterns: &[String],
        action: BlocklistAction,
        stages: &[GuardrailStage],
        name: impl Into<String>,
    ) -> Result<(), regex::Error> {
        let patterns_ref: Vec<&str> = patterns.iter().map(|s| s.as_str()).collect();
        let name = name.into();
        let guardrails = Arc::clone(&self.inner.guardrails);

        if stages.contains(&GuardrailStage::Input) {
            guardrails
                .add_input(GuardrailConfig {
                    name: name.clone(),
                    handler: Arc::new(
                        BlocklistGuardrail::new(&patterns_ref, action)?
                            .for_stages(vec![GuardrailStage::Input]),
                    ),
                })
                .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            guardrails
                .add_output(GuardrailConfig {
                    name,
                    handler: Arc::new(
                        BlocklistGuardrail::new(&patterns_ref, action)?
                            .for_stages(vec![GuardrailStage::Output]),
                    ),
                })
                .await;
        }
        Ok(())
    }

    /// Built-in max-length guardrail.
    pub async fn add_max_length_guardrail(
        &self,
        max_input: Option<usize>,
        max_output: Option<usize>,
        strategy: LengthStrategy,
        name: impl Into<String>,
    ) {
        let name = name.into();
        let handler: Arc<dyn GuardrailHandler> =
            Arc::new(MaxLengthGuardrail::new(max_input, max_output, strategy));
        let guardrails = Arc::clone(&self.inner.guardrails);
        if max_input.is_some() {
            guardrails
                .add_input(GuardrailConfig {
                    name: name.clone(),
                    handler: Arc::clone(&handler),
                })
                .await;
        }
        if max_output.is_some() {
            guardrails
                .add_output(GuardrailConfig { name, handler })
                .await;
        }
    }

    /// Built-in PII redaction guardrail.
    pub async fn add_pii_guardrail(&self, stages: &[GuardrailStage], name: impl Into<String>) {
        let name = name.into();
        let guardrails = Arc::clone(&self.inner.guardrails);
        if stages.contains(&GuardrailStage::Input) {
            guardrails
                .add_input(GuardrailConfig {
                    name: name.clone(),
                    handler: Arc::new(
                        PiiRedactGuardrail::new().for_stages(vec![GuardrailStage::Input]),
                    ),
                })
                .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            guardrails
                .add_output(GuardrailConfig {
                    name,
                    handler: Arc::new(
                        PiiRedactGuardrail::new().for_stages(vec![GuardrailStage::Output]),
                    ),
                })
                .await;
        }
    }

    /// Single-turn completion with an optional user message.
    pub async fn complete(
        &self,
        user_message: impl Into<String>,
        call: CallOptions,
    ) -> Result<CompletionOutcome, ChatError> {
        let messages = vec![ChatMessage::text("user", user_message.into())];
        self.complete_messages(messages, call).await
    }

    /// Completion with a caller-supplied message list.
    pub async fn complete_messages(
        &self,
        messages: Vec<ChatMessage>,
        call: CallOptions,
    ) -> Result<CompletionOutcome, ChatError> {
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let mut options = finalize_call_options(&self.inner.options, &call);
        attach_transition_log(&self.inner, &mut options);
        self.ensure_audit_ready().await;
        let started_at_ms = now_ms();
        let result = complete_with_tools(
            &http,
            &self.inner.registry,
            &self.inner.hooks,
            &self.inner.guardrails,
            messages,
            &options,
        )
        .await;
        record_chat_audit(&self.inner, &result, &options, started_at_ms).await;
        result
    }

    /// Complete one turn and return a JSON object that matches `schema`.
    ///
    /// A bad schema returns before any provider call. A bad object retries once.
    pub async fn complete_object(
        &self,
        user_message: impl Into<String>,
        schema: crate::openai::JsonSchemaFormat,
        call: CallOptions,
    ) -> Result<crate::structured::ObjectOutcome, ChatError> {
        let user_message = user_message.into();
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let mut options = finalize_call_options(&self.inner.options, &call);
        attach_transition_log(&self.inner, &mut options);
        self.ensure_audit_ready().await;
        let started_at_ms = now_ms();
        let result = crate::structured::complete_object(
            &http,
            &self.inner.registry,
            &self.inner.hooks,
            &self.inner.guardrails,
            &user_message,
            &schema,
            &options,
        )
        .await;
        match &result {
            Ok(object) => {
                record_chat_audit(
                    &self.inner,
                    &Ok(object.outcome.clone()),
                    &options,
                    started_at_ms,
                )
                .await;
            }
            Err(err) => {
                record_audit_failure(&self.inner, &options, crate::chat::chat_error_class(err))
                    .await;
            }
        }
        result
    }

    /// Stream a completion; `on_delta` receives each content token.
    pub async fn stream<F>(
        &self,
        user_message: impl Into<String>,
        call: CallOptions,
        on_delta: F,
    ) -> Result<StreamOutcome, ChatError>
    where
        F: FnMut(String) + Send,
    {
        let messages = vec![ChatMessage::text("user", user_message.into())];
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let options = finalize_call_options(&self.inner.options, &call);
        let specs = self.inner.registry.list_specs().await;
        if specs.is_empty() {
            stream_complete(
                &http,
                &self.inner.hooks,
                &self.inner.guardrails,
                messages,
                &options,
                on_delta,
            )
            .await
        } else {
            let out = stream_complete_with_tools(
                &http,
                &self.inner.registry,
                &self.inner.hooks,
                &self.inner.guardrails,
                messages,
                &options,
                StreamCallbacks::new(on_delta, |_| {}),
            )
            .await?;
            Ok(StreamOutcome {
                content: out.content,
                finish_reason: out.finish_reason,
                usage: out.usage,
                request_id: out.request_id,
            })
        }
    }

    /// Upload a file to the provider Files API (or prepare inline metadata for Anthropic).
    pub async fn upload_file(
        &self,
        path: impl AsRef<std::path::Path>,
        purpose: crate::files::FilePurpose,
        provider: Option<crate::providers::ProviderId>,
    ) -> Result<crate::files::UploadedFile, crate::files::FileError> {
        let creds = crate::chat::credentials_for(&self.inner.options);
        let provider = provider.unwrap_or_else(|| {
            crate::providers::parse_model_ref(&self.inner.options.model).provider
        });
        crate::files::upload_file(
            &self.inner.http,
            &creds,
            provider,
            path.as_ref(),
            purpose,
            self.inner.max_upload_bytes,
        )
        .await
    }

    /// Build a user message with inline file bytes for chat.
    #[must_use]
    pub fn message_with_file_bytes(
        text: Option<&str>,
        filename: &str,
        bytes: &[u8],
    ) -> ChatMessage {
        crate::files::message_with_file_bytes(text, filename, bytes)
    }

    /// Non-streaming completion via the OpenAI Responses API (`/v1/responses`).
    pub async fn complete_response(
        &self,
        user_message: impl Into<String>,
        call: CallOptions,
    ) -> Result<ResponseOutcome, ResponseError> {
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let mut options = finalize_call_options(&self.inner.options, &call);
        attach_transition_log(&self.inner, &mut options);
        self.ensure_audit_ready().await;
        let started_at_ms = now_ms();
        let result = complete_response_with_tools(
            &http,
            &self.inner.registry,
            &self.inner.hooks,
            &self.inner.guardrails,
            user_message,
            &options,
        )
        .await;
        if let Some(audit) = self.inner.audit.as_ref() {
            match &result {
                Ok(outcome) => {
                    audit
                        .recorder
                        .record_response_completion(outcome, &options, started_at_ms)
                        .await;
                }
                Err(error) => {
                    record_audit_failure(&self.inner, &options, response_error_class(error)).await;
                }
            }
        }
        result
    }

    /// Stream a Responses API completion; `on_delta` receives text token deltas.
    pub async fn stream_response<F>(
        &self,
        user_message: impl Into<String>,
        call: CallOptions,
        on_delta: F,
    ) -> Result<ResponseStreamOutcome, ResponseError>
    where
        F: FnMut(String) + Send,
    {
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let options = finalize_call_options(&self.inner.options, &call);
        stream_response_api(
            &http,
            &self.inner.hooks,
            &self.inner.guardrails,
            user_message,
            &options,
            on_delta,
        )
        .await
    }

    /// Register a TypeSafe System One guardrail. Fail-closed on upstream errors.
    pub async fn add_typesafe_guardrail(
        &self,
        stages: &[GuardrailStage],
        name: impl Into<String>,
        policy: crate::systemone::TypeSafeGuardrailPolicy,
    ) {
        let credentials = crate::chat::credentials_for(&self.inner.options);
        let handler = Arc::new(crate::systemone::TypeSafeGuardrail::new(
            Arc::clone(&self.inner.http),
            credentials,
            policy,
        ));
        self.register_guardrail(stages, name, handler).await;
    }

    /// Start a multi-turn conversation backed by this client.
    #[must_use]
    pub fn conversation(&self) -> ClientConversation {
        ClientConversation {
            inner: Arc::clone(&self.inner),
            conversation: Conversation::new(),
        }
    }

    pub(super) async fn ensure_audit_ready(&self) {
        ensure_client_audit_ready(&self.inner).await;
    }
}
