use super::*;

impl OpenAiCompatProvider {
    pub(super) fn build_chat_meta(
        &self,
        ctx: &ProviderRequestContext<'_>,
    ) -> (
        String,
        Vec<(String, String)>,
        bool,
        String,
        super::super::rate_limit::RateLimitKey,
    ) {
        let uses_gateway = ctx.credentials.uses_gateway();
        let base_url = ctx.credentials.base_url_for(ctx.model_ref.provider);
        let url = join_base_url(&base_url, "/v1/chat/completions");
        let api_key = ctx
            .credentials
            .key_for(ctx.model_ref.provider)
            .unwrap_or_else(|err| panic!("credentials checked before build: {err}"));
        let auth = format!("Bearer {}", api_key.expose_secret());
        let mut headers = vec![
            ("Authorization".to_string(), auth),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        if !uses_gateway
            && ctx.model_ref.provider == ProviderId::Xai
            && let Some(key) = &ctx.options.prompt_cache_key
        {
            headers.push(("x-grok-conv-id".to_string(), key.clone()));
        }
        if !uses_gateway {
            append_client_request_id(
                self.provider,
                &mut headers,
                ctx.options.request_id.as_deref(),
            );
        }
        let wire_model = wire_model_id(ctx.model_ref, &base_url, ctx.model_ref.provider);
        let rate_limit_key = RateLimitKey {
            provider: ctx.model_ref.provider,
            key_id: api_key_id(&api_key),
        };
        (url, headers, uses_gateway, wire_model, rate_limit_key)
    }

    pub(super) fn prepare_chat_extra(
        &self,
        ctx: &ProviderRequestContext<'_>,
        uses_gateway: bool,
    ) -> ChatExtraPrep {
        let options = ctx.options;
        let reasoning_effort =
            resolve_reasoning_effort(self.provider, &ctx.model_ref.model, options, uses_gateway);

        let stream_options = if ctx.stream {
            Some(StreamOptions {
                include_usage: Some(true),
                include_obfuscation: None,
            })
        } else {
            None
        };

        let mut extra = HashMap::new();
        if self.supports_prompt_cache_key()
            && let Some(key) = &options.prompt_cache_key
        {
            extra.insert("prompt_cache_key".to_string(), json!(key));
        }
        if !uses_gateway && self.provider.exposes_generation_cost() {
            extra.insert("usage".to_string(), json!({ "include": true }));
        }
        if let Some(marker) = self.cache_control(ctx.model_ref, options) {
            extra.insert("cache_control".to_string(), encode_request_value(&marker));
        }
        let mut max_completion_tokens = options.max_completion_tokens;
        if !uses_gateway
            && self.provider.uses_legacy_max_tokens()
            && let Some(max) = max_completion_tokens.take()
        {
            extra.insert("max_tokens".to_string(), json!(max));
        }

        let sampling = supports_chat_sampling_params(&ctx.model_ref.model)
            && supports_chat_sampling_params(&ctx.model_ref.raw);

        (
            reasoning_effort,
            stream_options,
            extra,
            max_completion_tokens,
            sampling,
        )
    }

    /// OpenRouter caches Claude prompts only on request. The top-level marker
    /// moves the breakpoint to the last block and survives a gateway hop.
    pub(super) fn cache_control(
        &self,
        model_ref: &super::super::model_ref::ModelRef,
        options: &crate::chat::ChatOptions,
    ) -> Option<CacheControlRef> {
        let claude = model_ref
            .model
            .trim_start_matches('~')
            .starts_with("anthropic/");
        (self.provider == ProviderId::OpenRouter && claude && has_cached_blocks(options))
            .then_some(EPHEMERAL_CACHE_CONTROL)
    }

    pub(super) fn build_responses_meta(
        &self,
        model_ref: &super::super::model_ref::ModelRef,
        credentials: &super::super::credentials::ProviderCredentials,
        options: &crate::chat::ChatOptions,
    ) -> (
        String,
        Vec<(String, String)>,
        String,
        super::super::rate_limit::RateLimitKey,
    ) {
        let uses_gateway = credentials.uses_gateway();
        let base_url = credentials.base_url_for(model_ref.provider);
        let url = join_base_url(&base_url, "/v1/responses");
        let api_key = credentials
            .key_for(model_ref.provider)
            .unwrap_or_else(|err| panic!("credentials checked before build: {err}"));
        let auth = format!("Bearer {}", api_key.expose_secret());
        let mut headers = vec![
            ("Authorization".to_string(), auth),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        if !uses_gateway
            && model_ref.provider == ProviderId::Xai
            && let Some(key) = options.prompt_cache_key.as_ref()
        {
            headers.push(("x-grok-conv-id".to_string(), key.clone()));
        }
        if !uses_gateway {
            append_client_request_id(self.provider, &mut headers, options.request_id.as_deref());
        }
        let wire_model = wire_model_id(model_ref, &base_url, model_ref.provider);
        let rate_limit_key = RateLimitKey {
            provider: model_ref.provider,
            key_id: api_key_id(&api_key),
        };
        (url, headers, wire_model, rate_limit_key)
    }
}

pub(super) fn resolve_reasoning_effort(
    provider: ProviderId,
    model: &str,
    options: &crate::chat::ChatOptions,
    uses_gateway: bool,
) -> Option<String> {
    let effort = options.reasoning_effort.as_ref()?;
    normalize_reasoning_effort_str(model, effort).or_else(|| {
        (uses_gateway || provider.passthrough_reasoning_effort()).then(|| effort.clone())
    })
}

pub(super) fn append_client_request_id(
    provider: ProviderId,
    headers: &mut Vec<(String, String)>,
    request_id: Option<&str>,
) {
    if !provider.requires_client_request_id() {
        return;
    }
    let id = request_id
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    headers.push(("X-Client-Request-Id".to_string(), id));
}

pub(super) fn merge_extra_json(body: &mut Value, extra: &Value) {
    if let (Value::Object(body_map), Value::Object(extra_map)) = (body, extra) {
        for (k, v) in extra_map {
            body_map.insert(k.clone(), v.clone());
        }
    }
}
