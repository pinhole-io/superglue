use super::*;

/// POST via provider adapter and parse the normalized completion once.
pub(crate) async fn provider_chat_post_normalized(
    call: ProviderChatCall<'_>,
) -> Result<
    (
        crate::providers::NormalizedCompletion,
        crate::providers::ModelRef,
    ),
    ChatError,
> {
    let ProviderChatCall {
        http,
        credentials,
        messages,
        tool_specs,
        chat_tools,
        chat_tools_raw,
        options,
        request_id,
        round,
    } = call;
    let models = crate::fallback::effective_models(&options.model, options.model_fallback.as_ref());
    let default_policy = crate::fallback::FallbackPolicy::default();
    let policy = options
        .model_fallback
        .as_ref()
        .map(|c| &c.policy)
        .unwrap_or(&default_policy);

    let mut last_err = None;
    for (i, model_str) in models.iter().enumerate() {
        if i > 0 {
            crate::fallback::emit_model_fallback(
                options.status_emitter.as_ref(),
                request_id,
                &models[i - 1],
                model_str,
                round,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        credentials
            .key_for(model_ref.provider)
            .map_err(ChatError::Credentials)?;

        let provider = resolve_chat_provider(&model_ref, credentials)?;
        let ctx = crate::providers::ProviderRequestContext {
            model_ref: &model_ref,
            credentials,
            messages,
            tools: tool_specs,
            chat_tools,
            chat_tools_raw,
            stream: false,
            options,
        };
        let req = provider.build_chat_request_bytes(&ctx);
        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let params = oi_params(options);
        let llm = begin_llm(
            request_id,
            &model_ref.model,
            model_ref.provider.as_str(),
            messages,
            tool_specs,
            &params,
        );

        match post_json_bytes_raw_cancellable(
            http,
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
            options.cancel.as_ref(),
        )
        .await
        {
            Ok(bytes) => {
                let normalized = provider.parse_chat_response_bytes(&bytes).map_err(|e| {
                    let err_str = e.to_string();
                    llm.fail(&err_str);
                    if err_str.contains("no choices") {
                        ChatError::NoChoice
                    } else {
                        ChatError::Http(HttpError::InvalidJson(err_str))
                    }
                })?;
                finish_llm_chat_normalized(&llm, &model_ref, &normalized);
                return Ok((normalized, model_ref));
            }
            Err(e) => {
                llm.fail(&e.to_string());
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&e, policy)
                {
                    last_err = Some(e);
                    continue;
                }
                return Err(e);
            }
        }
    }
    Err(last_err.unwrap_or(ChatError::Http(HttpError::InvalidJson(
        "model fallback exhausted".into(),
    ))))
}

/// Open a streaming POST via provider adapter with per-model HTTP retries and optional fallback.
pub(crate) async fn provider_chat_stream(
    call: ProviderChatCall<'_>,
) -> Result<
    (
        impl futures_util::Stream<Item = Result<bytes::Bytes, HttpError>> + Send + use<>,
        crate::providers::ModelRef,
    ),
    ChatError,
> {
    let ProviderChatCall {
        http,
        credentials,
        messages,
        tool_specs,
        chat_tools,
        chat_tools_raw,
        options,
        request_id,
        round,
    } = call;
    let models = crate::fallback::effective_models(&options.model, options.model_fallback.as_ref());
    let default_policy = crate::fallback::FallbackPolicy::default();
    let policy = options
        .model_fallback
        .as_ref()
        .map(|c| &c.policy)
        .unwrap_or(&default_policy);

    let mut last_err = None;
    for (i, model_str) in models.iter().enumerate() {
        if i > 0 {
            crate::fallback::emit_model_fallback(
                options.status_emitter.as_ref(),
                request_id,
                &models[i - 1],
                model_str,
                round,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        credentials
            .key_for(model_ref.provider)
            .map_err(ChatError::Credentials)?;

        let provider = resolve_chat_provider(&model_ref, credentials)?;
        let ctx = crate::providers::ProviderRequestContext {
            model_ref: &model_ref,
            credentials,
            messages,
            tools: tool_specs,
            chat_tools,
            chat_tools_raw,
            stream: true,
            options,
        };
        let req = provider.build_chat_request_bytes(&ctx);
        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();

        if let Some(token) = options.cancel.as_ref()
            && token.is_cancelled()
        {
            return Err(ChatError::Cancelled);
        }

        match http
            .post_json_bytes_stream_with_headers(
                &req.url,
                req.body,
                &header_refs,
                Some(req.rate_limit_key),
            )
            .await
        {
            Ok(stream) => return Ok((stream, model_ref)),
            Err(e) => {
                let chat_err = ChatError::Http(e);
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&chat_err, policy)
                {
                    last_err = Some(chat_err);
                    continue;
                }
                return Err(chat_err);
            }
        }
    }
    Err(last_err.unwrap_or(ChatError::Http(HttpError::InvalidJson(
        "model fallback exhausted".into(),
    ))))
}

/// POST via provider adapter returning raw JSON response bytes without building a `Value` DOM.
#[cfg(feature = "gateway")]
pub(crate) async fn provider_chat_post_raw(
    call: ProviderChatCall<'_>,
    stream: bool,
) -> Result<(bytes::Bytes, crate::providers::ModelRef), ChatError> {
    let ProviderChatCall {
        http,
        credentials,
        messages,
        tool_specs,
        chat_tools,
        chat_tools_raw,
        options,
        request_id,
        round,
    } = call;
    let models = crate::fallback::effective_models(&options.model, options.model_fallback.as_ref());
    let default_policy = crate::fallback::FallbackPolicy::default();
    let policy = options
        .model_fallback
        .as_ref()
        .map(|c| &c.policy)
        .unwrap_or(&default_policy);

    let mut last_err = None;
    for (i, model_str) in models.iter().enumerate() {
        if i > 0 {
            crate::fallback::emit_model_fallback(
                options.status_emitter.as_ref(),
                request_id,
                &models[i - 1],
                model_str,
                round,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        credentials
            .key_for(model_ref.provider)
            .map_err(ChatError::Credentials)?;

        let provider = resolve_chat_provider(&model_ref, credentials)?;
        let ctx = crate::providers::ProviderRequestContext {
            model_ref: &model_ref,
            credentials,
            messages,
            tools: tool_specs,
            chat_tools,
            chat_tools_raw,
            stream,
            options,
        };
        let req = provider.build_chat_request_bytes(&ctx);
        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let params = oi_params(options);
        let llm = begin_llm(
            request_id,
            &model_ref.model,
            model_ref.provider.as_str(),
            messages,
            tool_specs,
            &params,
        );

        match post_json_bytes_raw_cancellable(
            http,
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
            options.cancel.as_ref(),
        )
        .await
        {
            Ok(bytes) => {
                finish_llm_chat_bytes(&llm, provider.as_ref(), &model_ref, &bytes);
                return Ok((bytes, model_ref));
            }
            Err(e) => {
                llm.fail(&e.to_string());
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&e, policy)
                {
                    last_err = Some(e);
                    continue;
                }
                return Err(e);
            }
        }
    }
    Err(last_err.unwrap_or(ChatError::Http(HttpError::InvalidJson(
        "model fallback exhausted".into(),
    ))))
}

/// Gateway-facing wrapper around [`provider_chat_post`].
#[cfg(feature = "gateway")]
pub async fn proxy_chat_post(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    tool_specs: Option<&[crate::tools::ToolSpec]>,
    options: &ChatOptions,
    request_id: &str,
) -> Result<(Value, crate::providers::ModelRef), ChatError> {
    provider_chat_post(
        ProviderChatCall {
            http,
            credentials,
            messages,
            tool_specs,
            chat_tools: None,
            chat_tools_raw: None,
            options,
            request_id,
            round: 1,
        },
        false,
    )
    .await
}

/// Gateway-facing raw-bytes wrapper around [`provider_chat_post_raw`].
#[cfg(feature = "gateway")]
pub(crate) async fn proxy_chat_post_bytes(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    tool_specs: Option<&[crate::tools::ToolSpec]>,
    options: &ChatOptions,
    request_id: &str,
) -> Result<(bytes::Bytes, crate::providers::ModelRef), ChatError> {
    provider_chat_post_raw(
        ProviderChatCall {
            http,
            credentials,
            messages,
            tool_specs,
            chat_tools: None,
            chat_tools_raw: None,
            options,
            request_id,
            round: 1,
        },
        false,
    )
    .await
}

/// Gateway-facing wrapper around [`provider_chat_stream`].
#[cfg(feature = "gateway")]
pub async fn proxy_chat_stream(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    tool_specs: Option<&[crate::tools::ToolSpec]>,
    options: &ChatOptions,
    request_id: &str,
) -> Result<
    (
        impl futures_util::Stream<Item = Result<bytes::Bytes, HttpError>> + Send + use<>,
        crate::providers::ModelRef,
    ),
    ChatError,
> {
    provider_chat_stream(ProviderChatCall {
        http,
        credentials,
        messages,
        tool_specs,
        chat_tools: None,
        chat_tools_raw: None,
        options,
        request_id,
        round: 1,
    })
    .await
}
