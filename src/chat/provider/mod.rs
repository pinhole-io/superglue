//! Provider HTTP calls for one chat round.

use serde_json::Value;

use crate::cancel::CancellationToken;
use crate::hooks::{HookContext, HookStage};
use crate::http::{Error as HttpError, HttpClient};
use crate::openai::{ChatMessage, MessageContent, ToolCall};
use crate::proto;

use super::error::*;
use super::options::*;

mod chat;
mod observation;

#[cfg(feature = "gateway")]
pub(crate) use chat::proxy_chat_post_bytes;
pub(crate) use chat::{provider_chat_post_normalized, provider_chat_stream};
#[cfg(feature = "gateway")]
pub use chat::{proxy_chat_post, proxy_chat_stream};
pub(crate) use observation::{http_error_type, observation_hook_ctx};

/// Perform one HTTP JSON POST with pre-serialized bytes, honouring an optional cancellation token.
pub(crate) async fn post_json_bytes_cancellable(
    http: &HttpClient,
    url: &str,
    body: bytes::Bytes,
    headers: &[(&str, &str)],
    rate_limit_key: Option<crate::providers::RateLimitKey>,
    cancel: Option<&CancellationToken>,
) -> Result<Value, ChatError> {
    if let Some(token) = cancel {
        tokio::select! {
            biased;
            _ = token.cancelled() => Err(ChatError::Cancelled),
            result = http.post_json_bytes_with_headers(url, body, headers, rate_limit_key) => Ok(result?),
        }
    } else {
        Ok(http
            .post_json_bytes_with_headers(url, body, headers, rate_limit_key)
            .await?)
    }
}

/// Perform one HTTP JSON POST with pre-serialized bytes and return raw response bytes.
pub(crate) async fn post_json_bytes_raw_cancellable(
    http: &HttpClient,
    url: &str,
    body: bytes::Bytes,
    headers: &[(&str, &str)],
    rate_limit_key: Option<crate::providers::RateLimitKey>,
    cancel: Option<&CancellationToken>,
) -> Result<bytes::Bytes, ChatError> {
    if let Some(token) = cancel {
        tokio::select! {
            biased;
            _ = token.cancelled() => Err(ChatError::Cancelled),
            result = http.post_json_bytes_raw_with_headers(url, body, headers, rate_limit_key) => Ok(result?),
        }
    } else {
        Ok(http
            .post_json_bytes_raw_with_headers(url, body, headers, rate_limit_key)
            .await?)
    }
}

pub(crate) fn last_user_text(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .and_then(|message| message.content.as_ref())
        .map(MessageContent::text_for_summary)
        .unwrap_or_default()
}

pub(crate) fn oi_params(
    options: &ChatOptions,
) -> crate::telemetry::openinference::InvocationParams<'_> {
    crate::telemetry::openinference::InvocationParams {
        temperature: options.temperature,
        top_p: options.top_p,
        max_completion_tokens: options.max_completion_tokens,
        reasoning_effort: options.reasoning_effort.as_deref(),
        seed: options.seed,
    }
}

pub(crate) fn finish_llm_chat_normalized(
    llm: &crate::telemetry::openinference::LlmSpan,
    model_ref: &crate::providers::ModelRef,
    normalized: &crate::providers::NormalizedCompletion,
) {
    #[cfg(feature = "otlp")]
    {
        let output = ChatMessage {
            role: "assistant".to_string(),
            content: normalized.content.clone().map(MessageContent::Text),
            tool_calls: if normalized.tool_calls.is_empty() {
                None
            } else {
                Some(normalized.tool_calls.clone())
            },
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };
        llm.finish(&crate::telemetry::openinference::LlmFinish {
            model_name: &model_ref.model,
            provider: model_ref.provider.as_str(),
            finish_reason: normalized.finish_reason.as_deref(),
            usage: normalized.usage.as_ref(),
            output: &output,
        });
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, model_ref, normalized);
    }
}

#[cfg(feature = "gateway")]
pub(crate) fn finish_llm_chat(
    llm: &crate::telemetry::openinference::LlmSpan,
    provider: &dyn crate::providers::LlmProvider,
    model_ref: &crate::providers::ModelRef,
    body: &Value,
) {
    #[cfg(feature = "otlp")]
    {
        if crate::telemetry::openinference::is_otlp_active() {
            match provider.parse_chat_response(body) {
                Ok(normalized) => finish_llm_chat_normalized(llm, model_ref, &normalized),
                Err(err) => llm.fail(&err.to_string()),
            }
        }
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, provider, model_ref, body);
    }
}

#[cfg(feature = "gateway")]
pub(crate) fn finish_llm_chat_bytes(
    llm: &crate::telemetry::openinference::LlmSpan,
    provider: &dyn crate::providers::LlmProvider,
    model_ref: &crate::providers::ModelRef,
    bytes: &[u8],
) {
    #[cfg(feature = "otlp")]
    {
        if crate::telemetry::openinference::is_otlp_active() {
            match provider.parse_chat_response_bytes(bytes) {
                Ok(normalized) => finish_llm_chat_normalized(llm, model_ref, &normalized),
                Err(err) => llm.fail(&err.to_string()),
            }
        }
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, provider, model_ref, bytes);
    }
}

pub(crate) fn finish_llm_round(
    llm: &crate::telemetry::openinference::LlmSpan,
    model_ref: &crate::providers::ModelRef,
    content: &str,
    tool_calls: &[ToolCall],
    finish_reason: Option<&str>,
    usage: Option<&proto::Usage>,
) {
    #[cfg(feature = "otlp")]
    {
        let output = ChatMessage {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(MessageContent::Text(content.to_string()))
            },
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls.to_vec())
            },
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };
        llm.finish(&crate::telemetry::openinference::LlmFinish {
            model_name: &model_ref.model,
            provider: model_ref.provider.as_str(),
            finish_reason,
            usage,
            output: &output,
        });
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, model_ref, content, tool_calls, finish_reason, usage);
    }
}

pub(crate) fn begin_llm<'a>(
    session_id: &'a str,
    model_name: &'a str,
    provider: &'a str,
    messages: &'a [ChatMessage],
    tools: Option<&'a [crate::tools::ToolSpec]>,
    params: &'a crate::telemetry::openinference::InvocationParams<'a>,
) -> crate::telemetry::openinference::LlmSpan {
    crate::telemetry::openinference::LlmSpan::begin_chat(
        &crate::telemetry::openinference::LlmStart {
            session_id,
            model_name,
            provider,
            messages,
            tools,
            params,
        },
    )
}

/// Borrowed inputs for one provider chat round.
pub(crate) struct ProviderChatCall<'a> {
    pub http: &'a HttpClient,
    pub credentials: &'a crate::providers::ProviderCredentials,
    pub messages: &'a [ChatMessage],
    pub tool_specs: Option<&'a [crate::tools::ToolSpec]>,
    pub chat_tools: Option<&'a [crate::openai::ChatTool]>,
    pub chat_tools_raw: Option<&'a serde_json::value::RawValue>,
    pub options: &'a ChatOptions,
    pub request_id: &'a str,
    pub round: u32,
}

/// POST via provider adapter with per-model HTTP retries and optional model fallback chain.
#[cfg(feature = "gateway")]
pub(crate) async fn provider_chat_post(
    call: ProviderChatCall<'_>,
    stream: bool,
) -> Result<(Value, crate::providers::ModelRef), ChatError> {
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

        match post_json_bytes_cancellable(
            http,
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
            options.cancel.as_ref(),
        )
        .await
        {
            Ok(v) => {
                finish_llm_chat(&llm, provider.as_ref(), &model_ref, &v);
                return Ok((v, model_ref));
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
