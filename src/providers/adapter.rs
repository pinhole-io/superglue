//! Provider adapter trait and normalized completion types.

use serde_json::Value;

use crate::openai::{ChatMessage, ToolCall};
use crate::proto;
use crate::tools::ToolSpec;

use super::credentials::ProviderCredentials;
use super::model_ref::ModelRef;
use super::provider_id::ProviderId;
use super::rate_limit::RateLimitKey;

/// Unified completion result across providers.
#[derive(Debug, Clone)]
pub struct NormalizedCompletion {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<proto::Usage>,
    pub finish_reason: Option<String>,
    /// Provider-native stop reason when different from OpenAI finish_reason.
    pub stop_reason: Option<String>,
    /// Provider-native assistant blocks for round-trip (e.g. Anthropic thinking).
    pub provider_blocks: Option<Vec<Value>>,
}

/// Result of one streamed LLM round (before tool dispatch).
#[derive(Debug, Clone)]
pub struct StreamRoundOutcome {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub usage: Option<proto::Usage>,
    /// Provider-native assistant blocks for round-trip (e.g. Anthropic thinking).
    pub provider_blocks: Option<Vec<Value>>,
}

#[derive(Debug, Clone)]
pub struct ProviderRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
    pub rate_limit_key: RateLimitKey,
    pub model_ref: ModelRef,
    pub bare_model: String,
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ProviderRequestBytes {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: bytes::Bytes,
    pub rate_limit_key: RateLimitKey,
}

/// Context for building a provider request.
pub struct ProviderRequestContext<'a> {
    pub model_ref: &'a ModelRef,
    pub credentials: &'a ProviderCredentials,
    pub messages: &'a [ChatMessage],
    pub tools: Option<&'a [ToolSpec]>,
    pub chat_tools: Option<&'a [crate::openai::ChatTool]>,
    pub chat_tools_raw: Option<&'a serde_json::value::RawValue>,
    pub stream: bool,
    pub options: &'a crate::chat::ChatOptions,
}

/// Context for building a Responses API (`POST /v1/responses`) request.
pub struct ProviderResponsesContext<'a> {
    pub model_ref: &'a ModelRef,
    pub credentials: &'a ProviderCredentials,
    pub body: &'a Value,
    pub messages: &'a [ChatMessage],
    pub tools: Option<&'a [ToolSpec]>,
    pub stream: bool,
    pub options: &'a crate::chat::ChatOptions,
}

#[doc(hidden)]
pub struct ResponseRequestSpec<'a> {
    pub input: &'a crate::responses::ResponseInput,
    pub instructions: Option<&'a str>,
    pub tools: Option<&'a [crate::responses::ResponseTool]>,
    pub previous_response_id: Option<&'a str>,
    pub tool_choice: Option<&'a crate::openai::ToolChoice>,
    pub reasoning: Option<&'a crate::responses::ResponseReasoning>,
    pub prompt_cache_key: Option<&'a str>,
}

#[doc(hidden)]
pub enum ProviderResponsesBody<'a> {
    Value(&'a Value),
    Structured(ResponseRequestSpec<'a>),
}

#[doc(hidden)]
pub struct ProviderResponsesBytesContext<'a> {
    pub model_ref: &'a ModelRef,
    pub credentials: &'a ProviderCredentials,
    pub body: ProviderResponsesBody<'a>,
    pub messages: &'a [ChatMessage],
    pub tools: Option<&'a [ToolSpec]>,
    pub stream: bool,
    pub options: &'a crate::chat::ChatOptions,
}

/// Normalized Responses API round result (OpenAI-shaped output).
#[derive(Debug, Clone)]
pub struct NormalizedResponse {
    pub id: String,
    pub output: Value,
    pub usage: Option<proto::Usage>,
    /// Provider-native assistant blocks for round-trip (e.g. Anthropic thinking).
    pub provider_blocks: Option<Vec<Value>>,
}

pub trait LlmProvider: Send + Sync {
    fn provider_id(&self) -> ProviderId;

    fn build_chat_request(&self, ctx: &ProviderRequestContext<'_>) -> ProviderRequest;

    fn build_chat_request_bytes(&self, ctx: &ProviderRequestContext<'_>) -> ProviderRequestBytes {
        let req = self.build_chat_request(ctx);
        let body = encode_request_bytes(&req.body);
        ProviderRequestBytes {
            url: req.url,
            headers: req.headers,
            body,
            rate_limit_key: req.rate_limit_key,
        }
    }

    fn parse_chat_response(&self, json: &Value)
    -> Result<NormalizedCompletion, ProviderParseError>;

    /// Parse raw JSON response bytes directly without constructing an intermediate DOM.
    fn parse_chat_response_bytes(
        &self,
        bytes: &[u8],
    ) -> Result<NormalizedCompletion, ProviderParseError> {
        let json: Value = serde_json::from_slice(bytes)?;
        self.parse_chat_response(&json)
    }

    fn supports_file_upload(&self) -> bool {
        false
    }

    /// Whether `previous_response_id` chaining is supported on the Responses path.
    fn supports_previous_response_id(&self) -> bool {
        matches!(self.provider_id(), ProviderId::OpenAi | ProviderId::Xai)
    }

    /// Whether `prompt_cache_key` is supported on the Responses path.
    fn supports_prompt_cache_key(&self) -> bool {
        matches!(self.provider_id(), ProviderId::OpenAi | ProviderId::Xai)
    }

    /// Build a provider HTTP request for one Responses API round.
    fn build_responses_request(&self, ctx: &ProviderResponsesContext<'_>) -> ProviderRequest;

    /// Build pre-serialized HTTP request bytes for one Responses API round.
    #[doc(hidden)]
    fn build_responses_request_bytes(
        &self,
        ctx: &ProviderResponsesBytesContext<'_>,
    ) -> ProviderRequestBytes {
        let body_val;
        let body_ref = match &ctx.body {
            ProviderResponsesBody::Value(v) => v,
            ProviderResponsesBody::Structured(spec) => {
                body_val = serde_json::json!({
                    "instructions": spec.instructions,
                });
                &body_val
            }
        };
        let req = self.build_responses_request(&ProviderResponsesContext {
            model_ref: ctx.model_ref,
            credentials: ctx.credentials,
            body: body_ref,
            messages: ctx.messages,
            tools: ctx.tools,
            stream: ctx.stream,
            options: ctx.options,
        });
        let mut shaped_body = req.body;
        if let Some(obj) = shaped_body.as_object_mut() {
            if !self.supports_previous_response_id() {
                obj.remove("previous_response_id");
                obj.remove("store");
            }
            if !self.supports_prompt_cache_key() {
                obj.remove("prompt_cache_key");
            }
        }
        let body = encode_request_bytes(&shaped_body);
        ProviderRequestBytes {
            url: req.url,
            headers: req.headers,
            body,
            rate_limit_key: req.rate_limit_key,
        }
    }

    /// Parse a provider HTTP JSON body into OpenAI Responses-shaped output.
    fn parse_responses_response(
        &self,
        json: &Value,
    ) -> Result<NormalizedResponse, ProviderParseError>;
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderParseError {
    #[error("failed to parse provider response: {0}")]
    InvalidResponse(String),
    #[error(transparent)]
    Serde(#[from] serde_json::Error),
}

/// Encode a provider request body.
///
/// [`LlmProvider`] request builders are infallible. Every request type is plain
/// data with string map keys, so an encoding failure is a bug in this crate.
pub(super) fn encode_request_bytes(body: &(impl serde::Serialize + ?Sized)) -> bytes::Bytes {
    match serde_json::to_vec(body) {
        Ok(encoded) => bytes::Bytes::from(encoded),
        Err(err) => panic!("provider request body failed to serialize: {err}"),
    }
}

/// Encode a provider request body as a JSON value. See [`encode_request_bytes`].
pub(super) fn encode_request_value(body: &(impl serde::Serialize + ?Sized)) -> Value {
    match serde_json::to_value(body) {
        Ok(value) => value,
        Err(err) => panic!("provider request body failed to serialize: {err}"),
    }
}

pub fn rate_limit_key_for(
    model_ref: &ModelRef,
    credentials: &ProviderCredentials,
) -> Result<RateLimitKey, super::credentials::CredentialsError> {
    let key = credentials.key_for(model_ref.provider)?;
    Ok(RateLimitKey {
        provider: model_ref.provider,
        key_id: super::credentials::api_key_id(&key),
    })
}

/// Provider that has credentials but no chat or Responses adapter.
#[derive(Debug, thiserror::Error)]
#[error("provider {0} does not support chat completions")]
pub struct UnsupportedChatProvider(pub ProviderId);

/// Resolve a chat or Responses adapter.
///
/// TypeSafe is evaluation-only. This function returns [`UnsupportedChatProvider`]
/// for that id and any future non-chat provider.
pub fn resolve_provider(
    model_ref: &ModelRef,
) -> Result<Box<dyn LlmProvider>, UnsupportedChatProvider> {
    if model_ref.provider.uses_openai_compat() {
        return Ok(Box::new(super::openai_compat::OpenAiCompatProvider::new(
            model_ref.provider,
        )));
    }
    if model_ref.provider == ProviderId::Anthropic {
        return Ok(Box::new(super::anthropic::AnthropicProvider::new()));
    }
    Err(UnsupportedChatProvider(model_ref.provider))
}

/// Resolve a chat or Responses adapter for `model_ref` and `credentials`.
///
/// When `credentials` routes through a SuperGlue gateway, every chat provider
/// (including Anthropic) uses the OpenAI-compatible wire adapter so requests
/// target `/v1/chat/completions` and `/v1/responses` with `provider:model`.
pub fn resolve_provider_for_credentials(
    model_ref: &ModelRef,
    credentials: &ProviderCredentials,
) -> Result<Box<dyn LlmProvider>, UnsupportedChatProvider> {
    if credentials.uses_gateway() && model_ref.provider.supports_chat() {
        return Ok(Box::new(super::openai_compat::OpenAiCompatProvider::new(
            model_ref.provider,
        )));
    }
    resolve_provider(model_ref)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Fixture as _;
    use crate::providers::parse_model_ref;

    #[test]
    fn resolve_provider_rejects_typesafe() {
        let model_ref = parse_model_ref("typesafe:jev-latest");
        let Err(err) = resolve_provider(&model_ref) else {
            panic!("TypeSafe is not chat");
        };
        assert_eq!(err.0, ProviderId::TypeSafe);
    }

    #[test]
    fn resolve_provider_keeps_bedrock_on_openai_compat() {
        let model_ref = parse_model_ref("bedrock:openai.gpt-oss-120b-1:0");
        let provider = resolve_provider(&model_ref).or_fail_with("Bedrock is chat");
        assert_eq!(provider.provider_id(), ProviderId::Bedrock);
    }

    #[test]
    fn resolve_provider_keeps_anthropic() {
        let model_ref = parse_model_ref("anthropic:claude-sonnet-4");
        let provider = resolve_provider(&model_ref).or_fail_with("Anthropic is chat");
        assert_eq!(provider.provider_id(), ProviderId::Anthropic);
    }

    #[test]
    fn gateway_credentials_route_anthropic_through_openai_chat_completions() {
        let model_ref = parse_model_ref("anthropic:claude-sonnet-4-5");
        let mut creds = ProviderCredentials::new();
        creds.set_gateway("https://gateway.myharn.sh", "sgw-test");

        let provider = resolve_provider_for_credentials(&model_ref, &creds)
            .or_fail_with("Anthropic via gateway");
        let mut options = crate::chat::ChatOptions::new("", "", &model_ref.raw);
        options.reasoning_effort = Some("high".to_string());
        let messages = [ChatMessage::text("user", "hello")];
        let req = provider.build_chat_request(&ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &messages,
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: true,
            options: &options,
        });

        assert_eq!(req.url, "https://gateway.myharn.sh/v1/chat/completions");
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer sgw-test")
        );
        assert_eq!(req.body["model"], "anthropic:claude-sonnet-4-5");
        assert_eq!(req.body["reasoning_effort"], "high");
    }
}
