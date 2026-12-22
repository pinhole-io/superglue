//! Multi-provider routing (`provider:model`), credentials, and per-API-key rate limits.

mod adapter;
mod anthropic;
pub mod anthropic_stream;
pub(crate) mod bedrock;
mod credentials;
mod model_ref;
mod openai_compat;
mod provider_id;
mod rate_limit;

pub use adapter::{
    LlmProvider, NormalizedCompletion, NormalizedResponse, ProviderParseError, ProviderRequest,
    ProviderRequestBytes, ProviderRequestContext, ProviderResponsesBody,
    ProviderResponsesBytesContext, ProviderResponsesContext, ResponseRequestSpec,
    StreamRoundOutcome, UnsupportedChatProvider, rate_limit_key_for, resolve_provider,
    resolve_provider_for_credentials,
};
pub use credentials::{ApiKeyId, CredentialsError, ProviderCredentials, api_key_id};
pub use model_ref::{ModelCapability, ModelRef, parse_model_ref, wire_model_id};
pub use provider_id::{ProviderId, UnknownProvider};
pub use rate_limit::{RateLimitKey, RateLimitRegistry, TYPESAFE_DEFAULT_QPS};
