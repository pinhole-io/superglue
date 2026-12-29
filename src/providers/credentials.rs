//! Per-provider API keys and base URL overrides.

use std::collections::HashMap;

use secrecy::{ExposeSecret, SecretString};
use thiserror::Error;

use super::provider_id::ProviderId;

#[derive(Debug, Error)]
pub enum CredentialsError {
    #[error("missing API key for provider {0}")]
    MissingKey(ProviderId),
}

#[derive(Debug, Clone)]
struct GatewayCredentials {
    base_url: String,
    api_key: SecretString,
}

#[derive(Debug, Clone, Default)]
pub struct ProviderCredentials {
    keys: HashMap<ProviderId, SecretString>,
    base_urls: HashMap<ProviderId, String>,
    gateway: Option<GatewayCredentials>,
}

impl ProviderCredentials {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_key(&mut self, provider: ProviderId, key: impl Into<String>) {
        self.keys.insert(provider, SecretString::from(key.into()));
    }

    pub fn insert_base_url(&mut self, provider: ProviderId, url: impl Into<String>) {
        self.base_urls.insert(provider, url.into());
    }

    pub fn remove_key(&mut self, provider: ProviderId) {
        self.keys.remove(&provider);
    }

    pub fn remove_base_url(&mut self, provider: ProviderId) {
        self.base_urls.remove(&provider);
    }

    /// Route every provider through an OpenAI-compatible SuperGlue gateway.
    ///
    /// Gateway routing overrides per-provider keys and base URLs. Chat calls for
    /// every provider, including Anthropic, use OpenAI-compatible
    /// `/v1/chat/completions` and `/v1/responses` with `provider:model` on the wire.
    /// Passing an empty `base_url` or `api_key` clears gateway routing.
    pub fn set_gateway(&mut self, base_url: impl Into<String>, api_key: impl Into<String>) {
        let base_url = base_url.into();
        let trimmed = base_url.trim().trim_end_matches('/');
        let normalized = trimmed
            .strip_suffix("/v1")
            .unwrap_or(trimmed)
            .trim_end_matches('/')
            .to_string();
        let api_key = api_key.into().trim().to_string();
        if normalized.is_empty() || api_key.is_empty() {
            self.gateway = None;
            return;
        }
        self.gateway = Some(GatewayCredentials {
            base_url: normalized,
            api_key: SecretString::from(api_key),
        });
    }

    /// Remove gateway routing so calls use per-provider keys and base URLs.
    pub fn clear_gateway(&mut self) {
        self.gateway = None;
    }

    /// True when calls route through a SuperGlue gateway.
    #[must_use]
    pub fn uses_gateway(&self) -> bool {
        self.gateway.is_some()
    }

    /// Key stored for `provider` before gateway routing.
    ///
    /// [`Self::key_for`] returns the gateway key when a gateway is set. Native
    /// TypeSafe calls still need `TYPESAFE_API_KEY` from the environment.
    #[must_use]
    pub fn direct_key(&self, provider: ProviderId) -> Option<SecretString> {
        self.keys.get(&provider).cloned()
    }

    /// Base URL stored for `provider` before gateway routing.
    #[must_use]
    pub fn direct_base_url(&self, provider: ProviderId) -> Option<String> {
        self.base_urls.get(&provider).cloned()
    }

    /// Load keys from each provider's `env_var_for_key`, plus known aliases.
    #[must_use]
    pub fn from_env() -> Self {
        let mut creds = Self::new();
        for provider in ProviderId::ALL {
            if let Ok(key) = std::env::var(provider.env_var_for_key())
                && !key.is_empty()
            {
                creds.insert_key(provider, key);
            }
        }
        // Some env files use OPENROUTER_GATEWAY_KEY instead of OPENROUTER_API_KEY.
        if !creds.has_key(ProviderId::OpenRouter)
            && let Ok(key) = std::env::var("OPENROUTER_GATEWAY_KEY")
            && !key.is_empty()
        {
            creds.insert_key(ProviderId::OpenRouter, key);
        }
        if let Ok(url) = std::env::var("OPENAI_BASE_URL")
            && !url.is_empty()
        {
            creds.insert_base_url(ProviderId::OpenAi, url);
        }
        if let Ok(url) = std::env::var("TYPESAFE_BASE_URL")
            && !url.is_empty()
        {
            creds.insert_base_url(ProviderId::TypeSafe, url);
        }
        apply_bedrock_env(&mut creds);
        creds
    }

    /// Fill the OpenAI key from a constructor `api_key` when none is stored yet.
    ///
    /// An existing key stays. That includes `OPENAI_API_KEY` from [`Self::from_env`]
    /// and an entry in an `api_keys` map. Use [`Self::replace_openai_key_from_constructor`]
    /// when the constructor key must replace the environment key.
    pub fn with_legacy_openai_key(&mut self, api_key: &str, base_url: Option<&str>) {
        if !api_key.is_empty() && !self.keys.contains_key(&ProviderId::OpenAi) {
            self.insert_key(ProviderId::OpenAi, api_key);
        }
        self.fill_openai_base_url(base_url);
    }

    /// Store the constructor OpenAI key, replacing `OPENAI_API_KEY` from the environment.
    ///
    /// An OpenAI base URL that is already stored stays. Call
    /// [`Self::with_legacy_openai_key`] instead when an explicit provider map
    /// may already hold the OpenAI key.
    pub fn replace_openai_key_from_constructor(&mut self, api_key: &str, base_url: Option<&str>) {
        if !api_key.is_empty() {
            self.insert_key(ProviderId::OpenAi, api_key);
        }
        self.fill_openai_base_url(base_url);
    }

    fn fill_openai_base_url(&mut self, base_url: Option<&str>) {
        if let Some(url) = base_url
            && !url.is_empty()
            && !self.base_urls.contains_key(&ProviderId::OpenAi)
        {
            self.insert_base_url(ProviderId::OpenAi, url);
        }
    }

    pub fn key_for(&self, provider: ProviderId) -> Result<SecretString, CredentialsError> {
        if let Some(gateway) = &self.gateway {
            return Ok(gateway.api_key.clone());
        }
        self.keys
            .get(&provider)
            .cloned()
            .ok_or(CredentialsError::MissingKey(provider))
    }

    #[must_use]
    pub fn has_key(&self, provider: ProviderId) -> bool {
        self.gateway.is_some() || self.keys.contains_key(&provider)
    }

    #[must_use]
    pub fn base_url_for(&self, provider: ProviderId) -> String {
        if let Some(gateway) = &self.gateway {
            return gateway.base_url.clone();
        }
        self.base_urls
            .get(&provider)
            .cloned()
            .unwrap_or_else(|| provider.default_base_url().to_string())
    }
}

fn apply_bedrock_env(creds: &mut ProviderCredentials) {
    if !creds.has_key(ProviderId::Bedrock)
        && let Ok(key) = std::env::var("BEDROCK_API_KEY")
        && !key.is_empty()
    {
        creds.insert_key(ProviderId::Bedrock, key);
    }
    let explicit = std::env::var("BEDROCK_BASE_URL").ok();
    let region = std::env::var("AWS_REGION")
        .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
        .ok();
    let url = bedrock_openai_base_url(explicit.as_deref(), region.as_deref());
    if url != ProviderId::Bedrock.default_base_url() {
        creds.insert_base_url(ProviderId::Bedrock, url);
    }
}

/// OpenAI-compatible Bedrock base URL, without a `/v1` suffix.
///
/// `explicit` is `BEDROCK_BASE_URL`. `region` is `AWS_REGION` or
/// `AWS_DEFAULT_REGION`. A region must look like `us-east-1` or
/// `us-gov-west-1`, so it cannot change the URL host.
pub(crate) fn bedrock_openai_base_url(explicit: Option<&str>, region: Option<&str>) -> String {
    if let Some(url) = explicit.map(str::trim).filter(|url| !url.is_empty()) {
        return url.to_string();
    }
    if let Some(region) = region.map(str::trim).filter(|region| is_aws_region(region)) {
        return format!("https://bedrock-runtime.{region}.amazonaws.com/openai");
    }
    ProviderId::Bedrock.default_base_url().to_string()
}

/// `us-east-1`, `us-gov-west-1`, and the same shape. Dots and slashes are rejected.
pub(crate) fn is_aws_region(region: &str) -> bool {
    if region.is_empty() || region.len() > 32 {
        return false;
    }
    let mut parts = region.split('-');
    let Some(first) = parts.next() else {
        return false;
    };
    if first.len() < 2 || !is_region_letters(first) {
        return false;
    }
    let mut saw_name = false;
    let mut saw_number = false;
    for part in parts {
        if part.is_empty() {
            return false;
        }
        if part.bytes().all(|byte| byte.is_ascii_digit()) {
            if saw_number || !saw_name {
                return false;
            }
            saw_number = true;
            continue;
        }
        if saw_number || !is_region_letters(part) {
            return false;
        }
        saw_name = true;
    }
    saw_name && saw_number
}

fn is_region_letters(part: &str) -> bool {
    !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_lowercase())
}

/// Stable bucket id derived from key material (never log the raw secret).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ApiKeyId(pub u64);

#[must_use]
pub fn api_key_id(key: &SecretString) -> ApiKeyId {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.expose_secret().hash(&mut hasher);
    ApiKeyId(hasher.finish())
}

#[cfg(test)]
mod tests {
    use secrecy::ExposeSecret;

    use super::*;

    use crate::fixture::Fixture as _;

    #[test]
    fn bedrock_base_url_uses_region_or_explicit_override() {
        let default_url = ProviderId::Bedrock.default_base_url();
        assert_eq!(bedrock_openai_base_url(None, None), default_url);
        assert_eq!(
            bedrock_openai_base_url(None, Some("us-east-1")),
            default_url
        );
        assert_eq!(
            bedrock_openai_base_url(None, Some("us-west-2")),
            "https://bedrock-runtime.us-west-2.amazonaws.com/openai"
        );
        assert_eq!(
            bedrock_openai_base_url(None, Some("us-gov-west-1")),
            "https://bedrock-runtime.us-gov-west-1.amazonaws.com/openai"
        );
        assert_eq!(
            bedrock_openai_base_url(Some("http://127.0.0.1:9/openai"), Some("eu-west-1")),
            "http://127.0.0.1:9/openai"
        );
        assert_eq!(bedrock_openai_base_url(None, Some("../evil")), default_url);
        assert_eq!(
            bedrock_openai_base_url(None, Some("us-east-1.evil.com")),
            default_url
        );
        assert_eq!(
            bedrock_openai_base_url(None, Some("us-east-1/openai")),
            default_url
        );
        assert_eq!(bedrock_openai_base_url(None, Some("")), default_url);
        assert_eq!(
            bedrock_openai_base_url(Some("  "), Some("nope")),
            default_url
        );
    }

    #[test]
    fn constructor_key_replaces_env_openai_key_and_keeps_base_url() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-from-env");
        creds.insert_base_url(ProviderId::OpenAi, "https://env.example/v1");
        creds.replace_openai_key_from_constructor("sk-invalid-key", Some("https://api.openai.com"));
        assert_eq!(
            creds.key_for(ProviderId::OpenAi).or_fail().expose_secret(),
            "sk-invalid-key"
        );
        assert_eq!(
            creds.base_url_for(ProviderId::OpenAi),
            "https://env.example/v1"
        );
    }

    #[test]
    fn legacy_fill_keeps_explicit_openai_key() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-from-map");
        creds.with_legacy_openai_key("sk-constructor", Some("https://api.openai.com"));
        assert_eq!(
            creds.key_for(ProviderId::OpenAi).or_fail().expose_secret(),
            "sk-from-map"
        );
        assert_eq!(
            creds.base_url_for(ProviderId::OpenAi),
            "https://api.openai.com"
        );
    }

    #[test]
    fn gateway_overrides_all_providers_and_clears_cleanly() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-direct");
        creds.insert_base_url(ProviderId::OpenAi, "https://direct.example");
        creds.set_gateway(" https://gateway.myharn.sh/v1/ ", " sgw-test ");

        assert!(creds.uses_gateway());
        for provider in ProviderId::ALL {
            assert!(creds.has_key(provider));
            assert_eq!(
                creds.key_for(provider).or_fail().expose_secret(),
                "sgw-test"
            );
            assert_eq!(creds.base_url_for(provider), "https://gateway.myharn.sh");
        }

        creds.clear_gateway();
        assert!(!creds.uses_gateway());
        assert_eq!(
            creds.key_for(ProviderId::OpenAi).or_fail().expose_secret(),
            "sk-direct"
        );
        assert_eq!(
            creds.base_url_for(ProviderId::OpenAi),
            "https://direct.example"
        );
        assert!(!creds.has_key(ProviderId::Anthropic));

        creds.set_gateway("https://gateway.myharn.sh", "   ");
        assert!(!creds.uses_gateway());
    }
}
