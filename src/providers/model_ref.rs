//! `provider:model` parsing (any-llm style).

use std::fmt;
use std::str::FromStr;
use tracing::warn;

use super::provider_id::ProviderId;

/// An explicit task tag encoded in a model reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCapability {
    /// Generate vectors through an embeddings endpoint.
    Embedding,
}

impl ModelCapability {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
        }
    }
}

impl fmt::Display for ModelCapability {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    pub provider: ProviderId,
    /// Explicit task tag from the reference.
    pub capability: Option<ModelCapability>,
    /// Bare model id sent to the provider API.
    pub model: String,
    /// Original caller string for telemetry.
    pub raw: String,
}

/// Parse `openai:gpt-4o-mini` or bare `gpt-4o-mini` (defaults to OpenAI).
#[must_use]
pub fn parse_model_ref(s: &str) -> ModelRef {
    let trimmed = s.trim();
    if let Some((provider, model)) = trimmed.split_once(':') {
        let provider = ProviderId::from_str(provider).unwrap_or_else(|_| {
            warn!(
                provider = provider,
                "unknown provider prefix; defaulting to openai"
            );
            ProviderId::OpenAi
        });
        let (capability, model) = match model.strip_prefix("embedding:") {
            Some(model) if !model.is_empty() => (Some(ModelCapability::Embedding), model),
            None => (None, model),
            Some(_) => (None, model),
        };
        return ModelRef {
            provider,
            model: model.to_string(),
            capability,
            raw: trimmed.to_string(),
        };
    }
    if let Some((provider, model)) = trimmed.split_once('/') {
        warn!(
            model = trimmed,
            "provider/model format is deprecated; use provider:model"
        );
        let provider = ProviderId::from_str(provider).unwrap_or(ProviderId::OpenAi);
        return ModelRef {
            provider,
            capability: None,
            model: model.to_string(),
            raw: trimmed.to_string(),
        };
    }
    ModelRef {
        provider: ProviderId::OpenAi,
        capability: None,
        model: trimmed.to_string(),
        raw: trimmed.to_string(),
    }
}

impl ModelRef {
    /// Provider-qualified reference used for model access checks.
    #[must_use]
    pub fn qualified(&self) -> String {
        match self.capability {
            Some(capability) => format!(
                "{}:{}:{}",
                self.provider.as_str(),
                capability.as_str(),
                self.model
            ),
            None => format!("{}:{}", self.provider.as_str(), self.model),
        }
    }
}

/// Model string for the HTTP request body.
///
/// Gateway/proxy base URLs receive `provider:model` (`raw`) when present; direct
/// provider APIs receive the bare model id.
#[must_use]
pub fn wire_model_id(model_ref: &ModelRef, base_url: &str, provider: ProviderId) -> String {
    if base_url != provider.default_base_url() && model_ref.raw.contains(':') {
        model_ref.raw.clone()
    } else {
        model_ref.model.clone()
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn parses_provider_colon_model() {
        let r = parse_model_ref("anthropic:claude-3-5-sonnet-20241022");
        assert_eq!(r.provider, ProviderId::Anthropic);
        assert_eq!(r.capability, None);
        assert_eq!(r.model, "claude-3-5-sonnet-20241022");
    }

    #[test]
    fn parses_tagged_embedding_model() {
        let r = parse_model_ref("openai:embedding:text-embedding-3-small");
        assert_eq!(r.provider, ProviderId::OpenAi);
        assert_eq!(r.capability, Some(ModelCapability::Embedding));
        assert_eq!(r.model, "text-embedding-3-small");
        assert_eq!(r.qualified(), "openai:embedding:text-embedding-3-small");
    }

    #[test]
    fn empty_embedding_model_is_not_tagged() {
        let r = parse_model_ref("openai:embedding:");
        assert_eq!(r.capability, None);
        assert_eq!(r.model, "embedding:");
    }

    #[test]
    fn capability_displays_its_tag() {
        assert_eq!(ModelCapability::Embedding.to_string(), "embedding");
    }

    #[test]
    fn bare_model_defaults_openai() {
        let r = parse_model_ref("gpt-4o-mini");
        assert_eq!(r.provider, ProviderId::OpenAi);
        assert_eq!(r.model, "gpt-4o-mini");
    }

    #[test]
    fn parses_groq_gpt_oss() {
        let r = parse_model_ref("groq:openai/gpt-oss-120b");
        assert_eq!(r.provider, ProviderId::Groq);
        assert_eq!(r.model, "openai/gpt-oss-120b");
    }

    #[test]
    fn parses_runinfra_deepseek() {
        let r = parse_model_ref("runinfra:deepseek-v4-flash");
        assert_eq!(r.provider, ProviderId::RunInfra);
        assert_eq!(r.model, "deepseek-v4-flash");
    }

    #[test]
    fn parses_bedrock_model_id_with_colon() {
        let r = parse_model_ref("bedrock:openai.gpt-oss-120b-1:0");
        assert_eq!(r.provider, ProviderId::Bedrock);
        assert_eq!(r.model, "openai.gpt-oss-120b-1:0");
        assert_eq!(r.qualified(), "bedrock:openai.gpt-oss-120b-1:0");
        let wired = wire_model_id(
            &r,
            ProviderId::Bedrock.default_base_url(),
            ProviderId::Bedrock,
        );
        assert_eq!(wired, "openai.gpt-oss-120b-1:0");
    }

    #[test]
    fn parses_vercel_slash_model() {
        let r = parse_model_ref("vercel:anthropic/claude-opus-5");
        assert_eq!(r.provider, ProviderId::Vercel);
        assert_eq!(r.model, "anthropic/claude-opus-5");
    }

    #[test]
    fn parses_typesafe_model_ref() {
        let r = parse_model_ref("typesafe:jev-latest");
        assert_eq!(r.provider, ProviderId::TypeSafe);
        assert_eq!(r.model, "jev-latest");
    }

    #[test]
    fn wire_model_uses_prefix_for_gateway_base_url() {
        let model_ref = parse_model_ref("openai:gpt-4o-mini");
        let wired = wire_model_id(
            &model_ref,
            "https://gateway.example.com",
            ProviderId::OpenAi,
        );
        assert_eq!(wired, "openai:gpt-4o-mini");
    }

    #[test]
    fn wire_model_preserves_embedding_tag_for_gateway_base_url() {
        let model_ref = parse_model_ref("openai:embedding:text-embedding-3-small");
        let wired = wire_model_id(
            &model_ref,
            "https://gateway.example.com",
            ProviderId::OpenAi,
        );
        assert_eq!(wired, "openai:embedding:text-embedding-3-small");
    }

    #[test]
    fn wire_model_uses_bare_for_direct_openai() {
        let model_ref = parse_model_ref("openai:gpt-4o-mini");
        let wired = wire_model_id(
            &model_ref,
            ProviderId::OpenAi.default_base_url(),
            ProviderId::OpenAi,
        );
        assert_eq!(wired, "gpt-4o-mini");
    }

    #[test]
    fn wire_model_strips_embedding_tag_for_direct_openai() {
        let model_ref = parse_model_ref("openai:embedding:text-embedding-3-small");
        let wired = wire_model_id(
            &model_ref,
            ProviderId::OpenAi.default_base_url(),
            ProviderId::OpenAi,
        );
        assert_eq!(wired, "text-embedding-3-small");
    }

    fn reference() -> impl Strategy<Value = String> {
        prop_oneof![
            any::<String>(),
            "( ?|openai|anthropic|bedrock|unknown)(:|/)(embedding:)?[a-z0-9:/ é-]{0,12}",
        ]
    }

    proptest! {
        #[test]
        fn parse_keeps_trimmed_input(input in reference()) {
            let parsed = parse_model_ref(&input);
            prop_assert_eq!(parsed.raw.as_str(), input.trim());
            prop_assert!(parsed.raw.ends_with(&parsed.model));
        }

        #[test]
        fn qualified_reference_round_trips(input in reference()) {
            let parsed = parse_model_ref(&input);
            let reparsed = parse_model_ref(&parsed.qualified());
            prop_assert_eq!(reparsed.provider, parsed.provider);
            prop_assert_eq!(reparsed.capability, parsed.capability);
            prop_assert_eq!(reparsed.model, parsed.model);
        }

        #[test]
        fn direct_provider_receives_bare_model(input in reference()) {
            let parsed = parse_model_ref(&input);
            let base = parsed.provider.default_base_url();
            prop_assert_eq!(wire_model_id(&parsed, base, parsed.provider), parsed.model.clone());
            let proxied = wire_model_id(&parsed, "https://gateway.invalid", parsed.provider);
            let expected = if parsed.raw.contains(':') { &parsed.raw } else { &parsed.model };
            prop_assert_eq!(&proxied, expected);
        }
    }
}
