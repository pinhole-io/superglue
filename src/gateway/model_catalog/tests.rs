use super::*;
use crate::fixture::Fixture as _;
use crate::gateway::auth::AuthContext;

fn unrestricted_auth() -> AuthContext {
    AuthContext {
        key_id: None,
        user_id: String::new(),
        is_master: true,
        allowed_models: None,
        max_reasoning_effort: None,
    }
}

#[test]
fn literal_patterns_are_returned_without_fetch() {
    let rt = tokio::runtime::Runtime::new().or_fail();
    let auth = AuthContext {
        key_id: Some("k1".into()),
        user_id: "u1".into(),
        is_master: false,
        allowed_models: Some(vec![
            "openai:gpt-4o-mini".into(),
            "openai:embedding:text-embedding-3-small".into(),
            "anthropic:claude-3-5-sonnet-20241022".into(),
        ]),
        max_reasoning_effort: None,
    };
    let http = HttpClient::new(crate::http::ClientConfig::default()).or_fail();
    let creds = ProviderCredentials::new();
    let models = rt
        .block_on(list_gateway_models(&http, &http, &creds, &auth, None, &[]))
        .or_fail();
    let ids: Vec<_> = models.iter().filter_map(|m| m["id"].as_str()).collect();
    assert!(ids.contains(&"openai:gpt-4o-mini"));
    assert!(ids.contains(&"anthropic:claude-3-5-sonnet-20241022"));
    assert!(!ids.contains(&"*"));
    let embedding = models
        .iter()
        .find(|model| model["id"] == "openai:embedding:text-embedding-3-small")
        .or_fail();
    assert_eq!(embedding["capabilities"], json!(["embedding"]));
    let chat = models
        .iter()
        .find(|model| model["id"] == "openai:gpt-4o-mini")
        .or_fail();
    assert_eq!(chat["capabilities"], json!([]));
    assert!(chat.get("context_length").is_none());
    assert_eq!(model_entry("openai:embedding:*")["capabilities"], json!([]));
}

#[test]
fn failed_provider_glob_does_not_return_the_glob() {
    let rt = tokio::runtime::Runtime::new().or_fail();
    let auth = AuthContext {
        key_id: Some("k1".into()),
        user_id: "u1".into(),
        is_master: false,
        allowed_models: Some(vec!["anthropic:*".into(), "openai:gpt-4o-mini".into()]),
        max_reasoning_effort: None,
    };
    let http = HttpClient::new(crate::http::ClientConfig::default()).or_fail();
    let creds = ProviderCredentials::new();
    let models = rt
        .block_on(list_gateway_models(&http, &http, &creds, &auth, None, &[]))
        .or_fail();
    let ids: Vec<_> = models.iter().filter_map(|m| m["id"].as_str()).collect();
    assert!(ids.contains(&"openai:gpt-4o-mini"));
    assert!(
        ids.iter().all(|id| !id.contains('*')),
        "model list must not contain globs: {ids:?}"
    );
}

#[tokio::test]
async fn partial_glob_expands_to_matching_catalog_ids() {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                { "id": "gpt-4o-mini", "object": "model" },
                { "id": "gpt-3.5-turbo", "object": "model" }
            ]
        })))
        .mount(&server)
        .await;

    let auth = AuthContext {
        key_id: Some("k1".into()),
        user_id: "u1".into(),
        is_master: false,
        allowed_models: Some(vec!["openai:gpt-4*".into()]),
        max_reasoning_effort: None,
    };
    let http = HttpClient::new(crate::http::ClientConfig::default()).or_fail();
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-test");
    creds.insert_base_url(ProviderId::OpenAi, server.uri());
    let models = list_gateway_models(&http, &http, &creds, &auth, None, &[])
        .await
        .or_fail();
    let ids: Vec<_> = models.iter().filter_map(|m| m["id"].as_str()).collect();
    assert_eq!(ids, vec!["openai:gpt-4o-mini"]);
}

#[test]
fn partial_glob_is_not_returned_as_a_literal() {
    let rt = tokio::runtime::Runtime::new().or_fail();
    let auth = AuthContext {
        key_id: Some("k1".into()),
        user_id: "u1".into(),
        is_master: false,
        allowed_models: Some(vec!["openai:gpt-*".into()]),
        max_reasoning_effort: None,
    };
    let http = HttpClient::new(crate::http::ClientConfig::default()).or_fail();
    let creds = ProviderCredentials::new();
    let models = rt
        .block_on(list_gateway_models(&http, &http, &creds, &auth, None, &[]))
        .or_fail();
    let ids: Vec<_> = models.iter().filter_map(|m| m["id"].as_str()).collect();
    assert!(
        ids.iter().all(|id| !id.contains('*')),
        "model list must not contain globs: {ids:?}"
    );
}

#[test]
fn upstream_context_length_is_copied() {
    let with_window = model_entry_with_context(
        "openrouter:deepseek/deepseek-v4.1-flash",
        upstream_context_length(
            &json!({"id": "deepseek/deepseek-v4.1-flash", "context_length": 1_048_576}),
        ),
    );
    assert_eq!(with_window["context_length"], json!(1_048_576));

    let missing = model_entry_with_context(
        "openai:gpt-4o",
        upstream_context_length(&json!({"id": "gpt-4o"})),
    );
    assert!(missing.get("context_length").is_none());

    let zero = model_entry_with_context(
        "openai:gpt-4o",
        upstream_context_length(&json!({"id": "gpt-4o", "context_length": 0})),
    );
    assert!(zero.get("context_length").is_none());
}

#[test]
fn literal_ids_use_catalog_windows() {
    let mut windows = HashMap::new();
    windows.insert(
        "openrouter:deepseek/deepseek-v4.1-flash".to_string(),
        1_048_576,
    );
    windows.insert("openai:text-embedding-3-small".to_string(), 8_191);
    assert_eq!(
        context_for_literal("openrouter:deepseek/deepseek-v4.1-flash", &windows),
        Some(1_048_576)
    );
    assert_eq!(
        context_for_literal("openai:embedding:text-embedding-3-small", &windows),
        Some(8_191)
    );
    assert_eq!(context_for_literal("openai:gpt-6-luna", &windows), None);
}

#[tokio::test]
async fn bedrock_catalog_lists_foundation_models_and_profiles() {
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/foundation-models"))
        .and(query_param("byInferenceType", "ON_DEMAND"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "modelSummaries": [
                {
                    "modelId": "amazon.titan-embed-text-v2:0",
                    "outputModalities": ["EMBEDDING"]
                },
                {
                    "modelId": "anthropic.claude-3-haiku-20240307-v1:0",
                    "outputModalities": ["TEXT"]
                }
            ]
        })))
        .mount(&server)
        .await;
    // First registered mock wins when both match. The page-2 mock must be first.
    Mock::given(method("GET"))
        .and(path("/inference-profiles"))
        .and(query_param("nextToken", "page-2"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "inferenceProfileSummaries": [{
                "inferenceProfileId": "us.amazon.titan-embed-text-v2:0",
                "models": [{
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-embed-text-v2:0"
                }]
            }]
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/inference-profiles"))
        .and(query_param("maxResults", "100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "inferenceProfileSummaries": [{
                "inferenceProfileId": "us.anthropic.claude-3-haiku-20240307-v1:0",
                "models": [{
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-haiku-20240307-v1:0"
                }]
            }],
            "nextToken": "page-2"
        })))
        .mount(&server)
        .await;

    let http = HttpClient::new(crate::http::ClientConfig::default()).or_fail();
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Bedrock, "bedrock-test");
    creds.insert_base_url(ProviderId::Bedrock, format!("{}/openai", server.uri()));
    let models = fetch_provider_models(&http, &creds, ProviderId::Bedrock)
        .await
        .or_fail_with("bedrock catalog");
    let ids: Vec<_> = models
        .iter()
        .filter_map(|model| model["id"].as_str())
        .collect();
    assert_eq!(
        ids,
        vec![
            "bedrock:embedding:amazon.titan-embed-text-v2:0",
            "bedrock:anthropic.claude-3-haiku-20240307-v1:0",
            "bedrock:us.anthropic.claude-3-haiku-20240307-v1:0",
            "bedrock:embedding:us.amazon.titan-embed-text-v2:0",
        ]
    );
    let embedding = models
        .iter()
        .find(|model| model["id"] == "bedrock:embedding:amazon.titan-embed-text-v2:0")
        .or_fail_with("embedding model");
    assert_eq!(embedding["capabilities"], json!(["embedding"]));
}

#[tokio::test]
async fn unrestricted_without_credentials_is_empty() {
    let http = HttpClient::new(crate::http::ClientConfig::default()).or_fail();
    let creds = ProviderCredentials::new();
    let models = list_gateway_models(&http, &http, &creds, &unrestricted_auth(), None, &[])
        .await
        .or_fail();
    assert!(models.is_empty());
}
