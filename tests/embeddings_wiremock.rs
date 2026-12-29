use serde_json::json;
use superglue::Client;
use superglue::embeddings::{EmbedError, EmbeddingInput, EmbeddingRequest, embed};
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::http::{ClientConfig, HttpClient};
use superglue::providers::{ProviderCredentials, ProviderId};
use wiremock::matchers::{body_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn client_returns_embedding_and_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(body_json(json!({
            "model": "text-embedding-3-small",
            "input": "hello",
            "dimensions": 3
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{
                "object": "embedding",
                "index": 0,
                "embedding": [0.1, 0.2, 0.3]
            }],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 1, "total_tokens": 1}
        })))
        .mount(&server)
        .await;

    let client = Client::builder()
        .api_key("sk-test")
        .base_url(server.uri())
        .build()
        .or_fail_with("client");
    let outcome = client
        .embed("text-embedding-3-small", "hello", Some(3))
        .await
        .or_fail_with("embedding");

    assert_eq!(outcome.model, "text-embedding-3-small");
    assert_eq!(outcome.embeddings.len(), 1);
    assert_eq!(outcome.embeddings[0].vector, vec![0.1, 0.2, 0.3]);
    assert_eq!(outcome.usage.or_fail_with("usage").total_tokens, 1);
}

#[tokio::test]
async fn batch_input_returns_indexed_vectors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(body_json(json!({
            "model": "text-embedding-3-small",
            "input": ["first", "second"]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {"index": 0, "embedding": [0.1, 0.2]},
                {"index": 1, "embedding": [0.3, 0.4]}
            ],
            "model": "text-embedding-3-small"
        })))
        .mount(&server)
        .await;

    let (http, credentials) = test_client(&server);
    let outcome = embed(
        &http,
        &credentials,
        EmbeddingRequest {
            model: "text-embedding-3-small".into(),
            input: EmbeddingInput::Texts(vec!["first".into(), "second".into()]),
            dimensions: None,
        },
    )
    .await
    .or_fail_with("batch embeddings");

    assert_eq!(outcome.embeddings.len(), 2);
    assert_eq!(outcome.embeddings[0].index, 0);
    assert_eq!(outcome.embeddings[1].vector, vec![0.3, 0.4]);
}

#[tokio::test]
async fn anthropic_is_unsupported() {
    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http client");
    let mut credentials = ProviderCredentials::new();
    credentials.insert_key(ProviderId::Anthropic, "sk-ant");

    let error = embed(
        &http,
        &credentials,
        EmbeddingRequest {
            model: "anthropic:claude".into(),
            input: EmbeddingInput::Text("hello".into()),
            dimensions: None,
        },
    )
    .await
    .err_or_fail_with("Anthropic has no embeddings endpoint");

    assert!(matches!(
        error,
        EmbedError::UnsupportedProvider(ProviderId::Anthropic)
    ));
}

#[tokio::test]
async fn empty_input_is_rejected_before_http() {
    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http client");
    let credentials = ProviderCredentials::new();

    let error = embed(
        &http,
        &credentials,
        EmbeddingRequest {
            model: "text-embedding-3-small".into(),
            input: EmbeddingInput::Text(" \n ".into()),
            dimensions: None,
        },
    )
    .await
    .err_or_fail_with("empty text must fail");

    assert!(matches!(error, EmbedError::EmptyInput));
}

#[tokio::test]
async fn bedrock_titan_invoke_returns_a_vector() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/amazon.titan-embed-text-v2%3A0/invoke"))
        .and(body_json(json!({
            "inputText": "hello",
            "dimensions": 3
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "embedding": [0.1, 0.2, 0.3],
            "inputTextTokenCount": 2
        })))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http client");
    let mut credentials = ProviderCredentials::new();
    credentials.insert_key(ProviderId::Bedrock, "bedrock-test");
    credentials.insert_base_url(ProviderId::Bedrock, format!("{}/openai", server.uri()));
    let outcome = embed(
        &http,
        &credentials,
        EmbeddingRequest {
            model: "bedrock:embedding:amazon.titan-embed-text-v2:0".into(),
            input: EmbeddingInput::Text("hello".into()),
            dimensions: Some(3),
        },
    )
    .await
    .or_fail_with("titan embedding");

    assert_eq!(outcome.model, "amazon.titan-embed-text-v2:0");
    assert_eq!(outcome.embeddings[0].vector, vec![0.1, 0.2, 0.3]);
    assert_eq!(outcome.usage.or_fail_with("token count").prompt_tokens, 2);
}

#[tokio::test]
async fn bedrock_cohere_invoke_returns_a_batch() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/cohere.embed-english-v3/invoke"))
        .and(body_json(json!({
            "texts": ["one", "two"],
            "input_type": "search_document"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "embeddings": {"float": [[0.1], [0.2]]}
        })))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http client");
    let mut credentials = ProviderCredentials::new();
    credentials.insert_key(ProviderId::Bedrock, "bedrock-test");
    credentials.insert_base_url(ProviderId::Bedrock, format!("{}/openai", server.uri()));
    let outcome = embed(
        &http,
        &credentials,
        EmbeddingRequest {
            model: "bedrock:cohere.embed-english-v3".into(),
            input: EmbeddingInput::Texts(vec!["one".into(), "two".into()]),
            dimensions: None,
        },
    )
    .await
    .or_fail_with("cohere embeddings");

    assert_eq!(outcome.embeddings.len(), 2);
    assert_eq!(outcome.embeddings[1].vector, vec![0.2]);
    assert!(outcome.usage.is_none());
}

fn test_client(server: &MockServer) -> (HttpClient, ProviderCredentials) {
    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http client");
    let mut credentials = ProviderCredentials::new();
    credentials.insert_key(ProviderId::OpenAi, "sk-test");
    credentials.insert_base_url(ProviderId::OpenAi, server.uri());
    (http, credentials)
}
