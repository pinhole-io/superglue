use super::*;

use crate::fixture::Fixture as _;

#[test]
fn invoke_url_encodes_colon_in_model_id() {
    let url = invoke_url(
        "https://bedrock-runtime.us-east-1.amazonaws.com/openai",
        "amazon.titan-embed-text-v2:0",
    )
    .or_fail_with("model id");
    assert_eq!(
        url,
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-text-v2%3A0/invoke"
    );
}

#[test]
fn public_runtime_base_selects_control_host() {
    let hosts = bedrock_hosts("https://bedrock-runtime.us-west-2.amazonaws.com/openai/");
    assert_eq!(
        hosts.runtime,
        "https://bedrock-runtime.us-west-2.amazonaws.com"
    );
    assert_eq!(hosts.control, "https://bedrock.us-west-2.amazonaws.com");
    assert_eq!(
        foundation_models_url(&hosts.control),
        "https://bedrock.us-west-2.amazonaws.com/foundation-models?byInferenceType=ON_DEMAND"
    );
}

#[test]
fn custom_base_stays_on_that_server() {
    let hosts = bedrock_hosts("http://127.0.0.1:9/openai");
    assert_eq!(hosts.runtime, "http://127.0.0.1:9");
    assert_eq!(hosts.control, "http://127.0.0.1:9");
    assert_eq!(
        invoke_url("http://127.0.0.1:9/openai", "cohere.embed-english-v3").or_fail_with("id"),
        "http://127.0.0.1:9/model/cohere.embed-english-v3/invoke"
    );
}

#[test]
fn model_id_with_slash_is_rejected() {
    assert!(invoke_url("https://example.test/openai", "amazon/titan").is_err());
    assert!(invoke_url("https://example.test/openai", "").is_err());
    assert!(invoke_url("https://example.test/openai", "a?b").is_err());
}

#[test]
fn embed_family_selects_titan_cohere_and_rejects_image() {
    assert_eq!(
        embed_family("amazon.titan-embed-text-v2:0").or_fail_with("titan"),
        EmbedFamily::TitanText
    );
    assert_eq!(
        embed_family("us.amazon.titan-embed-text-v2:0").or_fail_with("profile"),
        EmbedFamily::TitanText
    );
    assert_eq!(
        embed_family("cohere.embed-english-v3").or_fail_with("cohere"),
        EmbedFamily::Cohere
    );
    assert_eq!(
        embed_family("us.cohere.embed-v4:0").or_fail_with("cohere profile"),
        EmbedFamily::Cohere
    );
    assert!(embed_family("amazon.titan-embed-image-v1").is_err());
    assert!(embed_family("anthropic.claude-sonnet-4").is_err());
}

#[test]
fn titan_and_cohere_bodies_match_invoke_model() {
    assert_eq!(
        titan_request_body("hello", Some(256)),
        json!({"inputText": "hello", "dimensions": 256})
    );
    assert_eq!(
        titan_request_body("hello", None),
        json!({"inputText": "hello"})
    );
    assert_eq!(
        cohere_request_body(&["a".into(), "b".into()]),
        json!({"texts": ["a", "b"], "input_type": "search_document"})
    );
}

#[test]
fn parses_titan_and_cohere_vectors() {
    let titan = parse_titan_response(&json!({
        "embedding": [0.5, 1.5],
        "inputTextTokenCount": 4
    }))
    .or_fail_with("titan");
    assert_eq!(titan.vector, vec![0.5, 1.5]);
    assert_eq!(titan.input_tokens, Some(4));

    let rows = parse_cohere_response(&json!({"embeddings": [[0.25], [0.75]]})).or_fail_with("v3");
    assert_eq!(rows, vec![vec![0.25], vec![0.75]]);

    let v4 = parse_cohere_response(&json!({
        "embeddings": {"float": [[1.0, 2.0]]}
    }))
    .or_fail_with("v4");
    assert_eq!(v4, vec![vec![1.0, 2.0]]);
    assert!(parse_cohere_response(&json!({"embeddings": []})).is_err());
}

#[test]
fn catalog_marks_embedding_models_and_profiles() {
    let foundation = json!({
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
    });
    let page = json!({
        "inferenceProfileSummaries": [
            {
                "inferenceProfileId": "us.amazon.titan-embed-text-v2:0",
                "models": [{
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-embed-text-v2:0"
                }]
            },
            {
                "inferenceProfileId": "us.anthropic.claude-3-haiku-20240307-v1:0",
                "models": [{
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-haiku-20240307-v1:0"
                }]
            }
        ]
    });
    let models = catalog_models(&foundation, &[page]).or_fail_with("catalog");
    assert_eq!(
        models,
        vec![
            ListedModel {
                id: "amazon.titan-embed-text-v2:0".into(),
                embedding: true,
            },
            ListedModel {
                id: "anthropic.claude-3-haiku-20240307-v1:0".into(),
                embedding: false,
            },
            ListedModel {
                id: "us.amazon.titan-embed-text-v2:0".into(),
                embedding: true,
            },
            ListedModel {
                id: "us.anthropic.claude-3-haiku-20240307-v1:0".into(),
                embedding: false,
            },
        ]
    );
}

#[test]
fn page_token_is_encoded_and_unsafe_tokens_are_rejected() {
    let url = inference_profiles_url("https://bedrock.us-east-1.amazonaws.com", Some("ab/cd+"))
        .or_fail_with("token");
    assert_eq!(
        url,
        "https://bedrock.us-east-1.amazonaws.com/inference-profiles?maxResults=100&nextToken=ab%2Fcd%2B"
    );
    assert!(page_token(&json!({"nextToken": "a&b"})).is_err());
    assert!(
        page_token(&json!({"nextToken": "ok"}))
            .or_fail_with("token")
            .is_some()
    );
    assert!(page_token(&json!({})).or_fail_with("end").is_none());
    let long = "a".repeat(MAX_LIST_TOKEN_LEN + 1);
    assert!(page_token(&json!({"nextToken": long})).is_err());
}
