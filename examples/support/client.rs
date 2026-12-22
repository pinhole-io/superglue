//! Default client from `OPENAI_*` env vars.

use std::process;

use superglue::{Client, ClientBuildError};

const DEFAULT_MODEL: &str = "gpt-6-luna";

fn require_api_key() -> String {
    match std::env::var("OPENAI_API_KEY") {
        Ok(k) if !k.is_empty() => k,
        _ => {
            eprintln!("Set OPENAI_API_KEY to run this example.");
            process::exit(1);
        }
    }
}

fn model() -> String {
    std::env::var("OPENAI_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string())
}

fn base_url() -> String {
    let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
    if key.starts_with("sk-") {
        std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com".to_string())
    } else {
        std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "http://localhost:11434".to_string())
    }
}

pub fn client_from_env() -> Result<Client, ClientBuildError> {
    Client::builder()
        .api_key(require_api_key())
        .model(model())
        .base_url(base_url())
        .build()
}
