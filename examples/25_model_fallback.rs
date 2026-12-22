//! Example 25: Model fallback chain — primary model with backup list.

#[path = "support/api_key.rs"]
mod api_key;
#[path = "support/base_url.rs"]
mod base_url_support;
#[path = "support/model.rs"]
mod model_support;

use api_key::require_api_key;
use base_url_support::base_url;
use model_support::model;
use superglue::{CallOptions, Client};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let primary = model();
    let backup = std::env::var("OPENAI_FALLBACK_MODEL").unwrap_or_else(|_| primary.clone());
    let client = Client::builder()
        .api_key(require_api_key())
        .model(primary.clone())
        .base_url(base_url())
        .model_fallback_chain(vec![primary.clone(), backup], None)
        .build()?;

    let outcome = client
        .complete("Reply with exactly: fallback ok", CallOptions::default())
        .await?;

    println!("content: {:?}", outcome.content);
    println!("model_used: {}", outcome.model_used);
    Ok(())
}
