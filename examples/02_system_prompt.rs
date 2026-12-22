//! Example 02: System prompt shapes assistant behaviour.

#[path = "support/api_key.rs"]
mod api_key;
#[path = "support/base_url.rs"]
mod base_url_support;
#[path = "support/model.rs"]
mod model_support;

use api_key::require_api_key;
use model_support::model;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = superglue::Client::builder()
        .api_key(require_api_key())
        .model(model())
        .base_url(base_url_support::base_url())
        .system_prompt("You are a pirate. Always respond in pirate speak.")
        .build()?;

    let outcome = client
        .complete(
            "What is the capital of France?",
            superglue::CallOptions::default(),
        )
        .await?;
    println!("content: {:?}", outcome.content);
    Ok(())
}
