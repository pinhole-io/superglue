//! Example 08: Custom `base_url` for OpenAI-compatible providers (Ollama, etc.).

#[path = "support/api_key.rs"]
mod api_key;
#[path = "support/base_url.rs"]
mod base_url_support;
#[path = "support/model.rs"]
mod model_support;

use api_key::require_api_key;
use base_url_support::base_url;
use model_support::model;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = require_api_key();
    let url = base_url();
    let m = model();

    println!("Using base_url={url} model={m}");

    let client = superglue::Client::builder()
        .api_key(key)
        .model(m)
        .base_url(url)
        .build()?;

    let outcome = client
        .complete(
            "Reply with exactly one word: ok.",
            superglue::CallOptions::default(),
        )
        .await?;

    println!("content: {:?}", outcome.content);
    Ok(())
}
