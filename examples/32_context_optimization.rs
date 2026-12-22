//! Example 32: GlueLLM-style context optimization — dynamic routing, condensing, static tools.
//!
//! Requires `OPENAI_API_KEY`. Uses `tool_mode=Dynamic` so the model first calls `request_tools`,
//! then receives only the matched tool schemas. `condense_tool_messages` collapses each tool
//! round into a single summary message.

#[path = "support/api_key.rs"]
mod api_key;
#[path = "support/base_url.rs"]
mod base_url_support;
#[path = "support/model.rs"]
mod model_support;
#[path = "support/usage.rs"]
mod usage_support;

#[path = "support/context_tools.rs"]
mod context_tools;

use context_tools::register_context_optimization_tools;
use superglue::context::SummarizeContextConfig;
use superglue::tools::ToolMode;
use usage_support::usage_line;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = superglue::Client::builder()
        .api_key(api_key::require_api_key())
        .model(model_support::model())
        .base_url(base_url_support::base_url())
        .system_prompt("You are a helpful assistant. Use tools when needed.")
        .tool_mode(ToolMode::Dynamic)
        .condense_tool_messages(true)
        .summarize_context(SummarizeContextConfig {
            enabled: false,
            threshold: 20,
            keep_recent: 6,
            max_chars: 800_000,
            ..SummarizeContextConfig::default()
        })
        .build()?;

    register_context_optimization_tools(&client).await?;

    let outcome = client
        .complete(
            "What's the weather in Paris?",
            superglue::CallOptions {
                reasoning_effort: Some("none".to_string()),
                ..Default::default()
            },
        )
        .await?;

    println!("content: {:?}", outcome.content);
    println!("{}", usage_line(&outcome));
    println!("rounds: {}", outcome.rounds);

    let condensed = outcome.messages.iter().any(|m| {
        m.content
            .as_ref()
            .and_then(|c| c.as_text())
            .is_some_and(|t| t.contains("[Tool Results]"))
    });
    println!("condensed tool round in history: {condensed}");

    Ok(())
}
