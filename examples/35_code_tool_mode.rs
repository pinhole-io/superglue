//! Example 35: programmatic tool calling (`tool_mode=Code`).
//!
//! The model first calls `request_tools`, receives matched tool schemas as JSON,
//! then writes JavaScript for the singular `code` tool.
//!
//! Requires `OPENAI_API_KEY`.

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
use superglue::tools::ToolMode;
use usage_support::usage_line;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = superglue::Client::builder()
        .api_key(api_key::require_api_key())
        .model(model_support::model())
        .base_url(base_url_support::base_url())
        .system_prompt(
            "You are a helpful assistant. Call request_tools first, then use the code \
             tool to invoke matched tools from async JavaScript. Use `await tools.<name>(args)` \
             (or `await Promise.all([...])` for parallel calls). Example: \
             const w = await tools.get_weather({city:\"Paris\"}); return {temp: w.temp};",
        )
        .tool_mode(ToolMode::Code)
        .build()?;

    register_context_optimization_tools(&client).await?;

    let outcome = client
        .complete(
            "What's the weather in Paris? Return only the temperature.",
            superglue::CallOptions {
                reasoning_effort: Some("none".to_string()),
                ..Default::default()
            },
        )
        .await?;

    println!("content: {:?}", outcome.content);
    println!("{}", usage_line(&outcome));
    println!("rounds: {}", outcome.rounds);

    let used_code = outcome.messages.iter().any(|m| {
        m.name.as_deref() == Some("code")
            || m.tool_calls
                .as_ref()
                .is_some_and(|calls| calls.iter().any(|c| c.function.name == "code"))
    });
    println!("used code tool: {used_code}");

    Ok(())
}
