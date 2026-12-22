//! Example 04: Multiple tools registered on one client.

#[path = "support/api_key.rs"]
mod api_key;
#[path = "support/base_url.rs"]
mod base_url_support;
#[path = "support/fn_tool.rs"]
mod fn_tool;
#[path = "support/model.rs"]
mod model_support;
#[path = "support/usage.rs"]
mod usage_support;

use fn_tool::FnTool;
use serde_json::json;
use superglue::tools::ToolSpec;
use usage_support::usage_line;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = superglue::Client::builder()
        .api_key(api_key::require_api_key())
        .model(model_support::model())
        .base_url(base_url_support::base_url())
        .system_prompt("Use the available tools when needed.")
        .build()?;

    client
        .register_tool(
            FnTool::new(
                ToolSpec {
                    name: "add".into(),
                    description: Some("Add two integers.".into()),
                    parameters_schema: json!({
                        "type": "object",
                        "properties": {
                            "a": { "type": "integer" },
                            "b": { "type": "integer" }
                        },
                        "required": ["a", "b"]
                    }),
                    static_tool: false,
                },
                |args| {
                    let a = args.get("a").and_then(|v| v.as_i64()).unwrap_or(0);
                    let b = args.get("b").and_then(|v| v.as_i64()).unwrap_or(0);
                    Ok(json!({ "result": a + b }))
                },
            )
            .into_arc(),
        )
        .await?;

    client
        .register_tool(
            FnTool::new(
                ToolSpec {
                    name: "multiply".into(),
                    description: Some("Multiply two integers.".into()),
                    parameters_schema: json!({
                        "type": "object",
                        "properties": {
                            "a": { "type": "integer" },
                            "b": { "type": "integer" }
                        },
                        "required": ["a", "b"]
                    }),
                    static_tool: false,
                },
                |args| {
                    let a = args.get("a").and_then(|v| v.as_i64()).unwrap_or(0);
                    let b = args.get("b").and_then(|v| v.as_i64()).unwrap_or(0);
                    Ok(json!({ "result": a * b }))
                },
            )
            .into_arc(),
        )
        .await?;

    let outcome = client
        .complete(
            "What is (3 + 4) multiplied by 5? Use the tools.",
            superglue::CallOptions {
                reasoning_effort: Some("none".to_string()),
                ..Default::default()
            },
        )
        .await?;

    println!("content: {:?}", outcome.content);
    println!("rounds: {}", outcome.rounds);
    println!("{}", usage_line(&outcome));
    Ok(())
}
