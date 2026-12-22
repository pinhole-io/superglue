//! Register the nine-tool GlueLLM-style set used by context optimization examples.

#[path = "../../benches/support/benchmark_core.rs"]
mod benchmark_core;

use superglue::Client;

/// Weather + forecast + flights + hotel + calc + FX + translate + country + pinned `get_time`.
pub async fn register_context_optimization_tools(
    client: &Client,
) -> Result<(), Box<dyn std::error::Error>> {
    for tool in benchmark_core::all_benchmark_tools() {
        client.register_tool(tool).await?;
    }
    Ok(())
}
