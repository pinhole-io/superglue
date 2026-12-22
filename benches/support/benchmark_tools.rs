//! Nine-tool fixture matching GlueLLM's dynamic routing benchmark.

#[path = "benchmark_fat.rs"]
mod benchmark_fat;

use superglue::tools::{ToolInvokeError, ToolRegistry};

pub use benchmark_fat::{FAT_RAW_CHARS, all_benchmark_tools, fat_benchmark_tools};

/// Register the full 9-tool GlueLLM-style set on a registry (wiremock / tests).
pub async fn register_benchmark_tools(registry: &ToolRegistry) -> Result<(), ToolInvokeError> {
    for tool in all_benchmark_tools() {
        registry.register(tool).await?;
    }
    Ok(())
}

/// Register [`fat_benchmark_tools`] on a registry (wiremock / tests).
pub async fn register_fat_benchmark_tools(
    registry: &ToolRegistry,
    raw_chars: usize,
) -> Result<(), ToolInvokeError> {
    for tool in fat_benchmark_tools(raw_chars).await {
        registry.register(tool).await?;
    }
    Ok(())
}
