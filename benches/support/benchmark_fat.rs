//! Fat-payload wrappers around the nine-tool GlueLLM fixture.

#[path = "benchmark_core.rs"]
mod benchmark_core;

use std::sync::Arc;

use serde_json::json;
use superglue::fixture::Fixture as _;
use superglue::tools::{Tool, ToolInvokeError};

pub use benchmark_core::all_benchmark_tools;

/// Size of the synthetic `raw` dump attached to each fat-payload tool result.
///
/// ~40k chars per tool is large enough that a 6-tool chain exceeds ~50k tokens
/// in the next LLM round if dumps are stuffed into chat. Benches set
/// `tool_result_max_chars` above this size when they need the full dump.
pub const FAT_RAW_CHARS: usize = 40_000;

/// Same tools with a bulky `raw` field so programmatic calling can drop intermediates.
pub async fn fat_benchmark_tools(raw_chars: usize) -> Vec<Arc<dyn Tool>> {
    let blob = "x".repeat(raw_chars);
    let mut tools = Vec::new();
    for tool in all_benchmark_tools() {
        let spec = tool.spec();
        let mut result = tool
            .call(json!({}))
            .await
            .or_fail_with("benchmark fixture tools do not fail");
        if !spec.static_tool
            && let Some(obj) = result.as_object_mut()
        {
            obj.insert("raw".into(), json!(blob));
        }
        tools.push(Arc::new(FatJsonTool { spec, result }) as Arc<dyn Tool>);
    }
    tools
}

struct FatJsonTool {
    spec: superglue::tools::ToolSpec,
    result: serde_json::Value,
}

#[async_trait::async_trait]
impl Tool for FatJsonTool {
    fn spec(&self) -> superglue::tools::ToolSpec {
        self.spec.clone()
    }

    async fn call(&self, _args: serde_json::Value) -> Result<serde_json::Value, ToolInvokeError> {
        Ok(self.result.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fat_payloads_skip_static_get_time() {
        let tools = fat_benchmark_tools(128).await;
        let time = tools
            .iter()
            .find(|t| t.spec().name == "get_time")
            .or_fail_with("get_time");
        let value = time.call(json!({})).await.or_fail_with("call");
        assert_eq!(value["time"], "12:00Z");
        assert!(value.get("raw").is_none());

        let weather = tools
            .iter()
            .find(|t| t.spec().name == "get_weather")
            .or_fail_with("get_weather");
        let value = weather.call(json!({})).await.or_fail_with("call");
        assert_eq!(value["raw"].as_str().or_fail().len(), 128);
    }
}
