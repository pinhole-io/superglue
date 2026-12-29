//! Dynamic tool routing — GlueLLM-compatible `request_tools` meta-tool.

use std::collections::HashSet;
use std::sync::LazyLock;

use serde_json::json;

use crate::openai::{ChatMessage, ChatTool, ToolCall};

use super::types::ToolSpec;

mod route;

/// Router meta-tool name (GlueLLM parity).
pub const ROUTER_TOOL_NAME: &str = "request_tools";

/// Programmatic tool-calling meta-tool. The model writes JavaScript that
/// invokes routed tools via `tools.<name>(args)`.
pub const CODE_TOOL_NAME: &str = "code";

/// How tools are exposed to the model each completion round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolMode {
    /// Every registered tool schema is sent on every LLM call.
    #[default]
    Standard,
    /// Only a router tool (+ static tools) until routing selects a subset.
    Dynamic,
    /// Router returns matched tool schemas as data; the model then calls `code`.
    Code,
}

impl ToolMode {
    #[must_use]
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "dynamic" => Self::Dynamic,
            "code" | "programmatic" => Self::Code,
            _ => Self::Standard,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Dynamic => "dynamic",
            Self::Code => "code",
        }
    }

    /// Whether the first LLM round should see `request_tools` instead of the full catalog.
    #[must_use]
    pub const fn uses_router(self) -> bool {
        matches!(self, Self::Dynamic | Self::Code)
    }
}

/// Per-request active tool set for dynamic routing.
#[derive(Debug, Clone)]
pub struct ActiveToolSet {
    mode: ToolMode,
    static_specs: Vec<ToolSpec>,
    dynamic_specs: Vec<ToolSpec>,
    active_specs: Vec<ToolSpec>,
    /// Tools the `code` runtime may invoke (matched dynamic + static).
    callable_specs: Vec<ToolSpec>,
    llm_chat_tools: Vec<ChatTool>,
    llm_chat_tools_raw: Option<Box<serde_json::value::RawValue>>,
    router_spec: Option<ToolSpec>,
    pub routed: bool,
    pub(crate) registry_revision: Option<u64>,
}

fn build_llm_chat_tools_pair(
    specs: &[ToolSpec],
) -> (Vec<ChatTool>, Option<Box<serde_json::value::RawValue>>) {
    let tools: Vec<ChatTool> = specs.iter().map(|s| ChatTool::from(s.clone())).collect();
    let raw = (!tools.is_empty())
        .then(|| serde_json::value::to_raw_value(&tools).ok())
        .flatten();
    (tools, raw)
}

static CODE_TOOL_SPEC: LazyLock<ToolSpec> = LazyLock::new(|| ToolSpec {
    name: CODE_TOOL_NAME.to_string(),
    description: Some(
        "Run async JavaScript that calls the routed tools. Use `await tools.<name>(args)` \
         (or `await tools.call(name, args)`). Each tool call returns a Promise — use \
         `await` for sequential calls and `await Promise.all([...])` for parallel calls. \
         Example: const w = await tools.get_weather({city:\"Paris\"}); return {temp_f: w.temp_f}; \
         Use `console.log(...)` for brief diagnostics if needed. Return the reduced JSON \
         the user needs — do not dump raw tool payloads unless required. `code` and \
         `request_tools` cannot be called from the script."
            .into(),
    ),
    parameters_schema: json!({
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "description": "Async JavaScript body. Call `await tools.<name>({...})` (or `await Promise.all([...])`) and `return` a JSON value."
            }
        },
        "required": ["source"]
    }),
    static_tool: true,
});

/// Build the `code` tool schema shown after routing in [`ToolMode::Code`].
#[must_use]
pub fn build_code_tool_spec() -> ToolSpec {
    CODE_TOOL_SPEC.clone()
}

/// Catalog of matched tools + argument schemas returned by `request_tools` in code mode.
#[must_use]
pub fn build_route_catalog(matched: &[ToolSpec], static_tools: &[ToolSpec]) -> serde_json::Value {
    fn spec_entry(spec: &ToolSpec) -> serde_json::Value {
        json!({
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters_schema,
        })
    }
    json!({
        "tools": matched.iter().map(spec_entry).collect::<Vec<_>>(),
        "static_tools": static_tools.iter().map(spec_entry).collect::<Vec<_>>(),
        "invoke": "Call the `code` tool next with async JavaScript. Use `await tools.<name>(args)` (or `await Promise.all([...])`) and return a JSON value. Example: const w = await tools.get_weather({city:\"Paris\"}); return {temp_f: w.temp_f}; Do not call request_tools again. Do not call static tools such as get_time unless the user asked for the time."
    })
}

/// Router schema for [`ToolMode::Code`]: discover tools, then write `code`.
#[must_use]
pub fn build_code_router_tool_spec(dynamic_tools: &[ToolSpec]) -> ToolSpec {
    let names: Vec<&str> = dynamic_tools.iter().map(|t| t.name.as_str()).collect();
    let names_str = names.join(", ");
    ToolSpec {
        name: ROUTER_TOOL_NAME.to_string(),
        description: Some(format!(
            "Call this first to discover which tools are needed for the user's request. \
             Available tools: {names_str}. Pass the user's query (or a short summary) as the 'query' argument. \
             You will receive each matched tool's name, description, and argument schema, \
             plus a `code` tool (static tools may still be listed). Write async JavaScript that \
             calls `await tools.<name>(args)` instead of invoking matched tools directly. After \
             this catalog result, call `code` — do not stop with a plain-text reply."
        )),
        parameters_schema: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The user's request or a short summary of what tools are needed."
                }
            },
            "required": ["query"]
        }),
        static_tool: false,
    }
}

/// Build the synthetic router tool schema shown to the model in dynamic mode.
#[must_use]
pub fn build_router_tool_spec(dynamic_tools: &[ToolSpec]) -> ToolSpec {
    let names: Vec<&str> = dynamic_tools.iter().map(|t| t.name.as_str()).collect();
    let names_str = names.join(", ");
    ToolSpec {
        name: ROUTER_TOOL_NAME.to_string(),
        description: Some(format!(
            "Call this first to discover which tools are needed for the user's request. \
             Available tools: {names_str}. Pass the user's query (or a short summary) as the 'query' argument. \
             After calling, you will receive the relevant tool schemas."
        )),
        parameters_schema: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The user's request or a short summary of what tools are needed."
                }
            },
            "required": ["query"]
        }),
        static_tool: false,
    }
}

/// Return true when any tool call targets the router meta-tool.
#[must_use]
pub fn is_router_call(tool_calls: &[ToolCall]) -> bool {
    tool_calls
        .iter()
        .filter(|tc| tc.kind == "function")
        .any(|tc| tc.function.name == ROUTER_TOOL_NAME)
}

/// Id of the first `request_tools` call (for the code-mode catalog tool result).
#[must_use]
pub fn router_call_id_from_calls(tool_calls: &[ToolCall]) -> Option<String> {
    tool_calls
        .iter()
        .find(|tc| tc.kind == "function" && tc.function.name == ROUTER_TOOL_NAME)
        .map(|tc| tc.id.clone())
}

/// Return true when any tool call targets the `code` meta-tool.
#[must_use]
pub fn is_code_call(tool_calls: &[ToolCall]) -> bool {
    tool_calls
        .iter()
        .filter(|tc| tc.kind == "function")
        .any(|tc| tc.function.name == CODE_TOOL_NAME)
}

/// Extract the routing query from the first router tool call.
#[must_use]
pub fn router_query_from_calls(tool_calls: &[ToolCall]) -> Option<String> {
    tool_calls
        .iter()
        .filter(|tc| tc.kind == "function" && tc.function.name == ROUTER_TOOL_NAME)
        .find_map(|tc| {
            let raw = tc.function.arguments.trim();
            if raw.is_empty() {
                return None;
            }
            serde_json::from_str::<serde_json::Value>(raw)
                .ok()
                .and_then(|v| v.get("query").and_then(|q| q.as_str()).map(str::to_string))
        })
}

/// Default fast model for routing when `tool_route_model` is unset.
pub const DEFAULT_TOOL_ROUTE_MODEL: &str = "gpt-5.4-nano-2026-03-17-mini";

#[cfg(test)]
mod tests;
