//! Dynamic tool routing — GlueLLM-compatible `request_tools` meta-tool.

use std::collections::HashSet;
use std::sync::LazyLock;

use serde_json::json;

use crate::openai::{ChatMessage, ChatTool, ToolCall};

use super::types::ToolSpec;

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

impl ActiveToolSet {
    /// Build from all registered specs and the configured tool mode.
    #[must_use]
    pub fn new(all_specs: Vec<ToolSpec>, mode: ToolMode) -> Self {
        if !mode.uses_router() || all_specs.is_empty() {
            let (llm_chat_tools, llm_chat_tools_raw) = build_llm_chat_tools_pair(&all_specs);
            return Self {
                mode,
                static_specs: Vec::new(),
                dynamic_specs: Vec::new(),
                active_specs: all_specs,
                callable_specs: Vec::new(),
                llm_chat_tools,
                llm_chat_tools_raw,
                router_spec: None,
                routed: false,
                registry_revision: None,
            };
        }

        let static_specs: Vec<_> = all_specs
            .iter()
            .filter(|s| s.static_tool)
            .cloned()
            .collect();
        let dynamic_specs: Vec<_> = all_specs
            .iter()
            .filter(|s| !s.static_tool)
            .cloned()
            .collect();

        if dynamic_specs.is_empty() {
            if mode == ToolMode::Code {
                let mut active_specs = vec![build_code_tool_spec()];
                active_specs.extend(static_specs.clone());
                let (llm_chat_tools, llm_chat_tools_raw) = build_llm_chat_tools_pair(&active_specs);
                return Self {
                    mode,
                    static_specs: static_specs.clone(),
                    dynamic_specs,
                    active_specs,
                    callable_specs: static_specs,
                    llm_chat_tools,
                    llm_chat_tools_raw,
                    router_spec: None,
                    routed: true,
                    registry_revision: None,
                };
            }
            let (llm_chat_tools, llm_chat_tools_raw) = build_llm_chat_tools_pair(&static_specs);
            return Self {
                mode,
                static_specs: static_specs.clone(),
                dynamic_specs,
                active_specs: static_specs,
                callable_specs: Vec::new(),
                llm_chat_tools,
                llm_chat_tools_raw,
                router_spec: None,
                routed: true,
                registry_revision: None,
            };
        }

        let router_spec = Some(match mode {
            ToolMode::Code => build_code_router_tool_spec(&dynamic_specs),
            _ => build_router_tool_spec(&dynamic_specs),
        });
        let mut active_specs = Vec::with_capacity(1 + static_specs.len());
        if let Some(ref router) = router_spec {
            active_specs.push(router.clone());
        }
        active_specs.extend(static_specs.clone());
        let (llm_chat_tools, llm_chat_tools_raw) = build_llm_chat_tools_pair(&active_specs);

        Self {
            mode,
            static_specs,
            dynamic_specs,
            active_specs,
            callable_specs: Vec::new(),
            llm_chat_tools,
            llm_chat_tools_raw,
            router_spec,
            routed: false,
            registry_revision: None,
        }
    }

    #[must_use]
    pub fn specs_for_llm(&self) -> Option<&[ToolSpec]> {
        if self.active_specs.is_empty() {
            None
        } else {
            Some(&self.active_specs)
        }
    }

    /// Pre-built OpenAI `tools[]` entries for the active set (avoids per-request cloning).
    #[must_use]
    pub fn chat_tools_for_llm(&self) -> Option<&[ChatTool]> {
        if self.llm_chat_tools.is_empty() {
            None
        } else {
            Some(&self.llm_chat_tools)
        }
    }

    /// Pre-serialized OpenAI `tools[]` JSON for the active set.
    #[must_use]
    pub fn chat_tools_raw_for_llm(&self) -> Option<&serde_json::value::RawValue> {
        self.llm_chat_tools_raw.as_deref()
    }

    pub fn apply_route(&mut self, matched: Vec<ToolSpec>) {
        if self.mode == ToolMode::Code {
            self.apply_code_route(matched);
            return;
        }
        self.active_specs = matched;
        self.active_specs.extend(self.static_specs.clone());
        self.active_specs.sort_by(|a, b| a.name.cmp(&b.name));
        (self.llm_chat_tools, self.llm_chat_tools_raw) =
            build_llm_chat_tools_pair(&self.active_specs);
        self.router_spec = None;
        self.routed = true;
    }

    /// After routing in [`ToolMode::Code`], expose only `code` (+ static tools).
    /// Merges newly matched tools with any previously routed callable tools.
    pub fn apply_code_route(&mut self, matched: Vec<ToolSpec>) {
        let mut seen: HashSet<String> = self
            .callable_specs
            .iter()
            .filter(|s| !s.static_tool)
            .map(|s| s.name.clone())
            .collect();
        let mut merged: Vec<ToolSpec> = self
            .callable_specs
            .iter()
            .filter(|s| !s.static_tool)
            .cloned()
            .collect();
        for spec in matched {
            if !spec.static_tool && seen.insert(spec.name.clone()) {
                merged.push(spec);
            }
        }
        merged.extend(self.static_specs.clone());
        self.callable_specs = merged;
        let mut active_specs = vec![build_code_tool_spec()];
        active_specs.extend(self.static_specs.clone());
        self.active_specs = active_specs;
        (self.llm_chat_tools, self.llm_chat_tools_raw) =
            build_llm_chat_tools_pair(&self.active_specs);
        self.router_spec = None;
        self.routed = true;
    }

    /// Restore previously routed dynamic tools from prior `request_tools` catalog messages
    /// so multi-turn conversations can call `code` directly without re-routing, while keeping
    /// `request_tools` available for discovering additional tools.
    pub fn restore_routed_from_messages(&mut self, messages: &[ChatMessage]) {
        if self.mode != ToolMode::Code || self.dynamic_specs.is_empty() {
            return;
        }
        let mut prior_names = HashSet::new();
        let mut saw_catalog = false;
        for msg in messages {
            if msg.role != "tool" || msg.name.as_deref() != Some(ROUTER_TOOL_NAME) {
                continue;
            }
            let Some(text) = msg.content.as_ref().and_then(|c| c.as_text()) else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(text) else {
                continue;
            };
            if let Some(tools) = val.get("tools").and_then(|v| v.as_array()) {
                saw_catalog = true;
                for entry in tools {
                    if let Some(name) = entry.get("name").and_then(|n| n.as_str()) {
                        prior_names.insert(name.to_string());
                    }
                }
            }
        }
        if !saw_catalog {
            return;
        }
        let mut callable: Vec<ToolSpec> = self
            .dynamic_specs
            .iter()
            .filter(|s| prior_names.contains(&s.name))
            .cloned()
            .collect();
        callable.extend(self.static_specs.clone());
        self.callable_specs = callable;
        let mut active_specs = vec![build_code_tool_spec()];
        if let Some(ref router) = self.router_spec {
            active_specs.push(router.clone());
        }
        active_specs.extend(self.static_specs.clone());
        self.active_specs = active_specs;
        (self.llm_chat_tools, self.llm_chat_tools_raw) =
            build_llm_chat_tools_pair(&self.active_specs);
        self.routed = true;
    }

    /// Preserve any previously routed dynamic tool names after refreshing registry specs.
    pub fn restore_routed_names(&mut self, routed_names: &HashSet<String>, keep_router: bool) {
        if self.mode != ToolMode::Code || self.dynamic_specs.is_empty() {
            return;
        }
        let mut callable: Vec<ToolSpec> = self
            .dynamic_specs
            .iter()
            .filter(|s| routed_names.contains(&s.name))
            .cloned()
            .collect();
        callable.extend(self.static_specs.clone());
        self.callable_specs = callable;
        let mut active_specs = vec![build_code_tool_spec()];
        if keep_router {
            if let Some(ref router) = self.router_spec {
                active_specs.push(router.clone());
            }
        } else {
            self.router_spec = None;
        }
        active_specs.extend(self.static_specs.clone());
        self.active_specs = active_specs;
        (self.llm_chat_tools, self.llm_chat_tools_raw) =
            build_llm_chat_tools_pair(&self.active_specs);
        self.routed = true;
    }

    /// JSON catalog returned as the `request_tools` result in code mode.
    #[must_use]
    pub fn route_catalog(&self, matched: &[ToolSpec]) -> serde_json::Value {
        build_route_catalog(matched, &self.static_specs)
    }

    /// Names the `code` runtime may invoke after a successful code-mode route.
    #[must_use]
    pub fn code_allowlist(&self) -> std::collections::HashSet<String> {
        self.callable_specs.iter().map(|s| s.name.clone()).collect()
    }

    #[must_use]
    pub fn mode(&self) -> ToolMode {
        self.mode
    }

    #[must_use]
    pub fn dynamic_specs(&self) -> &[ToolSpec] {
        &self.dynamic_specs
    }

    #[must_use]
    pub fn static_specs(&self) -> &[ToolSpec] {
        &self.static_specs
    }

    #[must_use]
    pub fn has_router(&self) -> bool {
        self.router_spec.is_some()
    }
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
mod tests {
    use super::*;

    use crate::fixture::Fixture as _;

    #[test]
    fn build_router_spec_lists_dynamic_tools() {
        let specs = [
            ToolSpec {
                name: "get_weather".into(),
                description: Some("Weather".into()),
                parameters_schema: json!({}),
                static_tool: false,
            },
            ToolSpec {
                name: "always_on".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: true,
            },
        ];
        let router = build_router_tool_spec(&[specs[0].clone()]);
        assert_eq!(router.name, ROUTER_TOOL_NAME);
        assert!(router.description.or_fail().contains("get_weather"));
    }

    #[test]
    fn active_set_dynamic_starts_with_router_and_static() {
        let specs = vec![
            ToolSpec {
                name: "pinned".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: true,
            },
            ToolSpec {
                name: "dynamic_a".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: false,
            },
        ];
        let set = ActiveToolSet::new(specs, ToolMode::Dynamic);
        assert!(set.has_router());
        assert_eq!(set.specs_for_llm().or_fail().len(), 2);
        assert_eq!(set.specs_for_llm().or_fail()[0].name, ROUTER_TOOL_NAME);
        assert_eq!(set.specs_for_llm().or_fail()[1].name, "pinned");
    }

    #[test]
    fn apply_route_sorts_routed_tools_by_name() {
        let spec = |name: &str, static_tool| ToolSpec {
            name: name.into(),
            description: None,
            parameters_schema: json!({}),
            static_tool,
        };
        let specs = vec![spec("mid", true), spec("alpha", false), spec("zeta", false)];
        let mut set = ActiveToolSet::new(specs.clone(), ToolMode::Dynamic);
        set.apply_route(vec![specs[2].clone(), specs[1].clone()]);
        let names: Vec<_> = set
            .specs_for_llm()
            .or_fail()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(names, vec!["alpha", "mid", "zeta"]);
    }

    #[test]
    fn is_router_call_detects_request_tools() {
        let tc = ToolCall {
            id: "1".into(),
            kind: "function".into(),
            function: crate::openai::FunctionCall {
                name: ROUTER_TOOL_NAME.into(),
                arguments: r#"{"query":"weather"}"#.into(),
            },
        };
        assert!(is_router_call(&[tc]));
    }

    #[test]
    fn tool_mode_parse_accepts_code_aliases() {
        assert_eq!(ToolMode::parse("code"), ToolMode::Code);
        assert_eq!(ToolMode::parse("programmatic"), ToolMode::Code);
        assert_eq!(ToolMode::parse("dynamic"), ToolMode::Dynamic);
        assert_eq!(ToolMode::parse("standard"), ToolMode::Standard);
    }

    #[test]
    fn code_mode_starts_with_router_and_static() {
        let specs = vec![
            ToolSpec {
                name: "pinned".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: true,
            },
            ToolSpec {
                name: "dynamic_a".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: false,
            },
        ];
        let set = ActiveToolSet::new(specs, ToolMode::Code);
        assert!(set.has_router());
        let names: Vec<_> = set
            .specs_for_llm()
            .or_fail()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(names, vec![ROUTER_TOOL_NAME, "pinned"]);
        assert!(
            set.specs_for_llm()
                .or_fail()
                .iter()
                .any(|s| s.description.as_deref().is_some_and(|d| d.contains("code")))
        );
    }

    #[test]
    fn apply_code_route_exposes_code_and_static_only() {
        let specs = vec![
            ToolSpec {
                name: "pinned".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: true,
            },
            ToolSpec {
                name: "get_weather".into(),
                description: Some("Weather".into()),
                parameters_schema: json!({"type":"object"}),
                static_tool: false,
            },
        ];
        let mut set = ActiveToolSet::new(specs.clone(), ToolMode::Code);
        set.apply_route(vec![specs[1].clone()]);
        let names: Vec<_> = set
            .specs_for_llm()
            .or_fail()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(names, vec![CODE_TOOL_NAME, "pinned"]);
        assert!(set.code_allowlist().contains("get_weather"));
        assert!(set.code_allowlist().contains("pinned"));
        let catalog = set.route_catalog(&[specs[1].clone()]);
        assert_eq!(catalog["tools"][0]["name"], "get_weather");
        assert_eq!(catalog["static_tools"][0]["name"], "pinned");
        let invoke = catalog["invoke"].as_str().or_fail();
        assert!(invoke.contains("async JavaScript"));
        assert!(invoke.contains("await tools."));
        assert!(invoke.contains("Promise.all"));
        assert!(invoke.contains("Do not call request_tools again"));
    }

    #[test]
    fn code_tool_spec_teaches_async_await() {
        let spec = build_code_tool_spec();
        let desc = spec.description.or_fail();
        assert!(desc.contains("async JavaScript"));
        assert!(desc.contains("await tools."));
        assert!(desc.contains("Promise.all"));
        assert!(desc.contains("temp_f"));
    }

    #[test]
    fn all_static_tools_in_code_mode_skip_router_and_expose_code() {
        let specs = vec![ToolSpec {
            name: "pinned".into(),
            description: None,
            parameters_schema: json!({}),
            static_tool: true,
        }];
        let set = ActiveToolSet::new(specs, ToolMode::Code);
        assert!(!set.has_router());
        assert!(set.routed);
        let names: Vec<_> = set
            .specs_for_llm()
            .or_fail()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(names, vec![CODE_TOOL_NAME, "pinned"]);
        assert!(set.code_allowlist().contains("pinned"));
    }

    #[test]
    fn restore_routed_from_messages_keeps_prior_allowlist_and_merges_new_routes() {
        let specs = vec![
            ToolSpec {
                name: "pinned".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: true,
            },
            ToolSpec {
                name: "get_weather".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: false,
            },
            ToolSpec {
                name: "calculate".into(),
                description: None,
                parameters_schema: json!({}),
                static_tool: false,
            },
        ];
        let prior_messages = vec![ChatMessage {
            role: "tool".into(),
            content: Some(crate::openai::MessageContent::Text(
                json!({"tools": [{"name": "get_weather"}], "static_tools": []}).to_string(),
            )),
            tool_calls: None,
            tool_call_id: Some("call_router".into()),
            name: Some(ROUTER_TOOL_NAME.into()),
            refusal: None,
            provider_blocks: None,
        }];
        let mut set = ActiveToolSet::new(specs.clone(), ToolMode::Code);
        set.restore_routed_from_messages(&prior_messages);
        assert!(set.routed);
        assert!(set.has_router());
        assert!(set.code_allowlist().contains("get_weather"));
        assert!(set.code_allowlist().contains("pinned"));
        assert!(!set.code_allowlist().contains("calculate"));
        let names: Vec<_> = set
            .specs_for_llm()
            .or_fail()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert!(names.contains(&CODE_TOOL_NAME));
        assert!(names.contains(&ROUTER_TOOL_NAME));

        set.apply_route(vec![specs[2].clone()]);
        assert!(set.code_allowlist().contains("get_weather"));
        assert!(set.code_allowlist().contains("calculate"));
        assert!(!set.has_router());
    }
}
