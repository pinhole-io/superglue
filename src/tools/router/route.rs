use super::*;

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
