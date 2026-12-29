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
