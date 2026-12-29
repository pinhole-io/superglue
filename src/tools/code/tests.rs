use super::*;
use crate::fixture::{Fixture as _, FixtureError as _};
use crate::tools::{Tool, ToolSpec};
use async_trait::async_trait;

struct AddTool;

#[async_trait]
impl Tool for AddTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "add".into(),
            description: Some("add two numbers".into()),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                }
            }),
            static_tool: false,
        }
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let a = arguments.get("a").and_then(Value::as_i64).unwrap_or(0);
        let b = arguments.get("b").and_then(Value::as_i64).unwrap_or(0);
        Ok(json!({"sum": a + b}))
    }
}

struct SlowTool {
    delay: Duration,
}

#[async_trait]
impl Tool for SlowTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("slow", json!({"type": "object"}))
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        tokio::time::sleep(self.delay).await;
        Ok(arguments)
    }
}

fn allow(names: &[&str]) -> HashSet<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

#[tokio::test]
async fn script_calls_allowlisted_tool_and_reduces() {
    let registry = ToolRegistry::new();
    registry
        .register(std::sync::Arc::new(AddTool))
        .await
        .or_fail();
    let out = execute_code(
        r#"
              const a = await tools.add({a: 2, b: 3});
              const b = await tools.call("add", {a: a.sum, b: 4});
              return { total: b.sum };
            "#,
        &allow(&["add"]),
        &registry,
        CodeLimits::default(),
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], true);
    assert_eq!(out["result"]["total"], 9);
    assert_eq!(out["calls"].as_array().or_fail().len(), 2);
}

#[tokio::test]
async fn promise_all_runs_nested_tools_concurrently() {
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(SlowTool {
            delay: Duration::from_millis(80),
        }))
        .await
        .or_fail();
    let start = std::time::Instant::now();
    let out = execute_code(
        r#"
              const [a, b, c] = await Promise.all([
                tools.slow({id: 1}),
                tools.slow({id: 2}),
                tools.slow({id: 3}),
              ]);
              return [a.id, b.id, c.id];
            "#,
        &allow(&["slow"]),
        &registry,
        CodeLimits::default(),
    )
    .await
    .or_fail();
    let elapsed = start.elapsed();
    assert_eq!(out["ok"], true);
    assert_eq!(out["result"], json!([1, 2, 3]));
    assert!(
        elapsed < Duration::from_millis(200),
        "expected concurrent Promise.all (<200ms), got {elapsed:?}"
    );
}

#[tokio::test]
async fn unknown_tool_is_an_error_result() {
    let registry = ToolRegistry::new();
    let out = execute_code(
        r#"return await tools.missing({});"#,
        &allow(&["add"]),
        &registry,
        CodeLimits::default(),
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], false);
    assert!(
        out["error"]
            .as_str()
            .or_fail()
            .contains("not available to code")
    );
}

#[tokio::test]
async fn cannot_call_code_or_router_from_script() {
    let registry = ToolRegistry::new();
    let out = execute_code(
        r#"return await tools.code({source: "return 1"});"#,
        &allow(&[CODE_TOOL_NAME]),
        &registry,
        CodeLimits::default(),
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], false);
    assert!(out["error"].as_str().or_fail().contains("cannot be called"));
}

#[tokio::test]
async fn empty_source_is_rejected() {
    let registry = ToolRegistry::new();
    let err = execute_code("   ", &allow(&[]), &registry, CodeLimits::default())
        .await
        .err_or_fail();
    assert!(err.to_string().contains("empty"));
}

#[tokio::test]
async fn tight_loop_returns_without_pinning_worker() {
    let registry = ToolRegistry::new();
    let limits = CodeLimits {
        timeout: Duration::from_millis(10),
        max_loop_iterations: 1_000_000,
        ..CodeLimits::default()
    };

    let result = tokio::time::timeout(
        Duration::from_secs(1),
        execute_code("while (true) {}", &allow(&[]), &registry, limits),
    )
    .await
    .or_fail_with("tight loop should return promptly");

    match result {
        Ok(value) => {
            assert_eq!(value["ok"], false);
            assert!(value["error"].as_str().or_fail().contains("loop"));
        }
        Err(err) => assert!(err.to_string().contains("timed out")),
    }
}

#[tokio::test]
async fn pre_cancelled_execution_stops_before_running_code() {
    let registry = ToolRegistry::new();
    let token = CancellationToken::new();
    token.cancel();

    let err = execute_code_with_cancel(
        "while (true) {}",
        &allow(&[]),
        &registry,
        CodeLimits::default(),
        Some(&token),
    )
    .await
    .err_or_fail();

    assert!(err.to_string().contains("cancelled"));
}

#[tokio::test]
async fn console_logs_are_captured_and_capped() {
    let registry = ToolRegistry::new();
    let limits = CodeLimits {
        max_log_entries: 3,
        max_log_chars: 100,
        ..CodeLimits::default()
    };
    let out = execute_code(
        r#"
              console.log("first", {a: 1});
              console.warn("second");
              console.error("third");
              console.info("fourth");
              return 42;
            "#,
        &allow(&[]),
        &registry,
        limits,
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], true);
    assert_eq!(out["result"], 42);
    let logs = out["logs"].as_array().or_fail();
    assert_eq!(logs[0], "first {\"a\":1}");
    assert_eq!(logs[1], "[warn] second");
    assert_eq!(logs[2], "[error] third");
    assert_eq!(logs[3], "[logs truncated]");
}

#[tokio::test]
async fn tools_proxy_supports_introspection_and_avoids_thenable_trap() {
    let registry = ToolRegistry::new();
    let out = execute_code(
        r#"
              const keys = Object.keys(tools);
              const listed = tools.list();
              const hasAdd = 'add' in tools;
              const thenProp = tools.then;
              const resolved = await Promise.resolve(tools);
              return { keys, listed, hasAdd, hasThen: thenProp !== undefined, isTools: resolved === tools };
            "#,
        &allow(&["zeta", "add", CODE_TOOL_NAME, ROUTER_TOOL_NAME]),
        &registry,
        CodeLimits::default(),
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], true);
    assert_eq!(out["result"]["keys"], json!(["add", "zeta"]));
    assert_eq!(out["result"]["listed"], json!(["add", "zeta"]));
    assert_eq!(out["result"]["hasAdd"], true);
    assert_eq!(out["result"]["hasThen"], false);
    assert_eq!(out["result"]["isTools"], true);
}

#[tokio::test]
async fn recursion_limit_and_max_output_chars_are_enforced() {
    let registry = ToolRegistry::new();
    let out = execute_code(
        "function f(n) { return f(n + 1); } return f(0);",
        &allow(&[]),
        &registry,
        CodeLimits {
            max_recursion_depth: 16,
            ..CodeLimits::default()
        },
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], false);
    assert!(out["error"].as_str().or_fail().contains("recursive"));

    let out = execute_code(
        "return 'x'.repeat(200);",
        &allow(&[]),
        &registry,
        CodeLimits {
            max_output_chars: 50,
            ..CodeLimits::default()
        },
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], false);
    assert!(out["error"].as_str().or_fail().contains("max_output_chars"));
}

#[tokio::test]
async fn dangling_promise_does_not_hang() {
    let registry = ToolRegistry::new();
    let out = execute_code(
        "await new Promise(() => {}); return 1;",
        &allow(&[]),
        &registry,
        CodeLimits::default(),
    )
    .await
    .or_fail();
    assert_eq!(out["ok"], false);
    assert!(out["error"].as_str().or_fail().contains("never resolved"));
}
