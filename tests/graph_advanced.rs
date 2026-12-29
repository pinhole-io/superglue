//! Advanced scheduler shapes. Host steps do not call a provider.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use superglue::Client;
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::graph::{Graph, GraphCall, GraphError, GraphSpec};

fn client() -> Client {
    Client::builder()
        .api_key("test")
        .build()
        .or_fail_with("client")
}

struct Slow {
    current: Arc<AtomicUsize>,
    max_in_flight: Arc<AtomicUsize>,
    label: &'static str,
}

#[async_trait]
impl GraphCall for Slow {
    async fn call(&self, _client: &Client, _state: &Value) -> Result<Value, GraphError> {
        let now = self.current.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(30)).await;
        self.current.fetch_sub(1, Ordering::SeqCst);
        Ok(Value::String(self.label.into()))
    }
}

#[tokio::test]
async fn exclusive_join_runs_after_the_taken_branch() {
    let skipped = Arc::new(AtomicUsize::new(0));
    let skipped_step = Arc::clone(&skipped);
    let graph = Graph::builder("join")
        .call("grade", |_client, _state| Ok(json!({"pass": true})))
        .call("yes", |_client, _state| Ok(json!("yes")))
        .call("no", move |_client, _state| {
            skipped_step.fetch_add(1, Ordering::SeqCst);
            Ok(json!("no"))
        })
        .call("join", |_client, state| {
            Ok(state.get("yes").cloned().unwrap_or(json!("missing")))
        })
        .depends("join", ["yes", "no"])
        .when("grade", "pass", json!(true), "yes")
        .otherwise("grade", "no")
        .output("join")
        .build()
        .or_fail();

    let answer = client().run_graph(&graph, json!({})).await.or_fail();
    assert_eq!(answer, json!("yes"));
    assert_eq!(skipped.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn exclusive_join_skips_when_both_branches_skip() {
    let graph = Graph::builder("join")
        .call("grade", |_client, _state| Ok(json!({"pass": false})))
        .call("yes", |_client, _state| Ok(json!("yes")))
        .call("no", |_client, _state| Ok(json!("no")))
        .call("join", |_client, _state| Ok(json!("join")))
        .depends("join", ["yes", "no"])
        .when("grade", "pass", json!(true), "yes")
        .when("grade", "pass", json!("nope"), "no")
        .output("join")
        .build()
        .or_fail();

    let error = client().run_graph(&graph, json!({})).await.err_or_fail();
    assert!(matches!(error, GraphError::OutputSkipped(path) if path == "join"));
}

#[tokio::test]
async fn routed_node_waits_for_parallel_deps() {
    let graph = Graph::builder("desk")
        .call("draft", |_client, _state| Ok(json!("d")))
        .call("safety", |_client, _state| Ok(json!({"pass": true})))
        .call("tone", |_client, _state| Ok(json!("calm")))
        .call("coverage", |_client, _state| Ok(json!("yes")))
        .call("hold", |_client, _state| Ok(json!("hold")))
        .call("reply", |_client, state| {
            let tone = state["tone"].as_str().unwrap_or("");
            let coverage = state["coverage"].as_str().unwrap_or("");
            Ok(Value::String(format!("{tone}+{coverage}")))
        })
        .depends("safety", ["draft"])
        .depends("tone", ["draft"])
        .depends("coverage", ["draft"])
        .depends("reply", ["tone", "coverage"])
        .when("safety", "pass", json!(true), "reply")
        .otherwise("safety", "hold")
        .write("hold", "answer")
        .write("reply", "answer")
        .output("answer")
        .build()
        .or_fail();

    let answer = client().run_graph(&graph, json!({})).await.or_fail();
    assert_eq!(answer, json!("calm+yes"));
}

#[tokio::test]
async fn loop_leaves_before_the_visit_cap() {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_step = Arc::clone(&hits);
    let graph = Graph::builder("leave")
        .call("start", |_client, _state| Ok(json!("go")))
        .call("tick", move |_client, _state| {
            let step = hits_step.fetch_add(1, Ordering::SeqCst);
            Ok(json!(step))
        })
        .call("done", |_client, _state| Ok(json!("done")))
        .when_fn("start", "tick", |_| true)
        .when("tick", "", json!(0), "tick")
        .when("tick", "", json!(1), "done")
        .visits("tick", 5)
        .output("done")
        .build()
        .or_fail();

    let answer = client().run_graph(&graph, json!({})).await.or_fail();
    assert_eq!(answer, json!("done"));
    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn loop_does_not_wait_again_for_a_finished_dep() {
    let setup_hits = Arc::new(AtomicUsize::new(0));
    let body_hits = Arc::new(AtomicUsize::new(0));
    let setup_step = Arc::clone(&setup_hits);
    let body_step = Arc::clone(&body_hits);
    let graph = Graph::builder("again")
        .call("setup", move |_client, _state| {
            setup_step.fetch_add(1, Ordering::SeqCst);
            Ok(json!("ready"))
        })
        .call("start", |_client, _state| Ok(json!("go")))
        .call("body", move |_client, _state| {
            body_step.fetch_add(1, Ordering::SeqCst);
            Ok(json!("body"))
        })
        .depends("body", ["setup"])
        .visits("body", 2)
        .when_fn("start", "body", |_| true)
        .when_fn("body", "body", |_| true)
        .output("body")
        .build()
        .or_fail();

    let answer = client().run_graph(&graph, json!({})).await.or_fail();
    assert_eq!(answer, json!("body"));
    assert_eq!(setup_hits.load(Ordering::SeqCst), 1);
    assert_eq!(body_hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn when_all_starts_both_targets_in_one_wave() {
    let current = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let graph = Graph::builder("both")
        .call("gate", |_client, _state| Ok(json!("go")))
        .call_with(
            "left",
            Arc::new(Slow {
                current: Arc::clone(&current),
                max_in_flight: Arc::clone(&max_in_flight),
                label: "L",
            }),
        )
        .call_with(
            "right",
            Arc::new(Slow {
                current,
                max_in_flight: Arc::clone(&max_in_flight),
                label: "R",
            }),
        )
        .call("pair", |_client, state| {
            let left = state["left"].as_str().unwrap_or("");
            let right = state["right"].as_str().unwrap_or("");
            Ok(Value::String(format!("{left}{right}")))
        })
        .depends("pair", ["left", "right"])
        .when_all("gate", "", json!("go"), ["left", "right"])
        .output("pair")
        .build()
        .or_fail();

    let run = client().run_graph_traced(&graph, json!({})).await.or_fail();
    assert_eq!(run.value(), &json!("LR"));
    assert!(max_in_flight.load(Ordering::SeqCst) >= 2);
    let diagram = run.mermaid();
    assert_eq!(diagram.matches("-->").count(), 4);
    assert!(!diagram.contains("-.->"));
}

#[tokio::test]
async fn when_all_same_write_key_conflicts() {
    let graph = Graph::builder("conflict")
        .call("gate", |_client, _state| Ok(json!("go")))
        .call("x", |_client, _state| Ok(json!(1)))
        .call("y", |_client, _state| Ok(json!(2)))
        .when_all("gate", "", json!("go"), ["x", "y"])
        .write("x", "out")
        .write("y", "out")
        .output("out")
        .build()
        .or_fail();
    let error = client().run_graph(&graph, json!({})).await.err_or_fail();
    assert!(matches!(error, GraphError::StateConflict(key) if key == "out"));
}

#[tokio::test]
async fn exhausted_target_does_not_block_the_other_target() {
    let again = Arc::new(AtomicUsize::new(0));
    let tail = Arc::new(AtomicUsize::new(0));
    let again_step = Arc::clone(&again);
    let tail_step = Arc::clone(&tail);
    let graph = Graph::builder("cap")
        .call("start", |_client, _state| Ok(json!("go")))
        .call("again", move |_client, _state| {
            again_step.fetch_add(1, Ordering::SeqCst);
            Ok(json!("a"))
        })
        .call("chooser", |_client, _state| Ok(json!("c")))
        .call("tail", move |_client, _state| {
            tail_step.fetch_add(1, Ordering::SeqCst);
            Ok(json!("t"))
        })
        .when_fn("start", "again", |_| true)
        .when_fn("again", "chooser", |_| true)
        .when_fn_all("chooser", ["again", "tail"], |_| true)
        .visits("again", 1)
        .visits("chooser", 2)
        .output("tail")
        .build()
        .or_fail();

    let answer = client().run_graph(&graph, json!({})).await.or_fail();
    assert_eq!(answer, json!("t"));
    assert_eq!(again.load(Ordering::SeqCst), 1);
    assert_eq!(tail.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn subgraph_writes_only_the_child_output() {
    let child = Graph::builder("child")
        .call("inner", |_client, _state| Ok(json!("secret")))
        .output("inner")
        .build()
        .or_fail();
    let graph = Graph::builder("parent")
        .subgraph("box", child)
        .output("box")
        .build()
        .or_fail();
    let answer = client().run_graph(&graph, json!({})).await.or_fail();
    assert_eq!(answer, json!("secret"));
}

#[tokio::test]
async fn parent_read_of_a_child_key_is_missing() {
    let child = Graph::builder("child")
        .call("inner", |_client, _state| Ok(json!("secret")))
        .output("inner")
        .build()
        .or_fail();
    let graph = Graph::builder("parent")
        .subgraph("box", child)
        .map("after", "{inner}")
        .depends("after", ["box"])
        .output("after")
        .build()
        .or_fail();
    let error = client().run_graph(&graph, json!({})).await.err_or_fail();
    assert!(matches!(error, GraphError::MissingKey(path) if path == "inner"));
}

#[tokio::test]
async fn fanout_preserves_item_order() {
    let body = Graph::builder("body")
        .map("line", "{index}:{item}")
        .output("line")
        .build()
        .or_fail();
    let graph = Graph::builder("spread")
        .fanout("each", "rows", body)
        .output("each")
        .build()
        .or_fail();
    let answer = client()
        .run_graph(&graph, json!({"rows": ["a", "b", "c"]}))
        .await
        .or_fail();
    assert_eq!(answer, json!(["0:a", "1:b", "2:c"]));
}

#[tokio::test]
async fn fanout_empty_array_writes_empty() {
    let body = Graph::builder("body")
        .map("line", "{item}")
        .output("line")
        .build()
        .or_fail();
    let graph = Graph::builder("spread")
        .fanout("each", "rows", body)
        .output("each")
        .build()
        .or_fail();
    let answer = client()
        .run_graph(&graph, json!({"rows": []}))
        .await
        .or_fail();
    assert_eq!(answer, json!([]));
}

#[tokio::test]
async fn fanout_rejects_a_non_array() {
    let body = Graph::builder("body")
        .map("line", "{item}")
        .output("line")
        .build()
        .or_fail();
    let graph = Graph::builder("spread")
        .fanout("each", "rows", body)
        .output("each")
        .build()
        .or_fail();
    let error = client()
        .run_graph(&graph, json!({"rows": "no"}))
        .await
        .err_or_fail();
    assert!(matches!(error, GraphError::BadType(path) if path == "rows"));
}

#[tokio::test]
async fn fanout_rejects_more_than_256_items() {
    let body = Graph::builder("body")
        .map("line", "{item}")
        .output("line")
        .build()
        .or_fail();
    let graph = Graph::builder("spread")
        .fanout("each", "rows", body)
        .output("each")
        .build()
        .or_fail();
    let rows = vec![json!(1); 257];
    let error = client()
        .run_graph(&graph, json!({"rows": rows}))
        .await
        .err_or_fail();
    assert!(matches!(error, GraphError::FanoutLimit(256)));
}

#[tokio::test]
async fn fanout_child_error_fails_the_node() {
    let body = Graph::builder("body")
        .call("bad", |_client, _state| Err(GraphError::BadTemplate))
        .output("bad")
        .build()
        .or_fail();
    let graph = Graph::builder("spread")
        .fanout("each", "rows", body)
        .output("each")
        .build()
        .or_fail();
    let error = client()
        .run_graph(&graph, json!({"rows": ["a"]}))
        .await
        .err_or_fail();
    assert!(matches!(error, GraphError::BadTemplate));
}

#[tokio::test]
async fn subgraph_depth_nine_returns_graph_depth() {
    let mut graph = Graph::builder("leaf")
        .map("v", "ok")
        .output("v")
        .build()
        .or_fail();
    for _ in 0..9 {
        graph = Graph::builder("nest")
            .subgraph("box", graph)
            .output("box")
            .build()
            .or_fail();
    }
    let error = client().run_graph(&graph, json!({})).await.err_or_fail();
    assert!(matches!(error, GraphError::GraphDepth(8)));
}

#[test]
fn empty_route_and_repeated_target_fail_at_build() {
    let empty = Graph::builder("empty")
        .map("a", "a")
        .when_all("a", "", json!("a"), Vec::<String>::new())
        .output("a")
        .build()
        .err_or_fail();
    assert!(matches!(empty, GraphError::EmptyRoute(id) if id == "a"));

    let repeated = Graph::builder("repeat")
        .map("a", "a")
        .map("b", "b")
        .when_all("a", "", json!("a"), ["b", "b"])
        .output("a")
        .build()
        .err_or_fail();
    assert!(matches!(repeated, GraphError::DuplicateTarget(id) if id == "b"));
}

#[tokio::test]
async fn spec_round_trip_keeps_targets_fanout_and_subgraph() {
    let body = Graph::builder("body")
        .map("line", "{index}:{item}")
        .output("line")
        .build()
        .or_fail();
    let child = Graph::builder("child")
        .map("label", "box")
        .output("label")
        .build()
        .or_fail();
    let graph = Graph::builder("spec")
        .map("gate", "go")
        .map("left", "L")
        .map("right", "R")
        .map("tail", "T")
        .map("other", "O")
        .fanout("each", "rows", body)
        .subgraph("box", child)
        .when_all("gate", "", json!("go"), ["left", "right"])
        .otherwise_all("gate", ["tail", "other"])
        .output("each")
        .build()
        .or_fail();
    let spec = graph.to_spec().or_fail();
    let gate = spec.nodes.iter().find(|node| node.id == "gate").or_fail();
    assert!(gate.when[0].target.is_none());
    assert_eq!(
        gate.when[0].targets,
        vec!["left".to_string(), "right".to_string()]
    );
    assert_eq!(
        gate.otherwise.as_ref().map(|spec| spec.targets().to_vec()),
        Some(vec!["tail".to_string(), "other".to_string()])
    );
    let encoded = spec.to_json().or_fail();
    assert!(encoded.contains("\"targets\":[\"left\",\"right\"]"));
    assert!(encoded.contains("\"otherwise\":[\"tail\",\"other\"]"));
    assert!(encoded.contains("\"kind\":\"fanout\""));
    assert!(encoded.contains("\"kind\":\"subgraph\""));

    let loaded = Graph::from_spec(GraphSpec::from_json(&encoded).or_fail()).or_fail();
    let answer = client()
        .run_graph(&loaded, json!({"rows": ["a", "b"]}))
        .await
        .or_fail();
    assert_eq!(answer, json!(["0:a", "1:b"]));
}

#[tokio::test]
async fn old_when_target_string_still_loads() {
    let raw = r#"{"name":"old","output":"yes","nodes":[{"id":"grade","step":{"kind":"map","template":"yes"},"when":[{"path":"","equals":"yes","target":"yes"}],"otherwise":"no"},{"id":"yes","step":{"kind":"map","template":"yes"}},{"id":"no","step":{"kind":"map","template":"no"}}]}"#;
    let graph = Graph::from_spec(GraphSpec::from_json(raw).or_fail()).or_fail();
    let answer = client().run_graph(&graph, json!({})).await.or_fail();
    assert_eq!(answer, json!("yes"));
}

#[test]
fn when_with_target_and_targets_is_invalid() {
    let raw = r#"{"name":"bad","output":"yes","nodes":[{"id":"grade","step":{"kind":"map","template":"yes"},"when":[{"path":"","equals":"yes","target":"yes","targets":["no"]}]},{"id":"yes","step":{"kind":"map","template":"yes"}},{"id":"no","step":{"kind":"map","template":"no"}}]}"#;
    let spec = GraphSpec::from_json(raw).or_fail();
    let error = Graph::from_spec(spec).err_or_fail();
    assert!(matches!(error, GraphError::InvalidSpec));
}
