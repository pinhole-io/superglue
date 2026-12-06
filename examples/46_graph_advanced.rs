//! Example 46: advanced graph shapes.
//!
//! The steps are `map` templates. This example needs no API key.
//! It joins an exclusive branch, leaves a loop, stops at a visit cap,
//! starts two targets from one route, runs a child graph, and fans out an array.

use serde_json::{Value, json};
use superglue::graph::Graph;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = superglue::Client::builder().api_key("test").build()?;

    let join = client
        .run_graph(&join_graph()?, json!({"flag": "yes"}))
        .await?;
    expect("join", &join, &json!("taken"))?;

    let leave = client.run_graph(&leave_graph()?, json!({"n": "0"})).await?;
    expect("leave", &leave, &json!("done"))?;

    let cap = client.run_graph(&cap_graph()?, json!({})).await?;
    expect("cap", &cap, &json!("again"))?;

    let both = client.run_graph(&both_graph()?, json!({})).await?;
    expect("both", &both, &json!("LR"))?;

    let child = client
        .run_graph(&child_graph()?, json!({"name": "ada"}))
        .await?;
    expect("child", &child, &json!("child ada"))?;

    let spread = client
        .run_graph(&spread_graph()?, json!({"rows": ["a", "b", "c"]}))
        .await?;
    expect("spread", &spread, &json!(["0:a", "1:b", "2:c"]))?;
    Ok(())
}

fn expect(name: &str, value: &Value, want: &Value) -> Result<(), Box<dyn std::error::Error>> {
    println!("{name}: {value}");
    if value != want {
        return Err(format!("{name} produced {value}").into());
    }
    Ok(())
}

fn join_graph() -> Result<Graph, superglue::graph::GraphError> {
    Graph::builder("join")
        .require("flag")
        .map("read", "{flag}")
        .map("yes", "taken")
        .map("no", "other")
        .map("join", "{yes}")
        .depends("join", ["yes", "no"])
        .when("read", "", json!("yes"), "yes")
        .otherwise("read", "no")
        .output("join")
        .build()
}

fn leave_graph() -> Result<Graph, superglue::graph::GraphError> {
    Graph::builder("leave")
        .require("n")
        .map("start", "{n}")
        .map("tick", "{n}")
        .map("stop", "done")
        .when("start", "", json!("0"), "tick")
        .when("tick", "", json!("1"), "tick")
        .otherwise("tick", "stop")
        .visits("tick", 3)
        .output("stop")
        .build()
}

fn cap_graph() -> Result<Graph, superglue::graph::GraphError> {
    Graph::builder("cap")
        .map("start", "go")
        .map("tick", "again")
        .when("start", "", json!("go"), "tick")
        .when("tick", "", json!("again"), "tick")
        .visits("tick", 3)
        .output("tick")
        .build()
}

fn both_graph() -> Result<Graph, superglue::graph::GraphError> {
    Graph::builder("both")
        .map("gate", "go")
        .map("left", "L")
        .map("right", "R")
        .map("pair", "{left}{right}")
        .depends("pair", ["left", "right"])
        .when_all("gate", "", json!("go"), ["left", "right"])
        .output("pair")
        .build()
}

fn child_graph() -> Result<Graph, superglue::graph::GraphError> {
    let inner = Graph::builder("inner")
        .require("name")
        .map("label", "child {name}")
        .output("label")
        .build()?;
    Graph::builder("outer")
        .require("name")
        .subgraph("box", inner)
        .output("box")
        .build()
}

fn spread_graph() -> Result<Graph, superglue::graph::GraphError> {
    let item = Graph::builder("item")
        .map("line", "{index}:{item}")
        .output("line")
        .build()?;
    Graph::builder("spread")
        .require("rows")
        .fanout("each", "rows", item)
        .output("each")
        .build()
}
