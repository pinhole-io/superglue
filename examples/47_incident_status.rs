//! Example 47: an on-call status update.
//!
//! Set `OPENAI_API_KEY`. The graph reads three incident notes.
//! One child graph writes one sentence for each note.
//! An editor joins those sentences into a status update.
//!
//! Set `TYPESAFE_API_KEY` to judge that update.
//! A pass publishes it. A failure rewrites it once.
//! The second judge publishes the rewrite or holds it for a person.

#[path = "support/base_url.rs"]
mod base_url_support;
#[path = "support/model.rs"]
mod model_support;

use base_url_support::base_url;
use model_support::model;
use serde_json::json;
use superglue::agents::AgentSpec;
use superglue::graph::{Graph, GraphError};
use superglue::judge::{JudgeBuilder, JudgeConfig, OnError};
use superglue::providers::ProviderId;

const NOTES: &[&str] = &[
    "Checkout error rate rose to 8% at 14:10 UTC. The payments API returned HTTP 504.",
    "The payments API was rolled back to build 481 at 14:27 UTC. The error rate fell to 1%.",
    "Support has 12 open tickets about failed payments. No customer data loss was reported.",
];

const LINE_PROMPT: &str = "Write one sentence about this incident note. Use only facts from the note. Do not invent a root cause, an impact count, or a restoration time.\n{item}";

const UPDATE_PROMPT: &str = "Write an on-call status update in at most 4 sentences. Use only these notes. Do not invent a root cause, an impact count, or a restoration time.\n{lines}";

const REVISE_PROMPT: &str = "Notes:\n{lines}\n\nCurrent update:\n{update}\n\nJudge:\n{grade}\n\nRewrite the update in at most 4 sentences. Remove any root cause, impact count, or restoration time that the notes do not state.";

const PACKET: &str = "Notes:\n{lines}\n\nUpdate:\n{update}";

const HOLD: &str = "A person needs to confirm this status update before it is posted.";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let openai = std::env::var("OPENAI_API_KEY").unwrap_or_default();
    let typesafe = std::env::var("TYPESAFE_API_KEY").unwrap_or_default();
    if openai.is_empty() {
        println!("Set OPENAI_API_KEY to run this example.");
        return Ok(());
    }

    let model_name = model();
    let scribe = AgentSpec::new(
        "scribe",
        "an on-call scribe who states only the facts in front of them",
    )
    .with_model(model_name.clone());

    let mut client = superglue::Client::builder()
        .api_key(openai)
        .model(model_name)
        .base_url(base_url());

    let graph = if typesafe.is_empty() {
        println!("TYPESAFE_API_KEY is unset. The graph summarizes the notes.");
        summary_graph(scribe)?
    } else {
        println!("The graph summarizes the notes, then judges the update.");
        client = client.api_key_for(ProviderId::TypeSafe, typesafe);
        judged_graph(scribe, grounded_judge()?)?
    };

    println!("Notes:");
    for note in NOTES {
        println!("- {note}");
    }
    println!("Running the graph...");
    let answer = client
        .build()?
        .run_graph(&graph, json!({"notes": NOTES}))
        .await?;
    println!("Status: {answer}");
    Ok(())
}

fn note_graph(scribe: AgentSpec) -> Result<Graph, GraphError> {
    Graph::builder("note")
        .agent("line", scribe, LINE_PROMPT)
        .output("line")
        .build()
}

fn summary_graph(scribe: AgentSpec) -> Result<Graph, GraphError> {
    Graph::builder("status")
        .require("notes")
        .fanout("lines", "notes", note_graph(scribe.clone())?)
        .agent("update", scribe, UPDATE_PROMPT)
        .depends("update", ["lines"])
        .output("update")
        .build()
}

fn judged_graph(scribe: AgentSpec, judge: JudgeConfig) -> Result<Graph, GraphError> {
    Graph::builder("status")
        .require("notes")
        .fanout("lines", "notes", note_graph(scribe.clone())?)
        .agent("update", scribe.clone(), UPDATE_PROMPT)
        .map("packet", PACKET)
        .judge("grade", judge.clone(), "packet")
        .map("publish", "{update}")
        .agent("revise", scribe, REVISE_PROMPT)
        .map("packet2", PACKET)
        .judge("grade2", judge, "packet2")
        .map("hold", HOLD)
        .depends("update", ["lines"])
        .depends("packet", ["update"])
        .depends("grade", ["packet"])
        .depends("packet2", ["revise"])
        .depends("grade2", ["packet2"])
        .when("grade", "pass", json!(true), "publish")
        .otherwise("grade", "revise")
        .when("grade2", "pass", json!(true), "publish")
        .otherwise("grade2", "hold")
        .write("revise", "update")
        .write("publish", "answer")
        .write("hold", "answer")
        .output("answer")
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_and_judged_graphs_build() -> Result<(), Box<dyn std::error::Error>> {
        let scribe = AgentSpec::new("scribe", "an on-call scribe");
        summary_graph(scribe.clone())?;
        judged_graph(scribe, grounded_judge()?)?;
        Ok(())
    }
}

fn grounded_judge() -> Result<JudgeConfig, superglue::judge::JudgeError> {
    JudgeBuilder::new("status.grounded")
        .model("typesafe:jev-latest")
        .timeout_ms(400)
        .on_error(OnError::Error)
        .noul(
            "grounded",
            "The update does not add a root cause, an impact count, or a restoration time that the notes do not state",
        )
        .done()
        .noul_output("pass", "grounded")
        .threshold(0.5)
        .done()
        .build()
}
