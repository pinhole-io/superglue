//! Child graphs for `subgraph` and `fanout`.
//!
//! A child runs outside the parent wave. The parent writes one value.

use std::sync::Arc;

use serde_json::Value;
use tokio::task::JoinSet;

use crate::client::Client;

use super::state::lookup;
use super::{Graph, GraphError};

/// Maximum array length for one fan-out node.
pub(crate) const MAX_FANOUT_ITEMS: usize = 256;

/// Maximum child depth. The root run is depth 0.
pub(crate) const MAX_GRAPH_DEPTH: u32 = 8;

pub(crate) async fn run_subgraph(
    client: &Client,
    graph: &Arc<Graph>,
    state: &Value,
    depth: u32,
) -> Result<Value, GraphError> {
    let depth = child_depth(depth)?;
    let Value::Object(_) = state else {
        return Err(GraphError::InputType);
    };
    graph.execute_value(client, state.clone(), depth).await
}

pub(crate) async fn run_fanout(
    client: &Client,
    graph: &Arc<Graph>,
    state: &Value,
    items_path: &str,
    depth: u32,
) -> Result<Value, GraphError> {
    let depth = child_depth(depth)?;
    let Value::Object(parent) = state else {
        return Err(GraphError::InputType);
    };
    let value = lookup(state, items_path)?;
    let Value::Array(items) = value else {
        return Err(GraphError::BadType(items_path.to_string()));
    };
    if items.len() > MAX_FANOUT_ITEMS {
        return Err(GraphError::FanoutLimit(MAX_FANOUT_ITEMS));
    }
    if items.is_empty() {
        return Ok(Value::Array(Vec::new()));
    }
    if client.is_graph_cancelled() {
        return Err(GraphError::Cancelled);
    }

    let mut set = JoinSet::new();
    for (index, item) in items.iter().cloned().enumerate() {
        let mut seed = parent.clone();
        seed.insert("item".to_string(), item);
        seed.insert("index".to_string(), Value::from(index as u64));
        let graph = Arc::clone(graph);
        let client = client.clone();
        set.spawn(async move {
            let value = graph
                .execute_value(&client, Value::Object(seed), depth)
                .await?;
            Ok::<_, GraphError>((index, value))
        });
    }

    let mut ordered = vec![None; items.len()];
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok((index, value))) => ordered[index] = Some(value),
            Ok(Err(error)) => return Err(error),
            Err(_) => return Err(GraphError::Stalled),
        }
    }
    let mut values = Vec::with_capacity(ordered.len());
    for value in ordered {
        let Some(value) = value else {
            return Err(GraphError::Stalled);
        };
        values.push(value);
    }
    Ok(Value::Array(values))
}

fn child_depth(depth: u32) -> Result<u32, GraphError> {
    let next = depth.saturating_add(1);
    if next > MAX_GRAPH_DEPTH {
        Err(GraphError::GraphDepth(MAX_GRAPH_DEPTH))
    } else {
        Ok(next)
    }
}
