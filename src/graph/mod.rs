//! Graph builder and wave runner.
//!
//! A graph connects superglue calls with JSON state. Build one with
//! [`Graph::builder`], or load a [`GraphSpec`] and run it with
//! [`Client::run_graph`](crate::Client::run_graph).
//! [`Client::run_graph_traced`](crate::Client::run_graph_traced) also returns
//! a Mermaid flowchart of that run.
//!
//! A route can name several targets. The first matching rule wins.
//! A rule leaves a target idle when that target has used its visits.
//! A dependency that can no longer run does not block a join.
//! [`GraphBuilder::subgraph`](crate::graph::GraphBuilder::subgraph) runs a child graph.
//! [`GraphBuilder::fanout`](crate::graph::GraphBuilder::fanout) runs one child
//! for each array item.
//!
//! This is not a durable workflow. A crash does not resume the graph.
//! Each agent and complete node still uses that call's audit path.

mod builder;
mod check;
mod child;
mod error;
mod run;
mod spec;
mod state;
mod step;
mod trace;

pub use builder::GraphBuilder;
pub use error::GraphError;
pub use spec::GraphSpec;
pub use step::GraphCall;
pub use trace::GraphRun;

use std::collections::{HashMap, HashSet};
use std::fmt;

use step::{Route, Step};

/// A validated graph.
#[derive(Clone)]
pub struct Graph {
    name: String,
    require: Vec<String>,
    output: String,
    pub(crate) nodes: Vec<Node>,
    index: HashMap<String, usize>,
    /// Nodes selected by a `when` or `otherwise` route.
    incoming: HashSet<String>,
    /// Reverse adjacency list for routed edges: `sources[target_place]` lists source places.
    sources: Vec<Vec<usize>>,
}

#[derive(Clone)]
pub(crate) struct Node {
    id: String,
    step: Step,
    write: String,
    depends: Vec<String>,
    visits: u32,
    routes: Vec<Route>,
    otherwise: Vec<String>,
}

impl Graph {
    /// Start a builder. `name` is the trace name.
    #[must_use]
    pub fn builder(name: impl Into<String>) -> GraphBuilder {
        GraphBuilder::new(name)
    }

    /// Trace name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Debug for Graph {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Graph")
            .field("name", &self.name)
            .field("output", &self.output)
            .field("nodes", &self.nodes.len())
            .finish()
    }
}
