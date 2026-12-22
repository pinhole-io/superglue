//! Wave runner. Ready nodes in one wave start together.

use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{Map, Value};
use tokio::task::JoinSet;

use crate::client::Client;

use super::state::lookup;
use super::trace::{self, GraphRun};
use super::{Graph, GraphError};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Pending,
    Active,
}

struct RunState {
    status: Vec<Status>,
    runs: Vec<u32>,
}

/// Whether a node may still run.
///
/// `Shut` means a node that has not run will not run.
/// A node that has already run is settled for its dependents even when it is `Shut`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prospect {
    Unknown,
    Open,
    Shut,
}

impl Graph {
    /// The returned future is boxed so a child graph can call back into the runner.
    pub(crate) fn execute<'a>(
        &'a self,
        client: &'a Client,
        input: Value,
        depth: u32,
    ) -> Pin<Box<dyn Future<Output = Result<GraphRun, GraphError>> + Send + 'a>> {
        Box::pin(self.execute_at(client, input, depth, true))
    }

    pub(crate) fn execute_value<'a>(
        &'a self,
        client: &'a Client,
        input: Value,
        depth: u32,
    ) -> Pin<Box<dyn Future<Output = Result<Value, GraphError>> + Send + 'a>> {
        Box::pin(async move {
            Ok(self
                .execute_at(client, input, depth, false)
                .await?
                .into_value())
        })
    }

    async fn execute_at(
        &self,
        client: &Client,
        input: Value,
        depth: u32,
        render_trace: bool,
    ) -> Result<GraphRun, GraphError> {
        let Value::Object(mut state) = input else {
            return Err(GraphError::InputType);
        };
        for key in &self.require {
            if !state.contains_key(key) {
                return Err(GraphError::MissingInput(key.clone()));
            }
        }

        let mut run = RunState {
            status: vec![Status::Pending; self.nodes.len()],
            runs: vec![0; self.nodes.len()],
        };
        let mut taken = render_trace.then(HashSet::new);
        for (place, node) in self.nodes.iter().enumerate() {
            if node.depends.is_empty() && !self.incoming.contains(&node.id) {
                run.status[place] = Status::Active;
            }
        }

        loop {
            let prospect = prospects(self, &run);
            activate_static(self, &mut run, &prospect);
            let ready = ready_nodes(self, &run, &prospect);
            if ready.is_empty() {
                break;
            }
            if client.is_graph_cancelled() {
                return Err(GraphError::Cancelled);
            }
            let snapshot = Arc::new(Value::Object(state.clone()));
            let patches = run_wave(client, self, &ready, snapshot, depth).await?;
            apply_patches(&mut state, patches)?;
            let merged = Value::Object(std::mem::take(&mut state));
            select_routes(self, &ready, &merged, &mut run, taken.as_mut())?;
            let Value::Object(next_state) = merged else {
                unreachable!("merged was constructed from Value::Object");
            };
            state = next_state;
        }

        let value = read_output(self, &run, &Value::Object(state))?;
        let mermaid = match taken {
            Some(ref taken) => trace::render(self, &run.runs, taken),
            None => String::new(),
        };
        Ok(GraphRun::new(value, mermaid))
    }
}

fn activate_static(graph: &Graph, run: &mut RunState, prospect: &[Prospect]) {
    for (place, node) in graph.nodes.iter().enumerate() {
        if run.runs[place] != 0 || run.status[place] == Status::Active {
            continue;
        }
        if graph.incoming.contains(&node.id) {
            continue;
        }
        if static_deps_ready(graph, run, place, prospect) {
            run.status[place] = Status::Active;
        }
    }
}

fn ready_nodes(graph: &Graph, run: &RunState, prospect: &[Prospect]) -> Vec<usize> {
    let mut ready = Vec::new();
    for (place, node) in graph.nodes.iter().enumerate() {
        if run.status[place] != Status::Active || run.runs[place] >= node.visits {
            continue;
        }
        if deps_settled(graph, run, place, prospect) {
            ready.push(place);
        }
    }
    ready
}

fn static_deps_ready(graph: &Graph, run: &RunState, place: usize, prospect: &[Prospect]) -> bool {
    let node = &graph.nodes[place];
    if node.depends.is_empty() {
        return true;
    }
    let mut any_ran = false;
    for dep in &node.depends {
        let Some(&dep_place) = graph.index.get(dep) else {
            return false;
        };
        if run.runs[dep_place] > 0 {
            any_ran = true;
            continue;
        }
        if prospect[dep_place] != Prospect::Shut {
            return false;
        }
    }
    any_ran
}

fn deps_settled(graph: &Graph, run: &RunState, place: usize, prospect: &[Prospect]) -> bool {
    graph.nodes[place].depends.iter().all(|dep| {
        graph.index.get(dep).is_some_and(|&dep_place| {
            run.runs[dep_place] > 0 || prospect[dep_place] == Prospect::Shut
        })
    })
}

fn prospects(graph: &Graph, run: &RunState) -> Vec<Prospect> {
    let count = graph.nodes.len();
    let mut prospect = vec![Prospect::Unknown; count];
    for (place, node) in graph.nodes.iter().enumerate() {
        if run.status[place] == Status::Active && run.runs[place] < node.visits {
            prospect[place] = Prospect::Open;
        } else if run.runs[place] >= node.visits && run.status[place] != Status::Active {
            prospect[place] = Prospect::Shut;
        }
    }
    settle_prospects(graph, run, &graph.sources, &mut prospect);
    for place in &mut prospect {
        if *place == Prospect::Unknown {
            *place = Prospect::Shut;
        }
    }
    promote_open(graph, run, &graph.sources, &mut prospect);
    prospect
}

fn settle_prospects(
    graph: &Graph,
    run: &RunState,
    sources: &[Vec<usize>],
    prospect: &mut [Prospect],
) {
    for _ in 0..graph.nodes.len() {
        let mut changed = false;
        for place in 0..graph.nodes.len() {
            if prospect[place] != Prospect::Unknown {
                continue;
            }
            let next = next_prospect(graph, run, sources, prospect, place);
            if next != Prospect::Unknown {
                prospect[place] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn promote_open(graph: &Graph, run: &RunState, sources: &[Vec<usize>], prospect: &mut [Prospect]) {
    for _ in 0..graph.nodes.len() {
        let mut changed = false;
        for place in 0..graph.nodes.len() {
            if !can_promote(graph, run, place) || prospect[place] == Prospect::Open {
                continue;
            }
            if next_prospect(graph, run, sources, prospect, place) == Prospect::Open {
                prospect[place] = Prospect::Open;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn can_promote(graph: &Graph, run: &RunState, place: usize) -> bool {
    let node = &graph.nodes[place];
    let active = run.status[place] == Status::Active && run.runs[place] < node.visits;
    let finished = run.runs[place] >= node.visits && run.status[place] != Status::Active;
    !active && !finished
}

fn next_prospect(
    graph: &Graph,
    run: &RunState,
    sources: &[Vec<usize>],
    prospect: &[Prospect],
    place: usize,
) -> Prospect {
    if graph.incoming.contains(&graph.nodes[place].id) {
        route_prospect(graph, run, sources, prospect, place)
    } else {
        static_prospect(graph, run, prospect, place)
    }
}

fn static_prospect(graph: &Graph, run: &RunState, prospect: &[Prospect], place: usize) -> Prospect {
    if run.runs[place] > 0 {
        return Prospect::Shut;
    }
    let node = &graph.nodes[place];
    if node.depends.is_empty() {
        return Prospect::Open;
    }
    let mut any_progress = false;
    for dep in &node.depends {
        let Some(&dep_place) = graph.index.get(dep) else {
            return Prospect::Shut;
        };
        if run.runs[dep_place] > 0 {
            any_progress = true;
            continue;
        }
        match prospect[dep_place] {
            Prospect::Open => any_progress = true,
            Prospect::Unknown => return Prospect::Unknown,
            Prospect::Shut => {}
        }
    }
    if any_progress {
        Prospect::Open
    } else {
        Prospect::Shut
    }
}

fn route_prospect(
    graph: &Graph,
    run: &RunState,
    sources: &[Vec<usize>],
    prospect: &[Prospect],
    place: usize,
) -> Prospect {
    let mut any_open = false;
    for &source in &sources[place] {
        let source_node = &graph.nodes[source];
        let finished =
            run.runs[source] >= source_node.visits && run.status[source] != Status::Active;
        if finished {
            continue;
        }
        match prospect[source] {
            Prospect::Open => any_open = true,
            Prospect::Unknown => return Prospect::Unknown,
            Prospect::Shut => {}
        }
    }
    if any_open {
        Prospect::Open
    } else {
        Prospect::Shut
    }
}

async fn run_wave(
    client: &Client,
    graph: &Graph,
    ready: &[usize],
    snapshot: Arc<Value>,
    depth: u32,
) -> Result<Vec<(usize, String, Value)>, GraphError> {
    let mut set = JoinSet::new();
    for &place in ready {
        let node = &graph.nodes[place];
        let step = node.step.clone();
        let write = node.write.clone();
        let state = Arc::clone(&snapshot);
        let client = client.clone();
        set.spawn(async move {
            let value = step.execute(&client, &state, depth).await?;
            Ok::<_, GraphError>((place, write, value))
        });
    }
    let mut patches = Vec::with_capacity(ready.len());
    while let Some(joined) = set.join_next().await {
        patches.push(joined.map_err(|_| GraphError::Stalled)??);
    }
    Ok(patches)
}

fn apply_patches(
    state: &mut Map<String, Value>,
    patches: Vec<(usize, String, Value)>,
) -> Result<(), GraphError> {
    {
        let mut seen = HashSet::with_capacity(patches.len());
        for (_, key, _) in &patches {
            if !seen.insert(key.as_str()) {
                return Err(GraphError::StateConflict(key.clone()));
            }
        }
    }
    for (_, key, value) in patches {
        state.insert(key, value);
    }
    Ok(())
}

fn select_routes(
    graph: &Graph,
    ready: &[usize],
    state: &Value,
    run: &mut RunState,
    mut taken: Option<&mut HashSet<(usize, usize)>>,
) -> Result<(), GraphError> {
    for &place in ready {
        let node = &graph.nodes[place];
        run.runs[place] += 1;
        run.status[place] = Status::Pending;
        let Some(value) = state.get(&node.write) else {
            continue;
        };
        let mut selected: Option<usize> = None;
        for (slot, route) in node.routes.iter().enumerate() {
            if route.matches(value, state)? {
                selected = Some(slot);
                break;
            }
        }
        let targets: &[String] = if let Some(slot) = selected {
            if let Some(taken) = taken.as_deref_mut() {
                taken.insert((place, slot));
            }
            node.routes[slot].targets()
        } else if !node.otherwise.is_empty() {
            if let Some(taken) = taken.as_deref_mut() {
                taken.insert((place, node.routes.len()));
            }
            &node.otherwise
        } else {
            &[]
        };
        for target in targets {
            let Some(&target_place) = graph.index.get(target) else {
                continue;
            };
            let target_node = &graph.nodes[target_place];
            if run.runs[target_place] >= target_node.visits {
                continue;
            }
            run.status[target_place] = Status::Active;
        }
    }
    Ok(())
}

fn read_output(graph: &Graph, run: &RunState, state: &Value) -> Result<Value, GraphError> {
    let root = graph.output.split('.').next().unwrap_or("");
    let any_ran = graph
        .nodes
        .iter()
        .enumerate()
        .any(|(place, node)| node.write == root && run.runs[place] > 0);
    if !any_ran {
        return Err(GraphError::OutputSkipped(graph.output.clone()));
    }
    lookup(state, &graph.output)
        .cloned()
        .map_err(|_| GraphError::Stalled)
}
