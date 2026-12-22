//! JSON graph spec for bindings. Host closures are not part of this shape.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::agents::AgentSpec;
use crate::judge::JudgeConfig;

use super::error::GraphError;

fn default_visits() -> u32 {
    1
}

/// One built-in step. An unknown `kind` fails at decode.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StepSpec {
    /// [`Client::run_agent`](crate::Client::run_agent). `prompt` is a template.
    Agent { spec: AgentSpec, prompt: String },
    /// [`Client::complete`](crate::Client::complete). `prompt` is a template.
    Complete { prompt: String },
    /// [`Client::judge`](crate::Client::judge). `input` is a state path.
    Judge { config: JudgeConfig, input: String },
    /// [`Client::embed`](crate::Client::embed). `input` is a path to a string.
    Embed {
        model: String,
        input: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dimensions: Option<usize>,
    },
    /// One registered tool. `args` is a path to a JSON object.
    Tool { name: String, args: String },
    /// Fill `template` and write the string.
    Map { template: String },
    /// Run a child graph. The parent writes the child output.
    Subgraph { graph: GraphSpec },
    /// Run `graph` once for each value in the array at `items`.
    Fanout { items: String, graph: GraphSpec },
}

/// A data route. The path is read from the value the source node just wrote.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhenSpec {
    /// Path inside the source node's output. Empty compares the whole value.
    pub path: String,
    /// JSON value that selects the targets.
    pub equals: Value,
    /// One target. Set this or `targets`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Targets that become active together when the comparison matches.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<String>,
}

/// Targets for `otherwise`. JSON accepts one string or an array of strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtherwiseSpec {
    targets: Vec<String>,
}

impl OtherwiseSpec {
    pub(crate) fn from_targets(targets: Vec<String>) -> Self {
        Self { targets }
    }

    /// Node ids selected when no `when` rule matches.
    #[must_use]
    pub fn targets(&self) -> &[String] {
        &self.targets
    }
}

impl Serialize for OtherwiseSpec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.targets.len() == 1 {
            serializer.serialize_str(&self.targets[0])
        } else {
            Serialize::serialize(&self.targets, serializer)
        }
    }
}

impl<'de> Deserialize<'de> for OtherwiseSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let targets = match value {
            Value::String(one) => vec![one],
            Value::Array(items) => {
                let mut targets = Vec::with_capacity(items.len());
                for item in items {
                    let Some(text) = item.as_str() else {
                        return Err(serde::de::Error::custom("graph spec is invalid"));
                    };
                    targets.push(text.to_string());
                }
                targets
            }
            _ => return Err(serde::de::Error::custom("graph spec is invalid")),
        };
        if targets.is_empty() {
            return Err(serde::de::Error::custom("graph spec is invalid"));
        }
        Ok(Self { targets })
    }
}

/// One node in a [`GraphSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeSpec {
    /// Node id. This is also the write key when `write` is omitted.
    pub id: String,
    /// State key this node writes. Defaults to `id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write: Option<String>,
    /// Maximum runs. The default is 1.
    #[serde(default = "default_visits")]
    pub visits: u32,
    /// Nodes that must finish before this node can run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends: Vec<String>,
    /// The component this node calls.
    pub step: StepSpec,
    /// Ordered data routes. The first match wins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub when: Vec<WhenSpec>,
    /// Targets when no `when` entry matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub otherwise: Option<OtherwiseSpec>,
}

/// A serializable graph. Load it with [`GraphSpec::from_json`], then [`Graph::from_spec`](super::Graph::from_spec).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphSpec {
    /// Graph name. Used in traces.
    pub name: String,
    /// Top-level input keys that must be present before the first node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub require: Vec<String>,
    /// State path returned by the run.
    pub output: String,
    /// Nodes in builder order.
    pub nodes: Vec<NodeSpec>,
}

const STEP_KINDS: &[&str] = &[
    "agent", "complete", "judge", "embed", "tool", "map", "subgraph", "fanout",
];

impl GraphSpec {
    /// Decode a graph. An unknown step `kind` returns [`GraphError::UnknownStep`].
    pub fn from_json(text: &str) -> Result<Self, GraphError> {
        let value: Value = serde_json::from_str(text).map_err(|_| GraphError::InvalidSpec)?;
        Self::from_value(value)
    }

    /// Decode a graph from an already-parsed JSON value.
    pub fn from_value(value: Value) -> Result<Self, GraphError> {
        let Some(nodes) = value.get("nodes").and_then(Value::as_array) else {
            return Err(GraphError::InvalidSpec);
        };
        for node in nodes {
            let kind = node
                .get("step")
                .and_then(|step| step.get("kind"))
                .and_then(Value::as_str);
            match kind {
                Some(kind) if STEP_KINDS.contains(&kind) => {}
                Some(_) => return Err(GraphError::UnknownStep),
                None => return Err(GraphError::InvalidSpec),
            }
        }
        from_value(value)
    }

    /// Encode this spec.
    pub fn to_json(&self) -> Result<String, GraphError> {
        serde_json::to_string(self).map_err(|_| GraphError::InvalidSpec)
    }
}

fn from_value<T: DeserializeOwned>(value: Value) -> Result<T, GraphError> {
    serde_json::from_value(value).map_err(|_| GraphError::InvalidSpec)
}
