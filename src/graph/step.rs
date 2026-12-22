//! One graph step. Built-in steps call [`Client`](crate::Client).

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::agents::AgentSpec;
use crate::client::{CallOptions, Client};
use crate::embeddings::EmbedError;
use crate::judge::{JudgeConfig, JudgeInput};

use super::child;
use super::state::{lookup, render_template};
use super::{Graph, GraphError};

/// Host code for a Rust-only step. Closures do not appear in a [`super::GraphSpec`].
#[async_trait]
pub trait GraphCall: Send + Sync {
    /// Read `state` and return the JSON value this node writes.
    async fn call(&self, client: &Client, state: &Value) -> Result<Value, GraphError>;
}

pub(crate) enum Step {
    Agent {
        spec: AgentSpec,
        prompt: String,
    },
    Complete {
        prompt: String,
    },
    Judge {
        config: JudgeConfig,
        input: String,
    },
    Embed {
        model: String,
        input: String,
        dimensions: Option<usize>,
    },
    Tool {
        name: String,
        args: String,
    },
    Map {
        template: String,
    },
    Call {
        runner: Arc<dyn GraphCall>,
    },
    Subgraph {
        graph: Arc<Graph>,
    },
    Fanout {
        items: String,
        graph: Arc<Graph>,
    },
}

impl Clone for Step {
    fn clone(&self) -> Self {
        match self {
            Self::Agent { spec, prompt } => Self::Agent {
                spec: spec.clone(),
                prompt: prompt.clone(),
            },
            Self::Complete { prompt } => Self::Complete {
                prompt: prompt.clone(),
            },
            Self::Judge { config, input } => Self::Judge {
                config: config.clone(),
                input: input.clone(),
            },
            Self::Embed {
                model,
                input,
                dimensions,
            } => Self::Embed {
                model: model.clone(),
                input: input.clone(),
                dimensions: *dimensions,
            },
            Self::Tool { name, args } => Self::Tool {
                name: name.clone(),
                args: args.clone(),
            },
            Self::Map { template } => Self::Map {
                template: template.clone(),
            },
            Self::Call { runner } => Self::Call {
                runner: Arc::clone(runner),
            },
            Self::Subgraph { graph } => Self::Subgraph {
                graph: Arc::clone(graph),
            },
            Self::Fanout { items, graph } => Self::Fanout {
                items: items.clone(),
                graph: Arc::clone(graph),
            },
        }
    }
}

/// A route evaluated after the source node writes its value.
pub(crate) enum Route {
    /// Walk `path` on the value this node just wrote. The first match wins.
    Equals {
        path: String,
        expected: Value,
        targets: Vec<String>,
    },
    /// Host predicate over the full state. Absent from JSON specs.
    Pred {
        pred: Arc<dyn Fn(&Value) -> bool + Send + Sync>,
        targets: Vec<String>,
    },
}

impl Clone for Route {
    fn clone(&self) -> Self {
        match self {
            Self::Equals {
                path,
                expected,
                targets,
            } => Self::Equals {
                path: path.clone(),
                expected: expected.clone(),
                targets: targets.clone(),
            },
            Self::Pred { pred, targets } => Self::Pred {
                pred: Arc::clone(pred),
                targets: targets.clone(),
            },
        }
    }
}

impl Route {
    pub(crate) fn targets(&self) -> &[String] {
        match self {
            Self::Equals { targets, .. } | Self::Pred { targets, .. } => targets,
        }
    }

    pub(crate) fn is_closure(&self) -> bool {
        matches!(self, Self::Pred { .. })
    }

    /// Spec check for a diagram label. This is not the value the node wrote.
    pub(crate) fn diagram_label(&self) -> String {
        match self {
            Self::Equals { path, expected, .. } => {
                let shown = clip_label(&expected.to_string());
                if path.is_empty() {
                    shown
                } else {
                    format!("{path} = {shown}")
                }
            }
            Self::Pred { .. } => "when".to_string(),
        }
    }

    /// `written` is this node's step result. `state` is the object after the wave's writes.
    pub(crate) fn matches(&self, written: &Value, state: &Value) -> Result<bool, GraphError> {
        match self {
            Self::Equals { path, expected, .. } => {
                let value = lookup(written, path)?;
                Ok(value == expected)
            }
            Self::Pred { pred, .. } => Ok(pred(state)),
        }
    }
}

impl Step {
    pub(crate) fn kind_name(&self) -> &'static str {
        match self {
            Self::Agent { .. } => "agent",
            Self::Complete { .. } => "complete",
            Self::Judge { .. } => "judge",
            Self::Embed { .. } => "embed",
            Self::Tool { .. } => "tool",
            Self::Map { .. } => "map",
            Self::Call { .. } => "call",
            Self::Subgraph { .. } => "subgraph",
            Self::Fanout { .. } => "fanout",
        }
    }

    pub(crate) fn is_call(&self) -> bool {
        matches!(self, Self::Call { .. })
    }

    pub(crate) fn embed_mut(&mut self) -> Option<&mut Option<usize>> {
        match self {
            Self::Embed { dimensions, .. } => Some(dimensions),
            _ => None,
        }
    }

    pub(crate) async fn execute(
        &self,
        client: &Client,
        state: &Value,
        depth: u32,
    ) -> Result<Value, GraphError> {
        match self {
            Self::Agent { spec, prompt } => {
                let prompt = render_template(prompt, state)?;
                let outcome = client
                    .run_agent(spec.clone(), prompt, CallOptions::default())
                    .await?;
                Ok(Value::String(outcome.content.unwrap_or_default()))
            }
            Self::Complete { prompt } => {
                let prompt = render_template(prompt, state)?;
                let outcome = client.complete(prompt, CallOptions::default()).await?;
                Ok(Value::String(outcome.content.unwrap_or_default()))
            }
            Self::Judge { config, input } => {
                let value = lookup(state, input)?.clone();
                let judge_input = match value {
                    Value::String(text) => JudgeInput::text(text),
                    other => JudgeInput::json(other),
                };
                let verdict = client.judge(config, judge_input).await?;
                serde_json::to_value(verdict).map_err(|_| GraphError::BadType(input.clone()))
            }
            Self::Embed {
                model,
                input,
                dimensions,
            } => {
                let value = lookup(state, input)?;
                let Value::String(text) = value else {
                    return Err(GraphError::BadType(input.clone()));
                };
                let outcome = client
                    .embed(model.clone(), text.clone(), *dimensions)
                    .await?;
                let vector = outcome
                    .embeddings
                    .first()
                    .ok_or(EmbedError::MissingEmbedding)?;
                Ok(json!(vector.vector))
            }
            Self::Tool { name, args } => {
                let value = lookup(state, args)?.clone();
                let Value::Object(_) = &value else {
                    return Err(GraphError::BadType(args.clone()));
                };
                Ok(client.invoke_tool(name, value).await?)
            }
            Self::Map { template } => Ok(Value::String(render_template(template, state)?)),
            Self::Call { runner } => runner.call(client, state).await,
            Self::Subgraph { graph } => child::run_subgraph(client, graph, state, depth).await,
            Self::Fanout { items, graph } => {
                child::run_fanout(client, graph, state, items, depth).await
            }
        }
    }
}

fn clip_label(text: &str) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(80).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

/// Sync host step used by [`crate::graph::GraphBuilder::call`].
pub(crate) struct SyncCall<F> {
    pub(crate) func: F,
}

#[async_trait]
impl<F> GraphCall for SyncCall<F>
where
    F: Fn(&Client, &Value) -> Result<Value, GraphError> + Send + Sync,
{
    async fn call(&self, client: &Client, state: &Value) -> Result<Value, GraphError> {
        (self.func)(client, state)
    }
}
