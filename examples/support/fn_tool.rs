//! Simple JSON tool backed by a Rust closure.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use superglue::tools::{Tool, ToolInvokeError, ToolSpec};

pub struct FnTool<F>
where
    F: Fn(Value) -> Result<Value, String> + Send + Sync,
{
    spec: ToolSpec,
    callback: F,
}

impl<F> FnTool<F>
where
    F: Fn(Value) -> Result<Value, String> + Send + Sync + 'static,
{
    pub fn new(spec: ToolSpec, callback: F) -> Self {
        Self { spec, callback }
    }

    pub fn into_arc(self) -> Arc<dyn Tool> {
        Arc::new(self)
    }
}

#[async_trait]
impl<F> Tool for FnTool<F>
where
    F: Fn(Value) -> Result<Value, String> + Send + Sync + 'static,
{
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        (self.callback)(arguments)
            .map_err(|message| ToolInvokeError::handler(message, Some(self.spec.name.clone())))
    }
}
