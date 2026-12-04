//! JSON tool boundary: registration, async dispatch, and test harness.
//!
//! See [`crate`] docs and `_docs/03-tool-boundary-and-async.md`.

#[cfg(feature = "code")]
pub mod code;
mod error;
mod harness;
mod registry;
pub mod router;
pub mod types;

#[cfg(feature = "code")]
pub use code::{
    CodeInvokeError, CodeToolInvoker, execute_code, execute_code_with_cancel,
    execute_code_with_invoker, source_from_arguments,
};
pub use error::ToolInvokeError;
pub use harness::{PlanStep, RunEvent, run_plan};
pub use registry::{Tool, ToolRegistry};
pub use router::{
    ActiveToolSet, CODE_TOOL_NAME, DEFAULT_TOOL_ROUTE_MODEL, ROUTER_TOOL_NAME, ToolMode,
    build_code_tool_spec, build_router_tool_spec, is_code_call, is_router_call,
    router_call_id_from_calls, router_query_from_calls,
};
pub use types::{
    CodeLimits, DEFAULT_CODE_TIMEOUT, DEFAULT_MAX_LOG_CHARS, DEFAULT_MAX_LOG_ENTRIES,
    DEFAULT_MAX_LOOP_ITERATIONS, DEFAULT_MAX_NESTED_CALLS, DEFAULT_MAX_OUTPUT_CHARS,
    DEFAULT_MAX_RECURSION_DEPTH, DEFAULT_MAX_STACK_SIZE, OnToolError, ToolContextPolicy,
    ToolInvocation, ToolRetryPolicy, ToolSpec,
};
