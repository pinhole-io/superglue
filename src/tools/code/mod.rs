//! Programmatic tool calling — the model writes async JavaScript that invokes routed tools.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::future::Future;
use std::mem;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use async_trait::async_trait;
use boa_engine::builtins::promise::PromiseState;
use boa_engine::context::time::JsInstant;
use boa_engine::job::{GenericJob, Job, JobExecutor, NativeAsyncJob, PromiseJob, TimeoutJob};
use boa_engine::object::ObjectInitializer;
use boa_engine::object::builtins::JsPromise;
use boa_engine::property::Attribute;
use boa_engine::{
    Context, JsError, JsNativeError, JsResult, JsValue, NativeFunction, Source, js_string,
};
use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc, oneshot};

use crate::cancel::CancellationToken;

use super::error::ToolInvokeError;
use super::registry::ToolRegistry;
use super::router::{CODE_TOOL_NAME, ROUTER_TOOL_NAME};
pub use super::types::{
    CodeLimits, DEFAULT_CODE_TIMEOUT, DEFAULT_MAX_LOG_CHARS, DEFAULT_MAX_LOG_ENTRIES,
    DEFAULT_MAX_LOOP_ITERATIONS, DEFAULT_MAX_NESTED_CALLS, DEFAULT_MAX_OUTPUT_CHARS,
    DEFAULT_MAX_RECURSION_DEPTH, DEFAULT_MAX_STACK_SIZE,
};

mod blocking;
mod code_job;
mod console;

use blocking::run_js_blocking;
use code_job::{JsBlockingCall, finish_code};
pub use console::source_from_arguments;

const MAX_SOURCE_CHARS: usize = 64_000;

/// Error returned by a [`CodeToolInvoker`] for a nested `tools.<name>(args)` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodeInvokeError {
    /// Recoverable tool failure — rejects the JS Promise so the script can catch or inspect it.
    ToolFailed(String),
    /// Fatal runtime failure (for example a hook abort or cancellation) — aborts the whole script.
    Fatal(String),
}

impl std::fmt::Display for CodeInvokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ToolFailed(msg) | Self::Fatal(msg) => f.write_str(msg),
        }
    }
}

/// Host bridge invoked whenever JavaScript calls `tools.<name>(args)`.
#[async_trait]
pub trait CodeToolInvoker: Send + Sync {
    async fn invoke(&self, name: &str, args: Value) -> Result<Value, CodeInvokeError>;
}

#[async_trait]
impl CodeToolInvoker for ToolRegistry {
    async fn invoke(&self, name: &str, args: Value) -> Result<Value, CodeInvokeError> {
        ToolRegistry::invoke(self, name, args)
            .await
            .map_err(|err| CodeInvokeError::ToolFailed(err.to_string()))
    }
}

struct InvokeReq {
    name: String,
    args: Value,
    reply: oneshot::Sender<Result<Value, String>>,
}

struct LogBuffer {
    entries: Vec<String>,
    total_chars: usize,
    truncated: bool,
    max_entries: usize,
    max_chars: usize,
}

impl LogBuffer {
    fn new(max_entries: usize, max_chars: usize) -> Self {
        Self {
            entries: Vec::new(),
            total_chars: 0,
            truncated: false,
            max_entries,
            max_chars,
        }
    }

    fn push(&mut self, line: String) {
        if self.truncated || self.max_entries == 0 || self.max_chars == 0 {
            return;
        }
        if self.entries.len() >= self.max_entries {
            self.truncated = true;
            self.entries.push("[logs truncated]".to_string());
            return;
        }
        let remaining = self.max_chars.saturating_sub(self.total_chars);
        if remaining == 0 {
            self.truncated = true;
            self.entries.push("[logs truncated]".to_string());
            return;
        }
        let line_chars = line.chars().count();
        if line_chars > remaining {
            let clipped: String = line.chars().take(remaining).collect();
            self.total_chars += remaining;
            self.entries.push(clipped);
            self.truncated = true;
            self.entries.push("[logs truncated]".to_string());
        } else {
            self.total_chars += line_chars;
            self.entries.push(line);
        }
    }
}

/// Run `source` in an isolated async JS context. Host function `tools.<name>(args)`
/// invokes allowlisted registry tools concurrently on the Tokio runtime.
pub async fn execute_code(
    source: &str,
    allowlist: &HashSet<String>,
    registry: &ToolRegistry,
    limits: CodeLimits,
) -> Result<Value, ToolInvokeError> {
    execute_code_with_cancel(source, allowlist, registry, limits, None).await
}

/// Run code while honoring an optional parent cancellation token.
pub async fn execute_code_with_cancel(
    source: &str,
    allowlist: &HashSet<String>,
    registry: &ToolRegistry,
    limits: CodeLimits,
    cancel: Option<&CancellationToken>,
) -> Result<Value, ToolInvokeError> {
    execute_code_with_invoker(source, allowlist, registry, limits, cancel).await
}

/// Run code against a custom [`CodeToolInvoker`] (for example the full hook/policy dispatch pipeline).
pub async fn execute_code_with_invoker(
    source: &str,
    allowlist: &HashSet<String>,
    invoker: &dyn CodeToolInvoker,
    limits: CodeLimits,
    cancel: Option<&CancellationToken>,
) -> Result<Value, ToolInvokeError> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(ToolInvokeError::handler(
            "`source` must not be empty",
            Some("empty_source".into()),
        ));
    }
    if trimmed.chars().count() > MAX_SOURCE_CHARS {
        return Err(ToolInvokeError::handler(
            format!("`source` exceeds {MAX_SOURCE_CHARS} characters"),
            Some("source_too_large".into()),
        ));
    }
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(ToolInvokeError::handler(
            "code execution cancelled",
            Some("cancelled".into()),
        ));
    }

    let mut allowed_names: Vec<String> = allowlist
        .iter()
        .filter(|name| name.as_str() != CODE_TOOL_NAME && name.as_str() != ROUTER_TOOL_NAME)
        .cloned()
        .collect();
    allowed_names.sort();

    let (req_tx, mut req_rx) = mpsc::unbounded_channel::<InvokeReq>();
    let (done_tx, done_rx) = oneshot::channel::<Result<Value, String>>();
    let source = trimmed.to_string();
    let limits_for_thread = limits.clone();
    let stop_worker = Arc::new(AtomicBool::new(false));
    let stop_worker_for_thread = Arc::clone(&stop_worker);
    let cancel_notify = Arc::new(Notify::new());
    let cancel_notify_for_thread = Arc::clone(&cancel_notify);
    let log_buffer = Arc::new(StdMutex::new(LogBuffer::new(
        limits.max_log_entries,
        limits.max_log_chars,
    )));
    let log_buffer_for_thread = Arc::clone(&log_buffer);
    let rt_handle = tokio::runtime::Handle::current();

    tokio::task::spawn_blocking(move || {
        let result = run_js_blocking(JsBlockingCall {
            source: &source,
            allowed_names: &allowed_names,
            limits: &limits_for_thread,
            req_tx,
            stop_worker: stop_worker_for_thread,
            cancel_notify: cancel_notify_for_thread,
            log_buffer: log_buffer_for_thread,
            rt_handle,
        });
        let _ = done_tx.send(result);
    });

    let timeout = tokio::time::sleep(limits.timeout);
    tokio::pin!(timeout);
    let cancellation = async {
        match cancel {
            Some(token) => token.cancelled().await,
            None => std::future::pending().await,
        }
    };
    tokio::pin!(cancellation);

    type InFlightFuture<'a> = Pin<
        Box<
            dyn Future<
                    Output = (
                        String,
                        Result<Value, CodeInvokeError>,
                        oneshot::Sender<Result<Value, String>>,
                    ),
                > + Send
                + 'a,
        >,
    >;

    let mut done_rx = done_rx;
    let mut in_flight: FuturesUnordered<InFlightFuture<'_>> = FuturesUnordered::new();
    let mut calls: Vec<Value> = Vec::new();
    let mut started_calls: u32 = 0;

    loop {
        tokio::select! {
            biased;
            () = &mut timeout => {
                stop_worker.store(true, Ordering::Release);
                cancel_notify.notify_waiters();
                return Err(ToolInvokeError::handler(
                    "code execution timed out",
                    Some("timeout".into()),
                ));
            }
            () = &mut cancellation => {
                stop_worker.store(true, Ordering::Release);
                cancel_notify.notify_waiters();
                return Err(ToolInvokeError::handler(
                    "code execution cancelled",
                    Some("cancelled".into()),
                ));
            }
            Some(req) = req_rx.recv() => {
                let InvokeReq { name, args, reply } = req;
                if stop_worker.load(Ordering::Acquire) {
                    let _ = reply.send(Err("code execution cancelled".into()));
                    continue;
                }
                if !tool_allowed(allowlist, &name) {
                    let _ = reply.send(Err(format!(
                        "tool `{}` is not available to code",
                        name
                    )));
                    continue;
                }
                if started_calls >= limits.max_nested_calls {
                    let _ = reply.send(Err(format!(
                        "exceeded max nested tool calls ({})",
                        limits.max_nested_calls
                    )));
                    continue;
                }
                started_calls += 1;
                in_flight.push(Box::pin(async move {
                    let res = invoker.invoke(&name, args).await;
                    (name, res, reply)
                }));
            }
            Some((name, result, reply)) = in_flight.next(), if !in_flight.is_empty() => {
                match result {
                    Ok(value) => {
                        calls.push(json!({"tool": name, "ok": true}));
                        let _ = reply.send(Ok(value));
                    }
                    Err(CodeInvokeError::ToolFailed(message)) => {
                        calls.push(json!({
                            "tool": name,
                            "ok": false,
                            "error": message,
                        }));
                        let _ = reply.send(Err(message));
                    }
                    Err(CodeInvokeError::Fatal(message)) => {
                        stop_worker.store(true, Ordering::Release);
                        cancel_notify.notify_waiters();
                        return Err(ToolInvokeError::handler(
                            message,
                            Some("fatal".into()),
                        ));
                    }
                }
            }
            result = &mut done_rx => {
                let logs = log_buffer
                    .lock()
                    .map(|guard| guard.entries.clone())
                    .unwrap_or_default();
                return finish_code(result, calls, logs, limits.max_output_chars);
            }
        }
    }
}

fn tool_allowed(allowlist: &HashSet<String>, name: &str) -> bool {
    if name == CODE_TOOL_NAME || name == ROUTER_TOOL_NAME {
        return false;
    }
    allowlist.contains(name)
}

struct CodeJobExecutor {
    promise_jobs: RefCell<VecDeque<PromiseJob>>,
    async_jobs: RefCell<VecDeque<NativeAsyncJob>>,
    timeout_jobs: RefCell<BTreeMap<JsInstant, TimeoutJob>>,
    generic_jobs: RefCell<VecDeque<GenericJob>>,
    root_promise: RefCell<Option<JsPromise>>,
    stop_worker: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    rt_handle: tokio::runtime::Handle,
    req_tx: mpsc::UnboundedSender<InvokeReq>,
    call_count: Arc<AtomicU32>,
    max_nested_calls: u32,
    allowed_names: Vec<String>,
    log_buffer: Arc<StdMutex<LogBuffer>>,
}

#[cfg(test)]
mod tests;
