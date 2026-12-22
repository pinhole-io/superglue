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

fn finish_code(
    result: Result<Result<Value, String>, oneshot::error::RecvError>,
    calls: Vec<Value>,
    logs: Vec<String>,
    max_output_chars: usize,
) -> Result<Value, ToolInvokeError> {
    let mut payload = match result {
        Ok(Ok(value)) => {
            if max_output_chars > 0 {
                let serialized_chars = serde_json::to_string(&value)
                    .map(|s| s.chars().count())
                    .unwrap_or(0);
                if serialized_chars > max_output_chars {
                    json!({
                        "ok": false,
                        "error": format!(
                            "code result exceeds max_output_chars ({max_output_chars}); filter or aggregate data in JavaScript before returning"
                        ),
                        "calls": calls,
                    })
                } else {
                    json!({
                        "ok": true,
                        "result": value,
                        "calls": calls,
                    })
                }
            } else {
                json!({
                    "ok": true,
                    "result": value,
                    "calls": calls,
                })
            }
        }
        Ok(Err(message)) => json!({
            "ok": false,
            "error": message,
            "calls": calls,
        }),
        Err(_) => {
            return Err(ToolInvokeError::handler(
                "code execution worker ended unexpectedly",
                Some("worker".into()),
            ));
        }
    };
    if !logs.is_empty()
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("logs".to_string(), Value::from(logs));
    }
    Ok(payload)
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
}

impl CodeJobExecutor {
    fn new(
        stop_worker: Arc<AtomicBool>,
        cancel_notify: Arc<Notify>,
        rt_handle: tokio::runtime::Handle,
    ) -> Self {
        Self {
            promise_jobs: RefCell::new(VecDeque::new()),
            async_jobs: RefCell::new(VecDeque::new()),
            timeout_jobs: RefCell::new(BTreeMap::new()),
            generic_jobs: RefCell::new(VecDeque::new()),
            root_promise: RefCell::new(None),
            stop_worker,
            cancel_notify,
            rt_handle,
        }
    }

    fn set_root_promise(&self, promise: JsPromise) {
        *self.root_promise.borrow_mut() = Some(promise);
    }

    fn is_empty(&self) -> bool {
        self.promise_jobs.borrow().is_empty()
            && self.async_jobs.borrow().is_empty()
            && self.timeout_jobs.borrow().is_empty()
            && self.generic_jobs.borrow().is_empty()
    }

    fn root_settled(&self) -> bool {
        self.root_promise
            .borrow()
            .as_ref()
            .is_some_and(|p| !matches!(p.state(), PromiseState::Pending))
    }

    fn clear(&self) {
        self.promise_jobs.borrow_mut().clear();
        self.async_jobs.borrow_mut().clear();
        self.timeout_jobs.borrow_mut().clear();
        self.generic_jobs.borrow_mut().clear();
    }
}

impl JobExecutor for CodeJobExecutor {
    fn enqueue_job(self: Rc<Self>, job: Job, context: &mut Context) {
        match job {
            Job::PromiseJob(p) => self.promise_jobs.borrow_mut().push_back(p),
            Job::AsyncJob(a) => self.async_jobs.borrow_mut().push_back(a),
            Job::TimeoutJob(t) => {
                let now = context.clock().now();
                self.timeout_jobs.borrow_mut().insert(now + t.timeout(), t);
            }
            Job::GenericJob(g) => self.generic_jobs.borrow_mut().push_back(g),
            _ => tracing::debug!("ignoring unknown Boa job variant"),
        }
    }

    fn run_jobs(self: Rc<Self>, context: &mut Context) -> JsResult<()> {
        let rt_handle = self.rt_handle.clone();
        rt_handle.block_on(self.run_jobs_async(&RefCell::new(context)))
    }

    async fn run_jobs_async(self: Rc<Self>, context: &RefCell<&mut Context>) -> JsResult<()>
    where
        Self: Sized,
    {
        let mut group = FuturesUnordered::new();

        loop {
            if self.stop_worker.load(Ordering::Acquire) {
                self.clear();
                return Err(JsNativeError::error()
                    .with_message("code execution cancelled")
                    .into());
            }

            for job in mem::take(&mut *self.async_jobs.borrow_mut()) {
                group.push(job.call(context));
            }

            loop {
                let promise_jobs = mem::take(&mut *self.promise_jobs.borrow_mut());
                let generic_jobs = mem::take(&mut *self.generic_jobs.borrow_mut());
                if promise_jobs.is_empty() && generic_jobs.is_empty() {
                    break;
                }
                for job in promise_jobs {
                    if let Err(err) = job.call(&mut context.borrow_mut()) {
                        self.clear();
                        return Err(err);
                    }
                }
                for job in generic_jobs {
                    if let Err(err) = job.call(&mut context.borrow_mut()) {
                        self.clear();
                        return Err(err);
                    }
                }
                if self.stop_worker.load(Ordering::Acquire) {
                    self.clear();
                    return Err(JsNativeError::error()
                        .with_message("code execution cancelled")
                        .into());
                }
            }

            if self.root_settled() {
                self.clear();
                return Ok(());
            }

            if !self.async_jobs.borrow().is_empty() {
                continue;
            }

            let due_timeouts = {
                let now = context.borrow().clock().now();
                let mut timeouts = self.timeout_jobs.borrow_mut();
                let mut due = Vec::new();
                while let Some(first_key) = timeouts.first_key_value().map(|(k, _)| *k) {
                    if first_key <= now {
                        if let Some((_, job)) = timeouts.pop_first() {
                            due.push(job);
                        }
                    } else {
                        break;
                    }
                }
                due
            };
            if !due_timeouts.is_empty() {
                for job in due_timeouts {
                    if !job.is_cancelled()
                        && let Err(err) = job.call(&mut context.borrow_mut())
                    {
                        self.clear();
                        return Err(err);
                    }
                }
                continue;
            }

            if group.is_empty() && self.timeout_jobs.borrow().is_empty() {
                break;
            }

            context.borrow_mut().clear_kept_objects();

            let cancelled = self.cancel_notify.notified();
            tokio::pin!(cancelled);

            if !group.is_empty() {
                tokio::select! {
                    biased;
                    () = &mut cancelled => {
                        self.clear();
                        return Err(JsNativeError::error()
                            .with_message("code execution cancelled")
                            .into());
                    }
                    item = group.next() => {
                        if let Some(Err(err)) = item {
                            self.clear();
                            return Err(err);
                        }
                    }
                }
            } else {
                let next_deadline = self.timeout_jobs.borrow().keys().next().copied();
                if let Some(deadline) = next_deadline {
                    let now = context.borrow().clock().now();
                    let wait_ns = deadline
                        .nanos_since_epoch()
                        .saturating_sub(now.nanos_since_epoch())
                        .min(u128::from(u64::MAX)) as u64;
                    tokio::select! {
                    biased;
                    () = &mut cancelled => {
                        self.clear();
                        return Err(JsNativeError::error()
                            .with_message("code execution cancelled")
                            .into());
                    }
                    () = tokio::time::sleep(Duration::from_nanos(wait_ns)) => {}
                    }
                }
            }
        }

        Ok(())
    }
}

struct JsBlockingCall<'a> {
    source: &'a str,
    allowed_names: &'a [String],
    limits: &'a CodeLimits,
    req_tx: mpsc::UnboundedSender<InvokeReq>,
    stop_worker: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    log_buffer: Arc<StdMutex<LogBuffer>>,
    rt_handle: tokio::runtime::Handle,
}

fn run_js_blocking(call: JsBlockingCall<'_>) -> Result<Value, String> {
    let JsBlockingCall {
        source,
        allowed_names,
        limits,
        req_tx,
        stop_worker,
        cancel_notify,
        log_buffer,
        rt_handle,
    } = call;
    let executor = Rc::new(CodeJobExecutor::new(
        Arc::clone(&stop_worker),
        Arc::clone(&cancel_notify),
        rt_handle,
    ));
    let mut context = Context::builder()
        .job_executor(executor.clone())
        .build()
        .map_err(|e| e.to_string())?;

    {
        let rt_limits = context.runtime_limits_mut();
        rt_limits.set_loop_iteration_limit(limits.max_loop_iterations);
        rt_limits.set_recursion_limit(limits.max_recursion_depth);
        rt_limits.set_stack_size_limit(limits.max_stack_size);
    }

    let call_count = Arc::new(AtomicU32::new(0));
    let req_tx = Arc::new(req_tx);
    let call_count_host = Arc::clone(&call_count);
    let req_tx_host = Arc::clone(&req_tx);
    let stop_worker_host = Arc::clone(&stop_worker);
    let max_calls = limits.max_nested_calls;

    // SAFETY: the closure only captures `Arc` handles (no Boa GC values) and
    // is owned by this `Context` for its lifetime.
    let invoke = unsafe {
        NativeFunction::from_closure(move |_this, args, context| -> JsResult<JsValue> {
            invoke_from_js(
                args,
                context,
                &req_tx_host,
                &call_count_host,
                max_calls,
                &stop_worker_host,
            )
        })
    };
    context
        .register_global_callable(js_string!("__invoke"), 2, invoke)
        .map_err(|e| e.to_string())?;

    let allowed_for_list = Arc::new(allowed_names.to_vec());
    // SAFETY: the closure captures only an `Arc<Vec<String>>` (no Boa GC values).
    let list_tools = unsafe {
        NativeFunction::from_closure(move |_this, _args, context| -> JsResult<JsValue> {
            let arr = json!(allowed_for_list.as_ref());
            json_to_js(&arr, context)
        })
    };
    context
        .register_global_callable(js_string!("__listTools"), 0, list_tools)
        .map_err(|e| e.to_string())?;

    register_console(&mut context, log_buffer).map_err(|e| e.to_string())?;

    let wrapped = format!(
        "(async function() {{\n\
           const __allowed = __listTools();\n\
           const __allowedSet = new Set(__allowed);\n\
           const __call = (name, args) => __invoke(String(name), args === undefined ? {{}} : args);\n\
           const __reserved = new Set(['then', 'catch', 'finally', 'toJSON', 'valueOf', 'toString']);\n\
           const tools = new Proxy(Object.create(null), {{\n\
             get(_target, prop) {{\n\
               if (typeof prop === 'symbol' || __reserved.has(prop)) {{\n\
                 return undefined;\n\
               }}\n\
               if (prop === 'call') {{\n\
                 return (name, args) => __call(name, args);\n\
               }}\n\
               if (prop === 'list') {{\n\
                 return () => [...__allowed];\n\
               }}\n\
               return (args) => __call(prop, args);\n\
             }},\n\
             has(_target, prop) {{\n\
               return typeof prop === 'string' && (__allowedSet.has(prop) || prop === 'call' || prop === 'list');\n\
             }},\n\
             ownKeys() {{\n\
               return [...__allowed];\n\
             }},\n\
             getOwnPropertyDescriptor(_target, prop) {{\n\
               if (typeof prop === 'string' && __allowedSet.has(prop)) {{\n\
                 return {{ configurable: true, enumerable: true, writable: false, value: (args) => __call(prop, args) }};\n\
               }}\n\
               return undefined;\n\
             }}\n\
           }});\n\
           {source}\n\
         }})()"
    );

    let eval_value = context
        .eval(Source::from_bytes(wrapped.as_bytes()))
        .map_err(|e| e.to_string())?;
    let promise = eval_value
        .as_object()
        .and_then(|obj| JsPromise::from_object(obj).ok())
        .ok_or_else(|| "script wrapper did not evaluate to a Promise".to_string())?;
    executor.set_root_promise(promise.clone());

    loop {
        if stop_worker.load(Ordering::Acquire) {
            return Err("code execution cancelled".to_string());
        }
        match promise.state() {
            PromiseState::Pending => {
                if executor.is_empty() {
                    return Err("script returned a promise that never resolved".to_string());
                }
                context.run_jobs().map_err(|e| e.to_string())?;
            }
            PromiseState::Fulfilled(value) => return js_to_json(&value, &mut context),
            PromiseState::Rejected(reason) => return Err(JsError::from_opaque(reason).to_string()),
        }
    }
}

fn register_console(context: &mut Context, log_buffer: Arc<StdMutex<LogBuffer>>) -> JsResult<()> {
    let make_log_fn =
        |level: Option<&'static str>, buf: Arc<StdMutex<LogBuffer>>| -> NativeFunction {
            // SAFETY: closure captures only `Option<&'static str>` and `Arc<StdMutex<LogBuffer>>`
            // (no Boa GC values).
            unsafe {
                NativeFunction::from_closure(move |_this, args, ctx| -> JsResult<JsValue> {
                    let mut parts = Vec::with_capacity(args.len());
                    for arg in args {
                        parts.push(format_js_arg(arg, ctx));
                    }
                    let text = parts.join(" ");
                    let line = match level {
                        Some(prefix) => format!("[{prefix}] {text}"),
                        None => text,
                    };
                    if let Ok(mut guard) = buf.lock() {
                        guard.push(line);
                    }
                    Ok(JsValue::undefined())
                })
            }
        };

    let console_obj = {
        let mut init = ObjectInitializer::new(context);
        init.function(
            make_log_fn(None, Arc::clone(&log_buffer)),
            js_string!("log"),
            0,
        );
        init.function(
            make_log_fn(None, Arc::clone(&log_buffer)),
            js_string!("info"),
            0,
        );
        init.function(
            make_log_fn(Some("warn"), Arc::clone(&log_buffer)),
            js_string!("warn"),
            0,
        );
        init.function(
            make_log_fn(Some("error"), log_buffer),
            js_string!("error"),
            0,
        );
        init.build()
    };
    context.register_global_property(js_string!("console"), console_obj, Attribute::all())?;
    Ok(())
}

fn format_js_arg(value: &JsValue, context: &mut Context) -> String {
    if let Some(s) = value.as_string() {
        return s.to_std_string_escaped();
    }
    if value.is_undefined() {
        return "undefined".to_string();
    }
    if value.is_null() {
        return "null".to_string();
    }
    if let Ok(Some(json_val)) = value.to_json(context)
        && let Ok(text) = serde_json::to_string(&json_val)
    {
        return text;
    }
    value
        .to_string(context)
        .map(|s| s.to_std_string_escaped())
        .unwrap_or_else(|_| "[unprintable]".to_string())
}

fn invoke_from_js(
    args: &[JsValue],
    context: &mut Context,
    req_tx: &mpsc::UnboundedSender<InvokeReq>,
    call_count: &AtomicU32,
    max_calls: u32,
    stop_worker: &AtomicBool,
) -> JsResult<JsValue> {
    if stop_worker.load(Ordering::Acquire) {
        return Err(JsNativeError::error()
            .with_message("code execution cancelled")
            .into());
    }
    let name = args
        .first()
        .cloned()
        .unwrap_or(JsValue::undefined())
        .to_string(context)?
        .to_std_string_escaped();
    if name == CODE_TOOL_NAME || name == ROUTER_TOOL_NAME {
        return Ok(JsPromise::reject(
            JsNativeError::typ().with_message(format!("tool `{name}` cannot be called from code")),
            context,
        )
        .into());
    }
    let prev = call_count.fetch_add(1, Ordering::SeqCst);
    if prev >= max_calls {
        return Ok(JsPromise::reject(
            JsNativeError::range()
                .with_message(format!("exceeded max nested tool calls ({max_calls})")),
            context,
        )
        .into());
    }
    let args_json = match args.get(1) {
        Some(value) if !value.is_undefined() && !value.is_null() => {
            match js_to_json(value, context) {
                Ok(v) => v,
                Err(e) => {
                    return Ok(
                        JsPromise::reject(JsNativeError::typ().with_message(e), context).into(),
                    );
                }
            }
        }
        _ => json!({}),
    };

    let (reply_tx, reply_rx) = oneshot::channel();
    if req_tx
        .send(InvokeReq {
            name,
            args: args_json,
            reply: reply_tx,
        })
        .is_err()
    {
        return Ok(JsPromise::reject(
            JsNativeError::error().with_message("code runtime closed"),
            context,
        )
        .into());
    }

    let promise = JsPromise::from_async_fn(
        async move |context| match reply_rx.await {
            Ok(Ok(value)) => {
                let mut ctx = context.borrow_mut();
                json_to_js(&value, &mut ctx)
            }
            Ok(Err(message)) => Err(JsNativeError::error().with_message(message).into()),
            Err(_) => Err(JsNativeError::error()
                .with_message("code execution cancelled")
                .into()),
        },
        context,
    );
    Ok(promise.into())
}

fn js_to_json(value: &JsValue, context: &mut Context) -> Result<Value, String> {
    if value.is_undefined() {
        return Ok(Value::Null);
    }
    value
        .to_json(context)
        .map_err(|e| e.to_string())
        .and_then(|opt| opt.ok_or_else(|| "could not convert JS value to JSON".into()))
}

fn json_to_js(value: &Value, context: &mut Context) -> JsResult<JsValue> {
    JsValue::from_json(value, context)
}

/// Parse the `source` argument from a `code` tool call.
pub fn source_from_arguments(arguments: &Value) -> Result<String, ToolInvokeError> {
    arguments
        .get("source")
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            ToolInvokeError::handler(
                "`code` requires a non-empty `source` string",
                Some("missing_source".into()),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{Tool, ToolSpec};
    use async_trait::async_trait;

    struct AddTool;

    #[async_trait]
    impl Tool for AddTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "add".into(),
                description: Some("add two numbers".into()),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "b": {"type": "number"}
                    }
                }),
                static_tool: false,
            }
        }

        async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
            let a = arguments.get("a").and_then(Value::as_i64).unwrap_or(0);
            let b = arguments.get("b").and_then(Value::as_i64).unwrap_or(0);
            Ok(json!({"sum": a + b}))
        }
    }

    struct SlowTool {
        delay: Duration,
    }

    #[async_trait]
    impl Tool for SlowTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new("slow", json!({"type": "object"}))
        }

        async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
            tokio::time::sleep(self.delay).await;
            Ok(arguments)
        }
    }

    fn allow(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| (*s).to_string()).collect()
    }

    #[tokio::test]
    async fn script_calls_allowlisted_tool_and_reduces() {
        let registry = ToolRegistry::new();
        registry
            .register(std::sync::Arc::new(AddTool))
            .await
            .unwrap();
        let out = execute_code(
            r#"
              const a = await tools.add({a: 2, b: 3});
              const b = await tools.call("add", {a: a.sum, b: 4});
              return { total: b.sum };
            "#,
            &allow(&["add"]),
            &registry,
            CodeLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], true);
        assert_eq!(out["result"]["total"], 9);
        assert_eq!(out["calls"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn promise_all_runs_nested_tools_concurrently() {
        let registry = ToolRegistry::new();
        registry
            .register(Arc::new(SlowTool {
                delay: Duration::from_millis(80),
            }))
            .await
            .unwrap();
        let start = std::time::Instant::now();
        let out = execute_code(
            r#"
              const [a, b, c] = await Promise.all([
                tools.slow({id: 1}),
                tools.slow({id: 2}),
                tools.slow({id: 3}),
              ]);
              return [a.id, b.id, c.id];
            "#,
            &allow(&["slow"]),
            &registry,
            CodeLimits::default(),
        )
        .await
        .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(out["ok"], true);
        assert_eq!(out["result"], json!([1, 2, 3]));
        assert!(
            elapsed < Duration::from_millis(200),
            "expected concurrent Promise.all (<200ms), got {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn unknown_tool_is_an_error_result() {
        let registry = ToolRegistry::new();
        let out = execute_code(
            r#"return await tools.missing({});"#,
            &allow(&["add"]),
            &registry,
            CodeLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], false);
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("not available to code")
        );
    }

    #[tokio::test]
    async fn cannot_call_code_or_router_from_script() {
        let registry = ToolRegistry::new();
        let out = execute_code(
            r#"return await tools.code({source: "return 1"});"#,
            &allow(&[CODE_TOOL_NAME]),
            &registry,
            CodeLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], false);
        assert!(out["error"].as_str().unwrap().contains("cannot be called"));
    }

    #[tokio::test]
    async fn empty_source_is_rejected() {
        let registry = ToolRegistry::new();
        let err = execute_code("   ", &allow(&[]), &registry, CodeLimits::default())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("empty"));
    }

    #[tokio::test]
    async fn tight_loop_returns_without_pinning_worker() {
        let registry = ToolRegistry::new();
        let limits = CodeLimits {
            timeout: Duration::from_millis(10),
            max_loop_iterations: 1_000_000,
            ..CodeLimits::default()
        };

        let result = tokio::time::timeout(
            Duration::from_secs(1),
            execute_code("while (true) {}", &allow(&[]), &registry, limits),
        )
        .await
        .expect("tight loop should return promptly");

        match result {
            Ok(value) => {
                assert_eq!(value["ok"], false);
                assert!(value["error"].as_str().unwrap().contains("loop"));
            }
            Err(err) => assert!(err.to_string().contains("timed out")),
        }
    }

    #[tokio::test]
    async fn pre_cancelled_execution_stops_before_running_code() {
        let registry = ToolRegistry::new();
        let token = CancellationToken::new();
        token.cancel();

        let err = execute_code_with_cancel(
            "while (true) {}",
            &allow(&[]),
            &registry,
            CodeLimits::default(),
            Some(&token),
        )
        .await
        .unwrap_err();

        assert!(err.to_string().contains("cancelled"));
    }

    #[tokio::test]
    async fn console_logs_are_captured_and_capped() {
        let registry = ToolRegistry::new();
        let limits = CodeLimits {
            max_log_entries: 3,
            max_log_chars: 100,
            ..CodeLimits::default()
        };
        let out = execute_code(
            r#"
              console.log("first", {a: 1});
              console.warn("second");
              console.error("third");
              console.info("fourth");
              return 42;
            "#,
            &allow(&[]),
            &registry,
            limits,
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], true);
        assert_eq!(out["result"], 42);
        let logs = out["logs"].as_array().unwrap();
        assert_eq!(logs[0], "first {\"a\":1}");
        assert_eq!(logs[1], "[warn] second");
        assert_eq!(logs[2], "[error] third");
        assert_eq!(logs[3], "[logs truncated]");
    }

    #[tokio::test]
    async fn tools_proxy_supports_introspection_and_avoids_thenable_trap() {
        let registry = ToolRegistry::new();
        let out = execute_code(
            r#"
              const keys = Object.keys(tools);
              const listed = tools.list();
              const hasAdd = 'add' in tools;
              const thenProp = tools.then;
              const resolved = await Promise.resolve(tools);
              return { keys, listed, hasAdd, hasThen: thenProp !== undefined, isTools: resolved === tools };
            "#,
            &allow(&["zeta", "add", CODE_TOOL_NAME, ROUTER_TOOL_NAME]),
            &registry,
            CodeLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], true);
        assert_eq!(out["result"]["keys"], json!(["add", "zeta"]));
        assert_eq!(out["result"]["listed"], json!(["add", "zeta"]));
        assert_eq!(out["result"]["hasAdd"], true);
        assert_eq!(out["result"]["hasThen"], false);
        assert_eq!(out["result"]["isTools"], true);
    }

    #[tokio::test]
    async fn recursion_limit_and_max_output_chars_are_enforced() {
        let registry = ToolRegistry::new();
        let out = execute_code(
            "function f(n) { return f(n + 1); } return f(0);",
            &allow(&[]),
            &registry,
            CodeLimits {
                max_recursion_depth: 16,
                ..CodeLimits::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], false);
        assert!(out["error"].as_str().unwrap().contains("recursive"));

        let out = execute_code(
            "return 'x'.repeat(200);",
            &allow(&[]),
            &registry,
            CodeLimits {
                max_output_chars: 50,
                ..CodeLimits::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], false);
        assert!(out["error"].as_str().unwrap().contains("max_output_chars"));
    }

    #[tokio::test]
    async fn dangling_promise_does_not_hang() {
        let registry = ToolRegistry::new();
        let out = execute_code(
            "await new Promise(() => {}); return 1;",
            &allow(&[]),
            &registry,
            CodeLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(out["ok"], false);
        assert!(out["error"].as_str().unwrap().contains("never resolved"));
    }
}
