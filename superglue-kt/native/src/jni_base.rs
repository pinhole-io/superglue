//! Shared helpers for JNI modules.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use jni::JNIEnv;
use jni::JavaVM;
use jni::objects::{GlobalRef, JMethodID, JValue};
use jni::signature::{Primitive, ReturnType};
use jni::sys::jstring;
use serde::Serialize;
use serde_json::Value;
use superglue::http::HttpClient;
use tokio::runtime::Runtime;

pub static RT: OnceLock<Runtime> = OnceLock::new();
pub static JVM: OnceLock<Arc<JavaVM>> = OnceLock::new();

pub fn runtime() -> &'static Runtime {
    RT.get_or_init(|| Runtime::new().expect("tokio runtime"))
}

pub fn ensure_jvm(env: &mut JNIEnv) -> Arc<JavaVM> {
    // HTTPS on Android panics unless the platform verifier has a JVM and a Context.
    #[cfg(target_os = "android")]
    crate::android_verifier::ensure_initialized(env);
    JVM.get_or_init(|| {
        let vm = env.get_java_vm().expect("get_java_vm");
        Arc::new(vm)
    })
    .clone()
}

pub fn jthrow(env: &mut JNIEnv, msg: &str) {
    android_log_error(msg);
    let _ = env.throw_new("java/lang/RuntimeException", msg);
}

/// `reqwest` hides its cause behind `Display`. Walk it so the phone can show it.
pub fn explain_chat(err: &superglue::chat::ChatError) -> String {
    // `PartialTurn` prints the inner error and hides the variant.
    let mut root = err;
    while let superglue::chat::ChatError::PartialTurn { cause, .. } = root {
        root = cause;
    }
    let mut text = err.to_string();
    match root {
        superglue::chat::ChatError::Http(http) => append_http_cause(&mut text, http),
        other => {
            text.push_str(" || ");
            text.push_str(&format!("{other:?}"));
        }
    }
    text
}

fn append_http_cause(text: &mut String, err: &superglue::http::Error) {
    match err {
        superglue::http::Error::RetriesExhausted { last, .. } => append_http_cause(text, last),
        superglue::http::Error::Reqwest(reqwest) => {
            text.push_str(" || ");
            let mut source = std::error::Error::source(reqwest);
            if source.is_none() {
                text.push_str("no-source ");
            }
            while let Some(next) = source {
                text.push_str(&next.to_string());
                text.push_str(" / ");
                source = std::error::Error::source(next);
            }
            text.push_str(&format!(
                "connect={} timeout={} debug={reqwest:?}",
                reqwest.is_connect(),
                reqwest.is_timeout(),
            ));
        }
        other => {
            text.push_str(" || other=");
            text.push_str(&format!("{other:?}"));
        }
    }
}

fn android_log_error(msg: &str) {
    #[cfg(target_os = "android")]
    {
        #[link(name = "log")]
        unsafe extern "C" {
            fn __android_log_write(prio: i32, tag: *const u8, text: *const u8) -> i32;
        }
        let tag = b"superglue\0";
        let flat = msg.replace(['\0', '\n', '\r'], " ");
        let flat = flat.chars().take(3000).collect::<String>();
        let mut bytes = flat.into_bytes();
        bytes.push(0);
        unsafe {
            __android_log_write(6, tag.as_ptr(), bytes.as_ptr());
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = msg;
    }
}

pub fn jstr_from_str(env: &mut JNIEnv, s: &str) -> jstring {
    match env.new_string(s) {
        Ok(js) => js.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Map per-request `long` timeout: `-1` = use client default.
pub fn opt_i64(n: i64) -> Option<i64> {
    if n < 0 { None } else { Some(n) }
}

pub fn effective_http(
    base: &Arc<HttpClient>,
    timeout_secs: Option<i64>,
    connect_timeout_secs: Option<i64>,
) -> Result<Arc<HttpClient>, String> {
    if timeout_secs.is_none() && connect_timeout_secs.is_none() {
        return Ok(Arc::clone(base));
    }
    let t = timeout_secs
        .map(|s| Duration::from_secs(s.max(0) as u64))
        .unwrap_or(base.config.timeout);
    let ct = connect_timeout_secs
        .map(|s| Duration::from_secs(s.max(0) as u64))
        .unwrap_or(base.config.connect_timeout);
    base.clone_with_timeouts(t, ct)
        .map(Arc::new)
        .map_err(|e| e.to_string())
}

const MAX_CACHED_TOKEN_WORKERS: usize = 8;

struct TokenStreamJob {
    jvm: Arc<JavaVM>,
    callback: GlobalRef,
    rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    done: std::sync::mpsc::SyncSender<()>,
}

/// Completion handle for a streamed JNI token callback job.
pub struct TokenStreamHandle {
    done: std::sync::mpsc::Receiver<()>,
}

impl TokenStreamHandle {
    pub fn join(self) {
        let _ = self.done.recv();
    }
}

static TOKEN_WORKER_POOL: OnceLock<
    std::sync::Mutex<Vec<std::sync::mpsc::SyncSender<TokenStreamJob>>>,
> = OnceLock::new();

fn token_worker_pool() -> &'static std::sync::Mutex<Vec<std::sync::mpsc::SyncSender<TokenStreamJob>>>
{
    TOKEN_WORKER_POOL.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Dispatch token stream delivery onto a reusable permanently-attached JNI worker thread.
pub fn spawn_token_stream(
    jvm: Arc<JavaVM>,
    callback: GlobalRef,
    rx: tokio::sync::mpsc::UnboundedReceiver<String>,
) -> TokenStreamHandle {
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    let mut job = TokenStreamJob {
        jvm,
        callback,
        rx,
        done: done_tx,
    };

    loop {
        let pooled = {
            let mut pool = token_worker_pool()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pool.pop()
        };
        let Some(tx) = pooled else {
            break;
        };
        match tx.send(job) {
            Ok(()) => return TokenStreamHandle { done: done_rx },
            Err(err) => job = err.0,
        }
    }

    let (tx, job_rx) = std::sync::mpsc::sync_channel::<TokenStreamJob>(1);
    let _ = tx.send(job);
    std::thread::spawn(move || run_token_worker(tx, job_rx));
    TokenStreamHandle { done: done_rx }
}

fn run_token_worker(
    worker_tx: std::sync::mpsc::SyncSender<TokenStreamJob>,
    job_rx: std::sync::mpsc::Receiver<TokenStreamJob>,
) {
    let Ok(first) = job_rx.recv() else {
        return;
    };
    let worker_jvm = Arc::clone(&first.jvm);
    let Ok(mut env) = worker_jvm.attach_current_thread_permanently() else {
        return;
    };
    deliver_token_stream_with_env(&mut env, &first.callback, first.rx);
    let _ = first.done.send(());

    loop {
        {
            let mut pool = token_worker_pool()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if pool.len() >= MAX_CACHED_TOKEN_WORKERS {
                return;
            }
            pool.push(worker_tx.clone());
        }
        let Ok(job) = job_rx.recv() else {
            return;
        };
        if Arc::ptr_eq(&worker_jvm, &job.jvm) {
            deliver_token_stream_with_env(&mut env, &job.callback, job.rx);
        } else {
            deliver_token_stream(job.jvm, job.callback, job.rx);
        }
        let _ = job.done.send(());
    }
}

pub fn deliver_token_stream(
    jvm: Arc<JavaVM>,
    callback: GlobalRef,
    rx: tokio::sync::mpsc::UnboundedReceiver<String>,
) {
    let Ok(mut env) = jvm.attach_current_thread() else {
        return;
    };
    deliver_token_stream_with_env(&mut env, &callback, rx);
}

fn deliver_token_stream_with_env(
    env: &mut JNIEnv,
    callback: &GlobalRef,
    mut rx: tokio::sync::mpsc::UnboundedReceiver<String>,
) {
    let method_id = env
        .get_object_class(callback)
        .and_then(|cls| env.get_method_id(&cls, "onToken", "(Ljava/lang/String;)V"));
    let Ok(method_id) = method_id else {
        while let Some(delta) = rx.blocking_recv() {
            let _: jni::errors::Result<()> = env.with_local_frame(8, |env| {
                let jdelta = env.new_string(&delta)?;
                env.call_method(
                    callback,
                    "onToken",
                    "(Ljava/lang/String;)V",
                    &[JValue::Object(&jdelta)],
                )?;
                Ok(())
            });
        }
        return;
    };
    while let Some(first) = rx.blocking_recv() {
        let _: jni::errors::Result<()> = env.with_local_frame(8, |env| {
            deliver_one_token(env, callback, method_id, &first)?;
            while let Ok(next) = rx.try_recv() {
                deliver_one_token(env, callback, method_id, &next)?;
            }
            Ok(())
        });
    }
}

fn deliver_one_token(
    env: &mut JNIEnv,
    callback: &GlobalRef,
    method_id: JMethodID,
    delta: &str,
) -> jni::errors::Result<()> {
    let jdelta = env.new_string(delta)?;
    // SAFETY: `method_id` was looked up on `callback`'s class for `(Ljava/lang/String;)V`,
    // `jdelta` is a live local reference in the active local frame, and return type is void.
    unsafe {
        env.call_method_unchecked(
            callback,
            method_id,
            ReturnType::Primitive(Primitive::Void),
            &[JValue::Object(&jdelta).as_jni()],
        )?;
    }
    let _ = env.delete_local_ref(jdelta);
    Ok(())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CompletionOutcomePayload<'a> {
    content: &'a Option<String>,
    rounds: u32,
    usage: Option<Value>,
    request_id: &'a str,
    model_used: &'a str,
    messages: &'a [superglue::openai::ChatMessage],
}

pub fn completion_outcome_json(outcome: superglue::chat::CompletionOutcome) -> String {
    let usage = outcome.usage.as_ref().map(superglue::usage_to_json);
    let payload = CompletionOutcomePayload {
        content: &outcome.content,
        rounds: outcome.rounds,
        usage,
        request_id: &outcome.request_id,
        model_used: &outcome.model_used,
        messages: &outcome.messages,
    };
    serde_json::to_string(&payload).unwrap_or_else(|e| format!(r#"{{"error":"messages: {e}"}}"#))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ResponseOutcomePayload<'a> {
    id: &'a str,
    content: &'a Option<String>,
    rounds: u32,
    usage: Option<Value>,
    request_id: &'a str,
    model_used: &'a str,
}

pub fn response_outcome_json(outcome: superglue::responses::ResponseOutcome) -> String {
    let usage = outcome.usage.as_ref().map(superglue::usage_to_json);
    let payload = ResponseOutcomePayload {
        id: &outcome.id,
        content: &outcome.content,
        rounds: outcome.rounds,
        usage,
        request_id: &outcome.request_id,
        model_used: &outcome.model_used,
    };
    serde_json::to_string(&payload).unwrap_or_else(|e| format!(r#"{{"error":"{e}"}}"#))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ResponseStreamOutcomePayload<'a> {
    id: &'a str,
    content: &'a str,
    usage: Option<Value>,
    request_id: &'a str,
    model_used: &'a str,
}

pub fn response_stream_outcome_json(o: superglue::responses::ResponseStreamOutcome) -> String {
    let usage = o.usage.as_ref().map(superglue::usage_to_json);
    let payload = ResponseStreamOutcomePayload {
        id: &o.id,
        content: &o.content,
        usage,
        request_id: &o.request_id,
        model_used: &o.model_used,
    };
    serde_json::to_string(&payload).unwrap_or_else(|e| format!(r#"{{"error":"{e}"}}"#))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StreamOutcomePayload<'a> {
    content: &'a str,
    finish_reason: &'a Option<String>,
    usage: Option<Value>,
    request_id: &'a str,
}

pub fn stream_outcome_json(o: superglue::chat::StreamOutcome) -> String {
    let usage = o.usage.as_ref().map(superglue::usage_to_json);
    let payload = StreamOutcomePayload {
        content: &o.content,
        finish_reason: &o.finish_reason,
        usage,
        request_id: &o.request_id,
    };
    serde_json::to_string(&payload).unwrap_or_else(|e| format!(r#"{{"error":"{e}"}}"#))
}
