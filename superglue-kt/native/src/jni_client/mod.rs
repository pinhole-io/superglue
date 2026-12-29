// Client-related JNI. Names match `com.superglue.kt.SuperglueNativeJni` (Java).

use std::sync::Arc;

use jni::JNIEnv;
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jlong, jstring};
use serde_json::Value;
use serde_json::json;
use superglue::agents::AgentEngine as SgAgentEngine;
use superglue::batch::{BatchConfig, BatchRequest, ErrorStrategy, batch_complete};
use superglue::chat::{
    ChatOptions, StreamCallbacks, complete_with_tools, stream_complete, stream_complete_with_tools,
};
use superglue::guardrails::{
    BlocklistAction, BlocklistGuardrail, GuardrailConfig, GuardrailHandler, GuardrailStage,
    LengthStrategy, MaxLengthGuardrail, PiiRedactGuardrail,
};
use superglue::hooks::{HookConfig, HookErrorStrategy, HookStage};
use superglue::mcp::{McpHttpConfig, McpSession, McpStdioConfig};
use superglue::openai::ChatMessage;
use superglue::responses::{
    complete_with_tools as complete_response_with_tools, stream_response as stream_response_api,
};
use superglue::tools::{Tool, ToolSpec};

use crate::adapters::{GuardrailStateFilter, KotlinGuardrail, KotlinHook, KotlinJsonTool};
use crate::config::apply_status_emitter;
use crate::config::build_client_state;
use crate::config::parse_agent_spec;
use crate::handle::KHandle;
use crate::handle::alloc;
use crate::handle::get_client;
use crate::handle::get_status_emitter;
use crate::handle::remove;
use crate::jni_base::{
    completion_outcome_json, effective_http, ensure_jvm, jstr_from_str, jthrow, opt_i64,
    response_outcome_json, response_stream_outcome_json, runtime, spawn_token_stream,
    stream_outcome_json,
};

mod client_complete;
mod client_graph;
mod client_response;
mod guardrail;

pub(crate) fn jstring_to_rust(env: &mut JNIEnv, s: &JString) -> Result<String, jni::errors::Error> {
    let js = env.get_string(s)?;
    Ok(String::from(js))
}

pub(crate) fn opt_request_id(_env: &mut JNIEnv, request_id: &JString) -> Option<String> {
    // Empty string means None (callers use "" for absent).
    jstring_to_rust(_env, request_id)
        .ok()
        .filter(|s| !s.is_empty())
}

pub(crate) fn opt_reasoning_effort(env: &mut JNIEnv, effort: &JString) -> Option<String> {
    jstring_to_rust(env, effort).ok().filter(|s| !s.is_empty())
}

fn finalize_call_options(
    base: &ChatOptions,
    request_id: Option<String>,
    reasoning_effort: Option<String>,
) -> ChatOptions {
    let mut options = base.clone();
    options.request_id = request_id;
    if let Some(re) = reasoning_effort {
        options.reasoning_effort = Some(re);
    }
    options
}

// --- JNI ---

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientCreate(
    mut env: JNIEnv,
    _cl: JClass,
    config: JString,
) -> jlong {
    let _ = ensure_jvm(&mut env);
    let c: String = match jstring_to_rust(&mut env, &config) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return 0;
        }
    };
    let state = match build_client_state(&c) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return 0;
        }
    };
    alloc(KHandle::Client(Arc::new(state))) as jlong
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientCreateWithEmitter(
    mut env: JNIEnv,
    _cl: JClass,
    config: JString,
    emitter_handle: jlong,
) -> jlong {
    let _ = ensure_jvm(&mut env);
    let c: String = match jstring_to_rust(&mut env, &config) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return 0;
        }
    };
    let mut state = match build_client_state(&c) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return 0;
        }
    };
    if emitter_handle != 0 {
        let emitter = match get_status_emitter(emitter_handle as u64) {
            Ok(e) => e,
            Err(e) => {
                jthrow(&mut env, &e);
                return 0;
            }
        };
        apply_status_emitter(&mut state, emitter);
    }
    alloc(KHandle::Client(Arc::new(state))) as jlong
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientDestroy(
    mut _env: JNIEnv,
    _cl: JClass,
    handle: jlong,
) {
    remove(handle as u64);
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientCancel(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
) {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return;
        }
    };
    let next = state.cancel_tx.borrow().saturating_add(1);
    let _ = state.cancel_tx.send(next);
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientRegisterTool(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    name: JString,
    desc: JString,
    parameters_json: JString,
    static_tool: jboolean,
    callback: JObject,
) {
    let jvm = ensure_jvm(&mut env);
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return;
        }
    };
    let name = match jstring_to_rust(&mut env, &name) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let desc = match jstring_to_rust(&mut env, &desc) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let pjson = match jstring_to_rust(&mut env, &parameters_json) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let parameters: Value = match serde_json::from_str(&pjson) {
        Ok(v) => v,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let g = match env.new_global_ref(&callback) {
        Ok(g) => g,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let spec = ToolSpec {
        name,
        description: Some(desc),
        parameters_schema: parameters,
        static_tool: static_tool != 0,
    };
    let tool: Arc<dyn Tool> = Arc::new(KotlinJsonTool {
        spec,
        jvm: jvm.clone(),
        callback: g,
    });
    if let Err(e) = runtime().block_on(state.registry.register(tool)) {
        jthrow(&mut env, &e.to_string());
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientRegisterHook(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    stage: JString,
    name: JString,
    error_strategy: JString,
    callback: JObject,
) {
    let jvm = ensure_jvm(&mut env);
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return;
        }
    };
    let stage_s = jstring_to_rust(&mut env, &stage).unwrap_or_default();
    let hook_stage = match stage_s.parse::<HookStage>() {
        Ok(s) => s,
        Err(_) => {
            jthrow(
                &mut env,
                "invalid hook stage: expected pre_completion, post_completion, pre_tool, post_tool, on_retry, pre_batch_item, post_batch_item",
            );
            return;
        }
    };
    let name_s = jstring_to_rust(&mut env, &name).unwrap_or_default();
    let name_final = if name_s.is_empty() {
        "hook".to_string()
    } else {
        name_s
    };
    let es = jstring_to_rust(&mut env, &error_strategy).unwrap_or_default();
    let strategy = match (if es.is_empty() { "skip" } else { &es }).parse::<HookErrorStrategy>() {
        Ok(s) => s,
        Err(_) => {
            jthrow(
                &mut env,
                "invalid error_strategy; expected 'skip' or 'abort'",
            );
            return;
        }
    };
    let g = match env.new_global_ref(&callback) {
        Ok(g) => g,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let hook = KotlinHook {
        jvm: jvm.clone(),
        callback: g,
        name: name_final.clone(),
    };
    let config = HookConfig {
        name: name_final,
        error_strategy: strategy,
        handler: Arc::new(hook),
    };
    runtime().block_on(state.hooks.add(hook_stage, config));
}
