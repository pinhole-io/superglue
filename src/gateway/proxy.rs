//! Chat completion proxy: request mapping and upstream forwarding.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use axum::http::StatusCode;
use futures_util::StreamExt;
use memchr::memmem::Finder;
use secrecy::SecretString;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::chat::{ChatError, ChatOptions, proxy_chat_post_bytes, proxy_chat_stream};
use crate::costing::{apply_resolved_cost_usd, fetch_generation_cost_usd};
use crate::gateway::GatewayState;
use crate::gateway::auth::AuthContext;
use crate::gateway::budget::{BudgetGuard, estimate_hold_usd, message_prompt_chars};
use crate::gateway::db::Database;
use crate::gateway::error::{GatewayError, GatewayResult};
use crate::gateway::model_access;
use crate::gateway::proxy_provider::{self, ProxyTarget};
use crate::http::{HttpClient, sse::SseParser};
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatMessage, ChatTool, ResponseFormat,
    StopSequence, StreamOptions, ToolChoice,
};
use crate::proto;
use crate::providers::ProviderId;
use crate::responses::{self, ResponseError};
use crate::tools::ToolSpec;
use serde_json::json;

#[cfg(feature = "capture")]
use crate::gateway::capture::{CaptureApi, CaptureSink, CaptureTap, CaptureTapContext};

/// Bounded buffer for gateway SSE proxy streams (matches gRPC stream channel size).
const GATEWAY_STREAM_BUFFER: usize = 64;

static USAGE_KEY_FINDER: LazyLock<Finder<'static>> = LazyLock::new(|| Finder::new(b"\"usage\""));

#[derive(Default)]
struct SseUsageFastScanner {
    parser: SseParser,
    pending_frame: Vec<u8>,
}

impl SseUsageFastScanner {
    fn push_chunk<E>(
        &mut self,
        chunk: &[u8],
        fast_skip: bool,
        mut on_event: impl FnMut(
            crate::http::sse::SseEventRef<'_>,
        ) -> Result<std::ops::ControlFlow<()>, E>,
    ) {
        if !fast_skip || !self.parser.is_empty() {
            let _ = self.parser.push_bytes_with(chunk, on_event);
            return;
        }
        let might_have_usage = contains_usage_with_boundary(&self.pending_frame, chunk)
            || self.pending_frame.len().saturating_add(chunk.len()) > 64 * 1024;
        if might_have_usage {
            if !self.pending_frame.is_empty() {
                let _ = self
                    .parser
                    .push_bytes_with(&self.pending_frame, &mut on_event);
                self.pending_frame.clear();
            }
            let _ = self.parser.push_bytes_with(chunk, on_event);
        } else {
            update_pending_frame(&mut self.pending_frame, chunk);
        }
    }
}

fn contains_usage_with_boundary(pending: &[u8], chunk: &[u8]) -> bool {
    if USAGE_KEY_FINDER.find(chunk).is_some() {
        return true;
    }
    if pending.is_empty() || chunk.is_empty() {
        return false;
    }
    let tail_len = pending.len().min(6);
    let head_len = chunk.len().min(6);
    let mut window = [0u8; 12];
    window[..tail_len].copy_from_slice(&pending[pending.len() - tail_len..]);
    window[tail_len..tail_len + head_len].copy_from_slice(&chunk[..head_len]);
    USAGE_KEY_FINDER
        .find(&window[..tail_len + head_len])
        .is_some()
}

fn rfind_sse_delim_end(chunk: &[u8]) -> Option<usize> {
    let lf = memchr::memmem::rfind(chunk, b"\n\n").map(|pos| pos + 2);
    let crlf = memchr::memmem::rfind(chunk, b"\r\n\r\n").map(|pos| pos + 4);
    match (lf, crlf) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

fn update_pending_frame(pending: &mut Vec<u8>, chunk: &[u8]) {
    if chunk.ends_with(b"\n\n") || chunk.ends_with(b"\r\n\r\n") {
        pending.clear();
        return;
    }
    if let Some(after_delim) = rfind_sse_delim_end(chunk) {
        pending.clear();
        pending.extend_from_slice(&chunk[after_delim..]);
        return;
    }
    if pending.ends_with(b"\n") && chunk.starts_with(b"\n") {
        pending.clear();
        pending.extend_from_slice(&chunk[1..]);
        return;
    }
    if pending.ends_with(b"\r\n\r") && chunk.starts_with(b"\n") {
        pending.clear();
        pending.extend_from_slice(&chunk[1..]);
        return;
    }
    if pending.ends_with(b"\r\n") && chunk.starts_with(b"\r\n") {
        pending.clear();
        pending.extend_from_slice(&chunk[2..]);
        return;
    }
    if pending.ends_with(b"\r") && chunk.starts_with(b"\n\r\n") {
        pending.clear();
        pending.extend_from_slice(&chunk[3..]);
        return;
    }
    pending.extend_from_slice(chunk);
}

#[cfg(feature = "capture")]
fn capture_max_bytes(capture: &Option<Arc<CaptureSink>>) -> usize {
    capture
        .as_ref()
        .map(|sink| sink.max_response_bytes())
        .unwrap_or(0)
}

struct ExtractedUsage {
    usage: proto::Usage,
    generation_id: Option<String>,
}

fn has_non_null_usage(data: &str) -> bool {
    let mut rest = data;
    while let Some(idx) = rest.find("\"usage\"") {
        rest = &rest[idx + "\"usage\"".len()..];
        let trimmed = rest.trim_start();
        let Some(after_colon) = trimmed.strip_prefix(':') else {
            return true;
        };
        if !after_colon.trim_start().starts_with("null") {
            return true;
        }
    }
    false
}

fn extract_openai_chat_usage(data: &str) -> Option<ExtractedUsage> {
    if !has_non_null_usage(data) {
        return None;
    }
    let chunk: ChatCompletionChunk = serde_json::from_str(data).ok()?;
    let usage = chunk.usage.as_ref().map(usage_from_compat)?;
    let generation_id = (!chunk.id.is_empty()).then_some(chunk.id);
    Some(ExtractedUsage {
        usage,
        generation_id,
    })
}

fn extract_openai_responses_usage(data: &str) -> Option<ExtractedUsage> {
    if !has_non_null_usage(data) {
        return None;
    }
    let v: Value = serde_json::from_str(data).ok()?;
    let usage = v
        .pointer("/response/usage")
        .map(usage_from_responses_json)?;
    let generation_id = v
        .pointer("/response/id")
        .or_else(|| v.get("id"))
        .and_then(|id| id.as_str())
        .filter(|id| !id.is_empty())
        .map(str::to_string);
    Some(ExtractedUsage {
        usage,
        generation_id,
    })
}

async fn resolve_proxy_cost(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    provider: ProviderId,
    model: &str,
    usage: &mut proto::Usage,
    generation_id: Option<&str>,
) -> f64 {
    let generation = match generation_id {
        Some(id) => fetch_generation_cost_usd(http, credentials, provider, id).await,
        None => None,
    };
    apply_resolved_cost_usd(model, usage, generation.or(usage.cost_usd))
}

pub(crate) async fn record_usage_async(
    db: &Database,
    key_id: Option<&str>,
    user_id: &str,
    model: &str,
    usage: &proto::Usage,
    cost: f64,
    request_id: &str,
) -> GatewayResult<()> {
    let key_id = key_id.map(str::to_string);
    let user_id = user_id.to_string();
    let model = model.to_string();
    let request_id = request_id.to_string();
    let prompt_tokens = usage.prompt_tokens;
    let completion_tokens = usage.completion_tokens;
    db.run_blocking(move |db| {
        db.record_usage(crate::gateway::db::RecordUsageParams {
            key_id: key_id.as_deref(),
            user_id: &user_id,
            model: &model,
            prompt_tokens,
            completion_tokens,
            cost_usd: cost,
            request_id: &request_id,
        })
    })
    .await
}

/// Validate model access and reserve budget before proxying (async-safe).
pub async fn preflight_async(
    db: &Database,
    auth: &AuthContext,
    user_id: &str,
    model: &str,
    request_id: &str,
    estimate_usd: f64,
    skip_allowlist: bool,
) -> GatewayResult<BudgetGuard> {
    validate_model_access(auth, model, skip_allowlist)?;
    let user_id = user_id.to_string();
    let request_id_owned = request_id.to_string();
    let held = db
        .run_blocking(move |db| {
            reserve_budget_for_preflight(db, &user_id, &request_id_owned, estimate_usd)
        })
        .await?;
    Ok(if held {
        BudgetGuard::arm(db.clone(), request_id)
    } else {
        BudgetGuard::unarmed()
    })
}

struct PreparedModel {
    model: String,
    reasoning_effort: Option<String>,
    max_reasoning_effort: Option<String>,
    forced: bool,
    hold: BudgetGuard,
}

/// Pick the profile route, then reserve budget against the served model in one DB pass.
async fn prepare_model_call(
    db: &Database,
    auth: &AuthContext,
    user_id: &str,
    requested_model: &str,
    request_id: &str,
    prompt_chars: usize,
    max_completion_tokens: Option<u32>,
) -> GatewayResult<PreparedModel> {
    let auth = auth.clone();
    let user_id_owned = user_id.to_string();
    let requested = requested_model.to_string();
    let request_id_owned = request_id.to_string();
    let (model, reasoning_effort, max_reasoning_effort, forced, held) = db
        .run_blocking(move |db| {
            let active = if auth.is_master {
                None
            } else {
                db.active_chat_route(&user_id_owned)?
            };
            let (model, reasoning_effort, max_reasoning_effort, forced) = match active {
                Some(step) => (
                    step.model,
                    step.reasoning_effort,
                    step.max_reasoning_effort,
                    true,
                ),
                None => (requested, None, None, false),
            };
            let estimate = hold_estimate(&model, prompt_chars, max_completion_tokens);
            let held = preflight_with_held(
                db,
                &auth,
                &user_id_owned,
                &model,
                &request_id_owned,
                estimate,
                forced,
            )?;
            Ok((model, reasoning_effort, max_reasoning_effort, forced, held))
        })
        .await?;
    let hold = if held {
        BudgetGuard::arm(db.clone(), request_id)
    } else {
        BudgetGuard::unarmed()
    };
    Ok(PreparedModel {
        model,
        reasoning_effort,
        max_reasoning_effort,
        forced,
        hold,
    })
}

fn apply_served_reasoning(
    options: &mut ChatOptions,
    step_effort: Option<&str>,
    profile_max: Option<&str>,
    auth: &AuthContext,
) {
    if let Some(effort) = step_effort {
        options.reasoning_effort = Some(effort.to_string());
    }
    clamp_reasoning(options, profile_max);
    apply_reasoning_cap(options, auth);
}

fn clamp_reasoning(options: &mut ChatOptions, max: Option<&str>) {
    let Some(max) = max else {
        return;
    };
    if let Some(effort) = options.reasoning_effort.as_deref()
        && let Some(clamped) = crate::chat::reasoning::clamp_reasoning_effort_str(effort, max)
    {
        options.reasoning_effort = Some(clamped);
    }
}

fn sync_responses_effort(body: &mut GatewayResponsesBody, effort: Option<&str>) {
    let Some(effort) = effort else {
        return;
    };
    let slot = body
        .extra
        .entry("reasoning".to_string())
        .or_insert_with(|| json!({}));
    if let Some(object) = slot.as_object_mut() {
        object.insert("effort".to_string(), json!(effort));
    } else {
        *slot = json!({ "effort": effort });
    }
}

struct CountWriter(usize);

impl std::io::Write for CountWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn serialized_json_len<T: serde::Serialize>(value: &T) -> usize {
    let mut writer = CountWriter(0);
    if serde_json::to_writer(&mut writer, value).is_ok() {
        writer.0
    } else {
        0
    }
}

fn responses_prompt_chars(body: &GatewayResponsesBody) -> usize {
    let input_chars = match &body.input {
        Value::String(text) => text.len(),
        other => serialized_json_len(other),
    };
    input_chars + body.instructions.as_ref().map_or(0, String::len)
}

fn responses_max_completion(body: &GatewayResponsesBody) -> Option<u32> {
    ["max_output_tokens", "max_completion_tokens"]
        .into_iter()
        .find_map(|key| {
            body.extra
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
        })
}

fn hold_estimate(model: &str, prompt_chars: usize, max_completion_tokens: Option<u32>) -> f64 {
    if proxy_provider::is_proxy_model(model) {
        return 0.0;
    }
    estimate_hold_usd(model, prompt_chars, max_completion_tokens)
}

/// Parsed gateway completion request with optional master-key user field.
#[derive(Debug, serde::Deserialize)]
pub struct GatewayCompletionBody {
    #[serde(flatten)]
    pub completion: ChatCompletionRequest,
    /// Required when using the master key; ignored for virtual keys.
    #[serde(default)]
    pub user: Option<String>,
}

/// Parsed gateway Responses request with optional master-key user field.
#[derive(Debug, serde::Deserialize)]
pub struct GatewayResponsesBody {
    pub model: String,
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, Value>,
    #[serde(default)]
    pub user: Option<String>,
}

fn response_error_to_gateway(err: ResponseError) -> GatewayError {
    chat_error_to_gateway(err.into())
}

fn chat_options_from_responses(body: &GatewayResponsesBody, request_id: &str) -> ChatOptions {
    let mut options = ChatOptions {
        base_url: "https://api.openai.com".into(),
        api_key: SecretString::from(String::new()),
        model: body.model.clone(),
        max_tool_rounds: 0,
        system_prompt: body.instructions.clone(),
        ..ChatOptions::default()
    };
    options.request_id = Some(request_id.to_string());
    let mut extra = body.extra.clone();
    if let Some(reasoning) = extra.remove("reasoning") {
        if let Some(effort) = reasoning.get("effort").and_then(|e| e.as_str()) {
            options.reasoning_effort = Some(effort.to_string());
        }
        if let Some(summary) = reasoning.get("summary").and_then(|s| s.as_str())
            && let Some(level) = crate::chat::reasoning::ReasoningSummaryLevel::parse_str(summary)
        {
            options.reasoning_summary = level;
        }
    }
    if !extra.is_empty() {
        options.extra_json = Some(Value::Object(
            extra
                .into_iter()
                .collect::<serde_json::Map<String, Value>>(),
        ));
    }
    options
}

fn apply_reasoning_cap(options: &mut ChatOptions, auth: &AuthContext) {
    if auth.is_master {
        return;
    }
    let Some(max) = auth.max_reasoning_effort.as_deref() else {
        return;
    };
    if let Some(ref effort) = options.reasoning_effort
        && let Some(clamped) = crate::chat::reasoning::clamp_reasoning_effort_str(effort, max)
    {
        options.reasoning_effort = Some(clamped);
    }
}

fn messages_from_responses_input(input: &Value) -> Vec<ChatMessage> {
    if let Some(text) = input.as_str() {
        return vec![ChatMessage::text("user", text)];
    }
    if let Some(items) = input.as_array() {
        let mut messages = Vec::new();
        for item in items {
            let Some(typ) = item.get("type").and_then(|t| t.as_str()) else {
                continue;
            };
            if typ == "message" {
                let role = item.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                let content = item.get("content").map(|c| {
                    if let Some(s) = c.as_str() {
                        s.to_string()
                    } else {
                        c.to_string()
                    }
                });
                if let Some(text) = content {
                    messages.push(ChatMessage::text(role, text));
                }
            }
        }
        if !messages.is_empty() {
            return messages;
        }
    }
    vec![ChatMessage::text("user", input.to_string())]
}

fn responses_body_value(body: GatewayResponsesBody) -> Value {
    let GatewayResponsesBody {
        model,
        input,
        instructions,
        stream,
        extra,
        user: _,
    } = body;
    let mut map = serde_json::Map::new();
    map.insert("model".into(), json!(model));
    map.insert("input".into(), input);
    if let Some(instructions) = instructions {
        map.insert("instructions".into(), json!(instructions));
    }
    if stream.unwrap_or(false) {
        map.insert("stream".into(), json!(true));
    }
    for (k, v) in extra {
        map.insert(k, v);
    }
    Value::Object(map)
}

fn usage_from_responses_json(u: &Value) -> proto::Usage {
    let input = u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let output = u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let total = u
        .get("total_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(u64::from(input) + u64::from(output)) as u32;
    let cached = crate::usage::cached_tokens_from_usage_json(u);
    let mut usage = crate::usage::usage_from_breakdown(crate::usage::UsageBreakdown {
        prompt_tokens: input,
        completion_tokens: output,
        total_tokens: Some(total),
        cached_tokens: cached,
        reasoning_tokens: None,
    });
    usage.cost_usd = crate::costing::billed_cost_usd_from_usage_json(u);
    usage
}

/// Non-streaming Responses proxy.
pub async fn proxy_response(
    state: &GatewayState,
    auth: &AuthContext,
    body: GatewayResponsesBody,
) -> GatewayResult<(bytes::Bytes, String)> {
    let http = state.http.as_ref();
    let credentials = &state.credentials;
    let db = &state.db;
    #[cfg(feature = "capture")]
    let capture = state.capture_sink();
    let request_id = Uuid::new_v4().to_string();
    let user_id = crate::gateway::auth::resolve_user_id(auth, body.user.as_deref())?;
    let mut body = body;
    let requested = body.model.clone();
    #[cfg(feature = "capture")]
    let max_response_bytes = capture_max_bytes(&capture);
    #[cfg(feature = "capture")]
    let mut tap = CaptureTap::begin(CaptureTapContext {
        sink: capture,
        request_id: request_id.clone(),
        user_id: user_id.clone(),
        key_id: auth.key_id.clone(),
        api: CaptureApi::Responses,
        model_requested: requested.clone(),
        stream: false,
        max_response_bytes,
    });
    let prepared = match prepare_model_call(
        db,
        auth,
        &user_id,
        &requested,
        &request_id,
        responses_prompt_chars(&body),
        responses_max_completion(&body),
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    body.model = prepared.model.clone();
    let model = prepared.model.clone();
    let mut hold = prepared.hold;
    if proxy_provider::is_proxy_model(&model) {
        let target = match load_proxy(state, &model).await {
            Ok(target) => target,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
        return forward_proxy_response(ProxyForward {
            state,
            auth,
            body,
            target,
            request_id,
            user_id,
            hold,
            #[cfg(feature = "capture")]
            tap,
        })
        .await;
    }

    let mut options = chat_options_from_responses(&body, &request_id);
    apply_served_reasoning(
        &mut options,
        prepared.reasoning_effort.as_deref(),
        prepared.max_reasoning_effort.as_deref(),
        auth,
    );
    if prepared.forced {
        sync_responses_effort(&mut body, options.reasoning_effort.as_deref());
    }
    let messages = messages_from_responses_input(&body.input);
    let req_body = responses_body_value(body);
    #[cfg(feature = "capture")]
    tap.set_request(&req_body);

    let (bytes, model_ref) = match responses::proxy_responses_post_bytes(
        http,
        credentials.as_ref(),
        &messages,
        &req_body,
        &options,
        &request_id,
    )
    .await
    {
        Ok(pair) => pair,
        Err(error) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(error.to_string());
            return Err(response_error_to_gateway(error));
        }
    };

    #[cfg(feature = "capture")]
    if tap.is_active() {
        tap.set_model_resolved(model_ref.raw.clone());
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            tap.set_response(&val);
        }
    }

    if let Some((mut proto_usage, generation_id)) = usage_from_responses_bytes(&bytes) {
        let cost = resolve_proxy_cost(
            http,
            credentials,
            model_ref.provider,
            model_ref.raw.as_str(),
            &mut proto_usage,
            generation_id.as_deref(),
        )
        .await;
        if let Err(error) = record_usage_async(
            db,
            auth.key_id.as_deref(),
            &user_id,
            &model_ref.raw,
            &proto_usage,
            cost,
            &request_id,
        )
        .await
        {
            hold.release().await;
            return Err(error);
        }
        hold.disarm();
        #[cfg(feature = "capture")]
        tap.finish(Some(&proto_usage), Some(cost));
    } else {
        hold.release().await;
        #[cfg(feature = "capture")]
        tap.finish(None, None);
    }

    Ok((bytes, request_id))
}

/// Streaming Responses proxy.
pub async fn proxy_response_stream(
    state: &GatewayState,
    auth: AuthContext,
    body: GatewayResponsesBody,
) -> GatewayResult<
    impl futures_util::Stream<Item = Result<bytes::Bytes, std::io::Error>> + Send + 'static,
> {
    let http = state.http.as_ref();
    let credentials = &state.credentials;
    let db = state.db.clone();
    #[cfg(feature = "capture")]
    let capture = state.capture_sink();
    let request_id = Uuid::new_v4().to_string();
    let user_id = crate::gateway::auth::resolve_user_id(&auth, body.user.as_deref())?;
    let mut body = body;
    let requested = body.model.clone();
    #[cfg(feature = "capture")]
    let max_response_bytes = capture_max_bytes(&capture);
    #[cfg(feature = "capture")]
    let mut tap = CaptureTap::begin(CaptureTapContext {
        sink: capture,
        request_id: request_id.clone(),
        user_id: user_id.clone(),
        key_id: auth.key_id.clone(),
        api: CaptureApi::Responses,
        model_requested: requested.clone(),
        stream: true,
        max_response_bytes,
    });
    let prepared = match prepare_model_call(
        &db,
        &auth,
        &user_id,
        &requested,
        &request_id,
        responses_prompt_chars(&body),
        responses_max_completion(&body),
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    body.model = prepared.model.clone();
    let model = prepared.model;
    let hold = prepared.hold;
    if proxy_provider::is_proxy_model(&model) {
        let target = match load_proxy(state, &model).await {
            Ok(target) => target,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
        return forward_proxy_response_stream(ProxyForward {
            state,
            auth: &auth,
            body,
            target,
            request_id,
            user_id,
            hold,
            #[cfg(feature = "capture")]
            tap,
        })
        .await;
    }

    let mut options = chat_options_from_responses(&body, &request_id);
    apply_served_reasoning(
        &mut options,
        prepared.reasoning_effort.as_deref(),
        prepared.max_reasoning_effort.as_deref(),
        &auth,
    );
    if prepared.forced {
        sync_responses_effort(&mut body, options.reasoning_effort.as_deref());
    }
    let messages = messages_from_responses_input(&body.input);
    let req_body = responses_body_value(body);
    #[cfg(feature = "capture")]
    tap.set_request(&req_body);

    let (byte_stream, model_ref) = match responses::proxy_responses_stream(
        http,
        credentials.as_ref(),
        &messages,
        &req_body,
        &options,
        &request_id,
    )
    .await
    {
        Ok(value) => value,
        Err(error) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(error.to_string());
            return Err(response_error_to_gateway(error));
        }
    };

    let key_id = auth.key_id.clone();
    let (tx, rx) = mpsc::channel(GATEWAY_STREAM_BUFFER);
    let is_anthropic = model_ref.provider == ProviderId::Anthropic;
    let model_raw = model_ref.raw.clone();
    let provider = model_ref.provider;
    let http = http.clone();
    let credentials = Arc::clone(credentials);

    tokio::spawn(async move {
        let mut tx = Some(tx);
        let mut hold = hold;
        let mut stream = byte_stream;
        let mut scanner = SseUsageFastScanner::default();
        let mut round_usage: Option<proto::Usage> = None;
        let mut generation_id: Option<String> = None;
        #[cfg(feature = "capture")]
        let capture_active = tap.is_active();
        #[cfg(not(feature = "capture"))]
        let capture_active = false;
        let fast_skip = !capture_active && !is_anthropic;
        #[cfg(feature = "capture")]
        tap.set_model_resolved(model_raw.clone());

        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    scanner.push_chunk(&bytes, fast_skip, |event| {
                        let data = event.data.trim();
                        #[cfg(feature = "capture")]
                        tap.push_sse(data);
                        if data.is_empty() || data == "[DONE]" {
                            return Ok::<_, std::convert::Infallible>(
                                std::ops::ControlFlow::Continue(()),
                            );
                        }
                        if is_anthropic {
                            let _ = crate::providers::anthropic_stream::AnthropicStreamAccumulator::apply_usage_from_sse_data(
                                &mut round_usage,
                                data,
                            );
                        } else if let Some(extracted) = extract_openai_responses_usage(data) {
                            if extracted.generation_id.is_some() {
                                generation_id = extracted.generation_id;
                            }
                            round_usage = Some(extracted.usage);
                        }
                        Ok(std::ops::ControlFlow::Continue(()))
                    });
                    if tx
                        .as_ref()
                        .expect("sender active")
                        .send(Ok(bytes))
                        .await
                        .is_err()
                    {
                        hold.release().await;
                        #[cfg(feature = "capture")]
                        tap.finish(None, None);
                        return;
                    }
                }
                Err(e) => {
                    hold.release().await;
                    #[cfg(feature = "capture")]
                    tap.finish_err(e.to_string());
                    if let Some(sender) = tx.take() {
                        let _ = sender.send(Err(std::io::Error::other(e.to_string()))).await;
                    }
                    return;
                }
            }
        }

        if let Some(mut usage) = round_usage {
            if provider.exposes_generation_cost()
                && generation_id.as_deref().is_some_and(|id| !id.is_empty())
            {
                tx.take();
            }
            let cost = resolve_proxy_cost(
                &http,
                credentials.as_ref(),
                provider,
                model_raw.as_str(),
                &mut usage,
                generation_id.as_deref(),
            )
            .await;
            let recorded = record_usage_async(
                &db,
                key_id.as_deref(),
                &user_id,
                &model_raw,
                &usage,
                cost,
                &request_id,
            )
            .await
            .is_ok();
            if recorded {
                hold.disarm();
            } else {
                hold.release().await;
            }
            tx.take();
            #[cfg(feature = "capture")]
            tap.finish(Some(&usage), Some(cost));
        } else {
            hold.release().await;
            tx.take();
            #[cfg(feature = "capture")]
            tap.finish(None, None);
        }
    });

    Ok(ReceiverStream::new(rx))
}

/// Map an OpenAI-shaped request to [`ChatOptions`] for upstream provider calls.
pub fn chat_options_from_request(req: &ChatCompletionRequest, request_id: &str) -> ChatOptions {
    let mut options = ChatOptions {
        base_url: "https://api.openai.com".into(),
        api_key: SecretString::from(String::new()),
        model: req.model.clone(),
        max_tool_rounds: 0,
        system_prompt: None,
        temperature: req.temperature,
        top_p: req.top_p,
        n: req.n,
        max_completion_tokens: req.max_completion_tokens,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        stop: req.stop.clone(),
        response_format: req.response_format.clone(),
        tool_choice: req.tool_choice.clone(),
        parallel_tool_calls: req.parallel_tool_calls,
        logprobs: req.logprobs,
        top_logprobs: req.top_logprobs,
        seed: req.seed,
        store: req.store,
        service_tier: req.service_tier.clone(),
        reasoning_effort: req.reasoning_effort.clone(),
        ..ChatOptions::default()
    };
    options.request_id = Some(request_id.to_string());
    if !req.extra.is_empty() {
        options.extra_json = Some(Value::Object(
            req.extra
                .clone()
                .into_iter()
                .collect::<serde_json::Map<String, Value>>(),
        ));
    }
    options
}

fn tool_specs_from_request(req: &ChatCompletionRequest) -> Option<Vec<ToolSpec>> {
    req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|t| ToolSpec {
                name: t.function.name.clone(),
                parameters_schema: t.function.parameters.clone(),
                description: t.function.description.clone(),
                static_tool: false,
            })
            .collect()
    })
}

fn usage_from_compat(usage: &crate::openai::Usage) -> proto::Usage {
    crate::usage::usage_from_compat(usage)
}

#[derive(serde::Deserialize)]
struct ChatUsageEnvelope {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    usage: Option<crate::openai::Usage>,
}

#[derive(serde::Deserialize)]
struct ResponsesUsageEnvelope {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    usage: Option<Value>,
}

fn usage_from_chat_response_bytes(bytes: &[u8]) -> Option<ExtractedUsage> {
    let envelope: ChatUsageEnvelope = serde_json::from_slice(bytes).ok()?;
    let usage = envelope.usage?;
    let generation_id = envelope.id.filter(|id| !id.is_empty());
    Some(ExtractedUsage {
        usage: usage_from_compat(&usage),
        generation_id,
    })
}

fn usage_from_responses_bytes(bytes: &[u8]) -> Option<(proto::Usage, Option<String>)> {
    let envelope: ResponsesUsageEnvelope = serde_json::from_slice(bytes).ok()?;
    let usage = envelope.usage.as_ref().map(usage_from_responses_json)?;
    let generation_id = envelope.id.filter(|id| !id.is_empty());
    Some((usage, generation_id))
}

fn chat_error_to_gateway(err: ChatError) -> GatewayError {
    match err {
        ChatError::Credentials(e) => GatewayError::upstream(e.to_string()),
        ChatError::Http(e) => GatewayError::upstream(e.to_string()),
        ChatError::Api(msg) => GatewayError::upstream(msg),
        ChatError::Serde(e) => GatewayError::upstream(e.to_string()),
        ChatError::UnsupportedProvider(provider) => GatewayError::bad_request(format!(
            "provider {provider} does not support chat completions; use POST /v1/systemone"
        )),
        ChatError::UnsupportedModelCapability(capability) => GatewayError::bad_request(format!(
            "{capability} model cannot be used for chat; use POST /v1/embeddings"
        )),
        other => GatewayError::upstream(other.to_string()),
    }
}

/// Validate model access and reserve budget before proxying.
#[cfg(test)]
pub fn preflight(
    db: &Database,
    auth: &AuthContext,
    user_id: &str,
    model: &str,
    request_id: &str,
    estimate_usd: f64,
    skip_allowlist: bool,
) -> GatewayResult<()> {
    preflight_with_held(
        db,
        auth,
        user_id,
        model,
        request_id,
        estimate_usd,
        skip_allowlist,
    )
    .map(|_| ())
}

fn validate_model_access(
    auth: &AuthContext,
    model: &str,
    skip_allowlist: bool,
) -> GatewayResult<()> {
    if !auth.is_master {
        if !model.contains(':') {
            return Err(GatewayError::forbidden(format!(
                "model must use provider:model format (e.g. openai:gpt-4o-mini); got {model}"
            )));
        }
        if !skip_allowlist {
            let patterns = auth.allowed_models.as_deref().unwrap_or(&[]);
            if !model_access::is_allowed(model, patterns) {
                return Err(GatewayError::forbidden(format!(
                    "model {model} is not allowed for this API key"
                )));
            }
        }
    }
    Ok(())
}

fn reserve_budget_for_preflight(
    db: &Database,
    user_id: &str,
    request_id: &str,
    estimate_usd: f64,
) -> GatewayResult<bool> {
    match db.reserve_budget_with_held(user_id, request_id, estimate_usd) {
        Err(GatewayError::WithStatus { status, .. }) if status == StatusCode::NOT_FOUND => Err(
            GatewayError::bad_request(format!("user {user_id} does not exist")),
        ),
        result => result,
    }
}

fn preflight_with_held(
    db: &Database,
    auth: &AuthContext,
    user_id: &str,
    model: &str,
    request_id: &str,
    estimate_usd: f64,
    skip_allowlist: bool,
) -> GatewayResult<bool> {
    validate_model_access(auth, model, skip_allowlist)?;
    reserve_budget_for_preflight(db, user_id, request_id, estimate_usd)
}

/// Non-streaming completion proxy.
pub async fn proxy_completion(
    state: &GatewayState,
    auth: &AuthContext,
    body: GatewayCompletionBody,
) -> GatewayResult<(bytes::Bytes, String)> {
    let http = state.http.as_ref();
    let credentials = &state.credentials;
    let db = &state.db;
    #[cfg(feature = "capture")]
    let capture = state.capture_sink();
    let request_id = Uuid::new_v4().to_string();
    let user_id = crate::gateway::auth::resolve_user_id(auth, body.user.as_deref())?;
    let mut body = body;
    let requested = body.completion.model.clone();
    #[cfg(feature = "capture")]
    let max_response_bytes = capture_max_bytes(&capture);
    #[cfg(feature = "capture")]
    let mut tap = CaptureTap::begin(CaptureTapContext {
        sink: capture,
        request_id: request_id.clone(),
        user_id: user_id.clone(),
        key_id: auth.key_id.clone(),
        api: CaptureApi::ChatCompletions,
        model_requested: requested.clone(),
        stream: false,
        max_response_bytes,
    });
    let prepared = match prepare_model_call(
        db,
        auth,
        &user_id,
        &requested,
        &request_id,
        message_prompt_chars(&body.completion.messages),
        body.completion.max_completion_tokens,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    body.completion.model = prepared.model.clone();
    if let Some(effort) = prepared.reasoning_effort.clone() {
        body.completion.reasoning_effort = Some(effort);
    }
    let mut hold = prepared.hold;
    if proxy_provider::is_proxy_model(&body.completion.model) {
        let model = body.completion.model.clone();
        let target = match load_proxy(state, &model).await {
            Ok(target) => target,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
        return forward_proxy_completion(ProxyForward {
            state,
            auth,
            body,
            target,
            request_id,
            user_id,
            hold,
            #[cfg(feature = "capture")]
            tap,
        })
        .await;
    }

    let mut options = chat_options_from_request(&body.completion, &request_id);
    apply_served_reasoning(
        &mut options,
        prepared.reasoning_effort.as_deref(),
        prepared.max_reasoning_effort.as_deref(),
        auth,
    );
    let tool_specs = tool_specs_from_request(&body.completion);
    let tool_refs = tool_specs.as_deref();
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(request) = serde_json::to_value(&body.completion)
    {
        tap.set_request(&request);
    }

    let (bytes, model_ref) = match proxy_chat_post_bytes(
        http,
        credentials.as_ref(),
        &body.completion.messages,
        tool_refs,
        &options,
        &request_id,
    )
    .await
    {
        Ok(pair) => pair,
        Err(error) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(error.to_string());
            return Err(chat_error_to_gateway(error));
        }
    };

    #[cfg(feature = "capture")]
    if tap.is_active() {
        tap.set_model_resolved(model_ref.raw.clone());
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            tap.set_response(&val);
        }
    }

    if let Some(extracted) = usage_from_chat_response_bytes(&bytes) {
        let mut proto_usage = extracted.usage;
        let cost = resolve_proxy_cost(
            http,
            credentials,
            model_ref.provider,
            model_ref.raw.as_str(),
            &mut proto_usage,
            extracted.generation_id.as_deref(),
        )
        .await;
        if let Err(error) = record_usage_async(
            db,
            auth.key_id.as_deref(),
            &user_id,
            &model_ref.raw,
            &proto_usage,
            cost,
            &request_id,
        )
        .await
        {
            hold.release().await;
            return Err(error);
        }
        hold.disarm();
        #[cfg(feature = "capture")]
        tap.finish(Some(&proto_usage), Some(cost));
    } else {
        hold.release().await;
        #[cfg(feature = "capture")]
        tap.finish(None, None);
    }

    Ok((bytes, request_id))
}

/// Streaming completion proxy — forwards SSE bytes and logs usage after the stream ends.
pub async fn proxy_completion_stream(
    state: &GatewayState,
    auth: AuthContext,
    body: GatewayCompletionBody,
) -> GatewayResult<
    impl futures_util::Stream<Item = Result<bytes::Bytes, std::io::Error>> + Send + 'static,
> {
    let http = state.http.as_ref();
    let credentials = &state.credentials;
    let db = state.db.clone();
    #[cfg(feature = "capture")]
    let capture = state.capture_sink();
    let request_id = Uuid::new_v4().to_string();
    let user_id = crate::gateway::auth::resolve_user_id(&auth, body.user.as_deref())?;
    let mut body = body;
    let requested = body.completion.model.clone();
    #[cfg(feature = "capture")]
    let max_response_bytes = capture_max_bytes(&capture);
    #[cfg(feature = "capture")]
    let mut tap = CaptureTap::begin(CaptureTapContext {
        sink: capture,
        request_id: request_id.clone(),
        user_id: user_id.clone(),
        key_id: auth.key_id.clone(),
        api: CaptureApi::ChatCompletions,
        model_requested: requested.clone(),
        stream: true,
        max_response_bytes,
    });
    let prepared = match prepare_model_call(
        &db,
        &auth,
        &user_id,
        &requested,
        &request_id,
        message_prompt_chars(&body.completion.messages),
        body.completion.max_completion_tokens,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    body.completion.model = prepared.model.clone();
    if let Some(effort) = prepared.reasoning_effort.clone() {
        body.completion.reasoning_effort = Some(effort);
    }
    let model = prepared.model.clone();
    let hold = prepared.hold;
    if proxy_provider::is_proxy_model(&model) {
        let target = match load_proxy(state, &model).await {
            Ok(target) => target,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
        return forward_proxy_completion_stream(ProxyForward {
            state,
            auth: &auth,
            body,
            target,
            request_id,
            user_id,
            hold,
            #[cfg(feature = "capture")]
            tap,
        })
        .await;
    }

    let mut options = chat_options_from_request(&body.completion, &request_id);
    apply_served_reasoning(
        &mut options,
        prepared.reasoning_effort.as_deref(),
        prepared.max_reasoning_effort.as_deref(),
        &auth,
    );
    let tool_specs = tool_specs_from_request(&body.completion);
    let tool_refs = tool_specs.as_deref();
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(request) = serde_json::to_value(&body.completion)
    {
        tap.set_request(&request);
    }

    let (byte_stream, model_ref) = match proxy_chat_stream(
        http,
        credentials.as_ref(),
        &body.completion.messages,
        tool_refs,
        &options,
        &request_id,
    )
    .await
    {
        Ok(value) => value,
        Err(error) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(error.to_string());
            return Err(chat_error_to_gateway(error));
        }
    };

    let is_anthropic = model_ref.provider == ProviderId::Anthropic;
    let key_id = auth.key_id.clone();
    let model_raw = model_ref.raw.clone();
    let provider = model_ref.provider;
    let http = http.clone();
    let credentials = Arc::clone(credentials);
    let (tx, rx) = mpsc::channel(GATEWAY_STREAM_BUFFER);

    tokio::spawn(async move {
        let mut tx = Some(tx);
        let mut hold = hold;
        let mut stream = byte_stream;
        let mut scanner = SseUsageFastScanner::default();
        let mut round_usage: Option<proto::Usage> = None;
        let mut generation_id: Option<String> = None;
        #[cfg(feature = "capture")]
        let capture_active = tap.is_active();
        #[cfg(not(feature = "capture"))]
        let capture_active = false;
        let fast_skip = !capture_active && !is_anthropic;
        #[cfg(feature = "capture")]
        tap.set_model_resolved(model_raw.clone());

        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    scanner.push_chunk(&bytes, fast_skip, |event| {
                        let data = event.data.trim();
                        #[cfg(feature = "capture")]
                        tap.push_sse(data);
                        if data == "[DONE]" {
                            return Ok::<_, std::convert::Infallible>(
                                std::ops::ControlFlow::Continue(()),
                            );
                        }
                        if is_anthropic {
                            let _ = crate::providers::anthropic_stream::AnthropicStreamAccumulator::apply_usage_from_sse_data(
                                &mut round_usage,
                                data,
                            );
                        } else if let Some(extracted) = extract_openai_chat_usage(data) {
                            if extracted.generation_id.is_some() {
                                generation_id = extracted.generation_id;
                            }
                            round_usage = Some(extracted.usage);
                        }
                        Ok(std::ops::ControlFlow::Continue(()))
                    });
                    if tx
                        .as_ref()
                        .expect("sender active")
                        .send(Ok(bytes))
                        .await
                        .is_err()
                    {
                        hold.release().await;
                        #[cfg(feature = "capture")]
                        tap.finish(None, None);
                        return;
                    }
                }
                Err(e) => {
                    hold.release().await;
                    #[cfg(feature = "capture")]
                    tap.finish_err(e.to_string());
                    if let Some(sender) = tx.take() {
                        let _ = sender.send(Err(std::io::Error::other(e.to_string()))).await;
                    }
                    return;
                }
            }
        }

        if let Some(mut usage) = round_usage {
            if provider.exposes_generation_cost()
                && generation_id.as_deref().is_some_and(|id| !id.is_empty())
            {
                tx.take();
            }
            let cost = resolve_proxy_cost(
                &http,
                credentials.as_ref(),
                provider,
                model_raw.as_str(),
                &mut usage,
                generation_id.as_deref(),
            )
            .await;
            let recorded = record_usage_async(
                &db,
                key_id.as_deref(),
                &user_id,
                &model_raw,
                &usage,
                cost,
                &request_id,
            )
            .await
            .is_ok();
            if recorded {
                hold.disarm();
            } else {
                hold.release().await;
            }
            tx.take();
            #[cfg(feature = "capture")]
            tap.finish(Some(&usage), Some(cost));
        } else {
            hold.release().await;
            tx.take();
            #[cfg(feature = "capture")]
            tap.finish(None, None);
        }
    });

    Ok(ReceiverStream::new(rx))
}

async fn load_proxy(state: &GatewayState, model: &str) -> GatewayResult<ProxyTarget> {
    proxy_provider::load_proxy_target_cached(
        &state.proxy_cache,
        &state.db,
        state.config.master_key_exposed(),
        model,
    )
    .await
}

fn reject_proxy_embedding(target: &ProxyTarget) -> GatewayResult<()> {
    if target.embedding {
        Err(GatewayError::bad_request(
            "embedding model cannot be used for chat; use POST /v1/embeddings",
        ))
    } else {
        Ok(())
    }
}

fn proxy_recorded_cost(usage: &proto::Usage) -> f64 {
    usage.cost_usd.unwrap_or(0.0)
}

async fn post_proxy_json_bytes(
    state: &GatewayState,
    target: &ProxyTarget,
    path: &str,
    body: bytes::Bytes,
) -> GatewayResult<bytes::Bytes> {
    let url = proxy_provider::join_proxy_url(&target.base_url, path);
    let bearer = proxy_provider::authorization_value(target);
    let mut headers = Vec::new();
    if let Some(ref value) = bearer {
        headers.push(("Authorization", value.as_str()));
    }
    state
        .proxy_http
        .post_json_bytes_raw_with_headers(&url, body, &headers, None)
        .await
        .map_err(|error| GatewayError::upstream(error.to_string()))
}

async fn post_proxy_stream(
    state: &GatewayState,
    target: &ProxyTarget,
    path: &str,
    body: &Value,
) -> GatewayResult<
    impl futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + 'static,
> {
    let body_bytes = bytes::Bytes::from(
        serde_json::to_vec(body).map_err(|err| GatewayError::bad_request(err.to_string()))?,
    );
    post_proxy_stream_bytes(state, target, path, body_bytes).await
}

async fn post_proxy_stream_bytes(
    state: &GatewayState,
    target: &ProxyTarget,
    path: &str,
    body: bytes::Bytes,
) -> GatewayResult<
    impl futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + 'static,
> {
    let url = proxy_provider::join_proxy_url(&target.base_url, path);
    let bearer = proxy_provider::authorization_value(target);
    let mut headers = Vec::new();
    if let Some(ref value) = bearer {
        headers.push(("Authorization", value.as_str()));
    }
    state
        .proxy_http
        .post_json_bytes_stream_with_headers(&url, body, &headers, None)
        .await
        .map_err(|error| GatewayError::upstream(error.to_string()))
}

#[derive(Serialize)]
struct PatchedChatCompletionRef<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [ChatTool]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<&'a StopSequence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<&'a ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<&'a StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<Cow<'a, str>>,
    #[serde(flatten)]
    extra: &'a HashMap<String, Value>,
}

fn encode_patched_proxy_completion(
    completion: &ChatCompletionRequest,
    target: &ProxyTarget,
    auth: &AuthContext,
) -> GatewayResult<bytes::Bytes> {
    let patched = PatchedChatCompletionRef {
        model: &target.wire_model,
        messages: &completion.messages,
        tools: completion.tools.as_deref(),
        tool_choice: completion.tool_choice.as_ref(),
        parallel_tool_calls: completion.parallel_tool_calls,
        temperature: completion.temperature,
        top_p: completion.top_p,
        n: completion.n,
        max_completion_tokens: completion.max_completion_tokens,
        presence_penalty: completion.presence_penalty,
        frequency_penalty: completion.frequency_penalty,
        stop: completion.stop.as_ref(),
        response_format: completion.response_format.as_ref(),
        logprobs: completion.logprobs,
        top_logprobs: completion.top_logprobs,
        seed: completion.seed,
        store: completion.store,
        service_tier: completion.service_tier.as_deref(),
        stream: completion.stream,
        stream_options: completion.stream_options.as_ref(),
        reasoning_effort: proxy_provider::resolved_chat_reasoning_effort(
            completion.reasoning_effort.as_deref(),
            auth,
        ),
        extra: &completion.extra,
    };
    serde_json::to_vec(&patched)
        .map(bytes::Bytes::from)
        .map_err(|err| GatewayError::bad_request(err.to_string()))
}

struct ProxyForward<'a, B> {
    state: &'a GatewayState,
    auth: &'a AuthContext,
    body: B,
    target: ProxyTarget,
    request_id: String,
    user_id: String,
    hold: BudgetGuard,
    #[cfg(feature = "capture")]
    tap: CaptureTap,
}

async fn forward_proxy_response(
    fwd: ProxyForward<'_, GatewayResponsesBody>,
) -> GatewayResult<(bytes::Bytes, String)> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        mut hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let mut upstream = responses_body_value(body);
    proxy_provider::prepare_responses_body(&mut upstream, &target, auth);
    #[cfg(feature = "capture")]
    tap.set_request(&upstream);
    let upstream_bytes = bytes::Bytes::from(
        serde_json::to_vec(&upstream).map_err(|err| GatewayError::bad_request(err.to_string()))?,
    );
    let bytes = match post_proxy_json_bytes(state, &target, "/v1/responses", upstream_bytes).await {
        Ok(bytes) => bytes,
        Err(err) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    #[cfg(feature = "capture")]
    if tap.is_active() {
        tap.set_model_resolved(target.raw.clone());
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            tap.set_response(&val);
        }
    }
    if let Some((proto_usage, _)) = usage_from_responses_bytes(&bytes) {
        let cost = proxy_recorded_cost(&proto_usage);
        if let Err(error) = record_usage_async(
            &state.db,
            auth.key_id.as_deref(),
            &user_id,
            &target.raw,
            &proto_usage,
            cost,
            &request_id,
        )
        .await
        {
            hold.release().await;
            return Err(error);
        }
        hold.disarm();
        #[cfg(feature = "capture")]
        tap.finish(Some(&proto_usage), Some(cost));
    } else {
        hold.release().await;
        #[cfg(feature = "capture")]
        tap.finish(None, None);
    }
    Ok((bytes, request_id))
}

async fn forward_proxy_completion(
    fwd: ProxyForward<'_, GatewayCompletionBody>,
) -> GatewayResult<(bytes::Bytes, String)> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        mut hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let upstream_bytes = encode_patched_proxy_completion(&body.completion, &target, auth)?;
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(val) = serde_json::from_slice::<Value>(&upstream_bytes)
    {
        tap.set_request(&val);
    }
    let bytes =
        match post_proxy_json_bytes(state, &target, "/v1/chat/completions", upstream_bytes).await {
            Ok(bytes) => bytes,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
    #[cfg(feature = "capture")]
    if tap.is_active() {
        tap.set_model_resolved(target.raw.clone());
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            tap.set_response(&val);
        }
    }
    if let Some(extracted) = usage_from_chat_response_bytes(&bytes) {
        let cost = proxy_recorded_cost(&extracted.usage);
        if let Err(error) = record_usage_async(
            &state.db,
            auth.key_id.as_deref(),
            &user_id,
            &target.raw,
            &extracted.usage,
            cost,
            &request_id,
        )
        .await
        {
            hold.release().await;
            return Err(error);
        }
        hold.disarm();
        #[cfg(feature = "capture")]
        tap.finish(Some(&extracted.usage), Some(cost));
    } else {
        hold.release().await;
        #[cfg(feature = "capture")]
        tap.finish(None, None);
    }
    Ok((bytes, request_id))
}

async fn forward_proxy_response_stream(
    fwd: ProxyForward<'_, GatewayResponsesBody>,
) -> GatewayResult<ReceiverStream<Result<bytes::Bytes, std::io::Error>>> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let mut upstream = responses_body_value(body);
    proxy_provider::prepare_responses_body(&mut upstream, &target, auth);
    #[cfg(feature = "capture")]
    tap.set_request(&upstream);
    let byte_stream = match post_proxy_stream(state, &target, "/v1/responses", &upstream).await {
        Ok(stream) => stream,
        Err(err) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    Ok(spawn_proxy_sse(ProxySseSpawn {
        db: state.db.clone(),
        byte_stream,
        key_id: auth.key_id.clone(),
        user_id,
        model_raw: target.raw,
        request_id,
        responses: true,
        hold,
        #[cfg(feature = "capture")]
        tap,
    }))
}

async fn forward_proxy_completion_stream(
    fwd: ProxyForward<'_, GatewayCompletionBody>,
) -> GatewayResult<ReceiverStream<Result<bytes::Bytes, std::io::Error>>> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let upstream_bytes = encode_patched_proxy_completion(&body.completion, &target, auth)?;
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(val) = serde_json::from_slice::<Value>(&upstream_bytes)
    {
        tap.set_request(&val);
    }
    let byte_stream =
        match post_proxy_stream_bytes(state, &target, "/v1/chat/completions", upstream_bytes).await
        {
            Ok(stream) => stream,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
    Ok(spawn_proxy_sse(ProxySseSpawn {
        db: state.db.clone(),
        byte_stream,
        key_id: auth.key_id.clone(),
        user_id,
        model_raw: target.raw,
        request_id,
        responses: false,
        hold,
        #[cfg(feature = "capture")]
        tap,
    }))
}

struct ProxySseSpawn<S> {
    db: Database,
    byte_stream: S,
    key_id: Option<String>,
    user_id: String,
    model_raw: String,
    request_id: String,
    responses: bool,
    hold: BudgetGuard,
    #[cfg(feature = "capture")]
    tap: CaptureTap,
}

fn spawn_proxy_sse<S>(
    spawn: ProxySseSpawn<S>,
) -> ReceiverStream<Result<bytes::Bytes, std::io::Error>>
where
    S: futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + 'static,
{
    let ProxySseSpawn {
        db,
        byte_stream,
        key_id,
        user_id,
        model_raw,
        request_id,
        responses,
        hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = spawn;
    let (tx, rx) = mpsc::channel(GATEWAY_STREAM_BUFFER);
    tokio::spawn(async move {
        let mut hold = hold;
        let mut stream = std::pin::pin!(byte_stream);
        let mut scanner = SseUsageFastScanner::default();
        let mut round_usage: Option<proto::Usage> = None;
        #[cfg(feature = "capture")]
        let capture_active = tap.is_active();
        #[cfg(not(feature = "capture"))]
        let capture_active = false;
        let fast_skip = !capture_active;
        #[cfg(feature = "capture")]
        tap.set_model_resolved(model_raw.clone());
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    scanner.push_chunk(&bytes, fast_skip, |event| {
                        let data = event.data.trim();
                        #[cfg(feature = "capture")]
                        tap.push_sse(data);
                        if data.is_empty() || data == "[DONE]" {
                            return Ok::<_, std::convert::Infallible>(
                                std::ops::ControlFlow::Continue(()),
                            );
                        }
                        let extracted = if responses {
                            extract_openai_responses_usage(data)
                        } else {
                            extract_openai_chat_usage(data)
                        };
                        if let Some(extracted) = extracted {
                            round_usage = Some(extracted.usage);
                        }
                        Ok(std::ops::ControlFlow::Continue(()))
                    });
                    if tx.send(Ok(bytes)).await.is_err() {
                        hold.release().await;
                        #[cfg(feature = "capture")]
                        tap.finish(None, None);
                        return;
                    }
                }
                Err(err) => {
                    hold.release().await;
                    #[cfg(feature = "capture")]
                    tap.finish_err(err.to_string());
                    let _ = tx.send(Err(std::io::Error::other(err.to_string()))).await;
                    return;
                }
            }
        }
        if let Some(usage) = round_usage {
            let cost = proxy_recorded_cost(&usage);
            let recorded = record_usage_async(
                &db,
                key_id.as_deref(),
                &user_id,
                &model_raw,
                &usage,
                cost,
                &request_id,
            )
            .await
            .is_ok();
            if recorded {
                hold.disarm();
            } else {
                hold.release().await;
            }
            drop(tx);
            #[cfg(feature = "capture")]
            tap.finish(Some(&usage), Some(cost));
        } else {
            hold.release().await;
            drop(tx);
            #[cfg(feature = "capture")]
            tap.finish(None, None);
        }
    });
    ReceiverStream::new(rx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::ChatMessage;

    #[test]
    fn maps_chat_options() {
        let req = ChatCompletionRequest::new(
            "openai:gpt-4o-mini".into(),
            vec![ChatMessage::text("user", "hi")],
            None,
        );
        let opts = chat_options_from_request(&req, "req-1");
        assert_eq!(opts.model, "openai:gpt-4o-mini");
        assert_eq!(opts.request_id.as_deref(), Some("req-1"));
    }

    fn auth_with_models(models: &[&str]) -> AuthContext {
        AuthContext {
            key_id: Some("k1".into()),
            user_id: "user-1".into(),
            is_master: false,
            allowed_models: Some(models.iter().map(|model| (*model).to_string()).collect()),
            max_reasoning_effort: Some("high".into()),
        }
    }

    #[test]
    fn route_reasoning_replaces_the_client_value_and_the_profile_cap_clamps_it() {
        let mut options = ChatOptions {
            model: "openai:gpt-4o".into(),
            reasoning_effort: Some("max".into()),
            ..ChatOptions::default()
        };
        apply_served_reasoning(
            &mut options,
            Some("xhigh"),
            Some("medium"),
            &auth_with_models(&["anthropic:*"]),
        );
        assert_eq!(options.reasoning_effort.as_deref(), Some("medium"));
    }

    #[test]
    fn preflight_allows_a_routed_model_outside_the_key_allowlist() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path().join("route.db")).unwrap();
        db.create_user("user-1", None, None).unwrap();
        let auth = auth_with_models(&["anthropic:*"]);
        let denied = preflight(&db, &auth, "user-1", "openai:gpt-4o", "req-a", 0.0, false);
        assert!(denied.unwrap_err().to_string().contains("not allowed"));
        preflight(&db, &auth, "user-1", "openai:gpt-4o", "req-b", 0.0, true).unwrap();
    }

    #[tokio::test]
    async fn preflight_async_rejects_disallowed_model_and_missing_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path().join("async_route.db")).unwrap();
        let auth = auth_with_models(&["anthropic:*"]);
        let bad_prefix = preflight_async(&db, &auth, "missing", "gpt-4o", "req-1", 0.0, false)
            .await
            .err()
            .expect("missing provider prefix should fail");
        assert!(bad_prefix.to_string().contains("provider:model"));
        let denied = preflight_async(&db, &auth, "missing", "openai:gpt-4o", "req-2", 0.0, false)
            .await
            .err()
            .expect("disallowed model should fail");
        assert!(denied.to_string().contains("not allowed"));
    }

    #[test]
    fn fast_usage_scanner_handles_split_usage_and_delimiters() {
        let mut scanner = SseUsageFastScanner::default();
        let mut usage = None;
        let chunks: &[&[u8]] = &[
            b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n",
            b"\ndata: {\"id\":\"c2\",\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n",
            b"data: {\"id\":\"c3\",\"choices\":[],\"us",
            b"age\":{\"prompt_tokens\":11,\"completion_tokens\":5,\"total_tokens\":16}}\n\n",
            b"data: [DONE]\n\n",
        ];
        for chunk in chunks {
            scanner.push_chunk(chunk, true, |event| {
                let data = event.data.trim();
                if let Some(extracted) = extract_openai_chat_usage(data) {
                    usage = Some(extracted.usage);
                }
                Ok::<_, std::convert::Infallible>(std::ops::ControlFlow::Continue(()))
            });
        }
        let u = usage.expect("usage extracted across split");
        assert_eq!(u.prompt_tokens, 11);
        assert_eq!(u.completion_tokens, 5);
    }

    #[test]
    fn patched_proxy_completion_bytes_matches_prepare_chat_body() {
        let mut req = ChatCompletionRequest::new(
            "homelab:llama3".into(),
            vec![ChatMessage::text("user", "hi")],
            None,
        );
        req.reasoning_effort = Some("xhigh".into());
        req.extra.insert("top_k".into(), json!(40));
        let target = ProxyTarget {
            raw: "homelab:llama3".into(),
            wire_model: "llama3".into(),
            embedding: false,
            base_url: "http://127.0.0.1:8080".into(),
            api_key: None,
        };
        let auth = auth_with_models(&["homelab:*"]);
        let direct = encode_patched_proxy_completion(&req, &target, &auth).unwrap();
        let direct_val: Value = serde_json::from_slice(&direct).unwrap();

        let mut dom = serde_json::to_value(&req).unwrap();
        proxy_provider::prepare_chat_body(&mut dom, &target, &auth);
        assert_eq!(direct_val, dom);
    }
}
