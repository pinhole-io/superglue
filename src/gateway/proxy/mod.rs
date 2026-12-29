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

mod chat_preflight;
mod completion;
mod proxy_forward;
mod response;
mod response_proxy;
mod spawn;
mod types;

pub use chat_preflight::chat_options_from_request;
#[cfg(test)]
pub use chat_preflight::preflight;
use chat_preflight::{
    preflight_with_held, reserve_budget_for_preflight, usage_from_compat, validate_model_access,
};
pub use completion::{proxy_completion, proxy_completion_stream};
#[cfg(test)]
use proxy_forward::encode_patched_proxy_completion;
pub(crate) use response::serialized_json_len;
use response::{apply_reasoning_cap, hold_estimate, usage_from_responses_json};
pub use response_proxy::{proxy_response, proxy_response_stream};
pub use types::{GatewayCompletionBody, GatewayResponsesBody};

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

#[cfg(test)]
mod tests;
