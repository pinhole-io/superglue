//! gRPC service implementation for the superglue core.
//!
//! This module is compiled only when the `grpc` feature is enabled. It
//! implements the `SuperglueService` defined in `proto/superglue.proto` using
//! `tonic`.
//!
//! # Starting the server
//!
//! ```rust,no_run
//! # #[cfg(feature = "grpc")]
//! # async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
//! # Ok({
//! use std::sync::Arc;
//! use superglue::grpc::serve;
//! use superglue::guardrails::GuardrailRegistry;
//! use superglue::hooks::HookRegistry;
//! use superglue::http::{ClientConfig, HttpClient};
//! use superglue::tools::ToolRegistry;
//!
//! let http = Arc::new(HttpClient::new(ClientConfig::default())?);
//! let tools = Arc::new(ToolRegistry::new());
//! let hooks = Arc::new(HookRegistry::new());
//! let guardrails = Arc::new(GuardrailRegistry::new());
//!
//! serve("127.0.0.1:50051", http, tools, hooks, guardrails).await?;
//! # })
//! # }
//! ```

use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;

use secrecy::{ExposeSecret, SecretString};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::service::Interceptor;
use tonic::{Request, Response, Status};
use tracing::{error, info};

use crate::chat::{ChatOptions, StreamCallbacks, complete_with_tools, stream_complete};
use crate::guardrails::GuardrailRegistry;
use crate::hooks::HookRegistry;
use crate::http::HttpClient;
use crate::openai::{ChatMessage, FunctionCall, ToolCall};
use crate::proto;
use crate::proto::superglue_service_server::{SuperglueService, SuperglueServiceServer};
use crate::responses::{self, stream_complete_with_tools};
use crate::tools::ToolRegistry;

mod auth;

#[cfg(test)]
use auth::BearerAuthInterceptor;
pub use auth::{
    GrpcAuthConfig, GrpcServeError, GrpcTlsListen, ensure_grpc_bind_policy, serve, serve_tls,
    serve_tls_with_auth, serve_with_auth,
};
use auth::{chat_message_from_proto, last_user_message};

fn chat_message_to_proto(m: &ChatMessage) -> proto::ChatMessage {
    let tool_calls = m
        .tool_calls
        .as_ref()
        .map(|tcs| {
            tcs.iter()
                .map(|tc| proto::ToolCall {
                    id: tc.id.clone(),
                    kind: tc.kind.clone(),
                    function: Some(proto::FunctionCall {
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                    }),
                })
                .collect()
        })
        .unwrap_or_default();
    proto::ChatMessage {
        role: m.role.clone(),
        content: m
            .content
            .as_ref()
            .and_then(|c| c.as_text())
            .map(str::to_string),
        tool_calls,
        tool_call_id: m.tool_call_id.clone(),
        name: m.name.clone(),
        refusal: m.refusal.clone(),
        provider_blocks_json: m
            .provider_blocks
            .as_ref()
            .and_then(|blocks| serde_json::to_string(blocks).ok()),
    }
}

fn text_stream_chunk(delta: String) -> proto::StreamChunk {
    proto::StreamChunk {
        delta,
        usage: None,
        finish_reason: None,
        reasoning_delta: None,
    }
}

fn reasoning_stream_chunk(reasoning_delta: String) -> proto::StreamChunk {
    proto::StreamChunk {
        delta: String::new(),
        usage: None,
        finish_reason: None,
        reasoning_delta: Some(reasoning_delta),
    }
}

fn final_stream_chunk(
    usage: Option<proto::Usage>,
    finish_reason: Option<String>,
) -> proto::StreamChunk {
    proto::StreamChunk {
        delta: String::new(),
        usage,
        finish_reason,
        reasoning_delta: None,
    }
}

// ---------------------------------------------------------------------------
// Service struct
// ---------------------------------------------------------------------------

/// Holds the shared core resources for all RPC calls.
pub struct SuperglueGrpcService {
    http: Arc<HttpClient>,
    tools: Arc<ToolRegistry>,
    hooks: Arc<HookRegistry>,
    guardrails: Arc<GuardrailRegistry>,
}

impl SuperglueGrpcService {
    pub fn new(
        http: Arc<HttpClient>,
        tools: Arc<ToolRegistry>,
        hooks: Arc<HookRegistry>,
        guardrails: Arc<GuardrailRegistry>,
    ) -> Self {
        SuperglueGrpcService {
            http,
            tools,
            hooks,
            guardrails,
        }
    }
}

// ---------------------------------------------------------------------------
// Service implementation
// ---------------------------------------------------------------------------

#[tonic::async_trait]
impl SuperglueService for SuperglueGrpcService {
    /// Non-streaming completion with optional tool loop.
    async fn complete(
        &self,
        request: Request<proto::CompletionRequest>,
    ) -> Result<Response<proto::CompletionOutcome>, Status> {
        let req = request.into_inner();
        let opts = req.options.map(ChatOptions::from).unwrap_or_default();

        let request_id = opts.request_id.clone().unwrap_or_else(|| "-".to_string());
        info!(%request_id, rpc = "Complete", "gRPC completion request");

        let messages: Vec<ChatMessage> = req
            .messages
            .into_iter()
            .map(chat_message_from_proto)
            .collect();

        let outcome = complete_with_tools(
            &self.http,
            &self.tools,
            &self.hooks,
            &self.guardrails,
            messages,
            &opts,
        )
        .await
        .map_err(|e| {
            error!(error = %e, %request_id, rpc = "Complete", "complete_with_tools failed");
            Status::internal(e.to_string())
        })?;

        Ok(Response::new(proto::CompletionOutcome {
            content: outcome.content,
            rounds: outcome.rounds,
            usage: outcome.usage,
            finish_reason: outcome.finish_reason,
        }))
    }

    /// Server-streaming completion.
    type StreamStream =
        Pin<Box<dyn futures_util::Stream<Item = Result<proto::StreamChunk, Status>> + Send>>;

    /// Server-streaming Responses API.
    type StreamResponsesStream = Self::StreamStream;

    async fn stream(
        &self,
        request: Request<proto::CompletionRequest>,
    ) -> Result<Response<Self::StreamStream>, Status> {
        let req = request.into_inner();
        let opts = req.options.map(ChatOptions::from).unwrap_or_default();

        let request_id = opts.request_id.clone().unwrap_or_else(|| "-".to_string());
        info!(%request_id, rpc = "Stream", "gRPC streaming completion request");

        let messages: Vec<ChatMessage> = req
            .messages
            .into_iter()
            .map(chat_message_from_proto)
            .collect();

        let (tx, rx) = mpsc::channel::<Result<proto::StreamChunk, Status>>(64);

        let http = Arc::clone(&self.http);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);

        tokio::spawn(async move {
            let tx_delta = tx.clone();
            let on_delta = move |delta: String| {
                let _ = tx_delta.blocking_send(Ok(text_stream_chunk(delta)));
            };

            match stream_complete(&http, &hooks, &guardrails, messages, &opts, on_delta).await {
                Ok(outcome) => {
                    // Send a final chunk with usage and finish_reason.
                    let _ = tx
                        .send(Ok(final_stream_chunk(outcome.usage, outcome.finish_reason)))
                        .await;
                }
                Err(e) => {
                    error!(
                        error = %e,
                        %request_id,
                        rpc = "Stream",
                        "stream_complete failed"
                    );
                    let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                }
            }
        });

        let stream = ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn complete_responses(
        &self,
        request: Request<proto::ResponsesRequest>,
    ) -> Result<Response<proto::ResponsesOutcome>, Status> {
        let req = request.into_inner();
        let opts = req.options.map(ChatOptions::from).unwrap_or_default();
        let request_id = opts.request_id.clone().unwrap_or_else(|| "-".to_string());
        info!(%request_id, rpc = "CompleteResponses", "gRPC Responses completion request");
        let user_message = last_user_message(&req.messages).unwrap_or_default();

        let outcome = responses::complete_with_tools(
            &self.http,
            &self.tools,
            &self.hooks,
            &self.guardrails,
            user_message,
            &opts,
        )
        .await
        .map_err(|e| Status::internal(e.to_string()))?;

        Ok(Response::new(proto::ResponsesOutcome {
            response_id: outcome.id,
            content: outcome.content,
            rounds: outcome.rounds,
            usage: outcome.usage,
            request_id: outcome.request_id,
            model_used: outcome.model_used,
            raw_output_json: serde_json::to_string(&outcome.raw_output)
                .unwrap_or_else(|_| "[]".to_string()),
            messages: outcome.messages.iter().map(chat_message_to_proto).collect(),
        }))
    }

    async fn stream_responses(
        &self,
        request: Request<proto::ResponsesRequest>,
    ) -> Result<Response<Self::StreamStream>, Status> {
        let req = request.into_inner();
        let opts = req.options.map(ChatOptions::from).unwrap_or_default();
        let request_id = opts.request_id.clone().unwrap_or_else(|| "-".to_string());
        info!(%request_id, rpc = "StreamResponses", "gRPC Responses streaming request");
        let messages: Vec<ChatMessage> = req
            .messages
            .into_iter()
            .map(chat_message_from_proto)
            .collect();

        let (tx, rx) = mpsc::channel::<Result<proto::StreamChunk, Status>>(64);
        let http = Arc::clone(&self.http);
        let tools = Arc::clone(&self.tools);
        let hooks = Arc::clone(&self.hooks);
        let guardrails = Arc::clone(&self.guardrails);

        tokio::spawn(async move {
            let tx_delta = tx.clone();
            let on_delta = move |delta: String| {
                let _ = tx_delta.blocking_send(Ok(text_stream_chunk(delta)));
            };
            let tx_reason = tx.clone();
            let on_reasoning = move |delta: String| {
                let _ = tx_reason.blocking_send(Ok(reasoning_stream_chunk(delta)));
            };

            match stream_complete_with_tools(
                &http,
                &tools,
                &hooks,
                &guardrails,
                messages,
                &opts,
                StreamCallbacks::new(on_delta, on_reasoning),
            )
            .await
            {
                Ok(outcome) => {
                    let _ = tx
                        .send(Ok(final_stream_chunk(outcome.usage, outcome.finish_reason)))
                        .await;
                }
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                }
            }
        });

        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

#[cfg(test)]
mod tests;
