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

// ---------------------------------------------------------------------------
// Proto → openai type conversion helpers
// ---------------------------------------------------------------------------

fn chat_message_from_proto(p: proto::ChatMessage) -> ChatMessage {
    use crate::openai::MessageContent;
    let tool_calls = if p.tool_calls.is_empty() {
        None
    } else {
        Some(
            p.tool_calls
                .into_iter()
                .map(|tc| ToolCall {
                    id: tc.id,
                    kind: tc.kind,
                    function: FunctionCall {
                        name: tc
                            .function
                            .as_ref()
                            .map(|f| f.name.clone())
                            .unwrap_or_default(),
                        arguments: tc
                            .function
                            .as_ref()
                            .map(|f| f.arguments.clone())
                            .unwrap_or_else(|| "{}".to_string()),
                    },
                })
                .collect(),
        )
    };
    ChatMessage {
        role: p.role,
        content: p.content.map(MessageContent::Text),
        tool_calls,
        tool_call_id: p.tool_call_id,
        name: p.name,
        refusal: p.refusal,
        provider_blocks: p
            .provider_blocks_json
            .as_ref()
            .and_then(|s| serde_json::from_str(s).ok()),
    }
}

fn last_user_message(messages: &[proto::ChatMessage]) -> Option<String> {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.clone())
}

// ---------------------------------------------------------------------------
// Server entry point
// ---------------------------------------------------------------------------

/// Errors from starting or serving the gRPC server.
#[derive(Debug, thiserror::Error)]
pub enum GrpcServeError {
    #[error("invalid gRPC listen address: {0}")]
    InvalidAddress(String),
    #[error(
        "refusing non-loopback gRPC bind without authentication (configure bearer token or mTLS client CA)"
    )]
    NonLoopbackWithoutAuth,
    #[error("invalid gRPC TLS configuration: {0}")]
    InvalidTlsConfig(String),
    #[error(transparent)]
    Transport(#[from] tonic::transport::Error),
}

/// Authentication and mTLS settings for the gRPC server.
#[derive(Clone, Default)]
pub struct GrpcAuthConfig {
    /// Expected bearer token checked against `authorization: Bearer <token>`.
    pub bearer_token: Option<SecretString>,
    /// Optional PEM-encoded client CA bundle for mTLS verification.
    pub client_ca_pem: Option<Vec<u8>>,
}

impl GrpcAuthConfig {
    #[must_use]
    pub fn has_auth(&self) -> bool {
        self.bearer_token
            .as_ref()
            .is_some_and(|t| !t.expose_secret().is_empty())
            || self
                .client_ca_pem
                .as_ref()
                .is_some_and(|pem| !pem.is_empty())
    }
}

/// Refuse binding a gRPC listener to a non-loopback address without auth.
pub fn ensure_grpc_bind_policy(addr: SocketAddr, has_auth: bool) -> Result<(), GrpcServeError> {
    if !addr.ip().is_loopback() && !has_auth {
        return Err(GrpcServeError::NonLoopbackWithoutAuth);
    }
    Ok(())
}

#[derive(Clone)]
struct BearerAuthInterceptor {
    expected_hash: Option<[u8; 32]>,
}

impl BearerAuthInterceptor {
    fn new(token: Option<&SecretString>) -> Result<Self, GrpcServeError> {
        let expected_hash = match token {
            Some(secret) => {
                let raw = secret.expose_secret();
                if raw.is_empty() {
                    return Err(GrpcServeError::InvalidTlsConfig(
                        "gRPC bearer token must not be empty".to_string(),
                    ));
                }
                let digest = Sha256::digest(raw.as_bytes());
                Some(digest.into())
            }
            None => None,
        };
        Ok(Self { expected_hash })
    }
}

impl Interceptor for BearerAuthInterceptor {
    fn call(&mut self, request: Request<()>) -> Result<Request<()>, Status> {
        let Some(expected) = &self.expected_hash else {
            return Ok(request);
        };
        let header = request
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| Status::unauthenticated("missing bearer token"))?;
        let trimmed = header.trim();
        let token = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
            .map(str::trim)
            .ok_or_else(|| Status::unauthenticated("invalid authorization header"))?;
        let presented: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        if !bool::from(presented.ct_eq(expected)) {
            return Err(Status::unauthenticated("invalid bearer token"));
        }
        Ok(request)
    }
}

/// Start the tonic gRPC server on a loopback `addr`.
///
/// # Errors
///
/// Returns [`GrpcServeError`] if `addr` is invalid, non-loopback without auth,
/// or fails to bind/run.
pub async fn serve(
    addr: &str,
    http: Arc<HttpClient>,
    tools: Arc<ToolRegistry>,
    hooks: Arc<HookRegistry>,
    guardrails: Arc<GuardrailRegistry>,
) -> Result<(), GrpcServeError> {
    serve_with_auth(
        addr,
        GrpcAuthConfig::default(),
        http,
        tools,
        hooks,
        guardrails,
    )
    .await
}

/// Start the tonic gRPC server on `addr` with bearer authentication.
pub async fn serve_with_auth(
    addr: &str,
    auth: GrpcAuthConfig,
    http: Arc<HttpClient>,
    tools: Arc<ToolRegistry>,
    hooks: Arc<HookRegistry>,
    guardrails: Arc<GuardrailRegistry>,
) -> Result<(), GrpcServeError> {
    if auth.client_ca_pem.is_some() {
        return Err(GrpcServeError::InvalidTlsConfig(
            "mTLS client CA requires server TLS".to_string(),
        ));
    }
    let addr: SocketAddr = addr
        .parse()
        .map_err(|e| GrpcServeError::InvalidAddress(format!("{addr}: {e}")))?;
    ensure_grpc_bind_policy(addr, auth.has_auth())?;
    let interceptor = BearerAuthInterceptor::new(auth.bearer_token.as_ref())?;
    let svc = SuperglueGrpcService::new(http, tools, hooks, guardrails);

    tracing::info!(%addr, "superglue gRPC server starting");

    tonic::transport::Server::builder()
        .add_service(SuperglueServiceServer::with_interceptor(svc, interceptor))
        .serve(addr)
        .await?;
    Ok(())
}

/// Start the tonic gRPC server on a loopback `addr` with server-side TLS (`aws-lc-rs`).
pub async fn serve_tls(
    addr: &str,
    cert_pem: &[u8],
    key_pem: &[u8],
    http: Arc<HttpClient>,
    tools: Arc<ToolRegistry>,
    hooks: Arc<HookRegistry>,
    guardrails: Arc<GuardrailRegistry>,
) -> Result<(), GrpcServeError> {
    serve_tls_with_auth(
        GrpcTlsListen {
            addr,
            cert_pem,
            key_pem,
            auth: GrpcAuthConfig::default(),
        },
        http,
        tools,
        hooks,
        guardrails,
    )
    .await
}

/// Bind address, certificate material, and auth for [`serve_tls_with_auth`].
pub struct GrpcTlsListen<'a> {
    /// Socket address string such as `127.0.0.1:50051`.
    pub addr: &'a str,
    /// PEM-encoded server certificate chain.
    pub cert_pem: &'a [u8],
    /// PEM-encoded server private key.
    pub key_pem: &'a [u8],
    /// Optional bearer token and client CA for mTLS.
    pub auth: GrpcAuthConfig,
}

/// Start the tonic gRPC server on `addr` with server-side TLS (`aws-lc-rs`),
/// optional bearer token enforcement, and optional mTLS client CA verification.
pub async fn serve_tls_with_auth(
    listen: GrpcTlsListen<'_>,
    http: Arc<HttpClient>,
    tools: Arc<ToolRegistry>,
    hooks: Arc<HookRegistry>,
    guardrails: Arc<GuardrailRegistry>,
) -> Result<(), GrpcServeError> {
    let GrpcTlsListen {
        addr,
        cert_pem,
        key_pem,
        auth,
    } = listen;
    let addr: SocketAddr = addr
        .parse()
        .map_err(|e| GrpcServeError::InvalidAddress(format!("{addr}: {e}")))?;
    ensure_grpc_bind_policy(addr, auth.has_auth())?;
    if cert_pem.is_empty() || key_pem.is_empty() {
        return Err(GrpcServeError::InvalidTlsConfig(
            "TLS certificate and private key must not be empty".to_string(),
        ));
    }
    let interceptor = BearerAuthInterceptor::new(auth.bearer_token.as_ref())?;
    let svc = SuperglueGrpcService::new(http, tools, hooks, guardrails);
    let identity = tonic::transport::Identity::from_pem(cert_pem, key_pem);
    let mut tls = tonic::transport::ServerTlsConfig::new().identity(identity);
    if let Some(ca_pem) = auth.client_ca_pem {
        if ca_pem.is_empty() {
            return Err(GrpcServeError::InvalidTlsConfig(
                "client CA PEM must not be empty".to_string(),
            ));
        }
        tls = tls.client_ca_root(tonic::transport::Certificate::from_pem(ca_pem));
    }

    tracing::info!(%addr, "superglue gRPC TLS server starting");

    tonic::transport::Server::builder()
        .tls_config(tls)?
        .add_service(SuperglueServiceServer::with_interceptor(svc, interceptor))
        .serve(addr)
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::fixture::{Fixture as _, FixtureError as _};

    #[test]
    fn non_loopback_bind_requires_auth() {
        let public_addr: SocketAddr = "0.0.0.0:50051".parse().or_fail_with("valid addr");
        let loopback_addr: SocketAddr = "127.0.0.1:50051".parse().or_fail_with("valid addr");

        assert!(matches!(
            ensure_grpc_bind_policy(public_addr, false),
            Err(GrpcServeError::NonLoopbackWithoutAuth)
        ));
        assert!(ensure_grpc_bind_policy(public_addr, true).is_ok());
        assert!(ensure_grpc_bind_policy(loopback_addr, false).is_ok());
    }

    #[test]
    fn bearer_interceptor_validates_token_in_constant_time() {
        let secret = SecretString::from("grpc-secret-token");
        let mut interceptor = BearerAuthInterceptor::new(Some(&secret)).or_fail_with("interceptor");

        let mut ok_req = Request::new(());
        ok_req.metadata_mut().insert(
            "authorization",
            "Bearer grpc-secret-token".parse().or_fail_with("header"),
        );
        assert!(interceptor.call(ok_req).is_ok());

        let mut bad_req = Request::new(());
        bad_req.metadata_mut().insert(
            "authorization",
            "Bearer wrong".parse().or_fail_with("header"),
        );
        let err = interceptor.call(bad_req).err_or_fail_with("wrong token");
        assert_eq!(err.code(), tonic::Code::Unauthenticated);

        let missing_req = Request::new(());
        let err = interceptor
            .call(missing_req)
            .err_or_fail_with("missing token");
        assert_eq!(err.code(), tonic::Code::Unauthenticated);
    }

    #[test]
    fn auth_config_counts_bearer_or_client_ca() {
        assert!(!GrpcAuthConfig::default().has_auth());
        assert!(
            GrpcAuthConfig {
                bearer_token: Some(SecretString::from("tok")),
                client_ca_pem: None,
            }
            .has_auth()
        );
        assert!(
            GrpcAuthConfig {
                bearer_token: None,
                client_ca_pem: Some(b"---PEM---".to_vec()),
            }
            .has_auth()
        );
    }
}
