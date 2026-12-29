use super::*;

// ---------------------------------------------------------------------------
// Proto → openai type conversion helpers
// ---------------------------------------------------------------------------

pub(super) fn chat_message_from_proto(p: proto::ChatMessage) -> ChatMessage {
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

pub(super) fn last_user_message(messages: &[proto::ChatMessage]) -> Option<String> {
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
pub(super) struct BearerAuthInterceptor {
    pub(super) expected_hash: Option<[u8; 32]>,
}

impl BearerAuthInterceptor {
    pub(super) fn new(token: Option<&SecretString>) -> Result<Self, GrpcServeError> {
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
