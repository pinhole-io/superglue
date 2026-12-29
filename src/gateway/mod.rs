//! LLM gateway server — OpenAI-compatible proxy with keys, budgets, and usage tracking.

mod auth;
mod budget;
#[cfg(feature = "capture")]
pub mod capture;
mod catalog_cache;
pub mod cli;
mod config;
mod db;
mod error;
mod model_access;
mod model_catalog;
mod proxy;
mod proxy_provider;
mod proxy_secret;
pub mod remote;
mod routes;

pub use routes::router;

pub use cli::{DbArgs, GatewayCommand, OutputFormat};
pub use config::{GatewayConfig, TlsConfig};
#[doc(hidden)]
pub use db::{
    CreateProfileParams, Database, ProfileRouteStep, RecordUsageParams, UpdateProfileParams,
};
pub use error::GatewayError;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc};
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;
use tracing::{debug, info, warn};

use crate::gateway::auth::{AuthCache, AuthFailureLimiter, hash_key};
use crate::gateway::catalog_cache::ModelCatalogCache;
use crate::gateway::proxy_provider::ProxyTargetCache;
use crate::http::{ClientConfig, HttpClient};
use crate::providers::ProviderCredentials;

#[cfg(feature = "capture")]
use crate::gateway::capture::{CaptureRuntime, spawn_capture_pipeline};

/// Shared state for all gateway HTTP handlers.
pub struct GatewayState {
    pub config: GatewayConfig,
    pub db: Database,
    pub http: Arc<HttpClient>,
    /// Upstream client for proxy providers. Redirects are disabled.
    pub proxy_http: Arc<HttpClient>,
    pub credentials: Arc<ProviderCredentials>,
    pub catalog: ModelCatalogCache,
    pub master_key_hash: [u8; 32],
    pub(crate) auth_cache: AuthCache,
    pub(crate) auth_failures: AuthFailureLimiter,
    pub(crate) proxy_cache: ProxyTargetCache,
    #[cfg(feature = "capture")]
    pub capture: Option<Arc<CaptureRuntime>>,
}

impl GatewayState {
    /// Capture sink for proxy paths, when capture is enabled.
    #[cfg(feature = "capture")]
    #[must_use]
    pub fn capture_sink(&self) -> Option<Arc<crate::gateway::capture::CaptureSink>> {
        self.capture.as_ref().map(|runtime| runtime.sink())
    }
    /// Build gateway state from configuration, opening the database and loading provider credentials.
    pub fn new(config: GatewayConfig) -> Result<Self, GatewayError> {
        Self::with_credentials(config, ProviderCredentials::from_env())
    }

    /// Build gateway state with explicit provider credentials (used in tests).
    pub fn with_credentials(
        config: GatewayConfig,
        credentials: ProviderCredentials,
    ) -> Result<Self, GatewayError> {
        let db = Database::open(&config.db_path)?;
        let http = Arc::new(
            HttpClient::new(ClientConfig::for_llm())
                .map_err(|e| GatewayError::Internal(e.to_string()))?,
        );
        let proxy_http = Arc::new(
            HttpClient::new_without_redirects(ClientConfig::for_llm())
                .map_err(|e| GatewayError::Internal(e.to_string()))?,
        );
        let master_key_hash = hash_key(config.master_key_exposed());
        Ok(Self {
            config,
            db,
            http,
            proxy_http,
            credentials: Arc::new(credentials),
            catalog: ModelCatalogCache::new(),
            master_key_hash,
            auth_cache: AuthCache::new(),
            auth_failures: AuthFailureLimiter::new(),
            proxy_cache: ProxyTargetCache::new(),
            #[cfg(feature = "capture")]
            capture: None,
        })
    }

    /// Start capture pipeline when configured (async init from [`serve`]).
    #[cfg(feature = "capture")]
    pub async fn init_capture(&mut self) -> Result<(), GatewayError> {
        if let Some(cfg) = self.config.capture.clone() {
            self.capture = Some(spawn_capture_pipeline(cfg).await?);
        }
        Ok(())
    }
}

/// Start the axum HTTP server on the configured listen address.
pub async fn serve(config: GatewayConfig) -> Result<(), GatewayError> {
    let state = GatewayState::new(config)?;
    #[cfg(feature = "capture")]
    let state = {
        let mut state = state;
        state.init_capture().await?;
        state
    };
    let state = Arc::new(state);
    spawn_catalog_refresh(state.clone());
    let addr: SocketAddr = state
        .config
        .listen_addr
        .parse()
        .map_err(|e| GatewayError::Internal(format!("invalid listen address: {e}")))?;
    let app = router(state.clone());

    info!(%addr, "superglue gateway server starting");

    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| GatewayError::Internal(format!("failed to bind: {e}")))?;

    if let Some(tls) = &state.config.tls {
        let server_config = build_tls_server_config(tls)?;
        let tls_listener = TlsListener::new(listener, TlsAcceptor::from(server_config));
        info!(%addr, "superglue gateway TLS server starting");
        axum::serve(
            tls_listener,
            app.into_make_service_with_connect_info::<PeerAddr>(),
        )
        .await
        .map_err(|e| GatewayError::Internal(format!("server error: {e}")))?;
    } else {
        if !addr.ip().is_loopback() {
            warn!(
                %addr,
                "gateway listening on non-loopback address without TLS; configure --tls-cert and --tls-key"
            );
        }
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<PeerAddr>(),
        )
        .await
        .map_err(|e| GatewayError::Internal(format!("server error: {e}")))?;
    }
    Ok(())
}

const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const TLS_ACCEPT_QUEUE: usize = 64;

struct TlsListener {
    local_addr: SocketAddr,
    rx: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
}

impl TlsListener {
    fn new(tcp: TcpListener, acceptor: TlsAcceptor) -> Self {
        let local_addr = tcp
            .local_addr()
            .unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], 0)));
        let (tx, rx) = mpsc::channel(TLS_ACCEPT_QUEUE);
        let handshake_permits = Arc::new(Semaphore::new(TLS_ACCEPT_QUEUE));
        tokio::spawn(async move {
            loop {
                match tcp.accept().await {
                    Ok((stream, peer_addr)) => {
                        let Ok(permit) = handshake_permits.clone().acquire_owned().await else {
                            break;
                        };
                        let acceptor = acceptor.clone();
                        let tx = tx.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            match tokio::time::timeout(
                                TLS_HANDSHAKE_TIMEOUT,
                                acceptor.accept(stream),
                            )
                            .await
                            {
                                Ok(Ok(tls_stream)) => {
                                    let _ = tx.send((tls_stream, peer_addr)).await;
                                }
                                Ok(Err(err)) => {
                                    debug!(%peer_addr, %err, "gateway TLS handshake failed");
                                }
                                Err(_) => {
                                    debug!(%peer_addr, "gateway TLS handshake timed out");
                                }
                            }
                        });
                    }
                    Err(err) => {
                        warn!(%err, "gateway TCP accept error");
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                }
            }
        });
        Self { local_addr, rx }
    }
}

impl axum::serve::Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.rx.recv().await {
            Some(conn) => conn,
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.local_addr)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PeerAddr(pub(crate) SocketAddr);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, TcpListener>>
    for PeerAddr
{
    fn connect_info(target: axum::serve::IncomingStream<'_, TcpListener>) -> Self {
        Self(*target.remote_addr())
    }
}

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, TlsListener>>
    for PeerAddr
{
    fn connect_info(target: axum::serve::IncomingStream<'_, TlsListener>) -> Self {
        Self(*target.remote_addr())
    }
}

pub(crate) fn build_tls_server_config(
    tls: &TlsConfig,
) -> Result<Arc<rustls::ServerConfig>, GatewayError> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(&tls.cert_path)
        .map_err(|e| {
            GatewayError::Internal(format!("open TLS cert {}: {e}", tls.cert_path.display()))
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| {
            GatewayError::Internal(format!("parse TLS cert {}: {e}", tls.cert_path.display()))
        })?;
    if certs.is_empty() {
        return Err(GatewayError::Internal(format!(
            "no certificates found in {}",
            tls.cert_path.display()
        )));
    }
    let key = PrivateKeyDer::from_pem_file(&tls.key_path).map_err(|e| {
        GatewayError::Internal(format!("load TLS key {}: {e}", tls.key_path.display()))
    })?;

    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| GatewayError::Internal(format!("TLS protocol config: {e}")))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| GatewayError::Internal(format!("TLS cert/key pair invalid: {e}")))?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

fn spawn_catalog_refresh(state: Arc<GatewayState>) {
    tokio::spawn(async move {
        loop {
            refresh_catalog(&state).await;
            tokio::time::sleep(catalog_cache::REFRESH_INTERVAL).await;
        }
    });
}

pub(crate) async fn refresh_catalog(state: &GatewayState) {
    state
        .catalog
        .refresh_all(&state.http, &state.credentials)
        .await;
    let db = state.db.clone();
    let master = state.config.master_key_exposed().to_string();
    match db
        .run_blocking(move |db| proxy_provider::enabled_list_targets(db, &master))
        .await
    {
        Ok(targets) => {
            state
                .catalog
                .refresh_proxies(&state.proxy_http, &targets)
                .await;
        }
        Err(err) => {
            tracing::warn!(error = %err, "failed to load proxy providers for catalog refresh")
        }
    }
}

/// Build test gateway state with a temporary database (integration tests).
pub fn test_state(master_key: &str, db_path: &std::path::Path) -> Arc<GatewayState> {
    let config = GatewayConfig::new("127.0.0.1:0", db_path.to_path_buf(), master_key);
    let state = GatewayState::new(config).unwrap_or_else(|err| panic!("test gateway state: {err}"));
    Arc::new(state)
}

/// Test state with OpenAI credentials pointed at a mock server.
pub fn test_state_with_openai(
    master_key: &str,
    db_path: &std::path::Path,
    base_url: &str,
    api_key: &str,
) -> Arc<GatewayState> {
    test_state_with_provider(
        master_key,
        db_path,
        crate::providers::ProviderId::OpenAi,
        base_url,
        api_key,
    )
}

/// Test state with one provider pointed at a mock server.
pub fn test_state_with_provider(
    master_key: &str,
    db_path: &std::path::Path,
    provider: crate::providers::ProviderId,
    base_url: &str,
    api_key: &str,
) -> Arc<GatewayState> {
    use crate::providers::ProviderCredentials;
    let config = GatewayConfig::new("127.0.0.1:0", db_path.to_path_buf(), master_key);
    let mut credentials = ProviderCredentials::new();
    credentials.insert_key(provider, api_key);
    credentials.insert_base_url(provider, base_url);
    let state = GatewayState::with_credentials(config, credentials)
        .unwrap_or_else(|err| panic!("test gateway state: {err}"));
    Arc::new(state)
}

#[cfg(feature = "capture")]
pub async fn test_state_with_openai_and_capture(
    master_key: &str,
    db_path: &std::path::Path,
    base_url: &str,
    api_key: &str,
    capture: crate::gateway::capture::CaptureConfig,
) -> Arc<GatewayState> {
    use crate::providers::{ProviderCredentials, ProviderId};
    let mut config = GatewayConfig::new("127.0.0.1:0", db_path.to_path_buf(), master_key);
    config.capture = Some(capture);
    let mut credentials = ProviderCredentials::new();
    credentials.insert_key(ProviderId::OpenAi, api_key);
    credentials.insert_base_url(ProviderId::OpenAi, base_url);
    let mut state = GatewayState::with_credentials(config, credentials)
        .unwrap_or_else(|err| panic!("test gateway state: {err}"));
    if let Err(err) = state.init_capture().await {
        panic!("init capture: {err}");
    }
    Arc::new(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use crate::fixture::Fixture as _;

    #[test]
    fn tls_config_requires_both_cert_and_key() {
        assert_eq!(TlsConfig::from_parts(None, None).or_fail(), None);
        assert!(TlsConfig::from_parts(Some(PathBuf::from("cert.pem")), None).is_err());
        assert!(TlsConfig::from_parts(None, Some(PathBuf::from("key.pem"))).is_err());
        let paired = TlsConfig::from_parts(
            Some(PathBuf::from("cert.pem")),
            Some(PathBuf::from("key.pem")),
        )
        .or_fail()
        .or_fail();
        assert_eq!(paired.cert_path, PathBuf::from("cert.pem"));
        assert_eq!(paired.key_path, PathBuf::from("key.pem"));
    }

    #[test]
    fn build_tls_server_config_rejects_missing_or_empty_pem() {
        let dir = tempfile::tempdir().or_fail();
        let missing = TlsConfig {
            cert_path: dir.path().join("missing.pem"),
            key_path: dir.path().join("missing.key"),
        };
        assert!(build_tls_server_config(&missing).is_err());

        let empty_cert = dir.path().join("empty.pem");
        std::fs::write(&empty_cert, b"").or_fail();
        let empty = TlsConfig {
            cert_path: empty_cert.clone(),
            key_path: empty_cert,
        };
        assert!(build_tls_server_config(&empty).is_err());
    }
}
