//! Gateway server configuration.

use std::path::PathBuf;

use secrecy::{ExposeSecret, SecretString};

#[cfg(feature = "capture")]
use crate::gateway::capture::CaptureConfig;
use crate::gateway::error::{GatewayError, GatewayResult};

/// Optional PEM certificate and private key paths for gateway HTTPS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsConfig {
    pub cert_path: PathBuf,
    pub key_path: PathBuf,
}

impl TlsConfig {
    /// Pair `--tls-cert` and `--tls-key`, rejecting half-configured TLS.
    pub fn from_parts(
        cert_path: Option<PathBuf>,
        key_path: Option<PathBuf>,
    ) -> GatewayResult<Option<Self>> {
        match (cert_path, key_path) {
            (Some(cert_path), Some(key_path)) => Ok(Some(Self {
                cert_path,
                key_path,
            })),
            (None, None) => Ok(None),
            _ => Err(GatewayError::bad_request(
                "both --tls-cert (SUPERGLUE_TLS_CERT) and --tls-key (SUPERGLUE_TLS_KEY) are required to enable TLS",
            )),
        }
    }
}

/// Runtime configuration for the LLM gateway server.
#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub listen_addr: String,
    pub db_path: PathBuf,
    pub master_key: SecretString,
    pub tls: Option<TlsConfig>,
    #[cfg(feature = "capture")]
    pub capture: Option<CaptureConfig>,
}

impl GatewayConfig {
    #[must_use]
    pub fn new(
        listen_addr: impl Into<String>,
        db_path: PathBuf,
        master_key: impl Into<String>,
    ) -> Self {
        Self {
            listen_addr: listen_addr.into(),
            db_path,
            master_key: SecretString::from(master_key.into()),
            tls: None,
            #[cfg(feature = "capture")]
            capture: None,
        }
    }

    #[must_use]
    pub fn master_key_exposed(&self) -> &str {
        self.master_key.expose_secret()
    }
}
