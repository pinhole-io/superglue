//! Optional LLM traffic capture: gzip NDJSON spool + background S3 upload.

mod admin;
pub mod envelope;
mod record;
mod spool;
mod tap;
mod uploader;

pub use admin::{
    CaptureStatusResponse, CaptureSyncResponse, capture_status, get_capture_record,
    list_capture_records, sync_capture,
};
pub use envelope::{CaptureKeyPair, CapturePrivateKey, CapturePublicKey};
pub use record::{CaptureApi, CaptureRecord};
pub use tap::{CaptureTap, CaptureTapContext};

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use aws_sdk_s3::Client as S3Client;
use tokio::sync::{Semaphore, mpsc};
use tracing::{info, warn};
use uuid::Uuid;

use crate::gateway::error::{GatewayError, GatewayResult};

use self::spool::{SpoolWriter, recover_orphan_spool_files, seal_spool_file};
use self::uploader::{
    MAX_CONCURRENT_UPLOADS, build_s3_client, upload_spool_file, upload_spool_file_background,
};

pub(crate) const DEFAULT_CHANNEL_CAPACITY: usize = 256;
const SYNC_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

const DEFAULT_S3_PREFIX: &str = "gateway-capture";
const DEFAULT_ROTATE_BYTES: u64 = 64 * 1024 * 1024;
const DEFAULT_ROTATE_SECS: u64 = 300;
const DEFAULT_MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Runtime configuration for capture (enabled when `s3_bucket` is set).
#[derive(Debug, Clone)]
pub struct CaptureConfig {
    pub s3_bucket: String,
    pub s3_prefix: String,
    pub spool_dir: PathBuf,
    pub rotate_bytes: u64,
    pub rotate_secs: u64,
    pub max_response_bytes: usize,
    pub exclude_users: HashSet<String>,
    pub aws_region: Option<String>,
    pub s3_endpoint: Option<String>,
    pub encryption_public_key: Option<CapturePublicKey>,
    pub decryption_private_key: Option<CapturePrivateKey>,
    pub s3_kms_key_id: Option<String>,
}

impl CaptureConfig {
    /// Build capture config from environment variables; returns `Ok(None)` when disabled.
    pub fn from_env(db_path: &Path) -> GatewayResult<Option<Self>> {
        let Some(bucket) = non_empty_env("SUPERGLUE_CAPTURE_S3_BUCKET") else {
            return Ok(None);
        };
        let spool_dir = non_empty_env("SUPERGLUE_CAPTURE_SPOOL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| default_spool_dir(db_path));

        let encryption_public_key = non_empty_env("SUPERGLUE_CAPTURE_PUBLIC_KEY")
            .map(|raw| {
                CapturePublicKey::from_str(&raw)
                    .map_err(|_| GatewayError::bad_request("invalid SUPERGLUE_CAPTURE_PUBLIC_KEY"))
            })
            .transpose()?;

        let decryption_private_key = non_empty_env("SUPERGLUE_CAPTURE_PRIVATE_KEY")
            .map(|raw| {
                CapturePrivateKey::from_str(&raw)
                    .map_err(|_| GatewayError::bad_request("invalid SUPERGLUE_CAPTURE_PRIVATE_KEY"))
            })
            .transpose()?;

        Ok(Some(Self {
            s3_bucket: bucket,
            s3_prefix: non_empty_env("SUPERGLUE_CAPTURE_S3_PREFIX")
                .unwrap_or_else(|| DEFAULT_S3_PREFIX.to_string()),
            spool_dir,
            rotate_bytes: parse_u64_env("SUPERGLUE_CAPTURE_ROTATE_BYTES", DEFAULT_ROTATE_BYTES),
            rotate_secs: parse_u64_env("SUPERGLUE_CAPTURE_ROTATE_SECS", DEFAULT_ROTATE_SECS),
            max_response_bytes: parse_usize_env(
                "SUPERGLUE_CAPTURE_MAX_RESPONSE_BYTES",
                DEFAULT_MAX_RESPONSE_BYTES,
            ),
            exclude_users: parse_exclude_users(
                std::env::var("SUPERGLUE_CAPTURE_EXCLUDE_USERS")
                    .ok()
                    .as_deref(),
            ),
            aws_region: non_empty_env("AWS_REGION"),
            s3_endpoint: non_empty_env("SUPERGLUE_CAPTURE_S3_ENDPOINT"),
            encryption_public_key,
            decryption_private_key,
            s3_kms_key_id: non_empty_env("SUPERGLUE_CAPTURE_SSE_KMS_KEY_ID"),
        }))
    }

    /// Build from explicit CLI overrides layered on top of env defaults.
    pub fn from_serve_args(
        db_path: &Path,
        s3_bucket: Option<String>,
        s3_prefix: Option<String>,
    ) -> GatewayResult<Option<Self>> {
        let bucket = s3_bucket
            .filter(|s| !s.trim().is_empty())
            .or_else(|| non_empty_env("SUPERGLUE_CAPTURE_S3_BUCKET"));
        let Some(bucket) = bucket else {
            return Ok(None);
        };
        let mut config = match Self::from_env(db_path)? {
            Some(existing) => existing,
            None => {
                let encryption_public_key = non_empty_env("SUPERGLUE_CAPTURE_PUBLIC_KEY")
                    .map(|raw| {
                        CapturePublicKey::from_str(&raw).map_err(|_| {
                            GatewayError::bad_request("invalid SUPERGLUE_CAPTURE_PUBLIC_KEY")
                        })
                    })
                    .transpose()?;
                let decryption_private_key = non_empty_env("SUPERGLUE_CAPTURE_PRIVATE_KEY")
                    .map(|raw| {
                        CapturePrivateKey::from_str(&raw).map_err(|_| {
                            GatewayError::bad_request("invalid SUPERGLUE_CAPTURE_PRIVATE_KEY")
                        })
                    })
                    .transpose()?;
                Self {
                    s3_bucket: bucket.clone(),
                    s3_prefix: DEFAULT_S3_PREFIX.to_string(),
                    spool_dir: default_spool_dir(db_path),
                    rotate_bytes: DEFAULT_ROTATE_BYTES,
                    rotate_secs: DEFAULT_ROTATE_SECS,
                    max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
                    exclude_users: HashSet::new(),
                    aws_region: non_empty_env("AWS_REGION"),
                    s3_endpoint: non_empty_env("SUPERGLUE_CAPTURE_S3_ENDPOINT"),
                    encryption_public_key,
                    decryption_private_key,
                    s3_kms_key_id: non_empty_env("SUPERGLUE_CAPTURE_SSE_KMS_KEY_ID"),
                }
            }
        };
        config.s3_bucket = bucket;
        if let Some(prefix) = s3_prefix.filter(|s| !s.trim().is_empty()) {
            config.s3_prefix = prefix;
        }
        Ok(Some(config))
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn default_spool_dir(db_path: &Path) -> PathBuf {
    db_path
        .parent()
        .map(|p| p.join("capture-spool"))
        .unwrap_or_else(|| PathBuf::from("capture-spool"))
}

fn parse_u64_env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

fn parse_usize_env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

fn parse_exclude_users(raw: Option<&str>) -> HashSet<String> {
    raw.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect()
    })
    .unwrap_or_default()
}

/// Messages for the capture writer thread.
pub(crate) enum WriterMsg {
    Record(Box<CaptureRecord>),
    Sync {
        reply: tokio::sync::oneshot::Sender<Result<CaptureSyncOutcome, String>>,
    },
}

/// Result of one forced spool seal and upload pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CaptureSyncOutcome {
    pub rotated: bool,
    pub uploaded: u64,
    pub failed: u64,
}

/// Non-blocking capture sink; drops records when the writer falls behind.
pub struct CaptureSink {
    tx: mpsc::Sender<WriterMsg>,
    dropped: AtomicU64,
    exclude_users: HashSet<String>,
    max_response_bytes: usize,
}

impl CaptureSink {
    #[must_use]
    pub fn max_response_bytes(&self) -> usize {
        self.max_response_bytes
    }

    #[must_use]
    pub fn should_exclude(&self, user_id: &str) -> bool {
        self.exclude_users.contains(user_id)
    }

    pub fn try_send(&self, record: CaptureRecord) {
        if self.should_exclude(&record.user_id) {
            return;
        }
        if self
            .tx
            .try_send(WriterMsg::Record(Box::new(record)))
            .is_err()
        {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// Live capture pipeline: sink for writes plus config/S3 client for admin reads.
pub struct CaptureRuntime {
    sink: Arc<CaptureSink>,
    tx: mpsc::Sender<WriterMsg>,
    pub(crate) config: CaptureConfig,
    pub(crate) s3: S3Client,
}

impl CaptureRuntime {
    #[must_use]
    pub fn sink(&self) -> Arc<CaptureSink> {
        self.sink.clone()
    }

    /// Seal the open spool when it has data, then upload every sealed spool file.
    pub(crate) async fn sync(&self) -> GatewayResult<CaptureSyncOutcome> {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        self.tx
            .send(WriterMsg::Sync { reply: reply_tx })
            .await
            .map_err(|_| GatewayError::Internal("capture writer stopped".into()))?;
        match tokio::time::timeout(SYNC_TIMEOUT, reply_rx).await {
            Ok(Ok(Ok(outcome))) => Ok(outcome),
            Ok(Ok(Err(err))) => Err(GatewayError::Internal(err)),
            Ok(Err(_)) => Err(GatewayError::Internal("capture sync cancelled".into())),
            Err(_) => Err(GatewayError::Internal("capture sync timed out".into())),
        }
    }
}

/// Start the background writer + uploader tasks.
pub async fn spawn_capture_pipeline(
    config: CaptureConfig,
) -> Result<Arc<CaptureRuntime>, GatewayError> {
    let (tx, rx) = mpsc::channel(DEFAULT_CHANNEL_CAPACITY);
    let writer_id = Uuid::new_v4().to_string();
    let max_response_bytes = config.max_response_bytes;
    let exclude_users = config.exclude_users.clone();
    let sink = Arc::new(CaptureSink {
        tx,
        dropped: AtomicU64::new(0),
        exclude_users,
        max_response_bytes,
    });

    let s3_client = build_s3_client(&config)
        .await
        .map_err(|e| GatewayError::Internal(format!("capture S3 client: {e}")))?;

    let runtime = Arc::new(CaptureRuntime {
        sink: sink.clone(),
        tx: sink.tx.clone(),
        config: config.clone(),
        s3: s3_client.clone(),
    });

    info!(
        bucket = %config.s3_bucket,
        prefix = %config.s3_prefix,
        spool_dir = %config.spool_dir.display(),
        envelope_encrypted = config.encryption_public_key.is_some(),
        "gateway LLM capture enabled"
    );

    let handle = tokio::runtime::Handle::current();
    let upload_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_UPLOADS));
    std::thread::Builder::new()
        .name("superglue-capture-spool".into())
        .spawn(move || {
            capture_writer_loop(rx, config, writer_id, s3_client, handle, upload_permits)
        })
        .map_err(|e| GatewayError::Internal(format!("spawn capture spool thread: {e}")))?;

    Ok(runtime)
}

fn prepare_for_upload(path: PathBuf, config: &CaptureConfig) -> Option<PathBuf> {
    let Some(public_key) = &config.encryption_public_key else {
        return Some(path);
    };
    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".sgc1"))
    {
        return Some(path);
    }
    match seal_spool_file(&path, public_key) {
        Ok(sealed) => Some(sealed),
        Err(err) => {
            warn!(%err, path = %path.display(), "failed to encrypt capture spool; skipping upload");
            None
        }
    }
}

fn capture_writer_loop(
    mut rx: mpsc::Receiver<WriterMsg>,
    config: CaptureConfig,
    writer_id: String,
    s3_client: aws_sdk_s3::Client,
    handle: tokio::runtime::Handle,
    upload_permits: Arc<Semaphore>,
) {
    let mut spool = match SpoolWriter::open(
        &config.spool_dir,
        &writer_id,
        config.rotate_bytes,
        config.rotate_secs,
    ) {
        Ok(writer) => writer,
        Err(err) => {
            warn!(%err, "failed to open capture spool; capture disabled");
            return;
        }
    };

    for orphan in recover_orphan_spool_files(&config.spool_dir) {
        if orphan == spool.current_path() {
            continue;
        }
        let Some(upload_path) = prepare_for_upload(orphan, &config) else {
            continue;
        };
        let cfg = config.clone();
        let client = s3_client.clone();
        let permits = Arc::clone(&upload_permits);
        handle.spawn(upload_spool_file_background(
            client,
            cfg,
            upload_path,
            permits,
        ));
    }

    while let Some(msg) = rx.blocking_recv() {
        match msg {
            WriterMsg::Record(record) => {
                if let Err(err) = spool.append(record.as_ref()) {
                    warn!(%err, "failed to append capture record");
                    continue;
                }
                if spool.should_rotate() {
                    match spool.rotate() {
                        Ok(rotated) => {
                            if let Some(upload_path) = prepare_for_upload(rotated, &config) {
                                let cfg = config.clone();
                                let client = s3_client.clone();
                                let permits = Arc::clone(&upload_permits);
                                handle.spawn(upload_spool_file_background(
                                    client,
                                    cfg,
                                    upload_path,
                                    permits,
                                ));
                            }
                        }
                        Err(err) => warn!(%err, "failed to rotate capture spool"),
                    }
                }
            }
            WriterMsg::Sync { reply } => {
                let result = sync_open_spool(&mut spool, &config, &s3_client, &handle);
                let _ = reply.send(result);
            }
        }
    }

    if spool.has_data()
        && let Ok(rotated) = spool.rotate()
        && let Some(upload_path) = prepare_for_upload(rotated, &config)
    {
        let empty_next = spool.current_path().to_path_buf();
        drop(spool);
        let _ = std::fs::remove_file(empty_next);
        handle.block_on(upload_spool_file_background(
            s3_client,
            config,
            upload_path,
            upload_permits,
        ));
    } else {
        let empty_current = spool.current_path().to_path_buf();
        drop(spool);
        let _ = std::fs::remove_file(empty_current);
    }
}

/// Seal the open spool when it has data, then upload every finished spool file.
fn sync_open_spool(
    spool: &mut SpoolWriter,
    config: &CaptureConfig,
    s3_client: &aws_sdk_s3::Client,
    handle: &tokio::runtime::Handle,
) -> Result<CaptureSyncOutcome, String> {
    let mut rotated = false;
    if spool.has_data() {
        spool
            .rotate()
            .map_err(|err| format!("failed to rotate capture spool: {err}"))?;
        rotated = true;
    }

    let mut uploaded = 0;
    let mut failed = 0;
    let files = SpoolWriter::list_orphan_files(&config.spool_dir)
        .map_err(|err| format!("failed to list capture spool files: {err}"))?;
    for path in files {
        if path == spool.current_path() {
            continue;
        }
        let Some(upload_path) = prepare_for_upload(path, config) else {
            failed += 1;
            continue;
        };
        match handle.block_on(upload_spool_file(s3_client, config, &upload_path)) {
            Ok(()) => uploaded += 1,
            Err(err) => {
                warn!(%err, path = %upload_path.display(), "capture spool upload failed; leaving file on disk");
                failed += 1;
            }
        }
    }
    info!(rotated, uploaded, failed, "capture sync finished");
    Ok(CaptureSyncOutcome {
        rotated,
        uploaded,
        failed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::capture::record::{CAPTURE_SCHEMA, CaptureApi, CaptureRecord};

    #[test]
    fn exclude_users_parsed() {
        let users = parse_exclude_users(Some("alice, bob ,,carol"));
        assert_eq!(users.len(), 3);
        assert!(users.contains("alice"));
        assert!(users.contains("bob"));
        assert!(users.contains("carol"));
    }

    #[test]
    fn sink_drops_for_excluded_user() {
        let (tx, mut rx) = mpsc::channel(4);
        let mut excluded = HashSet::new();
        excluded.insert("skip-me".into());
        let sink = CaptureSink {
            tx,
            dropped: AtomicU64::new(0),
            exclude_users: excluded,
            max_response_bytes: 1024,
        };
        assert!(sink.should_exclude("skip-me"));
        sink.try_send(CaptureRecord {
            schema: CAPTURE_SCHEMA,
            request_id: "r".into(),
            ts_start: "t".into(),
            duration_ms: 0,
            user_id: "skip-me".into(),
            key_id: None,
            api: CaptureApi::Responses,
            model_requested: "m".into(),
            model_resolved: None,
            stream: false,
            request: serde_json::json!({}),
            response: None,
            sse: Vec::new(),
            sse_truncated: false,
            usage: None,
            cost_usd: None,
            error: None,
        });
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn sink_sends_records_on_the_writer_channel() {
        let (tx, mut rx) = mpsc::channel(4);
        let sink = CaptureSink {
            tx,
            dropped: AtomicU64::new(0),
            exclude_users: HashSet::new(),
            max_response_bytes: 1024,
        };
        sink.try_send(CaptureRecord {
            schema: CAPTURE_SCHEMA,
            request_id: "keep-me".into(),
            ts_start: "t".into(),
            duration_ms: 0,
            user_id: "user-1".into(),
            key_id: None,
            api: CaptureApi::Responses,
            model_requested: "m".into(),
            model_resolved: None,
            stream: false,
            request: serde_json::json!({}),
            response: None,
            sse: Vec::new(),
            sse_truncated: false,
            usage: None,
            cost_usd: None,
            error: None,
        });
        match rx.try_recv() {
            Ok(WriterMsg::Record(record)) => assert_eq!(record.request_id, "keep-me"),
            Ok(WriterMsg::Sync { .. }) => panic!("expected a capture record, got sync"),
            Err(err) => panic!("expected a capture record, got {err}"),
        }
    }
}
