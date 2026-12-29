//! Admin API for browsing captured LLM traffic (spool + S3 gzip NDJSON / `.sgc1` envelopes).

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use aws_sdk_s3::Client as S3Client;
use axum::extract::{Path as AxumPath, Query, State};
use base64::Engine;
use chrono::{DateTime, Duration, Timelike, Utc};
use flate2::read::GzDecoder;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

use crate::gateway::GatewayState;
use crate::gateway::auth::Auth;
use crate::gateway::error::{GatewayError, GatewayResult};
use crate::gateway::routes::json_ok;

use super::CaptureRuntime;
use super::envelope::open_envelope;
use super::record::{CaptureApi, CaptureRecord, CaptureUsage};

mod file_cursor;
mod scan;

use file_cursor::{
    collect_capture_files, encode_cursor_part, parse_cursor, read_capture_file_lines,
    record_in_time_range,
};
use scan::{parse_time_range, pending_spool_stats, scan_records};

const DEFAULT_LIST_LIMIT: u32 = 50;
const MAX_LIST_LIMIT: u32 = 200;
const MAX_HOUR_PARTITIONS: i64 = 72;
const CURSOR_VERSION: &str = "v1";

#[derive(Debug, Serialize)]
pub struct CaptureStatusResponse {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config: Option<CaptureConfigSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<CaptureStats>,
}

#[derive(Debug, Serialize)]
pub struct CaptureConfigSummary {
    pub s3_bucket: String,
    pub s3_prefix: String,
    pub spool_dir: String,
    pub rotate_bytes: u64,
    pub rotate_secs: u64,
    pub max_response_bytes: usize,
    pub exclude_users: Vec<String>,
    pub aws_region: Option<String>,
    pub s3_endpoint: Option<String>,
    pub envelope_encrypted: bool,
    pub s3_kms_encrypted: bool,
}

#[derive(Debug, Serialize)]
pub struct CaptureStats {
    pub dropped_records: u64,
    pub pending_spool_files: u64,
    pub pending_spool_bytes: u64,
    pub channel_capacity: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CaptureRecordSource {
    Spool,
    S3,
}

#[derive(Debug, Serialize)]
pub struct CaptureRecordSummary {
    pub request_id: String,
    pub ts_start: String,
    pub duration_ms: u64,
    pub user_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
    pub api: CaptureApi,
    pub model_requested: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_resolved: Option<String>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<CaptureUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub sse_truncated: bool,
    pub source: CaptureRecordSource,
}

#[derive(Debug, Serialize)]
pub struct CaptureRecordsListResponse {
    pub records: Vec<CaptureRecordSummary>,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CaptureRecordDetailResponse {
    pub record: CaptureRecord,
    pub source: CaptureRecordSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CaptureRecordsQuery {
    pub user_id: Option<String>,
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub from: Option<String>,
    pub to: Option<String>,
    #[serde(default = "default_list_limit")]
    pub limit: u32,
    pub cursor: Option<String>,
}

fn default_list_limit() -> u32 {
    DEFAULT_LIST_LIMIT
}

#[derive(Debug, Deserialize)]
pub struct CaptureRecordDetailQuery {
    pub from: Option<String>,
    pub to: Option<String>,
}

#[derive(Debug, Clone)]
enum CaptureFile {
    Spool { path: PathBuf, modified: SystemTime },
    S3 { key: String, modified: SystemTime },
}

impl CaptureFile {
    fn modified(&self) -> SystemTime {
        match self {
            Self::Spool { modified, .. } | Self::S3 { modified, .. } => *modified,
        }
    }

    fn cursor_location(&self) -> String {
        match self {
            Self::Spool { path, .. } => encode_cursor_part(&path.display().to_string()),
            Self::S3 { key, .. } => encode_cursor_part(key),
        }
    }

    fn source(&self) -> CaptureRecordSource {
        match self {
            Self::Spool { .. } => CaptureRecordSource::Spool,
            Self::S3 { .. } => CaptureRecordSource::S3,
        }
    }

    fn source_path(&self) -> String {
        match self {
            Self::Spool { path, .. } => path.display().to_string(),
            Self::S3 { key, .. } => key.clone(),
        }
    }

    fn is_encrypted(&self) -> bool {
        match self {
            Self::Spool { path, .. } => path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".ndjson.gz.sgc1")),
            Self::S3 { key, .. } => key.ends_with(".ndjson.gz.sgc1"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ScanCursor {
    file_index: usize,
    line_offset: u64,
}

struct RecordFilters<'a> {
    user_id: Option<&'a str>,
    request_id: Option<&'a str>,
    model: Option<&'a str>,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
}

enum ReadCaptureError {
    Unreadable,
    Fatal(String),
}

impl CaptureRuntime {
    pub async fn status(&self) -> CaptureStatusResponse {
        let (pending_spool_files, pending_spool_bytes) =
            pending_spool_stats(&self.config.spool_dir).await;
        CaptureStatusResponse {
            enabled: true,
            config: Some(CaptureConfigSummary {
                s3_bucket: self.config.s3_bucket.clone(),
                s3_prefix: self.config.s3_prefix.clone(),
                spool_dir: self.config.spool_dir.display().to_string(),
                rotate_bytes: self.config.rotate_bytes,
                rotate_secs: self.config.rotate_secs,
                max_response_bytes: self.config.max_response_bytes,
                exclude_users: self.config.exclude_users.iter().cloned().collect(),
                aws_region: self.config.aws_region.clone(),
                s3_endpoint: self.config.s3_endpoint.clone(),
                envelope_encrypted: self.config.encryption_public_key.is_some(),
                s3_kms_encrypted: self.config.s3_kms_key_id.is_some(),
            }),
            stats: Some(CaptureStats {
                dropped_records: self.sink.dropped_count(),
                pending_spool_files,
                pending_spool_bytes,
                channel_capacity: super::DEFAULT_CHANNEL_CAPACITY as u64,
            }),
        }
    }

    pub async fn list_records(
        &self,
        query: CaptureRecordsQuery,
    ) -> Result<CaptureRecordsListResponse, GatewayError> {
        let limit = query.limit.clamp(1, MAX_LIST_LIMIT);
        let (from, to) = parse_time_range(query.from.as_deref(), query.to.as_deref())?;
        let filters = RecordFilters {
            user_id: query.user_id.as_deref(),
            request_id: query.request_id.as_deref(),
            model: query.model.as_deref(),
            from,
            to,
        };
        let files = collect_capture_files(&self.s3, &self.config, from, to).await;
        let start = parse_cursor(query.cursor.as_deref(), &files)?;
        scan_records(&self.s3, &self.config, &files, start, &filters, limit)
            .await
            .map_err(GatewayError::Internal)
    }
}

pub async fn capture_status(
    State(state): State<std::sync::Arc<GatewayState>>,
    Auth(_auth): Auth,
) -> GatewayResult<impl axum::response::IntoResponse> {
    match &state.capture {
        None => Ok(json_ok(CaptureStatusResponse {
            enabled: false,
            config: None,
            stats: None,
        })),
        Some(runtime) => Ok(json_ok(runtime.status().await)),
    }
}

/// Result of `POST /v1/capture/sync`.
#[derive(Debug, Serialize)]
pub struct CaptureSyncResponse {
    pub rotated: bool,
    pub uploaded: u64,
    pub failed: u64,
    pub status: CaptureStatusResponse,
}

pub async fn sync_capture(
    State(state): State<std::sync::Arc<GatewayState>>,
    Auth(_auth): Auth,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let Some(runtime) = &state.capture else {
        return Err(GatewayError::not_found("capture not enabled"));
    };
    let outcome = runtime.sync().await?;
    Ok(json_ok(CaptureSyncResponse {
        rotated: outcome.rotated,
        uploaded: outcome.uploaded,
        failed: outcome.failed,
        status: runtime.status().await,
    }))
}

pub async fn list_capture_records(
    State(state): State<std::sync::Arc<GatewayState>>,
    Auth(_auth): Auth,
    Query(query): Query<CaptureRecordsQuery>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let Some(runtime) = &state.capture else {
        return Ok(json_ok(CaptureRecordsListResponse {
            records: Vec::new(),
            truncated: false,
            next_cursor: None,
        }));
    };
    Ok(json_ok(runtime.list_records(query).await?))
}

pub async fn get_capture_record(
    State(state): State<std::sync::Arc<GatewayState>>,
    Auth(_auth): Auth,
    AxumPath(request_id): AxumPath<String>,
    Query(query): Query<CaptureRecordDetailQuery>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let Some(runtime) = &state.capture else {
        return Err(GatewayError::not_found("capture not enabled"));
    };
    let (from_dt, to_dt) = parse_time_range(query.from.as_deref(), query.to.as_deref())?;
    let detail = find_record_detail(runtime, &request_id, from_dt, to_dt)
        .await
        .map_err(GatewayError::Internal)?;
    detail
        .ok_or_else(|| GatewayError::not_found(format!("capture record {request_id} not found")))
        .map(json_ok)
}

async fn find_record_detail(
    runtime: &CaptureRuntime,
    request_id: &str,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Result<Option<CaptureRecordDetailResponse>, String> {
    let files = collect_capture_files(&runtime.s3, &runtime.config, from, to).await;
    for file in &files {
        let lines = match read_capture_file_lines(&runtime.s3, &runtime.config, file).await {
            Ok(lines) => lines,
            Err(ReadCaptureError::Unreadable) => continue,
            Err(ReadCaptureError::Fatal(err)) => return Err(err),
        };
        for line in lines {
            let record: CaptureRecord =
                serde_json::from_str(&line).map_err(|e| format!("parse capture record: {e}"))?;
            if record.request_id != request_id {
                continue;
            }
            if !record_in_time_range(&record, from, to) {
                continue;
            }
            return Ok(Some(CaptureRecordDetailResponse {
                record,
                source: file.source(),
                source_path: Some(file.source_path()),
            }));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests;
