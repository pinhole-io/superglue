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

async fn pending_spool_stats(spool_dir: &Path) -> (u64, u64) {
    let mut files = 0u64;
    let mut bytes = 0u64;
    let Ok(mut rd) = tokio::fs::read_dir(spool_dir).await else {
        return (files, bytes);
    };
    while let Ok(Some(entry)) = rd.next_entry().await {
        let path = entry.path();
        if !is_spool_file(&path) {
            continue;
        }
        if let Ok(meta) = entry.metadata().await {
            files += 1;
            bytes += meta.len();
        }
    }
    (files, bytes)
}

fn parse_time_range(
    from: Option<&str>,
    to: Option<&str>,
) -> Result<(DateTime<Utc>, DateTime<Utc>), GatewayError> {
    let to_dt = match to {
        Some(raw) => parse_rfc3339(raw).map_err(GatewayError::bad_request)?,
        None => Utc::now(),
    };
    let from_dt = match from {
        Some(raw) => parse_rfc3339(raw).map_err(GatewayError::bad_request)?,
        None => to_dt - Duration::hours(24),
    };
    if from_dt > to_dt {
        return Err(GatewayError::bad_request("from must be before to"));
    }
    Ok((from_dt, to_dt))
}

fn parse_rfc3339(raw: &str) -> Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| format!("invalid RFC3339 timestamp: {e}"))
}

fn hour_prefixes(s3_prefix: &str, from: DateTime<Utc>, to: DateTime<Utc>) -> Vec<String> {
    let mut prefixes = Vec::new();
    let mut current = to
        .with_minute(0)
        .and_then(|t| t.with_second(0))
        .and_then(|t| t.with_nanosecond(0))
        .unwrap_or(to);
    let from_floor = from
        .with_minute(0)
        .and_then(|t| t.with_second(0))
        .and_then(|t| t.with_nanosecond(0))
        .unwrap_or(from);
    let mut scanned = 0i64;
    while current >= from_floor && scanned < MAX_HOUR_PARTITIONS {
        prefixes.push(format!(
            "{}/dt={}/hour={:02}/",
            s3_prefix,
            current.format("%Y-%m-%d"),
            current.hour()
        ));
        current -= Duration::hours(1);
        scanned += 1;
    }
    prefixes
}

async fn collect_capture_files(
    s3: &S3Client,
    config: &super::CaptureConfig,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Vec<CaptureFile> {
    let mut files = list_spool_capture_files(&config.spool_dir).await;
    files.extend(list_s3_capture_files(s3, config, from, to).await);
    files.sort_by_key(|f| std::cmp::Reverse(f.modified()));
    files
}

async fn list_spool_capture_files(spool_dir: &Path) -> Vec<CaptureFile> {
    let mut files = Vec::new();
    let Ok(mut rd) = tokio::fs::read_dir(spool_dir).await else {
        return files;
    };
    while let Ok(Some(entry)) = rd.next_entry().await {
        let path = entry.path();
        if !is_spool_file(&path) {
            continue;
        }
        let modified = entry
            .metadata()
            .await
            .ok()
            .and_then(|m| m.modified().ok())
            .unwrap_or(UNIX_EPOCH);
        files.push(CaptureFile::Spool { path, modified });
    }
    files
}

async fn list_s3_capture_files(
    s3: &S3Client,
    config: &super::CaptureConfig,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Vec<CaptureFile> {
    let prefixes = hour_prefixes(&config.s3_prefix, from, to);
    let bucket = &config.s3_bucket;
    let chunks: Vec<Vec<CaptureFile>> = futures_util::stream::iter(prefixes)
        .map(|prefix| async move {
            let mut prefix_files = Vec::new();
            let mut continuation = None;
            loop {
                let mut req = s3.list_objects_v2().bucket(bucket).prefix(&prefix);
                if let Some(token) = continuation.as_ref() {
                    req = req.continuation_token(token);
                }
                let resp = match req.send().await {
                    Ok(resp) => resp,
                    Err(_) => break,
                };
                for obj in resp.contents() {
                    let Some(key) = obj.key() else { continue };
                    if !is_capture_object_name(key) {
                        continue;
                    }
                    let modified = obj
                        .last_modified()
                        .and_then(|t| {
                            t.secs()
                                .try_into()
                                .ok()
                                .map(|secs| UNIX_EPOCH + std::time::Duration::from_secs(secs))
                        })
                        .unwrap_or(UNIX_EPOCH);
                    prefix_files.push(CaptureFile::S3 {
                        key: key.to_string(),
                        modified,
                    });
                }
                continuation = resp.next_continuation_token().map(str::to_string);
                if continuation.is_none() {
                    break;
                }
            }
            prefix_files
        })
        .buffer_unordered(8)
        .collect()
        .await;
    chunks.into_iter().flatten().collect()
}

fn is_capture_object_name(name: &str) -> bool {
    name.ends_with(".ndjson.gz") || name.ends_with(".ndjson.gz.sgc1")
}

fn is_spool_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_capture_object_name)
}

fn encode_cursor_part(raw: &str) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw.as_bytes())
}

fn decode_cursor_part(encoded: &str) -> Option<String> {
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encoded.as_bytes())
        .ok()?;
    String::from_utf8(bytes).ok()
}

fn format_cursor(file: &CaptureFile, line_offset: u64) -> String {
    let kind = match file {
        CaptureFile::Spool { .. } => "spool",
        CaptureFile::S3 { .. } => "s3",
    };
    format!(
        "{CURSOR_VERSION}:{kind}:{}:{line_offset}",
        file.cursor_location()
    )
}

fn parse_cursor(cursor: Option<&str>, files: &[CaptureFile]) -> Result<ScanCursor, GatewayError> {
    let Some(raw) = cursor else {
        return Ok(ScanCursor {
            file_index: 0,
            line_offset: 0,
        });
    };
    let parts: Vec<&str> = raw.split(':').collect();
    if parts.len() != 4 || parts[0] != CURSOR_VERSION {
        return Err(GatewayError::bad_request("invalid cursor"));
    }
    let kind = parts[1];
    let location = decode_cursor_part(parts[2])
        .ok_or_else(|| GatewayError::bad_request("invalid cursor location"))?;
    let line_offset = parts[3]
        .parse::<u64>()
        .map_err(|_| GatewayError::bad_request("invalid cursor line offset"))?;
    let file_index = files
        .iter()
        .position(|file| match (kind, file) {
            ("spool", CaptureFile::Spool { path, .. }) => path.display().to_string() == location,
            ("s3", CaptureFile::S3 { key, .. }) => key == &location,
            _ => false,
        })
        .ok_or_else(|| GatewayError::bad_request("cursor file no longer available"))?;
    Ok(ScanCursor {
        file_index,
        line_offset,
    })
}

#[derive(Debug, Deserialize)]
struct CaptureRecordHeader {
    request_id: String,
    ts_start: String,
    duration_ms: u64,
    user_id: String,
    key_id: Option<String>,
    api: CaptureApi,
    model_requested: String,
    model_resolved: Option<String>,
    stream: bool,
    sse_truncated: bool,
    usage: Option<CaptureUsage>,
    cost_usd: Option<f64>,
    error: Option<String>,
}

async fn scan_records(
    s3: &S3Client,
    config: &super::CaptureConfig,
    files: &[CaptureFile],
    mut start: ScanCursor,
    filters: &RecordFilters<'_>,
    limit: u32,
) -> Result<CaptureRecordsListResponse, String> {
    let mut records = Vec::new();
    let mut truncated = false;
    let mut next_cursor: Option<String> = None;

    'files: for file_index in start.file_index..files.len() {
        let file = &files[file_index];
        let lines = match read_capture_file_lines(s3, config, file).await {
            Ok(lines) => lines,
            Err(ReadCaptureError::Unreadable) => continue,
            Err(ReadCaptureError::Fatal(err)) => return Err(err),
        };
        let line_count = lines.len();
        let skip = if file_index == start.file_index {
            start.line_offset
        } else {
            0
        };
        for (line_idx, line) in lines.into_iter().enumerate().skip(skip as usize) {
            let record: CaptureRecordHeader = match serde_json::from_str(&line) {
                Ok(record) => record,
                Err(_) => continue,
            };
            if !header_matches(&record, filters) {
                continue;
            }
            records.push(header_to_summary(record, file.source()));
            if records.len() >= limit as usize {
                let next_line = line_idx as u64 + 1;
                if (next_line as usize) < line_count {
                    next_cursor = Some(format_cursor(file, next_line));
                } else if file_index + 1 < files.len() {
                    next_cursor = Some(format_cursor(&files[file_index + 1], 0));
                }
                truncated = next_cursor.is_some();
                break 'files;
            }
        }
        start.line_offset = 0;
    }

    Ok(CaptureRecordsListResponse {
        records,
        truncated,
        next_cursor,
    })
}

fn header_to_summary(
    record: CaptureRecordHeader,
    source: CaptureRecordSource,
) -> CaptureRecordSummary {
    CaptureRecordSummary {
        request_id: record.request_id,
        ts_start: record.ts_start,
        duration_ms: record.duration_ms,
        user_id: record.user_id,
        key_id: record.key_id,
        api: record.api,
        model_requested: record.model_requested,
        model_resolved: record.model_resolved,
        stream: record.stream,
        usage: record.usage,
        cost_usd: record.cost_usd,
        error: record.error,
        sse_truncated: record.sse_truncated,
        source,
    }
}

fn header_matches(record: &CaptureRecordHeader, filters: &RecordFilters<'_>) -> bool {
    if !ts_in_time_range(&record.ts_start, filters.from, filters.to) {
        return false;
    }
    if let Some(user_id) = filters.user_id
        && record.user_id != user_id
    {
        return false;
    }
    if let Some(request_id) = filters.request_id
        && record.request_id != request_id
    {
        return false;
    }
    if let Some(model) = filters.model {
        let model_lower = model.to_ascii_lowercase();
        let req_match = record
            .model_requested
            .to_ascii_lowercase()
            .contains(&model_lower);
        let res_match = record
            .model_resolved
            .as_deref()
            .is_some_and(|r| r.to_ascii_lowercase().contains(&model_lower));
        if !req_match && !res_match {
            return false;
        }
    }
    true
}

fn ts_in_time_range(ts_start: &str, from: DateTime<Utc>, to: DateTime<Utc>) -> bool {
    match parse_rfc3339(ts_start) {
        Ok(ts) => ts >= from && ts <= to,
        Err(_) => true,
    }
}

fn record_in_time_range(record: &CaptureRecord, from: DateTime<Utc>, to: DateTime<Utc>) -> bool {
    ts_in_time_range(&record.ts_start, from, to)
}

async fn read_capture_file_lines(
    s3: &S3Client,
    config: &super::CaptureConfig,
    file: &CaptureFile,
) -> Result<Vec<String>, ReadCaptureError> {
    if file.is_encrypted() && config.decryption_private_key.is_none() {
        return Err(ReadCaptureError::Fatal(
            "encrypted capture archive requires SUPERGLUE_CAPTURE_PRIVATE_KEY".into(),
        ));
    }

    let bytes = match file {
        CaptureFile::Spool { path, .. } => tokio::fs::read(path)
            .await
            .map_err(|_| ReadCaptureError::Unreadable)?,
        CaptureFile::S3 { key, .. } => {
            let resp = s3
                .get_object()
                .bucket(&config.s3_bucket)
                .key(key)
                .send()
                .await
                .map_err(|_| ReadCaptureError::Unreadable)?;
            let data = resp
                .body
                .collect()
                .await
                .map_err(|_| ReadCaptureError::Unreadable)?
                .into_bytes();
            data.to_vec()
        }
    };

    if file.is_encrypted() {
        let private_key = config.decryption_private_key.clone().ok_or_else(|| {
            ReadCaptureError::Fatal(
                "encrypted capture archive requires SUPERGLUE_CAPTURE_PRIVATE_KEY".into(),
            )
        })?;
        tokio::task::spawn_blocking(move || {
            let mut decrypted = open_envelope(&private_key, &bytes)
                .map_err(|e| ReadCaptureError::Fatal(format!("decrypt capture archive: {e}")))?;
            let lines = decode_gzip_lines(&decrypted);
            decrypted.zeroize();
            lines.map_err(ReadCaptureError::Fatal)
        })
        .await
        .map_err(|e| ReadCaptureError::Fatal(format!("capture decode task panicked: {e}")))?
    } else {
        tokio::task::spawn_blocking(move || {
            decode_gzip_lines(&bytes).map_err(|_| ReadCaptureError::Unreadable)
        })
        .await
        .map_err(|_| ReadCaptureError::Unreadable)?
    }
}

fn decode_gzip_lines(bytes: &[u8]) -> Result<Vec<String>, String> {
    let decoder = GzDecoder::new(bytes);
    let reader = BufReader::new(decoder);
    let mut lines = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read gzip line: {e}"))?;
        if !line.trim().is_empty() {
            lines.push(line);
        }
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Fixture as _, FixtureError as _};
    use crate::gateway::capture::envelope::{CaptureKeyPair, seal_envelope};
    use crate::gateway::capture::record::CAPTURE_SCHEMA;
    use serde_json::json;
    use std::collections::HashSet;
    use std::io::Write;

    fn sample_record(request_id: &str, user_id: &str, ts: &str) -> CaptureRecord {
        CaptureRecord {
            schema: CAPTURE_SCHEMA,
            request_id: request_id.into(),
            ts_start: ts.into(),
            duration_ms: 10,
            user_id: user_id.into(),
            key_id: None,
            api: CaptureApi::ChatCompletions,
            model_requested: "openai:gpt-4o".into(),
            model_resolved: Some("gpt-4o".into()),
            stream: false,
            request: json!({"model": "openai:gpt-4o"}),
            response: Some(json!({"ok": true})),
            sse: Vec::new(),
            sse_truncated: false,
            usage: Some(CaptureUsage {
                prompt_tokens: 1,
                completion_tokens: 2,
            }),
            cost_usd: Some(0.001),
            error: None,
        }
    }

    fn write_spool_file(path: &Path, records: &[CaptureRecord]) {
        let file = std::fs::File::create(path).or_fail();
        let mut encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
        for record in records {
            let mut line = serde_json::to_vec(record).or_fail();
            line.push(b'\n');
            encoder.write_all(&line).or_fail();
        }
        encoder.finish().or_fail();
    }

    fn gzip_records(records: &[CaptureRecord]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        for record in records {
            let mut line = serde_json::to_vec(record).or_fail();
            line.push(b'\n');
            encoder.write_all(&line).or_fail();
        }
        encoder.finish().or_fail()
    }

    #[tokio::test]
    async fn list_records_from_spool_with_filters() {
        let dir = tempfile::tempdir().or_fail();
        let spool_dir = dir.path().join("spool");
        std::fs::create_dir_all(&spool_dir).or_fail();
        let path = spool_dir.join("gateway-test-1.ndjson.gz");
        write_spool_file(
            &path,
            &[
                sample_record("req-1", "alice", "2026-08-06T12:00:00Z"),
                sample_record("req-2", "bob", "2026-08-06T12:01:00Z"),
            ],
        );

        let config = super::super::CaptureConfig {
            s3_bucket: "unused".into(),
            s3_prefix: "gateway-capture".into(),
            spool_dir: spool_dir.clone(),
            rotate_bytes: 1024,
            rotate_secs: 60,
            max_response_bytes: 1024,
            exclude_users: HashSet::new(),
            aws_region: None,
            s3_endpoint: Some("http://127.0.0.1:9".into()),
            encryption_public_key: None,
            decryption_private_key: None,
            s3_kms_key_id: None,
        };
        let s3 = super::super::uploader::build_s3_client(&config)
            .await
            .or_fail_with("s3 client");
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let runtime = CaptureRuntime {
            sink: std::sync::Arc::new(super::super::CaptureSink {
                tx: tx.clone(),
                dropped: std::sync::atomic::AtomicU64::new(0),
                exclude_users: HashSet::new(),
                max_response_bytes: 1024,
            }),
            tx,
            config,
            s3,
        };

        let all = runtime
            .list_records(CaptureRecordsQuery {
                user_id: None,
                request_id: None,
                model: None,
                from: Some("2026-08-06T00:00:00Z".into()),
                to: Some("2026-08-06T23:59:59Z".into()),
                limit: 10,
                cursor: None,
            })
            .await
            .or_fail();
        assert_eq!(all.records.len(), 2);

        let alice = runtime
            .list_records(CaptureRecordsQuery {
                user_id: Some("alice".into()),
                request_id: None,
                model: None,
                from: Some("2026-08-06T00:00:00Z".into()),
                to: Some("2026-08-06T23:59:59Z".into()),
                limit: 10,
                cursor: None,
            })
            .await
            .or_fail();
        assert_eq!(alice.records.len(), 1);
        assert_eq!(alice.records[0].request_id, "req-1");
    }

    #[tokio::test]
    async fn encrypted_spool_requires_private_key_and_decrypts_when_present() {
        let kp = CaptureKeyPair::generate().or_fail();
        let dir = tempfile::tempdir().or_fail();
        let spool_dir = dir.path().join("spool");
        std::fs::create_dir_all(&spool_dir).or_fail();

        let gz = gzip_records(&[sample_record("req-enc-1", "alice", "2026-08-06T12:00:00Z")]);
        let sealed = seal_envelope(&kp.public_key, &gz).or_fail();
        std::fs::write(spool_dir.join("gateway-test-1.ndjson.gz.sgc1"), sealed).or_fail();

        let base_cfg = super::super::CaptureConfig {
            s3_bucket: "unused".into(),
            s3_prefix: "gateway-capture".into(),
            spool_dir: spool_dir.clone(),
            rotate_bytes: 1024,
            rotate_secs: 60,
            max_response_bytes: 1024,
            exclude_users: HashSet::new(),
            aws_region: None,
            s3_endpoint: Some("http://127.0.0.1:9".into()),
            encryption_public_key: Some(kp.public_key.clone()),
            decryption_private_key: None,
            s3_kms_key_id: None,
        };
        let s3 = super::super::uploader::build_s3_client(&base_cfg)
            .await
            .or_fail_with("s3 client");
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let runtime_no_key = CaptureRuntime {
            sink: std::sync::Arc::new(super::super::CaptureSink {
                tx: tx.clone(),
                dropped: std::sync::atomic::AtomicU64::new(0),
                exclude_users: HashSet::new(),
                max_response_bytes: 1024,
            }),
            tx: tx.clone(),
            config: base_cfg.clone(),
            s3: s3.clone(),
        };

        let err = runtime_no_key
            .list_records(CaptureRecordsQuery {
                user_id: None,
                request_id: None,
                model: None,
                from: Some("2026-08-06T00:00:00Z".into()),
                to: Some("2026-08-06T23:59:59Z".into()),
                limit: 10,
                cursor: None,
            })
            .await
            .err_or_fail();
        assert!(err.to_string().contains("SUPERGLUE_CAPTURE_PRIVATE_KEY"));

        let mut cfg_with_key = base_cfg;
        cfg_with_key.decryption_private_key = Some(kp.private_key);
        let runtime_with_key = CaptureRuntime {
            sink: std::sync::Arc::new(super::super::CaptureSink {
                tx: tx.clone(),
                dropped: std::sync::atomic::AtomicU64::new(0),
                exclude_users: HashSet::new(),
                max_response_bytes: 1024,
            }),
            tx,
            config: cfg_with_key,
            s3,
        };
        let list = runtime_with_key
            .list_records(CaptureRecordsQuery {
                user_id: None,
                request_id: None,
                model: None,
                from: Some("2026-08-06T00:00:00Z".into()),
                to: Some("2026-08-06T23:59:59Z".into()),
                limit: 10,
                cursor: None,
            })
            .await
            .or_fail();
        assert_eq!(list.records.len(), 1);
        assert_eq!(list.records[0].request_id, "req-enc-1");
    }
}
