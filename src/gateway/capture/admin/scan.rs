use super::file_cursor::{format_cursor, header_matches, header_to_summary, is_spool_file};
use super::*;

pub(super) async fn pending_spool_stats(spool_dir: &Path) -> (u64, u64) {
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

pub(super) fn parse_time_range(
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

pub(super) fn parse_rfc3339(raw: &str) -> Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| format!("invalid RFC3339 timestamp: {e}"))
}

pub(super) fn hour_prefixes(
    s3_prefix: &str,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Vec<String> {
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

#[derive(Debug, Deserialize)]
pub(super) struct CaptureRecordHeader {
    pub(super) request_id: String,
    pub(super) ts_start: String,
    pub(super) duration_ms: u64,
    pub(super) user_id: String,
    pub(super) key_id: Option<String>,
    pub(super) api: CaptureApi,
    pub(super) model_requested: String,
    pub(super) model_resolved: Option<String>,
    pub(super) stream: bool,
    pub(super) sse_truncated: bool,
    pub(super) usage: Option<CaptureUsage>,
    pub(super) cost_usd: Option<f64>,
    pub(super) error: Option<String>,
}

pub(super) async fn scan_records(
    s3: &S3Client,
    config: &super::super::CaptureConfig,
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
