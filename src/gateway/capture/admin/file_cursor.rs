use super::scan::{CaptureRecordHeader, hour_prefixes, parse_rfc3339};
use super::*;

pub(super) async fn collect_capture_files(
    s3: &S3Client,
    config: &super::super::CaptureConfig,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Vec<CaptureFile> {
    let mut files = list_spool_capture_files(&config.spool_dir).await;
    files.extend(list_s3_capture_files(s3, config, from, to).await);
    files.sort_by_key(|f| std::cmp::Reverse(f.modified()));
    files
}

pub(super) async fn list_spool_capture_files(spool_dir: &Path) -> Vec<CaptureFile> {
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

pub(super) async fn list_s3_capture_files(
    s3: &S3Client,
    config: &super::super::CaptureConfig,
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

pub(super) fn is_capture_object_name(name: &str) -> bool {
    name.ends_with(".ndjson.gz") || name.ends_with(".ndjson.gz.sgc1")
}

pub(super) fn is_spool_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_capture_object_name)
}

pub(super) fn encode_cursor_part(raw: &str) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw.as_bytes())
}

pub(super) fn decode_cursor_part(encoded: &str) -> Option<String> {
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encoded.as_bytes())
        .ok()?;
    String::from_utf8(bytes).ok()
}

pub(super) fn format_cursor(file: &CaptureFile, line_offset: u64) -> String {
    let kind = match file {
        CaptureFile::Spool { .. } => "spool",
        CaptureFile::S3 { .. } => "s3",
    };
    format!(
        "{CURSOR_VERSION}:{kind}:{}:{line_offset}",
        file.cursor_location()
    )
}

pub(super) fn parse_cursor(
    cursor: Option<&str>,
    files: &[CaptureFile],
) -> Result<ScanCursor, GatewayError> {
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

pub(super) fn header_to_summary(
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

pub(super) fn header_matches(record: &CaptureRecordHeader, filters: &RecordFilters<'_>) -> bool {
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

pub(super) fn ts_in_time_range(ts_start: &str, from: DateTime<Utc>, to: DateTime<Utc>) -> bool {
    match parse_rfc3339(ts_start) {
        Ok(ts) => ts >= from && ts <= to,
        Err(_) => true,
    }
}

pub(super) fn record_in_time_range(
    record: &CaptureRecord,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> bool {
    ts_in_time_range(&record.ts_start, from, to)
}

pub(super) async fn read_capture_file_lines(
    s3: &S3Client,
    config: &super::super::CaptureConfig,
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

pub(super) fn decode_gzip_lines(bytes: &[u8]) -> Result<Vec<String>, String> {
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
