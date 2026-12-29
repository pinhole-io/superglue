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
