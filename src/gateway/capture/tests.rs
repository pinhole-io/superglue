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
