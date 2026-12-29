use proptest::prelude::*;

use super::*;
use crate::fixture::Fixture as _;

fn request_id() -> impl Strategy<Value = String> {
    prop_oneof![
        any::<String>(),
        "[A-Za-z0-9_-]{0,32}",
        "[a-z0-9_./\\\\-]{0,16}",
    ]
}

proptest! {
    #[test]
    fn accepted_request_id_uses_only_safe_characters(id in request_id()) {
        let safe = !id.is_empty()
            && id.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte));
        prop_assert_eq!(validate_request_id(&id).is_ok(), safe);
    }

    #[test]
    fn request_path_stays_inside_audit_dir(id in request_id()) {
        let dir = Path::new("/srv/audit");
        match path_for(dir, &id) {
            Ok(path) => {
                prop_assert_eq!(path.parent(), Some(dir));
                let file_name = format!("{id}.jsonl");
                prop_assert_eq!(
                    path.file_name().and_then(|name| name.to_str()),
                    Some(file_name.as_str())
                );
            }
            Err(error) => prop_assert!(matches!(error, AuditError::BadRequestId)),
        }
    }

    #[test]
    fn transition_round_trips(
        id in "[A-Za-z0-9_-]{1,16}",
        seq in any::<u32>(),
        kind in 0i32..=5,
        timestamp_ms in any::<i64>(),
    ) {
        let transition = proto::WorkflowTransition {
            request_id: id,
            seq,
            kind,
            timestamp_ms,
            ..Default::default()
        };
        let line = serde_json::to_string(&TransitionSer::from_proto(&transition)).or_fail();
        prop_assert_eq!(transition_from_json(&line).or_fail(), transition);
    }
}

fn step(request_id: &str, kind: proto::WorkflowTransitionKind) -> proto::WorkflowTransition {
    proto::WorkflowTransition {
        request_id: request_id.into(),
        kind: kind as i32,
        ..Default::default()
    }
}

fn seqs(dir: &Path, request_id: &str) -> Vec<u32> {
    read_transitions(&path_for(dir, request_id).or_fail())
        .or_fail()
        .iter()
        .map(|transition| transition.seq)
        .collect()
}

#[test]
fn full_transition_round_trips() {
    let transition = proto::WorkflowTransition {
        request_id: "run-1".into(),
        seq: 4,
        kind: proto::WorkflowTransitionKind::RunFinished as i32,
        timestamp_ms: 99,
        message: Some(proto::ChatMessage {
            role: "assistant".into(),
            content: Some("hello".into()),
            tool_calls: vec![proto::ToolCall {
                id: "call-1".into(),
                kind: "function".into(),
                function: Some(proto::FunctionCall {
                    name: "lookup".into(),
                    arguments: r#"{"q":1}"#.into(),
                }),
            }],
            tool_call_id: Some("call-0".into()),
            name: Some("lookup".into()),
            refusal: Some("no".into()),
            provider_blocks_json: Some("[]".into()),
        }),
        process_event: None,
        outcome: Some(proto::CompletionOutcome {
            content: Some("done".into()),
            rounds: 2,
            usage: None,
            finish_reason: Some("stop".into()),
        }),
        error_type: Some("none".into()),
        previous_response_id: Some("resp-1".into()),
        options_json: Some("{}".into()),
    };
    let line = serde_json::to_string(&TransitionSer::from_proto(&transition)).or_fail();
    assert_eq!(transition_from_json(&line).or_fail(), transition);
}

#[tokio::test]
async fn seq_counts_up_and_restarts_after_terminal_step() {
    type Kind = proto::WorkflowTransitionKind;
    let dir = tempfile::tempdir().or_fail();
    let store = JsonlRunStore::open(dir.path()).or_fail();
    let run = [
        Kind::RunStarted,
        Kind::MessageAppended,
        Kind::RunFinished,
        Kind::RunStarted,
        Kind::RunFailed,
        Kind::RunStarted,
    ];

    for kind in run {
        store.append(step("single", kind)).await.or_fail();
    }
    store
        .append_batch(run.iter().map(|&kind| step("batch", kind)).collect())
        .await
        .or_fail();

    let expected = [0, 1, 2, 0, 1, 0];
    assert_eq!(seqs(dir.path(), "single"), expected);
    assert_eq!(seqs(dir.path(), "batch"), expected);
    assert_eq!(store.load("batch").or_fail().request_id, "batch");
}

#[tokio::test]
async fn mixed_batch_writes_each_request_file() {
    let dir = tempfile::tempdir().or_fail();
    let store = JsonlRunStore::open(dir.path()).or_fail();
    let kind = proto::WorkflowTransitionKind::RunStarted;
    store
        .append_batch(vec![step("a", kind), step("b", kind), step("a", kind)])
        .await
        .or_fail();
    assert_eq!(seqs(dir.path(), "a"), [0, 1]);
    assert_eq!(seqs(dir.path(), "b"), [0]);
}

#[tokio::test]
async fn list_skips_empty_and_foreign_files() {
    let dir = tempfile::tempdir().or_fail();
    let store = JsonlRunStore::open(dir.path()).or_fail();
    fs::write(dir.path().join("empty.jsonl"), "\n").or_fail();
    fs::write(dir.path().join("bad name.jsonl"), "{}\n").or_fail();
    fs::write(dir.path().join("notes.txt"), "text").or_fail();
    store
        .append(step("run", proto::WorkflowTransitionKind::RunStarted))
        .await
        .or_fail();
    let listed = store.list().await;
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].request_id, "run");
    assert!(store.get("empty").await.is_none());
}

#[test]
fn read_transitions_separates_missing_and_unreadable_files() {
    let dir = tempfile::tempdir().or_fail();
    assert!(
        read_transitions(&dir.path().join("missing.jsonl"))
            .or_fail()
            .is_empty()
    );
    let file = dir.path().join("file");
    fs::write(&file, "x").or_fail();
    assert!(read_transitions(&file.join("child.jsonl")).is_err());
}
