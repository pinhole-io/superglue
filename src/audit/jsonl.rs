//! Opt-in JSONL audit log. One file per request id.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use async_trait::async_trait;
use serde::Serialize;
use serde_json::Value;

use super::{AuditError, AuditStore, record_from_transitions, record_to_transitions};
use crate::proto;

/// Directory of `{request_id}.jsonl` step logs.
///
/// The file is the source of truth. The store keeps no records in memory and
/// never deletes files. The caller removes old files.
#[derive(Debug)]
pub struct JsonlRunStore {
    dir: PathBuf,
    seqs: Mutex<HashMap<String, u32>>,
}

impl JsonlRunStore {
    /// Create `dir` as mode `0700` when it is missing. Files are mode `0600`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, AuditError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
        }
        Ok(Self {
            dir,
            seqs: Mutex::new(HashMap::new()),
        })
    }

    /// Read `{dir}/{request_id}.jsonl` back into a record. This call blocks on file I/O.
    pub fn load(&self, request_id: &str) -> Result<proto::RunRecord, AuditError> {
        let transitions = read_transitions(&path_for(&self.dir, request_id)?)?;
        Ok(record_from_transitions(&transitions))
    }

    fn next_seq(&self, request_id: &str, kind: proto::WorkflowTransitionKind) -> u32 {
        let mut guard = self
            .seqs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match kind {
            proto::WorkflowTransitionKind::RunFinished
            | proto::WorkflowTransitionKind::RunFailed => guard.remove(request_id).unwrap_or(0),
            _ => {
                let seq = guard.entry(request_id.to_string()).or_insert(0);
                let current = *seq;
                *seq = current.saturating_add(1);
                current
            }
        }
    }
    fn assign_seqs(&self, transitions: &mut [proto::WorkflowTransition]) {
        let mut guard = self
            .seqs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for transition in transitions {
            let kind = proto::WorkflowTransitionKind::try_from(transition.kind)
                .unwrap_or(proto::WorkflowTransitionKind::RunStarted);
            transition.seq = match kind {
                proto::WorkflowTransitionKind::RunFinished
                | proto::WorkflowTransitionKind::RunFailed => {
                    guard.remove(&transition.request_id).unwrap_or(0)
                }
                _ => {
                    let seq = guard.entry(transition.request_id.clone()).or_insert(0);
                    let current = *seq;
                    *seq = current.saturating_add(1);
                    current
                }
            };
        }
    }
}

#[async_trait]
impl AuditStore for JsonlRunStore {
    async fn append(&self, mut transition: proto::WorkflowTransition) -> Result<(), AuditError> {
        let path = path_for(&self.dir, &transition.request_id)?;
        let kind = proto::WorkflowTransitionKind::try_from(transition.kind)
            .unwrap_or(proto::WorkflowTransitionKind::RunStarted);
        transition.seq = self.next_seq(&transition.request_id, kind);
        blocking(move || append_transitions(&path, std::slice::from_ref(&transition))).await
    }

    async fn append_batch(
        &self,
        mut transitions: Vec<proto::WorkflowTransition>,
    ) -> Result<(), AuditError> {
        let Some(first) = transitions.first() else {
            return Ok(());
        };
        let request_id = first.request_id.clone();
        let path = path_for(&self.dir, &request_id)?;
        if transitions.iter().any(|t| t.request_id != request_id) {
            for transition in transitions {
                self.append(transition).await?;
            }
            return Ok(());
        }
        self.assign_seqs(&mut transitions);
        blocking(move || append_transitions(&path, &transitions)).await
    }

    /// Write the record as steps when no step file exists yet.
    ///
    /// A run recorded through a transition log already has its file.
    async fn insert(&self, record: proto::RunRecord) -> Result<(), AuditError> {
        let path = path_for(&self.dir, &record.request_id)?;
        let transitions = record_to_transitions(&record);
        blocking(move || {
            if path.exists() {
                return Ok(());
            }
            append_transitions(&path, &transitions)
        })
        .await
    }

    async fn get(&self, request_id: &str) -> Option<proto::RunRecord> {
        let path = path_for(&self.dir, request_id).ok()?;
        let transitions = blocking(move || read_transitions(&path)).await.ok()?;
        if transitions.is_empty() {
            return None;
        }
        Some(record_from_transitions(&transitions))
    }

    async fn list(&self) -> Vec<proto::RunRecord> {
        let dir = self.dir.clone();
        blocking(move || Ok(list_records(&dir)))
            .await
            .unwrap_or_default()
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, AuditError> + Send + 'static,
) -> Result<T, AuditError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| AuditError::Io(std::io::Error::other(error)))?
}

fn list_records(dir: &Path) -> Vec<proto::RunRecord> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(request_id) = name.to_str().and_then(|name| name.strip_suffix(".jsonl")) else {
            continue;
        };
        let Ok(path) = path_for(dir, request_id) else {
            continue;
        };
        match read_transitions(&path) {
            Ok(transitions) if !transitions.is_empty() => {
                records.push(record_from_transitions(&transitions));
            }
            Ok(_) => {}
            Err(error) => tracing::warn!("skipping unreadable audit log: {error}"),
        }
    }
    records.sort_by_key(|record| record.started_at_ms);
    records
}

fn path_for(dir: &Path, request_id: &str) -> Result<PathBuf, AuditError> {
    validate_request_id(request_id)?;
    Ok(dir.join(format!("{request_id}.jsonl")))
}

/// Read every step. A bad final line is a torn write and is skipped.
/// A bad line before the end is corruption and fails the read.
fn read_transitions(path: &Path) -> Result<Vec<proto::WorkflowTransition>, AuditError> {
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut reader = BufReader::new(file);
    let mut transitions = Vec::new();
    let mut prev: Option<String> = None;
    let mut buf = String::new();
    loop {
        buf.clear();
        let read = reader.read_line(&mut buf)?;
        if read == 0 {
            break;
        }
        if buf.trim().is_empty() {
            continue;
        }
        if let Some(line) = prev.replace(std::mem::take(&mut buf)) {
            transitions.push(transition_from_json(&line)?);
        }
    }
    if let Some(last) = prev {
        match transition_from_json(&last) {
            Ok(transition) => transitions.push(transition),
            Err(error) => {
                tracing::warn!("skipping truncated audit line: {error}");
            }
        }
    }
    Ok(transitions)
}

fn append_transitions(
    path: &Path,
    transitions: &[proto::WorkflowTransition],
) -> Result<(), AuditError> {
    if transitions.is_empty() {
        return Ok(());
    }
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(path)?;
    let mut writer = BufWriter::new(file);
    for transition in transitions {
        serde_json::to_writer(&mut writer, &TransitionSer::from_proto(transition))?;
        writer.write_all(b"\n")?;
    }
    let file = writer
        .into_inner()
        .map_err(|err| AuditError::Io(err.into_error()))?;
    file.sync_all()?;
    Ok(())
}

fn validate_request_id(request_id: &str) -> Result<(), AuditError> {
    if !request_id.is_empty()
        && request_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
    {
        Ok(())
    } else {
        Err(AuditError::BadRequestId)
    }
}

#[derive(Serialize)]
struct TransitionSer<'a> {
    request_id: &'a str,
    seq: u32,
    kind: &'static str,
    timestamp_ms: i64,
    message: Option<MessageSer<'a>>,
    outcome: Option<OutcomeSer<'a>>,
    error_type: &'a Option<String>,
    previous_response_id: &'a Option<String>,
    options_json: &'a Option<String>,
}

impl<'a> TransitionSer<'a> {
    fn from_proto(transition: &'a proto::WorkflowTransition) -> Self {
        Self {
            request_id: &transition.request_id,
            seq: transition.seq,
            kind: kind_name(transition.kind),
            timestamp_ms: transition.timestamp_ms,
            message: transition.message.as_ref().map(MessageSer::from_proto),
            outcome: transition.outcome.as_ref().map(OutcomeSer::from_proto),
            error_type: &transition.error_type,
            previous_response_id: &transition.previous_response_id,
            options_json: &transition.options_json,
        }
    }
}

#[derive(Serialize)]
struct ToolCallSer<'a> {
    id: &'a str,
    kind: &'a str,
    name: Option<&'a str>,
    arguments: Option<&'a str>,
}

#[derive(Serialize)]
struct MessageSer<'a> {
    role: &'a str,
    content: &'a Option<String>,
    tool_calls: Vec<ToolCallSer<'a>>,
    tool_call_id: &'a Option<String>,
    name: &'a Option<String>,
    refusal: &'a Option<String>,
    provider_blocks_json: &'a Option<String>,
}

impl<'a> MessageSer<'a> {
    fn from_proto(message: &'a proto::ChatMessage) -> Self {
        Self {
            role: &message.role,
            content: &message.content,
            tool_calls: message
                .tool_calls
                .iter()
                .map(|call| ToolCallSer {
                    id: &call.id,
                    kind: &call.kind,
                    name: call.function.as_ref().map(|f| f.name.as_str()),
                    arguments: call.function.as_ref().map(|f| f.arguments.as_str()),
                })
                .collect(),
            tool_call_id: &message.tool_call_id,
            name: &message.name,
            refusal: &message.refusal,
            provider_blocks_json: &message.provider_blocks_json,
        }
    }
}

#[derive(Serialize)]
struct OutcomeSer<'a> {
    content: &'a Option<String>,
    rounds: u32,
    finish_reason: &'a Option<String>,
}

impl<'a> OutcomeSer<'a> {
    fn from_proto(outcome: &'a proto::CompletionOutcome) -> Self {
        Self {
            content: &outcome.content,
            rounds: outcome.rounds,
            finish_reason: &outcome.finish_reason,
        }
    }
}

fn transition_from_json(line: &str) -> Result<proto::WorkflowTransition, AuditError> {
    let value: Value = serde_json::from_str(line)?;
    let request_id = optional_string(&value, "request_id").unwrap_or_default();
    validate_request_id(&request_id)?;
    Ok(proto::WorkflowTransition {
        request_id,
        seq: value
            .get("seq")
            .and_then(Value::as_u64)
            .and_then(|seq| u32::try_from(seq).ok())
            .unwrap_or(0),
        kind: kind_from_name(value.get("kind").and_then(Value::as_str).unwrap_or("")),
        timestamp_ms: value
            .get("timestamp_ms")
            .and_then(Value::as_i64)
            .unwrap_or(0),
        message: value.get("message").and_then(message_from_json),
        process_event: None,
        outcome: value.get("outcome").and_then(outcome_from_json),
        error_type: optional_string(&value, "error_type"),
        previous_response_id: optional_string(&value, "previous_response_id"),
        options_json: optional_string(&value, "options_json"),
    })
}

fn optional_string(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_string)
}

fn kind_name(kind: i32) -> &'static str {
    match proto::WorkflowTransitionKind::try_from(kind) {
        Ok(proto::WorkflowTransitionKind::MessageAppended) => "message_appended",
        Ok(proto::WorkflowTransitionKind::LlmCallFinished) => "llm_call_finished",
        Ok(proto::WorkflowTransitionKind::ToolCallFinished) => "tool_call_finished",
        Ok(proto::WorkflowTransitionKind::RunFinished) => "run_finished",
        Ok(proto::WorkflowTransitionKind::RunFailed) => "run_failed",
        Ok(proto::WorkflowTransitionKind::RunStarted) | Err(_) => "run_started",
    }
}

fn kind_from_name(name: &str) -> i32 {
    let kind = match name {
        "message_appended" => proto::WorkflowTransitionKind::MessageAppended,
        "llm_call_finished" => proto::WorkflowTransitionKind::LlmCallFinished,
        "tool_call_finished" => proto::WorkflowTransitionKind::ToolCallFinished,
        "run_finished" => proto::WorkflowTransitionKind::RunFinished,
        "run_failed" => proto::WorkflowTransitionKind::RunFailed,
        _ => proto::WorkflowTransitionKind::RunStarted,
    };
    kind as i32
}

fn message_from_json(value: &Value) -> Option<proto::ChatMessage> {
    if value.is_null() {
        return None;
    }
    let tool_calls = value
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .map(|call| proto::ToolCall {
                    id: optional_string(call, "id").unwrap_or_default(),
                    kind: optional_string(call, "kind").unwrap_or_else(|| "function".to_string()),
                    function: Some(proto::FunctionCall {
                        name: optional_string(call, "name").unwrap_or_default(),
                        arguments: optional_string(call, "arguments")
                            .unwrap_or_else(|| "{}".to_string()),
                    }),
                })
                .collect()
        })
        .unwrap_or_default();
    Some(proto::ChatMessage {
        role: optional_string(value, "role").unwrap_or_default(),
        content: optional_string(value, "content"),
        tool_calls,
        tool_call_id: optional_string(value, "tool_call_id"),
        name: optional_string(value, "name"),
        refusal: optional_string(value, "refusal"),
        provider_blocks_json: optional_string(value, "provider_blocks_json"),
    })
}

fn outcome_from_json(value: &Value) -> Option<proto::CompletionOutcome> {
    if value.is_null() {
        return None;
    }
    Some(proto::CompletionOutcome {
        content: optional_string(value, "content"),
        rounds: value
            .get("rounds")
            .and_then(Value::as_u64)
            .and_then(|rounds| u32::try_from(rounds).ok())
            .unwrap_or(0),
        usage: None,
        finish_reason: optional_string(value, "finish_reason"),
    })
}

#[cfg(test)]
mod tests {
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
}
