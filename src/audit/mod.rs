//! Audit trail for superglue runs and resume helpers.
//!
//! [`MemoryRunStore`] keeps records in memory. [`JsonlRunStore`] appends one JSON
//! object per step under a caller-supplied directory.

mod jsonl;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::RwLock;

pub use jsonl::JsonlRunStore;

use crate::chat::{
    ChatOptions, CompletionOutcome, TransitionKind, TransitionLog, TransitionNote,
    complete_with_tools,
};
use crate::events::{ProcessEvent, ProcessEventKind, StatusSubscriber};
use crate::hooks::{HookContext, HookError, HookHandler, HookStage};
use crate::http::HttpClient;
use crate::openai::ChatMessage;
use crate::proto;
use crate::responses;

mod chat_proto;
mod resume_context;
mod resume_json;
mod transition_finish;

pub use chat_proto::{
    chat_message_to_proto, completion_outcome_to_proto, response_outcome_to_proto, resume_chat,
};
pub use resume_context::{ResumeContext, ResumeError};
pub use resume_json::{
    export_record_json, import_record_json, options_snapshot, resume_context_from_record,
    resume_response,
};
pub(crate) use transition_finish::record_to_transitions;
pub use transition_finish::{now_ms, record_from_transitions};

// ---------------------------------------------------------------------------
// AuditStore
// ---------------------------------------------------------------------------

/// Failure while writing or reading an audit log.
///
/// Messages never include record bodies.
#[derive(Debug, thiserror::Error)]
pub enum AuditError {
    #[error("request id is not a safe file name")]
    BadRequestId,
    #[error("audit log lock poisoned")]
    Poisoned,
    #[error("audit log io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("audit log json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Persistence for run records and replayable steps.
#[async_trait]
pub trait AuditStore: Send + Sync + std::fmt::Debug {
    /// Append one step. The store assigns `seq`.
    async fn append(&self, transition: proto::WorkflowTransition) -> Result<(), AuditError>;

    /// Append a batch of steps in order.
    async fn append_batch(
        &self,
        transitions: Vec<proto::WorkflowTransition>,
    ) -> Result<(), AuditError> {
        for transition in transitions {
            self.append(transition).await?;
        }
        Ok(())
    }

    /// Store a finished run record.
    async fn insert(&self, record: proto::RunRecord) -> Result<(), AuditError>;

    /// Return a finished record, or the fold of steps written so far.
    async fn get(&self, request_id: &str) -> Option<proto::RunRecord>;

    /// List known records.
    async fn list(&self) -> Vec<proto::RunRecord>;
}

/// Unfinished runs a [`MemoryRunStore`] keeps when it has no capacity cap.
const MAX_PARTIAL_RUNS: usize = 1024;

#[derive(Debug, Default)]
struct PartialRuns {
    by_id: HashMap<String, Vec<proto::WorkflowTransition>>,
    order: VecDeque<String>,
}

impl PartialRuns {
    fn remove(&mut self, request_id: &str) {
        if self.by_id.remove(request_id).is_some() {
            self.order.retain(|id| id != request_id);
        }
    }
}

#[derive(Debug, Default)]
struct StoredRecords {
    by_id: HashMap<String, proto::RunRecord>,
    order: VecDeque<String>,
}

/// In-memory store of completed run records and the steps of unfinished runs.
#[derive(Debug)]
pub struct MemoryRunStore {
    records: RwLock<StoredRecords>,
    partial: RwLock<PartialRuns>,
    max_capacity: Option<usize>,
}

impl MemoryRunStore {
    pub fn new(max_capacity: Option<usize>) -> Self {
        MemoryRunStore {
            records: RwLock::new(StoredRecords::default()),
            partial: RwLock::new(PartialRuns::default()),
            max_capacity,
        }
    }

    pub async fn clear(&self) {
        *self.records.write().await = StoredRecords::default();
        *self.partial.write().await = PartialRuns::default();
    }

    pub async fn len(&self) -> usize {
        self.records.read().await.by_id.len()
    }

    pub async fn is_empty(&self) -> bool {
        self.records.read().await.by_id.is_empty()
    }
}

#[async_trait]
impl AuditStore for MemoryRunStore {
    async fn append(&self, mut transition: proto::WorkflowTransition) -> Result<(), AuditError> {
        let cap = self.max_capacity.unwrap_or(MAX_PARTIAL_RUNS).max(1);
        let mut partial = self.partial.write().await;
        if !partial.by_id.contains_key(&transition.request_id) {
            while partial.order.len() >= cap {
                if let Some(oldest) = partial.order.pop_front() {
                    partial.by_id.remove(&oldest);
                }
            }
            partial.order.push_back(transition.request_id.clone());
        }
        let steps = partial
            .by_id
            .entry(transition.request_id.clone())
            .or_default();
        transition.seq = u32::try_from(steps.len()).unwrap_or(u32::MAX);
        steps.push(transition);
        Ok(())
    }

    async fn append_batch(
        &self,
        transitions: Vec<proto::WorkflowTransition>,
    ) -> Result<(), AuditError> {
        if transitions.is_empty() {
            return Ok(());
        }
        let cap = self.max_capacity.unwrap_or(MAX_PARTIAL_RUNS).max(1);
        let mut partial = self.partial.write().await;
        for mut transition in transitions {
            if !partial.by_id.contains_key(&transition.request_id) {
                while partial.order.len() >= cap {
                    if let Some(oldest) = partial.order.pop_front() {
                        partial.by_id.remove(&oldest);
                    }
                }
                partial.order.push_back(transition.request_id.clone());
            }
            let steps = partial
                .by_id
                .entry(transition.request_id.clone())
                .or_default();
            transition.seq = u32::try_from(steps.len()).unwrap_or(u32::MAX);
            steps.push(transition);
        }
        Ok(())
    }

    async fn insert(&self, record: proto::RunRecord) -> Result<(), AuditError> {
        self.partial.write().await.remove(&record.request_id);
        let mut stored = self.records.write().await;
        if !stored.by_id.contains_key(&record.request_id) {
            if let Some(cap) = self.max_capacity {
                while stored.by_id.len() >= cap {
                    let Some(oldest) = stored.order.pop_front() else {
                        break;
                    };
                    stored.by_id.remove(&oldest);
                }
            }
            stored.order.push_back(record.request_id.clone());
        }
        stored.by_id.insert(record.request_id.clone(), record);
        Ok(())
    }

    async fn get(&self, request_id: &str) -> Option<proto::RunRecord> {
        {
            let stored = self.records.read().await;
            if let Some(record) = stored.by_id.get(request_id) {
                return Some(record.clone());
            }
        }
        let partial = self.partial.read().await;
        partial
            .by_id
            .get(request_id)
            .map(|steps| record_from_transitions(steps))
    }

    async fn list(&self) -> Vec<proto::RunRecord> {
        let stored = self.records.read().await;
        stored
            .order
            .iter()
            .filter_map(|id| stored.by_id.get(id).cloned())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// RunRecorder
// ---------------------------------------------------------------------------

/// Optional metadata stored alongside a finished run.
#[derive(Debug, Clone, Default)]
pub struct FinishMetadata {
    pub options_json: Option<String>,
    pub model_used: Option<String>,
    pub previous_response_id: Option<String>,
}

/// Accumulates hook and process events for a run.
///
/// Buffers are keyed by `request_id`. Hook events without a request id share one
/// bucket that the next finished run drains.
pub struct RunRecorder {
    store: Arc<dyn AuditStore>,
    max_hook_events: Option<usize>,
    max_process_events: Option<usize>,
    events: RwLock<HashMap<String, VecDeque<proto::HookEvent>>>,
    process_events: RwLock<HashMap<String, VecDeque<proto::ProcessEvent>>>,
    /// Messages each live run has appended through its [`TransitionLog`].
    logged: Arc<Mutex<HashMap<String, usize>>>,
}

fn push_capped<T>(deque: &mut VecDeque<T>, item: T, cap: Option<usize>) {
    if let Some(max) = cap {
        while deque.len() >= max {
            deque.pop_front();
        }
    }
    deque.push_back(item);
}

/// Set or clear the logged-message count for a run. Returns the previous count.
fn transition_from_note(
    logged: &Mutex<HashMap<String, usize>>,
    options_json: &str,
    note: TransitionNote,
) -> proto::WorkflowTransition {
    let kind = match note.kind {
        TransitionKind::RunStarted => {
            set_logged(logged, &note.request_id, Some(0));
            proto::WorkflowTransitionKind::RunStarted
        }
        TransitionKind::MessageAppended => {
            bump_logged(logged, &note.request_id);
            proto::WorkflowTransitionKind::MessageAppended
        }
    };
    proto::WorkflowTransition {
        request_id: note.request_id,
        kind: kind as i32,
        timestamp_ms: now_ms(),
        message: note.message.as_ref().map(chat_message_to_proto),
        options_json: (kind == proto::WorkflowTransitionKind::RunStarted)
            .then(|| options_json.to_string()),
        ..Default::default()
    }
}

fn set_logged(
    logged: &Mutex<HashMap<String, usize>>,
    request_id: &str,
    value: Option<usize>,
) -> Option<usize> {
    let mut guard = logged
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match value {
        Some(count) => guard.insert(request_id.to_string(), count),
        None => guard.remove(request_id),
    }
}

fn bump_logged(logged: &Mutex<HashMap<String, usize>>, request_id: &str) {
    let mut guard = logged
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(count) = guard.get_mut(request_id) {
        *count += 1;
    }
}

/// Messages of a finished run that the loop did not append.
///
/// Context summarization can shorten the final transcript below the logged count.
/// The final assistant reply is then the only new message.
fn unlogged_tail(messages: &[proto::ChatMessage], logged: usize) -> &[proto::ChatMessage] {
    if logged <= messages.len() {
        return &messages[logged..];
    }
    match messages.last() {
        Some(last) if last.role == "assistant" && last.tool_calls.is_empty() => {
            std::slice::from_ref(last)
        }
        _ => &[],
    }
}

fn process_kind_to_proto(kind: ProcessEventKind) -> proto::ProcessEventKind {
    match kind {
        ProcessEventKind::LlmCallStart => proto::ProcessEventKind::LlmCallStart,
        ProcessEventKind::LlmCallEnd => proto::ProcessEventKind::LlmCallEnd,
        ProcessEventKind::LlmCallError => proto::ProcessEventKind::LlmCallError,
        ProcessEventKind::ToolCallStart => proto::ProcessEventKind::ToolCallStart,
        ProcessEventKind::ToolCallEnd => proto::ProcessEventKind::ToolCallEnd,
        ProcessEventKind::ToolRoute => proto::ProcessEventKind::ToolRoute,
        ProcessEventKind::ReasoningDelta => proto::ProcessEventKind::ReasoningDelta,
        ProcessEventKind::VoiceSessionStart => proto::ProcessEventKind::VoiceSessionStart,
        ProcessEventKind::VoiceSessionEnd => proto::ProcessEventKind::VoiceSessionEnd,
        ProcessEventKind::VoiceFunctionCall => proto::ProcessEventKind::VoiceFunctionCall,
    }
}
