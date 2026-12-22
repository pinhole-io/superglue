//! Opt-in sink for replayable tool-loop steps.

use std::fmt;
use std::sync::Arc;

use futures_util::future::BoxFuture;

use crate::openai::ChatMessage;

/// One step the unary tool loop reports. The audit recorder writes the terminal steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionKind {
    RunStarted,
    MessageAppended,
}

/// A step handed to the audit log.
#[derive(Debug, Clone)]
pub struct TransitionNote {
    pub request_id: String,
    pub kind: TransitionKind,
    pub message: Option<ChatMessage>,
}

type RecordFn = dyn Fn(TransitionNote) -> BoxFuture<'static, ()> + Send + Sync;
type RecordBatchFn = dyn Fn(Vec<TransitionNote>) -> BoxFuture<'static, ()> + Send + Sync;

/// Opt-in sink for replayable tool-loop steps.
///
/// The loop awaits each note, so notes for one run arrive in order.
/// The sink logs an append failure. The completion still returns.
#[derive(Clone)]
pub struct TransitionLog {
    record: Arc<RecordFn>,
    record_batch: Option<Arc<RecordBatchFn>>,
}

impl TransitionLog {
    pub fn new(
        record: impl Fn(TransitionNote) -> BoxFuture<'static, ()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            record: Arc::new(record),
            record_batch: None,
        }
    }

    pub fn with_batch(
        record: impl Fn(TransitionNote) -> BoxFuture<'static, ()> + Send + Sync + 'static,
        record_batch: impl Fn(Vec<TransitionNote>) -> BoxFuture<'static, ()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            record: Arc::new(record),
            record_batch: Some(Arc::new(record_batch)),
        }
    }

    pub async fn record(&self, note: TransitionNote) {
        (self.record)(note).await;
    }

    pub async fn record_batch(&self, notes: Vec<TransitionNote>) {
        if notes.is_empty() {
            return;
        }
        if let Some(batch) = &self.record_batch {
            batch(notes).await;
        } else {
            for item in notes {
                (self.record)(item).await;
            }
        }
    }
}

impl fmt::Debug for TransitionLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TransitionLog(..)")
    }
}

/// Record `RunStarted` followed by one `MessageAppended` per message.
pub(crate) async fn emit_start(
    log: Option<&TransitionLog>,
    request_id: &str,
    messages: &[ChatMessage],
) {
    let Some(log) = log else {
        return;
    };
    let mut notes = Vec::with_capacity(1 + messages.len());
    notes.push(note(request_id, TransitionKind::RunStarted, None));
    for message in messages {
        notes.push(note(
            request_id,
            TransitionKind::MessageAppended,
            Some(message.clone()),
        ));
    }
    log.record_batch(notes).await;
}

/// Record one `MessageAppended` per message, in order.
pub(crate) async fn emit_messages(
    log: Option<&TransitionLog>,
    request_id: &str,
    messages: &[ChatMessage],
) {
    let Some(log) = log else {
        return;
    };
    if messages.is_empty() {
        return;
    }
    let notes = messages
        .iter()
        .map(|message| {
            note(
                request_id,
                TransitionKind::MessageAppended,
                Some(message.clone()),
            )
        })
        .collect();
    log.record_batch(notes).await;
}

fn note(request_id: &str, kind: TransitionKind, message: Option<ChatMessage>) -> TransitionNote {
    TransitionNote {
        request_id: request_id.to_string(),
        kind,
        message,
    }
}
