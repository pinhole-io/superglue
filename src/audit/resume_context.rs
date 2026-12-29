use super::*;

impl RunRecorder {
    pub fn new(store: Arc<dyn AuditStore>) -> Self {
        Self::with_caps(store, Some(10_000), Some(10_000))
    }

    pub fn with_caps(
        store: Arc<dyn AuditStore>,
        max_hook_events: Option<usize>,
        max_process_events: Option<usize>,
    ) -> Self {
        RunRecorder {
            store,
            max_hook_events,
            max_process_events,
            events: RwLock::new(HashMap::new()),
            process_events: RwLock::new(HashMap::new()),
            logged: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn store(&self) -> Arc<dyn AuditStore> {
        Arc::clone(&self.store)
    }

    pub fn all_stages() -> Vec<HookStage> {
        vec![
            HookStage::PreCompletion,
            HookStage::PostCompletion,
            HookStage::PreTool,
            HookStage::PostTool,
            HookStage::OnRetry,
            HookStage::PreBatchItem,
            HookStage::PostBatchItem,
        ]
    }
}

// ---------------------------------------------------------------------------
// Resume helpers
// ---------------------------------------------------------------------------

/// Restored run state for continuing a recorded chat or Responses run.
#[derive(Debug, Clone)]
pub struct ResumeContext {
    pub options: ChatOptions,
    pub messages: Vec<ChatMessage>,
    pub previous_response_id: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ResumeError {
    #[error("run record missing stored options")]
    MissingOptions,
    #[error("failed to parse stored options: {0}")]
    InvalidOptions(String),
}
