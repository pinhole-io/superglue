use super::*;

impl RunRecorder {
    /// Build the per-call sink that appends loop steps to the store.
    ///
    /// `RUN_STARTED` carries [`options_snapshot`], so a crashed run can resume.
    pub fn transition_log(&self, options: &ChatOptions) -> TransitionLog {
        let store = Arc::clone(&self.store);
        let logged = Arc::clone(&self.logged);
        let options_json = options_snapshot(options);
        let store_batch = Arc::clone(&store);
        let logged_batch = Arc::clone(&logged);
        let options_json_batch = options_json.clone();
        TransitionLog::with_batch(
            move |note: TransitionNote| {
                let store = Arc::clone(&store);
                let logged = Arc::clone(&logged);
                let options_json = options_json.clone();
                Box::pin(async move {
                    let transition = transition_from_note(&logged, &options_json, note);
                    if let Err(error) = store.append(transition).await {
                        tracing::warn!("audit transition append failed: {error}");
                    }
                })
            },
            move |notes: Vec<TransitionNote>| {
                let store = Arc::clone(&store_batch);
                let logged = Arc::clone(&logged_batch);
                let options_json = options_json_batch.clone();
                Box::pin(async move {
                    let transitions: Vec<proto::WorkflowTransition> = notes
                        .into_iter()
                        .map(|note| transition_from_note(&logged, &options_json, note))
                        .collect();
                    if let Err(error) = store.append_batch(transitions).await {
                        tracing::warn!("audit transition batch append failed: {error}");
                    }
                })
            },
        )
    }

    pub async fn finish(
        &self,
        request_id: String,
        messages: Vec<proto::ChatMessage>,
        outcome: proto::CompletionOutcome,
        started_at_ms: i64,
        finished_at_ms: i64,
    ) {
        self.finish_with_metadata(
            request_id,
            messages,
            outcome,
            started_at_ms,
            finished_at_ms,
            FinishMetadata::default(),
        )
        .await;
    }

    /// Store a finished run.
    ///
    /// When the run used a [`TransitionLog`], append the messages the loop did not
    /// write and a `RUN_FINISHED` step before the record.
    pub async fn finish_with_metadata(
        &self,
        request_id: String,
        messages: Vec<proto::ChatMessage>,
        outcome: proto::CompletionOutcome,
        started_at_ms: i64,
        finished_at_ms: i64,
        meta: FinishMetadata,
    ) {
        let (events, process_events) = self.drain_buffers(&request_id).await;
        if let Some(logged) = set_logged(&self.logged, &request_id, None) {
            let tail = unlogged_tail(&messages, logged);
            let mut batch = Vec::with_capacity(tail.len() + 1);
            for message in tail {
                batch.push(proto::WorkflowTransition {
                    request_id: request_id.clone(),
                    kind: proto::WorkflowTransitionKind::MessageAppended as i32,
                    timestamp_ms: finished_at_ms,
                    message: Some(message.clone()),
                    ..Default::default()
                });
            }
            batch.push(proto::WorkflowTransition {
                request_id: request_id.clone(),
                kind: proto::WorkflowTransitionKind::RunFinished as i32,
                timestamp_ms: finished_at_ms,
                outcome: Some(outcome.clone()),
                previous_response_id: meta.previous_response_id.clone(),
                ..Default::default()
            });
            if let Err(error) = self.store.append_batch(batch).await {
                tracing::warn!("audit transition batch append failed: {error}");
            }
        }
        let record = proto::RunRecord {
            request_id,
            messages,
            hook_events: events,
            outcome: Some(outcome),
            started_at_ms,
            finished_at_ms,
            process_events,
            options_json: meta.options_json,
            model_used: meta.model_used,
            previous_response_id: meta.previous_response_id,
        };
        if let Err(error) = self.store.insert(record).await {
            tracing::warn!("audit record insert failed: {error}");
        }
    }

    /// Mark a run as failed and drop its buffered events.
    ///
    /// The steps already written stay in the store, so the run can resume.
    pub async fn record_failure(&self, request_id: &str, error_type: &str) {
        self.drain_buffers(request_id).await;
        if set_logged(&self.logged, request_id, None).is_some() {
            self.append_logged(proto::WorkflowTransition {
                request_id: request_id.to_string(),
                kind: proto::WorkflowTransitionKind::RunFailed as i32,
                timestamp_ms: now_ms(),
                error_type: Some(error_type.to_string()),
                ..Default::default()
            })
            .await;
        }
    }

    pub(super) async fn append_logged(&self, transition: proto::WorkflowTransition) {
        if let Err(error) = self.store.append(transition).await {
            tracing::warn!("audit transition append failed: {error}");
        }
    }

    pub(super) async fn drain_buffers(
        &self,
        request_id: &str,
    ) -> (Vec<proto::HookEvent>, Vec<proto::ProcessEvent>) {
        let events = {
            let mut guard = self.events.write().await;
            let mut events: Vec<_> = guard.remove("").unwrap_or_default().into();
            if !request_id.is_empty() {
                events.extend(guard.remove(request_id).unwrap_or_default());
                events.sort_by_key(|event| event.timestamp_ms);
            }
            events
        };
        let process_events = {
            let mut guard = self.process_events.write().await;
            guard.remove(request_id).unwrap_or_default().into()
        };
        (events, process_events)
    }

    pub async fn peek_events(&self) -> Vec<proto::HookEvent> {
        self.events
            .read()
            .await
            .values()
            .flat_map(|events| events.iter().cloned())
            .collect()
    }
}

#[async_trait]
impl HookHandler for RunRecorder {
    async fn execute(&self, ctx: HookContext) -> Result<HookContext, HookError> {
        let stage_name = match ctx.stage {
            HookStage::PreCompletion => "pre_completion",
            HookStage::PostCompletion => "post_completion",
            HookStage::PreTool => "pre_tool",
            HookStage::PostTool => "post_tool",
            HookStage::OnRetry => "on_retry",
            HookStage::PreBatchItem => "pre_batch_item",
            HookStage::PostBatchItem => "post_batch_item",
        };

        let request_id = ctx
            .metadata
            .get("request_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let metadata: std::collections::HashMap<String, String> = ctx
            .metadata
            .iter()
            .map(|(k, v)| {
                let s = v
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| v.to_string());
                (k.clone(), s)
            })
            .collect();

        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);

        let event = proto::HookEvent {
            stage: stage_name.to_string(),
            content: ctx.content.clone(),
            metadata,
            request_id,
            timestamp_ms,
        };

        let mut guard = self.events.write().await;
        let bucket = guard.entry(event.request_id.clone()).or_default();
        push_capped(bucket, event, self.max_hook_events);
        Ok(ctx)
    }
}

#[async_trait]
impl StatusSubscriber for RunRecorder {
    async fn on_event(&self, event: ProcessEvent) {
        self.record_process_event(event);
    }
}

/// Rebuild a run from ordered transitions.
///
/// Each `RUN_STARTED` restarts the transcript, because the loop writes the full
/// caller transcript after it. A resumed run therefore replaces the earlier attempt.
/// A trailing assistant message whose tool calls have no results is dropped.
/// The next completion runs that round again.
pub fn record_from_transitions(transitions: &[proto::WorkflowTransition]) -> proto::RunRecord {
    let mut request_id = String::new();
    let mut messages = Vec::new();
    let mut outcome = None;
    let mut started_at_ms = 0;
    let mut finished_at_ms = 0;
    let mut previous_response_id = None;
    let mut options_json = None;
    for transition in transitions {
        if !transition.request_id.is_empty() {
            request_id = transition.request_id.clone();
        }
        match proto::WorkflowTransitionKind::try_from(transition.kind) {
            Ok(proto::WorkflowTransitionKind::RunStarted) => {
                started_at_ms = transition.timestamp_ms;
                finished_at_ms = 0;
                messages.clear();
                outcome = None;
                if transition.options_json.is_some() {
                    options_json = transition.options_json.clone();
                }
            }
            Ok(proto::WorkflowTransitionKind::MessageAppended) => {
                if let Some(message) = &transition.message {
                    messages.push(message.clone());
                }
            }
            Ok(proto::WorkflowTransitionKind::RunFinished) => {
                outcome = transition.outcome.clone();
                finished_at_ms = transition.timestamp_ms;
                if transition.previous_response_id.is_some() {
                    previous_response_id = transition.previous_response_id.clone();
                }
            }
            _ => {}
        }
    }
    drop_incomplete_tool_round(&mut messages);
    proto::RunRecord {
        request_id,
        messages,
        hook_events: Vec::new(),
        outcome,
        started_at_ms,
        finished_at_ms,
        process_events: Vec::new(),
        options_json,
        model_used: None,
        previous_response_id,
    }
}

/// Write a record as steps, for a store that keeps only steps.
pub(crate) fn record_to_transitions(record: &proto::RunRecord) -> Vec<proto::WorkflowTransition> {
    let mut steps = Vec::with_capacity(record.messages.len() + 2);
    steps.push(proto::WorkflowTransition {
        request_id: record.request_id.clone(),
        kind: proto::WorkflowTransitionKind::RunStarted as i32,
        timestamp_ms: record.started_at_ms,
        options_json: record.options_json.clone(),
        ..Default::default()
    });
    steps.extend(
        record
            .messages
            .iter()
            .map(|message| proto::WorkflowTransition {
                request_id: record.request_id.clone(),
                kind: proto::WorkflowTransitionKind::MessageAppended as i32,
                timestamp_ms: record.started_at_ms,
                message: Some(message.clone()),
                ..Default::default()
            }),
    );
    if record.outcome.is_some() {
        steps.push(proto::WorkflowTransition {
            request_id: record.request_id.clone(),
            kind: proto::WorkflowTransitionKind::RunFinished as i32,
            timestamp_ms: record.finished_at_ms,
            outcome: record.outcome.clone(),
            previous_response_id: record.previous_response_id.clone(),
            ..Default::default()
        });
    }
    steps
}

pub(super) fn drop_incomplete_tool_round(messages: &mut Vec<proto::ChatMessage>) {
    let Some(index) = messages
        .iter()
        .rposition(|message| message.role == "assistant" && !message.tool_calls.is_empty())
    else {
        return;
    };
    let ids: Vec<String> = messages[index]
        .tool_calls
        .iter()
        .map(|call| call.id.clone())
        .filter(|id| !id.is_empty())
        .collect();
    if ids.is_empty() {
        return;
    }
    let complete = ids.iter().all(|id| {
        messages[index + 1..]
            .iter()
            .any(|message| message.tool_call_id.as_deref() == Some(id.as_str()))
    });
    if !complete {
        messages.truncate(index);
    }
}

/// Current Unix timestamp in milliseconds.
pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
