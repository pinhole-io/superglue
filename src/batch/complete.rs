use super::*;

// ---------------------------------------------------------------------------
// Core function
// ---------------------------------------------------------------------------

/// Run many prompts concurrently, sharing a single `HttpClient` and `ToolRegistry`.
///
/// At most `config.max_concurrent` requests are in flight at any time.
/// The `options` passed here act as defaults; per-request `system_prompt` overrides
/// [`ChatOptions::system_prompt`] when set.
///
/// # Errors
///
/// Only returns `Err` when [`ErrorStrategy::FailFast`] is configured and a
/// request fails. Otherwise errors are captured per-item in [`BatchResult`].
pub async fn batch_complete(
    http: Arc<HttpClient>,
    registry: Arc<ToolRegistry>,
    hooks: Arc<HookRegistry>,
    guardrails: Arc<GuardrailRegistry>,
    mut requests: Vec<BatchRequest>,
    options: &ChatOptions,
    config: BatchConfig,
) -> Result<BatchResponse, BatchError> {
    let batch_start = Instant::now();
    let total_requests = requests.len();

    if total_requests == 0 {
        return Ok(BatchResponse {
            results: vec![],
            total_requests: 0,
            successful: 0,
            failed: 0,
            elapsed_secs: 0.0,
            total_usage: None,
        });
    }

    // Assign IDs to any request that doesn't already have one.
    for (i, req) in requests.iter_mut().enumerate() {
        if req.id.is_none() {
            req.id = Some(format!("batch-{i}"));
        }
    }

    // If per-batch timeout overrides are set, derive a new HttpClient for this batch.
    // The derived client inherits retry policy and QPS limiter from the parent.
    let http: Arc<HttpClient> = if config.timeout.is_some() || config.connect_timeout.is_some() {
        let t = config.timeout.unwrap_or(http.config.timeout);
        let ct = config
            .connect_timeout
            .unwrap_or(http.config.connect_timeout);
        Arc::new(
            http.clone_with_timeouts(t, ct)
                .map_err(|e| BatchError::Internal(e.to_string()))?,
        )
    } else {
        Arc::clone(&http)
    };

    metrics::histogram!(crate::telemetry::metrics::BATCH_SIZE).record(total_requests as f64);

    let max_concurrent = config.max_concurrent.max(1);
    let base_options = Arc::new(options.clone());
    let error_strategy = config.error_strategy.clone();

    info!(
        total_requests,
        model = %options.model,
        error_strategy = ?error_strategy,
        max_concurrent,
        "batch_complete started"
    );
    let cancel_token = config.cancel.clone();
    let has_pre_batch_hook = !hooks.is_empty_for(&HookStage::PreBatchItem).await;
    let has_post_batch_hook = !hooks.is_empty_for(&HookStage::PostBatchItem).await;

    let mut stream =
        futures_util::stream::iter(requests.into_iter().enumerate().map(|(idx, request)| {
            let http = Arc::clone(&http);
            let registry = Arc::clone(&registry);
            let hooks = Arc::clone(&hooks);
            let guardrails = Arc::clone(&guardrails);
            let base_options = Arc::clone(&base_options);
            let cancel_token = cancel_token.clone();

            async move {
                let mut opts = (*base_options).clone();

                if let Some(sp) = request.system_prompt {
                    opts.system_prompt = Some(sp);
                }

                let id = request.id.unwrap_or_else(|| format!("batch-{idx}"));
                let prompt = request.prompt;
                let metadata = request.metadata;
                let messages = request.messages;
                if let Some(format) = request.response_format {
                    opts.response_format = Some(format);
                }

                // Wire the batch item's id as the request_id for correlation.
                opts.request_id = Some(id.clone());
                // Propagate the batch-level cancellation token into each per-item options.
                if let Some(ref token) = cancel_token {
                    opts.cancel = Some(token.child_token());
                }

                let item_start = Instant::now();

                // --- PreBatchItem hook (observation only) ---
                if has_pre_batch_hook {
                    let _ = hooks
                        .run(
                            HookStage::PreBatchItem,
                            HookContext::with_meta(
                                HookStage::PreBatchItem,
                                &prompt,
                                "id",
                                id.as_str(),
                            ),
                        )
                        .await;
                }

                let messages = messages.unwrap_or_else(|| vec![ChatMessage::text("user", prompt)]);
                let outcome =
                    complete_with_tools(&http, &registry, &hooks, &guardrails, messages, &opts)
                        .await;

                let elapsed_secs = item_start.elapsed().as_secs_f64();

                let result = match outcome {
                    Ok(out) => {
                        if has_post_batch_hook {
                            let content_str = out.content.as_deref().unwrap_or("");
                            let _ = hooks
                                .run(
                                    HookStage::PostBatchItem,
                                    HookContext::with_meta(
                                        HookStage::PostBatchItem,
                                        content_str,
                                        "id",
                                        id.as_str(),
                                    ),
                                )
                                .await;
                        }
                        BatchResult {
                            id,
                            success: true,
                            content: out.content,
                            error: None,
                            rounds: out.rounds,
                            usage: out.usage,
                            elapsed_secs,
                            metadata,
                        }
                    }
                    Err(e) => {
                        let err_str = e.to_string();
                        if has_post_batch_hook {
                            let _ = hooks
                                .run(
                                    HookStage::PostBatchItem,
                                    HookContext::with_meta(
                                        HookStage::PostBatchItem,
                                        &err_str,
                                        "id",
                                        id.as_str(),
                                    ),
                                )
                                .await;
                        }
                        BatchResult {
                            id,
                            success: false,
                            content: None,
                            error: Some(err_str),
                            rounds: 0,
                            usage: None,
                            elapsed_secs,
                            metadata,
                        }
                    }
                };

                TaskOutcome { idx, result }
            }
        }))
        .buffer_unordered(max_concurrent);

    // Collect results as tasks complete, in whatever order they finish.
    let mut indexed: Vec<(usize, BatchResult)> = Vec::with_capacity(total_requests);

    loop {
        let next = if let Some(ref token) = cancel_token {
            tokio::select! {
                biased;
                _ = token.cancelled() => {
                    drop(stream);
                    return Err(BatchError::Cancelled);
                }
                joined = stream.next() => joined,
            }
        } else {
            stream.next().await
        };

        let Some(TaskOutcome { idx, result }) = next else {
            break;
        };

        // FailFast: propagate immediately, cancelling remaining tasks implicitly.
        if !result.success && error_strategy == ErrorStrategy::FailFast {
            drop(stream);
            return Err(BatchError::FailFast {
                id: result.id,
                message: result.error.unwrap_or_else(|| "unknown error".into()),
            });
        }

        indexed.push((idx, result));
    }

    // Restore original input order.
    indexed.sort_by_key(|(idx, _)| *idx);
    let mut all_results: Vec<BatchResult> = indexed.into_iter().map(|(_, r)| r).collect();

    // Apply Skip: remove failures from the output.
    if error_strategy == ErrorStrategy::Skip {
        all_results.retain(|r| r.success);
    }

    let successful = all_results.iter().filter(|r| r.success).count();
    let failed = all_results.iter().filter(|r| !r.success).count();

    // Aggregate token usage.
    let total_usage = aggregate_usage(all_results.iter().filter_map(|r| r.usage.as_ref()));

    let elapsed_secs = batch_start.elapsed().as_secs_f64();
    metrics::histogram!(crate::telemetry::metrics::BATCH_DURATION_MS).record(elapsed_secs * 1000.0);

    info!(
        total_requests,
        successful,
        failed,
        elapsed_secs,
        model = %options.model,
        "batch_complete finished"
    );

    Ok(BatchResponse {
        results: all_results,
        total_requests,
        successful,
        failed,
        elapsed_secs,
        total_usage,
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub(super) fn aggregate_usage<'a>(
    iter: impl Iterator<Item = &'a proto::Usage>,
) -> Option<proto::Usage> {
    let mut any = false;
    let mut prompt = 0u32;
    let mut completion = 0u32;
    let mut total = 0u32;
    for u in iter {
        any = true;
        prompt += u.prompt_tokens;
        completion += u.completion_tokens;
        total += u.total_tokens;
    }
    if any {
        Some(proto::Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: total,
            cached_tokens: None,
            reasoning_tokens: None,
            cost_usd: None,
        })
    } else {
        None
    }
}
