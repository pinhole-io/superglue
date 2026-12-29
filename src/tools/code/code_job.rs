use super::*;

pub(super) fn finish_code(
    result: Result<Result<Value, String>, oneshot::error::RecvError>,
    calls: Vec<Value>,
    logs: Vec<String>,
    max_output_chars: usize,
) -> Result<Value, ToolInvokeError> {
    let mut payload = match result {
        Ok(Ok(value)) => {
            if max_output_chars > 0 {
                let serialized_chars = serde_json::to_string(&value)
                    .map(|s| s.chars().count())
                    .unwrap_or(0);
                if serialized_chars > max_output_chars {
                    json!({
                        "ok": false,
                        "error": format!(
                            "code result exceeds max_output_chars ({max_output_chars}); filter or aggregate data in JavaScript before returning"
                        ),
                        "calls": calls,
                    })
                } else {
                    json!({
                        "ok": true,
                        "result": value,
                        "calls": calls,
                    })
                }
            } else {
                json!({
                    "ok": true,
                    "result": value,
                    "calls": calls,
                })
            }
        }
        Ok(Err(message)) => json!({
            "ok": false,
            "error": message,
            "calls": calls,
        }),
        Err(_) => {
            return Err(ToolInvokeError::handler(
                "code execution worker ended unexpectedly",
                Some("worker".into()),
            ));
        }
    };
    if !logs.is_empty()
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("logs".to_string(), Value::from(logs));
    }
    Ok(payload)
}

impl CodeJobExecutor {
    pub(super) fn set_root_promise(&self, promise: JsPromise) {
        *self.root_promise.borrow_mut() = Some(promise);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.promise_jobs.borrow().is_empty()
            && self.async_jobs.borrow().is_empty()
            && self.timeout_jobs.borrow().is_empty()
            && self.generic_jobs.borrow().is_empty()
    }

    pub(super) fn root_settled(&self) -> bool {
        self.root_promise
            .borrow()
            .as_ref()
            .is_some_and(|p| !matches!(p.state(), PromiseState::Pending))
    }

    pub(super) fn clear(&self) {
        self.promise_jobs.borrow_mut().clear();
        self.async_jobs.borrow_mut().clear();
        self.timeout_jobs.borrow_mut().clear();
        self.generic_jobs.borrow_mut().clear();
    }
}

impl JobExecutor for CodeJobExecutor {
    fn enqueue_job(self: Rc<Self>, job: Job, context: &mut Context) {
        match job {
            Job::PromiseJob(p) => self.promise_jobs.borrow_mut().push_back(p),
            Job::AsyncJob(a) => self.async_jobs.borrow_mut().push_back(a),
            Job::TimeoutJob(t) => {
                let now = context.clock().now();
                self.timeout_jobs.borrow_mut().insert(now + t.timeout(), t);
            }
            Job::GenericJob(g) => self.generic_jobs.borrow_mut().push_back(g),
            _ => tracing::debug!("ignoring unknown Boa job variant"),
        }
    }

    fn run_jobs(self: Rc<Self>, context: &mut Context) -> JsResult<()> {
        let rt_handle = self.rt_handle.clone();
        rt_handle.block_on(self.run_jobs_async(&RefCell::new(context)))
    }

    async fn run_jobs_async(self: Rc<Self>, context: &RefCell<&mut Context>) -> JsResult<()>
    where
        Self: Sized,
    {
        let mut group = FuturesUnordered::new();

        loop {
            if self.stop_worker.load(Ordering::Acquire) {
                self.clear();
                return Err(JsNativeError::error()
                    .with_message("code execution cancelled")
                    .into());
            }

            for job in mem::take(&mut *self.async_jobs.borrow_mut()) {
                group.push(job.call(context));
            }

            loop {
                let promise_jobs = mem::take(&mut *self.promise_jobs.borrow_mut());
                let generic_jobs = mem::take(&mut *self.generic_jobs.borrow_mut());
                if promise_jobs.is_empty() && generic_jobs.is_empty() {
                    break;
                }
                for job in promise_jobs {
                    if let Err(err) = job.call(&mut context.borrow_mut()) {
                        self.clear();
                        return Err(err);
                    }
                }
                for job in generic_jobs {
                    if let Err(err) = job.call(&mut context.borrow_mut()) {
                        self.clear();
                        return Err(err);
                    }
                }
                if self.stop_worker.load(Ordering::Acquire) {
                    self.clear();
                    return Err(JsNativeError::error()
                        .with_message("code execution cancelled")
                        .into());
                }
            }

            if self.root_settled() {
                self.clear();
                return Ok(());
            }

            if !self.async_jobs.borrow().is_empty() {
                continue;
            }

            let due_timeouts = {
                let now = context.borrow().clock().now();
                let mut timeouts = self.timeout_jobs.borrow_mut();
                let mut due = Vec::new();
                while let Some(first_key) = timeouts.first_key_value().map(|(k, _)| *k) {
                    if first_key <= now {
                        if let Some((_, job)) = timeouts.pop_first() {
                            due.push(job);
                        }
                    } else {
                        break;
                    }
                }
                due
            };
            if !due_timeouts.is_empty() {
                for job in due_timeouts {
                    if !job.is_cancelled()
                        && let Err(err) = job.call(&mut context.borrow_mut())
                    {
                        self.clear();
                        return Err(err);
                    }
                }
                continue;
            }

            if group.is_empty() && self.timeout_jobs.borrow().is_empty() {
                break;
            }

            context.borrow_mut().clear_kept_objects();

            let cancelled = self.cancel_notify.notified();
            tokio::pin!(cancelled);

            if !group.is_empty() {
                tokio::select! {
                    biased;
                    () = &mut cancelled => {
                        self.clear();
                        return Err(JsNativeError::error()
                            .with_message("code execution cancelled")
                            .into());
                    }
                    item = group.next() => {
                        if let Some(Err(err)) = item {
                            self.clear();
                            return Err(err);
                        }
                    }
                }
            } else {
                let next_deadline = self.timeout_jobs.borrow().keys().next().copied();
                if let Some(deadline) = next_deadline {
                    let now = context.borrow().clock().now();
                    let wait_ns = deadline
                        .nanos_since_epoch()
                        .saturating_sub(now.nanos_since_epoch())
                        .min(u128::from(u64::MAX)) as u64;
                    tokio::select! {
                    biased;
                    () = &mut cancelled => {
                        self.clear();
                        return Err(JsNativeError::error()
                            .with_message("code execution cancelled")
                            .into());
                    }
                    () = tokio::time::sleep(Duration::from_nanos(wait_ns)) => {}
                    }
                }
            }
        }

        Ok(())
    }
}

pub(super) struct JsBlockingCall<'a> {
    pub(super) source: &'a str,
    pub(super) allowed_names: &'a [String],
    pub(super) limits: &'a CodeLimits,
    pub(super) req_tx: mpsc::UnboundedSender<InvokeReq>,
    pub(super) stop_worker: Arc<AtomicBool>,
    pub(super) cancel_notify: Arc<Notify>,
    pub(super) log_buffer: Arc<StdMutex<LogBuffer>>,
    pub(super) rt_handle: tokio::runtime::Handle,
}
