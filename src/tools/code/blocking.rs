use super::console::{js_to_json, json_to_js, register_console};
use super::*;

pub(super) fn run_js_blocking(call: JsBlockingCall<'_>) -> Result<Value, String> {
    let JsBlockingCall {
        source,
        allowed_names,
        limits,
        req_tx,
        stop_worker,
        cancel_notify,
        log_buffer,
        rt_handle,
    } = call;
    let call_count = Arc::new(AtomicU32::new(0));
    let executor = Rc::new(CodeJobExecutor {
        promise_jobs: RefCell::new(VecDeque::new()),
        async_jobs: RefCell::new(VecDeque::new()),
        timeout_jobs: RefCell::new(BTreeMap::new()),
        generic_jobs: RefCell::new(VecDeque::new()),
        root_promise: RefCell::new(None),
        stop_worker: Arc::clone(&stop_worker),
        cancel_notify: Arc::clone(&cancel_notify),
        rt_handle,
        req_tx,
        call_count: Arc::clone(&call_count),
        max_nested_calls: limits.max_nested_calls,
        allowed_names: allowed_names.to_vec(),
        log_buffer,
    });
    let mut context = Context::builder()
        .job_executor(executor.clone())
        .build()
        .map_err(|e| e.to_string())?;

    {
        let rt_limits = context.runtime_limits_mut();
        rt_limits.set_loop_iteration_limit(limits.max_loop_iterations);
        rt_limits.set_recursion_limit(limits.max_recursion_depth);
        rt_limits.set_stack_size_limit(limits.max_stack_size);
    }

    let invoke = NativeFunction::from_copy_closure(|_this, args, context| -> JsResult<JsValue> {
        let Some(host) = context.downcast_job_executor::<CodeJobExecutor>() else {
            return Err(JsNativeError::error()
                .with_message("code host is missing")
                .into());
        };
        invoke_from_js(
            args,
            context,
            &host.req_tx,
            &host.call_count,
            host.max_nested_calls,
            &host.stop_worker,
        )
    });
    context
        .register_global_callable(js_string!("__invoke"), 2, invoke)
        .map_err(|e| e.to_string())?;

    let list_tools =
        NativeFunction::from_copy_closure(|_this, _args, context| -> JsResult<JsValue> {
            let Some(host) = context.downcast_job_executor::<CodeJobExecutor>() else {
                return Err(JsNativeError::error()
                    .with_message("code host is missing")
                    .into());
            };
            let arr = json!(host.allowed_names);
            json_to_js(&arr, context)
        });
    context
        .register_global_callable(js_string!("__listTools"), 0, list_tools)
        .map_err(|e| e.to_string())?;

    register_console(&mut context).map_err(|e| e.to_string())?;

    let wrapped = format!(
        "(async function() {{\n\
           const __allowed = __listTools();\n\
           const __allowedSet = new Set(__allowed);\n\
           const __call = (name, args) => __invoke(String(name), args === undefined ? {{}} : args);\n\
           const __reserved = new Set(['then', 'catch', 'finally', 'toJSON', 'valueOf', 'toString']);\n\
           const tools = new Proxy(Object.create(null), {{\n\
             get(_target, prop) {{\n\
               if (typeof prop === 'symbol' || __reserved.has(prop)) {{\n\
                 return undefined;\n\
               }}\n\
               if (prop === 'call') {{\n\
                 return (name, args) => __call(name, args);\n\
               }}\n\
               if (prop === 'list') {{\n\
                 return () => [...__allowed];\n\
               }}\n\
               return (args) => __call(prop, args);\n\
             }},\n\
             has(_target, prop) {{\n\
               return typeof prop === 'string' && (__allowedSet.has(prop) || prop === 'call' || prop === 'list');\n\
             }},\n\
             ownKeys() {{\n\
               return [...__allowed];\n\
             }},\n\
             getOwnPropertyDescriptor(_target, prop) {{\n\
               if (typeof prop === 'string' && __allowedSet.has(prop)) {{\n\
                 return {{ configurable: true, enumerable: true, writable: false, value: (args) => __call(prop, args) }};\n\
               }}\n\
               return undefined;\n\
             }}\n\
           }});\n\
           {source}\n\
         }})()"
    );

    let eval_value = context
        .eval(Source::from_bytes(wrapped.as_bytes()))
        .map_err(|e| e.to_string())?;
    let promise = eval_value
        .as_object()
        .and_then(|obj| JsPromise::from_object(obj).ok())
        .ok_or_else(|| "script wrapper did not evaluate to a Promise".to_string())?;
    executor.set_root_promise(promise.clone());

    loop {
        if stop_worker.load(Ordering::Acquire) {
            return Err("code execution cancelled".to_string());
        }
        match promise.state() {
            PromiseState::Pending => {
                if executor.is_empty() {
                    return Err("script returned a promise that never resolved".to_string());
                }
                context.run_jobs().map_err(|e| e.to_string())?;
            }
            PromiseState::Fulfilled(value) => return js_to_json(&value, &mut context),
            PromiseState::Rejected(reason) => return Err(JsError::from_opaque(reason).to_string()),
        }
    }
}

pub(super) fn invoke_from_js(
    args: &[JsValue],
    context: &mut Context,
    req_tx: &mpsc::UnboundedSender<InvokeReq>,
    call_count: &AtomicU32,
    max_calls: u32,
    stop_worker: &AtomicBool,
) -> JsResult<JsValue> {
    if stop_worker.load(Ordering::Acquire) {
        return Err(JsNativeError::error()
            .with_message("code execution cancelled")
            .into());
    }
    let name = args
        .first()
        .cloned()
        .unwrap_or(JsValue::undefined())
        .to_string(context)?
        .to_std_string_escaped();
    if name == CODE_TOOL_NAME || name == ROUTER_TOOL_NAME {
        return Ok(JsPromise::reject(
            JsNativeError::typ().with_message(format!("tool `{name}` cannot be called from code")),
            context,
        )
        .into());
    }
    let prev = call_count.fetch_add(1, Ordering::SeqCst);
    if prev >= max_calls {
        return Ok(JsPromise::reject(
            JsNativeError::range()
                .with_message(format!("exceeded max nested tool calls ({max_calls})")),
            context,
        )
        .into());
    }
    let args_json = match args.get(1) {
        Some(value) if !value.is_undefined() && !value.is_null() => {
            match js_to_json(value, context) {
                Ok(v) => v,
                Err(e) => {
                    return Ok(
                        JsPromise::reject(JsNativeError::typ().with_message(e), context).into(),
                    );
                }
            }
        }
        _ => json!({}),
    };

    let (reply_tx, reply_rx) = oneshot::channel();
    if req_tx
        .send(InvokeReq {
            name,
            args: args_json,
            reply: reply_tx,
        })
        .is_err()
    {
        return Ok(JsPromise::reject(
            JsNativeError::error().with_message("code runtime closed"),
            context,
        )
        .into());
    }

    let promise = JsPromise::from_async_fn(
        async move |context| match reply_rx.await {
            Ok(Ok(value)) => {
                let mut ctx = context.borrow_mut();
                json_to_js(&value, &mut ctx)
            }
            Ok(Err(message)) => Err(JsNativeError::error().with_message(message).into()),
            Err(_) => Err(JsNativeError::error()
                .with_message("code execution cancelled")
                .into()),
        },
        context,
    );
    Ok(promise.into())
}
