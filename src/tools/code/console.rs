use super::*;

pub(super) fn log_console(
    level: Option<&'static str>,
    args: &[JsValue],
    ctx: &mut Context,
) -> JsResult<JsValue> {
    let Some(host) = ctx.downcast_job_executor::<CodeJobExecutor>() else {
        return Err(JsNativeError::error()
            .with_message("code host is missing")
            .into());
    };
    let mut parts = Vec::with_capacity(args.len());
    for arg in args {
        parts.push(format_js_arg(arg, ctx));
    }
    let text = parts.join(" ");
    let line = match level {
        Some(prefix) => format!("[{prefix}] {text}"),
        None => text,
    };
    if let Ok(mut guard) = host.log_buffer.lock() {
        guard.push(line);
    }
    Ok(JsValue::undefined())
}

pub(super) fn register_console(context: &mut Context) -> JsResult<()> {
    let console_obj = {
        let mut init = ObjectInitializer::new(context);
        init.function(
            NativeFunction::from_copy_closure(|_this, args, ctx| log_console(None, args, ctx)),
            js_string!("log"),
            0,
        );
        init.function(
            NativeFunction::from_copy_closure(|_this, args, ctx| log_console(None, args, ctx)),
            js_string!("info"),
            0,
        );
        init.function(
            NativeFunction::from_copy_closure(|_this, args, ctx| {
                log_console(Some("warn"), args, ctx)
            }),
            js_string!("warn"),
            0,
        );
        init.function(
            NativeFunction::from_copy_closure(|_this, args, ctx| {
                log_console(Some("error"), args, ctx)
            }),
            js_string!("error"),
            0,
        );
        init.build()
    };
    context.register_global_property(js_string!("console"), console_obj, Attribute::all())?;
    Ok(())
}

pub(super) fn format_js_arg(value: &JsValue, context: &mut Context) -> String {
    if let Some(s) = value.as_string() {
        return s.to_std_string_escaped();
    }
    if value.is_undefined() {
        return "undefined".to_string();
    }
    if value.is_null() {
        return "null".to_string();
    }
    if let Ok(Some(json_val)) = value.to_json(context)
        && let Ok(text) = serde_json::to_string(&json_val)
    {
        return text;
    }
    value
        .to_string(context)
        .map(|s| s.to_std_string_escaped())
        .unwrap_or_else(|_| "[unprintable]".to_string())
}

pub(super) fn js_to_json(value: &JsValue, context: &mut Context) -> Result<Value, String> {
    if value.is_undefined() {
        return Ok(Value::Null);
    }
    value
        .to_json(context)
        .map_err(|e| e.to_string())
        .and_then(|opt| opt.ok_or_else(|| "could not convert JS value to JSON".into()))
}

pub(super) fn json_to_js(value: &Value, context: &mut Context) -> JsResult<JsValue> {
    JsValue::from_json(value, context)
}

/// Parse the `source` argument from a `code` tool call.
pub fn source_from_arguments(arguments: &Value) -> Result<String, ToolInvokeError> {
    arguments
        .get("source")
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            ToolInvokeError::handler(
                "`code` requires a non-empty `source` string",
                Some("missing_source".into()),
            )
        })
}
