use super::response::{
    responses_body_value, usage_from_chat_response_bytes, usage_from_responses_bytes,
};
use super::spawn::spawn_proxy_sse;
use super::types::{PatchedChatCompletionRef, ProxyForward, ProxySseSpawn};
use super::*;

pub(super) fn reject_proxy_embedding(target: &ProxyTarget) -> GatewayResult<()> {
    if target.embedding {
        Err(GatewayError::bad_request(
            "embedding model cannot be used for chat; use POST /v1/embeddings",
        ))
    } else {
        Ok(())
    }
}

pub(super) fn proxy_recorded_cost(usage: &proto::Usage) -> f64 {
    usage.cost_usd.unwrap_or(0.0)
}

pub(super) async fn post_proxy_json_bytes(
    state: &GatewayState,
    target: &ProxyTarget,
    path: &str,
    body: bytes::Bytes,
) -> GatewayResult<bytes::Bytes> {
    let url = proxy_provider::join_proxy_url(&target.base_url, path);
    let bearer = proxy_provider::authorization_value(target);
    let mut headers = Vec::new();
    if let Some(ref value) = bearer {
        headers.push(("Authorization", value.as_str()));
    }
    state
        .proxy_http
        .post_json_bytes_raw_with_headers(&url, body, &headers, None)
        .await
        .map_err(|error| GatewayError::upstream(error.to_string()))
}

pub(super) async fn post_proxy_stream(
    state: &GatewayState,
    target: &ProxyTarget,
    path: &str,
    body: &Value,
) -> GatewayResult<
    impl futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + 'static,
> {
    let body_bytes = bytes::Bytes::from(
        serde_json::to_vec(body).map_err(|err| GatewayError::bad_request(err.to_string()))?,
    );
    post_proxy_stream_bytes(state, target, path, body_bytes).await
}

pub(super) async fn post_proxy_stream_bytes(
    state: &GatewayState,
    target: &ProxyTarget,
    path: &str,
    body: bytes::Bytes,
) -> GatewayResult<
    impl futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + 'static,
> {
    let url = proxy_provider::join_proxy_url(&target.base_url, path);
    let bearer = proxy_provider::authorization_value(target);
    let mut headers = Vec::new();
    if let Some(ref value) = bearer {
        headers.push(("Authorization", value.as_str()));
    }
    state
        .proxy_http
        .post_json_bytes_stream_with_headers(&url, body, &headers, None)
        .await
        .map_err(|error| GatewayError::upstream(error.to_string()))
}

pub(super) fn encode_patched_proxy_completion(
    completion: &ChatCompletionRequest,
    target: &ProxyTarget,
    auth: &AuthContext,
) -> GatewayResult<bytes::Bytes> {
    let patched = PatchedChatCompletionRef {
        model: &target.wire_model,
        messages: &completion.messages,
        tools: completion.tools.as_deref(),
        tool_choice: completion.tool_choice.as_ref(),
        parallel_tool_calls: completion.parallel_tool_calls,
        temperature: completion.temperature,
        top_p: completion.top_p,
        n: completion.n,
        max_completion_tokens: completion.max_completion_tokens,
        presence_penalty: completion.presence_penalty,
        frequency_penalty: completion.frequency_penalty,
        stop: completion.stop.as_ref(),
        response_format: completion.response_format.as_ref(),
        logprobs: completion.logprobs,
        top_logprobs: completion.top_logprobs,
        seed: completion.seed,
        store: completion.store,
        service_tier: completion.service_tier.as_deref(),
        stream: completion.stream,
        stream_options: completion.stream_options.as_ref(),
        reasoning_effort: proxy_provider::resolved_chat_reasoning_effort(
            completion.reasoning_effort.as_deref(),
            auth,
        ),
        extra: &completion.extra,
    };
    serde_json::to_vec(&patched)
        .map(bytes::Bytes::from)
        .map_err(|err| GatewayError::bad_request(err.to_string()))
}

pub(super) async fn forward_proxy_response(
    fwd: ProxyForward<'_, GatewayResponsesBody>,
) -> GatewayResult<(bytes::Bytes, String)> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        mut hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let mut upstream = responses_body_value(body);
    proxy_provider::prepare_responses_body(&mut upstream, &target, auth);
    #[cfg(feature = "capture")]
    tap.set_request(&upstream);
    let upstream_bytes = bytes::Bytes::from(
        serde_json::to_vec(&upstream).map_err(|err| GatewayError::bad_request(err.to_string()))?,
    );
    let bytes = match post_proxy_json_bytes(state, &target, "/v1/responses", upstream_bytes).await {
        Ok(bytes) => bytes,
        Err(err) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    #[cfg(feature = "capture")]
    if tap.is_active() {
        tap.set_model_resolved(target.raw.clone());
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            tap.set_response(&val);
        }
    }
    if let Some((proto_usage, _)) = usage_from_responses_bytes(&bytes) {
        let cost = proxy_recorded_cost(&proto_usage);
        if let Err(error) = record_usage_async(
            &state.db,
            auth.key_id.as_deref(),
            &user_id,
            &target.raw,
            &proto_usage,
            cost,
            &request_id,
        )
        .await
        {
            hold.release().await;
            return Err(error);
        }
        hold.disarm();
        #[cfg(feature = "capture")]
        tap.finish(Some(&proto_usage), Some(cost));
    } else {
        hold.release().await;
        #[cfg(feature = "capture")]
        tap.finish(None, None);
    }
    Ok((bytes, request_id))
}

pub(super) async fn forward_proxy_completion(
    fwd: ProxyForward<'_, GatewayCompletionBody>,
) -> GatewayResult<(bytes::Bytes, String)> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        mut hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let upstream_bytes = encode_patched_proxy_completion(&body.completion, &target, auth)?;
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(val) = serde_json::from_slice::<Value>(&upstream_bytes)
    {
        tap.set_request(&val);
    }
    let bytes =
        match post_proxy_json_bytes(state, &target, "/v1/chat/completions", upstream_bytes).await {
            Ok(bytes) => bytes,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
    #[cfg(feature = "capture")]
    if tap.is_active() {
        tap.set_model_resolved(target.raw.clone());
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            tap.set_response(&val);
        }
    }
    if let Some(extracted) = usage_from_chat_response_bytes(&bytes) {
        let cost = proxy_recorded_cost(&extracted.usage);
        if let Err(error) = record_usage_async(
            &state.db,
            auth.key_id.as_deref(),
            &user_id,
            &target.raw,
            &extracted.usage,
            cost,
            &request_id,
        )
        .await
        {
            hold.release().await;
            return Err(error);
        }
        hold.disarm();
        #[cfg(feature = "capture")]
        tap.finish(Some(&extracted.usage), Some(cost));
    } else {
        hold.release().await;
        #[cfg(feature = "capture")]
        tap.finish(None, None);
    }
    Ok((bytes, request_id))
}

pub(super) async fn forward_proxy_response_stream(
    fwd: ProxyForward<'_, GatewayResponsesBody>,
) -> GatewayResult<ReceiverStream<Result<bytes::Bytes, std::io::Error>>> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let mut upstream = responses_body_value(body);
    proxy_provider::prepare_responses_body(&mut upstream, &target, auth);
    #[cfg(feature = "capture")]
    tap.set_request(&upstream);
    let byte_stream = match post_proxy_stream(state, &target, "/v1/responses", &upstream).await {
        Ok(stream) => stream,
        Err(err) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    Ok(spawn_proxy_sse(ProxySseSpawn {
        db: state.db.clone(),
        byte_stream,
        key_id: auth.key_id.clone(),
        user_id,
        model_raw: target.raw,
        request_id,
        responses: true,
        hold,
        #[cfg(feature = "capture")]
        tap,
    }))
}

pub(super) async fn forward_proxy_completion_stream(
    fwd: ProxyForward<'_, GatewayCompletionBody>,
) -> GatewayResult<ReceiverStream<Result<bytes::Bytes, std::io::Error>>> {
    let ProxyForward {
        state,
        auth,
        body,
        target,
        request_id,
        user_id,
        hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = fwd;
    if let Err(err) = reject_proxy_embedding(&target) {
        #[cfg(feature = "capture")]
        tap.finish_err(err.to_string());
        return Err(err);
    }
    let upstream_bytes = encode_patched_proxy_completion(&body.completion, &target, auth)?;
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(val) = serde_json::from_slice::<Value>(&upstream_bytes)
    {
        tap.set_request(&val);
    }
    let byte_stream =
        match post_proxy_stream_bytes(state, &target, "/v1/chat/completions", upstream_bytes).await
        {
            Ok(stream) => stream,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
    Ok(spawn_proxy_sse(ProxySseSpawn {
        db: state.db.clone(),
        byte_stream,
        key_id: auth.key_id.clone(),
        user_id,
        model_raw: target.raw,
        request_id,
        responses: false,
        hold,
        #[cfg(feature = "capture")]
        tap,
    }))
}
