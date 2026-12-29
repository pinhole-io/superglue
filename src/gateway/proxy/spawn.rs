use super::proxy_forward::proxy_recorded_cost;
use super::types::ProxySseSpawn;
use super::*;

pub(super) fn spawn_proxy_sse<S>(
    spawn: ProxySseSpawn<S>,
) -> ReceiverStream<Result<bytes::Bytes, std::io::Error>>
where
    S: futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + 'static,
{
    let ProxySseSpawn {
        db,
        byte_stream,
        key_id,
        user_id,
        model_raw,
        request_id,
        responses,
        hold,
        #[cfg(feature = "capture")]
        mut tap,
    } = spawn;
    let (tx, rx) = mpsc::channel(GATEWAY_STREAM_BUFFER);
    tokio::spawn(async move {
        let mut hold = hold;
        let mut stream = std::pin::pin!(byte_stream);
        let mut scanner = SseUsageFastScanner::default();
        let mut round_usage: Option<proto::Usage> = None;
        #[cfg(feature = "capture")]
        let capture_active = tap.is_active();
        #[cfg(not(feature = "capture"))]
        let capture_active = false;
        let fast_skip = !capture_active;
        #[cfg(feature = "capture")]
        tap.set_model_resolved(model_raw.clone());
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    scanner.push_chunk(&bytes, fast_skip, |event| {
                        let data = event.data.trim();
                        #[cfg(feature = "capture")]
                        tap.push_sse(data);
                        if data.is_empty() || data == "[DONE]" {
                            return Ok::<_, std::convert::Infallible>(
                                std::ops::ControlFlow::Continue(()),
                            );
                        }
                        let extracted = if responses {
                            extract_openai_responses_usage(data)
                        } else {
                            extract_openai_chat_usage(data)
                        };
                        if let Some(extracted) = extracted {
                            round_usage = Some(extracted.usage);
                        }
                        Ok(std::ops::ControlFlow::Continue(()))
                    });
                    if tx.send(Ok(bytes)).await.is_err() {
                        hold.release().await;
                        #[cfg(feature = "capture")]
                        tap.finish(None, None);
                        return;
                    }
                }
                Err(err) => {
                    hold.release().await;
                    #[cfg(feature = "capture")]
                    tap.finish_err(err.to_string());
                    let _ = tx.send(Err(std::io::Error::other(err.to_string()))).await;
                    return;
                }
            }
        }
        if let Some(usage) = round_usage {
            let cost = proxy_recorded_cost(&usage);
            let recorded = record_usage_async(
                &db,
                key_id.as_deref(),
                &user_id,
                &model_raw,
                &usage,
                cost,
                &request_id,
            )
            .await
            .is_ok();
            if recorded {
                hold.disarm();
            } else {
                hold.release().await;
            }
            drop(tx);
            #[cfg(feature = "capture")]
            tap.finish(Some(&usage), Some(cost));
        } else {
            hold.release().await;
            drop(tx);
            #[cfg(feature = "capture")]
            tap.finish(None, None);
        }
    });
    ReceiverStream::new(rx)
}
