use super::*;
use tokio::net::TcpListener;
use tokio::time::{Duration, timeout};
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;

use crate::fixture::Fixture as _;

#[tokio::test]
async fn connects_and_forwards_binary_audio() {
    let listener = TcpListener::bind("127.0.0.1:0").await.or_fail();
    let address = listener.local_addr().or_fail();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.or_fail();
        let mut socket = accept_async(stream).await.or_fail();
        let _ = socket.next().await;
        socket
            .send(Message::Binary(Bytes::from_static(b"pcm")))
            .await
            .or_fail();
        socket
            .send(Message::Text(
                json!({
                    "type": "conversation.created",
                    "conversation": {"id": "conversation-test"}
                })
                .to_string()
                .into(),
            ))
            .await
            .or_fail();
    });

    let mut credentials = crate::providers::ProviderCredentials::new();
    credentials.insert_key(crate::providers::ProviderId::Xai, "test-key");
    let mut config = VoiceConfig::xai(credentials);
    config.base_url = Some(format!("ws://{address}"));
    let (session, mut events) = VoiceSession::connect(config).await.or_fail();

    let mut audio = None;
    for _ in 0..3 {
        if let Some(VoiceEvent::OutputAudio(value)) = timeout(Duration::from_secs(1), events.recv())
            .await
            .or_fail()
        {
            audio = Some(value);
            break;
        }
    }
    assert_eq!(audio, Some(Bytes::from_static(b"pcm")));
    let _ = session.close().await;
    server.await.or_fail();
}

#[tokio::test]
async fn openai_session_sends_ga_update_and_base64_audio() {
    let listener = TcpListener::bind("127.0.0.1:0").await.or_fail();
    let address = listener.local_addr().or_fail();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.or_fail();
        let mut socket = accept_async(stream).await.or_fail();
        let mut frames = Vec::new();
        for _ in 0..2 {
            match socket.next().await {
                Some(Ok(Message::Text(text))) => {
                    frames.push(serde_json::from_str::<Value>(&text).or_fail());
                }
                other => panic!("expected a text frame, got {other:?}"),
            }
        }
        frames
    });

    let mut credentials = crate::providers::ProviderCredentials::new();
    credentials.insert_key(crate::providers::ProviderId::OpenAi, "test-key");
    let mut config = VoiceConfig::openai(credentials, "gpt-realtime");
    config.base_url = Some(format!("ws://{address}"));
    let (session, _events) = VoiceSession::connect(config).await.or_fail();
    session
        .send_audio(Bytes::from_static(b"pcm"))
        .await
        .or_fail();

    let frames = timeout(Duration::from_secs(2), server)
        .await
        .or_fail()
        .or_fail();
    assert_eq!(frames[0]["type"], "session.update");
    assert_eq!(frames[0]["session"]["type"], "realtime");
    assert_eq!(frames[1]["type"], "input_audio_buffer.append");
    assert_eq!(frames[1]["audio"], "cGNt");
    let _ = session.close().await;
}

fn normalize(payload: Value) -> Option<VoiceEvent> {
    normalize_server_event(&payload, &mut DecodeState::new(24_000)).or_fail()
}

#[test]
fn normalizes_function_calls_and_base64_audio() {
    let function = normalize(json!({
        "type": "response.function_call_arguments.done",
        "call_id": "call-1",
        "name": "search",
        "arguments": "{\"q\":\"rust\"}"
    }));
    assert!(matches!(
        function,
        Some(VoiceEvent::FunctionCall { call_id, name, .. })
            if call_id == "call-1" && name == "search"
    ));

    let audio = normalize(json!({
        "type": "response.output_audio.delta",
        "delta": "cGNt"
    }));
    assert!(
        matches!(audio, Some(VoiceEvent::OutputAudio(value)) if value == Bytes::from_static(b"pcm"))
    );

    let delta = normalize(json!({
        "type": "response.output_audio_transcript.delta",
        "delta": "Four."
    }));
    assert!(matches!(
        delta,
        Some(VoiceEvent::OutputTranscript { text, final_: false }) if text == "Four."
    ));
    let done = normalize(json!({
        "type": "response.output_audio_transcript.done",
        "transcript": "Four."
    }));
    assert!(done.is_none());
}

#[test]
fn drops_compat_aliases_and_json_audio_after_binary() {
    assert!(
        normalize(json!({
            "type": "response.audio_transcript.delta",
            "delta": "Four."
        }))
        .is_none()
    );

    let mut decode = DecodeState::new(24_000);
    decode.saw_binary_audio = true;
    let skipped = normalize_server_event(
        &json!({
            "type": "response.output_audio.delta",
            "delta": "cGNt"
        }),
        &mut decode,
    )
    .or_fail();
    assert!(skipped.is_none());
}

#[test]
fn tracks_delivered_audio_for_truncate() {
    let mut decode = DecodeState::new(24_000);
    // 4800 bytes of PCM16 at 24 kHz is 100 ms.
    let chunk = base64::engine::general_purpose::STANDARD.encode(vec![0u8; 4800]);
    for _ in 0..2 {
        normalize_server_event(
            &json!({
                "type": "response.output_audio.delta",
                "item_id": "item-7",
                "delta": chunk
            }),
            &mut decode,
        )
        .or_fail();
    }
    assert_eq!(
        decode.playback,
        PlaybackState {
            item_id: Some("item-7".into()),
            audio_ms: 200
        }
    );

    normalize_server_event(&json!({"type": "response.done"}), &mut decode).or_fail();
    assert_eq!(decode.playback, PlaybackState::default());
}
