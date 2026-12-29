use super::*;
use crate::fixture::{Fixture as _, FixtureError as _};
use crate::http::StreamTimeoutPhase;
use futures_util::stream;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[test]
fn default_client_config_matches_gluellm_pool_sizing() {
    let cfg = ClientConfig::default();
    assert_eq!(cfg.connect_timeout, Duration::from_secs(30));
    assert_eq!(cfg.pool_max_idle_per_host, 50);
    assert_eq!(cfg.timeout, Duration::from_secs(60));
    assert_eq!(cfg.stream_first_byte_timeout, Duration::from_secs(60));
    assert_eq!(cfg.stream_idle_timeout, Duration::from_secs(60));
}

#[test]
fn llm_client_config_separates_stream_timeouts() {
    let cfg = ClientConfig::for_llm();
    assert_eq!(cfg.timeout, Duration::from_secs(600));
    assert_eq!(cfg.stream_first_byte_timeout, Duration::from_secs(600));
    assert_eq!(cfg.stream_idle_timeout, Duration::from_secs(180));
    let registry = cfg
        .rate_limit_registry
        .or_fail_with("shared rate limit registry");
    let key = RateLimitKey {
        provider: crate::providers::ProviderId::TypeSafe,
        key_id: crate::providers::api_key_id(&secrecy::SecretString::from("ts-llm")),
    };
    assert_eq!(
        registry.qps_for(key).get(),
        crate::providers::TYPESAFE_DEFAULT_QPS
    );
}

#[test]
fn retryable_classification() {
    let e = Error::Unsuccessful {
        status: StatusCode::SERVICE_UNAVAILABLE,
        preview: String::new(),
        len: 0,
        retry_after: None,
    };
    assert!(e.is_retryable());
    let timeout = Error::StreamTimeout {
        phase: StreamTimeoutPhase::Idle,
    };
    assert!(timeout.is_retryable());
    assert!(timeout.is_retryable_post());
    assert!(timeout.to_string().contains("timed out"));
}

#[tokio::test]
async fn stream_can_live_beyond_first_byte_deadline() {
    let source = stream::unfold(0, |index| async move {
        if index == 8 {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(8)).await;
        Some((Ok(Bytes::from_static(b"chunk")), index + 1))
    });
    let first_deadline = Instant::now() + Duration::from_millis(30);
    let mut stream = timeout_stream(source, first_deadline, Duration::from_millis(20));
    let mut count = 0;
    while let Some(chunk) = stream.next().await {
        assert!(chunk.is_ok());
        count += 1;
    }
    assert_eq!(count, 8);
}

#[tokio::test]
async fn stream_times_out_before_first_byte() {
    let source = stream::once(async {
        tokio::time::sleep(Duration::from_millis(30)).await;
        Ok(Bytes::from_static(b"late"))
    });
    let mut stream = timeout_stream(
        source,
        Instant::now() + Duration::from_millis(5),
        Duration::from_secs(1),
    );
    let error = stream.next().await.or_fail().err_or_fail();
    assert!(matches!(
        error,
        Error::StreamTimeout {
            phase: StreamTimeoutPhase::FirstByte
        }
    ));
}

#[tokio::test]
async fn stream_times_out_after_an_idle_gap() {
    let source = stream::unfold(0, |index| async move {
        if index == 0 {
            return Some((Ok(Bytes::from_static(b"first")), 1));
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
        Some((Ok(Bytes::from_static(b"late")), 2))
    });
    let mut stream = timeout_stream(
        source,
        Instant::now() + Duration::from_secs(1),
        Duration::from_millis(5),
    );
    assert!(stream.next().await.or_fail().is_ok());
    let error = stream.next().await.or_fail().err_or_fail();
    assert!(matches!(
        error,
        Error::StreamTimeout {
            phase: StreamTimeoutPhase::Idle
        }
    ));
}

#[tokio::test]
async fn stream_heartbeat_bytes_reset_idle_timeout() {
    let source = stream::unfold(0, |index| async move {
        if index == 5 {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(3)).await;
        let bytes = if index == 4 {
            Bytes::from_static(b"data: done\n\n")
        } else {
            Bytes::from_static(b": ping\n\n")
        };
        Some((Ok(bytes), index + 1))
    });
    let mut stream = timeout_stream(
        source,
        Instant::now() + Duration::from_secs(1),
        Duration::from_millis(10),
    );
    let mut chunks = Vec::new();
    while let Some(chunk) = stream.next().await {
        chunks.push(chunk.or_fail());
    }
    assert_eq!(chunks.len(), 5);
    assert_eq!(chunks.last(), Some(&Bytes::from_static(b"data: done\n\n")));
}

#[tokio::test]
async fn http_stream_can_outlive_non_stream_timeout() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
    let address = listener.local_addr().or_fail();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.or_fail();
        let mut request = [0_u8; 4096];
        let _ = socket.read(&mut request).await.or_fail();
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .await
            .or_fail();
        for event in [
            &b"data: one\n\n"[..],
            &b"data: two\n\n"[..],
            &b"data: three\n\n"[..],
        ] {
            socket.write_all(event).await.or_fail();
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    });
    let config = ClientConfig {
        timeout: Duration::from_millis(5),
        connect_timeout: Duration::from_secs(1),
        stream_first_byte_timeout: Duration::from_secs(1),
        stream_idle_timeout: Duration::from_millis(100),
        ..ClientConfig::default()
    };
    let client = HttpClient::new(config).or_fail();
    let url = format!("http://{address}/events");
    let mut response = client.get_stream(&url).await.or_fail();
    let mut body = Vec::new();
    while let Some(chunk) = response.next().await {
        body.extend_from_slice(&chunk.or_fail());
    }
    assert!(body.starts_with(b"data: one"));
    assert!(body.windows(5).any(|window| window == b"three"));
    server.await.or_fail();
}

#[tokio::test]
async fn stream_error_body_read_is_bounded() {
    // Server sends non-2xx headers then never writes the body. Without the
    // bound on read_error_body this would hang forever; with `timeout: 100ms`
    // the buffered body read must give up and return Unsuccessful quickly.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
    let address = listener.local_addr().or_fail();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.or_fail();
        let mut request = [0_u8; 4096];
        let _ = socket.read(&mut request).await.or_fail();
        socket
            .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 999\r\n\r\n")
            .await
            .or_fail();
        // Hold the socket open without sending the body.
        tokio::time::sleep(Duration::from_secs(5)).await;
    });
    let config = ClientConfig {
        timeout: Duration::from_millis(100),
        connect_timeout: Duration::from_secs(1),
        stream_first_byte_timeout: Duration::from_secs(1),
        stream_idle_timeout: Duration::from_secs(1),
        error_body_timeout: Duration::from_millis(100),
        retry: RetryPolicy {
            max_retries: 0,
            ..RetryPolicy::default()
        },
        ..ClientConfig::default()
    };
    let client = HttpClient::new(config).or_fail();
    let url = format!("http://{address}/boom");
    let started = Instant::now();
    let err = match client.get_stream(&url).await {
        Err(e) => e,
        Ok(_) => panic!("expected error response, got a stream"),
    };
    assert!(
        matches!(
            err,
            Error::Unsuccessful {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                ..
            }
        ),
        "expected Unsuccessful(500), got {err:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "error-body read was not bounded: elapsed {:?}",
        started.elapsed()
    );
    server.abort();
}

#[tokio::test]
async fn stream_post_retry_gets_fresh_first_byte_deadline() {
    // First request: 429 with Retry-After: 0 (no meaningful backoff). The
    // retry must get a fresh first-byte deadline computed after the limiter
    // and backoff — a stale deadline would fail the retry immediately.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
    let address = listener.local_addr().or_fail();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.or_fail();
        // First request: 429, keep-alive (no Connection: close).
        let mut request = [0_u8; 4096];
        let _ = socket.read(&mut request).await.or_fail();
        socket
            .write_all(
                b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 0\r\n\r\n",
            )
            .await
            .or_fail();
        // Second (retry) request on the same socket: valid SSE stream.
        let mut request2 = [0_u8; 4096];
        let _ = socket.read(&mut request2).await.or_fail();
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: ok\n\n")
            .await
            .or_fail();
    });
    let config = ClientConfig {
        timeout: Duration::from_millis(500),
        connect_timeout: Duration::from_secs(1),
        stream_first_byte_timeout: Duration::from_millis(500),
        stream_idle_timeout: Duration::from_secs(1),
        retry: RetryPolicy {
            max_retries: 2,
            initial_interval_ms: 1,
            max_interval_ms: 1,
            multiplier: 1.0,
        },
        ..ClientConfig::default()
    };
    let client = HttpClient::new(config).or_fail();
    let url = format!("http://{address}/retry");
    let mut response = client
        .post_json_stream_with_headers(&url, &serde_json::json!({}), &[], None)
        .await
        .or_fail();
    let mut body = Vec::new();
    while let Some(chunk) = response.next().await {
        body.extend_from_slice(&chunk.or_fail());
    }
    assert_eq!(&body, b"data: ok\n\n");
    server.abort();
}

#[tokio::test]
async fn post_json_bytes_does_not_duplicate_content_type() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
    let address = listener.local_addr().or_fail();
    let server = tokio::spawn(async move {
        let mut captured = Vec::new();
        for _ in 0..2 {
            let (mut socket, _) = listener.accept().await.or_fail();
            let mut buf = [0_u8; 4096];
            let n = socket.read(&mut buf).await.or_fail();
            captured.push(String::from_utf8_lossy(&buf[..n]).into_owned());
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                )
                .await
                .or_fail();
        }
        captured
    });
    let client = HttpClient::new(ClientConfig::default()).or_fail();
    let url = format!("http://{address}/v1/chat/completions");
    let headers = [("Content-Type", "application/json")];
    let body = Bytes::from_static(b"{\"model\":\"gpt-4o\"}");
    let resp = client
        .post_json_bytes_raw_with_headers(&url, body.clone(), &headers, None)
        .await
        .or_fail();
    assert_eq!(resp.as_ref(), b"{}");
    let mut stream = client
        .post_json_bytes_stream_with_headers(&url, body, &headers, None)
        .await
        .or_fail();
    while let Some(chunk) = stream.next().await {
        let _ = chunk.or_fail();
    }
    for raw_req in server.await.or_fail() {
        let ct_count = raw_req
            .lines()
            .filter(|line| line.to_ascii_lowercase().starts_with("content-type:"))
            .count();
        assert_eq!(
            ct_count, 1,
            "expected single Content-Type header in:\n{raw_req}"
        );
    }
}
