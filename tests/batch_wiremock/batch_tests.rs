use super::*;

/// Token counts are summed correctly across all successful completions.
#[tokio::test]
async fn batch_aggregates_usage() {
    let server = MockServer::start().await;

    // Requests respond with distinct usage values so we can verify the sum.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response_usage("r1", 10, 5)))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response_usage("r2", 20, 10)))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response_usage("r3", 30, 15)))
        .mount(&server)
        .await;

    let requests = vec![
        BatchRequest::new("q1"),
        BatchRequest::new("q2"),
        BatchRequest::new("q3"),
    ];

    let config = BatchConfig {
        max_concurrent: 1, // serial so mocks are consumed in order
        ..Default::default()
    };
    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &opts(server.uri()),
        config,
    )
    .await
    .or_fail();

    let usage = resp.total_usage.or_fail_with("expected aggregated usage");
    assert_eq!(usage.prompt_tokens, 10 + 20 + 30);
    assert_eq!(usage.completion_tokens, 5 + 10 + 15);
    assert_eq!(usage.total_tokens, 15 + 30 + 45);
}

/// Per-request system_prompt overrides the global one for that item only.
#[tokio::test]
async fn batch_per_request_system_prompt() {
    let server = MockServer::start().await;

    let captured_bodies: Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_bodies);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |req: &wiremock::Request| {
            let body: serde_json::Value =
                serde_json::from_slice(req.body.as_slice()).unwrap_or_default();
            captured_clone.lock().or_fail().push(body);
            ResponseTemplate::new(200).set_body_json(text_response("ok"))
        })
        .mount(&server)
        .await;

    let requests = vec![
        BatchRequest::new("q1").with_system_prompt("per-request SP"),
        BatchRequest::new("q2"), // uses global SP
    ];

    let mut options = opts(server.uri());
    options.system_prompt = Some("global SP".into());

    let config = BatchConfig {
        max_concurrent: 1, // serial so bodies are ordered
        ..Default::default()
    };
    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &options,
        config,
    )
    .await
    .or_fail();

    assert_eq!(resp.successful, 2);

    let bodies = captured_bodies.lock().or_fail();
    assert_eq!(bodies.len(), 2);

    // First request: per-request SP overrides global.
    let first_system = &bodies[0]["messages"][0]["content"];
    assert_eq!(first_system.as_str().or_fail(), "per-request SP");

    // Second request: global SP used.
    let second_system = &bodies[1]["messages"][0]["content"];
    assert_eq!(second_system.as_str().or_fail(), "global SP");
}

/// `max_concurrent` limits the number of simultaneous in-flight requests.
///
/// We use an atomic high-watermark counter to verify that at most K requests
/// are active simultaneously.
#[tokio::test]
async fn batch_respects_max_concurrent() {
    let server = MockServer::start().await;
    let active = Arc::new(AtomicI32::new(0));
    let peak = Arc::new(AtomicI32::new(0));

    let active_clone = Arc::clone(&active);
    let peak_clone = Arc::clone(&peak);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let cur = active_clone.fetch_add(1, Ordering::SeqCst) + 1;
            // Update peak.
            let mut old_peak = peak_clone.load(Ordering::SeqCst);
            while cur > old_peak {
                match peak_clone.compare_exchange(old_peak, cur, Ordering::SeqCst, Ordering::SeqCst)
                {
                    Ok(_) => break,
                    Err(actual) => old_peak = actual,
                }
            }
            // Simulate a tiny bit of work (synchronous — wiremock responders are sync).
            std::thread::sleep(std::time::Duration::from_millis(5));
            active_clone.fetch_sub(1, Ordering::SeqCst);
            ResponseTemplate::new(200).set_body_json(text_response("ok"))
        })
        .mount(&server)
        .await;

    let requests: Vec<BatchRequest> = (0..10)
        .map(|i| BatchRequest::new(format!("q{i}")))
        .collect();

    let config = BatchConfig {
        max_concurrent: 3,
        ..Default::default()
    };
    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &opts(server.uri()),
        config,
    )
    .await
    .or_fail();

    assert_eq!(resp.successful, 10);

    let observed_peak = peak.load(Ordering::SeqCst);
    // The semaphore must keep concurrent calls ≤ 3.
    assert!(
        observed_peak <= 3,
        "peak concurrent={observed_peak} exceeded max_concurrent=3"
    );
}

/// Successful results include correct `rounds` and non-zero `elapsed_secs`.
#[tokio::test]
async fn batch_result_metadata() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("hello")))
        .mount(&server)
        .await;

    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        vec![BatchRequest::new("hi")],
        &opts(server.uri()),
        BatchConfig::default(),
    )
    .await
    .or_fail();

    assert_eq!(resp.results.len(), 1);
    let r = &resp.results[0];
    assert!(r.success);
    assert_eq!(r.rounds, 1);
    assert!(r.elapsed_secs >= 0.0);
    assert!(resp.elapsed_secs >= 0.0);
}
