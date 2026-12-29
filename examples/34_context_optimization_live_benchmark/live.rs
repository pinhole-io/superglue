use super::*;

pub(crate) async fn run_live_config(
    api_key: &str,
    model: &str,
    base_url: &str,
    profile: ConversationProfile,
    cfg: &bench_configs::BenchConfig,
    raw_chars: usize,
    dump_dir: Option<&Path>,
) -> BenchmarkRow {
    let label = if raw_chars > 0 {
        format!("{}_fat_{}", profile.name(), cfg.label)
    } else {
        format!("{}_{}", profile.name(), cfg.label)
    };
    let emitter = Arc::new(StatusEmitter::new());
    let token_collector = Arc::new(CumulativeTokenCollector::new());
    let tool_call_collector = Arc::new(bench_metrics::ToolCallCollector::new());
    let tool_trace_collector = Arc::new(ToolTraceCollector::new());
    emitter
        .subscribe(Arc::clone(&token_collector) as Arc<dyn StatusSubscriber>)
        .await;
    emitter
        .subscribe(Arc::clone(&tool_call_collector) as Arc<dyn StatusSubscriber>)
        .await;
    emitter
        .subscribe(Arc::clone(&tool_trace_collector) as Arc<dyn StatusSubscriber>)
        .await;

    let system_prompt = if raw_chars > 0 {
        fat_benchmark_system_prompt(cfg.aaak_tool_condensing, cfg.tool_mode)
    } else {
        benchmark_system_prompt(cfg.aaak_tool_condensing, cfg.tool_mode)
    };

    let mut client = superglue::Client::builder()
        .api_key(api_key)
        .model(model)
        .base_url(base_url)
        .system_prompt(system_prompt)
        .tool_mode(cfg.tool_mode)
        .condense_tool_messages(cfg.condense_tool_messages)
        .aaak_tool_condensing(cfg.aaak_tool_condensing)
        .summarize_context(profile.summarize_config())
        .aaak_compression_enabled(profile.aaak_compression_enabled(cfg.aaak_tool_condensing))
        .max_tool_rounds(12)
        .status_emitter(emitter);
    if raw_chars > 0 {
        client = client
            .tool_result_max_chars(raw_chars.saturating_add(4_096))
            .timeout(std::time::Duration::from_secs(180));
    }
    let client = match client.build() {
        Ok(c) => c,
        Err(e) => {
            return BenchmarkRow {
                label,
                llm_rounds: 0,
                tool_calls: 0,
                peak_context_msgs: 0,
                peak_tools: expected_peak_tools(cfg, profile),
                cum_prompt_tokens: 0,
                cum_total_tokens: 0,
                history_bytes: 0,
                completed: false,
                error: Some(format!("build:{e}")),
            };
        }
    };

    let register = if raw_chars > 0 {
        register_fat_context_optimization_tools(&client, raw_chars).await
    } else {
        register_context_optimization_tools(&client).await
    };
    if let Err(e) = register {
        return BenchmarkRow {
            label,
            llm_rounds: 0,
            tool_calls: 0,
            peak_context_msgs: 0,
            peak_tools: expected_peak_tools(cfg, profile),
            cum_prompt_tokens: 0,
            cum_total_tokens: 0,
            history_bytes: 0,
            completed: false,
            error: Some(format!("tools:{e}")),
        };
    }

    let messages = if raw_chars > 0 {
        profile.fat_initial_messages()
    } else {
        profile.initial_messages()
    };
    match client
        .complete_messages(
            messages,
            superglue::CallOptions {
                reasoning_effort: Some("none".to_string()),
                ..Default::default()
            },
        )
        .await
    {
        Ok(outcome) => {
            let history_bytes = serde_json::to_string(&outcome.messages)
                .map(|s| s.len())
                .unwrap_or(0);
            let tool_calls = tool_call_collector.count();
            let completed =
                bench_metrics::completed_expected(&outcome.messages, profile.expected_tools());
            let cum_total = token_collector.total();
            let cum_prompt = token_collector.prompt();
            if raw_chars > 0
                && let Some(dir) = dump_dir
            {
                let dump = serde_json::json!({
                    "label": label,
                    "model": model,
                    "base_url": base_url,
                    "rounds": outcome.rounds,
                    "messages": outcome.messages,
                    "tool_events": tool_trace_collector.snapshot(),
                });
                let path = dir.join(format!("{label}.json"));
                match serde_json::to_string_pretty(&dump) {
                    Ok(contents) => {
                        if let Err(e) = std::fs::write(&path, contents) {
                            eprintln!("  {label} → dump ERROR: {e}");
                        }
                    }
                    Err(e) => eprintln!("  {label} → dump ERROR: {e}"),
                }
            }
            eprintln!(
                "  {label} → {} rounds, {} tool_calls, {} cum_total, completed={completed}",
                outcome.rounds, tool_calls, cum_total
            );
            BenchmarkRow {
                label,
                llm_rounds: outcome.rounds,
                tool_calls,
                peak_context_msgs: outcome.messages.len(),
                peak_tools: expected_peak_tools(cfg, profile),
                cum_prompt_tokens: cum_prompt,
                cum_total_tokens: cum_total,
                history_bytes,
                completed,
                error: None,
            }
        }
        Err(e) => {
            eprintln!("  {label} → ERROR: {e}");
            BenchmarkRow {
                label,
                llm_rounds: 0,
                tool_calls: 0,
                peak_context_msgs: 0,
                peak_tools: expected_peak_tools(cfg, profile),
                cum_prompt_tokens: 0,
                cum_total_tokens: 0,
                history_bytes: 0,
                completed: false,
                error: Some(e.to_string()),
            }
        }
    }
}

pub(crate) async fn run_live_multiturn(
    api_key: &str,
    model: &str,
    base_url: &str,
    cfg: &bench_configs::BenchConfig,
) -> MultiTurnReport {
    let label = format!("multiturn_{}", cfg.label);
    let emitter = Arc::new(StatusEmitter::new());
    let token_collector = Arc::new(CumulativeTokenCollector::new());
    emitter
        .subscribe(Arc::clone(&token_collector) as Arc<dyn StatusSubscriber>)
        .await;

    let summarize_context = if cfg.kind() != ConfigKind::Standard {
        summarize_config_multiturn()
    } else {
        superglue::context::SummarizeContextConfig::default()
    };

    let client = match superglue::Client::builder()
        .api_key(api_key)
        .model(model)
        .base_url(base_url)
        .system_prompt(multiturn_system_prompt(
            cfg.aaak_tool_condensing,
            cfg.tool_mode,
        ))
        .tool_mode(cfg.tool_mode)
        .condense_tool_messages(cfg.condense_tool_messages)
        .aaak_tool_condensing(cfg.aaak_tool_condensing)
        .summarize_context(summarize_context)
        .aaak_compression_enabled(aaak_compression_enabled_multiturn(cfg.aaak_tool_condensing))
        .max_tool_rounds(MULTITURN_MAX_TOOL_ROUNDS)
        .status_emitter(emitter)
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("  {label} → build ERROR: {e}");
            return MultiTurnReport {
                final_context_msgs: 0,
                final_context_tokens: 0,
                peak_context_tokens: 0,
                cum_total_tokens: 0,
                per_turn_context_msgs: Vec::new(),
                turn_errors: 0,
            };
        }
    };

    if let Err(e) = register_context_optimization_tools(&client).await {
        eprintln!("  {label} → tools ERROR: {e}");
        return MultiTurnReport {
            final_context_msgs: 0,
            final_context_tokens: 0,
            peak_context_tokens: 0,
            cum_total_tokens: 0,
            per_turn_context_msgs: Vec::new(),
            turn_errors: 0,
        };
    }

    let mut history = vec![ChatMessage::text("user", MULTITURN_PROMPTS[0])];
    let mut per_turn_context_msgs = Vec::new();
    let mut per_turn_context_tokens = Vec::new();
    let mut turn_errors = 0u32;

    for turn in 0..MULTITURN_PROMPTS.len() {
        per_turn_context_msgs.push(history.len());
        per_turn_context_tokens.push(approx_context_tokens(&history));

        let history_before = history.clone();
        match client
            .complete_messages(
                history.clone(),
                superglue::CallOptions {
                    reasoning_effort: Some("none".to_string()),
                    ..Default::default()
                },
            )
            .await
        {
            Ok(outcome) => {
                history = outcome.messages;
                if turn + 1 < MULTITURN_PROMPTS.len() {
                    history.push(ChatMessage::text("user", MULTITURN_PROMPTS[turn + 1]));
                }
            }
            Err(e) => {
                turn_errors += 1;
                eprintln!("  {label} turn {turn} → ERROR: {e}");
                history = history_before;
                if turn + 1 < MULTITURN_PROMPTS.len() {
                    history.push(ChatMessage::text("user", MULTITURN_PROMPTS[turn + 1]));
                }
            }
        }
    }

    let final_context_tokens = approx_context_tokens(&history);
    let peak_context_tokens = per_turn_context_tokens.iter().copied().max().unwrap_or(0);
    eprintln!(
        "  {label} → final {} msgs, {} ctx_tokens, {} cum_total, errors={turn_errors}",
        history.len(),
        final_context_tokens,
        token_collector.total(),
    );

    MultiTurnReport {
        final_context_msgs: history.len(),
        final_context_tokens,
        peak_context_tokens,
        cum_total_tokens: token_collector.total(),
        per_turn_context_msgs,
        turn_errors,
    }
}
