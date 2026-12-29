//! Example 34: Live context optimization benchmark — GlueLLM-style tool chains + multi-turn context growth.
//!
//! Requires `OPENAI_API_KEY` and a valid `OPENAI_MODEL`. Set
//! `SUPERGLUE_BENCH_DUMP_DIR` to write fat-run transcripts and tool traces.
//! Set `SUPERGLUE_BENCH_ONLY=fat` (or `skinny`, `multiturn`, comma-separated)
//! to run a subset of sections.

#[path = "../support/api_key.rs"]
mod api_key;
#[path = "../support/base_url.rs"]
mod base_url_support;
#[path = "../support/model.rs"]
mod model_support;

#[path = "../../benches/support/bench_configs.rs"]
mod bench_configs;
#[path = "../../benches/support/bench_metrics.rs"]
mod bench_metrics;
#[path = "../../benches/support/bench_report.rs"]
mod bench_report;
#[path = "../support/context_tool_sets.rs"]
mod context_tool_sets;
#[path = "../../benches/support/conversation_profiles.rs"]
mod conversation_profiles;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use api_key::require_api_key;
use async_trait::async_trait;
use base_url_support::base_url;
use bench_configs::{BENCH_CONFIGS, BenchConfig, ConfigKind};
use bench_report::{BenchmarkRow, MultiTurnReport, print_benchmark_table, print_multiturn_table};
use context_tool_sets::register_context_optimization_tools;
use context_tool_sets::register_fat_context_optimization_tools;
use conversation_profiles::aaak_compression_enabled_multiturn;
use conversation_profiles::{
    ConversationProfile, MULTITURN_MAX_TOOL_ROUNDS, MULTITURN_PROMPTS, benchmark_system_prompt,
    fat_benchmark_system_prompt, multiturn_system_prompt, summarize_config_multiturn,
};
use model_support::model;
use superglue::events::{ProcessEvent, ProcessEventKind, StatusEmitter, StatusSubscriber};
use superglue::openai::ChatMessage;
use superglue::tools::ToolMode;

mod live;

use live::{run_live_config, run_live_multiturn};

/// Printed once at the start of the live benchmark.
const LIVE_BENCHMARK_NOTE: &str = "Note: Three benchmark sections — (1) single-turn tool chains: headline \
metric is cumulative total tokens across all LLM rounds (GlueLLM parity); (2) fat payloads: same chains with \
a bulky `raw` dump per tool (API/file-sized), where code mode should win by returning reduced JSON; \
(3) multi-turn conversation: headline metric is final context size after 12 turns with history fed forward. \
Condense configs enable summarize_context; standard/dynamic do not. Use example 33 (wiremock) for \
deterministic comparisons. Results vary by model.";

/// Expected max tools array length per LLM request (9-tool fixture).
fn expected_peak_tools(cfg: &BenchConfig, profile: ConversationProfile) -> usize {
    match cfg.tool_mode {
        ToolMode::Standard => 9,
        ToolMode::Dynamic => profile.expected_tools().len() + 1,
        ToolMode::Code => 2,
    }
}

struct CumulativeTokenCollector {
    prompt: AtomicU32,
    total: AtomicU32,
}

impl CumulativeTokenCollector {
    fn new() -> Self {
        Self {
            prompt: AtomicU32::new(0),
            total: AtomicU32::new(0),
        }
    }

    fn prompt(&self) -> u32 {
        self.prompt.load(Ordering::Relaxed)
    }

    fn total(&self) -> u32 {
        self.total.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl StatusSubscriber for CumulativeTokenCollector {
    async fn on_event(&self, event: ProcessEvent) {
        if event.kind == ProcessEventKind::LlmCallEnd
            && let Some(usage) = event.usage
        {
            self.prompt
                .fetch_add(usage.prompt_tokens, Ordering::Relaxed);
            self.total.fetch_add(usage.total_tokens, Ordering::Relaxed);
        }
    }
}

/// Captures the model-authored tool arguments before condensing removes them.
struct ToolTraceCollector {
    events: Mutex<Vec<serde_json::Value>>,
}

impl ToolTraceCollector {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<serde_json::Value> {
        self.events
            .lock()
            .map(|events| events.clone())
            .unwrap_or_default()
    }
}

#[async_trait]
impl StatusSubscriber for ToolTraceCollector {
    async fn on_event(&self, event: ProcessEvent) {
        let kind = if event.kind == ProcessEventKind::ToolCallStart {
            "tool_call_start"
        } else if event.kind == ProcessEventKind::ToolCallEnd {
            "tool_call_end"
        } else {
            return;
        };

        let metadata = event
            .metadata
            .iter()
            .map(|(key, value)| (key.clone(), serde_json::Value::String(value.clone())))
            .collect::<serde_json::Map<_, _>>();
        let trace_event = serde_json::json!({
            "kind": kind,
            "round": event.round,
            "metadata": metadata,
        });
        if let Ok(mut events) = self.events.lock() {
            events.push(trace_event);
        }
    }
}

fn approx_context_tokens(messages: &[ChatMessage]) -> u32 {
    serde_json::to_string(messages)
        .map(|s| (s.len() / 4) as u32)
        .unwrap_or(0)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let api_key = require_api_key();
    let model = model();
    let base_url = base_url();
    let dump_dir = std::env::var_os("SUPERGLUE_BENCH_DUMP_DIR").map(PathBuf::from);
    if let Some(dir) = &dump_dir {
        std::fs::create_dir_all(dir)?;
        eprintln!("Writing fat-run transcripts to {}", dir.display());
    }
    let sections = std::env::var("SUPERGLUE_BENCH_ONLY").unwrap_or_default();
    let run_skinny = sections.is_empty() || sections.split(',').any(|s| s == "skinny");
    let run_fat = sections.is_empty() || sections.split(',').any(|s| s == "fat");
    let run_multiturn = sections.is_empty() || sections.split(',').any(|s| s == "multiturn");

    println!("{LIVE_BENCHMARK_NOTE}\n");
    eprintln!("Live benchmark: model={model} base_url={base_url}");
    eprintln!(
        "Running {} configs × {} profiles…\n",
        BENCH_CONFIGS.len(),
        ConversationProfile::ALL.len()
    );

    if run_skinny {
        for profile in ConversationProfile::ALL {
            println!("=== {} scenario ===\n", profile.name());
            let mut rows: Vec<BenchmarkRow> = Vec::new();

            for cfg in BENCH_CONFIGS {
                let row =
                    run_live_config(&api_key, &model, &base_url, *profile, cfg, 0, None).await;
                rows.push(row);
            }

            let standard_total = rows
                .iter()
                .find(|r| r.label.ends_with("_standard") && r.error.is_none())
                .map(|r| r.cum_total_tokens)
                .unwrap_or(0);

            print_benchmark_table(&rows, standard_total);
            println!();
        }
    }

    const FAT_RAW_CHARS: usize = context_tool_sets::FAT_RAW_CHARS;
    if run_fat {
        println!("=== fat payloads ({FAT_RAW_CHARS} raw chars / tool) ===\n");
        println!(
            "Same short/long chains, but each tool result includes a bulky `raw` dump. \
         Code mode should keep only reduced fields in later LLM rounds.\n"
        );
        for profile in ConversationProfile::ALL {
            println!("=== {} fat ===\n", profile.name());
            let mut rows: Vec<BenchmarkRow> = Vec::new();
            for cfg in BENCH_CONFIGS {
                let row = run_live_config(
                    &api_key,
                    &model,
                    &base_url,
                    *profile,
                    cfg,
                    FAT_RAW_CHARS,
                    dump_dir.as_deref(),
                )
                .await;
                rows.push(row);
            }
            let standard_total = rows
                .iter()
                .find(|r| r.label.ends_with("_standard") && r.error.is_none())
                .map(|r| r.cum_total_tokens)
                .unwrap_or(0);
            print_benchmark_table(&rows, standard_total);
            println!();
        }
    }

    if run_multiturn {
        println!("=== multi-turn conversation (context growth) ===\n");
        let mut multiturn_rows: Vec<(String, MultiTurnReport)> = Vec::new();
        for cfg in BENCH_CONFIGS {
            let report = run_live_multiturn(&api_key, &model, &base_url, cfg).await;
            multiturn_rows.push((format!("multiturn_{}", cfg.label), report));
        }
        print_multiturn_table(&multiturn_rows);
        println!();
    }

    Ok(())
}
