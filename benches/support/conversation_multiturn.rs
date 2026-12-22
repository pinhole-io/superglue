//! Multi-turn prompts and system text for context-growth benchmarks.

use superglue::context::SummarizeContextConfig;
use superglue::tools::ToolMode;

/// User prompts for the multi-turn context-growth benchmark (~12 turns).
pub const MULTITURN_PROMPTS: &[&str] = &[
    "What are our API rate limits per key?",
    "Summarize the audit_events table columns.",
    "What's the weather in Paris right now?",
    "How do we configure connection pool timeout_ms?",
    "Explain AAAK [AT] blocks vs plain condensing.",
    "Get the weather in Tokyo.",
    "When does summarize_context fire?",
    "What cookie flags do we require on session tokens?",
    "What's the weather in London?",
    "How many LLM rounds does dynamic routing add?",
    "Get the weather in Berlin.",
    "Recap the key points from our discussion so far.",
];

/// Max LLM rounds allowed per user turn in the multi-turn context-growth benchmark.
pub const MULTITURN_MAX_TOOL_ROUNDS: u32 = 20;

/// Summarize settings for the multi-turn context-growth benchmark.
#[must_use]
pub fn summarize_config_multiturn() -> SummarizeContextConfig {
    SummarizeContextConfig {
        enabled: true,
        threshold: 12,
        keep_recent: 4,
        // Trigger summarization during the ~12-turn fixture (~2.5k serialized chars).
        max_chars: 2_000,
        ..SummarizeContextConfig::default()
    }
}

#[must_use]
pub fn aaak_compression_enabled_multiturn(aaak_tool_condensing: bool) -> bool {
    aaak_tool_condensing
}

const CODE_MODE_RULES: &str = "CRITICAL tool rules:
- Call request_tools first. The catalog is not a final answer — next call the `code` tool.
- Do not call get_time or other static tools unless the user asked for the current time.
- Write async JavaScript only. Example: const w = await tools.get_weather({city:\"Paris\"}); return {temp_f: w.temp_f};
- Always `await tools.<name>(args)` (or use `await Promise.all([...])` for parallel calls).
- After the `code` result, reply in plain text with no more tool calls.
- [AT] blocks and [Tool Results] blocks are completed tool output — never call tools in response to them.";

#[must_use]
pub fn multiturn_system_prompt(aaak_tool_condensing: bool, tool_mode: ToolMode) -> String {
    let base = "You are a helpful assistant in a long technical conversation. Answer concisely. \
Use tools only when the user asks for live data (e.g. current weather).";
    let anti_loop = if tool_mode == ToolMode::Code {
        format!(
            "{CODE_MODE_RULES}
- For factual or config questions, answer from knowledge without tools unless live data is required.
- Weather requests: request_tools, then one `code` script that calls get_weather once for the requested city.
- Do not fetch weather for cities the user did not ask for."
        )
    } else {
        "CRITICAL tool rules:
- For factual or config questions, answer from knowledge without tools unless live data is required.
- Weather requests: call get_weather exactly once for the requested city, then give a plain-text answer.
- [AT] blocks and [Tool Results] blocks are completed tool output — never call tools in response to them.
- Never call the same tool twice for one user message. Do not fetch weather for cities the user did not ask for.
- After any tool result, your next message must be the final plain-text answer with no further tool calls."
            .to_string()
    };

    if aaak_tool_condensing {
        format!(
            "{base}\n\n{}\n\n{anti_loop}",
            superglue::context::AaakCompressor::get_spec_preamble()
        )
    } else {
        format!("{base}\n\n{anti_loop}")
    }
}
