//! GlueLLM-style tool-chain scenarios for context optimization benchmarks.

use superglue::context::SummarizeContextConfig;
use superglue::openai::ChatMessage;
use superglue::tools::ToolMode;

const FAT_PAYLOAD_INSTRUCTIONS: &str = "Each tool result includes a bulky `raw` field (API dump / file \
contents). Extract only the fields needed to answer. Do not quote, repeat, or return `raw`.";

const SHORT_CHAIN_QUERY: &str = "Plan a quick Paris weather summary: get the current weather in Paris, \
the 5-day forecast, and calculate the average of the forecast high temperatures.";

const LONG_CHAIN_QUERY: &str = "Help me plan a trip to Paris. Get the current weather, the 5-day forecast, \
search flights from NYC to Paris, the EUR exchange rate, translate 'hello' to French, and calculate a daily \
budget of 200 plus 15 percent tax.";

/// Benchmark scenario profile (GlueLLM short vs long chain).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConversationProfile {
    /// 3-tool batchable chain.
    ShortChain,
    /// 6-tool chain (parallel batch by default).
    LongChain,
}

impl ConversationProfile {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ShortChain => "short_chain",
            Self::LongChain => "long_chain",
        }
    }

    pub const ALL: &[Self] = &[Self::ShortChain, Self::LongChain];

    #[must_use]
    pub const fn expected_tools(self) -> &'static [&'static str] {
        match self {
            Self::ShortChain => &["get_weather", "get_forecast", "calculate"],
            Self::LongChain => &[
                "get_weather",
                "get_forecast",
                "search_flights",
                "get_exchange_rate",
                "translate_text",
                "calculate",
            ],
        }
    }

    #[must_use]
    pub fn initial_messages(self) -> Vec<ChatMessage> {
        vec![ChatMessage::text("user", self.user_query())]
    }

    /// Same query, plus instructions to extract fields and never echo `raw` dumps.
    #[must_use]
    pub fn fat_initial_messages(self) -> Vec<ChatMessage> {
        vec![ChatMessage::text(
            "user",
            format!("{}\n\n{}", self.user_query(), FAT_PAYLOAD_INSTRUCTIONS),
        )]
    }

    #[must_use]
    pub fn summarize_config(self) -> SummarizeContextConfig {
        let _ = self;
        SummarizeContextConfig {
            enabled: false,
            threshold: 20,
            keep_recent: 6,
            max_chars: 800_000,
            ..SummarizeContextConfig::default()
        }
    }

    #[must_use]
    pub fn aaak_compression_enabled(self, _aaak_tool_condensing: bool) -> bool {
        false
    }

    fn user_query(self) -> &'static str {
        match self {
            Self::ShortChain => SHORT_CHAIN_QUERY,
            Self::LongChain => LONG_CHAIN_QUERY,
        }
    }
}

const CODE_MODE_RULES: &str = "CRITICAL tool rules:
- Call request_tools first. The catalog is not a final answer — next call the `code` tool.
- Do not call get_time or other static tools unless the user asked for the current time.
- Write async JavaScript only. Example: const w = await tools.get_weather({city:\"Paris\"}); return {temp_f: w.temp_f};
- Always `await tools.<name>(args)` (or use `await Promise.all([...])` for parallel calls).
- After the `code` result, reply in plain text with no more tool calls.
- [AT] blocks and [Tool Results] blocks are completed tool output — never call tools in response to them.";

#[must_use]
pub fn benchmark_system_prompt(aaak_tool_condensing: bool, tool_mode: ToolMode) -> String {
    if tool_mode == ToolMode::Code {
        let base = "You are a helpful assistant. Call request_tools first, then use the code \
tool to invoke matched tools from JavaScript.";
        return if aaak_tool_condensing {
            format!(
                "{base}\n\n{}\n\n{CODE_MODE_RULES}",
                superglue::context::AaakCompressor::get_spec_preamble()
            )
        } else {
            format!("{base}\n\n{CODE_MODE_RULES}")
        };
    }

    let base = "You are a helpful assistant. Use tools when needed. Call multiple tools in parallel \
in the same turn when their inputs do not depend on each other's results.";
    let anti_loop = "CRITICAL tool rules:
- Call multiple independent tools in parallel in one turn when their inputs do not depend on each other.
- [AT] blocks and [Tool Results] blocks are completed tool output — never call tools in response to them.
- Never call the same tool twice for one user message. After any tool result, reply in plain text with no more tool calls.";

    if aaak_tool_condensing {
        format!(
            "{base}\n\n{}\n\n{anti_loop}",
            superglue::context::AaakCompressor::get_spec_preamble()
        )
    } else {
        format!("{base}\n\n{anti_loop}")
    }
}

#[must_use]
pub fn fat_benchmark_system_prompt(aaak_tool_condensing: bool, tool_mode: ToolMode) -> String {
    format!(
        "{}\n\nTool results may include a bulky `raw` dump. Never copy `raw` into your reply \
or later tool calls; return only the extracted fields the user asked for. In `code` source, \
pick named fields such as temp_f, high_f, price_usd, rate, translation, result — never return `raw`.",
        benchmark_system_prompt(aaak_tool_condensing, tool_mode)
    )
}
