//! Benchmark config matrix rows shared by scenario runners.

use superglue::tools::ToolMode;

/// One row in the comparison benchmark matrix.
pub struct BenchConfig {
    pub label: &'static str,
    pub tool_mode: ToolMode,
    pub condense_tool_messages: bool,
    pub aaak_tool_condensing: bool,
}

pub const BENCH_CONFIGS: &[BenchConfig] = &[
    BenchConfig {
        label: "standard",
        tool_mode: ToolMode::Standard,
        condense_tool_messages: false,
        aaak_tool_condensing: false,
    },
    BenchConfig {
        label: "dynamic",
        tool_mode: ToolMode::Dynamic,
        condense_tool_messages: false,
        aaak_tool_condensing: false,
    },
    BenchConfig {
        label: "condense_plain",
        tool_mode: ToolMode::Standard,
        condense_tool_messages: true,
        aaak_tool_condensing: false,
    },
    BenchConfig {
        label: "condense_aaak",
        tool_mode: ToolMode::Standard,
        condense_tool_messages: true,
        aaak_tool_condensing: true,
    },
    BenchConfig {
        label: "dynamic_condense_aaak",
        tool_mode: ToolMode::Dynamic,
        condense_tool_messages: true,
        aaak_tool_condensing: true,
    },
    BenchConfig {
        label: "code",
        tool_mode: ToolMode::Code,
        condense_tool_messages: false,
        aaak_tool_condensing: false,
    },
    BenchConfig {
        label: "code_condense",
        tool_mode: ToolMode::Code,
        condense_tool_messages: true,
        aaak_tool_condensing: false,
    },
];
