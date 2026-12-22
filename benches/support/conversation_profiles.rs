//! GlueLLM-style tool-chain and multi-turn profiles for context optimization.

#[path = "conversation_chain.rs"]
mod conversation_chain;
#[path = "conversation_multiturn.rs"]
mod conversation_multiturn;

pub use conversation_chain::{
    ConversationProfile, benchmark_system_prompt, fat_benchmark_system_prompt,
};
pub use conversation_multiturn::{
    MULTITURN_MAX_TOOL_ROUNDS, MULTITURN_PROMPTS, aaak_compression_enabled_multiturn,
    multiturn_system_prompt, summarize_config_multiturn,
};
