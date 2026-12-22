//! Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) family — architecture, tokenizer, chat
//! encoder, weight loader, GPU forward and OpenAI-compatible server.
//!
//! A separate family tree (like ling32 / kimi31): hybrid 72-sublayer trunk (32 Gated DeltaProduct
//! linear-attention mixers + 8 NoPE sparse MQA/DSA mixers; 28 shortcut latent MoE FFNs + 4 dense
//! squared-ReLU FFNs), 3-stream BF16 wide residual, built-in MTP head, Pixtral vision tower.
//! Target pack: Mistral consolidated `params.json` + `tekken.json` + 4 safetensors shards
//! (official MXFP4 experts or the sojufx NVFP4 repack).

pub mod config;
pub mod tok;
pub mod chat;
pub mod gpu;
pub mod weights;
pub mod model;
pub mod sched;
pub mod serve;
pub mod tp;
pub mod vision;
pub mod tool_calls;

/// CLI-1: the Mistral 5 family reads its options from the shared option registry, never
/// from the environment. Family flags are named `--mistral5-<lowercase-kebab>`; this maps
/// the historical `MISTRAL5_*` env names the call sites still carry to their registry row.
pub(crate) fn opt_var(env_name: &str) -> Result<String, std::env::VarError> {
    let flag = env_name
        .strip_prefix("MISTRAL5_")
        .map(|r| format!("mistral5-{}", r.to_ascii_lowercase().replace('_', "-")))
        .unwrap_or_else(|| env_name.to_ascii_lowercase().replace('_', "-"));
    crate::opts::lookup(&flag)
        .and_then(|id| crate::opts::var(id).ok())
        .ok_or(std::env::VarError::NotPresent)
}

/// Registry boolean (on/off spellings), defaulting when the option is unset.
pub(crate) fn opt_bool(env_name: &str, default: bool) -> bool {
    match opt_var(env_name) {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => false,
            "1" | "true" | "yes" | "on" => true,
            _ => default,
        },
        Err(_) => default,
    }
}

/// Registry usize, defaulting when unset or unparseable.
pub(crate) fn opt_usize(env_name: &str, default: usize) -> usize {
    opt_var(env_name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}
