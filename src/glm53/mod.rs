//! `glm53` — Native SM121a GB10 inference & Velo-Fabric serving family for **both**:
//!   1. **`zai-org/GLM-5.3`** (`GlmMoeDsaForCausalLM`, `model_type: "glm_moe_dsa"`):
//!      - 78 layers + bundled NextN MTP `L78`, `H=6144`, `256` experts top-8, RoPE-64 interleaved MLA +
//!        21 `"full"` / 57 `"shared"` DSA indexer layers (`index_topk=2048`), EXL3 MCG (`0xCBAC1FED`)
//!      - Paired with `RedHatAI/GLM-5.3-speculator.dspark` & `incoai/GLM-5.3-DFlash2`
//!   2. **`zai-org/GLM-5.3-Flash`** (`Glm5NextForConditionalGeneration`, `model_type: "glm5_next"`):
//!      - 45 layers + single-stream NextN MTP `L45`, `H=4096`, `288` experts top-8, 4-stream mHC
//!        (20-iter Sinkhorn-Knopp), 34 KDA (`gate_lower_bound=-5.0`, 0-ULP rollback) + 11 NoPE-MLA
//!        (`index_kpool=4`), clamped SwiGLU (`10.0`), 24-block Vision Tower, EXL3 MUL1 (`0x83DCD12D`)
//!      - Paired with `RedHatAI/GLM-5.3-Flash-speculator.dspark` & `incoai/GLM-5.3-Flash-DFlash2`

pub mod chat;
pub mod cli;
pub mod config;
pub mod cpu;
pub mod drafter;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod serve;
pub mod tok;
pub mod tp;
pub mod vision;
