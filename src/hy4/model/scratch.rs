//! `hy4::model::scratch` — Pre-allocated GPU scratch workspace (`MAX_M = 2048`, `MAX_VERIFY = 32`)
//! for `HYV4Flash` wide prefill, CUDA-graphed decode (`M = 1`), speculative verify (`M <= 32`),
//! External Engram gating, iHC-4 4-stream compute, Compressed Indexer (`kpool=4`), Gated MLA + sink,
//! LatentMoE (`TFP5` FP16/FP8/TFQ6-E2M1), and 5L `DFly2` speculative block drafting.

use crate::hy4::config::Hy4Config;
use crate::hy4::gpu::{MappedBuf, MAX_VERIFY_HY4};
use crate::hy4::tp::shard::Hy4Shard;
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::Arc;

pub const MAX_M: usize = 2048;
pub const ATTN_SUB_M: usize = 256;
pub const MAX_SPLIT_K: usize = 8;
pub const MAX_BATCH_DEC: usize = 16;

pub struct Hy4Scratch {
    pub max_seq_len: usize,
    pub max_groups: usize,
    // Mapped zero-copy host->device launch descriptors (100% CUDA-Graph safe!)
    pub tok_ids_dev: MappedBuf<i32>,       // [MAX_M]
    pub pos_start_dev: MappedBuf<i32>,     // [1]
    pub pos3_dev: MappedBuf<i32>,          // [MAX_M * 3]
    pub vis_pos_map_dev: MappedBuf<i32>,   // [MAX_M]
    pub eng_ple_mask_dev: MappedBuf<u8>,   // [4 * MAX_M] (all 4 engram layers)
    pub dfly_anchor_pos_dev: MappedBuf<i32>, // [1]
    pub dfly_seeds_dev: MappedBuf<u64>,    // [MAX_VERIFY_HY4]
    pub sample_seeds_dev: MappedBuf<u64>,  // [MAX_VERIFY_HY4]
    pub sample_tgt_tok_dev: MappedBuf<i32>,// [MAX_VERIFY_HY4]
    pub sample_draft_p_dev: MappedBuf<f32>,// [MAX_VERIFY_HY4]
    pub sample_out_tok_dev: MappedBuf<i32>,// [MAX_VERIFY_HY4]
    pub sample_out_p_dev: MappedBuf<f32>,  // [MAX_VERIFY_HY4]
    pub hist_tokens_dev: MappedBuf<i32>,   // [MAX_VERIFY_HY4 * 512]
    pub hist_len_dev: MappedBuf<i32>,      // [MAX_VERIFY_HY4]
    // Multi-slot batched decode indirect pointer tables (`ST-SERV-025`, `ST-GRAPH-012`)
    pub batch_pos_dev: MappedBuf<i32>,         // [MAX_BATCH_DEC]
    pub batch_kv_ptrs_dev: MappedBuf<u64>,     // [num_layers * MAX_BATCH_DEC]
    pub batch_tok_k_ptrs_dev: MappedBuf<u64>,  // [num_sparse * MAX_BATCH_DEC]
    pub batch_tok_pos3_ptrs_dev: MappedBuf<u64>, // [num_sparse * MAX_BATCH_DEC]
    pub batch_group_k_ptrs_dev: MappedBuf<u64>,  // [num_sparse * MAX_BATCH_DEC]
    pub num_sparse_layers: usize,
    // Zero-retrain DWarp Pivot-Tree descriptors & 1-launch compaction tables (`M <= MAX_VERIFY_HY4`)
    pub tree_anc_masks_dev: MappedBuf<u32>,      // [MAX_VERIFY_HY4]
    pub tree_depths_dev: MappedBuf<i32>,         // [MAX_VERIFY_HY4]
    pub tree_path_dev: MappedBuf<i32>,           // [MAX_VERIFY_HY4]
    pub compact_kv_ptrs_dev: MappedBuf<u64>,     // [num_layers]
    pub compact_tok_k_ptrs_dev: MappedBuf<u64>,  // [num_layers]
    pub compact_tok_pos3_ptrs_dev: MappedBuf<u64>, // [num_layers]
    pub compact_ring_caps_dev: MappedBuf<i32>,   // [num_layers]
    // Core residual streams & iHC-4 state
    pub vis_embeds_dev: CudaSlice<u16>,    // [4096 * H] BF16 staging
    pub streams: CudaSlice<u16>,           // [MAX_M * 4 * H] BF16
    pub h_norm: CudaSlice<u16>,            // [MAX_M * H] BF16
    pub hc_post: CudaSlice<f32>,           // [MAX_M * 4] F32
    pub block_out: CudaSlice<u16>,         // [MAX_M * H] BF16
    pub aux_out: CudaSlice<u16>,           // [MAX_M * H] BF16 (shared expert aux stream)
    pub h_collapsed: CudaSlice<u16>,       // [MAX_M * H] BF16
    pub ar_f32: CudaSlice<f32>,            // [MAX_M * H.max(vocab_gather)] F32
    // Engram staging
    pub eng_raw_bf16: CudaSlice<u16>,      // [4 * MAX_M * 1536] BF16 (pre-uploaded for 100% CUDA-graphed Engram!)
    pub eng_norm_emb: CudaSlice<u16>,      // [MAX_M * 1536] BF16
    pub eng_val_bf16: CudaSlice<u16>,      // [MAX_M * H] BF16
    pub eng_keys4_bf16: CudaSlice<u16>,    // [4 * MAX_M * H] BF16
    // Gated MLA + Indexer staging
    pub q_lora_buf: CudaSlice<u16>,        // [MAX_M * q_lora_rank]
    pub q_lora_norm: CudaSlice<u16>,       // [MAX_M * q_lora_rank]
    pub q_full: CudaSlice<u16>,            // [MAX_M * nh_max * 256]
    pub q_abs: CudaSlice<f32>,             // [MAX_M * nh_max * 576] F32
    pub kv_a_raw: CudaSlice<u16>,          // [MAX_M * 576] BF16
    pub linear_gate_act: CudaSlice<u16>,   // [MAX_M * nh_max * 256]
    pub attn_o_pre: CudaSlice<u16>,        // [MAX_M * nh_max * 256]
    pub part_o: CudaSlice<f32>,            // [MAX_SPLIT_K * MAX_M * nh_max * 512] F32
    pub part_ml: CudaSlice<f32>,           // [MAX_SPLIT_K * MAX_M * nh_max * 2] F32
    pub o_lat: CudaSlice<f32>,             // [MAX_M * nh_max * 512] F32
    pub idx_q: CudaSlice<u16>,             // [MAX_M * H_idx * 128]
    pub idx_tk_raw: CudaSlice<u16>,        // [MAX_M * 128]
    pub idx_hw_bf16: CudaSlice<u16>,       // [MAX_M * H_idx]
    pub idx_scores: CudaSlice<f32>,        // [ATTN_SUB_M * max_groups]
    pub sel_indices: CudaSlice<i32>,       // [MAX_M * topk]
    pub sel_lens: CudaSlice<i32>,          // [MAX_M]
    // Dense MLP / Shared Experts scratch
    pub mlp_gate: CudaSlice<u16>,          // [MAX_M * dense_i_max]
    pub mlp_up: CudaSlice<u16>,            // [MAX_M * dense_i_max]
    pub mlp_act: CudaSlice<u16>,           // [MAX_M * dense_i_max]
    // LatentMoE scratch
    pub moe_in: CudaSlice<u16>,            // [MAX_M * moe_hidden]
    pub moe_mid_1536: CudaSlice<u16>,      // [MAX_M * moe_hidden]
    pub router_logits: CudaSlice<u16>,     // [MAX_M * E]
    pub topk_ids: CudaSlice<i32>,          // [MAX_M * topk]
    pub topk_w: CudaSlice<f32>,            // [MAX_M * topk]
    pub moe_sorted_pairs: CudaSlice<i32>,
    pub moe_sorted_tok: CudaSlice<i32>,
    pub moe_sorted_wt: CudaSlice<f32>,
    pub moe_tile_loc: CudaSlice<i32>,
    pub moe_tile_start: CudaSlice<i32>,
    pub moe_tile_len: CudaSlice<i32>,
    pub moe_ntiles: CudaSlice<i32>,
    pub moe_a1: CudaSlice<u16>,
    pub moe_a3: CudaSlice<u16>,
    pub moe_in_sc1: CudaSlice<f32>,
    pub moe_in_sc3: CudaSlice<f32>,
    pub moe_g_raw: CudaSlice<f32>,
    pub moe_u_raw: CudaSlice<f32>,
    pub moe_mid_h128: CudaSlice<u16>,
    pub moe_mid_sc: CudaSlice<f32>,
    pub moe_w2_raw: CudaSlice<f32>,
    // Logits & TP gather
    pub logits_bf16: CudaSlice<u16>,       // [MAX_VERIFY_HY4 * vocab_local]
    pub topk_vals: CudaSlice<f32>,         // [MAX_VERIFY_HY4 * 64]
    pub topk_ids_out: CudaSlice<i32>,      // [MAX_VERIFY_HY4 * 64]
    pub tp_gather: CudaSlice<f32>,         // [world * MAX_VERIFY_HY4 * 128]
    // 5L DFly2 block workspace
    pub dfly_h: CudaSlice<u16>,            // [8 * H] (pristine post-trunk states for Pivot-Tree!)
    pub dfly_h_corr: CudaSlice<u16>,       // [8 * H] (non-destructive hidden_correction output!)
    pub dfly_h_prev: CudaSlice<u16>,       // [MAX_VERIFY_HY4 * H]
    pub dfly_cat: CudaSlice<u16>,          // [8 * 2 * H]
    pub dfly_f: CudaSlice<u16>,            // [8 * H]
    pub dfly_blk_kv: CudaSlice<u16>,       // [8 * 576]
    pub dfly_blk_slots_dev: CudaSlice<i32>, // [8] = [0..8) for DFly block KV slot indexing
    pub dfly_logits: CudaSlice<u16>,       // [8 * vocab_local]
    pub dfly_shortlist_ids: CudaSlice<i32>,  // [8 * 512]
    pub dfly_shortlist_vals: CudaSlice<f32>, // [8 * 512]
    pub dfly_q_ids_dev: MappedBuf<i32>,      // [8 * 64] exact top-64 draft dist ids for Sun Alg. 2
    pub dfly_q_probs_dev: MappedBuf<f32>,    // [8 * 64] exact top-64 draft dist probs for Sun Alg. 2
    pub dfly_conf: CudaSlice<u16>,         // [8]
    pub schema_words_dev: MappedBuf<u32>,  // [MAX_VERIFY_HY4 * vocab_words]
    pub schema_flags_dev: MappedBuf<i32>,  // [MAX_VERIFY_HY4]
}

impl Hy4Scratch {
    pub fn alloc(dev: &Arc<CudaDevice>, cfg: &Hy4Config, shard: &Hy4Shard, max_seq_len: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let max_groups = max_seq_len.div_ceil(cfg.index_kpool).max(64);
        let nh_max = shard.sparse_n_heads().max(shard.swa_n_heads());
        let ql = cfg.q_lora_rank;
        let dense_i_max = shard.dense_inter_local().max(shard.shared_inter_local());
        let moe_h = cfg.moe_hidden_size;
        let moe_i_loc = shard.moe_inter_local(cfg.moe_intermediate_size);
        let topk = cfg.num_experts_per_tok;
        let max_pairs = MAX_M * topk;
        let max_tiles = (max_pairs / 16 + cfg.n_routed_experts + 16).max(max_pairs + 16);
        let num_sparse_layers = cfg
            .layer_attn
            .iter()
            .filter(|k| matches!(k, crate::hy4::config::LayerAttnKind::IndexedSparse))
            .count()
            .max(1);

        let sc = Self {
            max_seq_len,
            max_groups,
            tok_ids_dev: MappedBuf::alloc_zeros(dev, MAX_M)?,
            pos_start_dev: MappedBuf::alloc_zeros(dev, 1)?,
            pos3_dev: MappedBuf::alloc_zeros(dev, MAX_M * 3)?,
            vis_pos_map_dev: MappedBuf::alloc_zeros(dev, MAX_M)?,
            eng_ple_mask_dev: MappedBuf::alloc_zeros(dev, 4 * MAX_M)?,
            dfly_anchor_pos_dev: MappedBuf::alloc_zeros(dev, 1)?,
            dfly_seeds_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            sample_seeds_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            sample_tgt_tok_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            sample_draft_p_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            sample_out_tok_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            sample_out_p_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            hist_tokens_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4 * 512)?,
            hist_len_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            batch_pos_dev: MappedBuf::alloc_zeros(dev, MAX_BATCH_DEC)?,
            batch_kv_ptrs_dev: MappedBuf::alloc_zeros(dev, cfg.num_hidden_layers.max(1) * MAX_BATCH_DEC)?,
            batch_tok_k_ptrs_dev: MappedBuf::alloc_zeros(dev, num_sparse_layers * MAX_BATCH_DEC)?,
            batch_tok_pos3_ptrs_dev: MappedBuf::alloc_zeros(dev, num_sparse_layers * MAX_BATCH_DEC)?,
            batch_group_k_ptrs_dev: MappedBuf::alloc_zeros(dev, num_sparse_layers * MAX_BATCH_DEC)?,
            num_sparse_layers,
            tree_anc_masks_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            tree_depths_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            tree_path_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
            compact_kv_ptrs_dev: MappedBuf::alloc_zeros(dev, cfg.num_hidden_layers.max(1))?,
            compact_tok_k_ptrs_dev: MappedBuf::alloc_zeros(dev, cfg.num_hidden_layers.max(1))?,
            compact_tok_pos3_ptrs_dev: MappedBuf::alloc_zeros(dev, cfg.num_hidden_layers.max(1))?,
            compact_ring_caps_dev: MappedBuf::alloc_zeros(dev, cfg.num_hidden_layers.max(1))?,
            vis_embeds_dev: dev.alloc_zeros::<u16>(4096 * h)?,
            streams: dev.alloc_zeros::<u16>(MAX_M * cfg.hc_mult * h)?,
            h_norm: dev.alloc_zeros::<u16>(MAX_M * h)?,
            hc_post: dev.alloc_zeros::<f32>(MAX_M * cfg.hc_mult)?,
            block_out: dev.alloc_zeros::<u16>(MAX_M * h)?,
            aux_out: dev.alloc_zeros::<u16>(MAX_M * h)?,
            h_collapsed: dev.alloc_zeros::<u16>(MAX_M * h)?,
            ar_f32: dev.alloc_zeros::<f32>(MAX_M * h)?,
            eng_raw_bf16: dev.alloc_zeros::<u16>(4 * MAX_M * 1536)?,
            eng_norm_emb: dev.alloc_zeros::<u16>(MAX_M * 1536)?,
            eng_val_bf16: dev.alloc_zeros::<u16>(MAX_M * h)?,
            eng_keys4_bf16: dev.alloc_zeros::<u16>(4 * MAX_M * h)?,
            q_lora_buf: dev.alloc_zeros::<u16>(MAX_M * ql)?,
            q_lora_norm: dev.alloc_zeros::<u16>(MAX_M * ql)?,
            q_full: dev.alloc_zeros::<u16>(MAX_M * nh_max * 256)?,
            q_abs: dev.alloc_zeros::<f32>(MAX_M * nh_max * 576)?,
            kv_a_raw: dev.alloc_zeros::<u16>(MAX_M * 576)?,
            linear_gate_act: dev.alloc_zeros::<u16>(MAX_M * nh_max * 256)?,
            attn_o_pre: dev.alloc_zeros::<u16>(MAX_M * nh_max * 256)?,
            part_o: dev.alloc_zeros::<f32>(MAX_SPLIT_K * MAX_VERIFY_HY4 * nh_max * 512)?,
            part_ml: dev.alloc_zeros::<f32>(MAX_SPLIT_K * MAX_VERIFY_HY4 * nh_max * 2)?,
            o_lat: dev.alloc_zeros::<f32>(MAX_VERIFY_HY4 * nh_max * 512)?,
            idx_q: dev.alloc_zeros::<u16>(MAX_M * cfg.index_n_heads * cfg.index_head_dim)?,
            idx_tk_raw: dev.alloc_zeros::<u16>(MAX_M * cfg.index_head_dim)?,
            idx_hw_bf16: dev.alloc_zeros::<u16>(MAX_M * cfg.index_n_heads)?,
            idx_scores: dev.alloc_zeros::<f32>(ATTN_SUB_M * max_groups)?,
            sel_indices: dev.alloc_zeros::<i32>(MAX_M * cfg.index_topk)?,
            sel_lens: dev.alloc_zeros::<i32>(MAX_M)?,
            mlp_gate: dev.alloc_zeros::<u16>(MAX_M * dense_i_max)?,
            mlp_up: dev.alloc_zeros::<u16>(MAX_M * dense_i_max)?,
            mlp_act: dev.alloc_zeros::<u16>(MAX_M * dense_i_max)?,
            moe_in: dev.alloc_zeros::<u16>(MAX_M * moe_h)?,
            moe_mid_1536: dev.alloc_zeros::<u16>(MAX_M * moe_h)?,
            router_logits: dev.alloc_zeros::<u16>(MAX_M * cfg.n_routed_experts)?,
            topk_ids: dev.alloc_zeros::<i32>(max_pairs)?,
            topk_w: dev.alloc_zeros::<f32>(max_pairs)?,
            moe_sorted_pairs: dev.alloc_zeros::<i32>(max_pairs)?,
            moe_sorted_tok: dev.alloc_zeros::<i32>(max_pairs)?,
            moe_sorted_wt: dev.alloc_zeros::<f32>(max_pairs)?,
            moe_tile_loc: dev.alloc_zeros::<i32>(max_tiles)?,
            moe_tile_start: dev.alloc_zeros::<i32>(max_tiles)?,
            moe_tile_len: dev.alloc_zeros::<i32>(max_tiles)?,
            moe_ntiles: dev.alloc_zeros::<i32>(1)?,
            moe_a1: dev.alloc_zeros::<u16>(max_pairs * moe_h)?,
            moe_a3: dev.alloc_zeros::<u16>(max_pairs * moe_h)?,
            moe_in_sc1: dev.alloc_zeros::<f32>(max_pairs * (moe_h / 128))?,
            moe_in_sc3: dev.alloc_zeros::<f32>(max_pairs * (moe_h / 128))?,
            moe_g_raw: dev.alloc_zeros::<f32>(max_pairs * moe_i_loc)?,
            moe_u_raw: dev.alloc_zeros::<f32>(max_pairs * moe_i_loc)?,
            moe_mid_h128: dev.alloc_zeros::<u16>(max_pairs * moe_i_loc)?,
            moe_mid_sc: dev.alloc_zeros::<f32>(max_pairs * (moe_i_loc / 128))?,
            moe_w2_raw: dev.alloc_zeros::<f32>(MAX_VERIFY_HY4 * topk * moe_h)?,
            logits_bf16: dev.alloc_zeros::<u16>(MAX_VERIFY_HY4 * shard.vocab_local())?,
            topk_vals: dev.alloc_zeros::<f32>(MAX_VERIFY_HY4 * 64)?,
            topk_ids_out: dev.alloc_zeros::<i32>(MAX_VERIFY_HY4 * 64)?,
            tp_gather: dev.alloc_zeros::<f32>(shard.world * MAX_VERIFY_HY4 * 128)?,
            dfly_h: dev.alloc_zeros::<u16>(8 * h)?,
            dfly_h_corr: dev.alloc_zeros::<u16>(8 * h)?,
            dfly_h_prev: dev.alloc_zeros::<u16>(MAX_VERIFY_HY4 * h)?,
            dfly_cat: dev.alloc_zeros::<u16>(8 * 2 * h)?,
            dfly_f: dev.alloc_zeros::<u16>(8 * h)?,
            dfly_blk_kv: dev.alloc_zeros::<u16>(8 * 576)?,
            dfly_blk_slots_dev: dev.htod_sync_copy(&[0i32, 1, 2, 3, 4, 5, 6, 7])?,
            dfly_logits: dev.alloc_zeros::<u16>(8 * shard.vocab_local())?,
            dfly_shortlist_ids: dev.alloc_zeros::<i32>(8 * 512)?,
            dfly_shortlist_vals: dev.alloc_zeros::<f32>(8 * 512)?,
            dfly_q_ids_dev: MappedBuf::alloc_zeros(dev, 8 * 64)?,
            dfly_q_probs_dev: MappedBuf::alloc_zeros(dev, 8 * 64)?,
            dfly_conf: dev.alloc_zeros::<u16>(8)?,
            schema_words_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4 * cfg.vocab_size.div_ceil(32))?,
            schema_flags_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_HY4)?,
        };
        dev.synchronize()?;
        Ok(sc)
    }
}
