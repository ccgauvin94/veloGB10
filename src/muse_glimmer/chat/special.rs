//! Fixed special vocabulary IDs & `to=self`-aware JSON Schema FSM guard for Muse-Glimmer-1.5.

use std::sync::Arc;

pub const TOK_BOS: u32 = 200_000;
pub const TOK_EOTEXT: u32 = 200_001;
pub const TOK_EOM: u32 = 200_007;
pub const TOK_EOT: u32 = 200_008;
pub const TOK_PAD: u32 = 200_018;
pub const TOK_START: u32 = 200_022;
pub const TOK_MESSAGE: u32 = 200_023;
pub const TOK_IMG_START: u32 = 200_080;
pub const TOK_IMG_END: u32 = 200_081;
pub const TOK_VID_START: u32 = 200_082;
pub const TOK_VID_END: u32 = 200_083;
pub const TOK_VID_FRAME_SEP: u32 = 200_087;
pub const TOK_IMAGE: u32 = 200_090;
pub const TOK_VIDEO: u32 = 200_091;
pub const TOK_PATCH: u32 = 200_092;
pub const TOK_DFLASH_MASK: u32 = 201_818;

#[inline]
pub fn is_stop_token(id: u32, eos_ids: &[u32]) -> bool {
    id == TOK_EOTEXT || id == TOK_EOT || eos_ids.contains(&id)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchemaPhase {
    HeaderOrSelf,
    JsonBody,
}

/// JSON Schema FSM guard that lets Harmony `to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>`
/// reasoning complete cleanly BEFORE locking the `to=user` payload onto `SchemaTracker`.
#[derive(Clone)]
pub struct MuseSchemaGuard {
    tracker: crate::json_schema::SchemaTracker,
    phase: SchemaPhase,
    vocab_size: usize,
    thinking_mask: Arc<Vec<u32>>,
    tail: Vec<u32>,
    in_user_body: bool,
}

impl MuseSchemaGuard {
    pub fn new(
        mask: Arc<crate::json_schema::SchemaMask>,
        vocab_size: usize,
        allow_thinking: bool,
        prompt_ends_with_user_header: bool,
    ) -> Self {
        let nw = crate::json_schema::vocab_words(vocab_size);
        let mut thinking_mask = vec![0xFFFF_FFFFu32; nw];
        // Disallow premature EOS / turn-end inside `to=self` reasoning before `to=user<|message|>`.
        for &stop in &[TOK_EOTEXT, TOK_EOT, TOK_BOS, TOK_PAD] {
            let idx = (stop as usize) >> 5;
            if idx < nw {
                thinking_mask[idx] &= !(1u32 << (stop & 31));
            }
        }
        let start_json = !allow_thinking && prompt_ends_with_user_header;
        Self {
            tracker: crate::json_schema::SchemaTracker::new(mask),
            phase: if start_json {
                SchemaPhase::JsonBody
            } else {
                SchemaPhase::HeaderOrSelf
            },
            vocab_size,
            thinking_mask: Arc::new(thinking_mask),
            tail: Vec::with_capacity(16),
            in_user_body: start_json,
        }
    }

    pub fn current_bitset(&self) -> Option<Arc<Vec<u32>>> {
        match self.phase {
            SchemaPhase::HeaderOrSelf => Some(Arc::clone(&self.thinking_mask)),
            SchemaPhase::JsonBody => self.tracker.allowed_bitset(),
        }
    }

    pub fn pack_single_row(&self) -> Option<(Vec<u32>, Vec<i32>, usize)> {
        crate::json_schema::pack_row_bitsets(&[self.current_bitset()], self.vocab_size)
    }

    pub fn build_verify_rows(
        &self,
        draft_tokens: &[u32],
        tok: Option<&crate::tokenizer::QwenTokenizer>,
    ) -> Option<(Vec<u32>, Vec<i32>, usize)> {
        let m = 1 + draft_tokens.len();
        let mut sim = self.clone();
        let mut rows = Vec::with_capacity(m);
        rows.push(sim.current_bitset());
        for &dt in draft_tokens {
            if let Some(t) = tok {
                sim.step(dt, t);
            }
            rows.push(sim.current_bitset());
        }
        crate::json_schema::pack_row_bitsets(&rows, self.vocab_size)
    }

    pub fn step(&mut self, token: u32, tok: &crate::tokenizer::QwenTokenizer) {
        match self.phase {
            SchemaPhase::HeaderOrSelf => {
                self.tail.push(token);
                if self.tail.len() > 24 {
                    let drop_n = self.tail.len() - 24;
                    self.tail.drain(..drop_n);
                }
                if token == TOK_MESSAGE && !self.in_user_body {
                    let s = tok.decode(&self.tail, false).unwrap_or_default();
                    if s.contains("to=user") {
                        self.in_user_body = true;
                        self.phase = SchemaPhase::JsonBody;
                    }
                }
            }
            SchemaPhase::JsonBody => {
                if token == TOK_EOT || token == TOK_EOTEXT {
                    return;
                }
                let _ = tok;
                self.tracker.step(token);
            }
        }
    }
}
