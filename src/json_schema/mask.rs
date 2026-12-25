//! `SchemaMask` and `VocabTable`: the public constrained-decoding API (states, `allowed`, `step`, completion, defer-until,
//! summary). Another `impl SchemaMask` block with the internals lives in `walk.rs` (map in `mod.rs`).

use super::*;

// ===========================================================================================
// Public API
// ===========================================================================================

/// A compiled schema: byte-level machine + token-level allowed sets, lazily built.
#[derive(Debug)]
pub struct SchemaMask {
    pub(super) schemas: Vec<Schema>,
    pub(super) root: u32,
    /// Index 0 is always the universal permissive schema (`Ty::Any`), used for additional
    /// properties and for `{"type":"array"}` without `items`.
    pub(super) start: u32,
    pub(super) interner: Mutex<Interner>,
    /// `state -> allowed bitset`. Computed on demand; states are interned so identical machine
    /// snapshots share one entry.
    pub(super) cache: Mutex<HashMap<u32, Arc<Vec<u32>>>>,
    /// `mask key -> allowed bitset` (see [`SchemaMask::mask_key`]): states that differ only in a
    /// string's character count, where the count cannot change the allowed set, share one entry.
    /// Without it every token inside a free-text string is a new state and a full trie walk.
    pub(super) mask_cache: Mutex<HashMap<Machine, Arc<Vec<u32>>>>,
    /// GaaD (`|V_valid| == 1`): cached sole forced token per state (`Some(tok)` iff exactly 1
    /// vocabulary token is allowed in `state`, else `None`).
    pub(super) forced_cache: Mutex<HashMap<u32, Option<u32>>>,
    /// Shared, immutable byte trie of the model vocabulary (see [`VocabTable`]): built once per
    /// process and handed to every request's mask, instead of rebuilding a 248K-entry trie per
    /// request.
    pub(super) vocab: Arc<Vocab>,
    pub(super) vocab_size: usize,
    pub(super) words: usize,
    /// When `Some(tok)`, the mask is NOT applied until the lane has emitted `tok` (the model's
    /// think-close token): a request whose prompt opens a reasoning block reasons freely, and
    /// only the answer after the block is constrained. `None` = constrained from the first token.
    pub(super) defer_until: Option<u32>,
    /// Optional think-open token (e.g. Tekken `[THINK]`) for chat templates that do NOT open a
    /// reasoning block inside the prompt: token 0 must be either a valid JSON schema starter OR
    /// `optional_open`; choosing `optional_open` defers until `defer_until`, while any JSON starter
    /// arms the schema immediately so skipping reasoning cannot bypass the constraint.
    pub(super) optional_open: Option<u32>,
    /// Cached bitset union `allowed(start) ∪ {optional_open}` for the token-0 `pending_open` guard.
    pub(super) defer_start_union: Mutex<Option<Arc<Vec<u32>>>>,
    /// Original OpenAI `response_format` JSON payload (enables TP ranks to rebuild the identical
    /// deterministic FSM locally with zero per-step network overhead).
    pub(super) source_rf: Option<Value>,
    /// Cap on consecutive structural whitespace bytes (`--json-schema-max-ws`, `0..=MAX_WS_RUN`).
    pub(super) max_ws: u8,
}

/// A model vocabulary prepared for constrained decoding: token id -> raw output bytes plus the
/// byte trie `allowed()` walks. Immutable after `build`; share it with `Arc` across requests and
/// attach it with [`SchemaMask::set_vocab_table`].
#[derive(Debug, Clone)]
pub struct VocabTable {
    vocab: Arc<Vocab>,
    size: usize,
}

impl VocabTable {
    /// `pieces` = (token id, the exact bytes that token adds to the output text). Special /
    /// control tokens must be left out (or given empty bytes): they are never allowed.
    pub fn build(pieces: Vec<(u32, Vec<u8>)>) -> Self {
        let (v, size) = Vocab::build(pieces);
        VocabTable { vocab: Arc::new(v), size }
    }

    /// Number of token ids covered (max id + 1).
    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

impl SchemaMask {
    /// The start state id.
    pub fn start_state(&self) -> u32 {
        self.start
    }

    /// O(1) check whether `state`'s allowed bitset is already cached (without triggering a trie walk).
    #[inline]
    pub fn is_state_cached(&self, state: u32) -> bool {
        lock(&self.cache).contains_key(&state)
    }

    /// Allowed-token bitset for `state`: `vocab_words(vocab_size)` little-endian `u32` words,
    /// bit `t` set = token `t` is allowed. Cached; safe to call from several threads.
    ///
    /// Returns an all-zero bitset if `set_vocab` was never called (`fail closed`: nothing is
    /// emitted rather than unconstrained text).
    pub fn allowed(&self, state: u32) -> Arc<Vec<u32>> {
        if let Some(hit) = lock(&self.cache).get(&state).cloned() {
            return hit;
        }
        let arc = match self.machine(state) {
            Some(m) => self.allowed_for(&m),
            None => Arc::new(vec![0u32; self.words]),
        };
        lock(&self.cache).insert(state, arc.clone());
        arc
    }

    /// GaaD (`|V_valid| == 1`): returns `Some(tok)` iff `tok` is the ONLY valid continuation token
    /// in `state`. Whenever this returns `Some(tok)`, the masked target distribution has exact
    /// probability `1.0` on `tok` at ANY `temperature >= 0`, `top_p`, `top_k`, `min_p`, and finite
    /// penalties — enabling 100% lossless zero-draft speculative commits.
    pub fn forced_token(&self, state: u32) -> Option<u32> {
        if let Some(&hit) = lock(&self.forced_cache).get(&state) {
            return hit;
        }
        let bits = self.allowed(state);
        let mut sole: Option<u32> = None;
        for (wi, &w) in bits.iter().enumerate() {
            if w == 0 {
                continue;
            }
            if w.count_ones() > 1 || sole.is_some() {
                sole = None;
                break;
            }
            let tid = (wi * 32 + w.trailing_zeros() as usize) as u32;
            if (tid as usize) < self.vocab_size {
                sole = Some(tid);
            } else {
                sole = None;
                break;
            }
        }
        lock(&self.forced_cache).insert(state, sole);
        sole
    }

    /// Follow consecutive `|V_valid| == 1` forced states starting at `start_state`, returning up to
    /// `max_len` guaranteed-accepted tokens (stopping before completion or any non-singleton state).
    pub fn forced_chain(&self, start_state: u32, max_len: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let mut st = start_state;
        while out.len() < max_len {
            if self.is_complete(st) {
                break;
            }
            let Some(tok) = self.forced_token(st) else {
                break;
            };
            let Some(ns) = self.step(st, tok) else {
                break;
            };
            out.push(tok);
            st = ns;
        }
        out
    }

    /// Allowed set of a machine snapshot, shared through `mask_cache` by [`SchemaMask::mask_key`].
    fn allowed_for(&self, m: &Machine) -> Arc<Vec<u32>> {
        let key = self.mask_key(m);
        if let Some(hit) = lock(&self.mask_cache).get(&key).cloned() {
            return hit;
        }
        let a = Arc::new(match self.allowed_len_bounded(m) {
            Some(bits) => bits,
            None => self.compute_allowed_machine(m),
        });
        lock(&self.mask_cache).insert(key, a.clone());
        a
    }

    /// Inside a value string whose minLength / maxLength can refuse the next token, derive the
    /// allowed set from the length-free set of the same position instead of walking the trie.
    ///
    /// The string's character count only gates acceptance: it never changes what the bytes
    /// parse to. It only grows while a token is fed, and a token is refused by it exactly when
    /// the count after its last in-string byte exceeds maxLength, or the string closes below
    /// minLength. From an interior state (no pending escape or UTF-8 sequence) the characters a
    /// token adds depend only on its bytes ([`Vocab::str_run`]), so
    ///
    /// `allowed = base ∩ { t : added(t) <= room  and  (closes(t) ⇒ added(t) >= to_min) }`
    ///
    /// where `base` ignores this string's bounds. `base` is one cached mask per position, so the
    /// last characters before maxLength (and the first before minLength) cost a bitset pass each
    /// instead of a full trie walk. `None` when the shortcut does not apply.
    fn allowed_len_bounded(&self, m: &Machine) -> Option<Vec<u32>> {
        let Some(Frame::Str { si, st }) = m.stack.last() else { return None };
        let s = &self.schemas[*si as usize];
        if !s.enum_str.is_empty() || st.free_len || !st.is_closed_interior() || self.vocab.str_run.is_empty() {
            return None;
        }
        if s.min_len.is_none() && s.max_len.is_none() {
            return None;
        }
        let cp = st.cp as u64;
        let to_min = s.min_len.map_or(0, |lo| lo.saturating_sub(cp));
        let room = s.max_len.map_or(u64::MAX, |hi| hi.saturating_sub(cp));
        let mut free = m.clone();
        if let Some(Frame::Str { st, .. }) = free.stack.last_mut() {
            st.free_len = true;
            st.cp = 0;
        }
        let base = self.allowed_for(&free);
        let run = &self.vocab.str_run;
        let mut bits = vec![0u32; base.len()];
        for (w, &word) in base.iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                let b = rest.trailing_zeros();
                rest &= rest - 1;
                let t = (w << 5) | b as usize;
                let r = run.get(t).copied().unwrap_or(STR_RUN_BAD);
                if r == STR_RUN_BAD {
                    continue;
                }
                let added = (r & !STR_RUN_CLOSES) as u64;
                if added <= room && (r & STR_RUN_CLOSES == 0 || added >= to_min) {
                    bits[w] |= 1u32 << b;
                }
            }
        }
        Some(bits)
    }

    /// The machine with every value string's character count replaced by what the next token
    /// can observe of it: the distance to `minLength` and the room left below `maxLength`, each
    /// capped at one more than the longest piece (a token adds at most that many characters).
    /// Two states with the same key allow exactly the same tokens. Strings whose content is
    /// kept (enum values) are left exact.
    fn mask_key(&self, m: &Machine) -> Machine {
        let cap = self.vocab.max_piece as u64 + 1;
        let mut k = m.clone();
        for f in k.stack.iter_mut() {
            if let Frame::Str { si, st } = f {
                let s = &self.schemas[*si as usize];
                if !s.enum_str.is_empty() || st.free_len {
                    continue;
                }
                let cp = st.cp as u64;
                let to_min = s.min_len.map_or(0, |lo| lo.saturating_sub(cp).min(cap));
                let room = s.max_len.map_or(cap, |hi| hi.saturating_sub(cp).min(cap));
                st.cp = ((to_min << 16) | room) as u32;
            }
        }
        k
    }

    /// Advance the machine by ONE EMITTED TOKEN. `None` when the token is unknown, empty, or its
    /// bytes are refused in `state`.
    pub fn step(&self, state: u32, tok: u32) -> Option<u32> {
        let bytes = self.vocab.by_id.get(&tok)?;
        if bytes.is_empty() {
            return None;
        }
        let mut m = (*self.machine(state)?).clone();
        if m.is_dead() {
            return None;
        }
        for &b in bytes {
            if !self.feed(&mut m, b, None) {
                return None;
            }
        }
        Some(self.intern(m))
    }

    /// True when the JSON value is finished and only trailing whitespace (or end) may follow.
    /// A pending number is finalized here, so `42` counts as finished even though the frame is
    /// still open until the next byte.
    pub fn is_complete(&self, state: u32) -> bool {
        let Some(stored) = self.machine(state) else { return false };
        if stored.is_dead() {
            return false;
        }
        let mut m = (*stored).clone();
        if !self.finalize_pending_number(&mut m) {
            return false;
        }
        m.at_doc_end()
    }

    /// True when a state is DEAD (used to reject after a broken draft chain).
    pub fn is_dead(&self, state: u32) -> bool {
        self.machine(state).map(|m| m.is_dead()).unwrap_or(true)
    }

    /// Set the token-id → piece-bytes table (built from the model tokenizer). MUST be called once
    /// before `allowed()`; also fixes `vocab_size`/`words`. Cached bitsets are dropped because they
    /// were computed against the previous vocabulary.
    pub fn set_vocab(&mut self, pieces: Vec<(u32, Vec<u8>)>) {
        self.set_vocab_table(&VocabTable::build(pieces));
    }

    /// `set_vocab` with a prebuilt, shared table (no per-request trie build).
    pub fn set_vocab_table(&mut self, table: &VocabTable) {
        self.vocab = table.vocab.clone();
        self.vocab_size = table.size;
        self.words = vocab_words(table.size);
        lock(&self.cache).clear();
        lock(&self.mask_cache).clear();
        lock(&self.forced_cache).clear();
        *lock(&self.defer_start_union) = None;
    }

    /// Defer the constraint until the lane emits `tok` (see the `defer_until` field).
    pub fn set_defer_until(&mut self, tok: Option<u32>) {
        self.defer_until = tok;
        *lock(&self.defer_start_union) = None;
    }

    /// Defer past optional `[THINK]...[/THINK]` only if the model emits `open_tok` at token 0;
    /// otherwise constrain token 0 to `{start allowed} ∪ {open_tok}` and arm on any non-`open_tok` token.
    pub fn set_defer_with_optional_open(&mut self, open_tok: Option<u32>, close_tok: Option<u32>) {
        self.optional_open = open_tok;
        self.defer_until = close_tok;
        *lock(&self.defer_start_union) = None;
    }

    /// Cached union bitset `allowed(start) ∪ {optional_open}` used when `pending_open == true`.
    pub(super) fn allowed_or_open_bitset(&self) -> Arc<Vec<u32>> {
        if let Some(hit) = lock(&self.defer_start_union).as_ref().cloned() {
            return hit;
        }
        let base = self.allowed(self.start);
        let arc = if let Some(ot) = self.optional_open {
            let mut v = (*base).clone();
            let t = ot as usize;
            if (t >> 5) < v.len() {
                v[t >> 5] |= 1u32 << (t & 31);
            }
            Arc::new(v)
        } else {
            base
        };
        *lock(&self.defer_start_union) = Some(arc.clone());
        arc
    }

    /// The token that arms the constraint, if the constraint is deferred.
    pub fn defer_until(&self) -> Option<u32> {
        self.defer_until
    }

    /// Original OpenAI `response_format` JSON payload, if built via [`compile_response_format`].
    pub fn source_rf(&self) -> Option<&Value> {
        self.source_rf.as_ref()
    }

    /// A bitset with every token disallowed EXCEPT the model's end-of-generation tokens: when the
    /// document is complete, generation must stop rather than run on. End tokens are deliberately
    /// never produced by `allowed()`.
    pub fn end_mask(&self, stop_ids: &[u32]) -> Arc<Vec<u32>> {
        let words = if self.words > 0 {
            self.words
        } else {
            // Vocab not attached yet: size the bitset to the stop ids so the caller still gets a
            // usable mask instead of an empty one.
            vocab_words(stop_ids.iter().map(|&s| s as usize + 1).max().unwrap_or(0))
        };
        let mut bits = vec![0u32; words];
        for &s in stop_ids {
            let t = s as usize;
            if t < words * 32 {
                bits[t >> 5] |= 1u32 << (t & 31);
            }
        }
        Arc::new(bits)
    }

    /// Human-readable summary for logs.
    pub fn summary(&self) -> String {
        let root = &self.schemas[self.root as usize];
        let max_depth = self.schemas.iter().map(|s| s.depth).max().unwrap_or(0);
        let enum_values: usize = self.schemas.iter().map(|s| s.enum_str.len() + s.enum_int.len()).sum();
        let states = lock(&self.interner).states.len();
        let cached = lock(&self.cache).len();
        let vocab = if self.vocab_size == 0 {
            "unset".to_string()
        } else {
            format!("{} tokens/{} words", self.vocab_size, self.words)
        };
        format!(
            "json_schema: root={} properties={} required={} additionalProperties={} items={} enum_values={} schemas={} max_depth={} states={} cached_masks={} vocab={}",
            root.ty.name(),
            root.props.len(),
            root.required.len(),
            root.additional,
            root.items.is_some(),
            enum_values,
            self.schemas.len(),
            max_depth,
            states,
            cached,
            vocab,
        )
    }
}

/// Result of advancing a [`SchemaTracker`] by one emitted token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchemaStep {
    /// Constraint remains active (or waiting for its `defer_until` token).
    Continue,
    /// The JSON document is complete; the server should end the turn with finish reason `stop`.
    Complete,
    /// Token was refused or left zero valid continuations; abort the turn cleanly.
    Invalid,
}

/// Per-request / per-lane JSON-schema constrained decoding state shared across all serving families.
#[derive(Clone, Debug)]
pub struct SchemaTracker {
    mask: Arc<SchemaMask>,
    state: u32,
    armed: bool,
    pending_open: bool,
}

impl SchemaTracker {
    /// Create a fresh tracker for `mask`:
    /// - immediately armed when `defer_until()` is `None`
    /// - `pending_open` (constraining token 0 to `{start allowed} ∪ {optional_open}`) when both
    ///   `optional_open` and `defer_until` are `Some`
    /// - deferred (`!armed`) until `defer_until` when `optional_open` is `None`.
    pub fn new(mask: Arc<SchemaMask>) -> Self {
        let state = mask.start_state();
        let pending_open = mask.optional_open.is_some() && mask.defer_until().is_some();
        let armed = !pending_open && mask.defer_until().is_none();
        Self { mask, state, armed, pending_open }
    }

    /// True once the constraint has left any deferred reasoning block and is stepping JSON states.
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// True when either actively JSON-armed OR enforcing the token-0 `pending_open` guard
    /// (allowing `{schema start} ∪ {optional_open}`).
    pub fn is_masking(&self) -> bool {
        self.armed || self.pending_open
    }

    /// Token ID that arms this tracker when deferred (e.g. `</think>`), or `None`.
    pub fn defer_until(&self) -> Option<u32> {
        self.mask.defer_until()
    }

    /// True if the current state's allowed bitset is already cached (O(1), no trie walk).
    #[inline]
    pub fn is_cached(&self) -> bool {
        (!self.armed && !self.pending_open) || self.mask.is_state_cached(self.state)
    }

    /// Allowed-token bitset for the current state (`Some(union)` during `pending_open`,
    /// `None` while inside an opened deferred reasoning block).
    pub fn allowed_bitset(&self) -> Option<Arc<Vec<u32>>> {
        if self.pending_open {
            return Some(self.mask.allowed_or_open_bitset());
        }
        if !self.armed {
            return None;
        }
        Some(self.mask.allowed(self.state))
    }

    /// O(1) membership check for `tok` in the current allowed-token bitset (always `true` while deferred).
    #[inline]
    pub fn is_token_allowed(&self, tok: u32) -> bool {
        let Some(bits) = self.allowed_bitset() else {
            return true;
        };
        let t = tok as usize;
        bits.get(t >> 5)
            .map_or(false, |&word| ((word >> (t & 31)) & 1) != 0)
    }

    /// GaaD: sole forced token if armed and `|V_valid| == 1` in the current state.
    pub fn forced_token(&self) -> Option<u32> {
        if !self.armed {
            return None;
        }
        self.mask.forced_token(self.state)
    }

    /// GaaD: consecutive `|V_valid| == 1` forced tokens from the current state (empty while deferred).
    pub fn forced_chain(&self, max_len: usize) -> Vec<u32> {
        if !self.armed {
            return Vec::new();
        }
        self.mask.forced_chain(self.state, max_len)
    }

    /// Mask an FP32 logit slice covering global token ids `v0 .. v0 + logits.len()` in-place:
    /// every disallowed token becomes `-inf` (works identically for `T == 0` and `T > 0`).
    /// No-op while deferred.
    pub fn mask_f32_slice(&self, logits: &mut [f32], v0: usize) {
        let Some(bits) = self.allowed_bitset() else { return };
        for (i, lg) in logits.iter_mut().enumerate() {
            let t = v0 + i;
            let w = t >> 5;
            let allowed = bits.get(w).map_or(false, |&word| ((word >> (t & 31)) & 1) != 0);
            if !allowed {
                *lg = f32::NEG_INFINITY;
            }
        }
    }

    /// Advance the FSM by one emitted token.
    pub fn step(&mut self, tok: u32) -> SchemaStep {
        if self.pending_open {
            self.pending_open = false;
            if self.mask.optional_open == Some(tok) {
                self.armed = false;
                return SchemaStep::Continue;
            }
            // Model skipped optional reasoning open and emitted JSON directly: arm immediately!
            self.armed = true;
        } else if !self.armed {
            if self.mask.defer_until() == Some(tok) {
                self.armed = true;
            }
            return SchemaStep::Continue;
        }
        match self.mask.step(self.state, tok) {
            None => SchemaStep::Invalid,
            Some(ns) => {
                self.state = ns;
                if self.mask.is_complete(ns) {
                    SchemaStep::Complete
                } else if self.mask.allowed(ns).iter().all(|&w| w == 0) {
                    SchemaStep::Invalid
                } else {
                    SchemaStep::Continue
                }
            }
        }
    }
}

/// Prepared `response_format` outcome for an HTTP request.
#[derive(Clone, Debug, Default)]
pub struct RequestSchema {
    /// Compiled + vocabulary-bound mask when enforcement is active for this request.
    pub mask: Option<Arc<SchemaMask>>,
    /// Human-readable reason when a `response_format` schema was requested but served unconstrained.
    pub unenforced: Option<String>,
}

impl RequestSchema {
    pub fn enforced(&self) -> bool {
        self.mask.is_some()
    }
    pub fn is_unenforced(&self) -> bool {
        self.unenforced.is_some()
    }
}

/// Shared per-tokenizer [`VocabTable`] cache (built once per distinct tokenizer; O(1) lookup).
pub fn vocab_table_for(tok: &crate::tokenizer::QwenTokenizer) -> VocabTable {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<(usize, String), VocabTable>>> = std::sync::OnceLock::new();
    let sample_ids: [u32; 12] = [0, 1, 2, 3, 7, 13, 31, 63, 127, 255, 511, 1024];
    let probe: Vec<u32> = sample_ids.iter().copied().filter(|&id| (id as usize) < tok.vocab_size()).collect();
    let sig = tok.decode(&probe, false).unwrap_or_default();
    let key = (tok.vocab_size(), sig);
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = lock(map).get(&key).cloned() {
        return hit;
    }
    let t0 = std::time::Instant::now();
    let table = VocabTable::build(tok.vocab_pieces());
    crate::dreprintln!(
        "[schema] vocabulary table built: {} ids ({:.0} ms, cached per tokenizer)",
        table.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    lock(map).insert(key, table.clone());
    table
}

/// Compile and arm an OpenAI `response_format` payload respecting `--json-schema-enforce`.
///
/// Mirrors the trunk contract across all 6 families:
/// - Absent / `null` / `{"type":"text"}` -> neither enforced nor unenforced.
/// - `--json-schema-enforce on` + supported V1 schema -> `mask = Some(...)` (`x-json-schema-enforced: full`).
/// - `--json-schema-enforce off` or unsupported keyword or undeferrable thinking turn ->
///   served unconstrained with `unenforced = Some(...)` (`x-json-schema-enforced: none`).
pub fn compile_request_schema(
    rf: Option<&Value>,
    tok: &crate::tokenizer::QwenTokenizer,
    thinking_on: bool,
    defer_tok: Option<u32>,
) -> RequestSchema {
    compile_request_schema_with(
        rf,
        tok,
        thinking_on,
        defer_tok,
        crate::opts::on(crate::opt!("json-schema-enforce")),
    )
}

/// Deterministic variant of [`compile_request_schema`] taking an explicit `enforce_enabled` flag
/// (used by unit tests without mutating global CLI options).
pub fn compile_request_schema_with(
    rf: Option<&Value>,
    tok: &crate::tokenizer::QwenTokenizer,
    thinking_on: bool,
    defer_tok: Option<u32>,
    enforce_enabled: bool,
) -> RequestSchema {
    let Some(rf) = rf else { return RequestSchema::default() };
    let out = match compile_response_format(rf) {
        Ok(None) => return RequestSchema::default(),
        Ok(Some(mut m)) if enforce_enabled => {
            if thinking_on {
                match defer_tok {
                    Some(id) => m.set_defer_until(Some(id)),
                    None => {
                        let why = "thinking is enabled and the think-close marker is not a single token".to_string();
                        crate::metrics::schema_request(false);
                        return RequestSchema { mask: None, unenforced: Some(why) };
                    }
                }
            }
            m.set_vocab_table(&vocab_table_for(tok));
            // Pre-warm the root state mask on the HTTP ingress thread (off the GPU launch core).
            if m.defer_until().is_none() {
                let _ = m.allowed(m.start_state());
            }
            crate::metrics::schema_request(true);
            RequestSchema { mask: Some(Arc::new(m)), unenforced: None }
        }
        Ok(Some(m)) => {
            crate::metrics::schema_request(false);
            RequestSchema {
                mask: None,
                unenforced: Some(format!(
                    "schema compiled ({}) but --json-schema-enforce is off",
                    m.summary()
                )),
            }
        }
        Err(e) => {
            crate::metrics::schema_request(false);
            RequestSchema { mask: None, unenforced: Some(format!("schema not compiled: {e}")) }
        }
    };
    out
}

/// Tokenizer-agnostic variant of [`compile_request_schema`] taking a prebuilt [`VocabTable`]
/// (used by families with native tiktoken/custom tokenizers such as Kimi-K3.1).
pub fn compile_request_schema_for_vocab(
    rf: Option<&Value>,
    vocab: &VocabTable,
    thinking_on: bool,
    defer_tok: Option<u32>,
) -> RequestSchema {
    compile_request_schema_for_vocab_with(
        rf,
        vocab,
        thinking_on,
        defer_tok,
        crate::opts::on(crate::opt!("json-schema-enforce")),
    )
}

/// Tokenizer-agnostic variant supporting optional-open `[THINK]` templates (such as Tekken v15):
/// when `thinking_on` and `open_tok.is_some()`, token 0 is constrained to `{schema start} ∪ {open_tok}`,
/// deferring until `defer_tok` only if the model actually opens reasoning, and arming immediately otherwise.
pub fn compile_request_schema_for_vocab_with_optional_open(
    rf: Option<&Value>,
    vocab: &VocabTable,
    thinking_on: bool,
    open_tok: Option<u32>,
    defer_tok: Option<u32>,
) -> RequestSchema {
    compile_request_schema_for_vocab_inner(
        rf,
        vocab,
        thinking_on,
        open_tok,
        defer_tok,
        crate::opts::on(crate::opt!("json-schema-enforce")),
    )
}

/// Deterministic variant of [`compile_request_schema_for_vocab`] taking an explicit `enforce_enabled` flag.
pub fn compile_request_schema_for_vocab_with(
    rf: Option<&Value>,
    vocab: &VocabTable,
    thinking_on: bool,
    defer_tok: Option<u32>,
    enforce_enabled: bool,
) -> RequestSchema {
    compile_request_schema_for_vocab_inner(rf, vocab, thinking_on, None, defer_tok, enforce_enabled)
}

fn compile_request_schema_for_vocab_inner(
    rf: Option<&Value>,
    vocab: &VocabTable,
    thinking_on: bool,
    open_tok: Option<u32>,
    defer_tok: Option<u32>,
    enforce_enabled: bool,
) -> RequestSchema {
    let Some(rf) = rf else { return RequestSchema::default() };
    match compile_response_format(rf) {
        Ok(None) => RequestSchema::default(),
        Ok(Some(mut m)) if enforce_enabled => {
            if thinking_on {
                match defer_tok {
                    Some(id) => m.set_defer_with_optional_open(open_tok, Some(id)),
                    None => {
                        crate::metrics::schema_request(false);
                        return RequestSchema {
                            mask: None,
                            unenforced: Some(format!(
                                "schema compiled ({}) but thinking is enabled with no defer token for this family",
                                m.summary()
                            )),
                        };
                    }
                }
            }
            m.set_vocab_table(vocab);
            // Pre-warm the root state mask on the HTTP ingress thread (off the GPU launch core).
            if m.defer_until().is_none() || m.optional_open.is_some() {
                let _ = m.allowed(m.start_state());
            }
            crate::metrics::schema_request(true);
            RequestSchema { mask: Some(Arc::new(m)), unenforced: None }
        }
        Ok(Some(m)) => {
            crate::metrics::schema_request(false);
            RequestSchema {
                mask: None,
                unenforced: Some(format!(
                    "schema compiled ({}) but --json-schema-enforce is off",
                    m.summary()
                )),
            }
        }
        Err(e) => {
            crate::metrics::schema_request(false);
            RequestSchema { mask: None, unenforced: Some(format!("schema not compiled: {e}")) }
        }
    }
}

/// Reconstruct an identical [`SchemaTracker`] on a TP worker rank from `(source_rf, defer_until)`.
pub fn rebuild_tp_tracker(
    spec: Option<&(Value, Option<u32>)>,
    tok: &crate::tokenizer::QwenTokenizer,
) -> Option<SchemaTracker> {
    let (rf, defer_tok) = spec?;
    let mut m = compile_response_format(rf).ok()??;
    m.set_vocab_table(&vocab_table_for(tok));
    m.set_defer_until(*defer_tok);
    Some(SchemaTracker::new(Arc::new(m)))
}

/// Attach `x-json-schema-enforced: full|none` to an HTTP response when `response_format` asked
/// for JSON/schema output. No-op for plain text requests.
pub fn attach_schema_header(resp: &mut axum::response::Response, enforced: bool, unenforced: bool) {
    let val = if enforced {
        "full"
    } else if unenforced {
        "none"
    } else {
        return;
    };
    if let Ok(v) = axum::http::HeaderValue::from_str(val) {
        resp.headers_mut().insert("x-json-schema-enforced", v);
    }
}

/// Collect allowed-token bitsets for a batch of up to `MAX_LANES` (32) active lanes.
///
/// Fast path: when fewer than 2 armed lanes miss the per-state cache, runs sequentially with zero
/// pool wakeup overhead. When 2+ armed lanes have uncached states (cold FSM transitions under
/// `C = 2..32` concurrent JSON-schema decoding), computes all armed bitsets in parallel across the
/// zero-idle-CPU big-core pool (`host_pool::parallel_for`). 0-ULP bit-identical to calling
/// `SchemaTracker::allowed_bitset()` sequentially.
pub fn collect_bitsets_parallel(
    trackers: &[Option<&SchemaTracker>],
) -> Vec<Option<Arc<Vec<u32>>>> {
    let mut uncached = 0usize;
    for tr in trackers.iter().flatten() {
        if tr.is_armed() && !tr.is_cached() {
            uncached += 1;
            if uncached >= 2 {
                break;
            }
        }
    }
    if uncached < 2 || crate::host_pool::concurrency() <= 1 {
        return trackers
            .iter()
            .map(|opt| opt.and_then(|tr| tr.allowed_bitset()))
            .collect();
    }
    let mut out: Vec<Option<Arc<Vec<u32>>>> = vec![None; trackers.len()];
    let out_ptr = crate::host_pool::SendMutPtr(out.as_mut_ptr());
    crate::host_pool::parallel_for(trackers.len(), 1, |s, e| {
        for i in s..e {
            if let Some(tr) = trackers[i] {
                if let Some(bits) = tr.allowed_bitset() {
                    unsafe { out_ptr.write_at(i, Some(bits)); }
                }
            }
        }
    });
    out
}

/// Advance a batch of `(SchemaTracker, emitted_tok)` pairs for `C = 2..32` concurrent lanes.
///
/// Advances each lane's lightweight FSM state sequentially, then pre-warms all uncached non-complete
/// next states in parallel across `host_pool::parallel_for` before checking empty continuations.
/// 0-ULP identical to calling `SchemaTracker::step()` sequentially on each item.
pub fn step_trackers_parallel(items: &mut [(&mut SchemaTracker, u32)]) -> Vec<SchemaStep> {
    if items.len() < 2 || crate::host_pool::concurrency() <= 1 {
        return items.iter_mut().map(|(tr, tok)| tr.step(*tok)).collect();
    }
    let mut results = vec![SchemaStep::Continue; items.len()];
    let mut pending_check: Vec<usize> = Vec::new();
    let mut uncached = 0usize;
    for (idx, (tr, tok)) in items.iter_mut().enumerate() {
        if tr.pending_open {
            tr.pending_open = false;
            if tr.mask.optional_open == Some(*tok) {
                tr.armed = false;
                results[idx] = SchemaStep::Continue;
                continue;
            }
            tr.armed = true;
        } else if !tr.armed {
            if tr.mask.defer_until() == Some(*tok) {
                tr.armed = true;
            }
            results[idx] = SchemaStep::Continue;
            continue;
        }
        match tr.mask.step(tr.state, *tok) {
            None => results[idx] = SchemaStep::Invalid,
            Some(ns) => {
                tr.state = ns;
                if tr.mask.is_complete(ns) {
                    results[idx] = SchemaStep::Complete;
                } else {
                    if !tr.mask.is_state_cached(ns) {
                        uncached += 1;
                    }
                    pending_check.push(idx);
                }
            }
        }
    }
    if uncached >= 2 {
        let targets: Vec<(&SchemaMask, u32)> = pending_check
            .iter()
            .map(|&idx| (items[idx].0.mask.as_ref(), items[idx].0.state))
            .collect();
        crate::host_pool::parallel_for(targets.len(), 1, |s, e| {
            for k in s..e {
                let (mask, st) = targets[k];
                let _ = mask.allowed(st);
            }
        });
    }
    for idx in pending_check {
        let tr = &items[idx].0;
        if tr.mask.allowed(tr.state).iter().all(|&w| w == 0) {
            results[idx] = SchemaStep::Invalid;
        } else {
            results[idx] = SchemaStep::Continue;
        }
    }
    results
}

/// Collect per-lane allowed bitsets in parallel and pack them for a batched GPU mask kernel.
pub fn pack_tracker_bitsets(
    trackers: &[Option<&SchemaTracker>],
    vocab: usize,
) -> Option<(Vec<u32>, Vec<i32>, usize)> {
    if !trackers.iter().any(|opt| opt.is_some_and(|t| t.is_masking())) {
        return None;
    }
    let bitsets = collect_bitsets_parallel(trackers);
    pack_row_bitsets(&bitsets, vocab)
}

/// Pack per-row allowed-token bitsets for a batched GPU mask kernel (`[rows * nw]` words + `[rows]` flags).
/// Returns `None` when every row is unmasked (zero GPU work, zero kernel launch).
///
/// For wide batches (`rows >= 4`, `active >= 2`, `nw >= 1024`, e.g. `C = 4..32` at 248K vocab =
/// up to 1 MiB/step), packs rows in parallel across the zero-idle big-core pool.
pub fn pack_row_bitsets(
    masks: &[Option<Arc<Vec<u32>>>],
    vocab: usize,
) -> Option<(Vec<u32>, Vec<i32>, usize)> {
    let active = masks.iter().filter(|m| m.is_some()).count();
    if active == 0 {
        return None;
    }
    let nw = vocab_words(vocab);
    let rows = masks.len();
    let total_words = rows * nw;
    let mut flags = vec![0i32; rows];
    for (r, m) in masks.iter().enumerate() {
        if m.is_some() {
            flags[r] = 1;
        }
    }
    if rows >= 4 && active >= 2 && nw >= 1024 && crate::host_pool::concurrency() > 1 {
        let mut words: Vec<u32> = Vec::with_capacity(total_words);
        // SAFETY: Every element in `0..total_words` is written unconditionally in the disjoint
        // per-row parallel loop below before `words` is read or returned.
        #[allow(clippy::uninit_vec)]
        unsafe {
            words.set_len(total_words);
        }
        let w_ptr = crate::host_pool::SendMutPtr(words.as_mut_ptr());
        crate::host_pool::parallel_for(rows, 1, |s, e| {
            for r in s..e {
                let dst = unsafe { w_ptr.slice_mut(r * nw, nw) };
                if let Some(bits) = &masks[r] {
                    let take = bits.len().min(nw);
                    dst[..take].copy_from_slice(&bits[..take]);
                    if take < nw {
                        dst[take..].fill(0);
                    }
                } else {
                    dst.fill(0);
                }
            }
        });
        return Some((words, flags, nw));
    }
    let mut words = vec![0u32; total_words];
    for (r, m) in masks.iter().enumerate() {
        if let Some(bits) = m {
            let take = bits.len().min(nw);
            words[r * nw..r * nw + take].copy_from_slice(&bits[..take]);
        }
    }
    Some((words, flags, nw))
}

#[cfg(test)]
mod tracker_tests {
    use super::*;

    fn tiny_vocab() -> Vec<(u32, Vec<u8>)> {
        vec![
            (0, b"{".to_vec()),
            (1, b"}".to_vec()),
            (2, b"\"".to_vec()),
            (3, b"a".to_vec()),
            (4, b":".to_vec()),
            (5, b"1".to_vec()),
            (6, b"hello".to_vec()),
            (7, b"</think>".to_vec()),
        ]
    }

    #[test]
    fn tracker_masks_both_greedy_and_sampled_and_defers_past_think() {
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "tiny",
                "schema": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        });
        let mut mask = compile_response_format(&rf).unwrap().unwrap();
        assert_eq!(mask.source_rf(), Some(&rf));
        mask.set_vocab(tiny_vocab());
        mask.set_defer_until(Some(7));

        let mut tr = SchemaTracker::new(Arc::new(mask));
        // While deferred (thinking), nothing is masked and non-JSON tokens pass freely.
        assert!(!tr.is_armed());
        let mut lg = vec![1.0f32; 8];
        tr.mask_f32_slice(&mut lg, 0);
        assert!(lg.iter().all(|x| x.is_finite()));
        assert_eq!(tr.step(6), SchemaStep::Continue); // "hello" during thinking
        assert!(!tr.is_armed());
        assert_eq!(tr.step(7), SchemaStep::Continue); // </think> arms the schema!
        assert!(tr.is_armed());

        // Now armed: only '{' (id 0) can start the JSON object!
        let mut lg_shard0 = vec![0.5f32; 4];
        let mut lg_shard1 = vec![0.5f32; 4];
        tr.mask_f32_slice(&mut lg_shard0, 0);
        tr.mask_f32_slice(&mut lg_shard1, 4);
        assert!(lg_shard0[0].is_finite(), "token 0 ('{{') must be allowed");
        assert!(lg_shard0[1..].iter().all(|x| *x == f32::NEG_INFINITY));
        assert!(lg_shard1.iter().all(|x| *x == f32::NEG_INFINITY));

        // Walk {"a":1} to completion and verify pack_row_bitsets works cleanly.
        let packed = pack_row_bitsets(&[tr.allowed_bitset(), None], 8).unwrap();
        assert_eq!(packed.1, vec![1, 0]);
        assert_eq!(packed.2, 1);
        assert!(pack_row_bitsets(&[None, None], 8).is_none());

        for &tok in &[0u32, 2, 3, 2, 4, 5] {
            assert_eq!(tr.step(tok), SchemaStep::Continue, "tok {tok}");
        }
        assert_eq!(tr.step(1), SchemaStep::Complete);
    }

    #[test]
    fn tracker_optional_open_blocks_prose_and_arms_on_direct_or_deferred_json() {
        let mut pieces = tiny_vocab();
        pieces.push((8, b"<think>".to_vec()));
        let vt = VocabTable::build(pieces);
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "tiny",
                "schema": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        });

        // Case A: model skips <think> (8) and emits '{' (0) directly at token 0.
        let mut m1 = compile_response_format(&rf).unwrap().unwrap();
        m1.set_vocab_table(&vt);
        m1.set_defer_with_optional_open(Some(8), Some(7));
        let mut tr1 = SchemaTracker::new(Arc::new(m1));
        assert!(tr1.is_masking());
        assert!(!tr1.is_armed());
        assert!(tr1.is_token_allowed(0), "'{{' allowed at token 0");
        assert!(tr1.is_token_allowed(8), "'<think>' allowed at token 0");
        assert!(!tr1.is_token_allowed(6), "'hello' prose MUST be blocked at token 0!");
        assert_eq!(tr1.step(0), SchemaStep::Continue);
        assert!(tr1.is_armed());
        for &tok in &[2u32, 3, 2, 4, 5] {
            assert_eq!(tr1.step(tok), SchemaStep::Continue);
        }
        assert_eq!(tr1.step(1), SchemaStep::Complete);

        // Case B: model emits <think> (8), reasons freely ("hello"), emits </think> (7), then JSON.
        let mut m2 = compile_response_format(&rf).unwrap().unwrap();
        m2.set_vocab_table(&vt);
        m2.set_defer_with_optional_open(Some(8), Some(7));
        let mut tr2 = SchemaTracker::new(Arc::new(m2));
        assert_eq!(tr2.step(8), SchemaStep::Continue);
        assert!(!tr2.is_masking());
        assert!(!tr2.is_armed());
        assert!(tr2.is_token_allowed(6)); // free reasoning allowed inside <think>
        assert_eq!(tr2.step(6), SchemaStep::Continue);
        assert_eq!(tr2.step(7), SchemaStep::Continue); // </think> arms schema
        assert!(tr2.is_armed());
        assert!(!tr2.is_token_allowed(6), "'hello' prose blocked after </think>");
        for &tok in &[0u32, 2, 3, 2, 4, 5] {
            assert_eq!(tr2.step(tok), SchemaStep::Continue);
        }
        assert_eq!(tr2.step(1), SchemaStep::Complete);
    }

    #[test]
    fn parallel_multilane_collect_step_and_pack_match_sequential_bit_for_bit() {
        // Vocab >= 32768 (nw >= 1024) exercises parallel pack_row_bitsets alongside multi-lane
        // collect_bitsets_parallel and step_trackers_parallel across 16 concurrent lanes.
        let mut pieces: Vec<(u32, Vec<u8>)> = tiny_vocab();
        for id in 8u32..33000u32 {
            pieces.push((id, vec![b'x', b'0' + (id % 10) as u8]));
        }
        let vt = VocabTable::build(pieces);
        let vocab_size = vt.len();
        assert!(vocab_words(vocab_size) >= 1024);

        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "ml",
                "schema": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        });
        let make_tr = || {
            let mut m = compile_response_format(&rf).unwrap().unwrap();
            m.set_vocab_table(&vt);
            SchemaTracker::new(Arc::new(m))
        };

        let mut seq_trs: Vec<SchemaTracker> = (0..16).map(|_| make_tr()).collect();
        let mut par_trs: Vec<SchemaTracker> = (0..16).map(|_| make_tr()).collect();
        let seq_tokens: [u32; 5] = [0, 2, 3, 2, 4]; // { " a " :
        for i in 0..16 {
            for &tok in &seq_tokens[..(i % 5)] {
                assert_eq!(seq_trs[i].step(tok), SchemaStep::Continue);
                assert_eq!(par_trs[i].step(tok), SchemaStep::Continue);
            }
        }
        // Clear par_trs' state caches by testing fresh clones? Even simpler: create fresh
        // uncached trackers at the exact start state AND test stepped states via step_trackers_parallel.
        let fresh_seq: Vec<SchemaTracker> = (0..16).map(|_| make_tr()).collect();
        let fresh_par: Vec<SchemaTracker> = (0..16).map(|_| make_tr()).collect();
        let seq_bits: Vec<Option<Arc<Vec<u32>>>> = (0..16)
            .map(|i| if i % 4 == 3 { None } else { fresh_seq[i].allowed_bitset() })
            .collect();
        let par_refs: Vec<Option<&SchemaTracker>> = (0..16)
            .map(|i| if i % 4 == 3 { None } else { Some(&fresh_par[i]) })
            .collect();
        let par_bits = collect_bitsets_parallel(&par_refs);
        assert_eq!(seq_bits, par_bits);

        let (pw, pf, pnw) = pack_row_bitsets(&par_bits, vocab_size).unwrap();
        assert_eq!(pnw, vocab_words(vocab_size));
        for r in 0..16 {
            if let Some(b) = &seq_bits[r] {
                assert_eq!(pf[r], 1);
                assert_eq!(&pw[r * pnw..(r + 1) * pnw], b.as_slice());
            } else {
                assert_eq!(pf[r], 0);
                assert!(pw[r * pnw..(r + 1) * pnw].iter().all(|&w| w == 0));
            }
        }

        let next_toks: Vec<u32> = (0..16).map(|i| seq_tokens[i % 5]).collect();
        let seq_steps: Vec<SchemaStep> = seq_trs
            .iter_mut()
            .zip(&next_toks)
            .map(|(t, &tok)| t.step(tok))
            .collect();
        let mut par_items: Vec<(&mut SchemaTracker, u32)> =
            par_trs.iter_mut().zip(next_toks.into_iter()).collect();
        let par_steps = step_trackers_parallel(&mut par_items);
        assert_eq!(seq_steps, par_steps);
        for (s, p) in seq_trs.iter().zip(&par_trs) {
            assert_eq!(s.allowed_bitset(), p.allowed_bitset());
        }
    }
}
