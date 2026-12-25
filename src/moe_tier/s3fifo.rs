//! Scan-resistant cross-layer `S3-FIFO` expert cache with strict pin-refcount safety.
//!
//! Based on S3-FIFO (Yang et al., SOSP 2023):
//! - **Small probation FIFO (`S`, 10% of slots):** Newly loaded experts enter `S` with `freq = 0`.
//!   On eviction from `S`:
//!   - If `freq >= 1`: promoted to `M` (main hot FIFO) with `freq` reset to `0`.
//!   - If `freq == 0`: evicted to the **Ghost FIFO (`G`, up to `cap` keys)** — one-hit prefills or
//!     rarely routed experts NEVER evict established hot decode experts in `M`!
//! - **Main FIFO (`M`, 90% of slots):** Long-lived hot experts. On eviction from `M`:
//!   - If `freq >= 1`: `freq -= 1`, re-inserted at tail of `M` (second chance).
//!   - If `freq == 0`: evicted.
//! - **Ghost FIFO (`G`):** Tracks recently evicted `S` keys (zero weight storage). An expert
//!   re-requested while in `G` bypasses `S` and enters `M` directly!
//! - **Strict Pin-Safety (`refs[slot] > 0`):** Any slot currently pinned by an active layer's GPU
//!   kernels is NEVER evicted. Whenever a pinned slot reaches the head of `S` or `M`, it is rotated
//!   to the tail without freeing it. Callers enforce `cap >= experts_per_layer` via [`super::opts::check_tier_fit`]
//!   so an unpinned victim slot is mathematically guaranteed to exist.

use std::collections::{HashMap, HashSet, VecDeque};

/// Dense global expert identifier: `key = (layer_idx as u32) * experts_per_layer + (expert_idx as u32)`.
pub type ExpertKey = u32;

const NOT_RESIDENT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueKind {
    None,
    Small,
    Main,
}

#[derive(Clone, Copy, Debug)]
struct SlotMeta {
    key: ExpertKey,
    freq: u8,
    refs: u32,
    queue: QueueKind,
}

impl Default for SlotMeta {
    fn default() -> Self {
        Self {
            key: NOT_RESIDENT,
            freq: 0,
            refs: 0,
            queue: QueueKind::None,
        }
    }
}

/// Outcome of probing a key in [`S3FifoCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheLookup {
    /// Key is already resident in `slot` (and now pinned with `refs += 1`).
    Hit { slot: usize },
    /// Key is NOT resident; caller must allocate/evict via [`S3FifoCache::insert_pinned`].
    Miss,
}

/// Outcome of inserting a missing key into [`S3FifoCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictResult {
    /// Newly assigned slot holding `key` (pinned with `refs == 1`).
    pub slot: usize,
    /// Previously resident key evicted from `slot`, if any (`None` during cold fill).
    pub evicted_key: Option<ExpertKey>,
    /// True if `key` hit the ghost queue and was fast-promoted straight to Main (`M`).
    pub ghost_promoted: bool,
}

/// Snapshot of cache hit/eviction counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct S3FifoStats {
    pub capacity: usize,
    pub occupied: usize,
    pub pinned_slots: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub ghost_promotions: u64,
    pub small_len: usize,
    pub main_len: usize,
    pub ghost_len: usize,
}

/// Unified cross-layer `S3-FIFO` cache mapping `ExpertKey -> slot (0..capacity)`.
pub struct S3FifoCache {
    capacity: usize,
    small_cap: usize,
    ghost_cap: usize,
    slots: Vec<SlotMeta>,
    free_slots: Vec<usize>,
    /// O(1) dense lookup table (`key -> slot` or `NOT_RESIDENT`) when `key < dense_max`,
    /// backed by a fallback HashMap only if keys exceed `dense_max`.
    dense_map: Vec<u32>,
    overflow_map: HashMap<ExpertKey, usize>,
    small_q: VecDeque<usize>,
    main_q: VecDeque<usize>,
    ghost_q: VecDeque<ExpertKey>,
    ghost_set: HashSet<ExpertKey>,
    occupied: usize,
    pinned_slots: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    ghost_promotions: u64,
}

impl S3FifoCache {
    /// Create a new `S3-FIFO` cache with `capacity` physical slots and dense key space `0..num_total_keys`.
    pub fn new(capacity: usize, num_total_keys: usize) -> Self {
        assert!(capacity > 0, "S3FifoCache requires capacity > 0");
        // Standard S3-FIFO split: 10% Small probation FIFO (min 1 if cap >= 2), 90% Main FIFO.
        let small_cap = if capacity >= 2 {
            (capacity / 10).max(1).min(capacity - 1)
        } else {
            0
        };
        let ghost_cap = capacity.max(16);
        let free_slots: Vec<usize> = (0..capacity).rev().collect();
        Self {
            capacity,
            small_cap,
            ghost_cap,
            slots: vec![SlotMeta::default(); capacity],
            free_slots,
            dense_map: vec![NOT_RESIDENT; num_total_keys],
            overflow_map: HashMap::new(),
            small_q: VecDeque::with_capacity(small_cap + 4),
            main_q: VecDeque::with_capacity(capacity + 4),
            ghost_q: VecDeque::with_capacity(ghost_cap + 4),
            ghost_set: HashSet::with_capacity(ghost_cap + 4),
            occupied: 0,
            pinned_slots: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            ghost_promotions: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.get_slot(key).is_some()
    }

    #[inline]
    fn get_slot(&self, key: ExpertKey) -> Option<usize> {
        let idx = key as usize;
        if idx < self.dense_map.len() {
            let s = self.dense_map[idx];
            if s != NOT_RESIDENT {
                Some(s as usize)
            } else {
                None
            }
        } else {
            self.overflow_map.get(&key).copied()
        }
    }

    #[inline]
    fn set_slot(&mut self, key: ExpertKey, slot: usize) {
        let idx = key as usize;
        if idx < self.dense_map.len() {
            self.dense_map[idx] = slot as u32;
        } else {
            self.overflow_map.insert(key, slot);
        }
    }

    #[inline]
    fn clear_slot(&mut self, key: ExpertKey) {
        let idx = key as usize;
        if idx < self.dense_map.len() {
            self.dense_map[idx] = NOT_RESIDENT;
        } else {
            self.overflow_map.remove(&key);
        }
    }

    /// Look up `key` without modifying hit/miss stats or pinning.
    #[inline]
    pub fn peek(&self, key: ExpertKey) -> Option<usize> {
        self.get_slot(key)
    }

    /// Probe `key`. On hit, increments `freq` (capped at 3) and pins the slot (`refs += 1`).
    #[inline]
    pub fn access_and_pin(&mut self, key: ExpertKey) -> CacheLookup {
        if let Some(slot) = self.get_slot(key) {
            let meta = &mut self.slots[slot];
            if meta.freq < 3 {
                meta.freq += 1;
            }
            if meta.refs == 0 {
                self.pinned_slots += 1;
            }
            meta.refs += 1;
            self.hits += 1;
            CacheLookup::Hit { slot }
        } else {
            self.misses += 1;
            CacheLookup::Miss
        }
    }

    /// Decrement pin count of `slot`. Safe to call once per matching pin.
    #[inline]
    pub fn unpin(&mut self, slot: usize) {
        let meta = &mut self.slots[slot];
        debug_assert!(meta.refs > 0, "S3FifoCache::unpin underflow on slot {slot}");
        if meta.refs > 0 {
            meta.refs -= 1;
            if meta.refs == 0 {
                self.pinned_slots -= 1;
            }
        }
    }

    /// Unpin a slice of slots (called in stream order when the next layer rings the doorbell).
    #[inline]
    pub fn unpin_batch(&mut self, slots: &[usize]) {
        for &s in slots {
            self.unpin(s);
        }
    }

    /// Unpin every pinned slot (called on explicit stream sync / teardown).
    pub fn unpin_all(&mut self) {
        if self.pinned_slots == 0 {
            return;
        }
        for meta in &mut self.slots {
            meta.refs = 0;
        }
        self.pinned_slots = 0;
    }

    /// Insert a missing `key` into a free or evicted unpinned slot, returning the slot pinned
    /// (`refs == 1`). If `key` is already resident, pins and returns it cleanly.
    ///
    /// Returns `None` ONLY if every single slot in the cache is currently pinned (`pinned_slots == capacity`).
    pub fn insert_pinned(&mut self, key: ExpertKey) -> Option<EvictResult> {
        if let Some(slot) = self.get_slot(key) {
            let meta = &mut self.slots[slot];
            if meta.freq < 3 {
                meta.freq += 1;
            }
            if meta.refs == 0 {
                self.pinned_slots += 1;
            }
            meta.refs += 1;
            return Some(EvictResult {
                slot,
                evicted_key: None,
                ghost_promoted: false,
            });
        }

        let (slot, evicted_key) = if let Some(free) = self.free_slots.pop() {
            self.occupied += 1;
            (free, None)
        } else {
            let (victim, ev_key) = self.evict_one()?;
            self.evictions += 1;
            (victim, Some(ev_key))
        };

        let in_ghost = self.ghost_set.remove(&key);
        let target_q = if in_ghost || self.small_cap == 0 {
            if in_ghost {
                self.ghost_promotions += 1;
            }
            QueueKind::Main
        } else {
            QueueKind::Small
        };

        self.slots[slot] = SlotMeta {
            key,
            freq: 0,
            refs: 1,
            queue: target_q,
        };
        self.pinned_slots += 1;
        self.set_slot(key, slot);

        match target_q {
            QueueKind::Small => self.small_q.push_back(slot),
            QueueKind::Main => self.main_q.push_back(slot),
            QueueKind::None => unreachable!(),
        }

        Some(EvictResult {
            slot,
            evicted_key,
            ghost_promoted: in_ghost,
        })
    }

    /// Pre-warm `key` at boot without pinning (`refs == 0`), placing directly in Main (`M`).
    pub fn prewarm_unpinned(&mut self, key: ExpertKey) -> Option<usize> {
        if let Some(slot) = self.get_slot(key) {
            return Some(slot);
        }
        let slot = self.free_slots.pop()?;
        self.occupied += 1;
        self.slots[slot] = SlotMeta {
            key,
            freq: 0,
            refs: 0,
            queue: QueueKind::Main,
        };
        self.set_slot(key, slot);
        self.main_q.push_back(slot);
        Some(slot)
    }

    fn push_ghost(&mut self, key: ExpertKey) {
        if self.ghost_set.contains(&key) {
            return;
        }
        while self.ghost_q.len() >= self.ghost_cap {
            if let Some(old) = self.ghost_q.pop_front() {
                self.ghost_set.remove(&old);
            } else {
                break;
            }
        }
        self.ghost_q.push_back(key);
        self.ghost_set.insert(key);
    }

    fn evict_one(&mut self) -> Option<(usize, ExpertKey)> {
        if self.pinned_slots >= self.capacity {
            return None;
        }
        // Try Small probation queue first whenever it exceeds its 10% target (or Main is empty).
        if self.small_q.len() > self.small_cap || self.main_q.is_empty() {
            if let Some(v) = self.evict_from_small() {
                return Some(v);
            }
        }
        if let Some(v) = self.evict_from_main() {
            return Some(v);
        }
        // Fallback: drain Small if Main only held pinned slots.
        self.evict_from_small()
    }

    fn evict_from_small(&mut self) -> Option<(usize, ExpertKey)> {
        let max_steps = self.small_q.len();
        for _ in 0..max_steps {
            let Some(slot) = self.small_q.pop_front() else {
                break;
            };
            let meta = &mut self.slots[slot];
            if meta.refs > 0 {
                // Strictly pinned: rotate to tail of Small without evicting.
                self.small_q.push_back(slot);
                continue;
            }
            if meta.freq >= 1 {
                // Accessed again during probation -> promote to Main FIFO.
                meta.freq = 0;
                meta.queue = QueueKind::Main;
                self.main_q.push_back(slot);
                continue;
            }
            // One-hit cold entry -> evict and record key in Ghost FIFO.
            let ev_key = meta.key;
            meta.key = NOT_RESIDENT;
            meta.queue = QueueKind::None;
            self.clear_slot(ev_key);
            self.push_ghost(ev_key);
            return Some((slot, ev_key));
        }
        None
    }

    fn evict_from_main(&mut self) -> Option<(usize, ExpertKey)> {
        // Each slot has `freq <= 3`, so at most `4 * len` pops are needed to find an unpinned victim.
        let max_steps = self.main_q.len().saturating_mul(4).max(1);
        for _ in 0..max_steps {
            let Some(slot) = self.main_q.pop_front() else {
                break;
            };
            let meta = &mut self.slots[slot];
            if meta.refs > 0 {
                self.main_q.push_back(slot);
                continue;
            }
            if meta.freq >= 1 {
                meta.freq -= 1;
                self.main_q.push_back(slot);
                continue;
            }
            let ev_key = meta.key;
            meta.key = NOT_RESIDENT;
            meta.queue = QueueKind::None;
            self.clear_slot(ev_key);
            return Some((slot, ev_key));
        }
        None
    }

    pub fn stats(&self) -> S3FifoStats {
        S3FifoStats {
            capacity: self.capacity,
            occupied: self.occupied,
            pinned_slots: self.pinned_slots,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            ghost_promotions: self.ghost_promotions,
            small_len: self.small_q.len(),
            main_len: self.main_q.len(),
            ghost_len: self.ghost_q.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_resistance_protects_hot_working_set() {
        // Cache of 100 slots (10 Small, 90 Main).
        let mut cache = S3FifoCache::new(100, 10_000);
        // Warm 80 hot experts twice so they promote to Main with freq > 0.
        for _ in 0..3 {
            for k in 0..80u32 {
                match cache.access_and_pin(k) {
                    CacheLookup::Hit { slot } => cache.unpin(slot),
                    CacheLookup::Miss => {
                        let r = cache.insert_pinned(k).unwrap();
                        cache.unpin(r.slot);
                    }
                }
            }
        }
        // Now stream a massive one-hit sequential scan of 500 cold experts!
        for k in 1000..1500u32 {
            let r = cache.insert_pinned(k).unwrap();
            cache.unpin(r.slot);
        }
        // Hot experts in Main MUST survive the scan (classic LRU would have 0% survival!).
        let mut survived = 0usize;
        for k in 0..80u32 {
            if cache.peek(k).is_some() {
                survived += 1;
            }
        }
        assert!(
            survived >= 75,
            "S3-FIFO failed scan resistance: only {survived}/80 hot experts survived"
        );
    }

    #[test]
    fn ghost_promotion_fast_tracks_returning_keys() {
        let mut cache = S3FifoCache::new(20, 1000);
        // Insert key 0 into Small, then push 30 other keys to evict key 0 into Ghost.
        let r0 = cache.insert_pinned(0).unwrap();
        cache.unpin(r0.slot);
        for k in 1..30u32 {
            let r = cache.insert_pinned(k).unwrap();
            cache.unpin(r.slot);
        }
        assert!(cache.peek(0).is_none());
        // Re-requesting key 0 should hit Ghost and fast-promote straight to Main!
        let r_back = cache.insert_pinned(0).unwrap();
        assert!(r_back.ghost_promoted, "expected ghost promotion for key 0");
        assert_eq!(cache.slots[r_back.slot].queue, QueueKind::Main);
        cache.unpin(r_back.slot);
    }

    #[test]
    fn randomized_200k_churn_never_evicts_pinned_slots() {
        let cap = 64usize;
        let mut cache = S3FifoCache::new(cap, 2048);
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 32) as u32
        };

        let mut active_pins: Vec<(ExpertKey, usize)> = Vec::new();
        for _step in 0..25_000 {
            // Unpin previous layer's batch (simulates stream-ordered unpinning).
            for &(_, s) in &active_pins {
                cache.unpin(s);
            }
            active_pins.clear();

            // Request up to 32 unique keys per step (always <= cap).
            let batch_k = (next_u32() as usize % 24) + 1;
            for _ in 0..batch_k {
                // Skewed hot + cold distribution.
                let key = if next_u32() % 5 != 0 {
                    next_u32() % 48
                } else {
                    48 + (next_u32() % 1000)
                };
                let slot = match cache.access_and_pin(key) {
                    CacheLookup::Hit { slot } => slot,
                    CacheLookup::Miss => {
                        let ev = cache.insert_pinned(key).expect("unpinned victim must exist");
                        // Assert NO currently pinned slot was overwritten!
                        for &(pk, ps) in &active_pins {
                            if pk != key {
                                assert_ne!(
                                    ev.slot, ps,
                                    "BUG: evicted currently pinned slot {ps} (key={pk})!"
                                );
                            }
                        }
                        ev.slot
                    }
                };
                active_pins.push((key, slot));
            }
            // Verify every pinned key still maps to its exact pinned slot!
            for &(pk, ps) in &active_pins {
                assert_eq!(cache.peek(pk), Some(ps));
                assert!(cache.slots[ps].refs > 0);
            }
        }
        for &(_, s) in &active_pins {
            cache.unpin(s);
        }
        assert_eq!(cache.stats().pinned_slots, 0);
    }
}
