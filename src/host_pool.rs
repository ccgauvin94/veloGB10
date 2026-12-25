//! Persistent zero-idle-CPU Grace big-core worker pool & heterogeneous big.LITTLE work-stealing.
//!
//! Design invariants (GB10 thermal & latency hygiene):
//! - **0.0% idle CPU / 0 W idle heat:** All persistent workers park on `parking_lot::Condvar`
//!   (`futex_wait`); no busy-spinning loops exist anywhere in this module.
//! - **Strictly disjoint from GPU launch & RDMA proxy cores:** Persistent serving workers pin via
//!   `crate::cpu_affinity::pin_worker()` onto `WORKER_MASK` (big Cortex-X925 cores excluding the
//!   dedicated GPU launch core and split A725 RDMA proxy cores `3, 4, 13, 14`).
//! - **Deadlock-free re-entrancy & concurrent multi-caller safety:** Multiple HTTP / serving
//!   threads may submit parallel work concurrently without global lock serialization, and nested
//!   calls from inside a pool worker execute inline automatically.
//! - **Heterogeneous big.LITTLE work-stealing:** `parallel_for_all_cores` uses dynamic
//!   `AtomicUsize` chunk stealing across all online cores during cold model loading / BF12 packing
//!   / MMA repacking so faster X925 cores (~1.7-1.9x A725) never idle waiting on A725 stragglers.

use parking_lot::{Condvar, Mutex};
use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Thin `Send + Sync` wrapper around `*mut T` for proven-disjoint index ranges in
/// [`parallel_for`] / [`parallel_for_all_cores`]. Callers MUST ensure each `(start..end)` writes
/// strictly disjoint indices.
#[derive(Clone, Copy)]
pub struct SendMutPtr<T>(pub *mut T);
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    /// # Safety
    /// Caller must ensure `offset..offset + len` is in-bounds and uniquely accessed by this worker.
    #[inline]
    pub unsafe fn slice_mut<'a>(&self, offset: usize, len: usize) -> &'a mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(offset), len)
    }

    /// # Safety
    /// Caller must ensure `offset` is in-bounds and uniquely accessed by this worker.
    #[inline]
    pub unsafe fn write_at(&self, offset: usize, val: T) {
        *self.0.add(offset) = val;
    }

    /// # Safety
    /// Caller must ensure `offset` is in-bounds and uniquely accessed by this worker.
    #[inline]
    pub unsafe fn get_mut<'a>(&self, offset: usize) -> &'a mut T {
        &mut *self.0.add(offset)
    }
}

thread_local! {
    static IN_HOST_POOL: Cell<bool> = const { Cell::new(false) };
}

struct ScopeJob {
    next: AtomicUsize,
    total: usize,
    chunk: usize,
    /// Number of active participants (caller + attached workers). Reaches 0 iff all threads done.
    active: AtomicUsize,
    finished: Mutex<bool>,
    done_cv: Condvar,
    panicked: AtomicBool,
    /// Type-erased reference to caller's `&(dyn Fn(usize, usize) + Sync)`.
    /// Soundness: caller blocks on `done_cv` until `active == 0` before returning or unwinding.
    func: *const (dyn Fn(usize, usize) + Sync),
}

// SAFETY: `ScopeJob` is synchronized by `active` + `done_cv` so `func` is never dereferenced
// after the caller's stack frame exits; the pointed-to closure is `Sync`.
unsafe impl Send for ScopeJob {}
unsafe impl Sync for ScopeJob {}

impl ScopeJob {
    #[inline]
    fn has_more(&self) -> bool {
        !self.panicked.load(Ordering::Relaxed) && self.next.load(Ordering::Relaxed) < self.total
    }

    #[inline]
    fn run_chunks(&self) {
        while !self.panicked.load(Ordering::Relaxed) {
            let start = self.next.fetch_add(self.chunk, Ordering::Relaxed);
            if start >= self.total {
                break;
            }
            let end = (start + self.chunk).min(self.total);
            let res = panic::catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: caller's stack frame is guaranteed alive while `active > 0`.
                let f: &(dyn Fn(usize, usize) + Sync) = unsafe { &*self.func };
                f(start, end);
            }));
            if res.is_err() {
                self.panicked.store(true, Ordering::Release);
                break;
            }
        }
    }

    #[inline]
    fn finish_participant(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = self.finished.lock();
            *done = true;
            self.done_cv.notify_one();
        }
    }
}

struct HostPool {
    n_workers: usize,
    jobs: Mutex<VecDeque<Arc<ScopeJob>>>,
    wake_cv: Condvar,
}

static HOST_POOL: OnceLock<Arc<HostPool>> = OnceLock::new();

fn worker_loop(p: Arc<HostPool>) {
    let mut pinned_gen = crate::cpu_affinity::worker_mask_gen();
    crate::cpu_affinity::pin_worker();
    IN_HOST_POOL.with(|c| c.set(true));
    loop {
        let cur_gen = crate::cpu_affinity::worker_mask_gen();
        if cur_gen != pinned_gen {
            crate::cpu_affinity::pin_worker();
            pinned_gen = cur_gen;
        }
        let job = {
            let mut q = p.jobs.lock();
            loop {
                let mut found = None;
                while let Some(front) = q.front() {
                    if front.has_more() {
                        front.active.fetch_add(1, Ordering::AcqRel);
                        found = Some(Arc::clone(front));
                        break;
                    }
                    q.pop_front();
                }
                if let Some(job) = found {
                    break job;
                }
                p.wake_cv.wait(&mut q);
            }
        };
        job.run_chunks();
        job.finish_participant();
    }
}

fn pool() -> &'static Arc<HostPool> {
    HOST_POOL.get_or_init(|| {
        // Reserve 1 big core for the calling thread; cap background pool at 7 workers (8 cores
        // total) so we fit cleanly inside GB10's 9-core big-core WORKER_MASK without oversubscription.
        let conc = crate::cpu_affinity::worker_concurrency().clamp(1, 8);
        let n_workers = conc.saturating_sub(1);
        let p = Arc::new(HostPool {
            n_workers,
            jobs: Mutex::new(VecDeque::new()),
            wake_cv: Condvar::new(),
        });
        for id in 0..n_workers {
            let pc = Arc::clone(&p);
            let _ = std::thread::Builder::new()
                .name(format!("host-pool-{id}"))
                .spawn(move || worker_loop(pc));
        }
        p
    })
}

/// Number of big-core threads available to [`parallel_for`] (caller + persistent workers).
pub fn concurrency() -> usize {
    pool().n_workers + 1
}

/// Execute `f(start, end)` over disjoint sub-ranges covering `0..total` (step `chunk.max(1)`)
/// using the persistent zero-idle-CPU big-core worker pool.
///
/// - Zero OS thread creation on hot paths (workers park on futex/Condvar when idle).
/// - Calling thread participates directly; nested calls from inside the pool run inline.
/// - Safe across concurrent callers and propagates any panic deterministically after all workers
///   finish.
pub fn parallel_for<F>(total: usize, chunk: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let chunk = chunk.max(1);
    let n_chunks = total.div_ceil(chunk);
    if n_chunks <= 1 || IN_HOST_POOL.with(|c| c.get()) {
        f(0, total);
        return;
    }
    let p = pool();
    if p.n_workers == 0 {
        f(0, total);
        return;
    }

    let dyn_ref: &(dyn Fn(usize, usize) + Sync) = &f;
    // Erase lifetime to 'static only for storage inside `ScopeJob`; we strictly wait until
    // `job.active == 0` before returning or unwinding, guaranteeing `f` outlives all accesses.
    let func_ptr: *const (dyn Fn(usize, usize) + Sync) = unsafe {
        std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync), *const (dyn Fn(usize, usize) + Sync)>(
            dyn_ref as *const _,
        )
    };

    let job = Arc::new(ScopeJob {
        next: AtomicUsize::new(0),
        total,
        chunk,
        active: AtomicUsize::new(1), // 1 = caller participant
        finished: Mutex::new(false),
        done_cv: Condvar::new(),
        panicked: AtomicBool::new(false),
        func: func_ptr,
    });

    {
        let mut q = p.jobs.lock();
        while q.front().is_some_and(|j| !j.has_more()) {
            q.pop_front();
        }
        q.push_back(Arc::clone(&job));
        let wake = (n_chunks - 1).min(p.n_workers);
        if wake >= p.n_workers {
            p.wake_cv.notify_all();
        } else {
            for _ in 0..wake {
                p.wake_cv.notify_one();
            }
        }
    }

    // Caller steals chunks alongside background workers.
    job.run_chunks();
    job.finish_participant();

    // Wait until every worker that attached to `job` has finished touching `func_ptr`.
    let mut done = job.finished.lock();
    while !*done {
        job.done_cv.wait(&mut done);
    }
    drop(done);

    if job.panicked.load(Ordering::Acquire) {
        panic!("host_pool::parallel_for worker panicked");
    }
}

/// Execute `f(start, end)` over `0..total` across **all online CPU cores** using dynamic
/// `AtomicUsize` work-stealing inside `std::thread::scope`.
///
/// Designed for cold startup / weight loading / BF12 packing / MMA repacking (before serving
/// affinity pins to big cores): on heterogeneous ARM big.LITTLE CPUs (10x Cortex-X925 @ 3.9 GHz +
/// 10x Cortex-A725 @ 2.81 GHz), faster X925 cores dynamically steal ~63% of chunks while A725
/// cores pull ~37%, eliminating static-chunk big.LITTLE stragglers (~20-30% faster wall time)
/// with zero persistent background threads left behind.
pub fn parallel_for_all_cores<F>(total: usize, chunk: usize, max_threads: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let chunk = chunk.max(1);
    let n_chunks = total.div_ceil(chunk);
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let cap = if max_threads == 0 { avail } else { avail.min(max_threads) };
    let nthreads = cap.min(n_chunks).max(1);
    if nthreads <= 1 {
        f(0, total);
        return;
    }

    let next = AtomicUsize::new(0);
    let f_ref = &f;
    let next_ref = &next;
    std::thread::scope(|sc| {
        for _ in 0..nthreads - 1 {
            sc.spawn(move || {
                loop {
                    let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if start >= total {
                        break;
                    }
                    let end = (start + chunk).min(total);
                    f_ref(start, end);
                }
            });
        }
        // Calling thread participates directly as worker 0 (1 fewer thread spawn).
        loop {
            let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            f_ref(start, end);
        }
    });
}

// ============================================================================
// Asynchronous fire-and-join background tasks (e.g., async CopySpan::new during prefill)
// ============================================================================

struct BgPool {
    queue: Mutex<VecDeque<Box<dyn FnOnce() + Send>>>,
    cv: Condvar,
}

static BG_POOL: OnceLock<Arc<BgPool>> = OnceLock::new();

fn bg_pool() -> &'static Arc<BgPool> {
    BG_POOL.get_or_init(|| {
        let p = Arc::new(BgPool {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        });
        // 2 persistent Condvar-parked big-core threads for async host prework (0% idle CPU).
        for id in 0..2 {
            let pc = Arc::clone(&p);
            let _ = std::thread::Builder::new()
                .name(format!("host-bg-{id}"))
                .spawn(move || {
                    let mut pinned_gen = crate::cpu_affinity::worker_mask_gen();
                    crate::cpu_affinity::pin_worker();
                    loop {
                        let cur_gen = crate::cpu_affinity::worker_mask_gen();
                        if cur_gen != pinned_gen {
                            crate::cpu_affinity::pin_worker();
                            pinned_gen = cur_gen;
                        }
                        let task = {
                            let mut q = pc.queue.lock();
                            loop {
                                if let Some(t) = q.pop_front() {
                                    break t;
                                }
                                pc.cv.wait(&mut q);
                            }
                        };
                        let _ = panic::catch_unwind(AssertUnwindSafe(task));
                    }
                });
        }
        p
    })
}

/// Handle to an asynchronous background CPU task submitted via [`spawn_bg`].
pub struct BgTask<T> {
    slot: Arc<(Mutex<Option<std::thread::Result<T>>>, Condvar)>,
}

impl<T> BgTask<T> {
    /// Non-blocking check: returns `Some(val)` if already complete.
    pub fn try_take(&mut self) -> Option<T> {
        let mut g = self.slot.0.lock();
        g.take().map(|res| match res {
            Ok(v) => v,
            Err(payload) => panic::resume_unwind(payload),
        })
    }

    /// Block until the background task completes and return its result.
    pub fn join(self) -> T {
        let (mu, cv) = &*self.slot;
        let mut g = mu.lock();
        while g.is_none() {
            cv.wait(&mut g);
        }
        match g.take().unwrap() {
            Ok(v) => v,
            Err(payload) => panic::resume_unwind(payload),
        }
    }
}

/// Spawn a fire-and-join asynchronous CPU task onto the persistent Condvar-parked big-core
/// background pool (never touching the dedicated GPU launch core or RDMA proxy cores).
pub fn spawn_bg<T, F>(f: F) -> BgTask<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let slot: Arc<(Mutex<Option<std::thread::Result<T>>>, Condvar)> =
        Arc::new((Mutex::new(None), Condvar::new()));
    let slot_w = Arc::clone(&slot);
    let p = bg_pool();
    {
        let mut q = p.queue.lock();
        q.push_back(Box::new(move || {
            let res = panic::catch_unwind(AssertUnwindSafe(f));
            let mut g = slot_w.0.lock();
            *g = Some(res);
            slot_w.1.notify_one();
        }));
        p.cv.notify_one();
    }
    BgTask { slot }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_for_exact_coverage_and_nested_reentrancy() {
        let n = 4096usize;
        let out: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        parallel_for(n, 32, |s, e| {
            // Also verify nested re-entrant call runs inline without deadlocking.
            let nested_sum = AtomicUsize::new(0);
            parallel_for(4, 1, |a, b| {
                for x in a..b {
                    nested_sum.fetch_add(x, Ordering::Relaxed);
                }
            });
            assert_eq!(nested_sum.load(Ordering::Relaxed), 6);
            for i in s..e {
                out[i].fetch_add(i + 1, Ordering::Relaxed);
            }
        });
        for (i, a) in out.iter().enumerate() {
            assert_eq!(a.load(Ordering::Relaxed), i + 1, "mismatch at index {i}");
        }
    }

    #[test]
    fn parallel_for_concurrent_callers_no_deadlock() {
        std::thread::scope(|sc| {
            for t in 0..8usize {
                sc.spawn(move || {
                    let n = 1024usize;
                    let out: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                    parallel_for(n, 16, |s, e| {
                        for i in s..e {
                            out[i].store(i * 10 + t, Ordering::Relaxed);
                        }
                    });
                    for (i, a) in out.iter().enumerate() {
                        assert_eq!(a.load(Ordering::Relaxed), i * 10 + t);
                    }
                });
            }
        });
    }

    #[test]
    fn parallel_for_all_cores_exact_coverage() {
        let n = 5000usize;
        let out: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        parallel_for_all_cores(n, 17, 0, |s, e| {
            for i in s..e {
                out[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(out.iter().all(|a| a.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn spawn_bg_returns_result() {
        let task = spawn_bg(|| (0u64..10_000).sum::<u64>());
        assert_eq!(task.join(), 49_995_000);
    }

    #[test]
    #[should_panic(expected = "host_pool::parallel_for worker panicked")]
    fn parallel_for_propagates_panic_safely() {
        parallel_for(256, 8, |s, _| {
            if s == 64 {
                panic!("boom");
            }
        });
    }
}
