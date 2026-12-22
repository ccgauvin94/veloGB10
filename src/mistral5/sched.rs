//! Request scheduling, admission control and cooperative cancellation for the Mistral 5
//! OpenAI-compatible server.
//!
//! This module is intentionally pure Rust (no GPU, no tokio, no model references) so its
//! queueing / cancellation behaviour can be unit-tested on any machine.
//!
//! # Architecture
//!
//! ```text
//!  HTTP handler / stream coordinator
//!        │  build a `GenerationTask` closure + `CancelToken`
//!        ▼
//!  Scheduler<T>::submit(payload, cancel)   ──► FIFO waiting queue (max_queue cap)
//!        │                                      rejected immediately when full
//!        ▼
//!  worker thread: Scheduler::next_jobs(max_batch)  ──► admits active jobs FIFO,
//!        │                                               skipping cancelled / queue-timed-out waiters
//!        ▼
//!  continuous-batching slot engine (one slot per job; max_batch=1 is a single slot)
//! ```
//!
//! * **Active limit** — `SchedulerConfig::max_batch` bounds the number of jobs handed to the
//!   worker(s) at once. [`Scheduler::next_jobs`] never admits more than
//!   `max_batch - active` jobs; an [`ActiveJob`] guard decrements the active count on drop.
//! * **Queue cap** — `SchedulerConfig::max_queue` bounds the waiting queue. `submit` returns
//!   [`SubmitError::QueueFull`] when the queue is full, so the HTTP layer can answer 429
//!   without ever blocking.
//! * **FIFO** — waiting jobs are admitted in submission order. Cancelled and queue-timed-out
//!   entries are dropped in place; `CancelToken::on_cancel` wakes the scheduler (and removes
//!   the waiter from the queue) as soon as a client disconnects, so dead requests never hold
//!   queue capacity.
//! * **Cancellation** — [`CancelToken`] is a shared flag + optional deadline. Generation code
//!   checks [`CancelToken::check`] at every decode round / choice boundary and returns
//!   [`CancelReason`] as the error (downcastable through `anyhow`). Because checks happen only
//!   between complete model calls, TP lockstep pairs (SlotVerify+SlotCommit, Draft
//!   collectives) are never split mid-collective; cancelled jobs' slots are freed via
//!   `Op::FreeSlot` on both ranks.
//! * **Batch hook** — the worker loop in `serve.rs` calls `next_jobs(max_batch)` and hands the
//!   admitted jobs to the continuous-batching slot engine (`run_batched_jobs`), which pulls
//!   further queued jobs via `try_next_jobs` between rounds. `max_batch=1` runs the same
//!   engine with a single slot. The scheduler counts and caps all active jobs, preserves FIFO
//!   admission, and cancellation is per-job via `ActiveJob::cancel`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Cancellation token
// ---------------------------------------------------------------------------

/// Why a scheduled generation stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelReason {
    /// The client disconnected, the response stream was dropped, or the request was abandoned.
    Cancelled,
    /// The configured generation deadline elapsed.
    Timeout,
}

impl std::fmt::Display for CancelReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CancelReason::Cancelled => f.write_str("request cancelled"),
            CancelReason::Timeout => f.write_str("generation timed out"),
        }
    }
}

impl std::error::Error for CancelReason {}

struct CancelInner {
    cancelled: AtomicBool,
    /// Absolute UNIX-epoch millisecond deadline; 0 means "no deadline".
    deadline_ms: AtomicU64,
    /// Callbacks run once when `cancel()` first flips the flag (used by the scheduler to
    /// remove queued jobs promptly on client disconnect).
    wakers: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}

/// Cloneable cooperative cancellation token shared between a request handler, the scheduler
/// worker and the generation loop. Carries an optional wall-clock deadline so timeout and
/// client cancellation share one check at decode boundaries.
#[derive(Clone)]
pub struct CancelToken {
    inner: Arc<CancelInner>,
}

impl std::fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelToken")
            .field("cancelled", &self.is_cancelled())
            .field("deadline_ms", &self.inner.deadline_ms.load(Ordering::SeqCst))
            .finish()
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancelInner {
                cancelled: AtomicBool::new(false),
                deadline_ms: AtomicU64::new(0),
                wakers: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Flip the cancellation flag and run any registered wakers (once).
    pub fn cancel(&self) {
        if self.inner.cancelled.swap(true, Ordering::SeqCst) {
            return;
        }
        let wakers: Vec<Box<dyn FnOnce() + Send>> = {
            let mut w = self
                .inner
                .wakers
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *w)
        };
        for f in wakers {
            f();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    /// Register a callback invoked once if `cancel()` is (or already was) called.
    pub fn on_cancel(&self, f: impl FnOnce() + Send + 'static) {
        let mut w = self
            .inner
            .wakers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.inner.cancelled.load(Ordering::SeqCst) {
            drop(w);
            f();
            return;
        }
        w.push(Box::new(f));
    }

    /// Arm a relative deadline from now. Overwrites any previous deadline.
    pub fn set_deadline_in(&self, dur: Duration) {
        let dl = epoch_ms().saturating_add(dur.as_millis().min(u64::MAX as u128) as u64);
        self.inner.deadline_ms.store(dl.max(1), Ordering::SeqCst);
    }

    /// Disarm the deadline.
    pub fn clear_deadline(&self) {
        self.inner.deadline_ms.store(0, Ordering::SeqCst);
    }

    pub fn deadline_exceeded(&self) -> bool {
        let dl = self.inner.deadline_ms.load(Ordering::SeqCst);
        dl != 0 && epoch_ms() >= dl
    }

    /// Check at generation boundaries: cancellation takes precedence over timeout.
    pub fn check(&self) -> Result<(), CancelReason> {
        if self.is_cancelled() {
            Err(CancelReason::Cancelled)
        } else if self.deadline_exceeded() {
            Err(CancelReason::Timeout)
        } else {
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------

/// Scheduler / admission configuration (parsed from CLI flags or env in `serve.rs`).
#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    /// Maximum number of jobs handed to the execution backend at once (and maximum
    /// active slots in the slot engine; 1 = single-slot operation).
    pub max_batch: usize,
    /// Maximum number of waiting (not yet admitted) requests. `submit` rejects with
    /// [`SubmitError::QueueFull`] beyond this.
    pub max_queue: usize,
    /// Maximum time a request may wait in the queue before it is dropped (and the handler
    /// reports a timeout). `None` disables the queue timeout.
    pub queue_timeout: Option<Duration>,
    /// Per-job generation deadline armed on the job's [`CancelToken`] when execution starts.
    /// `None` disables it (long healthy generations are never killed by default).
    pub generation_timeout: Option<Duration>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch: 1,
            max_queue: 16,
            queue_timeout: Some(Duration::from_secs(120)),
            generation_timeout: None,
        }
    }
}

/// Immediate rejection at submission time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    /// Waiting queue is at `max_queue`.
    QueueFull,
    /// Scheduler was closed (server shutdown).
    Closed,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SchedulerStats {
    pub submitted: u64,
    pub admitted: u64,
    pub rejected_queue_full: u64,
    pub dropped_cancelled: u64,
    pub dropped_queue_timeout: u64,
}

struct Queued<T> {
    id: u64,
    payload: T,
    cancel: CancelToken,
    enqueued: Instant,
    /// Estimated remaining work in tokens (prompt length) for Kelly-Stall admission.
    rem_hint: usize,
}

struct State<T> {
    queue: VecDeque<Queued<T>>,
    active: usize,
    closed: bool,
    next_id: u64,
    stats: SchedulerStats,
}

/// FIFO admission scheduler with a hard queue cap, active-job cap and prompt cancellation.
pub struct Scheduler<T> {
    cfg: SchedulerConfig,
    state: Mutex<State<T>>,
    cv: Condvar,
}

/// An admitted job. Dropping it releases an active slot and wakes waiting submitters.
/// Call [`ActiveJob::take_payload`] to move the payload out while keeping the guard alive
/// until execution finishes.
pub struct ActiveJob<T> {
    sched: Arc<Scheduler<T>>,
    pub id: u64,
    payload: Option<T>,
    pub cancel: CancelToken,
}

impl<T> ActiveJob<T> {
    pub fn take_payload(&mut self) -> T {
        self.payload.take().expect("ActiveJob payload already taken")
    }
}

impl<T> Drop for ActiveJob<T> {
    fn drop(&mut self) {
        let mut st = self
            .sched
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        st.active = st.active.saturating_sub(1);
        drop(st);
        self.sched.cv.notify_all();
    }
}

/// Drop waiting jobs that were cancelled or whose queue timeout elapsed. Returns their
/// payloads so the caller can drop them outside the scheduler lock.
fn purge_locked<T>(state: &mut State<T>, cfg: &SchedulerConfig) -> Vec<T> {
    let mut dropped = Vec::new();
    if state.queue.is_empty() {
        return dropped;
    }
    let mut kept = VecDeque::with_capacity(state.queue.len());
    while let Some(q) = state.queue.pop_front() {
        if q.cancel.is_cancelled() {
            state.stats.dropped_cancelled += 1;
            dropped.push(q.payload);
            continue;
        }
        if let Some(t) = cfg.queue_timeout {
            if q.enqueued.elapsed() >= t {
                state.stats.dropped_queue_timeout += 1;
                dropped.push(q.payload);
                continue;
            }
        }
        kept.push_back(q);
    }
    state.queue = kept;
    dropped
}

impl<T: Send + 'static> Scheduler<T> {
    pub fn new(cfg: SchedulerConfig) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            state: Mutex::new(State {
                queue: VecDeque::new(),
                active: 0,
                closed: false,
                next_id: 1,
                stats: SchedulerStats::default(),
            }),
            cv: Condvar::new(),
        })
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn stats(&self) -> SchedulerStats {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .clone()
    }

    /// Snapshot of `(active, queued)` for logging / health inspection.
    pub fn counts(&self) -> (usize, usize) {
        let st = self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        (st.active, st.queue.len())
    }

    /// Enqueue a job at the back of the waiting queue with no remaining-work hint (FIFO when
    /// the shared scheduler policy is fifo; 1-token work under kelly-stall). Fails immediately
    /// when the waiting queue is full (or the scheduler is closed). Cancelling `cancel` later
    /// removes the queued job promptly via the registered waker.
    pub fn submit(self: &Arc<Self>, payload: T, cancel: CancelToken) -> Result<(), SubmitError> {
        self.submit_with_hint(payload, cancel, 1)
    }

    /// Enqueue a job with an estimated remaining-work hint (prompt tokens); the shared
    /// `kelly_sched` policy picks the next admission order (lossless: order only).
    pub fn submit_with_hint(
        self: &Arc<Self>,
        payload: T,
        cancel: CancelToken,
        rem_hint: usize,
    ) -> Result<(), SubmitError> {
        let (id, dropped) = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if st.closed {
                return Err(SubmitError::Closed);
            }
            let dropped = purge_locked(&mut st, &self.cfg);
            if st.queue.len() >= self.cfg.max_queue {
                st.stats.rejected_queue_full += 1;
                drop(st);
                drop(dropped);
                return Err(SubmitError::QueueFull);
            }
            let id = st.next_id;
            st.next_id = st.next_id.wrapping_add(1);
            st.stats.submitted += 1;
            st.queue.push_back(Queued {
                id,
                payload,
                cancel: cancel.clone(),
                enqueued: Instant::now(),
                rem_hint,
            });
            (id, dropped)
        };
        drop(dropped);
        // Register after releasing the lock: `on_cancel` may invoke the closure immediately
        // (and synchronously) when the token was already cancelled.
        let sched = Arc::clone(self);
        cancel.on_cancel(move || {
            sched.cancel_queued(id);
        });
        self.cv.notify_all();
        Ok(())
    }

    fn cancel_queued(&self, id: u64) {
        let removed = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match st.queue.iter().position(|q| q.id == id) {
                Some(pos) => {
                    let q = st.queue.remove(pos).expect("position in bounds");
                    st.stats.dropped_cancelled += 1;
                    Some(q.payload)
                }
                None => None,
            }
        };
        drop(removed);
        self.cv.notify_all();
    }

    /// Admit up to `want` jobs (also capped by `max_batch`, free active slots and queue
    /// length), FIFO, skipping cancelled / queue-expired waiters. Blocks until at least one
    /// job is admitted or the scheduler is closed (returns an empty vec). The slot
    /// engine passes `max_batch`.
    pub fn next_jobs(self: &Arc<Self>, want: usize) -> Vec<ActiveJob<T>> {
        let want = want.max(1).min(self.cfg.max_batch.max(1));
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if st.closed {
                return Vec::new();
            }
            let dropped = purge_locked(&mut st, &self.cfg);
            if !dropped.is_empty() {
                drop(st);
                drop(dropped);
                st = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let free = self.cfg.max_batch.saturating_sub(st.active);
            if free == 0 || st.queue.is_empty() {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let n = want.min(free).min(st.queue.len());
            let mut jobs = Vec::with_capacity(n);
            let now = Instant::now();
            let policy = crate::kelly_sched::sched_policy();
            for _ in 0..n {
                let pick = crate::kelly_sched::pick_admission_idx(
                    st.queue.len(), policy, now,
                    |i| { let q = &st.queue[i]; (q.rem_hint, q.enqueued) },
                ).expect("queue non-empty");
                let q = st.queue.remove(pick).expect("pick in bounds");
                st.active += 1;
                st.stats.admitted += 1;
                jobs.push(ActiveJob {
                    sched: Arc::clone(self),
                    id: q.id,
                    payload: Some(q.payload),
                    cancel: q.cancel,
                });
            }
            return jobs;
        }
    }

    /// Non-blocking admission: take up to `want` jobs if the queue is non-empty and
    /// active capacity is free, otherwise return an empty vec immediately. Used by the
    /// batching worker to pull new requests into an already-running batch without
    /// blocking decode rounds.
    pub fn try_next_jobs(self: &Arc<Self>, want: usize) -> Vec<ActiveJob<T>> {
        let want = want.max(1).min(self.cfg.max_batch.max(1));
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if st.closed {
                return Vec::new();
            }
            let dropped = purge_locked(&mut st, &self.cfg);
            if !dropped.is_empty() {
                drop(st);
                drop(dropped);
                st = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let free = self.cfg.max_batch.saturating_sub(st.active);
            if free == 0 || st.queue.is_empty() {
                return Vec::new();
            }
            let n = want.min(free).min(st.queue.len());
            let mut jobs = Vec::with_capacity(n);
            let now = Instant::now();
            let policy = crate::kelly_sched::sched_policy();
            for _ in 0..n {
                let pick = crate::kelly_sched::pick_admission_idx(
                    st.queue.len(), policy, now,
                    |i| { let q = &st.queue[i]; (q.rem_hint, q.enqueued) },
                ).expect("queue non-empty");
                let q = st.queue.remove(pick).expect("pick in bounds");
                st.active += 1;
                st.stats.admitted += 1;
                jobs.push(ActiveJob {
                    sched: Arc::clone(self),
                    id: q.id,
                    payload: Some(q.payload),
                    cancel: q.cancel,
                });
            }
            return jobs;
        }
    }

    /// Convenience wrapper for admitting at most one job (`next_jobs(1)`).
    pub fn next_job(self: &Arc<Self>) -> Option<ActiveJob<T>> {
        self.next_jobs(1).into_iter().next()
    }

    /// Stop the scheduler: wake blocked workers (which see `Closed`/empty) and drop queued
    /// payloads so their handlers observe the disconnect and exit.
    pub fn close(&self) {
        let dropped = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.closed = true;
            let mut dropped = Vec::with_capacity(st.queue.len());
            while let Some(q) = st.queue.pop_front() {
                st.stats.dropped_cancelled += 1;
                dropped.push(q.payload);
            }
            dropped
        };
        drop(dropped);
        self.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn cfg(max_batch: usize, max_queue: usize) -> SchedulerConfig {
        SchedulerConfig {
            max_batch,
            max_queue,
            queue_timeout: None,
            generation_timeout: None,
        }
    }

    #[test]
    fn cancel_token_flag_wakers_and_deadline() {
        let t = CancelToken::new();
        assert!(t.check().is_ok());
        assert_eq!(t.check(), Ok(()));

        let fired = Arc::new(AtomicBool::new(false));
        let f2 = fired.clone();
        t.on_cancel(move || f2.store(true, Ordering::SeqCst));
        assert!(!fired.load(Ordering::SeqCst));
        t.clone().cancel();
        assert!(t.is_cancelled());
        assert!(fired.load(Ordering::SeqCst));
        assert_eq!(t.check(), Err(CancelReason::Cancelled));

        // Waker registered after cancellation fires immediately.
        let fired2 = Arc::new(AtomicBool::new(false));
        let f3 = fired2.clone();
        t.on_cancel(move || f3.store(true, Ordering::SeqCst));
        assert!(fired2.load(Ordering::SeqCst));

        // Second cancel is a no-op (wakers ran once).
        t.cancel();

        // Deadline path.
        let d = CancelToken::new();
        d.set_deadline_in(Duration::from_millis(15));
        assert_eq!(d.check(), Ok(()));
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(d.check(), Err(CancelReason::Timeout));
        assert!(!d.is_cancelled());
        d.clear_deadline();
        assert_eq!(d.check(), Ok(()));
        // Cancel wins over timeout.
        d.set_deadline_in(Duration::from_millis(5));
        std::thread::sleep(Duration::from_millis(15));
        d.cancel();
        assert_eq!(d.check(), Err(CancelReason::Cancelled));
    }

    #[test]
    fn fifo_admission_and_active_limit() {
        let s = Scheduler::new(cfg(1, 4));
        for i in 0..3u32 {
            s.submit(i, CancelToken::new()).unwrap();
        }
        let mut j1 = s.next_job().unwrap();
        assert_eq!(j1.take_payload(), 0);
        assert_eq!(s.counts(), (1, 2));

        // Active limit 1: another worker would block until j1 releases its slot.
        let s2 = Arc::clone(&s);
        let (tx, rx) = mpsc::channel();
        let h = std::thread::spawn(move || {
            tx.send(s2.next_job().map(|mut j| j.take_payload())).unwrap();
        });
        std::thread::sleep(Duration::from_millis(40));
        assert!(rx.try_recv().is_err(), "second worker must block at active limit");
        drop(j1);
        let got = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(got, Some(1));
        h.join().unwrap();
        drop(s.next_job().unwrap());
        std::thread::sleep(Duration::from_millis(10));
        assert_eq!(s.stats().admitted, 3);
        assert_eq!(s.counts().0, 0);
    }

    #[test]
    fn batch_admission_respects_max_batch_and_fifo_order() {
        let s = Scheduler::new(cfg(3, 8));
        for i in 0..5u32 {
            s.submit(i, CancelToken::new()).unwrap();
        }
        let mut jobs = s.next_jobs(8);
        assert_eq!(jobs.len(), 3, "capped by max_batch");
        let batch: Vec<u32> = jobs.iter_mut().map(|j| j.take_payload()).collect();
        assert_eq!(batch, vec![0, 1, 2]);
        assert_eq!(s.counts(), (3, 2));
        // While 3 are active, even a blocking next_jobs(1) has no free slot.
        let s2 = Arc::clone(&s);
        let (tx, rx) = mpsc::channel();
        let h = std::thread::spawn(move || {
            let mut j = s2.next_jobs(2);
            let v: Vec<u32> = j.drain(..).map(|mut j| j.take_payload()).collect();
            tx.send(v).unwrap();
        });
        std::thread::sleep(Duration::from_millis(40));
        assert!(rx.try_recv().is_err());
        // Release one active slot: worker admits min(want=2, free=1) = one FIFO job (3).
        drop(jobs.remove(0));
        let v = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(v, vec![3]);
        h.join().unwrap();
    }

    #[test]
    fn queue_full_rejected_cleanly() {
        let s = Scheduler::new(cfg(1, 2));
        s.submit(1u32, CancelToken::new()).unwrap();
        s.submit(2u32, CancelToken::new()).unwrap();
        assert_eq!(s.submit(3u32, CancelToken::new()), Err(SubmitError::QueueFull));
        assert_eq!(s.stats().rejected_queue_full, 1);
        // Admitting one frees one queue slot.
        let mut j = s.next_job().unwrap();
        assert_eq!(j.take_payload(), 1);
        assert_eq!(s.counts(), (1, 1));
        s.submit(4u32, CancelToken::new()).unwrap();
        assert_eq!(s.submit(5u32, CancelToken::new()), Err(SubmitError::QueueFull));
        drop(j);
        let mut j2 = s.next_job().unwrap();
        assert_eq!(j2.take_payload(), 2);
        drop(j2);
        let mut j3 = s.next_job().unwrap();
        assert_eq!(j3.take_payload(), 4);
    }

    #[test]
    fn cancel_while_queued_removes_job_promptly() {
        let s = Scheduler::new(cfg(1, 2));
        let c1 = CancelToken::new();
        let c2 = CancelToken::new();
        s.submit(1u32, c1).unwrap();
        s.submit(2u32, c2.clone()).unwrap();
        // Queue is full; cancelling the second waiter must free its slot without a worker
        // ever popping it.
        assert_eq!(s.submit(3u32, CancelToken::new()), Err(SubmitError::QueueFull));
        c2.cancel();
        assert_eq!(s.counts(), (0, 1));
        assert!(s.stats().dropped_cancelled >= 1);
        s.submit(3u32, CancelToken::new()).unwrap();

        // Only 1 and 3 are admitted; cancelled 2 is gone.
        let mut a = s.next_job().unwrap();
        assert_eq!(a.take_payload(), 1);
        drop(a);
        let mut b = s.next_job().unwrap();
        assert_eq!(b.take_payload(), 3);
    }

    #[test]
    fn cancel_already_cancelled_token_at_submit_is_purged() {
        let s = Scheduler::new(cfg(1, 2));
        let c = CancelToken::new();
        c.cancel();
        // submit registers the waker after enqueueing; on_cancel fires immediately and the
        // queued job is removed (payload dropped) rather than lingering in the queue.
        s.submit(9u32, c).unwrap();
        assert_eq!(s.counts(), (0, 0));
        assert!(s.stats().dropped_cancelled >= 1);
    }

    #[test]
    fn queue_timeout_purges_waiters() {
        let mut c = cfg(1, 2);
        c.queue_timeout = Some(Duration::from_millis(30));
        let s = Scheduler::new(c);
        s.submit(1u32, CancelToken::new()).unwrap();
        s.submit(2u32, CancelToken::new()).unwrap();
        let mut j = s.next_job().unwrap();
        assert_eq!(j.take_payload(), 1);
        std::thread::sleep(Duration::from_millis(50));
        // Queue slot is reclaimed after timeout expiry.
        s.submit(3u32, CancelToken::new()).unwrap();
        assert!(s.stats().dropped_queue_timeout >= 1);
        drop(j);
        let mut j3 = s.next_job().unwrap();
        assert_eq!(j3.take_payload(), 3);
    }

    #[test]
    fn close_wakes_blocked_worker_and_drops_queue() {
        let s = Scheduler::new(cfg(1, 4));
        s.submit(1u32, CancelToken::new()).unwrap();
        let s2 = Arc::clone(&s);
        let (tx, rx) = mpsc::channel();
        let h = std::thread::spawn(move || {
            let mut j = s2.next_job();
            tx.send(j.as_mut().map(|j| j.take_payload())).unwrap();
            drop(j);
            let j2 = s2.next_job();
            tx.send(j2.map(|mut j| j.take_payload())).unwrap();
        });
        // Worker pops job 1, releases it, then blocks on the empty queue.
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), Some(1));
        std::thread::sleep(Duration::from_millis(30));
        assert!(rx.try_recv().is_err(), "worker should be blocked on empty queue");
        s.close();
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), None);
        h.join().unwrap();
        assert_eq!(s.submit(2u32, CancelToken::new()), Err(SubmitError::Closed));
    }

    #[test]
    fn active_job_drop_releases_slot_and_cancel_does_not_corrupt_counts() {
        let s = Scheduler::new(cfg(2, 4));
        let c = CancelToken::new();
        s.submit(7u32, c.clone()).unwrap();
        let mut j = s.next_job().unwrap();
        assert_eq!(j.take_payload(), 7);
        c.cancel();
        assert_eq!(s.counts().0, 1);
        drop(j);
        assert_eq!(s.counts().0, 0);
        // Scheduler still works afterwards.
        s.submit(8u32, CancelToken::new()).unwrap();
        let mut j2 = s.next_job().unwrap();
        assert_eq!(j2.take_payload(), 8);
    }

    #[test]
    fn try_next_jobs_is_nonblocking_and_respects_limits() {
        let s = Scheduler::new(cfg(2, 4));
        // Empty queue: returns immediately with nothing.
        assert!(s.try_next_jobs(2).is_empty());
        s.submit(1u32, CancelToken::new()).unwrap();
        s.submit(2u32, CancelToken::new()).unwrap();
        s.submit(3u32, CancelToken::new()).unwrap();
        let mut got = s.try_next_jobs(8);
        assert_eq!(got.len(), 2, "capped by max_batch");
        let vals: Vec<u32> = got.iter_mut().map(|j| j.take_payload()).collect();
        assert_eq!(vals, vec![1, 2]);
        // While both active slots are held, try returns empty even with a waiter.
        assert!(s.try_next_jobs(2).is_empty());
        // Dropping one active job frees a slot and the waiter can be pulled.
        drop(got.remove(0));
        let mut rest = s.try_next_jobs(2);
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].take_payload(), 3);
        drop(rest);
        drop(got);
    }
}
