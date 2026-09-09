//! Latency-oriented row pool for decode GEMV.
//!
//! Decode issues ~500 matmuls per token, each 0.1–0.5 ms of work; rayon's wake-up and
//! join cost ~100 µs per call on macOS, most of the decode budget. Here workers spin on a
//! packed `(epoch << 32) | next_row` word and claim chunks with one CAS, so a job costs a
//! few µs to start and dynamic balancing (P/E cores differ ~3x) comes for free.
//! Completion is counted in rows, so a worker that is parked simply misses a job.
//! Workers park after ~2 ms idle and are unparked on the next job.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;

type Job = dyn Fn(usize, usize) + Sync + 'static;

struct Shared {
    /// `(epoch << 32) | next_row`; the epoch guards against claiming rows of a stale job.
    state: AtomicU64,
    /// Job description for the current epoch; written before the epoch is published.
    job: AtomicUsize, // *const Job as two words: we store a pointer to a fat pointer
    rows: AtomicUsize,
    chunk: AtomicUsize,
    done: AtomicUsize,
    parked: Vec<AtomicBool>,
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<thread::Thread>,
}

const MASK: u64 = 0xFFFF_FFFF;
/// Spin iterations before parking (~2 ms).
const SPIN: u32 = 200_000;

impl Pool {
    fn new(n_workers: usize) -> Self {
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            job: AtomicUsize::new(0),
            rows: AtomicUsize::new(0),
            chunk: AtomicUsize::new(1),
            done: AtomicUsize::new(0),
            parked: (0..n_workers).map(|_| AtomicBool::new(false)).collect(),
        });
        let threads = (0..n_workers)
            .map(|i| {
                let sh = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("bonsai-pool-{i}"))
                    .spawn(move || worker(sh, i))
                    .expect("spawn pool worker")
                    .thread()
                    .clone()
            })
            .collect();
        Self { shared, threads }
    }

    /// Run `f(r0, r1)` over `[0, rows)` in chunks of `chunk` rows across the pool and the
    /// calling thread; returns when every row is done.
    pub fn run<'a>(&self, rows: usize, chunk: usize, f: &'a (dyn Fn(usize, usize) + Sync + 'a)) {
        if rows == 0 {
            return;
        }
        let sh = &*self.shared;
        // SAFETY (lifetime): the borrow is erased to 'static only for the duration of this
        // call; no worker calls `f` after `done == rows` because every row is claimed before
        // it is processed and counted after, and we do not return before that.
        let fat: *const (dyn Fn(usize, usize) + Sync + 'a) = f;
        let fat: *const Job = unsafe { std::mem::transmute(fat) };
        let boxed = Box::new(fat);
        let job_ptr = Box::into_raw(boxed) as usize;
        sh.job.store(job_ptr, Ordering::Relaxed);
        sh.rows.store(rows, Ordering::Relaxed);
        sh.chunk.store(chunk.max(1), Ordering::Relaxed);
        sh.done.store(0, Ordering::Relaxed);
        let epoch = (sh.state.load(Ordering::Relaxed) >> 32) + 1;
        sh.state.store(epoch << 32, Ordering::SeqCst);
        for (i, t) in self.threads.iter().enumerate() {
            if sh.parked[i].load(Ordering::SeqCst) {
                t.unpark();
            }
        }
        work(sh, epoch);
        while sh.done.load(Ordering::Acquire) < rows {
            std::hint::spin_loop();
        }
        // SAFETY: no worker dereferences `job` once all rows are done (see above).
        unsafe { drop(Box::from_raw(job_ptr as *mut *const Job)) };
    }
}

/// Claim and process chunks of the job at `epoch` until none are left.
fn work(sh: &Shared, epoch: u64) {
    loop {
        let s = sh.state.load(Ordering::Acquire);
        if s >> 32 != epoch {
            return;
        }
        let rows = sh.rows.load(Ordering::Relaxed);
        let next = (s & MASK) as usize;
        if next >= rows {
            return;
        }
        let chunk = sh.chunk.load(Ordering::Relaxed);
        let end = (next + chunk).min(rows);
        if sh
            .state
            .compare_exchange_weak(
                s,
                (epoch << 32) | end as u64,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_err()
        {
            continue;
        }
        // SAFETY: `job` was published before this epoch and stays valid until `done == rows`,
        // which cannot happen before this chunk is counted below.
        let f = unsafe { &**(sh.job.load(Ordering::Relaxed) as *const *const Job) };
        f(next, end);
        sh.done.fetch_add(end - next, Ordering::Release);
    }
}

fn worker(sh: Arc<Shared>, i: usize) {
    let mut seen = 0u64;
    let mut idle = 0u32;
    loop {
        let epoch = sh.state.load(Ordering::Acquire) >> 32;
        if epoch != seen {
            seen = epoch;
            idle = 0;
            work(&sh, epoch);
            continue;
        }
        idle += 1;
        if idle < SPIN {
            std::hint::spin_loop();
            continue;
        }
        sh.parked[i].store(true, Ordering::SeqCst);
        if sh.state.load(Ordering::SeqCst) >> 32 == seen {
            thread::park();
        }
        sh.parked[i].store(false, Ordering::SeqCst);
        idle = 0;
    }
}

/// Process-wide pool with one worker per logical CPU minus the caller.
pub fn global() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Pool::new(n.saturating_sub(1))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_covers_every_row_exactly_once() {
        let pool = Pool::new(3);
        for &(rows, chunk) in &[(1usize, 1usize), (7, 2), (1000, 16), (33, 100)] {
            let hits: Vec<AtomicUsize> = (0..rows).map(|_| AtomicUsize::new(0)).collect();
            pool.run(rows, chunk, &|r0, r1| {
                for r in r0..r1 {
                    hits[r].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "rows={rows}"
            );
        }
        // Back-to-back jobs must not bleed into each other.
        let total = AtomicUsize::new(0);
        for _ in 0..200 {
            pool.run(50, 4, &|r0, r1| {
                total.fetch_add(r1 - r0, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 200 * 50);
    }
}
