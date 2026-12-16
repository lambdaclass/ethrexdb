//! Replay-only attribution for slow synchronous storage reads. A PageStore
//! batch can contain two pages, join an in-flight read, or hit the OS cache.
//! No keys, addresses, or values are emitted.
use std::cell::Cell;
use std::time::Instant;

#[derive(Clone, Copy, Default)]
struct Trace {
    calls: usize,
    pages: usize,
    fallbacks: u64,
    hits: u64,
}

thread_local! {
    static TRACE: Cell<Trace> = Cell::new(Trace::default());
}

pub(crate) fn batch(pages: usize) {
    let mut trace = TRACE.get();
    trace.calls += 1;
    trace.pages += pages;
    TRACE.set(trace);
}

pub(crate) fn directory(hits: u64, fallbacks: u64) {
    let mut trace = TRACE.get();
    trace.hits += hits;
    trace.fallbacks += fallbacks;
    TRACE.set(trace);
}

pub(super) struct StorageTimer(Instant);

impl StorageTimer {
    pub(super) fn start() -> Self {
        TRACE.set(Trace::default());
        Self(Instant::now())
    }
}

impl Drop for StorageTimer {
    fn drop(&mut self) {
        let elapsed = self.0.elapsed();
        if elapsed.as_nanos() >= 120_000 {
            let t = TRACE.get();
            let thread = std::thread::current();
            eprintln!(
                "[EDB_SLOW_STORAGE] tid={:?} us={} batches={} pages={} lidx_hits={} lidx_fallbacks={}",
                thread.id(),
                elapsed.as_micros(),
                t.calls,
                t.pages,
                t.hits,
                t.fallbacks
            );
        }
    }
}
