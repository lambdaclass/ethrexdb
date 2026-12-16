# Live storage reads and filter rebuilds

## POSIX reads

When a container cannot use `io_uring`, choose `PosixFileStore`. It uses a shared pool of up to 12 workers for batches with at least four remaining pages. Linux first consumes pages available through `RWF_NOWAIT`. Short reads, unsupported calls and errors return to the regular positional read path. The caller keeps at most 24 requests outstanding. Smaller batches run inline.

`read_pages` preserves input order and per-page errors, including duplicates. `read_pages_streaming` invokes the callback on the calling thread as results arrive. Use its index to identify the original request. Keep callbacks short.

### Local measurement

The table shows elapsed time for 4,096 nonsequential 4 KiB reads on a Ryzen 9 9950X Linux NVMe host. Each column is the median of three runs against a synced 256 MiB file. Page IDs follow `(i * 23143) % 65536`. Cold runs requested `POSIX_FADV_DONTNEED` before each pass. Warm runs repeated the same reads. The OS can ignore the eviction hint. The baseline is the serial implementation at `e4c2ee6`.

| Pages per batch | Cold serial | Cold parallel | Warm serial | Warm with cache probe |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 225.23 ms | 106.12 ms | 1.77 ms | 1.77 ms |
| 16 | 225.32 ms | 49.10 ms | 2.01 ms | 2.06 ms |
| 64 | 234.25 ms | 35.22 ms | 4.34 ms | 3.16 ms |
| 256 | 238.68 ms | 30.45 ms | 3.59 ms | 4.07 ms |

These are local batch measurements. The warm 256-page run regressed by 0.49 ms over 4,096 reads. Measure end-to-end block latency and CPU on the target host. Single-slot reads and direct `io_uring` reads use other paths.

## Rebuild an L3 hot filter during execution

Let the empty-slot tracker observe live traffic before building. Call this synchronous method on a background task. Keep a clone of the cancellation token for shutdown.

```rust
use ethrexdb::{Database, DbError};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

fn start(db: Arc<Database>) -> (Arc<AtomicBool>, std::thread::JoinHandle<Result<(), DbError>>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = cancel.clone();
    let task = std::thread::spawn(move || {
        db.build_storage_filter_l3_hot_from_snapshot(64 << 20, 7, 2, &stop)?;
        Ok(())
    });
    (cancel, task)
}

// On shutdown, call cancel.store(true, Ordering::Release) and join the task.
// DbError::StorageFilterCancelled indicates cooperative cancellation.
```

- The builder pins the durable disk version. It uses one or two workers with best-effort low priority on Linux. The scan and Ribbon solve run outside the checkpoint lock. A worker already reading a batch or solving a shard can take time to stop.
- Checkpoints record written slots while the build runs. The builder replays those writes outside the lock and checks again under the lock before swapping the filter. Deletions and wipes may leave harmless positive answers. Ordinary snapshot reads still validate values and storage generations.
- One build per database is allowed. More than 262,144 queued writes between drains aborts publication. A concurrent clear or replacement wins. The filter budget targets the installed filter. Allow extra memory for the previous filter, solver workspace and pending writes. Pinned disk versions delay page reuse.
- Publication is in memory. `save_storage_filter` persists a bound sidecar and still takes the checkpoint lock through file sync. Schedule that step separately. A stale sidecar is rejected on reopen.

## Identify the remaining replay costs

The earlier Mainnet audit classified 2,036 storage reads across 100 blocks by elapsed time. The slow bucket averaged 312 µs. The audit reported that the stale storage filter was skipped. Elapsed time alone cannot identify the number of dependent reads.

For a diagnostic replay, enable the Cargo feature `ethrexdb/storage-read-trace` in the dependent crate. Each synchronous `ReadSnapshot::storage` call taking at least 120 µs emits `[EDB_SLOW_STORAGE]` with thread ID, duration, logical page batches, pages requested, directory hits and fallbacks. Compare the same blocks with and without a valid trained filter. Exclude trace logging from timed comparisons. Counts describe calls to the built-in page stores. Cache hits, in-flight coalescing and device scheduling affect physical I/O.

A cold owner-generation miss can fetch account and slot pages in one batch. A directory candidate that lacks the key can prove absence only strictly between live keys. Boundary gaps require authoritative tree descent. A local v6 test with page and row caches disabled found all 1,300 present slots in one batch. Of 6,000 absent slots, 153 needed three or four batches. A filter covering the test contracts reduced that count to one in one run. Hash seeds and coverage vary.

For Merkle replay, set `ETHREXDB_M28_TELEMETRY=1`. The `[EDB_DRAIN]` record splits `cvar_us` into setup and promotion, dispatch and indexing, remaining reply wait, and queue cleanup. The workers and indexing overlap. Shards now reply before freeing their staging maps. The worker deadline is shared across four shards and starts on entry to `finish`. It is 250 µs or 450 µs with promoted work on pools below ten workers, and 400 µs or 1,200 µs on wider pools. The reply timeout allows another 5 ms. A 575 µs total can therefore exceed the worker deadline. Compare total drain and p99 on the same blocks below 15 million gas before adjusting the deadline.

`ethrexdb::simd_keccak_lanes()` reports the runtime width. The x86 paths process four inputs with AVX2 or eight with AVX-512 when the required CPU features are available. Small batches use narrower paths. Lane count alone gives no wall-time speedup guarantee.
