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
- Publication is in memory. On the background task, call `db.save_storage_filter(&path)?` to persist the active filter. Both the snapshot builder and save method are also available through `EthrexStateStore`.

### Saving while checkpoints continue

Saving is synchronous for the caller and serialized with other saves on the same database. It captures the active filter and durable identity under the checkpoint lock. Encoding, checksumming, file sync, rename and directory sync all run after releasing that lock. Bloom words and Ribbon delta words only gain bits while the captured filter is live. Later inserts can add false positives for the captured generation. The checksum covers the exact bytes written, with one load per mutable word.

`Ok(false)` means no active filter was available. `Ok(true)` means the captured generation was saved. A checkpoint during the save may already have advanced the head. Loading such a sidecar returns `Ok(None)`, and a later background save can refresh it. Rebuilding or saving the filter never changes the durable state root.

## Identify the remaining replay costs

The earlier Mainnet audit classified 2,036 storage reads across 100 blocks by elapsed time. The slow bucket averaged 312 µs. The audit reported that the stale storage filter was skipped. Elapsed time alone cannot identify the number of dependent reads.

For a diagnostic replay, enable the Cargo feature `ethrexdb/storage-read-trace` in the dependent crate. Each synchronous `ReadSnapshot::storage` call taking at least 120 µs emits `[EDB_SLOW_STORAGE]` with thread ID, duration, logical page batches, pages requested, directory hits and fallbacks. Compare the same blocks with and without a valid trained filter. Exclude trace logging from timed comparisons. Counts describe calls to the built-in page stores. Cache hits, in-flight coalescing and device scheduling affect physical I/O.

A cold owner-generation miss can fetch account and slot pages in one batch. A directory candidate that lacks the key can prove absence only strictly between live keys. Boundary gaps require authoritative tree descent. A local v6 test with page and row caches disabled found all 1,300 present slots in one batch. Of 6,000 absent slots, 153 needed three or four batches. A filter covering the test contracts reduced that count to one in one run. Hash seeds and coverage vary.

For Merkle replay, set `ETHREXDB_M28_TELEMETRY=1`. The `[EDB_DRAIN]` record splits `cvar_us` into setup and promotion, dispatch and indexing, remaining reply wait, and queue cleanup. The workers and indexing overlap. Shards now reply before freeing their staging maps. The worker deadline is shared across four shards and starts on entry to `finish`. It is 250 µs or 450 µs with promoted work on pools below ten workers, and 400 µs or 1,200 µs on wider pools. The reply timeout allows another 5 ms. A 575 µs total can therefore exceed the worker deadline. Compare total drain and p99 on the same blocks below 15 million gas before adjusting the deadline.

`ethrexdb::simd_keccak_lanes()` reports the runtime width. The x86 paths process four inputs with AVX2 or eight with AVX-512 when the required CPU features are available. Small batches use narrower paths. Lane count alone gives no wall-time speedup guarantee.

## Benchmark slot reads and writes

Run on Linux with a local NVMe drive under `target/` and permission to create an `io_uring`. Choose six available CPUs on the same physical core group.

```sh
cargo build --release --locked --example storage_latency
taskset -c 2-7 target/release/examples/storage_latency
```

The [benchmark](../examples/storage_latency.rs) alternates AB and BA for 120 pairs per row. Each batch reads 64 slots from distinct owners on a v6 fixture with 8,192 owners, eight slots per owner, a leaf directory, direct I/O, a 16 MiB page cache and no row or owner-generation cache. Cold samples clear database caches. Warm samples repeat the same work after a priming pass. Writes include one original read per slot and a single `commit_flat_v2` for all 64 changes. They exclude durable checkpointing, rollback, gas accounting and EVM execution. The example checks every returned value, compares state roots and verifies rollback to the same parent.

The first comparison toggles an existing Ribbon filter. Its 64 MiB budget covers **every owner** in this small fixture using just 75,944 bytes. Real coverage varies. Filter construction, load and save happen outside timing. The second comparison keeps that filter active on both sides and toggles [Mithril](./mithril.md). It trains three times on the exact order of eight groups of eight keys before each pair, a favorable case for prediction. Timed calls include prediction, scheduling and ordinary reads. The demand path never waits for hints. The cache guard stays off. The table shows local Ryzen 9 9950X results in **microseconds per batch**, baseline → enabled.

| Feature | Workload | Cold median | Cold p95 | Warm median | Warm p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Filter | Read existing | 2795.7 → 2833.0 | 3250.9 → 3238.8 | 18.8 → 22.0 | 34.4 → 35.9 |
| Filter | Read absent | 3183.8 → 2.1 | 3366.9 → 82.2 | 27.0 → 1.5 | 42.9 → 2.9 |
| Filter | Read half absent | 2951.4 → 1442.5 | 3268.9 → 1676.5 | 26.5 → 12.9 | 44.9 → 20.6 |
| Filter | Update existing | 5374.1 → 5415.5 | 10925.5 → 9443.2 | 230.6 → 227.1 | 320.9 → 382.7 |
| Filter | Insert absent | 10737.1 → 3847.9 | 13266.8 → 5966.4 | 221.3 → 188.4 | 316.5 → 251.4 |
| Mithril | Read recurring existing | 7336.4 → 2881.3 | 9833.0 → 5052.6 | 21.2 → 48.7 | 43.5 → 63.2 |
| Mithril | Update recurring existing | 11737.8 → 7222.1 | 14909.1 → 9795.7 | 221.5 → 249.6 | 310.4 → 352.4 |

Mithril won 119/120 cold read pairs and 118/120 cold update pairs, but only 2/120 warm read pairs and 22/120 warm update pairs. Cold read traffic rose from 65 to 69 pages. For updates, the median original read phase fell from 7,273 to 2,811 µs while the apply phase was nearly unchanged at 4,222 versus 4,166 µs. Device latency shifted during the run, so compare within rows only. Each phase has its own median. Keep prediction off on warm paths. The experiments have different baselines and cannot be added. Measure the actual mix of absent, predictable and already cached slots before estimating any block benefit.

## Cache admission under scan pressure

Enable `ETHREXDB_GUARD_HOT_LEAVES=1` before opening a database or call `db.set_leaf_admission_guard(true)`. On a full shard, a first-time unpinned leaf can replace an unreferenced leaf among the first eight probationary entries. Otherwise the page serves this request without entering the cache. A bypassed demand records a ghost so a repeat can enter through normal S3-FIFO admission. Speculative hints get no such promotion. Check `db.admission_stats()` for bypass counts. This can protect stale pages and waste useful prefetch, so the guard defaults to off.

Run `ETHREXDB_M28_TELEMETRY=1 cargo run --release --locked --example storage_pressure`. The first half uses a 256 KiB cache, two successive 40-key hot sets and 32 waves of 128 hints per hot set. On the local run, hot demand reads during the scans fell from 32 and 57 pages to zero in each phase. This excludes priming, including the second pass over the changed hot set (33 → 19 pages), and speculative traffic. On SIGMA repeat with the real 4 GiB cache and fixed host memory budget. Compare identical blocks with the guard alone, prediction alone and both, tracking demand p95/p99, total reads, RSS, CPU, evictions and bypasses.

## Attribute SSTORE costs

A first SSTORE to a slot can use a single database result for both current and original values. The LEVM resident path can avoid a database read entirely. Count the actual calls reaching `get_value_from_database` from `access_storage_slot_for_sstore`, split by cache outcome and time. Measure SLOAD separately. Regression coefficients from different block samples, cache ages and node configurations cannot establish the cost of the database alone.

With `ETHREXDB_M28_TELEMETRY=1`, correlate those counts by block with `[EDB_STORAGE_UPDATE]`. This record describes each v2 overlay build, including speculative attempts. Separate committed builds before aggregating. It reports submitted slots, unique final slots, deletions, wipes, owner count, maximum slots per owner, reuse, split counts and phase timings. Submitted writes can already be coalesced by Ethrex. Storage prefetch is included in storage Merkle time and state work can overlap. Avoid summing these timers. The second half of `storage_pressure` compares 128 writes to one repeated slot, 128 slots in one contract and one slot each in 128 contracts, checking equal roots with the guard off and on. With the guard off our test read 2, 46 and 123 original pages respectively and another 263, 301 and 830 pages to apply the updates. With the guard enabled, apply counts were 263, 306 and 837. The owner distribution matters even for the same number of submitted writes.

### Warm Merkle control

Use `cargo run --release --locked --example merkle_skew -- --overlay` to keep the parent in memory and check every root against the independent oracle. With the same example on `8d96299` and this revision, 24 alternating six-core pairs gave the following median session finish times. Each run discards five warmups and measures 40 updates per case.

| Workload | Baseline µs | Candidate µs | Pairs won |
| --- | ---: | ---: | ---: |
| Four writes | 23.80 | 23.45 | 15/24 |
| 256 spread writes | 257.80 | 258.05 | 12/24 |
| 256 writes under one byte prefix | 110.60 | 109.15 | 13/24 |
| 256 writes with a late overwrite | 214.90 | 203.10 | 11/24 |

The warm results show no consistent improvement. For spread writes the median run p95 rose from 292 to 301 µs. The candidate avoids cloning storage anchors for presence checks. A broader change borrowing summaries throughout deep scans was removed after mixed results.
