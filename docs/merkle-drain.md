# Mainnet replay of Merkle changes

On warm buffered state, the candidate won all eight pairs against `8b5fddc`. **Six-thread block time fell by 1.34 ms and sixteen-thread block time fell by 0.89 ms.** Exposed Merkle drain fell by 1.13 and 0.93 ms respectively. On sixteen threads the remaining drain gap to RocksDB was 0.58 ms, even though EthrexDB finished the block 0.28 ms sooner. The 1.5 ms drain goal remains open.

**The cold result is mixed.** Across 16 pairs per setting, block time fell by 0.10 ms on sixteen threads and by 0.38 ms on six threads with 1 GiB. On six threads with 4 GiB it rose by 0.01 ms, with p99 up 0.48 ms. These small differences sit within the run-to-run spread. The replay cannot establish zero cold regressions.

Across all experiments, the [532 timed runs](./merkle-drain.csv) covered 68,096 executions of the same 128 blocks. The final build accounted for 56 runs and 7,168 executions. All roots matched. Every EthrexDB run ended with zero prepared-read and snapshot pins. Peak process RSS for the final six-thread build was 4,228 MiB, below the 8 GiB limit.

## Direct comparison

Times are means across four alternating rounds, with 100 steady blocks per run. Peak RSS is the highest process measurement in each row. EthrexDB used a 4 GiB cache budget on both profiles. RocksDB used a 4 GiB block cache on six threads and 12 GiB on sixteen.

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Warm 6 | `8b5fddc` | 4 | 21.89 | 5.89 | 41.22 | 44.30 | 4197 |
| Warm 6 | Final | 4 | 20.55 | 4.76 | 36.99 | 40.79 | 4193 |
| Warm 6 | RocksDB | 4 | 27.72 | 4.45 | 56.59 | 85.79 | 6195 |
| Warm 16 | `8b5fddc` | 4 | 13.11 | 3.66 | 24.45 | 26.70 | 4340 |
| Warm 16 | Final | 4 | 12.21 | 2.72 | 22.72 | 25.14 | 4336 |
| Warm 16 | RocksDB | 4 | 12.49 | 2.14 | 23.39 | 27.71 | 10204 |
| Cold 6 | `8b5fddc` | 4 | 32.34 | 7.89 | 60.81 | 68.25 | 4227 |
| Cold 6 | Final | 4 | 32.32 | 7.86 | 61.61 | 65.19 | 4221 |
| Cold 6 | RocksDB | 4 | 44.44 | 9.70 | 88.83 | 111.91 | 6205 |
| Cold 16 | `8b5fddc` | 4 | 21.96 | 5.49 | 46.67 | 50.66 | 4385 |
| Cold 16 | Final | 4 | 22.10 | 5.61 | 46.41 | 53.09 | 4382 |
| Cold 16 | RocksDB | 4 | 24.93 | 4.77 | 49.60 | 107.20 | 10334 |

## Cold repeats

Each setting includes the four initial comparisons and 12 additional pairs with the same build. The last two columns are mean changes relative to the baseline. Negative numbers mean less time. The same 128 blocks were replayed each time, so these repeats measure run-to-run variation on one workload.

| Threads | Cache GiB | Faster pairs | Previous ms | Final ms | Block Δ ms | p99 Δ ms |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1 | 13 / 16 | 32.36 | 31.98 | -0.38 | +1.41 |
| 6 | 4 | 7 / 16 | 32.26 | 32.27 | +0.01 | +0.48 |
| 16 | 4 | 10 / 16 | 22.10 | 22.00 | -0.10 | -1.53 |

Two ways to summarize the cold tail give different results at 1 GiB. The table above averages the 16 per-run p99 values. Each uses only 100 observations, so a single slow pair can move the mean. The table below computes p99 over all 1,600 steady observations per arm, and shows the range of the 16 paired differences. Both include every run.

| Threads | GiB | Baseline pooled p99 ms | Final pooled p99 ms | Per-pair p99 change, ms |
|---:|---:|---:|---:|---:|
| 6 | 1 | 67.30 | 66.91 | -5.55 to +27.63 |
| 6 | 4 | 67.57 | 68.09 | -4.57 to +11.32 |
| 16 | 4 | 56.30 | 55.57 | -9.46 to +7.30 |

## How the design changed

The first pass kept the unified anchor prefetch. On a warm block it skipped the leaf prefetch and the co-located page scan. The on-demand version also skips the bulk anchor preparation and read passes on warm buffered v6 sessions. Workers look up the anchors they actually need. The same snapshot, generation checks and verified page reads apply. In a separate comparison, on-demand reads won all eight warm pairs against the first pass.

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Warm 6 | First pass | 4 | 20.62 | 5.12 | 38.42 | 41.97 | 4240 |
| Warm 6 | On demand | 4 | 20.07 | 4.42 | 36.71 | 41.66 | 4233 |
| Warm 16 | First pass | 4 | 13.55 | 3.47 | 24.61 | 28.11 | 4340 |
| Warm 16 | On demand | 4 | 12.53 | 2.74 | 23.45 | 26.87 | 4339 |

Separate instrumented replays measured these means in microseconds per block. Timers overlap. A zero indicates that the phase was skipped. Some work moves to the individual hash workers.

| Threads | Build | Warm skips / 100 | Index | Anchor prep | Anchor wave | Co-location | Storage prep | Storage Merkle |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | `8b5fddc` | 0 | 305 | 466 | 1192 | 312 | 713 | 3196 |
| 6 | First pass | 100 | 253 | 435 | 954 | 0 | 239 | 2869 |
| 6 | On demand | 100 | 254 | 0 | 0 | 0 | 225 | 3083 |
| 16 | `8b5fddc` | 0 | 424 | 412 | 723 | 262 | 503 | 1375 |
| 16 | First pass | 100 | 342 | 372 | 605 | 0 | 221 | 1062 |
| 16 | On demand | 100 | 346 | 0 | 0 | 0 | 202 | 1194 |

### The 1 GiB budget

At 1 GiB the first pass moved 64 MiB from the page cache into a 48 MiB storage bucket cache and a 16 MiB state bucket cache. A diagnostic cold replay recorded 286 storage bucket hits per block, up from zero. The table measures all first-pass changes together. At this budget both versions of the warm gate stay off.

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Warm 6 | `8b5fddc` | 4 | 22.64 | 6.20 | 40.88 | 46.16 | 3780 |
| Warm 6 | First pass | 4 | 22.12 | 5.69 | 39.73 | 44.68 | 3772 |
| Cold 6 | `8b5fddc` | 6 | 33.49 | 8.31 | 62.98 | 67.74 | 3791 |
| Cold 6 | First pass | 6 | 32.50 | 7.82 | 59.94 | 65.76 | 3781 |

We also repeated the cold comparison at 1 GiB with the final candidate.

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold 6 | `8b5fddc` | 4 | 32.47 | 8.03 | 60.75 | 67.16 | 3714 |
| Cold 6 | Final | 4 | 32.30 | 7.88 | 60.00 | 73.36 | 3694 |

### Direct I/O on six threads

The first on-demand build took 0.36 ms longer per cold block on six threads than the baseline. Its shortcut never fired in the cold trace. We then gave two prefetch jobs priority when the direct I/O execution cap is four or five. The total worker cap stays the same. These are the earlier three-way results followed by eight separate cold pairs comparing the revised scheduler to the baseline. The latter measures all changes together.

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Warm 6 | `8b5fddc` | 4 | 21.58 | 5.71 | 40.17 | 47.63 | 4269 |
| Warm 6 | On demand | 4 | 19.40 | 4.11 | 35.64 | 39.56 | 4267 |
| Warm 6 | RocksDB | 4 | 28.53 | 4.83 | 60.92 | 91.76 | 6206 |
| Warm 16 | `8b5fddc` | 4 | 13.72 | 3.93 | 25.84 | 28.85 | 4351 |
| Warm 16 | On demand | 4 | 12.71 | 2.79 | 23.57 | 27.10 | 4348 |
| Warm 16 | RocksDB | 4 | 13.07 | 2.22 | 24.87 | 28.27 | 10250 |
| Cold 6 | `8b5fddc` | 4 | 31.56 | 7.46 | 58.82 | 65.88 | 4272 |
| Cold 6 | On demand | 4 | 31.91 | 7.62 | 60.59 | 66.25 | 4260 |
| Cold 6 | RocksDB | 4 | 44.80 | 9.95 | 89.14 | 111.69 | 6253 |
| Cold 16 | `8b5fddc` | 4 | 22.42 | 5.47 | 46.16 | 57.66 | 4403 |
| Cold 16 | On demand | 4 | 22.34 | 5.45 | 47.05 | 56.88 | 4403 |
| Cold 16 | RocksDB | 4 | 25.27 | 5.08 | 48.80 | 105.62 | 10364 |

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold 6 | `8b5fddc` | 8 | 30.76 | 6.86 | 56.85 | 62.52 | 4340 |
| Cold 6 | Two jobs | 8 | 30.43 | 6.97 | 56.66 | 60.34 | 4340 |

### Cold tail on sixteen threads

With two priority prefetch jobs, the first 12 pairs were effectively flat on average and p99 rose 1.33 ms. We compared an alternative that allowed three jobs to prefetch during execution and then repeated the two-job comparison. Finally we tried one priority prefetch job. Each group below uses the baseline measured in the same rounds.

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold 16 | `8b5fddc` | 12 | 21.97 | 5.41 | 45.75 | 53.12 | 4385 |
| Cold 16 | Three jobs | 12 | 22.22 | 5.53 | 46.24 | 54.81 | 4384 |

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold 16 | `8b5fddc` | 12 | 22.26 | 5.43 | 46.53 | 56.29 | 4388 |
| Cold 16 | Two jobs | 12 | 22.41 | 5.57 | 46.35 | 56.11 | 4376 |

| Profile | Build | Pairs | Block ms | Drain ms | p95 ms | p99 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold 16 | `8b5fddc` | 12 | 22.14 | 5.45 | 45.65 | 55.31 | 4382 |
| Cold 16 | Final | 12 | 21.96 | 5.53 | 45.26 | 52.45 | 4376 |

Three jobs lost nine of twelve pairs and increased mean block time by 0.25 ms. The two-job build averaged 0.07 ms slower and p99 was 0.58 ms higher across all 24 pairs. One priority job won nine of the 12 additional pairs. On direct I/O, pools with a cap of eight or more now give priority to one prefetch job. Idle workers can still run additional reads.

We also tested restoring the original bulk preparation for cold reads. Across twelve cold sixteen-thread pairs, that took 0.16 ms longer than the baseline. We kept the compact prefixes.

## Full snapshot verification

The original verifier already scanned up to 12 subtrees at a time on fan-out roots. In a diagnostic run, the largest partition took 89.81 seconds while the next took 18.32 seconds. Adding more readers alone left a long wait for that last partition.

| Strategy | Seconds | Peak process MiB |
|---|---:|---:|
| Original, 12 scan workers | 99.64 | 439 |
| 30 scan workers | 97.79 | 479 |
| Largest first, 16 scan workers | 89.81 | 448 |
| Largest first and parallel storage hashing | 65.79 | 456 |

Each row is one full scan of the same v6 parent on a shared host exposing 30 logical CPUs. The [verifier](../src/db/verify.rs) ran with direct io_uring, queue depth 256, four I/O workers and the 401 MiB leaf directory loaded. Timing covered `Database::verify_inline_merkle_v2()` after open. Each scan checked every stored contract storage root and returned the durable parent state root `0x9b5a03b481f4835d3ca9575c84654c73ea96d6502e6cf614d4eac671e5b18f45`. Repeating the comparison in reverse order took 66.14 seconds for the candidate and 88.18 seconds for the original, with the same root and peak memory within 1 MiB of the first run. The 22–34 seconds saved apply only to this phase. The 15–20 second target remains open.

Fan-out roots keep contracts and depth-three state buckets together. For these roots the verifier estimates subtree sizes from height and branch entry count. At most 16 workers start with the largest estimates. The estimate changes only scan order. Each scan still validates its pages. Other roots use a single ordered stream.

When four spare CPUs are available, the largest partition can also split a contract after seeing at least 8,192 slots in its first depth-three bucket. The reader checks ordering across the whole stream before dispatch. Each of four workers processes entire storage prefixes in order. A bounded queue per worker holds up to 16 chunks of 2,048 slots. The verifier combines at most 4,096 summaries for one contract, preserving compact paths and inline children. Tests cover sparse prefixes, values of zero, duplicates, reversed keys, early termination and equality with a full recomputation.

## What changed

A cache miss in EthrexDB can still be a cheap read from the operating system's page cache. The old prefetch rule saw hundreds of pages and repeatedly scheduled work to fetch pages that were ready. The new rule also samples buffered point reads during a commit session. With at least 16 samples, a block can qualify when at most one read in 32 fails or takes 40 µs or longer. A block can also qualify under the existing rule of at most 12 leaf pages and 12 storage cache misses. Four consecutive qualifying commits and at least 2 GiB of page cache are required to skip the optional leaf prefetch. Direct I/O keeps the previous page-count rule. These counters are shared by readers of the same store. A mistaken classification changes scheduling only.

The Merkle coordinator indexes up to 4,096 depth-three buckets into the snapshot's immutable overlays. The newest entry through the selected parent wins, including deletions. The pool retains one reusable index (32 KiB on 64-bit systems). It holds no references to snapshot data between uses. Slot preparation sorts references by hash and input order, constructs paths for the final writes and passes compact prefixes to the anchor workers.

### Where SIMD helps

A separate instrumented build counted requests to the Keccak helpers between overlay publications for the last 100 warm 16-thread blocks. It saw 1,021,591 inputs to the single-input helper, including 558,504 inputs of at least 136 bytes. Multi-input calls handled 1,047,092 inputs. These counts cover inputs across workers. They cannot attribute cycles to the critical path. The counters were collected before the final batching change.

An MPT branch needs its children's hashes before it can be encoded. Independent parents at the same level can share a batch. The reducer now includes pairs of independent storage parents and encodes up to eight pending branches directly into reusable stack space. Empty, single-child and inline results retain their positions without consuming hash lanes. The runtime selects the available vector width. A single ready parent still uses the single-input path.

Of 19,175 depth-three split checks in that trace, the largest depth-two group had 18 mutations. The threshold is the larger of 32 and half a worker's share of outstanding mutations, rounded up. No group qualified. Lowering this threshold would create more tasks to coordinate while retaining the parent-child hash dependencies.

## How to reproduce the replay

- Build Ethrex `52d9028d` in release mode with `ethrexdb,rocksdb-io-uring`, 16 codegen units and LTO disabled. Pin the database dependency to each revision. Use the baseline executable for RocksDB. Add `eprintln!("[ROOT_OK] {} {:?}", block_header.number, new_state_root);` in the success branch of `validate_state_root` in both builds. The benchmark instrumentation stays outside the database.
- Restore the parent at 26,539,877 before each run. Use `ethrex --datadir <restored> --network mainnet import-bench <empty.rlp>` on blocks 26,539,878–26,540,005. Pin to logical CPUs 2–4 and 18–20 for six threads or 8–15 and 24–31 for sixteen threads on a Ryzen 9 7950X3D. This was a shared host. The runs used the same benchmark lock, with other background work possible.
- Enable `ETHREX_IRA_TELEMETRY=1` to check for leaked pins. Set `ETHREXDB_CACHE_BYTES` to the budget in the CSV, converted to bytes. Use a pinned v6 base, queue depth 256, four I/O workers, tight streaming, state overlap, checkpoint lag 16, at most 128 pending sealed blocks, the leaf directory, CodeSlab, a 256 MiB flat cache and a previously trained Ribbon filter covering 897 contracts and 71,710,726 slots. Disable automatic training during replay. For RocksDB request a 4 GiB block cache on six threads and 12 GiB on sixteen threads via `ETHREX_ROCKSDB_BLOCK_CACHE_SIZE`. Backend memory layouts and resident sizes differ.
- For warm profiles use buffered I/O and run two untimed passes per arm. For cold profiles request file cache eviction before every run and use direct I/O for EthrexDB state. RocksDB uses buffered I/O with io_uring. Cold describes the start of the replay. Both backends can reuse pages within a run.
- Alternate baseline, candidate, RocksDB and the reverse order. For two-way comparisons alternate the order of the two builds. Check all 128 heights, input hashes and computed roots against the reference sequence, collapsing identical duplicate validations at the same height. Check final prepared-read and snapshot pin counts on EthrexDB. Discard the first 28 blocks for steady timing. Compute per-run percentiles by selecting the nearest index to `p × (n − 1)` in sorted samples. Average the per-run statistics across rounds.
- [Per-run CSV](./merkle-drain.csv) preserves order within each profile and budget. CPU seconds and peak RSS cover the entire process. The SHA-256 digest of the ordered 128 height/root pairs is `4f5a73dd34a0e7cd3574b0718ad7153d8ac1f10aa8768bf1f53aec695deb2f03` using Python's default `json.dumps` on a list of pairs of decimal height strings and lowercase 0x-prefixed roots.

### Reading the CSV

| Series | What it compares |
|---|---|
| `release`, `releasesmall` | Final build (`single`) against `8b5fddc` and RocksDB on all four profiles, plus a 1 GiB cold pair series against `8b5fddc` |
| `finalsmall12`, `finalsix12` | Twelve more cold six-thread pairs at 1 GiB and 4 GiB, respectively |
| `originalprep` | Original bulk preparation with the new warm shortcut and scheduler, `8b5fddc` and RocksDB |
| `coldfinal`, `budgetfinal` | Additional pairs with original bulk preparation at 4 GiB and 1 GiB |
| `ship` | Compact prefix candidate, `8b5fddc` and RocksDB on all four profiles |
| `small` | Two-job candidate and `8b5fddc` at 1 GiB on six threads |
| `reserve`, `tail1g`, `tail16` | Eight extra cold pairs each at 6 threads / 4 GiB, 6 threads / 1 GiB and 16 threads / 4 GiB, respectively |
| `wide`, `single` | Three-job and one-job direct I/O experiments on sixteen threads |
| `confirm16` | Repeat of the candidate against `8b5fddc` on sixteen threads with direct I/O |
| `first`, `repeat`, `compact` | First pass (`prefetch`), its extra cold pairs and its 1 GiB comparison |
| `ondemand` | `prefetch` against `on_demand` on both warm profiles |
| `demand` | `on_demand`, `8b5fddc` and RocksDB on all four profiles |

In `repeat`, the first pass took 0.40 ms longer than the baseline per cold block on six threads and 0.04 ms less on sixteen. The `on_demand` build added demand-driven anchor reads. The two-job `candidate` build uses compact slot prefixes for bulk preparation and includes the direct I/O scheduling change and the new full-snapshot verifier. The `original_prep` build restores the original bulk preparation. Normal commits do not invoke the verifier.

| Ethrex replay executable | SHA-256 |
|---|---|
| Baseline | `5d40e46d2511c8606916151cf36f4cedaee626a5cb61282786ce5fa6055e25a5` |
| Two jobs | `34dfb26e82154518f00ecfe99abb40a4e310bb86f2ce691f65852aec4debf086` |
| Three jobs | `ab4c6b0f28ff7c4bf0c92a5f2d857b879791694fcec562b90949ef8be481ea46` |
| Original preparation | `b4433c64d74be4acd5967c73a6374532fac98917b07f16dfb386eb2f12b6ad54` |
| Final build | `32dfbb6873a091c86e3f681a738f69323b61c54d6e1a6edbe423c8e77a348ecb` |

The comparison measures one historical window with a pre-trained filter and pinned parent. It does not isolate SSTORE gas costs, predict live client rankings or test continuous checkpointing. Rerun across disjoint periods before estimating a production gain.
