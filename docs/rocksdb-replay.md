# EthrexDB and RocksDB on the same Mainnet blocks

**Cache size changed the warm result.** With a 4 GiB RocksDB block cache, EthrexDB won all 16 paired comparisons. With a 12 GiB RocksDB block cache, EthrexDB won all 16 cold pairs and RocksDB won all 16 warm pairs, across two EthrexDB budgets. These are Ethrex backend comparisons on one 128-block window.

## Block time after warmup

Each row averages four pairs. Times are milliseconds per block. Negative changes favor EthrexDB. The two cache columns show configured database limits in MiB. See [per-run data](./rocksdb-replay.csv) for CPU, peak process memory, execution, drain, store and tail latency.

| Series | Profile | RocksDB MiB | EthrexDB MiB | RocksDB ms | EthrexDB ms | Change |
|---|---|---:|---:|---:|---:|---:|
| async | Warm 6 | 4096 | 3840 | 27.963 | 20.846 | −25.5% |
| async | Warm 16 | 4096 | 3840 | 22.417 | 13.197 | −41.1% |
| async | Cold 6 | 4096 | 3840 | 44.549 | 31.614 | −29.0% |
| async | Cold 16 | 4096 | 3840 | 32.248 | 22.457 | −30.4% |
| large | Warm 6 | 12288 | 3840 | 19.663 | 20.688 | +5.2% |
| large | Warm 16 | 12288 | 3840 | 12.389 | 13.284 | +7.2% |
| large | Cold 6 | 12288 | 3840 | 37.110 | 32.002 | −13.8% |
| large | Cold 16 | 12288 | 3840 | 24.758 | 22.521 | −9.0% |
| matched | Warm 6 | 12288 | 12032 | 19.595 | 21.889 | +11.7% |
| matched | Warm 16 | 12288 | 12032 | 12.409 | 13.493 | +8.7% |
| matched | Cold 6 | 12288 | 12032 | 37.564 | 32.714 | −12.9% |
| matched | Cold 16 | 12288 | 12032 | 23.942 | 22.203 | −7.3% |

## Where the warm time goes

In the matched series, 6-thread Merkle drain averaged **6.052 ms on EthrexDB and 4.104 ms on RocksDB**. With 16 threads it was **3.989 vs 2.090 ms**. The corresponding cold results were 8.235 vs 9.488 ms and 5.663 vs 4.755 ms. A backend can win overall even with slower drain. Execution and setup also differ. These measurements do not isolate SSTORE or assign time to any individual opcode.

One separate 6-thread diagnostic replay averaged 2.80 ms of storage hashing including 0.89 ms of storage prefetch, 1.43 ms of anchor preparation and reads, 0.65 ms of co-located work, 0.48 ms of worker coordination and 0.43 ms of state hashing. These timers can overlap. Prioritize storage hashing and anchor reads. A shorter wait alone cannot close the gap to the 1.5 ms drain target.

## Worker deadlines

The narrow pool normally allows up to 450 µs with promoted jobs and 250 µs otherwise. On 10 of the final 100 blocks, the submitted count of account edits, storage edits and wipes was at most 512. All ten used less than 15 million gas. Their mean remaining reply wait was 431 µs in the diagnostic run.

We tested a 100 µs cap on those small updates in six paired rounds (`short`). Eligible warm drain fell from 1.972 to 1.655 ms. Across all steady blocks, cold mean rose from 31.113 to 31.383 ms and cold p99 from 63.46 to 67.59 ms. Extending eligibility to 1,024 items (`short1024`, four pairs, 36 eligible blocks) changed cold mean by just −0.025 ms and raised cold p95 by 1.16 ms.

The six-round repeat (`confirm`) alternated forward and reverse order with the 512-item cutoff. Each column shows mean block time over all steady blocks.

| Profile | Default | 200 µs cap | 100 µs cap |
|---|---:|---:|---:|
| Warm 6 | 20.149 | 20.200 | 20.277 |
| Cold 6 | 30.766 | 30.902 | 31.113 |

Eligible warm drain increased from 1.773 to 1.860 ms with the 100 µs cap on repeat. We kept the default and removed the trial caps. The CSV uses `edb` for the normal deadline and `cap100` and `cap200` for trial arms.

## Replay procedure and limits

1. Use the same Ethrex executable with `ethrexdb,rocksdb-io-uring` enabled for both backends. We used the PR #7964 checkout at `8851ecb7` with EthrexDB `109dca4` and local diagnostic and deadline changes. Caps were disabled for backend comparisons. This predates the subsequent v6 in-place compaction change. Both backends reported active io_uring.
2. Restore the parent at 26,539,877 for each run. Replay Mainnet blocks 26,539,878 through 26,540,005 with `import-bench` and an empty RLP input. On a Ryzen 9 7950X3D with SMT, pin `mask6t` to CPUs 2–4 and 18–20 and `ccd16` to 8–15 and 24–31. Labels count logical CPUs.
3. Set the RocksDB block cache using `ETHREX_ROCKSDB_BLOCK_CACHE_SIZE` in bytes. Set the hybrid budget with `ETHREXDB_CACHE_BYTES`. The CSV uses the requested RocksDB setting and checks the hybrid setting against startup logs. Both use a 2 GiB bytecode cache. RocksDB has a separate 4 GiB flat cache. Hybrid uses a 256 MiB flat cache, 64 MiB RocksDB history cache, CodeSlab, a 401 MiB leaf directory and a pinned v6 base. Train the 64 MiB hot filter separately on the first 28 blocks and load it before timing. It covered 879 contracts and 71,768,112 slots.
4. For warm runs, precondition twice per arm and use buffered I/O. For cold runs, request per-file page eviction before each replay. Use direct I/O for the EthrexDB state file and buffered I/O for RocksDB. Cold refers to the start of replay. Later blocks can benefit from earlier ones. Backend configuration, warmup and actual resident memory differ. In the matched series, mean peak RSS ranged from 4,200 to 4,370 MiB on hybrid and 10,126 to 10,296 MiB on RocksDB. Increasing a configured limit need not raise RSS over a short replay.
5. Alternate AB and BA. Discard the first 28 blocks of each timed run. Average the remaining 100 block times and compute percentiles per run before averaging across rounds. CSV order preserves the run sequence within each series. CPU seconds and peak RSS cover the process. All 172 timed runs, including the deadline experiments, logged the same ordered 128 heights and block hashes. That checks the input chain. Independent post-state comparison requires a separate root oracle.

These are short historical replays with a pre-trained filter and pinned state. Repeat with a disjoint filter training window and live checkpointing before extrapolating to production.
