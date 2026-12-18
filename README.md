# EthrexDB

[![Verification and CI](https://github.com/lambdaclass/ethrexdb/actions/workflows/formal-verify.yml/badge.svg)](https://github.com/lambdaclass/ethrexdb/actions/workflows/formal-verify.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-MIT)
[![Rust 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)

EthrexDB is a Rust database for [Ethrex](https://github.com/lambdaclass/ethrex). It serves Ethereum accounts, contract storage and bytecode during execution and computes the state root that every node must agree on.

On a Mainnet snapshot with 435.64 million accounts and 1.703 billion storage slots, EthrexDB cut the disk space used for live state by **68.5%**, from **470.11 GiB** with Ethrex's RocksDB backend to **148.29 GiB**. In a replay of 128 blocks, **every state root and block hash matched**. The biggest latency gains came on the slowest blocks.

[Mainnet results](#mainnet-results) · [Engine Benchmarks](https://lambdaclass.github.io/ethrexdb/) · [Try it locally](#try-it-locally) · [Architecture](./ARCHITECTURE.md) · [Verification](./soundness/verification.md) · [Roadmap](./ROADMAP.md)

## Why build a database for Ethereum?

Imagine a contract with a million storage slots. A block changes three of them. The node needs to read those values, apply the writes and compute a new root covering the entire state. Here's how EthrexDB keeps that work small.

- **Fit more slots on a page.** When a 4 KiB page holds 40 slots from one contract, storing the 32-byte account hash once saves 1,248 bytes of repeated hashes. The [page format](./src/page.rs) can also share slot prefixes and omit common defaults.
- **Skip disk reads.** An optional [storage filter](./src/storage_filter.rs) can tell the node that a slot is empty without reading a page. For other reads, a [leaf directory](./src/leaf_dir.rs) can point straight to the page containing the value. If that page cannot prove the answer, the reader walks the tree.
- **Reuse unchanged hashes.** EthrexDB stores summaries of Ethereum's Merkle Patricia trie. It can recompute the paths affected by those three writes and reuse unchanged branches. Workers can start hashing during execution and [check their work against the final writes](./docs/merkle-skew.md).

### How it compares

| Database | What it stores | What the Ethereum client handles |
| --- | --- | --- |
| [RocksDB](https://rocksdb.org/) | Arbitrary keys and values in a log-structured engine | The client chooses how to lay out accounts, slots and trie nodes and computes the state root. |
| [libmdbx](https://github.com/erthink/libmdbx) | Ordered key-value tables in a memory-mapped B+ tree | The client defines the Ethereum schema and how to update the trie. |
| EthrexDB | Ethereum accounts, slots and trie summaries in copy-on-write trees, plus bytecode in a separate file | The client executes transactions and submits block changes. EthrexDB computes the root and serves state proofs. |

EthrexDB handles live state and recent reorganizations. In [Ethrex's hybrid backend](./ROADMAP.md), RocksDB still holds block history, receipts and canonical chain metadata. See the standalone [comparison benchmark suite](./benchmarks/README.md) and the [GitHub Pages benchmark report](https://lambdaclass.github.io/ethrexdb/) (source in [`docs/benchmarks/`](./docs/benchmarks/)) for reproducible single-machine comparisons across EthrexDB v6, RocksDB, MDBX (`signet-libmdbx`, a fork of `reth-libmdbx`), and `redb`, keeping authenticated Ethereum MPT state separate from raw unauthenticated KV.

## Mainnet results

On a [128-block Mainnet replay](./docs/merkle-drain.md), warm block time fell **6.1% on six threads** and **6.8% on sixteen** against EthrexDB `8b5fddc`. After four warm samples, the database can let workers fetch trie summaries as they need them. This cut the time spent waiting for Merkle work after execution by 19.2% and 25.6%, respectively.

| Warm profile | Previous EthrexDB | Current EthrexDB | RocksDB |
|---|---:|---:|---:|
| 6 threads | 21.89 ms | 20.55 ms | 27.72 ms |
| 16 threads | 13.11 ms | 12.21 ms | 12.49 ms |

These are mean milliseconds per block across four paired rounds on a shared machine. EthrexDB had a 4 GiB cache budget. RocksDB had a 4 GiB block cache on six threads and 12 GiB on sixteen. Cold six-thread results at 4 GiB were effectively flat on average, with p99 up 0.48 ms across 16 pairs. The [run data](./docs/merkle-drain.csv) includes cold starts, p99 and process memory.

An [earlier comparison](./docs/rocksdb-replay.md) found that cache size changes the winner. With a 4 GiB RocksDB block cache, EthrexDB used 25–41% less time per block. With a 12 GiB RocksDB block cache and 11.75 GiB configured for EthrexDB, EthrexDB was 7–13% faster cold and 9–12% slower warm. Warm Merkle work after execution took about 1.9 ms longer on EthrexDB in that comparison. The [per-run results](./docs/rocksdb-replay.csv) include memory, CPU and latency.

### Earlier comparison

The [Milestone 58 replay](./docs/logs/EXPERIMENT_LOG.md#2026-12-13--ethrexdb-milestone-58-zero-format-change-99-clean-sweep-over-12-gib-rocksdb-a44c747c) ran Ethrex `a44c747c` on the same NVMe host in forward and reverse backend order. It covered Mainnet blocks **26,539,878–26,540,005**. This run used EthrexDB format v6 with the leaf directory enabled and predates releases 0.4.0 and 0.5.0.

| Profile | Block time | RocksDB | EthrexDB | Reduction |
| --- | --- | ---: | ---: | ---: |
| 6 cores, cold | Mean after warmup | 35.53 ms | 34.86 ms | 1.9% |
| | Mean, all 128 | 66.46 ms | 53.77 ms | 19.1% |
| | p99, all 128 | 507.85 ms | 136.97 ms | 73.0% |
| 16 cores, warm | Mean after warmup | 13.79 ms | 13.41 ms | 2.8% |
| | Mean, all 128 | 34.20 ms | 28.83 ms | 15.7% |
| | p99, all 128 | 272.40 ms | 42.18 ms | 84.5% |

After warmup, the average saving was less than a millisecond per block. Including startup, the slowest blocks took much less time. A few blocks determine the 99th percentile (p99) in a sample this size, so expect that number to vary.

RocksDB used a 12 GiB cache in both profiles. EthrexDB used a 1 GiB cache with direct I/O on six cores and a 4 GiB cache with buffered I/O on sixteen cores. Peak process memory (RSS) fell from **10.27 to 6.42 GiB** on six cores and from **10.33 to 9.10 GiB** on sixteen.

The 148.29 GiB data file excludes the 401 MiB leaf directory, optional storage filter and separate bytecode files. Allow additional space for those files and history when sizing a node.

### What changed in 0.5.0?

[Version 0.5.0](./CHANGELOG.md) reuses more of a contract's storage tree after a late write and splits large branches across workers. Neither optimization requires a block access list.

In a separate four-round comparison of **0.4.0 and 0.5.0**, the Ethrex team reported that warm six-core block time after warmup fell from **19.25 to 18.95 ms**. Time spent finishing Merkle work after execution fell from **4.75 to 4.52 ms**. Cold six-core and warm sixteen-core averages were essentially unchanged. All 4,096 block executions across 32 runs matched the expected roots. The team observed branch reuse on 127 of the 128 distinct blocks. None triggered the deeper parallel split. The [local benchmark](./docs/merkle-skew.md) deliberately exercises both paths.

## Try it locally

With a Rust toolchain supporting edition 2024 on Unix, run these examples from the repository root. Both build their own in-memory data and need no Ethereum node or snapshot.

```sh
# Compare direct reads with preparing a shared set of accounts and slots.
cargo run --release --locked --example prepared_reads

# Compare evenly distributed writes, concentrated writes and late changes.
cargo run --release --locked --example merkle_skew
```

For integration, start with the [prepared reads guide](./docs/prepared-reads.md). Preparing a single warm read pass can cost more than it saves. The example includes preparation time so you can see when reuse pays off. The [Mainnet replay protocol](./docs/prepared-reads.md#mainnet-replay-protocol) covers end-to-end measurements.

See [live reads and filter rebuilds](./docs/live-reads.md) for POSIX batch results, cancellable background filter construction and Mainnet replay diagnostics. The [paired slot benchmarks](./docs/live-reads.md#benchmark-slot-reads-and-writes) separate original reads from Merkle updates and show both cold gains and warm regressions. The [Mithril experiment](./docs/mithril.md) measures when predicting the next storage read helps and what wrong guesses cost.

### Command-line tools

Build the tools with `cargo build --release --locked --bins`. The binaries appear in `target/release/`. Disk access supports POSIX positional reads and writes, plus `io_uring` on Linux.

| Tool | Purpose |
| --- | --- |
| [ethrexdb-bench](./src/bin/ethrexdb-bench.rs) | Measure disk I/O and block commits. |
| [ethrexdb-verify](./src/bin/ethrexdb-verify.rs) | Check page integrity, allocation and state roots offline. |
| [ethrexdb-snapshot](./src/bin/ethrexdb-snapshot.rs) | Copy a consistent durable snapshot to a new file. |
| [ethrexdb-migrate](./src/bin/ethrexdb-migrate.rs) | Convert between database formats. |
| [ethrexdb-lidx](./src/bin/ethrexdb-lidx.rs) | Build or verify a leaf directory (`.lidx`). |
| [ethrexdb-filter](./src/bin/ethrexdb-filter.rs) | Build or verify a storage filter (`.sflt`). |
| [ethrexdb-sim](./src/bin/ethrexdb-sim.rs) | Replay deterministic workloads with storage faults and crashes. |

## Correctness and recovery

A new block can be visible to readers before it is durable. Readers pin a snapshot while EthrexDB writes changed pages to new locations. At checkpoint time it syncs those pages, writes the next checksummed root record to one of two alternating slots, then syncs again. The previous durable root remains available if the write is interrupted. Long-lived snapshots delay page reuse, so release them promptly.

The [verification suite](./soundness/verification.md) checks Merkle results against an independent trie, reopens interrupted checkpoints and compares concurrent reads with valid commit and rollback histories. [TLA+ models](./specs/) and [Lean proofs](./soundness/proofs/) cover specific properties under documented assumptions. See the [soundness guide](./soundness/README.md) for prerequisites and CI checks.

```sh
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo run --release --locked --bin ethrexdb-sim -- \
  --format all --seeds 40 --steps 80 --async-ckpt --quiet
```

## Further reading

- [Architecture](./ARCHITECTURE.md) covers the file format, cache, snapshots and checkpoints.
- [L2 sequencer mode](./docs/l2-mode.md) covers the opt-in zero-L1-overhead logical `BlockJournal` WAL and `Config::recommended_l2`.
- [Private state branches](./docs/state-branches.md) describes how to try candidate blocks without publishing them.
- [Experiment log](./docs/logs/EXPERIMENT_LOG.md) records benchmark results and changes that were reverted.
- [Performance roadmap](./ROADMAP.md#performance-priorities-for-full-nodes) lists open experiments and research papers.
- [Changelog](./CHANGELOG.md) tracks releases and API changes.

## License

Choose either the [MIT License](./LICENSE-MIT) or the [Apache License, Version 2.0](./LICENSE-APACHE).
