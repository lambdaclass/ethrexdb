# `ethrexdb`

An Ethereum-native, **4 KiB copy-on-write (CoW) + Linux `io_uring` `O_DIRECT`** live-state database written in Rust for [`ethrex`](https://github.com/lambdaclass/ethrex).

## Design Philosophy (The Smart Shortcut)
Rather than replacing an entire general-purpose archival database, `ethrexdb` exclusively owns **live Ethereum state**:
- **Accounts:** packed 32-byte `keccak256(address)` keys + slim account encoding (omitting empty storage root & empty code hash).
- **Storage Slots:** packed 64-byte `keccak256(address) || keccak256(slot)` keys + wipe-safe storage generations (`SELFDESTRUCT` / recreate safe).
- **Path-Addressed Merkle Trie:** co-located inside 4 KiB CoW pages with flat state to minimize read amplification and eliminate LSM compaction storms.

Cold/archival data (`HEADERS`, `BODIES`, `RECEIPTS`, `CODE`) remains cleanly on RocksDB.

## Key Properties
- **4 KiB CoW Pages + Double-Buffered Atomic Root Flip:** CRC32C-checksummed alternating root pages (`Page 0` / `Page 1`) with strict `fdatasync` ordering — zero WAL required.
- **True Cross-Page Batched `io_uring` `O_DIRECT`:** Single-syscall batched `MultiGet` across distinct 4 KiB pages (with portable POSIX fallback and a deterministic fault-injecting crash simulator).
- **Fixed-Budget Userspace Page Cache:** Immune to Linux OS page-cache thrash and background compaction eviction on 32 GiB `SIGMA` nodes.
- **`O(1)` In-RAM Reorg Ring + Lock-Free MVCC Snapshots:** Instant rollback across recent blocks and zero-blocking concurrent readers.

## Documents
- [`ROADMAP.md`](./ROADMAP.md) — Phased delivery plan (Phase 1 v0.1 MVP → Phase 2 Shadow Node Hardening → Phase 3 Mainnet Default & Gigagas), LOC budget, and performance targets.
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Full binary page format, CoW tree/split algorithms, crash-safety proof sketch, and crate design *(landing next from architecture review)*.

## Status
- **Phase 1 (v0.1 MVP):** Actively implementing core 4 KiB CoW engine, deterministic power-loss crash fuzzer, differential model tests, and `MultiGet-64` / `BlockCommit` benchmarks.
