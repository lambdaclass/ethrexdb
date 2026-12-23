# L2 Sequencer Mode (`BlockJournal` + `Config::recommended_l2`)

EthrexDB's default L1 architecture uses a zero-WAL, 4 KiB Copy-on-Write (CoW) dual-root tree paired with an in-RAM `ReorgRing` and asynchronous background checkpoints (`async_checkpoint = true`). On L1 or L2 follower nodes, losing uncheckpointed overlays in RAM on `SIGKILL` or power loss causes zero data loss because the node simply replays the last few blocks from P2P / L1 DA / cold block storage.

On an **L2 Sequencer** that issues low-latency soft confirmations / preconfirmations (e.g. 200 ms–2 s block times) *before* posting batches to L1, relying solely on in-RAM overlays without persisting sequenced blocks would risk losing or equivocating preconfirmed blocks on crash, while forcing synchronous CoW checkpoints on every block (`checkpoint_lag(0)` + `async_checkpoint(false)`) would pay unnecessary 4 KiB page write amplification on every block.

## Design: Opt-in Logical Command WAL with Zero L1 Impact

EthrexDB solves this with an **opt-in, crash-safe logical block journal sidecar** (`src/block_journal.rs`, `ethrexdb.journal`):

1. **Zero L1 hot-path impact:**
   - `BlockJournal` lives completely outside `Database`'s read, Merkle, cache, and CoW checkpoint hot paths (`S3FifoPageCache`, `HotRowCache`, `KvPageView`, `merkle_v2`, `ethrexdb.dat`).
   - Standard L1 read and commit methods (`apply_account_updates_v2`, `apply_account_updates`, `begin_v2_block_session`, `state_view`) do not touch `BlockJournal` at all—0 extra instructions, 0 extra atomic loads, and 0 extra syscalls on L1 hot paths. `EthrexStateStore::checkpoint_through`, `rollback*`, and `shutdown` perform only one lock-free `ArcSwapOption` load when unattached (and `rollback*` rejects calls with `RollbackBypassesJournal` while a writable journal is attached so rolled-back blocks can never resurrect on crash).
2. **Logical command WAL (~1× write amplification, sub-ms `fdatasync`):**
   - Instead of logging multi-megabyte state diffs, `BlockJournal` persists the compact opaque block payload (e.g. RLP-encoded L2 block or ordered sequencer transactions) bound to `(block_number, block_hash, parent_hash, state_root)` with hardware CRC32C, a 64-bit keyed Keccak256 header MAC, vectored `writev(2)` I/O, and `sync_data()`.
   - `ethrexdb.dat` stays on asynchronous background CoW checkpoints (`Config::recommended_l2`), amortizing page writes across multiple blocks while keeping the post-crash replay window bounded (`checkpoint_lag = 8` + `max_pending_sealed = 16`, ~24 blocks max). Zero-copy `Bytes` commit variants (`commit_l2_block_bytes`, `finish_l2_block_session_bytes`) avoid payload copies under `l2_op_lock`, and `scrub_block_journal()` runs via positional `pread(2)` outside the journal mutex so scrubbing never stalls commits.
   - **Operational notes:**
     - L2 RPC / preconfirmation responders MUST wait for `commit_l2_*` to return `Ok(receipt)` before serving or acknowledging preconfirmations (the overlay becomes visible to `At::Head` briefly before `fdatasync` completes).
     - The checkpoint fence is per `EthrexStateStore` facade (and its clones): do not bypass it by calling `store.database().checkpoint_through()` directly, creating a second `EthrexStateStore::new(db)` on the same `Arc<Database>`, or mixing un-journaled L1 commits while a journal is attached.
     - Monitor `BlockJournalStats::payload_bytes` (or set an explicit RAM cap via `BlockJournal::set_max_payload_bytes`) and call `prune_block_journal()` periodically (and run `scrub_block_journal()` off-peak). On restart, `attach_*` streams and compacts durable entries `<= durable_fallback_head()` without retaining their payloads in RAM, preventing restart OOM loops. Note that `prune_block_journal()` holds `l2_op_lock` across its atomic rewrite and `sync_all` (stalling concurrent commits while compacting), and both pruning and writable reopen require free disk space at least equal to the live journal size.
     - Storage hardware assumption: records are packed sequentially without 4 KiB sector padding (~1× write amplification); production sequencers requiring strict power-loss durability should run on storage with power-loss protection (PLP) or atomic sector writes.
     - Alert operators if `truncated_tail_bytes > 0` after restart (bit-rot in the very last record at EOF is indistinguishable from a torn append tail).
     - Keep the data directory `0o700` so local unprivileged users cannot read `db_uuid` from `ethrexdb.dat`.
     - Using `append_block_nosync` across multiple blocks may fail closed with `CorruptRecord` if a crash flushes records out of order.
3. **Fail-closed identity, lineage, & crash safety:**
   - The 112-byte `EDBJRNL1` header binds the journal to `(db_uuid, genesis_hash, base_block_number, base_block_hash)` with CRC32C, `0o600` permissions, and `O_NOFOLLOW`.
   - `attach_block_journal` rejects `checkpoint_lag == 0` (`UnsafeCheckpointLag`) so in-flight commits can never be sealed before journaling, and fails closed on lineage mismatches (`BaseAheadOfDurable`, `JournalBehindDatabase`, `ForkMismatch`). On restarts where a journal must already exist, prefer `attach_existing_block_journal` so a missing or 0-byte journal fails closed.
   - Exclusive `flock` + `fstat == lstat` inode check on writable open, shared `flock` on `open_read_only` (zero disk writes).
   - Every OS I/O error (`EIO`) during recovery propagates fail-closed without truncating. Torn EOF tails (bounded by one maximum record `128 B + 64 MiB`) are discarded on writable reopen via an unconditional atomic `.tmp` + `sync_all` + `rename` + `sync_parent_dir` rewrite (defeating Linux post-`fsync`-error clean page cache hazards), while mid-file bit-rot followed by any keyed-MAC-authenticated header or any MAC-valid malformed header fails closed (`JournalError::CorruptRecord`).
   - Ambiguous `sync_data()` or post-rename failures taint the journal writer fail-closed (`JournalError::Tainted`), matching `DbError::WriterTainted`.
   - `commit_l2_*` and `rollback_l2*` pre-validate journal continuity, parent `state_root` lineage, and rollback targets *before* mutating `Database`, and synced `Rollback` records ensure rolled-back blocks never resurrect on crash.
   - `prune_block_journal()` verifies strict lineage and atomically compacts entries `<= durable_fallback_head()` (the older of the two double-buffered `RootPage` slots) via `O_CREAT|O_EXCL|O_NOFOLLOW` `<path>.tmp` + exclusive `flock` before `rename` + `sync_all` + parent-directory `fsync`, preserving local recovery even if the newest 4 KiB `RootPage` slot suffers single-page corruption. Call `prune_block_journal_to_durable_head()` only if you explicitly wish to prune through the newest `durable_head()`.

## Usage Pattern

```rust
use std::path::Path;
use std::sync::Arc;
use ethrexdb::{
    Config, Database, EthrexStateStore, PosixFileStore, default_journal_path,
};

let db_path = Path::new("/data/l2/ethrexdb.dat");
let cfg = Config::recommended_l2(4 * 1024 * 1024 * 1024);

// 1. Open database and attach the L2 logical block journal sidecar.
//    Use `attach_block_journal` on first-time initialization, and `attach_existing_block_journal`
//    on restarts so a missing or 0-byte journal fails closed.
let store = Arc::new(PosixFileStore::open(db_path)?);
let db = Arc::new(Database::open(store, cfg)?);
let l2 = EthrexStateStore::new(db);
l2.attach_existing_block_journal(&default_journal_path(db_path))?;

// 2. Startup recovery: replay any preconfirmed blocks newer than `durable_head()`.
for entry in l2.pending_journal_blocks()? {
    // Deterministically re-execute `entry.payload` in the L2 EVM and apply updates:
    // let receipt = l2.apply_account_updates_v2(parent, entry.block.number, entry.block.hash, &updates)?;
    // assert_eq!(receipt.visible.block.state_root, entry.block.state_root);
}

// 3. Steady-state L2 block production (preconfirmation safe once `commit_l2_*` returns `Ok`):
// let receipt = l2.commit_l2_account_updates(parent, num, bhash, &updates, &raw_block_bytes)?;
// (or `l2.finish_l2_block_session(session, flat_update, &raw_block_bytes)?` for streaming Merkle)

// 4. Periodic pruning (e.g. between blocks or after L1 batch submission; holds `l2_op_lock` across fsync):
// l2.prune_block_journal()?;
```
