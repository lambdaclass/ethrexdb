# L2 Sequencer Mode (`BlockJournal` + Checkpoint Pacing + `Config::recommended_l2`)

EthrexDB's default L1 architecture uses a zero-WAL, 4 KiB Copy-on-Write (CoW) dual-root tree paired with an in-RAM `ReorgRing` and asynchronous background checkpoints (`async_checkpoint = true`). On L1 or L2 follower nodes, losing uncheckpointed overlays in RAM on `SIGKILL` or power loss causes zero data loss because the node simply replays the last few blocks from P2P / L1 DA / cold block storage.

On an **L2 Sequencer** that issues low-latency soft confirmations / preconfirmations (e.g. 200 ms–2 s block times) *before* posting batches to L1, relying solely on in-RAM overlays without persisting sequenced blocks would risk losing or equivocating preconfirmed blocks on crash, while forcing synchronous CoW checkpoints on every block (`checkpoint_lag(0)` + `async_checkpoint(false)`) would pay unnecessary 4 KiB page write amplification on every block.

## Design: Pre-Zeroed 4 KiB-Aligned Recycled WAL Ring + Explicit Checkpoint Pacing

EthrexDB solves this with an **opt-in, crash-safe logical block journal sidecar** (`src/block_journal.rs`, `ethrexdb.dat.journal`) paired with **explicit CoW checkpoint pacing** (`Config::checkpoint_batch_blocks`, `Config::checkpoint_max_dirty_bytes`, `Config::checkpoint_max_interval_ms`):

1. **Zero L1 hot-path impact:**
   - `BlockJournal` lives completely outside `Database`'s read, Merkle, cache, and CoW checkpoint hot paths (`S3FifoPageCache`, `HotRowCache`, `KvPageView`, `merkle_v2`, `ethrexdb.dat`).
   - Standard L1 defaults (`checkpoint_batch_blocks = 1`, `checkpoint_max_dirty_bytes = None`, `checkpoint_max_interval_ms = None`) preserve 100% identical L1 sealing behavior with zero extra syscalls or allocations.
   - Standard L1 read and commit methods (`apply_account_updates_v2`, `apply_account_updates`, `begin_v2_block_session`, `state_view`) do not touch `BlockJournal` at all. `EthrexStateStore::checkpoint_through`, `rollback*`, and `shutdown` perform only one lock-free `ArcSwapOption` load when unattached (and `rollback*` rejects calls with `RollbackBypassesJournal` while a writable journal is attached so rolled-back blocks can never resurrect on crash).
2. **Pre-zeroed 4 KiB-aligned circular WAL ring (~3.5× faster `fdatasync`, O(1) prune, zero sector sharing):**
   - On creation, `ethrexdb.dat.journal` writes two alternating 4 KiB superblocks (`[0..4096)` even `generation`, `[4096..8192)` odd `generation`) followed by a real pre-zeroed circular data ring (`16 MiB` default, never `fallocate`-only unwritten extents) so Linux `ext4` allocates initialized extents once up front.
   - Normal block appends overwrite 4 KiB-aligned sectors in place via positional `pwrite(2)` + `sync_data()`, avoiding `ext4` `jbd2` file-extension metadata commits and cutting NVMe `fdatasync` latency from ~7.7 ms down to ~2.1 ms while eliminating cross-record 4 KiB sector sharing on non-PLP drives.
   - Every record carries monotonic `(epoch, seq)` under a 64-bit keyed Keccak256 header MAC and domain-separated hardware CRC32C payload checksum. Circular wrap-around writes a synced 4 KiB `WRAP` barrier before wrapping to offset `8192` with `epoch + 1`, strictly enforcing a 4 KiB guard page before `head_offset` so live entries can never be overwritten (and growing atomically via `.tmp` + `rename` if unpruned live bytes ever fill the ring).
   - `prune_block_journal()` advances `base` and `head_offset` in **O(1)** time by writing a single alternating 4 KiB superblock slot + `sync_data()` (~2.1 ms, zero payload rewrite, zero `.tmp` / `rename`, zero 2× disk amplification).
3. **Explicit CoW checkpoint pacing (`Config::recommended_l2`):**
   - Because `BlockJournal` guarantees per-block durability immediately on `commit_l2_*`, `Config::recommended_l2` batches CoW sealing via `checkpoint_batch_blocks = 32`, `checkpoint_max_dirty_bytes = Some(64 MiB)`, and `checkpoint_max_interval_ms = Some(30_000)` (with `checkpoint_lag = Some(8)`, `max_pending_sealed = 64`).
   - Even at steady open-loop L2 sequencer cadences (`200 ms–2 s`/block), 32 blocks coalesce into a single CoW flush, amortizing `ethrexdb.dat` page write amplification across the entire batch (~40 blocks uncheckpointed in steady state; bounded to `<= lag + batch - 1 + max_pending_sealed = 103` under maximum backpressure).
4. **Fail-closed identity, lineage, & crash safety:**
   - Dual 4 KiB `EDBJRNL1` superblocks bind `(db_uuid, genesis_hash, generation, ring_capacity, base_block_number, base_block_hash, head_offset, head_epoch, head_seq)` under CRC32C + 64-bit keyed Keccak256 MAC, `0o600` permissions, and `O_NOFOLLOW`.
   - `attach_block_journal` rejects `checkpoint_lag == 0` (`UnsafeCheckpointLag`) and fails closed on lineage mismatches (`BaseAheadOfDurable`, `JournalBehindDatabase`, `ForkMismatch`). Prefer `attach_existing_block_journal` on sequencer restarts.
   - Exclusive `flock` + `fstat == lstat` inode check on writable open, shared `flock` on `open_read_only` (zero disk writes).
   - Every OS I/O error (`EIO`) propagates fail-closed. Single-slot torn superblocks fall back to the intact alternate slot on open; writable reopen repairs the alternate slot, re-dirties active records in place (defeating Linux post-`fsync`-error clean page cache hazards), zeros any torn tail page, and calls `sync_all()`.
   - A 4 KiB-aligned circular lookahead detects any mid-ring bit-rot (including full-sector zeroing) followed by a MAC-authenticated record with `(epoch, seq) > (exp_epoch, exp_seq)` while cleanly ignoring old recycled epochs (`epoch < exp_epoch`) and pruned prefixes (`seq < exp_seq`).
   - Ambiguous `sync_data()` / superblock-sync / post-rename failures taint the writer fail-closed (`JournalError::Tainted`).
   - `prune_block_journal()` prunes strictly through `durable_fallback_head()` (the older of the two double-buffered `RootPage` slots) so local recovery survives single-slot `RootPage` corruption.
   - **Operational notes:**
     - Wait for `commit_l2_*` to return `Ok(receipt)` before serving preconfirmations.
     - Do not bypass `EthrexStateStore`'s `l2_op_lock` fence by calling `store.database().checkpoint_through()` directly or mixing un-journaled L1 commits while a journal is attached.
     - Monitor `BlockJournalStats::payload_bytes` (or set `BlockJournal::set_max_payload_bytes`) and alert if `truncated_tail_bytes > 0` after restart. Keep the data directory `0o700`.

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

// 4. Periodic O(1) superblock pruning (~2 ms, zero payload rewrite):
// l2.prune_block_journal()?;
```
