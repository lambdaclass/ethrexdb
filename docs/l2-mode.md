# L2 Sequencer Mode (`BlockJournal` + `Config::recommended_l2`)

EthrexDB's default L1 architecture uses a zero-WAL, 4 KiB Copy-on-Write (CoW) dual-root tree paired with an in-RAM `ReorgRing` and asynchronous background checkpoints (`async_checkpoint = true`). On L1 or L2 follower nodes, losing uncheckpointed overlays in RAM on `SIGKILL` or power loss causes zero data loss because the node simply replays the last few blocks from P2P / L1 DA / cold block storage.

On an **L2 Sequencer** that issues low-latency soft confirmations / preconfirmations (e.g. 200 ms–2 s block times) *before* posting batches to L1, relying solely on in-RAM overlays without persisting sequenced blocks would risk losing or equivocating preconfirmed blocks on crash, while forcing synchronous CoW checkpoints on every block (`checkpoint_lag(0)` + `async_checkpoint(false)`) would pay unnecessary 4 KiB page write amplification on every block.

## Design: Opt-in Logical Command WAL with Zero L1 Impact

EthrexDB solves this with an **opt-in, crash-safe logical block journal sidecar** (`src/block_journal.rs`, `ethrexdb.journal`):

1. **Zero L1 performance impact:**
   - `BlockJournal` lives completely outside `Database`'s read, Merkle, cache, and CoW checkpoint hot paths (`S3FifoPageCache`, `HotRowCache`, `KvPageView`, `merkle_v2`, `ethrexdb.dat`).
   - Standard L1 methods (`apply_account_updates_v2`, `apply_account_updates`, `begin_v2_block_session`, `state_view`, `rollback`, `checkpoint_through`) do not touch `BlockJournal` at all—0 extra instructions, 0 extra atomic loads, and 0 extra syscalls on L1.
2. **Logical command WAL (~1× write amplification, sub-ms `fdatasync`):**
   - Instead of logging multi-megabyte state diffs, `BlockJournal` persists the compact opaque block payload (e.g. RLP-encoded L2 block or ordered sequencer transactions) bound to `(block_number, block_hash, parent_hash, state_root)` with hardware CRC32C and `sync_data()`.
   - `ethrexdb.dat` stays on asynchronous background CoW checkpoints (`Config::recommended_l2`), amortizing page writes across multiple blocks while keeping the post-crash replay window small (`checkpoint_lag = 8`, `ring_capacity = 32`).
3. **Fail-closed identity & crash safety:**
   - The 80-byte `EDBJRNL1` header binds the journal to `(db_uuid, genesis_hash)` with CRC32C—attaching a journal from another DB/chain fails closed (`JournalError::IdentityMismatch`).
   - Exclusive `flock` on writable open, shared `flock` on `open_read_only` (zero disk writes).
   - Torn EOF tails from mid-append `SIGKILL` / power loss are cleanly truncated on writable reopen, while mid-file bit-rot followed by valid CRC-checked records fails closed (`JournalError::CorruptRecord`) instead of silently dropping synced blocks.
   - Ambiguous `sync_data()` or post-rename failures taint the journal writer fail-closed (`JournalError::Tainted`), matching `DbError::WriterTainted`.
   - `commit_l2_*` and `rollback_l2*` pre-validate journal continuity and rollback targets *before* mutating `Database`, and synced `Rollback` records ensure rolled-back blocks never resurrect on crash.
   - `prune_block_journal()` atomically compacts entries `<= durable_head()` via `<path>.tmp` + exclusive `flock` before `rename` + `sync_all` + parent-directory `fsync`.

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
l2.attach_block_journal(&default_journal_path(db_path))?;

// 2. Startup recovery: replay any preconfirmed blocks newer than `durable_head()`.
for entry in l2.pending_journal_blocks()? {
    // Deterministically re-execute `entry.payload` in the L2 EVM and apply updates:
    // let receipt = l2.apply_account_updates_v2(parent, entry.block.number, entry.block.hash, &updates)?;
    // assert_eq!(receipt.block.state_root, entry.block.state_root);
}

// 3. Steady-state L2 block production (preconfirmation safe once `commit_l2_*` returns `Ok`):
// let receipt = l2.commit_l2_account_updates(parent, num, bhash, &updates, &raw_block_bytes)?;
// (or `l2.finish_l2_block_session(session, flat_update, &raw_block_bytes)?` for streaming Merkle)

// 4. Periodic off-critical-path pruning (e.g. after background checkpoints or L1 batch posting):
// l2.prune_block_journal()?;
```
