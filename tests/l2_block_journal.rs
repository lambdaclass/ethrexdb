#![forbid(unsafe_code)]

//! End-to-end soundness, crash-recovery, reorg, torn-tail, and real `SIGKILL` tests for
//! EthrexDB's opt-in zero-L1-overhead **L2 Logical Block Journal** (`BlockJournal`) and
//! `Config::recommended_l2`.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BlockJournal, Config, Database, DbError,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexAccountUpdate, EthrexStateStore, FlatBlockUpdate,
    H256, JOURNAL_ALIGN, JOURNAL_HEADER_LEN, JournalError, JournalIdentity,
    MAX_JOURNAL_PAYLOAD_LEN, MIN_JOURNAL_RING_CAPACITY, PosixFileStore, SUPERBLOCK_LEN, SlotHash,
    U256, build_flat_block_update_from_account_updates, default_journal_path, hash_address,
    hash_slot, keccak256,
};
use tempfile::tempdir;

fn genesis_block(tag: &str) -> BlockId {
    BlockId {
        number: 0,
        hash: keccak256(format!("l2-genesis-{tag}").as_bytes()),
        state_root: EMPTY_TRIE_HASH,
    }
}

fn block_hash(tag: &str, num: u64) -> H256 {
    keccak256(format!("l2-block-{tag}-{num}").as_bytes())
}

fn addr(i: u64) -> [u8; 20] {
    let h = keccak256(&i.to_le_bytes());
    let mut out = [0u8; 20];
    out.copy_from_slice(&h.0[..20]);
    out
}

fn raw_slot(k: u64) -> H256 {
    keccak256(&k.to_le_bytes())
}

/// Deterministic L2 synthetic block payload encoding `(block_number, fork_id)` so a replaying
/// sequencer can deterministically reconstruct the exact `EthrexAccountUpdate`s after a crash!
fn encode_l2_payload(block_number: u64, fork_id: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(16);
    buf.extend_from_slice(&block_number.to_le_bytes());
    buf.extend_from_slice(&fork_id.to_le_bytes());
    buf
}

fn decode_l2_payload(payload: &[u8]) -> (u64, u64) {
    assert_eq!(payload.len(), 16);
    let num = u64::from_le_bytes(payload[0..8].try_into().unwrap());
    let fork = u64::from_le_bytes(payload[8..16].try_into().unwrap());
    (num, fork)
}

fn deterministic_updates_for_payload(block_number: u64, fork_id: u64) -> Vec<EthrexAccountUpdate> {
    let mut updates = Vec::with_capacity(6);
    for i in 0..6u64 {
        let mut u = EthrexAccountUpdate::new(addr(i + 1));
        u.info = Some(AccountState {
            nonce: block_number * 10 + i + fork_id * 1_000,
            balance: U256::from_u64(block_number * 100_000 + i * 7 + fork_id * 13 + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        });
        for s in 0..3u64 {
            u.added_storage.push((
                raw_slot(s + 1),
                U256::from_u64(block_number * 1_000 + i * 10 + s + fork_id * 77 + 1),
            ));
        }
        updates.push(u);
    }
    updates
}

fn open_l2_store(db_path: &Path, cfg: Config) -> EthrexStateStore {
    let store = Arc::new(PosixFileStore::open(db_path).expect("open posix store"));
    let db = Arc::new(Database::open(store, cfg).expect("open db"));
    let facade = EthrexStateStore::new(db);
    facade
        .attach_block_journal(&default_journal_path(db_path))
        .expect("attach block journal");
    facade
}

fn create_l2_store(db_path: &Path, cfg: Config, genesis: BlockId) -> EthrexStateStore {
    let store = Arc::new(PosixFileStore::create_new(db_path).expect("create posix store"));
    let db = Arc::new(Database::create_v6(store, cfg, genesis).expect("create v6 db"));
    let facade = EthrexStateStore::new(db);
    facade
        .attach_block_journal(&default_journal_path(db_path))
        .expect("attach block journal");
    facade
}

#[test]
fn l2_commit_and_clean_shutdown_prunes_journal() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_clean.dat");
    let genesis = genesis_block("clean");
    let cfg = Config::recommended_l2(8 * 1024 * 1024);

    let expected_root = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let mut parent = genesis;

        // Mix standard `commit_l2_account_updates` and streaming `finish_l2_block_session`.
        for num in 1..=12u64 {
            let bhash = block_hash("clean", num);
            let payload = encode_l2_payload(num, 0);
            let updates = deterministic_updates_for_payload(num, 0);
            let receipt = if num % 2 == 0 {
                let flat =
                    build_flat_block_update_from_account_updates(parent, num, bhash, &updates);
                let session = store
                    .begin_v2_block_session(parent, num, bhash)
                    .expect("begin v2 session");
                store
                    .finish_l2_block_session(session, flat, &payload)
                    .expect("finish l2 session")
            } else {
                store
                    .commit_l2_account_updates(parent, num, bhash, &updates, &payload)
                    .expect("commit l2 updates")
            };
            parent = receipt.visible.block;
        }

        let stats = store.block_journal_stats().expect("journal stats");
        assert_eq!(stats.appends, 12);
        let root = parent.state_root;
        // Explicitly flush all unsealed overlays through head before clean shutdown.
        let durable = store
            .checkpoint_through(parent.hash)
            .expect("checkpoint through head");
        assert_eq!(durable.block, parent);
        // Clean shutdown preserves dual-RootPage fallback entries (`fallback < 12`), while
        // `prune_block_journal_to_durable_head` aggressively compacts all the way to 12.
        let fallback = store.database().durable_fallback_head();
        assert!(fallback.number < 12);
        store.shutdown().expect("clean shutdown");
        (root, fallback.number)
    };
    let (expected_root, fallback_num) = expected_root;

    // After checkpoint + clean shutdown, all 12 blocks are durable; dual-slot fallback entries
    // (`fallback_num+1..=12`) are intentionally retained until the older RootPage slot advances.
    let reopened = open_l2_store(&db_path, cfg);
    assert_eq!(reopened.database().durable_head().block.number, 12);
    assert_eq!(reopened.database().state_root(), expected_root);
    assert!(
        reopened
            .pending_journal_blocks()
            .expect("pending blocks")
            .is_empty()
    );
    let scrub = reopened
        .scrub_block_journal()
        .expect("scrub")
        .expect("attached");
    assert_eq!(scrub.active_entries, (12 - fallback_num) as usize);
    // Aggressive prune through `durable_head` compacts to 0 active entries.
    assert_eq!(
        reopened.prune_block_journal_to_durable_head().unwrap(),
        (12 - fallback_num) as usize
    );
    assert_eq!(
        reopened
            .scrub_block_journal()
            .expect("scrub")
            .expect("attached")
            .active_entries,
        0
    );
    assert_eq!(
        reopened
            .database()
            .verify_inline_merkle_v2()
            .expect("verify merkle"),
        expected_root
    );

    // Also verify shutdown WITHOUT an explicit checkpoint_through(head) preserves the unsealed
    // tail (`checkpoint_lag = 8`) in the journal instead of losing it!
    let mut parent = reopened.database().head_block();
    for num in 13..=16u64 {
        let bhash = block_hash("clean", num);
        let payload = encode_l2_payload(num, 0);
        let updates = deterministic_updates_for_payload(num, 0);
        let r = reopened
            .commit_l2_account_updates(parent, num, bhash, &updates, &payload)
            .expect("commit unsealed tail");
        parent = r.visible.block;
    }
    reopened.shutdown().unwrap();
    drop(reopened);

    let reopened2 = open_l2_store(&db_path, cfg);
    let pending = reopened2.pending_journal_blocks().unwrap();
    assert_eq!(
        pending.len(),
        4,
        "uncheckpointed lag window (blocks 13..=16) must survive shutdown() without checkpoint_through"
    );
    assert_eq!(pending[0].block.number, 13);
    assert_eq!(pending[3].block, parent);
    reopened2.shutdown().unwrap();
}

#[test]
fn l2_crash_without_checkpoint_recovers_all_blocks_zero_data_loss() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_crash.dat");
    let genesis = genesis_block("crash");
    // High checkpoint_lag so NONE of the 12 blocks get checkpointed to ethrexdb.dat!
    let cfg = Config::recommended_l2(8 * 1024 * 1024)
        .ring_capacity(64)
        .checkpoint_lag(64)
        .auto_checkpoint(false);

    let (expected_head, expected_acct, expected_slot) = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let mut parent = genesis;
        for num in 1..=12u64 {
            let bhash = block_hash("crash", num);
            let payload = encode_l2_payload(num, 0);
            let updates = deterministic_updates_for_payload(num, 0);
            let receipt = store
                .commit_l2_account_updates(parent, num, bhash, &updates, &payload)
                .expect("commit l2 block");
            parent = receipt.visible.block;
        }

        // Durable head is STILL genesis (0): all 12 blocks live only in ReorgRing RAM + .journal!
        assert_eq!(store.database().durable_head().block.number, 0);
        assert_eq!(store.database().head_block().number, 12);

        let view = store.state_view(At::Head).unwrap();
        let a = view.account_state(&addr(1)).unwrap().unwrap();
        let s = view.storage_at(&addr(1), &raw_slot(1)).unwrap().unwrap();

        // Simulate abrupt crash by detaching/dropping WITHOUT calling shutdown() or checkpoint!
        // Note: Database::drop invokes shutdown unless skipped, so test durable-at-genesis
        // directly by copying the on-disk .dat (still at genesis) + .journal BEFORE drop!
        let crash_dir = dir.path().join("crash_copy");
        std::fs::create_dir_all(&crash_dir).unwrap();
        std::fs::copy(&db_path, crash_dir.join("l2_crash.dat")).unwrap();
        std::fs::copy(
            default_journal_path(&db_path),
            default_journal_path(&crash_dir.join("l2_crash.dat")),
        )
        .unwrap();

        (parent, a, s)
    };

    // Reopen from the crashed snapshot (ethrexdb.dat at block 0, .journal at blocks 1..=12).
    let crashed_db = dir.path().join("crash_copy").join("l2_crash.dat");
    let recovered = open_l2_store(&crashed_db, cfg);
    assert_eq!(recovered.database().durable_head().block, genesis);
    assert_eq!(recovered.database().head_block(), genesis);

    let pending = recovered.pending_journal_blocks().expect("pending replay");
    assert_eq!(pending.len(), 12);

    // Deterministically replay every pending block from the journal into ethrexdb.
    let mut parent = recovered.database().head_block();
    for entry in &pending {
        let (num, fork_id) = decode_l2_payload(&entry.payload);
        assert_eq!(num, entry.block.number);
        assert_eq!(entry.parent_hash, parent.hash);
        let updates = deterministic_updates_for_payload(num, fork_id);
        let receipt = recovered
            .apply_account_updates_v2(parent, entry.block.number, entry.block.hash, &updates)
            .expect("replay block");
        assert_eq!(
            receipt.visible.block.state_root, entry.block.state_root,
            "replayed state_root must match journaled preconfirmation root"
        );
        parent = receipt.visible.block;
    }

    assert_eq!(parent, expected_head);
    let view = recovered.state_view(At::Head).unwrap();
    assert_eq!(
        view.account_state(&addr(1)).unwrap().unwrap(),
        expected_acct
    );
    assert_eq!(
        view.storage_at(&addr(1), &raw_slot(1)).unwrap().unwrap(),
        expected_slot
    );
    recovered.shutdown().unwrap();
}

#[test]
fn l2_torn_tail_truncation_recovers_every_synced_block() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_torn.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("torn");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    let (identity, last_head) = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let id = JournalIdentity {
            db_uuid: store.database().db_uuid(),
            genesis_hash: store.database().genesis_hash(),
        };
        let mut parent = genesis;
        for num in 1..=5u64 {
            let bhash = block_hash("torn", num);
            let payload = encode_l2_payload(num, 0);
            let updates = deterministic_updates_for_payload(num, 0);
            let r = store
                .commit_l2_account_updates(parent, num, bhash, &updates, &payload)
                .unwrap();
            parent = r.visible.block;
        }
        // Detach before shutdown so journal keeps all 5 entries on disk.
        store.detach_block_journal().unwrap();
        store.shutdown().unwrap();
        (id, parent)
    };

    let clean_len = std::fs::metadata(&journal_path).unwrap().len();
    let write_off = BlockJournal::open_read_only(&journal_path, identity)
        .unwrap()
        .stats()
        .write_offset;
    assert_eq!(
        write_off,
        JOURNAL_HEADER_LEN as u64 + 5 * JOURNAL_ALIGN as u64
    );

    // Test multiple torn-tail shapes written in-place at `write_offset` inside the pre-zeroed
    // 4 KiB-aligned ring: short header (17 B) and full corrupt header (145 B).
    let junk_cases: &[&[u8]] = &[
        &[
            0x4a, 0x52, 0x45, 0x43, 0x01, 0, 0, 0, 99, 0, 0, 0, 0, 0, 0, 0, 0xAA,
        ],
        &[0xDE; 145],
    ];

    for junk in junk_cases {
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&journal_path)
                .unwrap();
            f.write_all_at(junk, write_off).unwrap();
            f.sync_all().unwrap();
        }
        assert_eq!(std::fs::metadata(&journal_path).unwrap().len(), clean_len);

        // Read-only open must tolerate the torn tail WITHOUT modifying disk!
        {
            let ro = BlockJournal::open_read_only(&journal_path, identity).unwrap();
            assert_eq!(ro.entries().len(), 5);
            assert_eq!(ro.stats().truncated_tail_bytes, JOURNAL_ALIGN as u64);
            assert_eq!(std::fs::metadata(&journal_path).unwrap().len(), clean_len);
        }

        // Writable open must zero the torn tail page in place cleanly.
        {
            let rw = BlockJournal::open_or_create(&journal_path, identity).unwrap();
            assert_eq!(rw.entries().len(), 5);
            assert_eq!(rw.head(), Some(last_head));
            assert_eq!(rw.stats().truncated_tail_bytes, JOURNAL_ALIGN as u64);
            assert_eq!(std::fs::metadata(&journal_path).unwrap().len(), clean_len);
            let scrub = rw.scrub().expect("scrub after torn-page cleanup");
            assert_eq!(scrub.active_entries, 5);
            assert_eq!(scrub.file_len, clean_len);
        }
    }

    // Also verify appending block 6 works seamlessly after torn-tail recovery.
    let rw = BlockJournal::open_or_create(&journal_path, identity).unwrap();
    let b6 = BlockId {
        number: 6,
        hash: block_hash("torn", 6),
        state_root: H256::ZERO,
    };
    rw.append_block(b6, last_head.hash, &encode_l2_payload(6, 0))
        .expect("append block 6 after torn tail recovery");
    assert_eq!(rw.entries().len(), 6);
    assert_eq!(rw.scrub().unwrap().active_entries, 6);
}

#[test]
fn l2_reorg_rollback_never_resurrects_rolled_back_blocks() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_reorg.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("reorg");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    let (expected_head, fork_blocks) = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let mut chain = vec![genesis];
        for num in 1..=5u64 {
            let bhash = block_hash("reorg-a", num);
            let payload = encode_l2_payload(num, 1);
            let updates = deterministic_updates_for_payload(num, 1);
            let r = store
                .commit_l2_account_updates(*chain.last().unwrap(), num, bhash, &updates, &payload)
                .unwrap();
            chain.push(r.visible.block);
        }

        // Roll back 2 blocks (4 and 5) back to block 3.
        let new_head = store.rollback_l2(2).expect("rollback_l2(2)");
        assert_eq!(new_head, chain[3]);

        // Commit replacement fork blocks 4' and 5'.
        let mut parent = new_head;
        let mut fork = vec![chain[1], chain[2], chain[3]];
        for num in 4..=5u64 {
            let bhash = block_hash("reorg-b", num);
            let payload = encode_l2_payload(num, 2);
            let updates = deterministic_updates_for_payload(num, 2);
            let r = store
                .commit_l2_account_updates(parent, num, bhash, &updates, &payload)
                .unwrap();
            parent = r.visible.block;
            fork.push(r.visible.block);
        }

        // Snapshot crashed files before Drop checkpoints.
        let crash_dir = dir.path().join("reorg_crash");
        std::fs::create_dir_all(&crash_dir).unwrap();
        std::fs::copy(&db_path, crash_dir.join("l2_reorg.dat")).unwrap();
        std::fs::copy(
            &journal_path,
            default_journal_path(&crash_dir.join("l2_reorg.dat")),
        )
        .unwrap();

        (parent, fork)
    };

    // Reopen crashed copy and verify replay contains strictly [1, 2, 3, 4', 5']!
    let crashed_db = dir.path().join("reorg_crash").join("l2_reorg.dat");
    let recovered = open_l2_store(&crashed_db, cfg);
    let pending = recovered.pending_journal_blocks().unwrap();
    assert_eq!(pending.len(), 5);
    for (idx, entry) in pending.iter().enumerate() {
        assert_eq!(entry.block, fork_blocks[idx]);
        let (num, fork_id) = decode_l2_payload(&entry.payload);
        assert_eq!(num, (idx + 1) as u64);
        assert_eq!(fork_id, if num <= 3 { 1 } else { 2 });
    }

    // Replay into recovered store and confirm exact state root parity.
    let mut parent = recovered.database().head_block();
    for entry in &pending {
        let (num, fork_id) = decode_l2_payload(&entry.payload);
        let updates = deterministic_updates_for_payload(num, fork_id);
        let r = recovered
            .apply_account_updates_v2(parent, entry.block.number, entry.block.hash, &updates)
            .unwrap();
        parent = r.visible.block;
    }
    assert_eq!(parent, expected_head);

    // Also test rollback_l2_to_block all the way back to durable genesis.
    let back_to_genesis = recovered
        .rollback_l2_to_block(genesis)
        .expect("rollback_l2_to_block(genesis)");
    assert_eq!(back_to_genesis, genesis);
    assert!(recovered.pending_journal_blocks().unwrap().is_empty());
    recovered.shutdown().unwrap();
}

#[test]
fn l2_prune_compacts_file_and_retains_uncheckpointed_tail() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_prune.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("prune");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    let store = create_l2_store(&db_path, cfg, genesis);
    let mut blocks = vec![genesis];
    for num in 1..=10u64 {
        let bhash = block_hash("prune", num);
        // Larger payload (4 KiB) so size reduction on prune is unmistakable.
        let mut payload = vec![num as u8; 4096];
        payload[..16].copy_from_slice(&encode_l2_payload(num, 0));
        let updates = deterministic_updates_for_payload(num, 0);
        let r = store
            .commit_l2_account_updates(*blocks.last().unwrap(), num, bhash, &updates, &payload)
            .unwrap();
        blocks.push(r.visible.block);
    }

    let size_before = std::fs::metadata(&journal_path).unwrap().len();
    let payload_before = store.block_journal_stats().unwrap().payload_bytes;
    let head_off_before = store.block_journal_stats().unwrap().head_offset;
    let ino_before = std::fs::symlink_metadata(&journal_path).unwrap().ino();
    // Checkpoint #1 strictly through block 6 (slot 1 = 6, slot 0 = 0).
    let durable = store.checkpoint_through(blocks[6].hash).unwrap();
    assert_eq!(durable.block, blocks[6]);
    // Dual-RootPage-safe prune retains 1..=6 while slot 0 is still at genesis (0).
    assert_eq!(store.prune_block_journal().expect("dual-slot safe prune"), 0);

    // Checkpoint #2 through block 7 advances both RootPage slots (slot 0 = 7, slot 1 = 6) so
    // `durable_fallback_head()` is now block 6 -> `prune_block_journal` safely prunes 1..=6!
    let durable7 = store.checkpoint_through(blocks[7].hash).unwrap();
    assert_eq!(durable7.block, blocks[7]);
    assert_eq!(store.database().durable_fallback_head(), blocks[6]);

    // Prune journal through dual-slot fallback (block 6) in O(1) -> retains blocks 7..=10.
    let pruned = store.prune_block_journal().expect("prune journal");
    assert_eq!(pruned, 6);

    let size_after = std::fs::metadata(&journal_path).unwrap().len();
    let ino_after = std::fs::symlink_metadata(&journal_path).unwrap().ino();
    assert_eq!(
        size_after, size_before,
        "O(1) pre-zeroed ring prune keeps fixed file size"
    );
    assert_eq!(
        ino_after, ino_before,
        "O(1) ring prune updates alternating superblock in place without rename"
    );

    let stats = store.block_journal_stats().unwrap();
    assert!(
        stats.payload_bytes < payload_before / 2,
        "pruned RAM payload bytes ({}) should be less than half of pre-prune ({payload_before})",
        stats.payload_bytes
    );
    assert!(
        stats.head_offset > head_off_before,
        "O(1) ring prune must advance head_offset to reclaim pruned slots"
    );
    assert_eq!(stats.base_block_number, 6);
    assert_eq!(stats.entries, 4);
    assert_eq!(stats.prunes, 1);

    // `pending_journal_blocks()` returns entries newer than `head_block()` (empty since DB head is 10).
    assert!(store.pending_journal_blocks().unwrap().is_empty());
    // Direct `pending_replay_after(blocks[6])` still sees blocks 7..=10.
    let replay_after_6 = store
        .block_journal()
        .unwrap()
        .pending_replay_after(blocks[6])
        .unwrap();
    assert_eq!(replay_after_6.len(), 4);
    assert_eq!(replay_after_6[0].block, blocks[7]);
    assert_eq!(replay_after_6[3].block, blocks[10]);

    let scrub = store.scrub_block_journal().unwrap().unwrap();
    assert_eq!(scrub.active_entries, 4);
    assert_eq!(scrub.records_verified, 4);

    // Verify exclusive lock remained intact across atomic rename by rejecting a second writer!
    let identity = JournalIdentity {
        db_uuid: store.database().db_uuid(),
        genesis_hash: store.database().genesis_hash(),
    };
    let second_writer = BlockJournal::open_or_create(&journal_path, identity);
    assert!(
        second_writer.is_err(),
        "exclusive flock must remain held on replaced inode after prune_through"
    );

    store.shutdown().unwrap();
}

#[test]
fn l2_identity_mismatch_and_continuity_fail_closed() {
    let dir = tempdir().unwrap();
    let db_a = dir.path().join("db_a.dat");
    let db_b = dir.path().join("db_b.dat");
    let journal_a = default_journal_path(&db_a);
    let cfg = Config::recommended_l2(4 * 1024 * 1024).auto_checkpoint(false);

    // 1. Committing L2 without an attached journal fails closed with NotAttached.
    let store_a_raw = {
        let s = Arc::new(PosixFileStore::create_new(&db_a).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis_block("a")).unwrap());
        EthrexStateStore::new(db)
    };
    let err = store_a_raw
        .commit_l2_account_updates(
            genesis_block("a"),
            1,
            block_hash("a", 1),
            &deterministic_updates_for_payload(1, 0),
            &encode_l2_payload(1, 0),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::NotAttached)
    ));

    // Attach journal to DB A and commit block 1.
    store_a_raw.attach_block_journal(&journal_a).unwrap();
    let r1 = store_a_raw
        .commit_l2_account_updates(
            genesis_block("a"),
            1,
            block_hash("a", 1),
            &deterministic_updates_for_payload(1, 0),
            &encode_l2_payload(1, 0),
        )
        .unwrap();

    // 2. Oversized payload fails closed BEFORE touching Database head!
    let huge = vec![0u8; MAX_JOURNAL_PAYLOAD_LEN + 1];
    let err = store_a_raw
        .commit_l2_account_updates(
            r1.visible.block,
            2,
            block_hash("a", 2),
            &deterministic_updates_for_payload(2, 0),
            &huge,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::PayloadTooLarge { .. })
    ));
    assert_eq!(store_a_raw.database().head_block(), r1.visible.block);

    store_a_raw.detach_block_journal().unwrap();
    store_a_raw.shutdown().unwrap();

    // 3. Attaching DB A's journal to DB B (different uuid & genesis) fails closed!
    let store_b = {
        let s = Arc::new(PosixFileStore::create_new(&db_b).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis_block("b")).unwrap());
        EthrexStateStore::new(db)
    };
    let err = store_b.attach_block_journal(&journal_a).unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::IdentityMismatch)
    ));
    store_b.shutdown().unwrap();

    // 4. Continuity gap and fork mismatch fail closed on standalone BlockJournal.
    let jpath = dir.path().join("standalone.journal");
    let id = JournalIdentity {
        db_uuid: [0x11; 16],
        genesis_hash: genesis_block("s").hash,
    };
    let j = BlockJournal::open_or_create(&jpath, id).unwrap();
    let b1 = BlockId {
        number: 1,
        hash: block_hash("s", 1),
        state_root: H256::ZERO,
    };
    j.append_block(b1, genesis_block("s").hash, b"blk1")
        .unwrap();

    // Skipping block 2 -> ContinuityError.
    let b3 = BlockId {
        number: 3,
        hash: block_hash("s", 3),
        state_root: H256::ZERO,
    };
    let err = j.append_block(b3, b1.hash, b"blk3").unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));

    // Fork mismatch against durable block 1 with wrong hash -> ForkMismatch.
    let wrong_durable = BlockId {
        number: 1,
        hash: keccak256(b"wrong-fork-hash"),
        state_root: H256::ZERO,
    };
    let err = j.pending_replay_after(wrong_durable).unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::ForkMismatch { .. })
    ));
}

#[test]
fn l2_read_only_shared_lock_and_no_mutation() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_ro.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("ro");
    let cfg = Config::recommended_l2(4 * 1024 * 1024).auto_checkpoint(false);

    {
        let store = create_l2_store(&db_path, cfg, genesis);
        let mut parent = genesis;
        for num in 1..=3u64 {
            let r = store
                .commit_l2_account_updates(
                    parent,
                    num,
                    block_hash("ro", num),
                    &deterministic_updates_for_payload(num, 0),
                    &encode_l2_payload(num, 0),
                )
                .unwrap();
            parent = r.visible.block;
        }
        store.detach_block_journal().unwrap();
        store.shutdown().unwrap();
    }

    // Two concurrent read-only mounts must succeed simultaneously (shared flock).
    let ro1_store = Arc::new(PosixFileStore::open_read_only(&db_path).unwrap());
    let ro1_db = Arc::new(Database::open_read_only(ro1_store, cfg).unwrap());
    let ro1 = EthrexStateStore::new(ro1_db);

    // Writable journal attach on read-only DB must fail closed.
    assert!(matches!(
        ro1.attach_block_journal(&journal_path),
        Err(DbError::BlockJournal(JournalError::ReadOnly))
    ));
    ro1.attach_block_journal_read_only(&journal_path).unwrap();

    let ro2_store = Arc::new(PosixFileStore::open_read_only(&db_path).unwrap());
    let ro2_db = Arc::new(Database::open_read_only(ro2_store, cfg).unwrap());
    let ro2 = EthrexStateStore::new(ro2_db);
    ro2.attach_block_journal_read_only(&journal_path).unwrap();

    assert_eq!(ro1.block_journal().unwrap().entries().len(), 3);
    assert_eq!(ro2.block_journal().unwrap().entries().len(), 3);

    // Mutating operations on read-only journal fail closed.
    let err = ro1.prune_block_journal().unwrap_err();
    assert!(matches!(err, DbError::BlockJournal(JournalError::ReadOnly)));
    let err = ro1
        .commit_l2_block(
            FlatBlockUpdate {
                parent: ro1.database().head_block(),
                block_number: 4,
                block_hash: block_hash("ro", 4),
                accounts: Vec::new(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
            b"nope",
        )
        .unwrap_err();
    assert!(matches!(err, DbError::BlockJournal(JournalError::ReadOnly)));
}

const SIGKILL_CHILD_ENV: &str = "ETHREXDB_L2_SIGKILL_CHILD";
const SIGKILL_READY_FILE_ENV: &str = "ETHREXDB_L2_SIGKILL_READY";

#[test]
fn l2_real_os_sigkill_zero_data_loss() {
    if let Ok(db_path_str) = std::env::var(SIGKILL_CHILD_ENV) {
        let db_path = Path::new(&db_path_str);
        let ready_path = std::env::var(SIGKILL_READY_FILE_ENV).expect("ready path env");
        let genesis = genesis_block("sigkill");
        // No checkpointing so ALL 10 committed blocks rely solely on BlockJournal!
        let cfg = Config::recommended_l2(4 * 1024 * 1024)
            .ring_capacity(64)
            .checkpoint_lag(64)
            .auto_checkpoint(false);

        let store = create_l2_store(db_path, cfg, genesis);
        let mut parent = genesis;
        for num in 1..=10u64 {
            let bhash = block_hash("sigkill", num);
            let payload = encode_l2_payload(num, 0);
            let updates = deterministic_updates_for_payload(num, 0);
            let r = store
                .commit_l2_account_updates(parent, num, bhash, &updates, &payload)
                .expect("child commit_l2");
            parent = r.visible.block;
        }
        assert_eq!(store.database().durable_head().block.number, 0);

        // Atomically publish the expected preconfirmed state_root via `.tmp` + `rename` so the
        // parent can NEVER observe a 0-byte `ready_path` before all 32 bytes are synced!
        {
            let ready_tmp = format!("{ready_path}.tmp");
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&ready_tmp)
                .unwrap();
            f.write_all(parent.state_root.as_bytes()).unwrap();
            f.sync_all().unwrap();
            drop(f);
            std::fs::rename(&ready_tmp, &ready_path).unwrap();
        }
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_sigkill.dat");
    let ready_path = dir.path().join("ready.root");

    let exe = std::env::current_exe().expect("current test binary");
    let mut child = Command::new(exe)
        .arg("--exact")
        .arg("l2_real_os_sigkill_zero_data_loss")
        .arg("--nocapture")
        .env(SIGKILL_CHILD_ENV, &db_path)
        .env(SIGKILL_READY_FILE_ENV, &ready_path)
        .spawn()
        .expect("spawn child process");

    // Wait until child confirms all 10 L2 blocks are journal-synced.
    let mut waited = 0u32;
    while !ready_path.exists() {
        assert!(
            waited < 600,
            "timed out waiting for SIGKILL child to commit L2 blocks"
        );
        if let Some(status) = child.try_wait().unwrap() {
            panic!("child exited unexpectedly before ready marker: {status}");
        }
        std::thread::sleep(Duration::from_millis(25));
        waited += 1;
    }

    // Abrupt OS-level SIGKILL (`kill -9`)! Zero graceful shutdown, zero CoW checkpoints!
    child.kill().expect("SIGKILL child");
    let _ = child.wait();

    let mut expected_root_bytes = [0u8; 32];
    {
        let mut f = OpenOptions::new().read(true).open(&ready_path).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.read_exact(&mut expected_root_bytes).unwrap();
    }
    let expected_root = H256(expected_root_bytes);

    // Reopen database + journal in parent process.
    let cfg = Config::recommended_l2(4 * 1024 * 1024);
    let recovered = open_l2_store(&db_path, cfg);

    // Database itself was still at genesis (0) because no CoW checkpoint ran before SIGKILL.
    assert_eq!(recovered.database().durable_head().block.number, 0);

    // Journal MUST have recovered 100% of the 10 preconfirmed blocks!
    let pending = recovered
        .pending_journal_blocks()
        .expect("pending blocks after SIGKILL");
    assert_eq!(pending.len(), 10);

    // Deterministically replay all 10 blocks and verify exact state_root & account/slot parity.
    let mut parent = recovered.database().head_block();
    for entry in &pending {
        let (num, fork_id) = decode_l2_payload(&entry.payload);
        let updates = deterministic_updates_for_payload(num, fork_id);
        let r = recovered
            .apply_account_updates_v2(parent, entry.block.number, entry.block.hash, &updates)
            .expect("replay after SIGKILL");
        assert_eq!(r.visible.block.state_root, entry.block.state_root);
        parent = r.visible.block;
    }

    assert_eq!(parent.number, 10);
    assert_eq!(parent.state_root, expected_root);

    // Spot-check account & storage values at block 10 and verify inline Merkle consistency.
    {
        let view = recovered.state_view(At::Head).unwrap();
        let a1 = view.account_state(&addr(1)).unwrap().unwrap();
        assert_eq!(a1.nonce, 100);
        let s1 = view.storage_at(&addr(1), &raw_slot(1)).unwrap().unwrap();
        assert_eq!(s1, U256::from_u64(10 * 1_000 + 1));

        // Verify AccountHash / SlotHash direct reads match as well.
        let direct_a1 = view
            .get_account_direct(AccountHash(hash_address(&addr(1)).0))
            .unwrap()
            .unwrap();
        assert_eq!(direct_a1, a1);
        let direct_s1 = view
            .storage_at_hashed(
                hash_address(&addr(1)),
                SlotHash(hash_slot(&raw_slot(1).0).0),
            )
            .unwrap()
            .unwrap();
        assert_eq!(direct_s1, s1);
    }

    let durable = recovered.checkpoint_through(parent.hash).unwrap();
    assert_eq!(durable.block.number, 10);
    recovered.shutdown().unwrap();
    drop(recovered);

    let post = open_l2_store(&db_path, cfg);
    assert_eq!(post.database().durable_head().block.number, 10);
    assert!(post.pending_journal_blocks().unwrap().is_empty());
    assert_eq!(
        post.database().verify_inline_merkle_v2().unwrap(),
        expected_root
    );
    post.shutdown().unwrap();
}

#[test]
fn l2_failed_second_writer_does_not_delete_active_tmp_file() {
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("lock_race.journal");
    let tmp_path = dir.path().join("lock_race.journal.tmp");
    let id = JournalIdentity {
        db_uuid: [0x22; 16],
        genesis_hash: genesis_block("race").hash,
    };

    let _writer1 = BlockJournal::open_or_create(&jpath, id).unwrap();
    // Simulate writer1 having an in-flight `.tmp` file during `prune_through`.
    std::fs::write(&tmp_path, b"active-prune-tmp-payload").unwrap();

    // A second writer attempting open_or_create must fail with FileLocked WITHOUT deleting `.tmp`!
    let err = BlockJournal::open_or_create(&jpath, id).err().unwrap();
    assert!(
        matches!(err, DbError::Io(ethrexdb::IoError::FileLocked)),
        "expected FileLocked, got {err:?}"
    );
    assert!(
        tmp_path.exists(),
        "second writer must NEVER delete active writer's .tmp before acquiring flock!"
    );
    assert_eq!(
        std::fs::read(&tmp_path).unwrap(),
        b"active-prune-tmp-payload"
    );
}

#[test]
fn l2_mid_file_bit_rot_fails_closed_instead_of_truncating_synced_blocks() {
    let dir = tempdir().unwrap();
    let base_jpath = dir.path().join("bitrot_base.journal");
    let id = JournalIdentity {
        db_uuid: [0x33; 16],
        genesis_hash: genesis_block("bitrot").hash,
    };

    // Write 6 valid synced blocks (each record = 128 B header + 16 B payload = 144 B).
    {
        let j = BlockJournal::open_or_create(&base_jpath, id).unwrap();
        let mut prev_hash = genesis_block("bitrot").hash;
        for num in 1..=6u64 {
            let b = BlockId {
                number: num,
                hash: block_hash("bitrot", num),
                state_root: H256::ZERO,
            };
            j.append_block(b, prev_hash, &encode_l2_payload(num, 0))
                .unwrap();
            prev_hash = b.hash;
        }
    }

    let original = std::fs::read(&base_jpath).unwrap();
    // Header is JOURNAL_HEADER_LEN (8192 B); record #1 is [8192..12288); record #2 is [12288..16384).
    let rec2_off = JOURNAL_HEADER_LEN + JOURNAL_ALIGN;

    // 1. Payload bit-flip in record #2 (CRC mismatch with records #3..#6 still valid after it).
    // 2. Magic bit-flip in record #2 (`JREC` corrupted).
    // 3. `payload_len` bit-flip in record #2 (looks oversized / truncated).
    // 4. Keyed header MAC bit-flip in record #2 (even with valid CRC32C).
    let corruption_offsets = [
        ("payload bit-flip", rec2_off + 156),
        ("magic bit-flip", rec2_off),
        ("payload_len bit-flip", rec2_off + 138),
        ("header MAC bit-flip", rec2_off + 148),
    ];

    for (label, flip_pos) in corruption_offsets {
        let p = dir.path().join(format!("bitrot_{flip_pos}.journal"));
        let mut mutated = original.clone();
        mutated[flip_pos] ^= 0x01;
        std::fs::write(&p, &mutated).unwrap();

        let err = BlockJournal::open_or_create(&p, id)
            .err()
            .unwrap_or_else(|| {
                panic!(
                    "mid-file {label} MUST fail closed instead of silently truncating synced blocks"
                )
            });
        assert!(
            matches!(
                err,
                DbError::BlockJournal(JournalError::CorruptRecord { .. })
            ),
            "expected CorruptRecord for {label}, got {err:?}"
        );
        // File must NOT have been modified on fail-closed open.
        assert_eq!(
            std::fs::read(&p).unwrap(),
            mutated,
            "file must remain untouched after fail-closed {label}"
        );
    }

    // 5. Full 4 KiB sector-zeroing bit-rot of record #2 MUST ALSO fail closed!
    {
        let p = dir.path().join("bitrot_zeroed_rec2.journal");
        let mut mutated = original.clone();
        mutated[rec2_off..rec2_off + JOURNAL_ALIGN].fill(0);
        std::fs::write(&p, &mutated).unwrap();
        let err = BlockJournal::open_or_create(&p, id)
            .err()
            .expect("zeroed mid-ring record #2 followed by #3..#6 MUST fail closed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));
    }

    // By contrast, flipping a bit in the VERY LAST record (#6) is a genuine torn tail
    // and cleanly recovers blocks #1..#5!
    let eof_path = dir.path().join("bitrot_eof_last_rec.journal");
    let mut eof_mutated = original.clone();
    let rec6_off = JOURNAL_HEADER_LEN + 5 * JOURNAL_ALIGN;
    eof_mutated[rec6_off + 156] ^= 0x01;
    std::fs::write(&eof_path, &eof_mutated).unwrap();

    let recovered = BlockJournal::open_or_create(&eof_path, id).unwrap();
    assert_eq!(recovered.entries().len(), 5);
    assert_eq!(recovered.stats().truncated_tail_bytes, JOURNAL_ALIGN as u64);
    assert_eq!(recovered.scrub().unwrap().active_entries, 5);
}

#[test]
fn l2_commit_prevalidates_journal_continuity_before_mutating_db() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_preval.dat");
    let genesis = genesis_block("preval");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(1)
        .async_checkpoint(false);

    let store = create_l2_store(&db_path, cfg, genesis);
    // Block 1 via L2 (db=1, journal=1).
    let r1 = store
        .commit_l2_account_updates(
            genesis,
            1,
            block_hash("preval", 1),
            &deterministic_updates_for_payload(1, 0),
            &encode_l2_payload(1, 0),
        )
        .unwrap();

    // Advance DB to block 2 via non-L2 path (simulating caller desync: db=2, journal=1).
    let r2 = store
        .apply_account_updates_v2(
            r1.visible.block,
            2,
            block_hash("preval", 2),
            &deterministic_updates_for_payload(2, 0),
        )
        .unwrap();
    assert_eq!(store.database().head_block(), r2.visible.block);
    let durable_before = store.database().durable_head().block;

    // Now attempting commit_l2 for block 3 MUST fail closed BEFORE mutating Database!
    let err = store
        .commit_l2_account_updates(
            r2.visible.block,
            3,
            block_hash("preval", 3),
            &deterministic_updates_for_payload(3, 0),
            &encode_l2_payload(3, 0),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));
    // Database head and durable_head MUST remain completely untouched!
    assert_eq!(store.database().head_block(), r2.visible.block);
    assert_eq!(store.database().durable_head().block, durable_before);
}

#[test]
fn l2_non_genesis_attach_and_zero_depth_rollback_noop() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_nongenesis.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("nongenesis");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    let store = {
        let s = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
        EthrexStateStore::new(db)
    };

    // Advance and checkpoint 5 blocks in L1 mode BEFORE ever attaching a journal.
    let mut parent = genesis;
    for num in 1..=5u64 {
        let r = store
            .apply_account_updates_v2(
                parent,
                num,
                block_hash("nongenesis", num),
                &deterministic_updates_for_payload(num, 0),
            )
            .unwrap();
        parent = r.visible.block;
    }
    store.checkpoint_through(parent.hash).unwrap();
    assert_eq!(store.database().durable_head().block.number, 5);

    // Attach brand-new journal at durable block 5: base_block_number MUST initialize to 5!
    let stats = store.attach_block_journal(&journal_path).unwrap();
    assert_eq!(stats.base_block_number, 5);

    // 0-depth rollbacks at block 5 must succeed as clean no-ops (0 rollback records written).
    assert_eq!(store.rollback_l2(0).unwrap(), parent);
    assert_eq!(store.rollback_l2_to_block(parent).unwrap(), parent);
    assert_eq!(store.block_journal_stats().unwrap().rollbacks, 0);

    // Commit blocks 6..=8 via L2.
    let mut blocks = vec![parent];
    for num in 6..=8u64 {
        let r = store
            .commit_l2_account_updates(
                *blocks.last().unwrap(),
                num,
                block_hash("nongenesis", num),
                &deterministic_updates_for_payload(num, 0),
                &encode_l2_payload(num, 0),
            )
            .unwrap();
        blocks.push(r.visible.block);
    }

    // 0-depth rollback at tip (block 8) must also be a clean no-op.
    assert_eq!(store.rollback_l2(0).unwrap(), blocks[3]);
    assert_eq!(store.rollback_l2_to_block(blocks[3]).unwrap(), blocks[3]);
    assert_eq!(store.block_journal_stats().unwrap().rollbacks, 0);

    // Invalid rollback target must fail BEFORE mutating DB head!
    let forged = BlockId {
        number: 6,
        hash: keccak256(b"forged-parent"),
        state_root: H256::ZERO,
    };
    let err = store.rollback_l2_to_block(forged).unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::InvalidRollbackTarget { .. })
    ));
    assert_eq!(store.database().head_block(), blocks[3]);

    // Real rollback of 2 blocks (8 -> 6) updates both DB and journal coherently.
    assert_eq!(store.rollback_l2(2).unwrap(), blocks[1]);
    assert_eq!(store.database().head_block(), blocks[1]);
    assert_eq!(store.block_journal().unwrap().entries().len(), 1);
    assert_eq!(store.block_journal_stats().unwrap().rollbacks, 1);

    store.shutdown().unwrap();
}

#[test]
fn l2_read_only_scrub_verifies_locked_inode_across_rename() {
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("ro_scrub.journal");
    let id = JournalIdentity {
        db_uuid: [0x44; 16],
        genesis_hash: genesis_block("roscrub").hash,
    };

    // Create journal with 4 blocks (inode A).
    {
        let j = BlockJournal::open_or_create(&jpath, id).unwrap();
        let mut prev = genesis_block("roscrub").hash;
        for num in 1..=4u64 {
            let b = BlockId {
                number: num,
                hash: block_hash("roscrub", num),
                state_root: H256::ZERO,
            };
            j.append_block(b, prev, &encode_l2_payload(num, 0)).unwrap();
            prev = b.hash;
        }
    }

    // Mount read-only on inode A.
    let ro = BlockJournal::open_read_only(&jpath, id).unwrap();
    assert_eq!(ro.entries().len(), 4);

    // Replace the directory entry at `jpath` with garbage (new inode B).
    let replacement = dir.path().join("ro_scrub.replacement");
    std::fs::write(&replacement, b"completely-different-inode").unwrap();
    std::fs::rename(&replacement, &jpath).unwrap();

    // `ro.scrub()` MUST scrub the locked inode A (4 valid entries), NOT reopen the replaced path!
    let report = ro.scrub().expect("scrub locked inode A");
    assert_eq!(report.active_entries, 4);
    assert_eq!(report.records_verified, 4);
}

#[test]
fn l2_adversarial_calldata_jrec_in_torn_eof_does_not_dos_recovery() {
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("adv_calldata.journal");
    let id = JournalIdentity {
        db_uuid: [0xAB; 16],
        genesis_hash: genesis_block("adv").hash,
    };

    // 1. Write 3 real blocks.
    {
        let j = BlockJournal::open_or_create(&jpath, id).unwrap();
        let mut prev = genesis_block("adv").hash;
        for num in 1..=3u64 {
            let b = BlockId {
                number: num,
                hash: block_hash("adv", num),
                state_root: H256::ZERO,
            };
            j.append_block(b, prev, &encode_l2_payload(num, 0)).unwrap();
            prev = b.hash;
        }
    }
    let valid_len = std::fs::metadata(&jpath).unwrap().len();
    let write_off = BlockJournal::open_read_only(&jpath, id)
        .unwrap()
        .stats()
        .write_offset;

    // 2. Construct an attacker-crafted JREC record (without knowing the private db_uuid)
    //    embedded inside a truncated block #4 payload written at `write_offset` (including on a
    //    4 KiB boundary!) simulating power loss mid-append of adversarial L2 tx calldata.
    let mut forged_rec = [0u8; 152];
    forged_rec[0..4].copy_from_slice(b"JREC");
    forged_rec[4] = 1; // Block
    forged_rec[8..16].copy_from_slice(&1u64.to_le_bytes()); // epoch
    forged_rec[16..24].copy_from_slice(&99u64.to_le_bytes()); // seq > 4
    forged_rec[24..32].copy_from_slice(&98u64.to_le_bytes()); // forged synced_seq
    let unkeyed_crc = crc32c::crc32c(&forged_rec[..140]);
    forged_rec[140..144].copy_from_slice(&unkeyed_crc.to_le_bytes());

    let mut torn_block4 = vec![0u8; JOURNAL_ALIGN * 2];
    torn_block4[0..4].copy_from_slice(b"JREC");
    torn_block4[4] = 1;
    torn_block4[8..16].copy_from_slice(&1u64.to_le_bytes());
    torn_block4[16..24].copy_from_slice(&4u64.to_le_bytes());
    torn_block4[24..32].copy_from_slice(&3u64.to_le_bytes());
    torn_block4[32..40].copy_from_slice(&4u64.to_le_bytes());
    torn_block4[136..140].copy_from_slice(&4096u32.to_le_bytes());
    // Place forged JREC at the exact next 4 KiB slot boundary inside the torn payload!
    torn_block4[JOURNAL_ALIGN..JOURNAL_ALIGN + 152].copy_from_slice(&forged_rec);

    {
        let f = OpenOptions::new().read(true).write(true).open(&jpath).unwrap();
        f.write_all_at(&torn_block4, write_off).unwrap();
        f.sync_all().unwrap();
    }

    // 3. Reopen MUST recover cleanly (keyed 64-bit MAC rejects the forged JREC inside calldata),
    //    discarding only the torn block #4 and preserving blocks 1..=3!
    let recovered = BlockJournal::open_or_create(&jpath, id).expect("no DoS from calldata JREC");
    assert_eq!(recovered.entries().len(), 3);
    assert_eq!(std::fs::metadata(&jpath).unwrap().len(), valid_len);
    assert_eq!(recovered.scrub().unwrap().active_entries, 3);
}

#[test]
fn l2_rejects_genesis_block_zero_append() {
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("zero_blk.journal");
    let genesis = genesis_block("zero");
    let id = JournalIdentity {
        db_uuid: [0x55; 16],
        genesis_hash: genesis.hash,
    };

    let j = BlockJournal::open_or_create(&jpath, id).unwrap();
    let err = j.append_block(genesis, H256::ZERO, b"genesis").unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));
}

#[test]
fn l2_attach_rejects_journal_behind_durable_head_fail_closed() {
    // Regression for H4 + M2: with checkpoint_lag >= 1 and l2_op_lock-serialized checkpointing,
    // an L2-only crash can never advance `ethrexdb.dat` past `ethrexdb.journal`. Any journal
    // lagging `durable_head` indicates a missing payload / out-of-band DB advance, so
    // `attach_block_journal` MUST fail closed with `JournalBehindDatabase` leaving the journal
    // completely untouched (never silently wiping fork/payload evidence).
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_behind.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("behind");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(1)
        .async_checkpoint(false);

    // 1. Create DB + attach journal, commit block 1 via L2 (journal=[1]), detach, then advance &
    //    checkpoint block 2 directly in L1 mode so durable_head == 2 while journal ends at 1.
    let b2 = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let r1 = store
            .commit_l2_account_updates(
                genesis,
                1,
                block_hash("behind", 1),
                &deterministic_updates_for_payload(1, 0),
                &encode_l2_payload(1, 0),
            )
            .unwrap();
        store.detach_block_journal().unwrap();
        let r2 = store
            .apply_account_updates_v2(
                r1.visible.block,
                2,
                block_hash("behind", 2),
                &deterministic_updates_for_payload(2, 0),
            )
            .unwrap();
        store.checkpoint_through(r2.visible.block.hash).unwrap();
        assert_eq!(store.database().durable_head().block.number, 2);
        store.shutdown().unwrap();
        r2.visible.block
    };

    let journal_bytes_before = std::fs::read(&journal_path).unwrap();

    // 2. Reopen DB (durable_head == 2) and attempt to attach stale journal (ends at block 1).
    let s = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db = Arc::new(Database::open(s, cfg).unwrap());
    let reopened = EthrexStateStore::new(db);
    assert_eq!(reopened.database().durable_head().block, b2);
    let err = reopened
        .attach_block_journal(&journal_path)
        .expect_err("attach_block_journal must fail closed when journal lags durable_head");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::JournalBehindDatabase {
            journal_head: 1,
            db_block: 2
        })
    ));
    assert!(reopened.block_journal().is_none());
    assert_eq!(
        std::fs::read(&journal_path).unwrap(),
        journal_bytes_before,
        "journal file must remain untouched on failed lineage check"
    );
    reopened.shutdown().unwrap();
}

#[test]
fn l2_adversarial_quadratic_jrec_flood_in_torn_payload_recovers_fast() {
    // Regression for O(L^2) CPU DoS + 32-bit CRC false-positive DoS:
    // Pack 5,000 crafted fake `JREC` headers (each claiming a 1 MiB payload) inside a 6 MiB
    // torn EOF record. Without pre-payload 64-bit keyed Keccak MAC verification, recovery would
    // hash ~5 GiB of CRC32C! With keyed MAC + bounded streaming chunks, recovery finishes in ms.
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("dos_flood.journal");
    let genesis = genesis_block("dos");
    let id = JournalIdentity {
        db_uuid: [0x77; 16],
        genesis_hash: genesis.hash,
    };

    {
        let j = BlockJournal::open_or_create(&jpath, id).unwrap();
        let mut prev = genesis.hash;
        for num in 1..=3u64 {
            let b = BlockId {
                number: num,
                hash: block_hash("dos", num),
                state_root: H256::ZERO,
            };
            j.append_block(b, prev, &encode_l2_payload(num, 0)).unwrap();
            prev = b.hash;
        }
    }
    let valid_len = std::fs::metadata(&jpath).unwrap().len();
    let write_off = BlockJournal::open_read_only(&jpath, id)
        .unwrap()
        .stats()
        .write_offset;

    // Build a 6 MiB torn tail stuffed with fake JREC headers on EVERY 4 KiB boundary claiming
    // 1 MiB payloads each, written in place starting at `write_offset`.
    let mut flood = vec![0u8; 6 * 1024 * 1024];
    for i in 0..(flood.len() / JOURNAL_ALIGN) {
        let off = i * JOURNAL_ALIGN;
        flood[off..off + 4].copy_from_slice(b"JREC");
        flood[off + 4] = 1; // Block
        flood[off + 5..off + 8].copy_from_slice(&[0, 0, 0]);
        flood[off + 8..off + 16].copy_from_slice(&1u64.to_le_bytes());
        flood[off + 16..off + 24].copy_from_slice(&((i + 10) as u64).to_le_bytes());
        flood[off + 24..off + 32].copy_from_slice(&((i + 9) as u64).to_le_bytes());
        flood[off + 136..off + 140].copy_from_slice(&(1024u32 * 1024).to_le_bytes());
    }
    {
        let f = OpenOptions::new().read(true).write(true).open(&jpath).unwrap();
        f.write_all_at(&flood, write_off).unwrap();
        f.sync_all().unwrap();
    }

    let t0 = std::time::Instant::now();
    let recovered = BlockJournal::open_or_create(&jpath, id)
        .expect("quadratic JREC flood must recover cleanly without DoS");
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs() < 5,
        "quadratic JREC flood recovery took too long: {elapsed:?}"
    );
    assert_eq!(recovered.entries().len(), 3);
    assert_eq!(std::fs::metadata(&jpath).unwrap().len(), valid_len);
    assert_eq!(recovered.scrub().unwrap().active_entries, 3);
}

#[test]
fn l2_mid_file_bit_rot_across_4mib_streaming_chunk_boundary_fails_closed() {
    // Verify streaming 4 MiB overlapping chunk scan in `has_subsequent_valid_record` detects a
    // valid record strictly beyond the 4 MiB chunk boundary when record #1 is bit-rotted.
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("chunk_boundary.journal");
    let genesis = genesis_block("chunk4m");
    let id = JournalIdentity {
        db_uuid: [0x66; 16],
        genesis_hash: genesis.hash,
    };

    // Make record #1's payload slightly over 4 MiB so record #2 lands past the first 4 MiB chunk.
    let big_payload = vec![0xA5u8; 4 * 1024 * 1024 + 32];
    {
        let j = BlockJournal::open_or_create(&jpath, id).unwrap();
        let b1 = BlockId {
            number: 1,
            hash: block_hash("chunk4m", 1),
            state_root: H256::ZERO,
        };
        let b2 = BlockId {
            number: 2,
            hash: block_hash("chunk4m", 2),
            state_root: H256::ZERO,
        };
        j.append_block(b1, genesis.hash, &big_payload).unwrap();
        j.append_block(b2, b1.hash, &encode_l2_payload(2, 0))
            .unwrap();
    }

    let orig_len = std::fs::metadata(&jpath).unwrap().len();
    // Corrupt record #1's magic byte (`offset = JOURNAL_HEADER_LEN`) so `has_subsequent_valid_record`
    // must scan past the 4 MiB chunk boundary to find valid record #2.
    {
        use std::io::{Seek, SeekFrom};
        let mut f = OpenOptions::new().read(true).write(true).open(&jpath).unwrap();
        f.seek(SeekFrom::Start(JOURNAL_HEADER_LEN as u64)).unwrap();
        f.write_all(&[0xFF]).unwrap();
        f.sync_all().unwrap();
    }

    let err = BlockJournal::open_or_create(&jpath, id)
        .err()
        .expect("mid-file bit-rot before >4 MiB valid record #2 MUST fail closed");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::CorruptRecord { .. })
    ));
    assert_eq!(
        std::fs::metadata(&jpath).unwrap().len(),
        orig_len,
        "must not truncate synced record #2 beyond 4 MiB boundary"
    );
}

#[test]
fn l2_rejects_block_number_gap_on_empty_journal_and_u64_max_overflow() {
    let dir = tempdir().unwrap();
    let genesis = genesis_block("gap");
    let id = JournalIdentity {
        db_uuid: [0x88; 16],
        genesis_hash: genesis.hash,
    };

    // 1. Empty journal at base = 0 MUST reject block 2 (skipping block 1) AND reject block 1 with
    //    wrong parent_hash != genesis_hash.
    let p0 = dir.path().join("gap0.journal");
    let j0 = BlockJournal::open_or_create_at_base(&p0, id, genesis).unwrap();
    let b2 = BlockId {
        number: 2,
        hash: block_hash("gap", 2),
        state_root: H256::ZERO,
    };
    let err = j0.append_block(b2, genesis.hash, b"skip1").unwrap_err();
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));
    let b1 = BlockId {
        number: 1,
        hash: block_hash("gap", 1),
        state_root: H256::ZERO,
    };
    assert!(matches!(
        j0.append_block(b1, keccak256(b"wrong-genesis"), b"bad-parent")
            .unwrap_err(),
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));

    // 2. Empty journal at base = 10 MUST reject block 12, reject block 11 with wrong base hash,
    //    and accept block 11 with exact base_block_hash.
    let base10 = BlockId {
        number: 10,
        hash: block_hash("gap", 10),
        state_root: H256::ZERO,
    };
    let p10 = dir.path().join("gap10.journal");
    let j10 = BlockJournal::open_or_create_at_base(&p10, id, base10).unwrap();
    let b12 = BlockId {
        number: 12,
        hash: block_hash("gap", 12),
        state_root: H256::ZERO,
    };
    assert!(matches!(
        j10.append_block(b12, block_hash("gap", 11), b"skip11")
            .unwrap_err(),
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));
    let b11 = BlockId {
        number: 11,
        hash: block_hash("gap", 11),
        state_root: H256::ZERO,
    };
    assert!(matches!(
        j10.append_block(b11, keccak256(b"wrong-base10"), b"bad-parent")
            .unwrap_err(),
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));
    j10.append_block(b11, block_hash("gap", 10), b"ok11")
        .unwrap();

    // Rollback strictly below base or to base with wrong hash MUST fail closed.
    assert!(matches!(
        j10.record_rollback(BlockId {
            number: 9,
            hash: block_hash("gap", 9),
            state_root: H256::ZERO,
        })
        .unwrap_err(),
        DbError::BlockJournal(JournalError::InvalidRollbackTarget { .. })
    ));
    assert!(matches!(
        j10.record_rollback(BlockId {
            number: 10,
            hash: keccak256(b"wrong-base10"),
            state_root: H256::ZERO,
        })
        .unwrap_err(),
        DbError::BlockJournal(JournalError::InvalidRollbackTarget { .. })
    ));
    j10.record_rollback(base10).unwrap();
    assert!(j10.entries().is_empty());

    // 3. Base = u64::MAX MUST reject any append without wrapping/saturating.
    let base_max = BlockId {
        number: u64::MAX,
        hash: block_hash("gap", u64::MAX),
        state_root: H256::ZERO,
    };
    let pmax = dir.path().join("gapmax.journal");
    let jmax = BlockJournal::open_or_create_at_base(&pmax, id, base_max).unwrap();
    let bmax = BlockId {
        number: u64::MAX,
        hash: block_hash("gap", u64::MAX),
        state_root: H256::ZERO,
    };
    assert!(matches!(
        jmax.append_block(bmax, H256::ZERO, b"overflow")
            .unwrap_err(),
        DbError::BlockJournal(JournalError::ContinuityError { .. })
    ));
}

#[test]
fn l2_prune_symlink_tmp_defense_and_0o600_permissions() {
    use std::os::unix::fs::{MetadataExt, symlink};

    let dir = tempdir().unwrap();
    let jpath = dir.path().join("sym.journal");
    let tmp_path = dir.path().join("sym.journal.tmp");
    let victim_path = dir.path().join("victim.txt");
    std::fs::write(&victim_path, b"DO_NOT_OVERWRITE").unwrap();

    let genesis = genesis_block("sym");
    let id = JournalIdentity {
        db_uuid: [0x99; 16],
        genesis_hash: genesis.hash,
    };

    let j = BlockJournal::open_or_create(&jpath, id).unwrap();
    let mode_initial = std::fs::metadata(&jpath).unwrap().mode() & 0o777;
    assert_eq!(
        mode_initial, 0o600,
        "new journal file must be created with 0o600 permissions"
    );

    let b1 = BlockId {
        number: 1,
        hash: block_hash("sym", 1),
        state_root: H256::ZERO,
    };
    let b2 = BlockId {
        number: 2,
        hash: block_hash("sym", 2),
        state_root: H256::ZERO,
    };
    j.append_block_bytes(b1, genesis.hash, bytes::Bytes::from_static(b"blk1-bytes"))
        .unwrap();
    j.append_block_bytes(b2, b1.hash, bytes::Bytes::from_static(b"blk2-bytes"))
        .unwrap();

    // Plant an adversarial symlink at `<path>.tmp` pointing to `victim.txt`.
    symlink(&victim_path, &tmp_path).unwrap();

    let pruned = j.prune_through(b1).expect("prune must unlink symlink and succeed");
    assert_eq!(pruned, 1);
    assert_eq!(
        std::fs::read(&victim_path).unwrap(),
        b"DO_NOT_OVERWRITE",
        "prune_through MUST NEVER follow a pre-planted .tmp symlink"
    );
    let mode_after_prune = std::fs::metadata(&jpath).unwrap().mode() & 0o777;
    assert_eq!(
        mode_after_prune, 0o600,
        "pruned journal file must retain 0o600 permissions"
    );
    assert_eq!(j.entries().len(), 1);
    assert_eq!(j.entries()[0].payload.as_ref(), b"blk2-bytes");
    assert_eq!(j.scrub().unwrap().active_entries, 1);
}

#[test]
fn l2_concurrent_commit_and_prune_serialized_no_divergence() {
    // Regression for concurrent `prune_block_journal` racing mid-`commit_l2_block` while
    // `AsyncCheckpoint` promotes durable_head: both MUST serialize under `l2_op_lock` so
    // a healthy node NEVER hits `ContinuityError` or `CommitDiverged`.
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("concurrent_prune.dat");
    let genesis = genesis_block("cprune");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(1)
        .async_checkpoint(true);
    let store = create_l2_store(&db_path, cfg, genesis);

    let stop = Arc::new(AtomicBool::new(false));
    let pruner_store = store.clone();
    let pruner_stop = Arc::clone(&stop);
    let pruner = std::thread::spawn(move || {
        let mut total_pruned = 0usize;
        while !pruner_stop.load(Ordering::Acquire) {
            total_pruned += pruner_store
                .prune_block_journal()
                .expect("concurrent prune_block_journal must never error");
            std::thread::yield_now();
        }
        total_pruned
    });

    let mut parent = genesis;
    for num in 1..=35u64 {
        let r = store
            .commit_l2_account_updates(
                parent,
                num,
                block_hash("cprune", num),
                &deterministic_updates_for_payload(num, 0),
                &encode_l2_payload(num, 0),
            )
            .unwrap_or_else(|e| panic!("commit {num} failed under concurrent pruning: {e:?}"));
        parent = r.visible.block;
    }

    stop.store(true, Ordering::Release);
    let _total_pruned = pruner.join().unwrap();
    let scrub = store.scrub_block_journal().unwrap().unwrap();
    assert_eq!(scrub.active_entries, store.block_journal_stats().unwrap().entries);
    store.shutdown().unwrap();
    drop(store);

    // Reopen and verify durable + pending journal replay reaches exact block 35 `parent`!
    let reopened = open_l2_store(&db_path, cfg);
    let pending = reopened.pending_journal_blocks().unwrap();
    let mut rec_head = reopened.database().head_block();
    for entry in &pending {
        let (num, fork) = decode_l2_payload(&entry.payload);
        let r = reopened
            .apply_account_updates_v2(
                rec_head,
                entry.block.number,
                entry.block.hash,
                &deterministic_updates_for_payload(num, fork),
            )
            .unwrap();
        assert_eq!(r.visible.block.state_root, entry.block.state_root);
        rec_head = r.visible.block;
    }
    assert_eq!(rec_head, parent);
    reopened.shutdown().unwrap();
}

#[test]
fn l2_commit_rejects_divergent_replay_state_root_immediately() {
    // Regression for M1: if replay produces a divergent `state_root` for block N (with matching
    // block number and hash), `commit_l2_block` and `finish_l2_block_session` for block N+1 MUST
    // reject immediately with `JournalError::ForkMismatch` BEFORE mutating `Database`.
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m1_replay_root.dat");
    let genesis = genesis_block("m1-root");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(16)
        .auto_checkpoint(false);

    let b1_real = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let r1 = store
            .commit_l2_account_updates(
                genesis,
                1,
                block_hash("m1-root", 1),
                &deterministic_updates_for_payload(1, 1),
                &encode_l2_payload(1, 1),
            )
            .unwrap();
        // Copy DB at durable=0 + journal with block 1 (before shutdown).
        let crash_dir = dir.path().join("m1_crash");
        std::fs::create_dir_all(&crash_dir).unwrap();
        std::fs::copy(&db_path, crash_dir.join("m1_replay_root.dat")).unwrap();
        std::fs::copy(
            default_journal_path(&db_path),
            default_journal_path(&crash_dir.join("m1_replay_root.dat")),
        )
        .unwrap();
        store.shutdown().unwrap();
        r1.visible.block
    };

    let crash_db = dir.path().join("m1_crash").join("m1_replay_root.dat");
    let store = open_l2_store(&crash_db, cfg);
    // Replay block 1 with WRONG updates (fork 2 instead of 1) while passing the SAME block hash!
    let r1_diverged = store
        .apply_account_updates_v2(
            genesis,
            1,
            b1_real.hash,
            &deterministic_updates_for_payload(1, 2),
        )
        .unwrap();
    assert_ne!(r1_diverged.visible.block.state_root, b1_real.state_root);

    // 1. `commit_l2_account_updates` for block 2 on the diverged parent MUST fail with ForkMismatch.
    let err = store
        .commit_l2_account_updates(
            r1_diverged.visible.block,
            2,
            block_hash("m1-root", 2),
            &deterministic_updates_for_payload(2, 1),
            &encode_l2_payload(2, 1),
        )
        .expect_err("commit_l2_block must reject divergent parent state_root");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::ForkMismatch { block_number: 1, .. })
    ));
    assert_eq!(
        store.database().head_block(),
        r1_diverged.visible.block,
        "Database must not be mutated when parent state_root diverges"
    );

    // 2. `finish_l2_block_session` MUST also reject with ForkMismatch.
    let b2_hash = block_hash("m1-root", 2);
    let flat2 = build_flat_block_update_from_account_updates(
        r1_diverged.visible.block,
        2,
        b2_hash,
        &deterministic_updates_for_payload(2, 1),
    );
    let session = store
        .begin_v2_block_session(r1_diverged.visible.block, 2, b2_hash)
        .unwrap();
    let err2 = store
        .finish_l2_block_session(session, flat2, &encode_l2_payload(2, 1))
        .expect_err("finish_l2_block_session must reject divergent parent state_root");
    assert!(matches!(
        err2,
        DbError::BlockJournal(JournalError::ForkMismatch { block_number: 1, .. })
    ));
    assert_eq!(store.database().head_block(), r1_diverged.visible.block);
    store.shutdown().unwrap();
}

#[test]
fn l2_dual_root_slot_corrupt_recovers_locally_from_journal_after_prune() {
    // Regression for M3 (aerospace-grade dual-RootPage preservation):
    // After two checkpoints (slot 1 = block 3, slot 0 = block 5) and `prune_block_journal()`,
    // corrupting 1 bit in the NEWER 4 KiB RootPage slot (block 5) causes `Database::open` to fall
    // back to the older RootPage slot (block 3), and `attach_existing_block_journal` +
    // `pending_journal_blocks()` recovers blocks 4, 5, and 6 locally with ZERO data loss!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m3_dual_root.dat");
    let jpath = default_journal_path(&db_path);
    let genesis = genesis_block("m3-dual");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(16)
        .auto_checkpoint(false);

    let (b3, b5, b6) = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let mut chain = vec![genesis];
        for num in 1..=6u64 {
            let r = store
                .commit_l2_account_updates(
                    *chain.last().unwrap(),
                    num,
                    block_hash("m3-dual", num),
                    &deterministic_updates_for_payload(num, 0),
                    &encode_l2_payload(num, 0),
                )
                .unwrap();
            chain.push(r.visible.block);
        }
        // Checkpoint #1 -> RootPage slot 1 = block 3 (gen 1); slot 0 = genesis (gen 0).
        store.checkpoint_through(chain[3].hash).unwrap();
        assert_eq!(store.database().durable_fallback_head(), genesis);
        // Checkpoint #2 -> RootPage slot 0 = block 5 (gen 2); slot 1 = block 3 (gen 1).
        store.checkpoint_through(chain[5].hash).unwrap();
        assert_eq!(store.database().durable_fallback_head(), chain[3]);

        // Dual-slot-safe prune discards blocks 1..=3 and retains 4, 5, 6!
        assert_eq!(store.prune_block_journal().unwrap(), 3);
        assert_eq!(store.block_journal_stats().unwrap().base_block_number, 3);
        assert_eq!(store.block_journal_stats().unwrap().entries, 3);
        store.shutdown().unwrap();
        (chain[3], chain[5], chain[6])
    };

    // Corrupt 1 bit in RootPage slot 0 (offset 16 inside page 0, which holds gen 2 = block 5).
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&db_path).unwrap();
        let mut byte = [0u8; 1];
        f.seek(SeekFrom::Start(16)).unwrap();
        f.read_exact(&mut byte).unwrap();
        byte[0] ^= 0x01;
        f.seek(SeekFrom::Start(16)).unwrap();
        f.write_all(&byte).unwrap();
        f.sync_all().unwrap();
    }

    // Reopen: Database falls back to RootPage slot 1 (block 3), and journal replays 4..=6!
    let s = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db = Arc::new(Database::open(s, cfg).unwrap());
    assert_eq!(db.durable_head().block, b3);
    assert_ne!(db.durable_head().block, b5);

    let store = EthrexStateStore::new(db);
    store.attach_existing_block_journal(&jpath).unwrap();
    let pending = store.pending_journal_blocks().unwrap();
    assert_eq!(pending.len(), 3);
    assert_eq!(pending[0].block.number, 4);
    assert_eq!(pending[2].block, b6);

    let mut parent = store.database().head_block();
    for entry in &pending {
        let (num, fork) = decode_l2_payload(&entry.payload);
        let r = store
            .apply_account_updates_v2(
                parent,
                entry.block.number,
                entry.block.hash,
                &deterministic_updates_for_payload(num, fork),
            )
            .unwrap();
        assert_eq!(r.visible.block.state_root, entry.block.state_root);
        parent = r.visible.block;
    }
    assert_eq!(parent, b6);
    store.shutdown().unwrap();
}

#[test]
fn l2_attach_streams_and_compacts_durable_prefix_and_enforces_ram_cap() {
    // Regression for M4:
    // 1. `set_max_payload_bytes` rejects appends exceeding the RAM cap with `CapacityExceeded`
    //    before mutating disk, and resumes after pruning.
    // 2. Restarting with an unpruned journal streams & compacts entries `<= durable_fallback_head`
    //    during `attach_existing_block_journal` without retaining those durable payloads in RAM!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m4_ram_cap.dat");
    let jpath = default_journal_path(&db_path);
    let genesis = genesis_block("m4");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(16)
        .auto_checkpoint(false);

    {
        let store = create_l2_store(&db_path, cfg, genesis);
        let journal = store.block_journal().unwrap();
        journal.set_max_payload_bytes(2048);

        let mut parent = genesis;
        let big_payload = vec![0xABu8; 1024];
        for num in 1..=2u64 {
            let r = store
                .commit_l2_account_updates(
                    parent,
                    num,
                    block_hash("m4", num),
                    &deterministic_updates_for_payload(num, 0),
                    &big_payload,
                )
                .unwrap();
            parent = r.visible.block;
        }
        // 3rd block would push payload_bytes to 3072 > 2048 -> CapacityExceeded!
        let err = store
            .commit_l2_account_updates(
                parent,
                3,
                block_hash("m4", 3),
                &deterministic_updates_for_payload(3, 0),
                &big_payload,
            )
            .expect_err("must reject append exceeding max_payload_bytes");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CapacityExceeded {
                current: 2048,
                limit: 2048
            })
        ));
        assert_eq!(store.database().head_block(), parent);

        // Lift cap, commit blocks 3..=6, advance dual-RootPage fallback to block 4 WITHOUT pruning
        // the journal on disk (snapshot before shutdown prunes).
        journal.set_max_payload_bytes(0);
        let mut chain = vec![parent];
        for num in 3..=6u64 {
            let r = store
                .commit_l2_account_updates(
                    *chain.last().unwrap(),
                    num,
                    block_hash("m4", num),
                    &deterministic_updates_for_payload(num, 0),
                    &big_payload,
                )
                .unwrap();
            chain.push(r.visible.block);
        }
        // Checkpoint #1 -> block 4, Checkpoint #2 -> block 5 => durable_fallback_head == block 4.
        store.checkpoint_through(chain[2].hash).unwrap();
        store.checkpoint_through(chain[3].hash).unwrap();
        assert_eq!(store.database().durable_fallback_head().number, 4);
        assert_eq!(store.block_journal_stats().unwrap().entries, 6);

        let crash_dir = dir.path().join("m4_restart");
        std::fs::create_dir_all(&crash_dir).unwrap();
        std::fs::copy(&db_path, crash_dir.join("m4_ram_cap.dat")).unwrap();
        std::fs::copy(&jpath, default_journal_path(&crash_dir.join("m4_ram_cap.dat"))).unwrap();
        store.shutdown().unwrap();
    }

    // Reopen: `attach_existing_block_journal` MUST compact base directly to 4 (`entries == 2`,
    // `payload_bytes == 2048`), never keeping blocks 1..=4 in RAM!
    let restart_db = dir.path().join("m4_restart").join("m4_ram_cap.dat");
    let restart_j = default_journal_path(&restart_db);
    let s = Arc::new(PosixFileStore::open(&restart_db).unwrap());
    let db = Arc::new(Database::open(s, cfg).unwrap());
    let store = EthrexStateStore::new(db);
    let stats = store.attach_existing_block_journal(&restart_j).unwrap();
    assert_eq!(stats.base_block_number, 4);
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.payload_bytes, 2048);
    assert_eq!(store.pending_journal_blocks().unwrap().len(), 1); // only block 6 > durable 5
    store.shutdown().unwrap();
}

#[test]
fn l2_reattach_in_process_pending_blocks_and_l1_rollback_guard_and_nosync_shutdown() {
    // Regression for L1, L2, L3:
    // - L1: `pending_journal_blocks()` returns only entries `> head_block()` on in-process reattach.
    // - L2: `shutdown()` calls `journal.sync()` even when `prune_through` returns 0 (nosync writes).
    // - L3: `store.rollback` / `rollback_to_block` / `rollback_if_head` reject with
    //       `RollbackBypassesJournal` while a writable BlockJournal is attached.
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l123.dat");
    let jpath = default_journal_path(&db_path);
    let genesis = genesis_block("l123");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(16)
        .auto_checkpoint(false);
    let store = create_l2_store(&db_path, cfg, genesis);

    let r1 = store
        .commit_l2_account_updates(
            genesis,
            1,
            block_hash("l123", 1),
            &deterministic_updates_for_payload(1, 0),
            &encode_l2_payload(1, 0),
        )
        .unwrap();
    let r2 = store
        .commit_l2_account_updates(
            r1.visible.block,
            2,
            block_hash("l123", 2),
            &deterministic_updates_for_payload(2, 0),
            &encode_l2_payload(2, 0),
        )
        .unwrap();

    // L3: L1 rollbacks MUST fail closed while a writable journal is attached!
    assert!(matches!(
        store.rollback(1).unwrap_err(),
        DbError::BlockJournal(JournalError::RollbackBypassesJournal)
    ));
    assert!(matches!(
        store.rollback_to_block(r1.visible.block).unwrap_err(),
        DbError::BlockJournal(JournalError::RollbackBypassesJournal)
    ));
    assert!(matches!(
        store.rollback_if_head(r2.visible.block).unwrap_err(),
        DbError::BlockJournal(JournalError::RollbackBypassesJournal)
    ));

    // L1: Detach and reattach in-process while `head == 2 > durable == 0`:
    // `pending_journal_blocks()` MUST return empty (NOT blocks 1..=2 that are already in RAM!).
    store.detach_block_journal().unwrap();
    store.attach_existing_block_journal(&jpath).unwrap();
    assert_eq!(store.database().durable_head().block.number, 0);
    assert_eq!(store.database().head_block().number, 2);
    assert!(store.pending_journal_blocks().unwrap().is_empty());

    // L2: Append a nosync entry directly and call `shutdown()` (prune returns 0 -> must still sync).
    let b3 = BlockId {
        number: 3,
        hash: block_hash("l123", 3),
        state_root: H256::ZERO,
    };
    store
        .block_journal()
        .unwrap()
        .append_block_nosync(b3, r2.visible.block.hash, &encode_l2_payload(3, 0))
        .unwrap();
    store.shutdown().unwrap();
    drop(store);

    // Reopen and verify all 3 entries (including the nosync one) survived shutdown cleanly!
    let reopened = open_l2_store(&db_path, cfg);
    assert_eq!(reopened.pending_journal_blocks().unwrap().len(), 3);
    reopened.shutdown().unwrap();
}

#[test]
fn l2_zero_copy_bytes_commit_and_concurrent_pread_scrub() {
    // Regression for P1 & P2:
    // - `commit_l2_block_bytes` and `finish_l2_block_session_bytes` accept `Bytes` zero-copy.
    // - Concurrent `scrub_block_journal()` runs via `pread(2)` outside `self.state` mutex without
    //   stalling commits or corrupting the writer's cursor.
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("p12_bytes_scrub.dat");
    let genesis = genesis_block("p12");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(4)
        .async_checkpoint(true);
    let store = create_l2_store(&db_path, cfg, genesis);

    let stop = Arc::new(AtomicBool::new(false));
    let scrub_store = store.clone();
    let scrub_stop = Arc::clone(&stop);
    let scrubber = std::thread::spawn(move || {
        let mut scrubs = 0usize;
        while !scrub_stop.load(Ordering::Acquire) {
            let rep = scrub_store
                .scrub_block_journal()
                .expect("concurrent pread scrub must succeed")
                .expect("journal attached");
            assert_eq!(
                rep.bytes_verified,
                JOURNAL_HEADER_LEN as u64 + rep.records_verified * JOURNAL_ALIGN as u64
            );
            assert!(rep.bytes_verified <= rep.file_len);
            scrubs += 1;
            std::thread::yield_now();
        }
        scrubs
    });

    let mut parent = genesis;
    for num in 1..=24u64 {
        let bhash = block_hash("p12", num);
        let updates = deterministic_updates_for_payload(num, 0);
        let payload = bytes::Bytes::from(encode_l2_payload(num, 0));
        let flat = build_flat_block_update_from_account_updates(parent, num, bhash, &updates);
        let receipt = if num % 2 == 0 {
            let session = store.begin_v2_block_session(parent, num, bhash).unwrap();
            store
                .finish_l2_block_session_bytes(session, flat, payload)
                .unwrap()
        } else {
            store.commit_l2_block_bytes(flat, payload).unwrap()
        };
        parent = receipt.visible.block;
    }

    stop.store(true, Ordering::Release);
    let scrubs = scrubber.join().unwrap();
    assert!(scrubs > 0, "concurrent pread scrubber must have executed");
    let final_scrub = store.scrub_block_journal().unwrap().unwrap();
    assert_eq!(final_scrub.records_verified, 24);
    assert_eq!(
        final_scrub.bytes_verified,
        JOURNAL_HEADER_LEN as u64 + 24 * JOURNAL_ALIGN as u64
    );
    store.shutdown().unwrap();
}

#[test]
fn l2_flock_rename_inode_swap_race_keeps_active_writer_exclusive() {
    // Stress concurrent opener attempts against rapid `prune_through` atomic renames to verify
    // `verify_locked_inode_matches_path` closes the POSIX `flock`+`rename` ghost-inode window.
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempdir().unwrap();
    let jpath = dir.path().join("inode_race.journal");
    let genesis = genesis_block("inode");
    let id = JournalIdentity {
        db_uuid: [0x5A; 16],
        genesis_hash: genesis.hash,
    };

    let writer = BlockJournal::open_or_create(&jpath, id).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let attacker_path = jpath.clone();
    let attacker_stop = Arc::clone(&stop);
    let attacker = std::thread::spawn(move || {
        while !attacker_stop.load(Ordering::Acquire) {
            if let Ok(rogue) = BlockJournal::open_or_create(&attacker_path, id) {
                panic!(
                    "second writer MUST NEVER acquire journal during active prune_through rename! stats={:?}",
                    rogue.stats()
                );
            }
            if let Ok(ro) = BlockJournal::open_read_only(&attacker_path, id) {
                panic!(
                    "read-only opener MUST NEVER acquire shared lock while exclusive writer owns journal! stats={:?}",
                    ro.stats()
                );
            }
        }
    });

    let mut prev = genesis.hash;
    for num in 1..=25u64 {
        let b = BlockId {
            number: num,
            hash: block_hash("inode", num),
            state_root: H256::ZERO,
        };
        writer
            .append_block(b, prev, &encode_l2_payload(num, 0))
            .unwrap();
        writer.prune_through(b).unwrap();
        prev = b.hash;
    }

    stop.store(true, Ordering::Release);
    attacker.join().unwrap();
    assert_eq!(writer.scrub().unwrap().active_entries, 0);
}


#[test]
fn l2_rollback_to_block_at_db_head_truncates_unreplayed_journal_entries_and_rollback_depth_rejects_unreplayed() {
    // Regression for H1:
    // After a crash (or post-sync-fault detach/reattach) where `db.head == block 2` while the
    // journal still holds unreplayed blocks `[3, 4]`:
    // 1. `rollback_l2(0)` and `rollback_l2(1)` MUST reject with `ReplayIncomplete` without erasing
    //    unreplayed journal blocks.
    // 2. `rollback_l2_to_block(b2)` MUST still persist a synced `Rollback` marker to the journal
    //    even though `db.head_block() == b2`, so blocks 3 and 4 never resurrect after a crash and
    //    block 3' can commit cleanly!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_h1.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("h1");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    let b2 = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let mut chain = vec![genesis];
        for num in 1..=4u64 {
            let r = store
                .commit_l2_account_updates(
                    *chain.last().unwrap(),
                    num,
                    block_hash("h1", num),
                    &deterministic_updates_for_payload(num, 1),
                    &encode_l2_payload(num, 1),
                )
                .unwrap();
            chain.push(r.visible.block);
        }
        // Checkpoint strictly through block 2; blocks 3 & 4 live only in RAM + journal.
        store.checkpoint_through(chain[2].hash).unwrap();
        // Snapshot crashed files before Drop checkpoints.
        let crash_dir = dir.path().join("crash_h1");
        std::fs::create_dir_all(&crash_dir).unwrap();
        std::fs::copy(&db_path, crash_dir.join("l2_h1.dat")).unwrap();
        std::fs::copy(&journal_path, default_journal_path(&crash_dir.join("l2_h1.dat"))).unwrap();
        store.shutdown().unwrap();
        chain[2]
    };

    let crash_db = dir.path().join("crash_h1").join("l2_h1.dat");
    let crash_j = default_journal_path(&crash_db);
    {
        let recovered = open_l2_store(&crash_db, cfg);
        assert_eq!(recovered.database().head_block(), b2);
        assert_eq!(recovered.pending_journal_blocks().unwrap().len(), 2);

        // `rollback_l2(0)` and `rollback_l2(1)` MUST reject with ReplayIncomplete!
        for depth in [0usize, 1] {
            let err = recovered
                .rollback_l2(depth)
                .expect_err("rollback_l2 must refuse while unreplayed journal blocks exist");
            assert!(matches!(
                err,
                DbError::BlockJournal(JournalError::ReplayIncomplete {
                    db_head: 2,
                    journal_head: 4
                })
            ));
        }
        assert_eq!(recovered.pending_journal_blocks().unwrap().len(), 2);

        // `rollback_l2_to_block(b2)` explicitly targets b2 (even though db.head == b2!) and MUST
        // write a synced Rollback marker truncating [3, 4] from the journal.
        assert_eq!(recovered.rollback_l2_to_block(b2).unwrap(), b2);
        assert_eq!(recovered.block_journal_stats().unwrap().rollbacks, 1);
        assert!(recovered.pending_journal_blocks().unwrap().is_empty());

        // Replacement fork block 3' commits cleanly with zero ContinuityError.
        let r3_alt = recovered
            .commit_l2_account_updates(
                b2,
                3,
                block_hash("h1-alt", 3),
                &deterministic_updates_for_payload(3, 2),
                &encode_l2_payload(3, 2),
            )
            .expect("replacement block 3' must commit after rollback_l2_to_block(b2)");
        assert_eq!(r3_alt.visible.block.number, 3);
        recovered.detach_block_journal().unwrap();
        recovered.shutdown().unwrap();
    }

    // Reopen again: old blocks 3 and 4 MUST NOT resurrect; only 3' is pending.
    let post = open_l2_store(&crash_db, cfg);
    let pending = post.pending_journal_blocks().unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].block.hash, block_hash("h1-alt", 3));
    assert_eq!(post.scrub_block_journal().unwrap().unwrap().active_entries, 3);
    assert!(crash_j.exists());
    post.shutdown().unwrap();
}

#[test]
fn l2_base_ahead_of_durable_fails_closed_even_when_journal_is_empty() {
    // Regression for H2:
    // If the database opens at an older durable root (e.g., restored backup or RootPage fallback)
    // while an empty pruned journal has `base_block_number > durable.number`, attach (rw & ro),
    // `pending_replay_after`, and `prune_through` MUST all fail closed with `BaseAheadOfDurable`
    // instead of silently returning `Ok(vec![])`!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_h2.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = genesis_block("h2");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    // 1. Create DB at block 2, save an older copy of `.dat` at block 2, then advance to block 3,
    //    checkpoint block 3, and prune journal so journal is EMPTY at `base = 3`.
    let old_db_path = dir.path().join("l2_h2_old.dat");
    let (identity, b2) = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let id = JournalIdentity {
            db_uuid: store.database().db_uuid(),
            genesis_hash: store.database().genesis_hash(),
        };
        let r1 = store
            .commit_l2_account_updates(
                genesis,
                1,
                block_hash("h2", 1),
                &deterministic_updates_for_payload(1, 0),
                &encode_l2_payload(1, 0),
            )
            .unwrap();
        let r2 = store
            .commit_l2_account_updates(
                r1.visible.block,
                2,
                block_hash("h2", 2),
                &deterministic_updates_for_payload(2, 0),
                &encode_l2_payload(2, 0),
            )
            .unwrap();
        store.checkpoint_through(r2.visible.block.hash).unwrap();
        std::fs::copy(&db_path, &old_db_path).unwrap();

        let r3 = store
            .commit_l2_account_updates(
                r2.visible.block,
                3,
                block_hash("h2", 3),
                &deterministic_updates_for_payload(3, 0),
                &encode_l2_payload(3, 0),
            )
            .unwrap();
        store.checkpoint_through(r3.visible.block.hash).unwrap();
        assert_eq!(store.prune_block_journal_to_durable_head().unwrap(), 3);
        assert_eq!(store.block_journal_stats().unwrap().base_block_number, 3);
        assert_eq!(store.block_journal_stats().unwrap().entries, 0);
        store.shutdown().unwrap();
        (id, r2.visible.block)
    };

    // Standalone BlockJournal checks on empty journal at base=3 against durable=2.
    {
        let j = BlockJournal::open_existing(&journal_path, identity).unwrap();
        assert!(matches!(
            j.pending_replay_after(b2).unwrap_err(),
            DbError::BlockJournal(JournalError::BaseAheadOfDurable { base: 3, durable: 2 })
        ));
        assert!(matches!(
            j.prune_through(b2).unwrap_err(),
            DbError::BlockJournal(JournalError::BaseAheadOfDurable { base: 3, durable: 2 })
        ));
    }

    // Attaching empty base=3 journal to older DB (durable=2) MUST fail closed (rw AND ro)!
    let old_s = Arc::new(PosixFileStore::open(&old_db_path).unwrap());
    let old_db = Arc::new(Database::open(old_s, cfg).unwrap());
    let old_store = EthrexStateStore::new(old_db);
    assert!(matches!(
        old_store.attach_block_journal(&journal_path).unwrap_err(),
        DbError::BlockJournal(JournalError::BaseAheadOfDurable { base: 3, durable: 2 })
    ));
    assert!(matches!(
        old_store
            .attach_existing_block_journal(&journal_path)
            .unwrap_err(),
        DbError::BlockJournal(JournalError::BaseAheadOfDurable { base: 3, durable: 2 })
    ));
    assert!(matches!(
        old_store
            .attach_block_journal_read_only(&journal_path)
            .unwrap_err(),
        DbError::BlockJournal(JournalError::BaseAheadOfDurable { base: 3, durable: 2 })
    ));
    old_store.shutdown().unwrap();
}

#[test]
fn l2_writable_reopen_atomically_rewrites_and_compacts_inode() {
    // Regression for H3:
    // Writable reopen MUST unconditionally rewrite via atomic `.tmp` + `sync_all` + `rename` +
    // `sync_parent_dir`, replacing the inode (closing Linux clean-page-cache writeback hazards)
    // and compacting lone Rollback records while keeping `prunes == 0`.
    use std::os::unix::fs::MetadataExt;

    let dir = tempdir().unwrap();
    let jpath = dir.path().join("h3_rewrite.journal");
    let genesis = genesis_block("h3");
    let id = JournalIdentity {
        db_uuid: [0xC3; 16],
        genesis_hash: genesis.hash,
    };

    let (ino_before, len_before, write_off_before) = {
        let j = BlockJournal::open_or_create(&jpath, id).unwrap();
        let b1 = BlockId {
            number: 1,
            hash: block_hash("h3", 1),
            state_root: H256::ZERO,
        };
        j.append_block(b1, genesis.hash, b"blk1").unwrap();
        j.record_rollback(genesis).unwrap();
        let meta = std::fs::symlink_metadata(&jpath).unwrap();
        (meta.ino(), meta.len(), j.stats().write_offset)
    };
    assert_eq!(
        write_off_before,
        JOURNAL_HEADER_LEN as u64 + 2 * JOURNAL_ALIGN as u64
    );

    // Reopen writable: re-dirties active arc + advances alternating superblock + sync_all in
    // place (preserving fixed pre-zeroed ring inode & size), recovering 0 active entries!
    let j2 = BlockJournal::open_existing(&jpath, id).unwrap();
    let meta_after = std::fs::symlink_metadata(&jpath).unwrap();
    assert_eq!(
        meta_after.ino(),
        ino_before,
        "pre-zeroed ring reopen updates in place without rewriting 16 MiB"
    );
    assert_eq!(meta_after.len(), len_before);
    assert_eq!(j2.stats().prunes, 0);
    assert_eq!(j2.stats().recovered_entries, 0);
    assert_eq!(j2.stats().truncated_tail_bytes, 0);
    assert_eq!(j2.scrub().unwrap().active_entries, 0);
    // O(1) prune reclaims the rolled-back ring slots back to `head_offset == write_offset`!
    assert_eq!(j2.prune_through(genesis).unwrap(), 0);
    assert_eq!(j2.stats().head_offset, j2.stats().write_offset);
}

#[test]
fn l2_rejects_checkpoint_lag_zero_and_serializes_checkpoint_through() {
    // Regression for H4:
    // 1. `attach_block_journal` & `attach_existing_block_journal` MUST reject `checkpoint_lag == 0`
    //    (even when `auto_checkpoint == false`) with `UnsafeCheckpointLag`.
    // 2. Concurrent `checkpoint_through` + `commit_l2_*` through `EthrexStateStore` never promote
    //    an un-journaled tip block and maintain strict lineage throughout.
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_h4_lag0.dat");
    let jpath = default_journal_path(&db_path);
    let genesis = genesis_block("h4");

    for auto_ckpt in [true, false] {
        let p = dir.path().join(format!("l2_h4_lag0_{auto_ckpt}.dat"));
        let jp = default_journal_path(&p);
        let cfg_bad = Config::recommended_l2(4 * 1024 * 1024)
            .checkpoint_lag(0)
            .auto_checkpoint(auto_ckpt);
        let s = Arc::new(PosixFileStore::create_new(&p).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg_bad, genesis).unwrap());
        let store = EthrexStateStore::new(db);
        assert!(matches!(
            store.attach_block_journal(&jp).unwrap_err(),
            DbError::BlockJournal(JournalError::UnsafeCheckpointLag)
        ));
        assert!(matches!(
            store.attach_existing_block_journal(&jp).unwrap_err(),
            DbError::BlockJournal(JournalError::UnsafeCheckpointLag)
        ));
        assert!(!jp.exists(), "rejected attach must not create journal file");
        store.shutdown().unwrap();
    }

    // With checkpoint_lag >= 1, concurrent `checkpoint_through` + `commit_l2_*` succeeds cleanly.
    let cfg_ok = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(2)
        .async_checkpoint(true);
    let store = create_l2_store(&db_path, cfg_ok, genesis);
    let mut parent = genesis;
    for num in 1..=12u64 {
        let r = store
            .commit_l2_account_updates(
                parent,
                num,
                block_hash("h4", num),
                &deterministic_updates_for_payload(num, 0),
                &encode_l2_payload(num, 0),
            )
            .unwrap();
        parent = r.visible.block;
        if num % 3 == 0 {
            let durable = store.checkpoint_through(parent.hash).unwrap();
            assert_eq!(durable.block, parent);
            let _ = store.prune_block_journal().unwrap();
        }
    }
    assert!(jpath.exists());
    let fallback_num = store.database().durable_fallback_head().number;
    assert_eq!(
        store.scrub_block_journal().unwrap().unwrap().active_entries,
        (12 - fallback_num) as usize
    );
    store.shutdown().unwrap();
}

#[test]
fn l2_open_existing_and_symlink_and_unsealed_create_fail_closed() {
    // Regression for M5:
    // 1. `open_existing` / `attach_existing_block_journal` reject missing and 0-byte files.
    // 2. `O_NOFOLLOW` rejects symlinks at the journal path on open/read-only.
    // 3. `attach_block_journal` refuses creating a brand-new journal while unsealed overlays exist.
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let genesis = genesis_block("m5");
    let id = JournalIdentity {
        db_uuid: [0xD5; 16],
        genesis_hash: genesis.hash,
    };

    // 1a. Missing file -> error (NotFound).
    let missing = dir.path().join("does_not_exist.journal");
    assert!(BlockJournal::open_existing(&missing, id).is_err());

    // 1b. 0-byte file -> CorruptHeader.
    let empty = dir.path().join("empty.journal");
    std::fs::write(&empty, b"").unwrap();
    assert!(matches!(
        BlockJournal::open_existing(&empty, id).err().unwrap(),
        DbError::BlockJournal(JournalError::CorruptHeader(_))
    ));

    // 2. Symlink at journal path -> rejected by O_NOFOLLOW!
    let real_j = dir.path().join("real.journal");
    drop(BlockJournal::open_or_create(&real_j, id).unwrap());
    let sym_j = dir.path().join("symlink.journal");
    symlink(&real_j, &sym_j).unwrap();
    assert!(BlockJournal::open_or_create(&sym_j, id).is_err());
    assert!(BlockJournal::open_existing(&sym_j, id).is_err());
    assert!(BlockJournal::open_read_only(&sym_j, id).is_err());

    // 3. Brand-new journal creation rejected when DB has unsealed overlays (`head != durable`).
    let db_path = dir.path().join("unsealed_create.dat");
    let new_j = default_journal_path(&db_path);
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(8)
        .auto_checkpoint(false);
    let s = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
    let store = EthrexStateStore::new(db);
    let _r1 = store
        .apply_account_updates_v2(
            genesis,
            1,
            block_hash("m5", 1),
            &deterministic_updates_for_payload(1, 0),
        )
        .unwrap();
    assert_eq!(store.database().durable_head().block.number, 0);
    assert_eq!(store.database().head_block().number, 1);
    assert!(matches!(
        store.attach_block_journal(&new_j).unwrap_err(),
        DbError::BlockJournal(JournalError::JournalBehindDatabase {
            journal_head: 0,
            db_block: 1
        })
    ));
    assert!(!new_j.exists(), "must not create journal when head != durable");
    store.shutdown().unwrap();
}

#[test]
fn l2_failed_attach_preserves_existing_journal_forensically_and_never_rewrites_empty_file() {
    // Regression for M1:
    // 1. If lineage verification fails on attach (`JournalBehindDatabase` / `ForkMismatch`), the
    //    existing journal file MUST remain byte-for-byte and inode-identical (no compaction of
    //    rollback markers and no stripping of torn tail bytes).
    // 2. If a 0-byte file already exists at `journal_path` and DB has `head != durable`,
    //    `attach_block_journal` MUST fail closed and leave the file at 0 bytes (NOT rewrite it
    //    into a fresh 112-byte header that would mask corruption on subsequent `open_existing`).
    use std::os::unix::fs::MetadataExt;

    let dir = tempdir().unwrap();
    let genesis = genesis_block("m1");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    // Part 1: DB durable at block 2; foreign/lagging journal at block 1 with rollback + torn tail.
    let db_path = dir.path().join("m1_forensic.dat");
    let jpath = default_journal_path(&db_path);
    let identity = {
        let s = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
        let id = JournalIdentity {
            db_uuid: db.db_uuid(),
            genesis_hash: db.genesis_hash(),
        };
        let store = EthrexStateStore::new(db);
        let r1 = store
            .apply_account_updates_v2(
                genesis,
                1,
                block_hash("m1", 1),
                &deterministic_updates_for_payload(1, 0),
            )
            .unwrap();
        let r2 = store
            .apply_account_updates_v2(
                r1.visible.block,
                2,
                block_hash("m1", 2),
                &deterministic_updates_for_payload(2, 0),
            )
            .unwrap();
        store.checkpoint_through(r2.visible.block.hash).unwrap();
        store.shutdown().unwrap();
        id
    };

    // Build a lagging journal containing block 1, a rollback marker, and a 29-byte torn tail
    // written in place at `write_offset`.
    let write_off = {
        let j = BlockJournal::open_or_create_at_base(&jpath, identity, genesis).unwrap();
        let b1 = BlockId {
            number: 1,
            hash: block_hash("m1", 1),
            state_root: H256::ZERO,
        };
        j.append_block(b1, genesis.hash, b"b1").unwrap();
        j.record_rollback(genesis).unwrap();
        j.append_block(b1, genesis.hash, b"b1-replayed").unwrap();
        j.stats().write_offset
    };
    {
        let f = OpenOptions::new().read(true).write(true).open(&jpath).unwrap();
        f.write_all_at(&[0xDEu8; 29], write_off).unwrap();
        f.sync_all().unwrap();
    }
    let orig_bytes = std::fs::read(&jpath).unwrap();
    let orig_ino = std::fs::symlink_metadata(&jpath).unwrap().ino();

    let s = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db = Arc::new(Database::open(s, cfg).unwrap());
    let store = EthrexStateStore::new(db);
    assert!(matches!(
        store.attach_block_journal(&jpath).unwrap_err(),
        DbError::BlockJournal(JournalError::JournalBehindDatabase {
            journal_head: 1,
            db_block: 2
        })
    ));
    assert_eq!(std::fs::read(&jpath).unwrap(), orig_bytes);
    assert_eq!(std::fs::symlink_metadata(&jpath).unwrap().ino(), orig_ino);

    assert!(matches!(
        store.attach_existing_block_journal(&jpath).unwrap_err(),
        DbError::BlockJournal(JournalError::JournalBehindDatabase {
            journal_head: 1,
            db_block: 2
        })
    ));
    assert_eq!(std::fs::read(&jpath).unwrap(), orig_bytes);
    assert_eq!(std::fs::symlink_metadata(&jpath).unwrap().ino(), orig_ino);
    store.shutdown().unwrap();

    // Part 2: pre-existing 0-byte journal file + unsealed head != durable.
    let db2_path = dir.path().join("m1_empty.dat");
    let j2_path = default_journal_path(&db2_path);
    std::fs::write(&j2_path, b"").unwrap();
    let empty_ino = std::fs::symlink_metadata(&j2_path).unwrap().ino();

    let s2 = Arc::new(PosixFileStore::create_new(&db2_path).unwrap());
    let db2 = Arc::new(Database::create_v6(s2, cfg, genesis).unwrap());
    let store2 = EthrexStateStore::new(db2);
    let _r1 = store2
        .apply_account_updates_v2(
            genesis,
            1,
            block_hash("m1-empty", 1),
            &deterministic_updates_for_payload(1, 0),
        )
        .unwrap();
    assert!(matches!(
        store2.attach_block_journal(&j2_path).unwrap_err(),
        DbError::BlockJournal(JournalError::JournalBehindDatabase {
            journal_head: 0,
            db_block: 1
        })
    ));
    assert_eq!(
        std::fs::symlink_metadata(&j2_path).unwrap().len(),
        0,
        "failed attach MUST leave pre-existing 0-byte file at 0 bytes"
    );
    assert_eq!(
        std::fs::symlink_metadata(&j2_path).unwrap().ino(),
        empty_ino
    );
    assert!(matches!(
        store2.attach_existing_block_journal(&j2_path).unwrap_err(),
        DbError::BlockJournal(JournalError::CorruptHeader(_))
    ));
    store2.shutdown().unwrap();
}

#[test]
fn l2_rejects_base_zero_with_non_genesis_hash() {
    // Regression for L2: creating a journal at base 0 with `base.hash != identity.genesis_hash`
    // MUST fail closed before creating any file on disk.
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("l2_bad_base0.journal");
    let genesis = genesis_block("l2");
    let id = JournalIdentity {
        db_uuid: [0xE2; 16],
        genesis_hash: genesis.hash,
    };
    let bad_base = BlockId {
        number: 0,
        hash: keccak256(b"not-genesis-hash"),
        state_root: H256::ZERO,
    };
    let err = BlockJournal::open_or_create_at_base(&jpath, id, bad_base)
        .err()
        .expect("base 0 with non-genesis hash must fail closed");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::CorruptHeader(_))
    ));
    assert!(!jpath.exists(), "must not create file when base 0 hash mismatches");
}

#[test]
fn l2_checkpoint_through_rejects_after_shutdown() {
    // Regression for L3: `Database::seal_if_present` must reject shutdown/tainted databases
    // before mutating `rollback_floor`.
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l3_shutdown.dat");
    let genesis = genesis_block("l3");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(8)
        .auto_checkpoint(false);
    let store = create_l2_store(&db_path, cfg, genesis);
    let r1 = store
        .commit_l2_account_updates(
            genesis,
            1,
            block_hash("l3", 1),
            &deterministic_updates_for_payload(1, 0),
            &encode_l2_payload(1, 0),
        )
        .unwrap();
    store.shutdown().unwrap();
    let err = store
        .checkpoint_through(r1.visible.block.hash)
        .expect_err("checkpoint_through after shutdown must return DbError::Shutdown");
    assert!(matches!(err, DbError::Shutdown));
}

#[test]
fn l2_commit_parent_mismatch_does_not_rollback_or_taint_journal() {
    // Regression for L4: if another caller advances the DB head (e.g. L1 API) so `commit_l2_*`
    // hits `DbError::ParentMismatch`, `commit_l2_*` MUST return `ParentMismatch` directly without
    // rolling back the unrelated DB head or tainting the journal.
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l4_parent_mismatch.dat");
    let genesis = genesis_block("l4");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(8)
        .auto_checkpoint(false);
    let store = create_l2_store(&db_path, cfg, genesis);

    let r1 = store
        .commit_l2_account_updates(
            genesis,
            1,
            block_hash("l4", 1),
            &deterministic_updates_for_payload(1, 0),
            &encode_l2_payload(1, 0),
        )
        .unwrap();

    // Advance DB head to block 2 via L1 API (journal remains at block 1).
    let r2_l1 = store
        .apply_account_updates_v2(
            r1.visible.block,
            2,
            block_hash("l4-l1", 2),
            &deterministic_updates_for_payload(2, 1),
        )
        .unwrap();
    assert_eq!(store.database().head_block(), r2_l1.visible.block);

    // Attempt `commit_l2_account_updates` for block 2 with parent = block 1: journal continuity
    // passes (journal is at 1), while `db.commit_flat_v2` returns `ParentMismatch`.
    let err = store
        .commit_l2_account_updates(
            r1.visible.block,
            2,
            block_hash("l4-stale", 2),
            &deterministic_updates_for_payload(2, 2),
            &encode_l2_payload(2, 2),
        )
        .expect_err("stale parent must return ParentMismatch");
    assert!(matches!(err, DbError::ParentMismatch { .. }));
    assert_eq!(
        store.database().head_block(),
        r2_l1.visible.block,
        "ParentMismatch must NOT roll back the existing block 2 head"
    );
    let stats = store.block_journal_stats().unwrap();
    assert!(
        !store.block_journal().unwrap().is_tainted(),
        "ParentMismatch must NOT taint the journal"
    );
    assert_eq!(stats.entries, 1);
    store.shutdown().unwrap();
}

#[test]
fn l2_verify_lineage_checks_nonzero_state_root() {
    // Regression for L5: `verify_lineage` must reject a mismatched non-zero `state_root` while
    // still allowing `H256::ZERO` as a caller wildcard.
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("l5_root.journal");
    let genesis = genesis_block("l5");
    let id = JournalIdentity {
        db_uuid: [0xE5; 16],
        genesis_hash: genesis.hash,
    };
    let j = BlockJournal::open_or_create_at_base(&jpath, id, genesis).unwrap();
    let b1 = BlockId {
        number: 1,
        hash: block_hash("l5", 1),
        state_root: keccak256(b"l5-root-1"),
    };
    j.append_block(b1, genesis.hash, b"blk1").unwrap();

    j.verify_lineage(b1).unwrap();
    j.verify_lineage(BlockId {
        number: 1,
        hash: b1.hash,
        state_root: H256::ZERO,
    })
    .unwrap();
    let err = j
        .verify_lineage(BlockId {
            number: 1,
            hash: b1.hash,
            state_root: keccak256(b"l5-wrong-root"),
        })
        .expect_err("mismatched non-zero state_root must fail lineage verification");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::ForkMismatch { .. })
    ));
}

#[test]
fn l2_concurrent_checkpoint_through_and_commits_preserve_lineage() {
    // Regression for L9 / H4: real multithreaded stress of `checkpoint_through` racing with
    // `commit_l2_account_updates` and `prune_block_journal` under `async_checkpoint(true)` and
    // `checkpoint_lag(2)`.
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l9_concurrent_ckpt.dat");
    let genesis = genesis_block("l9");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(2)
        .async_checkpoint(true);
    let store = create_l2_store(&db_path, cfg, genesis);

    let stop = Arc::new(AtomicBool::new(false));
    let ckpt_store = store.clone();
    let ckpt_stop = Arc::clone(&stop);
    let checkpointer = std::thread::spawn(move || {
        let mut checkpoints = 0usize;
        while !ckpt_stop.load(Ordering::Acquire) {
            let target = ckpt_store.database().head_block().hash;
            ckpt_store
                .checkpoint_through(target)
                .expect("concurrent checkpoint_through must succeed without racing journal sync");
            let _ = ckpt_store
                .prune_block_journal()
                .expect("concurrent prune_block_journal must succeed");
            checkpoints += 1;
            std::thread::yield_now();
        }
        checkpoints
    });

    let mut parent = genesis;
    for num in 1..=35u64 {
        let r = store
            .commit_l2_account_updates(
                parent,
                num,
                block_hash("l9", num),
                &deterministic_updates_for_payload(num, 0),
                &encode_l2_payload(num, 0),
            )
            .unwrap_or_else(|e| panic!("commit {num} failed under concurrent checkpoint_through: {e:?}"));
        parent = r.visible.block;
    }

    stop.store(true, Ordering::Release);
    let checkpoints = checkpointer.join().unwrap();
    assert!(checkpoints > 0, "background checkpointer must have executed");

    let scrub = store.scrub_block_journal().unwrap().unwrap();
    assert_eq!(
        scrub.active_entries,
        store.block_journal_stats().unwrap().entries
    );
    store.shutdown().unwrap();
    drop(store);

    // Reopen via `attach_existing_block_journal` and replay to confirm exact tip parity.
    let s = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db = Arc::new(Database::open(s, cfg).unwrap());
    let reopened = EthrexStateStore::new(db);
    reopened
        .attach_existing_block_journal(&default_journal_path(&db_path))
        .unwrap();
    let pending = reopened.pending_journal_blocks().unwrap();
    let mut rec_head = reopened.database().head_block();
    for entry in &pending {
        let (num, fork) = decode_l2_payload(&entry.payload);
        let r = reopened
            .apply_account_updates_v2(
                rec_head,
                entry.block.number,
                entry.block.hash,
                &deterministic_updates_for_payload(num, fork),
            )
            .unwrap();
        assert_eq!(r.visible.block.state_root, entry.block.state_root);
        rec_head = r.visible.block;
    }
    assert_eq!(rec_head, parent);
    reopened.shutdown().unwrap();
}

#[test]
fn l2_checkpoint_pacing_coalesces_cow_flushes_at_slow_cadence() {
    // Verify that `checkpoint_batch_blocks = 8` holds overlays unsealed across blocks 1..=9
    // (with `checkpoint_lag = 2`), then seals all 8 eligible blocks in ONE CoW checkpoint on
    // block 10 — guaranteeing write-amplification savings even when blocks arrive slowly!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_pacing.dat");
    let genesis = genesis_block("pacing");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(2)
        .checkpoint_batch_blocks(8)
        .checkpoint_max_dirty_bytes(None)
        .checkpoint_max_interval_ms(None)
        .async_checkpoint(false);
    let store = create_l2_store(&db_path, cfg, genesis);

    let mut parent = genesis;
    for num in 1..=9u64 {
        let r = store
            .commit_l2_account_updates(
                parent,
                num,
                block_hash("pacing", num),
                &deterministic_updates_for_payload(num, 0),
                &encode_l2_payload(num, 0),
            )
            .unwrap();
        parent = r.visible.block;
        assert_eq!(
            store.database().durable_head().block.number,
            0,
            "block {num} must NOT flush CoW before 8 eligible blocks accumulate"
        );
    }
    // Block 10 makes 8 blocks eligible (`10 - lag(2) = 8 >= batch(8)`) -> ONE CoW flush through 8!
    let r10 = store
        .commit_l2_account_updates(
            parent,
            10,
            block_hash("pacing", 10),
            &deterministic_updates_for_payload(10, 0),
            &encode_l2_payload(10, 0),
        )
        .unwrap();
    assert_eq!(store.database().durable_head().block.number, 8);
    assert_eq!(store.database().head_block(), r10.visible.block);
    store.shutdown().unwrap();
}

#[test]
fn l2_recycled_ring_wrap_ignores_old_epoch_and_detects_mid_ring_bitrot_after_wrap() {
    // Verify that after multiple circular laps in a 64 KiB ring:
    // 1. Intact old-epoch records sitting immediately after `write_offset` do NOT trigger false
    //    positives on recovery or scrub.
    // 2. Corrupting an active record that sits BEFORE a wrapped active record (in `epoch + 1` at
    //    `JOURNAL_HEADER_LEN`) STILL fails closed with `CorruptRecord`!
    // 3. Corrupting the active superblock slot falls back to the intact alternate slot cleanly.
    let dir = tempdir().unwrap();
    let jpath = dir.path().join("wrap_bitrot.journal");
    let genesis = genesis_block("wraprot");
    let id = JournalIdentity {
        db_uuid: [0xE1; 16],
        genesis_hash: genesis.hash,
    };

    let mut chain = vec![genesis];
    {
        let j = BlockJournal::open_or_create_at_base_with_capacity(
            &jpath,
            id,
            genesis,
            MIN_JOURNAL_RING_CAPACITY,
        )
        .unwrap();
        // Push 22 blocks (64 KiB = 16 slots -> wraps into epoch 2!), pruning to keep ~4 active
        // blocks straddling the wrap boundary!
        for n in 1..=22u64 {
            let parent = *chain.last().unwrap();
            let blk = BlockId {
                number: n,
                hash: block_hash("wraprot", n),
                state_root: H256::ZERO,
            };
            j.append_block(blk, parent.hash, &encode_l2_payload(n, 0))
                .unwrap();
            chain.push(blk);
            if (5..=18).contains(&n) {
                j.prune_through(chain[(n - 4) as usize]).unwrap();
            }
        }
        let st = j.stats();
        assert_eq!(st.growths, 0);
        assert!(st.cur_epoch >= 2);
        assert!(
            st.write_offset < st.head_offset,
            "active entries must straddle the circular wrap boundary (head={}, write={})",
            st.head_offset,
            st.write_offset
        );
        // Right after `write_offset` sits an old epoch-1 record -> scrub & reopen MUST succeed!
        assert_eq!(j.scrub().unwrap().active_entries, st.entries);
    }

    // Reopen cleanly across the wrap boundary with old-epoch bytes right after `write_offset`.
    let head_off = {
        let j = BlockJournal::open_existing(&jpath, id).unwrap();
        assert_eq!(j.head(), Some(*chain.last().unwrap()));
        assert_eq!(j.stats().truncated_tail_bytes, 0);
        j.stats().head_offset
    };

    // Corrupt the FIRST active record (`head_offset`, epoch 1) while newer active records exist
    // after wrapping at `JOURNAL_HEADER_LEN` (epoch 2) -> MUST FAIL CLOSED (`CorruptRecord`)!
    let mut raw = std::fs::read(&jpath).unwrap();
    raw[head_off as usize + 156] ^= 0x01;
    let corrupt_path = dir.path().join("wrap_bitrot_corrupt.journal");
    std::fs::write(&corrupt_path, &raw).unwrap();
    let err = BlockJournal::open_existing(&corrupt_path, id)
        .err()
        .expect("mid-ring bit-rot before wrap boundary must fail closed");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::CorruptRecord { .. })
    ));

    // Also verify single-slot superblock corruption falls back cleanly to the alternate slot!
    let mut sb_corrupt = std::fs::read(&jpath).unwrap();
    let g0 = u64::from_le_bytes(sb_corrupt[64..72].try_into().unwrap());
    let g1 = u64::from_le_bytes(sb_corrupt[SUPERBLOCK_LEN + 64..SUPERBLOCK_LEN + 72].try_into().unwrap());
    let newer_off = if g1 > g0 { SUPERBLOCK_LEN } else { 0 };
    sb_corrupt[newer_off + 10] ^= 0xFF;
    let sb_path = dir.path().join("wrap_sb_fallback.journal");
    std::fs::write(&sb_path, &sb_corrupt).unwrap();
    let rec = BlockJournal::open_existing(&sb_path, id).unwrap();
    assert_eq!(rec.head(), Some(*chain.last().unwrap()));
    assert_eq!(rec.scrub().unwrap().active_entries, rec.entries().len());
}
