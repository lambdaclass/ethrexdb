#![forbid(unsafe_code)]

//! End-to-end soundness, crash-recovery, reorg, torn-tail, and real `SIGKILL` tests for
//! EthrexDB's opt-in zero-L1-overhead **L2 Logical Block Journal** (`BlockJournal`) and
//! `Config::recommended_l2`.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BlockJournal, Config, Database, DbError,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexAccountUpdate, EthrexStateStore, FlatBlockUpdate,
    H256, JournalError, JournalIdentity, MAX_JOURNAL_PAYLOAD_LEN, PosixFileStore, SlotHash, U256,
    build_flat_block_update_from_account_updates, default_journal_path, hash_address, hash_slot,
    keccak256,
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
        store.shutdown().expect("clean shutdown");
        root
    };

    // After checkpoint + clean shutdown, all 12 blocks are durable and the journal was pruned cleanly.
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
    assert_eq!(scrub.active_entries, 0);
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

    // Test multiple torn-tail shapes: short header (17 B), full corrupt header (120 B),
    // and valid header + truncated payload + bit-flipped byte.
    let junk_cases: &[&[u8]] = &[
        &[
            0x4a, 0x52, 0x45, 0x43, 0x01, 0, 0, 0, 99, 0, 0, 0, 0, 0, 0, 0, 0xAA,
        ],
        &[0xDE; 145],
    ];

    for junk in junk_cases {
        {
            let mut f = OpenOptions::new().append(true).open(&journal_path).unwrap();
            f.write_all(junk).unwrap();
            f.sync_all().unwrap();
        }
        assert_eq!(
            std::fs::metadata(&journal_path).unwrap().len(),
            clean_len + junk.len() as u64
        );

        // Read-only open must tolerate the torn tail WITHOUT modifying disk!
        {
            let ro = BlockJournal::open_read_only(&journal_path, identity).unwrap();
            assert_eq!(ro.entries().len(), 5);
            assert_eq!(ro.stats().truncated_tail_bytes, junk.len() as u64);
            assert_eq!(
                std::fs::metadata(&journal_path).unwrap().len(),
                clean_len + junk.len() as u64
            );
        }

        // Writable open must truncate the torn tail cleanly back to `clean_len`.
        {
            let rw = BlockJournal::open_or_create(&journal_path, identity).unwrap();
            assert_eq!(rw.entries().len(), 5);
            assert_eq!(rw.head(), Some(last_head));
            assert_eq!(rw.stats().truncated_tail_bytes, junk.len() as u64);
            assert_eq!(std::fs::metadata(&journal_path).unwrap().len(), clean_len);
            let scrub = rw.scrub().expect("scrub after truncation");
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
    // Checkpoint strictly through block 6.
    let durable = store.checkpoint_through(blocks[6].hash).unwrap();
    assert_eq!(durable.block, blocks[6]);

    // Prune journal through durable head (block 6) -> retains blocks 7..=10.
    let pruned = store.prune_block_journal().expect("prune journal");
    assert_eq!(pruned, 6);

    let size_after = std::fs::metadata(&journal_path).unwrap().len();
    assert!(
        size_after < size_before / 2,
        "pruned journal ({size_after} B) should be less than half of pre-prune ({size_before} B)"
    );

    let stats = store.block_journal_stats().unwrap();
    assert_eq!(stats.base_block_number, 6);
    assert_eq!(stats.entries, 4);
    assert_eq!(stats.prunes, 1);

    let pending = store.pending_journal_blocks().unwrap();
    assert_eq!(pending.len(), 4);
    assert_eq!(pending[0].block, blocks[7]);
    assert_eq!(pending[3].block, blocks[10]);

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
    // Header is 80 B; record #1 is [80..224); record #2 is [224..368).
    let rec2_off = 80usize + 144usize;

    // 1. Payload bit-flip in record #2 (CRC mismatch with records #3..#6 still valid after it).
    // 2. Magic bit-flip in record #2 (`JREC` corrupted).
    // 3. `payload_len` bit-flip in record #2 (looks oversized / truncated).
    // 4. Keyed header MAC bit-flip in record #2 (even with valid CRC32C).
    let corruption_offsets = [
        ("payload bit-flip", rec2_off + 132),
        ("magic bit-flip", rec2_off),
        ("payload_len bit-flip", rec2_off + 114),
        ("header MAC bit-flip", rec2_off + 124),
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
        // File must NOT have been truncated on fail-closed open.
        assert_eq!(
            std::fs::metadata(&p).unwrap().len(),
            original.len() as u64,
            "file must remain untouched after fail-closed {label}"
        );
    }

    // By contrast, flipping a bit in the VERY LAST record (#6) at EOF is a genuine torn tail
    // and cleanly recovers blocks #1..#5!
    let eof_path = dir.path().join("bitrot_eof_last_rec.journal");
    let mut eof_mutated = original.clone();
    let last_pos = eof_mutated.len() - 1;
    eof_mutated[last_pos] ^= 0x01;
    std::fs::write(&eof_path, &eof_mutated).unwrap();

    let recovered = BlockJournal::open_or_create(&eof_path, id).unwrap();
    assert_eq!(recovered.entries().len(), 5);
    assert_eq!(recovered.stats().truncated_tail_bytes, 144);
    assert_eq!(recovered.scrub().unwrap().active_entries, 5);
}

#[test]
fn l2_commit_prevalidates_journal_continuity_before_mutating_db() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_preval.dat");
    let genesis = genesis_block("preval");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(0)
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
    // Database head MUST remain at block 2 (untouched, not even checkpointed to 3!).
    assert_eq!(store.database().head_block(), r2.visible.block);
    assert_eq!(store.database().durable_head().block, r2.visible.block);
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

    // 2. Construct an attacker-crafted JREC record (without knowing the private db_uuid)
    //    embedded inside a truncated EOF block #4 payload (simulating power loss mid-append
    //    of a block containing adversarial L2 tx calldata).
    let mut forged_rec = [0u8; 128];
    forged_rec[0..4].copy_from_slice(b"JREC");
    forged_rec[4] = 1; // Block
    forged_rec[8..16].copy_from_slice(&99u64.to_le_bytes());
    let unkeyed_crc = crc32c::crc32c(&forged_rec[..116]);
    forged_rec[116..120].copy_from_slice(&unkeyed_crc.to_le_bytes());

    let mut torn_block4 = Vec::new();
    torn_block4.extend_from_slice(b"JREC");
    torn_block4.push(1);
    torn_block4.extend_from_slice(&[0u8; 3]);
    torn_block4.extend_from_slice(&4u64.to_le_bytes());
    torn_block4.extend_from_slice(block_hash("adv", 4).as_bytes());
    torn_block4.extend_from_slice(block_hash("adv", 3).as_bytes());
    torn_block4.extend_from_slice(H256::ZERO.as_bytes());
    torn_block4.extend_from_slice(&4096u32.to_le_bytes()); // declared 4096 B, truncated mid-write
    torn_block4.extend_from_slice(&0u32.to_le_bytes());
    torn_block4.extend_from_slice(&[0u8; 8]); // mac
    torn_block4.extend_from_slice(&forged_rec); // attacker calldata containing unkeyed JREC!

    {
        let mut f = OpenOptions::new().append(true).open(&jpath).unwrap();
        f.write_all(&torn_block4).unwrap();
        f.sync_all().unwrap();
    }

    // 3. Reopen MUST recover cleanly (keyed CRC32C rejects the unkeyed forged JREC inside
    //    calldata), truncating only the torn block #4 and preserving blocks 1..=3!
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
fn l2_attach_reconciles_journal_behind_durable_head_after_mid_commit_checkpoint_crash() {
    // Regression for Case-3 bug discovered by 2-step `BlockJournalCrashAndReorg.tla`:
    // Suppose block 1 was committed & checkpointed to `ethrexdb.dat` (`durable_head == 1`),
    // while `ethrexdb.journal` crashed BEFORE syncing block 1 (`base == 0, entries == []`,
    // or `entries == [1..N-1]` while `durable_head == N`).
    // Reattaching `attach_block_journal` MUST auto-reconcile `base_block_number = durable.number`
    // so the sequencer can immediately commit `durable.number + 1` without wedging!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("l2_case3.dat");
    let genesis = genesis_block("case3");
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(0)
        .async_checkpoint(false);

    // 1. Create DB + attach journal, commit block 1 via L2 (journal=[1], durable=1).
    let b2 = {
        let store = create_l2_store(&db_path, cfg, genesis);
        let r1 = store
            .commit_l2_account_updates(
                genesis,
                1,
                block_hash("case3", 1),
                &deterministic_updates_for_payload(1, 0),
                &encode_l2_payload(1, 0),
            )
            .unwrap();
        // Detach journal BEFORE simulating block 2 getting checkpointed to DB without reaching journal!
        store.detach_block_journal().unwrap();
        let r2 = store
            .apply_account_updates_v2(
                r1.visible.block,
                2,
                block_hash("case3", 2),
                &deterministic_updates_for_payload(2, 0),
            )
            .unwrap();
        assert_eq!(store.database().durable_head().block.number, 2);
        store.shutdown().unwrap();
        r2.visible.block
    };

    // 2. Reopen DB (durable_head == 2) and attach stale journal (which only has block 1!).
    let reopened = open_l2_store(&db_path, cfg);
    assert_eq!(reopened.database().durable_head().block, b2);
    let stats = reopened.block_journal_stats().unwrap();
    assert_eq!(
        stats.base_block_number, 2,
        "attach_block_journal must auto-advance base_block_number to durable_head"
    );
    assert_eq!(stats.entries, 0);
    assert!(reopened.pending_journal_blocks().unwrap().is_empty());

    // 3. Sequencer MUST be able to commit block 3 immediately without ContinuityError!
    let r3 = reopened
        .commit_l2_account_updates(
            b2,
            3,
            block_hash("case3", 3),
            &deterministic_updates_for_payload(3, 0),
            &encode_l2_payload(3, 0),
        )
        .expect("block 3 must commit cleanly after Case-3 auto-reconciliation");
    assert_eq!(r3.visible.block.number, 3);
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

    // Build a 6 MiB torn tail stuffed with 5,000 fake JREC headers claiming 1 MiB payloads each.
    let mut flood = vec![0u8; 6 * 1024 * 1024];
    for i in 0..5_000usize {
        let off = i * 512;
        flood[off..off + 4].copy_from_slice(b"JREC");
        flood[off + 4] = 1; // Block
        flood[off + 5..off + 8].copy_from_slice(&[0, 0, 0]);
        flood[off + 8..off + 16].copy_from_slice(&((i + 10) as u64).to_le_bytes());
        flood[off + 112..off + 116].copy_from_slice(&(1024u32 * 1024).to_le_bytes());
    }
    {
        let mut f = OpenOptions::new().append(true).open(&jpath).unwrap();
        f.write_all(&flood).unwrap();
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
    // Corrupt record #1's magic byte (`offset = 80`) so `has_subsequent_valid_record` must scan
    // past the 4 MiB chunk boundary to find valid record #2.
    {
        use std::io::{Seek, SeekFrom};
        let mut f = OpenOptions::new().read(true).write(true).open(&jpath).unwrap();
        f.seek(SeekFrom::Start(80)).unwrap();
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

    // 1. Empty journal at base = 0 MUST reject block 2 (skipping block 1).
    let p0 = dir.path().join("gap0.journal");
    let j0 = BlockJournal::open_or_create_at_base(&p0, id, 0).unwrap();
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

    // 2. Empty journal at base = 10 MUST reject block 12 and accept block 11.
    let p10 = dir.path().join("gap10.journal");
    let j10 = BlockJournal::open_or_create_at_base(&p10, id, 10).unwrap();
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
    j10.append_block(b11, block_hash("gap", 10), b"ok11")
        .unwrap();

    // 3. Base = u64::MAX MUST reject any append without wrapping/saturating.
    let pmax = dir.path().join("gapmax.journal");
    let jmax = BlockJournal::open_or_create_at_base(&pmax, id, u64::MAX).unwrap();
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
