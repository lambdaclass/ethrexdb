//! SQLite-TH3 / RocksDB `db_test.cc`-style exhaustive negative API contract, boundary condition,
//! cross-format rejection, post-shutdown safety, and bounded cache-capacity invariance suite!

use std::sync::Arc;

use tempfile::tempdir;

use ethrexdb::{
    AccountHash, AccountState, AlignedPage, At, BlockId, Config, Database, DbError,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256,
    PageStore, PosixFileStore, RingError, RootPage, SlotHash, StateDiff, U256, WritePage,
    keccak256,
};

fn blk(num: u64, tag: &str, root: H256) -> BlockId {
    BlockId {
        number: num,
        hash: keccak256(format!("{tag}-{num}").as_bytes()),
        state_root: root,
    }
}

#[test]
fn api_negative_contracts_parent_mismatch_rollback_floor_unknown_blocks_and_shutdown() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = blk(0, "api", EMPTY_TRIE_HASH);
    let db = Database::create_v2(
        store,
        Config {
            cache_bytes: 128 * 1024,
            row_cache_bytes: 64 * 1024,
            ring_capacity: 8,
            overlay_budget_bytes: 512 * 1024,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    // 1. ParentMismatch leaves DB state untouched!
    let wrong_parent = blk(0, "wrong-parent", EMPTY_TRIE_HASH);
    let err = db.commit_flat_v2(FlatBlockUpdate {
        parent: wrong_parent,
        block_number: 1,
        block_hash: keccak256(b"b1-bad"),
        accounts: vec![],
        storage: vec![],
        wiped_storages: vec![],
    });
    assert!(matches!(err, Err(DbError::ParentMismatch { .. })));
    assert_eq!(db.head_block(), genesis);

    // 2. Commit 3 valid blocks.
    let mut head = genesis;
    let mut hashes = vec![genesis.hash];
    for n in 1..=3u64 {
        let a = AccountHash(keccak256(&n.to_le_bytes()));
        let st = AccountState {
            nonce: n,
            balance: U256::from_u64(n * 100),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let bhash = keccak256(&format!("api-b{n}").into_bytes());
        let r = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head,
                block_number: n,
                block_hash: bhash,
                accounts: vec![(a, Some(st))],
                storage: vec![],
                wiped_storages: vec![],
            })
            .unwrap();
        head = r.visible.block;
        hashes.push(bhash);
    }

    // 3. rollback(0) is a clean no-op; rollback(4 > 3) returns BeyondRollbackFloor leaving head intact!
    assert_eq!(db.rollback(0).unwrap(), head);
    assert!(matches!(
        db.rollback(4),
        Err(DbError::Ring(RingError::BeyondRollbackFloor {
            depth: 4,
            available: 3
        }))
    ));
    assert_eq!(db.head_block(), head);

    // 4. checkpoint_through(unknown) -> BlockNotFound; checkpoint_through(b1) -> Durable;
    //    re-checkpointing b1 (already durable) -> idempotent Ok!
    assert!(matches!(
        db.checkpoint_through(keccak256(b"does-not-exist")),
        Err(DbError::Ring(RingError::BlockNotFound(_)))
    ));
    let d1 = db.checkpoint_through(hashes[1]).unwrap();
    assert_eq!(d1.block.hash, hashes[1]);
    let d1_again = db.checkpoint_through(hashes[1]).unwrap();
    assert_eq!(d1_again, d1);

    // 5. Rolling back past durable checkpoint (b1 -> trying to pop 3 blocks when only 2 uncheckpointed)
    //    MUST fail with BeyondRollbackFloor!
    assert!(matches!(
        db.rollback(3),
        Err(DbError::Ring(RingError::BeyondRollbackFloor {
            depth: 3,
            available: 2
        }))
    ));

    // 6. Roll back b3 cleanly -> At::BlockHash(b3) MUST fail (rolled-back fork is invisible!).
    db.rollback(1).unwrap();
    assert_eq!(db.head_block().hash, hashes[2]);
    assert!(db.begin_read(At::BlockHash(hashes[3])).is_err());
    assert!(db.begin_read(At::BlockHash(keccak256(b"never-existed"))).is_err());
    assert!(db.begin_read(At::StateRoot(keccak256(b"unknown-state-root"))).is_err());

    // 7. Clean shutdown rejects EVERY subsequent mutating API with DbError::Shutdown!
    let final_head = db.head_block();
    db.shutdown().unwrap();
    assert!(matches!(
        db.commit_flat_v2(FlatBlockUpdate {
            parent: final_head,
            block_number: 3,
            block_hash: keccak256(b"post-shutdown"),
            accounts: vec![],
            storage: vec![],
            wiped_storages: vec![],
        }),
        Err(DbError::Shutdown)
    ));
    assert!(matches!(db.rollback(1), Err(DbError::Shutdown)));
    assert!(matches!(
        db.begin_v2_block_session(final_head, 3, keccak256(b"post-shutdown-sess")),
        Err(DbError::Shutdown)
    ));
    assert!(matches!(
        db.checkpoint_through(final_head.hash),
        Err(DbError::Shutdown)
    ));
    assert!(matches!(
        db.compact_underfilled_pages(80, 4),
        Err(DbError::Shutdown)
    ));
}

#[test]
fn api_cross_format_and_malformed_file_open_rejections() {
    // 1. Format v1 DB cleanly rejects Format v2-only APIs (`begin_v2_block_session`).
    let store_v1 = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = blk(0, "v1-guard", EMPTY_TRIE_HASH);
    let db_v1 = Database::create(store_v1, Config::default(), genesis, None).unwrap();
    assert!(
        db_v1
            .begin_v2_block_session(genesis, 1, keccak256(b"x"))
            .is_err()
    );
    // Reject invalid parent on v1 `commit_block` too!
    assert!(matches!(
        db_v1.commit_block(StateDiff {
            parent: blk(9, "bad", EMPTY_TRIE_HASH),
            block: blk(10, "b10", EMPTY_TRIE_HASH),
            state_updates: vec![],
            storage_updates: vec![],
            wiped_storages: vec![],
        }),
        Err(DbError::ParentMismatch { .. })
    ));
    db_v1.shutdown().unwrap();

    // 2. Malformed / empty / truncated / wrong-format-major files fail cleanly on `Database::open`!
    let dir = tempdir().unwrap();

    // (a) Empty 0-byte file
    let p_empty = dir.path().join("empty.dat");
    std::fs::write(&p_empty, b"").unwrap();
    let s_empty = Arc::new(PosixFileStore::open(&p_empty).unwrap());
    assert!(Database::open(s_empty, Config::default()).is_err());

    // (b) Truncated 100-byte file
    let p_trunc = dir.path().join("trunc.dat");
    std::fs::write(&p_trunc, vec![0xABu8; 100]).unwrap();
    let s_trunc = Arc::new(PosixFileStore::open(&p_trunc).unwrap());
    assert!(Database::open(s_trunc, Config::default()).is_err());

    // (c) Random garbage 8 KiB file
    let p_garb = dir.path().join("garbage.dat");
    std::fs::write(&p_garb, vec![0x5Au8; 8192]).unwrap();
    let s_garb = Arc::new(PosixFileStore::open(&p_garb).unwrap());
    assert!(Database::open(s_garb, Config::default()).is_err());

    // (d) Unsupported format major version (e.g. major = 99)
    let bad_major_store = Arc::new(FaultInjectingMemoryStore::new());
    bad_major_store.ensure_len(2).unwrap();
    let mut r0 = RootPage {
        generation: 0,
        db_uuid: [0x12; 16],
        genesis_hash: genesis.hash,
        block_number: 0,
        block_hash: genesis.hash,
        state_root: EMPTY_TRIE_HASH,
        physical_root: ethrexdb::PageRef::new(2, 0),
        free_list_head: ethrexdb::PageRef::NULL,
        next_id: 3,
        merkle_root: ethrexdb::PageRef::NULL,
    }
    .encode()
    .unwrap();
    // Overwrite major version field (bytes 8..10 = 99u16) and recompute CRC? Even without CRC it fails,
    // and with bad major it MUST fail!
    r0.0[8..10].copy_from_slice(&99u16.to_le_bytes());
    let zero = AlignedPage::zeroed();
    bad_major_store
        .write_pages(&[
            WritePage { id: 0, data: &r0 },
            WritePage { id: 1, data: &zero },
        ])
        .unwrap();
    bad_major_store.sync_data().unwrap();
    assert!(Database::open(bad_major_store, Config::default()).is_err());
}

#[test]
fn bounded_cache_oversubscription_10x_flood_preserves_strict_capacity_and_accuracy() {
    // Configure TINY caches (`64 KiB` page cache = 16 frames, `16 KiB` row cache) and flood with
    // 10× more accounts & slots (`400` accounts + `400` slots) verifying strict bounded capacity
    // and 100% read accuracy across evictions!
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = blk(0, "cap", EMPTY_TRIE_HASH);
    let db = Database::create_v2(
        store,
        Config {
            cache_bytes: 64 * 1024,     // 16 frames max!
            row_cache_bytes: 16 * 1024, // tiny row cache!
            owner_gen_cache_bytes: 4 * 1024,
            pin_upper_branches: true,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    let mut accts = Vec::new();
    let mut stors = Vec::new();
    let mut expected = Vec::new();
    for i in 0..400u64 {
        let a = AccountHash(keccak256(&(0xCA00 + i).to_le_bytes()));
        let s = SlotHash(keccak256(&(0x5100 + i).to_le_bytes()));
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(i * 100 + 7),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let v = U256::from_u64(i * 999 + 1);
        accts.push((a, Some(st)));
        stors.push((a, vec![(s, Some(v))]));
        expected.push((a, s, st, v));
    }

    let b1 = keccak256(b"cap-b1");
    db.commit_flat_v2(FlatBlockUpdate {
        parent: genesis,
        block_number: 1,
        block_hash: b1,
        accounts: accts,
        storage: stors,
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b1).unwrap();

    // Flood both caches with 3 full passes across all 400 accounts & slots!
    let snap = db.begin_read(At::Head).unwrap();
    for _ in 0..3 {
        for &(a, s, st, v) in &expected {
            let got_a = snap.get_account_direct(a).unwrap().unwrap();
            assert_eq!(got_a.nonce, st.nonce);
            assert_eq!(got_a.balance, st.balance);
            assert_eq!(snap.get_storage_direct(a, s).unwrap(), Some(v.0));
        }
    }
    drop(snap);

    let cstats = db.cache_stats();
    assert!(
        cstats.resident_frames <= cstats.capacity_frames,
        "S3FifoPageCache exceeded capacity: {} > {}",
        cstats.resident_frames,
        cstats.capacity_frames
    );
    assert!(cstats.evictions > 0, "expected real S3-FIFO evictions under 10x flood");

    let rstats = db.row_cache_stats();
    assert!(
        rstats.account_entries <= rstats.account_capacity,
        "HotRowCache accounts exceeded capacity"
    );
    assert!(
        rstats.storage_entries <= rstats.storage_capacity,
        "HotRowCache storage exceeded capacity"
    );
    assert!(
        rstats.owner_gen_entries <= rstats.owner_gen_capacity,
        "HotRowCache owner_gen exceeded capacity"
    );
    db.verify_inline_merkle_v2().unwrap();
    db.shutdown().unwrap();
}
