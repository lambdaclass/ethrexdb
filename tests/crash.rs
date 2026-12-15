use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::io::fault::TraceEvent;
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_TRIE_HASH,
    FaultInjectingMemoryStore, H256, InjectedFault, PathUpdate, SlotHash, StateDiff, U256,
    keccak256,
};

fn block_id(num: u64, root: H256) -> BlockId {
    BlockId {
        number: num,
        hash: keccak256(&num.to_le_bytes()),
        state_root: root,
    }
}

fn acct(i: u64) -> AccountHash {
    AccountHash(keccak256(&i.to_le_bytes()))
}

fn slot(i: u64) -> SlotHash {
    SlotHash(keccak256(&(i + 1000).to_le_bytes()))
}

fn build_diff(parent: BlockId, block: BlockId, seed: u64, count: u64) -> (StateDiff, BTreeMap<AccountHash, AccountState>) {
    let mut state_updates = Vec::new();
    let mut storage_updates = Vec::new();
    let mut expected = BTreeMap::new();
    for i in 0..count {
        let a = acct(i);
        let st = AccountState {
            nonce: seed * 100 + i,
            balance: U256::from_u64(seed * 1000 + i + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: ethrexdb::EMPTY_KECCAK_HASH,
        };
        expected.insert(a, st);
        state_updates.push(PathUpdate::FlatAccount {
            account: a,
            state: Some(st),
        });
        storage_updates.push((
            a,
            vec![PathUpdate::FlatStorage {
                slot: slot(i),
                value: Some(U256::from_u64(seed * 10_000 + i + 1)),
            }],
        ));
    }
    (
        StateDiff {
            parent,
            block,
            state_updates,
            storage_updates,
            wiped_storages: vec![],
        },
        expected,
    )
}

#[test]
fn exhaustive_root_sector_tears_and_every_commit_boundary() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, EMPTY_TRIE_HASH);
    let db = Database::create(
        store.clone(),
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();

    // Checkpoint generation 1 cleanly as the "old" durable state.
    let b1 = block_id(1, keccak256(b"r1"));
    let (diff1, model1) = build_diff(genesis, b1, 1, 80);
    db.commit_block(diff1).unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    // Enable history recording before generation 2 checkpoint!
    store.clear_history();
    store.set_record_history(true);

    let b2 = block_id(2, keccak256(b"r2"));
    let (diff2, model2) = build_diff(b1, b2, 2, 80);
    db.commit_block(diff2).unwrap();
    let durable2 = db.checkpoint_through(b2.hash).unwrap();
    assert_eq!(durable2.generation, 2);

    let history_len = store.history_len();
    assert!(history_len >= 4, "must record ordinary writes, sync1, root write, sync2");

    let mut root_write_idx = None;
    let mut final_sync_idx = None;
    for idx in 0..history_len {
        match store.history_event(idx) {
            TraceEvent::WritePage { page_id, .. } if page_id <= 1 => {
                root_write_idx = Some(idx);
            }
            TraceEvent::Sync { .. } => {
                final_sync_idx = Some(idx);
            }
            _ => {}
        }
    }
    let root_write_idx = root_write_idx.expect("root page write recorded");
    let final_sync_idx = final_sync_idx.expect("final sync recorded");

    // 1. Exhaustively test ALL 256 512-byte sector persistence masks (0x00..=0xFF)
    //    during the RootPage write!
    //    Note: Because RootPage's 192-byte header resides entirely inside sector 0 (bytes 0..512)
    //    and bytes 192..4096 are always zero, any mask with bit 0 set (`mask & 1 == 1`) persists
    //    a complete, CRC-valid gen 2 RootPage whose referenced ordinary pages already passed sync 1;
    //    any mask with bit 0 clear (`mask & 1 == 0`) leaves gen 0 in slot 0 so gen 1 wins!
    for mask in 0u8..=255 {
        let crashed = Arc::new(store.crash_at_history(root_write_idx, 0, Some(mask)));
        let reopened = Database::open(crashed, Config::default()).unwrap();
        let dur = reopened.durable_head();
        let snap = reopened.begin_read(At::Head).unwrap();
        let audit = reopened.audit_allocator().unwrap();
        assert_eq!(
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
            audit.next_id - 2
        );

        if (mask & 1) == 1 {
            assert_eq!(dur.generation, 2);
            assert_eq!(dur.block, b2);
            for (&a, &st) in &model2 {
                assert_eq!(snap.account(a).unwrap(), Some(st));
            }
        } else {
            assert_eq!(
                dur.generation, 1,
                "root sector mask 0x{mask:02x} without sector 0 must recover gen 1"
            );
            assert_eq!(dur.block, b1);
            for (&a, &st) in &model1 {
                assert_eq!(snap.account(a).unwrap(), Some(st));
            }
        }
    }

    // 1b. Sub-sector torn RootPage header check: tearing bytes 0..k before the last differing
    //     header byte (byte 184 = LSB of next_id) MUST fail CRC32C and fall back to generation 1!
    for torn_bytes in [1usize, 16, 20, 32, 64, 128, 168, 184] {
        let mut crashed_gen1 = store.crash_at_history(root_write_idx, 0, Some(0x00));
        let full_gen2 = store.crash_at_history(root_write_idx, 0, Some(0xff));
        // Overwrite only the first `torn_bytes` of slot 0 (gen 2) onto gen-1 media.
        let p0_old = ethrexdb::PageStore::read_pages(&crashed_gen1, &[0]).unwrap().outcomes.pop().unwrap().unwrap();
        let p0_new = ethrexdb::PageStore::read_pages(&full_gen2, &[0]).unwrap().outcomes.pop().unwrap().unwrap();
        let mut torn_page = (*p0_old).clone();
        torn_page.0[..torn_bytes].copy_from_slice(&p0_new.0[..torn_bytes]);
        assert_ne!(torn_page, *p0_new, "tear at {torn_bytes} must genuinely differ from complete gen 2");
        ethrexdb::PageStore::write_pages(&crashed_gen1, &[ethrexdb::WritePage { id: 0, data: &torn_page }]).unwrap();
        ethrexdb::PageStore::sync_data(&crashed_gen1).unwrap();
        crashed_gen1 = crashed_gen1.crash_drop_all_unsynced();

        let reopened = Database::open(Arc::new(crashed_gen1), Config::default()).unwrap();
        assert_eq!(
            reopened.durable_head().generation,
            1,
            "torn root prefix of {torn_bytes} bytes must fail CRC and fall back to gen 1"
        );
        assert_eq!(reopened.durable_head().block, b1);
    }

    // 2. Crash at EVERY recorded write/sync boundary with multiple seeded random sector drops!
    for idx in 0..history_len {
        for seed in 0..8u64 {
            let crashed = Arc::new(store.crash_at_history(idx, seed + idx as u64 * 17, None));
            let reopened = Database::open(crashed, Config::default()).unwrap();
            let dur = reopened.durable_head();
            let snap = reopened.begin_read(At::Head).unwrap();
            let audit = reopened.audit_allocator().unwrap();
            assert_eq!(
                audit.live_tree_pages
                    + audit.free_list_meta_pages
                    + audit.free_or_quarantined_pages,
                audit.next_id - 2
            );

            if idx == final_sync_idx {
                // After acknowledged sync 2 -> MUST recover generation 2!
                assert_eq!(dur.generation, 2);
                assert_eq!(dur.block, b2);
                for (&a, &st) in &model2 {
                    assert_eq!(snap.account(a).unwrap(), Some(st));
                }
            } else {
                // Before sync 2 -> MUST cleanly recover EITHER exact gen 1 OR exact gen 2!
                assert!(dur.generation == 1 || dur.generation == 2);
                let expected = if dur.generation == 1 {
                    assert_eq!(dur.block, b1);
                    &model1
                } else {
                    assert_eq!(dur.block, b2);
                    &model2
                };
                for (&a, &st) in expected {
                    assert_eq!(snap.account(a).unwrap(), Some(st));
                }
            }
        }
    }
}

#[test]
fn injected_write_enospc_short_write_and_sync_failures_preserve_durability() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, EMPTY_TRIE_HASH);
    let db = Database::create(
        store.clone(),
        Config {
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();

    let b1 = block_id(1, keccak256(b"ok1"));
    let (diff1, model1) = build_diff(genesis, b1, 1, 20);
    db.commit_block(diff1).unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    // Case A: ENOSPC during ordinary page write (before barrier 1) -> safe failure, DB remains intact
    let b2 = block_id(2, keccak256(b"fail2"));
    let (diff2, _) = build_diff(b1, b2, 2, 20);
    db.commit_block(diff2).unwrap();
    store.push_write_fault(Some(InjectedFault::NoSpace));
    assert!(db.checkpoint_through(b2.hash).is_err());

    // Dropping unsynced state and reopening MUST recover exact b1!
    let recovered_a = Arc::new(store.crash_drop_all_unsynced());
    let db_a = Database::open(recovered_a, Config::default()).unwrap();
    assert_eq!(db_a.durable_head().block, b1);
    let snap_a = db_a.begin_read(At::Head).unwrap();
    for (&a, &st) in &model1 {
        assert_eq!(snap_a.account(a).unwrap(), Some(st));
    }

    // Case B: ShortWrite tearing RootPage header (step 3, 128 of 192 header bytes) -> writer becomes tainted,
    // refuses further writes, and reopening rejects the torn CRC32C and cleanly falls back to b1!
    store.push_write_fault(None); // ordinary pages write succeeds
    store.push_write_fault(Some(InjectedFault::ShortWrite { bytes: 128 }));
    assert!(db.checkpoint_through(b2.hash).is_err());
    assert!(matches!(
        db.checkpoint_through(b2.hash),
        Err(DbError::WriterTainted)
    ));

    // Even if those 128 torn root header bytes hit disk, CRC32C rejects the torn root -> b1!
    let crashed_b = Arc::new(store.crash_with_filter(|_| true, true));
    let db_b = Database::open(crashed_b, Config::default()).unwrap();
    assert_eq!(db_b.durable_head().block, b1);
    assert!(db_b.audit_allocator().is_ok());

    // Case C: Sync 2 failure -> writer tainted; reopening recovers cleanly to either b1 or b2.
    let store_c = Arc::new(FaultInjectingMemoryStore::new());
    let db_c = Database::create(
        store_c.clone(),
        Config {
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();
    let (diff1_c, _) = build_diff(genesis, b1, 1, 10);
    db_c.commit_block(diff1_c).unwrap();
    store_c.push_sync_fault(None); // sync 1 succeeds
    store_c.push_sync_fault(Some(InjectedFault::IoError("EIO on sync 2".into())));
    assert!(db_c.checkpoint_through(b1.hash).is_err());
    assert!(matches!(
        db_c.checkpoint_through(b1.hash),
        Err(DbError::WriterTainted)
    ));
    let reopened_c =
        Database::open(Arc::new(store_c.crash_drop_all_unsynced()), Config::default()).unwrap();
    assert_eq!(reopened_c.durable_head().generation, 0);
}
