#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use ethrexdb::codec::{FlatAccountRow, FlatStorageRow, StorageNodeRow};
use ethrexdb::diff::encode_mpt_leaf_rlp;
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, BulkRecord, Config, Database,
    DbError, DbKey, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FaultInjectingMemoryStore, InjectedFault,
    NibblePath, NodeKey, NodeValue, PAGE_SIZE, PathUpdate, PosixFileStore, SlotHash, StateDiff,
    U256, hash_address, hash_slot, keccak256,
};
use tempfile::tempdir;

fn make_account(idx: u64) -> (AccountHash, AccountState) {
    let mut addr = [0u8; 20];
    addr[..8].copy_from_slice(&idx.to_le_bytes());
    addr[8..16].copy_from_slice(b"BULKACCT");
    let acct = hash_address(&addr);
    let storage_root = if idx.is_multiple_of(3) {
        EMPTY_TRIE_HASH
    } else {
        keccak256(&idx.to_be_bytes())
    };
    let code_hash = if idx.is_multiple_of(2) {
        EMPTY_KECCAK_HASH
    } else {
        keccak256(&(idx ^ 0x55aa_1234).to_be_bytes())
    };
    let state = AccountState {
        nonce: idx * 7,
        balance: U256::from_u128((idx as u128) * 1_000_000_000_000 + 42),
        storage_root,
        code_hash,
    };
    (acct, state)
}

fn make_slot(acct_idx: u64, slot_idx: u64) -> (SlotHash, U256) {
    let mut raw = [0u8; 32];
    raw[..8].copy_from_slice(&acct_idx.to_le_bytes());
    raw[8..16].copy_from_slice(&slot_idx.to_le_bytes());
    raw[16..24].copy_from_slice(b"BULKSLOT");
    let slot = hash_slot(&raw);
    let val = U256::from_u128(((acct_idx as u128) << 64) | (slot_idx as u128) | 1);
    (slot, val)
}

fn make_node_rlp(seed: u64, suffix_nibbles: &[u8]) -> NodeValue {
    let mut payload = Vec::with_capacity(48);
    payload.extend_from_slice(&seed.to_be_bytes());
    payload.extend_from_slice(b"ethrexdb-bulk-node-payload-v02");
    let rlp = encode_mpt_leaf_rlp(suffix_nibbles, &payload);
    NodeValue::from_rlp(rlp).expect("valid leaf node rlp")
}

fn empty_genesis_block() -> BlockId {
    BlockId {
        number: 0,
        hash: keccak256(b"ethrexdb-bulk-empty-genesis"),
        state_root: EMPTY_TRIE_HASH,
    }
}

fn genesis_block() -> BlockId {
    BlockId {
        number: 0,
        hash: keccak256(b"ethrexdb-bulk-genesis"),
        state_root: keccak256(b"ethrexdb-bulk-genesis-root"),
    }
}

#[test]
fn bulk_load_empty_and_single_key_edge_cases() {
    let empty_genesis = empty_genesis_block();
    let genesis = genesis_block();

    // 1. Empty 0-key DB requires EMPTY_TRIE_HASH (and rejects non-empty root!)
    let store_bad_empty = Arc::new(FaultInjectingMemoryStore::new());
    let err_empty = Database::bulk_load(
        store_bad_empty,
        Config::default(),
        genesis,
        BulkConfig::default(),
        std::iter::empty::<std::result::Result<(DbKey, Vec<u8>), BulkError>>(),
    );
    assert!(matches!(
        err_empty,
        Err(DbError::Bulk(BulkError::NonEmptyRootForEmptyImport(_)))
    ));

    let store_empty = Arc::new(FaultInjectingMemoryStore::new());
    let (db_empty, stats_empty) = Database::bulk_load(
        store_empty.clone(),
        Config::default(),
        empty_genesis,
        BulkConfig::default(),
        std::iter::empty::<std::result::Result<(DbKey, Vec<u8>), BulkError>>(),
    )
    .expect("empty bulk load");
    assert_eq!(stats_empty.entries, 0);
    assert_eq!(stats_empty.tree_height, 1);
    assert_eq!(stats_empty.leaf_pages, 1);
    assert_eq!(stats_empty.branch_pages, 0);
    let audit = db_empty.audit_allocator().expect("audit empty bulk db");
    assert_eq!(audit.live_tree_pages, 1);
    assert_eq!(audit.total_entries, 0);
    assert_eq!(audit.next_id, 3);

    // Reopen empty DB cleanly after closing the first handle
    drop(db_empty);
    let reopened = Database::open(store_empty, Config::default()).expect("reopen empty bulk db");
    let snap = reopened.begin_read(At::Head).unwrap();
    assert_eq!(snap.account(make_account(0).0).unwrap(), None);

    // 2. Single-key DB
    let (acct0, st0) = make_account(1);
    let store_one = Arc::new(FaultInjectingMemoryStore::new());
    let (db_one, stats_one) = Database::bulk_load_records(
        store_one.clone(),
        Config::default(),
        genesis,
        BulkConfig::default(),
        vec![BulkRecord::FlatAccount {
            account: acct0,
            storage_generation: 1,
            state: st0,
        }],
    )
    .expect("single-key bulk load");
    assert_eq!(stats_one.entries, 1);
    assert_eq!(stats_one.tree_height, 1);
    assert_eq!(db_one.begin_read(At::Head).unwrap().account(acct0).unwrap(), Some(st0));
    let audit1 = db_one.audit_allocator().expect("audit single-key db");
    assert_eq!(audit1.total_entries, 1);
    assert_eq!(audit1.live_tree_pages, 1);
}

#[test]
fn bulk_load_matches_btreemap_and_random_insert_bit_for_bit_and_proves_high_fill() {
    let genesis = genesis_block();

    // Build realistic Ethereum dataset: accounts + storage slots + state nodes + storage nodes
    // Including exact-path multi-tag collisions (StateNode(A), FlatAccount(A), StorageNode(A, [])).
    let num_accounts = 1_500u64;
    let slots_per_acct = 8u64;

    let mut model_accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut model_slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();
    let mut model_state_nodes: BTreeMap<NibblePath, Bytes> = BTreeMap::new();
    let mut model_storage_nodes: BTreeMap<(AccountHash, NibblePath), Bytes> = BTreeMap::new();
    let mut sorted_raw: BTreeMap<DbKey, Vec<u8>> = BTreeMap::new();

    // Also build equivalent StateDiff for random-insertion Database::create comparison!
    let mut diff_state_updates = Vec::new();
    let mut diff_storage_updates = Vec::new();

    for a in 0..num_accounts {
        let (acct, mut st) = make_account(a);
        // When emitting a root storage MPT node at `[]` (tag 2, exact path `A`), align the
        // account's `storage_root` with the node's authenticated keccak256(rlp) hash!
        let root_storage_nv = if a.is_multiple_of(4) && st.storage_root != EMPTY_TRIE_HASH {
            let nv = make_node_rlp(a * 31 + 9, &[5, 6, 7]);
            st.storage_root = nv.hash;
            Some(nv)
        } else {
            None
        };
        model_accounts.insert(acct, st);
        let row = FlatAccountRow {
            storage_generation: 1,
            account: st,
        };
        sorted_raw.insert(DbKey::flat_account(acct), row.encode());
        diff_state_updates.push(PathUpdate::FlatAccount {
            account: acct,
            state: Some(st),
        });

        // Add state MPT nodes (some at exact account path to test equal-path tag ordering!)
        if a.is_multiple_of(5) {
            let p = if a.is_multiple_of(10) {
                NibblePath::from_account(acct)
            } else {
                NibblePath::from_account(acct).slice(0, ((a % 15) + 1) as usize)
            };
            let nv = make_node_rlp(a * 17 + 3, &[1, 2, 3, 4]);
            model_state_nodes.insert(p, nv.rlp.clone());
            sorted_raw.insert(DbKey::state_node(p).unwrap(), nv.encode());
            diff_state_updates.push(PathUpdate::Node {
                path: p,
                value: Some(nv.rlp),
            });
        }

        let mut acct_storage_updates = Vec::new();
        // Add storage MPT node at empty path `[]` (same packed path `A` as FlatAccount(A), tag 2!)
        if let Some(nv) = root_storage_nv {
            let empty_q = NibblePath::empty();
            model_storage_nodes.insert((acct, empty_q), nv.rlp.clone());
            let srow = StorageNodeRow {
                storage_generation: 1,
                node: nv.clone(),
            };
            sorted_raw.insert(DbKey::storage_node(acct, empty_q).unwrap(), srow.encode());
            let non_root_q = NibblePath::from_nibbles(&[(a & 0xf) as u8, ((a >> 4) & 0xf) as u8]).unwrap();
            let nv2 = make_node_rlp(a * 37 + 11, &[8, 9]);
            model_storage_nodes.insert((acct, non_root_q), nv2.rlp.clone());
            let srow2 = StorageNodeRow {
                storage_generation: 1,
                node: nv2.clone(),
            };
            sorted_raw.insert(DbKey::storage_node(acct, non_root_q).unwrap(), srow2.encode());
            acct_storage_updates.push(PathUpdate::Node {
                path: non_root_q,
                value: Some(nv2.rlp),
            });
        }

        for s in 0..slots_per_acct {
            let (slot, val) = make_slot(a, s);
            model_slots.insert((acct, slot), val);
            let frow = FlatStorageRow {
                storage_generation: 1,
                value: val,
            };
            sorted_raw.insert(DbKey::flat_storage(acct, slot), frow.encode().unwrap());
            acct_storage_updates.push(PathUpdate::FlatStorage {
                slot,
                value: Some(val),
            });
        }
        diff_storage_updates.push((acct, acct_storage_updates));
    }

    // 1. Bulk-load into a fresh POSIX store at 88% target fill.
    let dir = tempdir().unwrap();
    let bulk_path = dir.path().join("bulk.db");
    let rand_path = dir.path().join("random.db");

    let bulk_store = Arc::new(PosixFileStore::create_new(&bulk_path).unwrap());
    let (bulk_db, bulk_stats) = Database::bulk_load(
        bulk_store,
        Config::default(),
        genesis,
        BulkConfig::with_fill(0.88),
        sorted_raw
            .iter()
            .map(|(k, v)| Ok::<_, BulkError>((*k, v.clone()))),
    )
    .expect("bulk load succeeds");

    // 2. Random-insert the same dataset via Database::create (omitting synthetic root storage nodes).
    let rand_store = Arc::new(PosixFileStore::create_new(&rand_path).unwrap());
    let rand_diff = StateDiff {
        parent: genesis,
        block: genesis,
        state_updates: diff_state_updates,
        storage_updates: diff_storage_updates,
        wiped_storages: Vec::new(),
    };
    let rand_db = Database::create(rand_store, Config::default(), genesis, Some(rand_diff))
        .expect("random create succeeds");

    let bulk_tree = bulk_db.tree_stats().unwrap();
    let rand_tree = rand_db.tree_stats().unwrap();

    // Verify 100% allocator partition integrity on bulk-loaded DB.
    let audit = bulk_db.audit_allocator().expect("bulk allocator partition");
    assert_eq!(audit.total_entries, sorted_raw.len() as u64);
    assert_eq!(audit.live_tree_pages, bulk_stats.total_pages);
    assert_eq!(audit.free_list_meta_pages, 0);
    assert_eq!(audit.free_or_quarantined_pages, 0);
    assert_eq!(audit.next_id, bulk_stats.total_pages + 2);

    // Prove fill factor jump (~51% -> ~85–90%) and substantial file-size reduction!
    let bulk_file_bytes = std::fs::metadata(&bulk_path).unwrap().len();
    let rand_file_bytes = std::fs::metadata(&rand_path).unwrap().len();
    assert!(
        bulk_stats.leaf_fill_factor >= 0.84 && bulk_stats.leaf_fill_factor <= 0.92,
        "expected ~85-90% bulk leaf fill, got {:.2}%",
        bulk_stats.leaf_fill_factor * 100.0
    );
    assert!(
        bulk_tree.avg_fill_factor >= 0.84,
        "expected tree_stats avg fill >= 84%, got {:.2}%",
        bulk_tree.avg_fill_factor * 100.0
    );
    assert!(
        bulk_tree.avg_fill_factor > rand_tree.avg_fill_factor + 0.10,
        "expected bulk fill ({:.1}%) >> random fill ({:.1}%)",
        bulk_tree.avg_fill_factor * 100.0,
        rand_tree.avg_fill_factor * 100.0
    );
    assert!(
        bulk_file_bytes < rand_file_bytes,
        "expected bulk file ({bulk_file_bytes} B) smaller than random ({rand_file_bytes} B)"
    );
    assert!(bulk_tree.height <= rand_tree.height);

    // Verify bit-for-bit read equivalence: bulk DB == BTreeMap == random DB!
    let bulk_snap = bulk_db.begin_read(At::Head).unwrap();
    let rand_snap = rand_db.begin_read(At::Head).unwrap();

    let all_accts: Vec<AccountHash> = model_accounts.keys().copied().collect();
    let bulk_accts = bulk_snap.multi_get_accounts(&all_accts);
    let rand_accts = rand_snap.multi_get_accounts(&all_accts);
    for (i, &acct) in all_accts.iter().enumerate() {
        let exp = Some(model_accounts[&acct]);
        assert_eq!(bulk_accts[i].as_ref().unwrap(), &exp);
        assert_eq!(rand_accts[i].as_ref().unwrap(), &exp);
        if i.is_multiple_of(53) {
            assert_eq!(bulk_snap.account(acct).unwrap(), exp);
        }
    }

    let all_slots: Vec<(AccountHash, SlotHash)> = model_slots.keys().copied().collect();
    for chunk in all_slots.chunks(256) {
        let b_res = bulk_snap.multi_get_storage(chunk);
        let r_res = rand_snap.multi_get_storage(chunk);
        for (i, key) in chunk.iter().enumerate() {
            let exp = Some(model_slots[key]);
            assert_eq!(b_res[i].as_ref().unwrap(), &exp);
            assert_eq!(r_res[i].as_ref().unwrap(), &exp);
        }
    }

    let state_node_keys: Vec<NodeKey> = model_state_nodes.keys().map(|p| NodeKey::State(*p)).collect();
    let b_sn = bulk_snap.multi_get_trie_nodes(&state_node_keys);
    let r_sn = rand_snap.multi_get_trie_nodes(&state_node_keys);
    for (i, (p, exp_rlp)) in model_state_nodes.iter().enumerate() {
        assert_eq!(b_sn[i].as_ref().unwrap().as_ref(), Some(exp_rlp));
        assert_eq!(r_sn[i].as_ref().unwrap().as_ref(), Some(exp_rlp));
        if i.is_multiple_of(17) {
            assert_eq!(bulk_snap.trie_node(&NodeKey::State(*p)).unwrap().as_ref(), Some(exp_rlp));
        }
    }

    let storage_node_keys: Vec<NodeKey> = model_storage_nodes
        .keys()
        .map(|(a, p)| NodeKey::Storage {
            account: *a,
            path: *p,
        })
        .collect();
    let b_stn = bulk_snap.multi_get_trie_nodes(&storage_node_keys);
    for (i, ((_, _), exp_rlp)) in model_storage_nodes.iter().enumerate() {
        assert_eq!(b_stn[i].as_ref().unwrap().as_ref(), Some(exp_rlp));
    }

    // Close and reopen bulk DB from disk and verify identical reads.
    drop(bulk_snap);
    drop(bulk_db);
    let reopened = Database::open(
        Arc::new(PosixFileStore::open(&bulk_path).unwrap()),
        Config::default(),
    )
    .expect("reopen bulk db");
    let rsnap = reopened.begin_read(At::Head).unwrap();
    let sample_slots = &all_slots[..64];
    let re_res = rsnap.multi_get_storage(sample_slots);
    for (i, key) in sample_slots.iter().enumerate() {
        assert_eq!(re_res[i].as_ref().unwrap(), &Some(model_slots[key]));
    }
    assert_eq!(reopened.audit_allocator().unwrap().total_entries, sorted_raw.len() as u64);
}

#[test]
fn bulk_loaded_db_supports_live_commits_wipes_rollback_checkpoint_and_crash_recovery() {
    let genesis = genesis_block();
    let fault_store = Arc::new(FaultInjectingMemoryStore::new());

    // Build initial bulk-loaded state (200 accounts x 6 slots = 1,400 rows, multi-level tree).
    let mut raw: BTreeMap<DbKey, Vec<u8>> = BTreeMap::new();
    let mut accts = Vec::new();
    for a in 0..200u64 {
        let (acct, st) = make_account(a);
        accts.push((acct, st));
        raw.insert(
            DbKey::flat_account(acct),
            FlatAccountRow {
                storage_generation: 1,
                account: st,
            }
            .encode(),
        );
        for s in 0..6u64 {
            let (slot, val) = make_slot(a, s);
            raw.insert(
                DbKey::flat_storage(acct, slot),
                FlatStorageRow {
                    storage_generation: 1,
                    value: val,
                }
                .encode()
                .unwrap(),
            );
        }
    }

    let (db, stats) = Database::bulk_load(
        fault_store.clone(),
        Config {
            cache_bytes: 4 * 1024 * 1024,
            ring_capacity: 16,
            overlay_budget_bytes: 32 * 1024 * 1024,
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        BulkConfig::with_fill(0.88),
        raw.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk load into FaultInjectingMemoryStore");
    assert!(stats.tree_height >= 2);
    assert!(db.audit_allocator().is_ok());

    // Hold MVCC snapshot at genesis across subsequent writes & checkpoints.
    let snap_gen0 = db.begin_read(At::Head).unwrap();
    let (wiped_acct, mut wiped_state) = accts[10];
    let (slot0, orig_val0) = make_slot(10, 0);
    let (slot1, orig_val1) = make_slot(10, 1);
    assert_eq!(snap_gen0.storage(wiped_acct, slot0).unwrap(), Some(orig_val0));
    assert_eq!(snap_gen0.storage(wiped_acct, slot1).unwrap(), Some(orig_val1));

    // Block 1: wipe `wiped_acct` and rewrite only `slot0` with a new value!
    wiped_state.nonce += 1;
    let new_val0 = U256::from_u64(0xdead_beef);
    let b1 = BlockId {
        number: 1,
        hash: keccak256(b"bulk-b1"),
        state_root: keccak256(b"bulk-b1-root"),
    };
    db.commit_block(StateDiff {
        parent: genesis,
        block: b1,
        state_updates: vec![PathUpdate::FlatAccount {
            account: wiped_acct,
            state: Some(wiped_state),
        }],
        storage_updates: vec![(
            wiped_acct,
            vec![PathUpdate::FlatStorage {
                slot: slot0,
                value: Some(new_val0),
            }],
        )],
        wiped_storages: vec![wiped_acct],
    })
    .unwrap();

    // Block 2 (will be rolled back!)
    let b2 = BlockId {
        number: 2,
        hash: keccak256(b"bulk-b2-orphan"),
        state_root: keccak256(b"bulk-b2-root"),
    };
    db.commit_block(StateDiff {
        parent: b1,
        block: b2,
        state_updates: vec![PathUpdate::FlatAccount {
            account: accts[0].0,
            state: None, // delete account 0 on orphan fork
        }],
        storage_updates: Vec::new(),
        wiped_storages: vec![accts[0].0],
    })
    .unwrap();
    assert_eq!(db.begin_read(At::Head).unwrap().account(accts[0].0).unwrap(), None);

    // O(1) rollback block 2 -> account 0 restored, block 1 wipe still intact!
    assert_eq!(db.rollback(1).unwrap(), b1);
    let snap_b1 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap_b1.account(accts[0].0).unwrap(), Some(accts[0].1));
    assert_eq!(snap_b1.storage(wiped_acct, slot0).unwrap(), Some(new_val0));
    assert_eq!(snap_b1.storage(wiped_acct, slot1).unwrap(), None);

    // Durable checkpoint of Block 1 + verify allocator partition!
    let dur1 = db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(dur1.generation, 1);
    assert!(db.audit_allocator().is_ok());

    // Genesis snapshot STILL sees original pre-wipe values!
    assert_eq!(snap_gen0.storage(wiped_acct, slot0).unwrap(), Some(orig_val0));
    assert_eq!(snap_gen0.storage(wiped_acct, slot1).unwrap(), Some(orig_val1));
    drop(snap_gen0);

    // Block 2 (canonical) + simulate crash during RootPage write (torn sector mask)!
    let b2_canon = BlockId {
        number: 2,
        hash: keccak256(b"bulk-b2-canon"),
        state_root: keccak256(b"bulk-b2-canon-root"),
    };
    let (new_acct, new_state) = make_account(9999);
    db.commit_block(StateDiff {
        parent: b1,
        block: b2_canon,
        state_updates: vec![PathUpdate::FlatAccount {
            account: new_acct,
            state: Some(new_state),
        }],
        storage_updates: Vec::new(),
        wiped_storages: Vec::new(),
    })
    .unwrap();

    // Inject Sync-2 failure on Block 2 checkpoint (sync 1 succeeds, sync 2 fails), then simulate
    // torn-sector root crash and reopen!
    fault_store.push_sync_fault(None);
    fault_store.push_sync_fault(Some(InjectedFault::IoError("sync2-power-loss".into())));
    let ckpt_res = db.checkpoint_through(b2_canon.hash);
    assert!(ckpt_res.is_err());
    // Subsequent checkpoint must refuse due to writer taint.
    assert!(matches!(db.checkpoint_through(b2_canon.hash), Err(DbError::WriterTainted)));

    // Crash A: unsynced root slot 0 write dropped (power lost before sector 0 hits media) ->
    // recovers cleanly to b1 (slot 1, gen 1)!
    let crashed_prev = Arc::new(fault_store.crash_drop_all_unsynced());
    let rec_prev = Database::open(crashed_prev, Config::default()).expect("recover to b1");
    assert_eq!(rec_prev.durable_head().block, b1);
    let rec_snap = rec_prev.begin_read(At::Head).unwrap();
    assert_eq!(rec_snap.storage(wiped_acct, slot0).unwrap(), Some(new_val0));
    assert_eq!(rec_snap.storage(wiped_acct, slot1).unwrap(), None);
    assert_eq!(rec_snap.account(new_acct).unwrap(), None);
    assert!(rec_prev.audit_allocator().is_ok());

    // Crash B: sector 0 of slot 0 made it to media before power loss (Sync-2 failed after root
    // write landed) -> because Barrier 1 already flushed all b2 pages, recovers cleanly to b2_canon!
    let crashed_next = Arc::new(fault_store.crash_with_filter(|_| true, true));
    let rec_next = Database::open(crashed_next, Config::default()).expect("recover to b2_canon");
    assert_eq!(rec_next.durable_head().block, b2_canon);
    let rec_snap2 = rec_next.begin_read(At::Head).unwrap();
    assert_eq!(rec_snap2.account(new_acct).unwrap(), Some(new_state));
    assert_eq!(rec_snap2.storage(wiped_acct, slot0).unwrap(), Some(new_val0));
    assert_eq!(rec_snap2.storage(wiped_acct, slot1).unwrap(), None);
    assert!(rec_next.audit_allocator().is_ok());
}

#[test]
fn bulk_load_rejects_unsorted_duplicate_and_invalid_config() {
    let genesis = genesis_block();
    let (a0, st0) = make_account(1);
    let (a1, st1) = make_account(2);
    let (lo, hi) = if DbKey::flat_account(a0) < DbKey::flat_account(a1) {
        (DbKey::flat_account(a0), DbKey::flat_account(a1))
    } else {
        (DbKey::flat_account(a1), DbKey::flat_account(a0))
    };
    let v0 = FlatAccountRow {
        storage_generation: 1,
        account: st0,
    }
    .encode();
    let v1 = FlatAccountRow {
        storage_generation: 1,
        account: st1,
    }
    .encode();

    // Unsorted
    let s1 = Arc::new(FaultInjectingMemoryStore::new());
    let err = Database::bulk_load(
        s1,
        Config::default(),
        genesis,
        BulkConfig::default(),
        vec![Ok::<_, BulkError>((hi, v1.clone())), Ok((lo, v0.clone()))],
    );
    assert!(matches!(
        err,
        Err(DbError::Bulk(BulkError::KeysNotStrictlyIncreasing { .. }))
    ));

    // Duplicate
    let s2 = Arc::new(FaultInjectingMemoryStore::new());
    let err = Database::bulk_load(
        s2,
        Config::default(),
        genesis,
        BulkConfig::default(),
        vec![Ok::<_, BulkError>((lo, v0.clone())), Ok((lo, v0))],
    );
    assert!(matches!(
        err,
        Err(DbError::Bulk(BulkError::KeysNotStrictlyIncreasing { .. }))
    ));

    // Invalid fill factor
    let s3 = Arc::new(FaultInjectingMemoryStore::new());
    let err = Database::bulk_load(
        s3,
        Config::default(),
        genesis,
        BulkConfig {
            target_leaf_fill: 1.5,
            ..BulkConfig::default()
        },
        std::iter::empty::<std::result::Result<(DbKey, Vec<u8>), BulkError>>(),
    );
    assert!(matches!(
        err,
        Err(DbError::Bulk(BulkError::InvalidFillFactor(_)))
    ));

    // Entry too large for 4 KiB page
    let s4 = Arc::new(FaultInjectingMemoryStore::new());
    let err = Database::bulk_load(
        s4,
        Config::default(),
        genesis,
        BulkConfig::default(),
        vec![Ok::<_, BulkError>((lo, vec![0xaa; PAGE_SIZE]))],
    );
    assert!(matches!(
        err,
        Err(DbError::Bulk(BulkError::EntryTooLarge { .. }))
    ));

    // Malformed flat-account value (empty bytes) rejected during bulk load!
    let s5 = Arc::new(FaultInjectingMemoryStore::new());
    let err = Database::bulk_load(
        s5,
        Config::default(),
        genesis,
        BulkConfig::default(),
        vec![Ok::<_, BulkError>((lo, Vec::new()))],
    );
    assert!(matches!(err, Err(DbError::Bulk(BulkError::Codec(_)))));

    // Orphan storage row without preceding owner account rejected!
    let (slot0, val0) = make_slot(1, 0);
    let s6 = Arc::new(FaultInjectingMemoryStore::new());
    let err = Database::bulk_load(
        s6,
        Config::default(),
        genesis,
        BulkConfig::default(),
        vec![Ok::<_, BulkError>((
            DbKey::flat_storage(a0, slot0),
            FlatStorageRow {
                storage_generation: 1,
                value: val0,
            }
            .encode()
            .unwrap(),
        ))],
    );
    assert!(matches!(
        err,
        Err(DbError::Bulk(BulkError::OrphanStorageRow { .. }))
    ));

    // Storage generation mismatch with owner rejected!
    let s7 = Arc::new(FaultInjectingMemoryStore::new());
    let err = Database::bulk_load(
        s7,
        Config::default(),
        genesis,
        BulkConfig::default(),
        vec![
            Ok::<_, BulkError>((
                DbKey::flat_account(a0),
                FlatAccountRow {
                    storage_generation: 1,
                    account: st0,
                }
                .encode(),
            )),
            Ok((
                DbKey::flat_storage(a0, slot0),
                FlatStorageRow {
                    storage_generation: 2,
                    value: val0,
                }
                .encode()
                .unwrap(),
            )),
        ],
    );
    assert!(matches!(
        err,
        Err(DbError::Bulk(BulkError::StorageGenerationMismatch { .. }))
    ));
}
