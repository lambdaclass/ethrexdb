//! TigerBeetle-inspired adversarial storage fault suite (`storage_checker` / VSR fault model):
//!
//! Proves `ethrexdb` detects real SSD/NVMe firmware corruption modes that **bypass plain CRC32C**:
//! 1. **Misdirected Write**: SSD writes valid-CRC page `P` onto wrong LBA `Q` -> MUST be caught via
//!    `PageRef` (`page_id`, `birth_generation`) identity verification!
//! 2. **Phantom / Lost Write**: SSD drops a write and leaves an older valid-CRC generation of page
//!    `P` on disk -> MUST be caught via `birth_generation` mismatch!
//! 3. **Zeroed / Firmware-Trimmed Page**: live page wiped to `0x00 * 4096` -> MUST be rejected!
//! 4. **Both Root Slots Corrupted**: MUST fail closed cleanly (never panic, never silently open empty)!
//! 5. **Nested Crash-During-Recovery Loop**: 12 consecutive crash -> reopen -> 1-block commit ->
//!    torn-root power-cut cycles proving zero page leaks & bit-exact Yellow Paper state roots!

use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::page::{KvPageView, PageKind, RootPage};
use ethrexdb::sim::oracle_state_root;
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    FaultInjectingMemoryStore, FlatBlockUpdate, H256, PageId, PageStore, SlotHash, U256, keccak256,
};

type AccountMap = BTreeMap<AccountHash, AccountState>;
type StorageMap = BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>;
type OracleWorld = (BlockId, AccountMap, StorageMap);

fn build_multi_page_v2_db() -> (Arc<FaultInjectingMemoryStore>, BlockId, AccountMap, StorageMap) {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tb-fault-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v2(
        store.clone(),
        Config {
            cache_bytes: 0,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    let mut oracle_accts = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    // Commit & checkpoint 3 generations so the tree has height >= 2 (multiple leaves & branches)
    // AND both alternating root slots hold valid generations!
    let mut parent = genesis;
    for blk in 1..=3u64 {
        let mut accts = Vec::new();
        let mut stor = Vec::new();
        for i in 0..40u64 {
            let a = AccountHash(keccak256(&(blk * 1000 + i).to_le_bytes()));
            let st = AccountState {
                nonce: blk + i,
                balance: U256::from_u64(blk * 10_000 + i + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            let s = SlotHash(keccak256(&(i + 500).to_le_bytes()));
            let v = U256::from_u64(blk * 777 + i + 1);
            oracle_accts.insert(a, st);
            oracle_slots.entry(a).or_default().insert(s, v);
            accts.push((a, Some(st)));
            stor.push((a, vec![(s, Some(v))]));
        }
        let bhash = keccak256(&format!("tb-blk-{blk}").into_bytes());
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: accts,
                storage: stor,
                wiped_storages: vec![],
            })
            .unwrap();
        assert_eq!(rec.state_root, oracle_state_root(&oracle_accts, &oracle_slots));
        db.checkpoint_through(bhash).unwrap();
        parent = rec.visible.block;
    }

    db.shutdown().unwrap();
    (store, parent, oracle_accts, oracle_slots)
}

fn collect_live_leaf_ids(store: &FaultInjectingMemoryStore) -> (RootPage, Vec<PageId>) {
    let r0 = RootPage::decode(
        &store.read_pages(&[0]).unwrap().outcomes.pop().unwrap().unwrap(),
        0,
    )
    .unwrap();
    let r1 = RootPage::decode(
        &store.read_pages(&[1]).unwrap().outcomes.pop().unwrap().unwrap(),
        1,
    )
    .unwrap();
    let root = if r0.generation >= r1.generation { r0 } else { r1 };
    let mut leaves = Vec::new();
    let mut stack = vec![root.physical_root.id];
    while let Some(pid) = stack.pop() {
        let raw = store.read_pages(&[pid]).unwrap().outcomes.pop().unwrap().unwrap();
        let view = KvPageView::decode(&raw, None, None, Some(root.next_id)).unwrap();
        if view.header.kind == PageKind::Branch {
            if view.header.aux_ref.id >= 2 {
                stack.push(view.header.aux_ref.id);
            }
            for (_, cr) in view.to_branch_entries() {
                stack.push(cr.id);
            }
        } else {
            leaves.push(pid);
        }
    }
    (root, leaves)
}

#[test]
fn tigerbeetle_misdirected_write_caught_despite_valid_crc32c() {
    let (store, _, _, _) = build_multi_page_v2_db();
    let (_root, leaves) = collect_live_leaf_ids(&store);
    assert!(
        leaves.len() >= 2,
        "need >= 2 live leaves to test misdirected write, got {}",
        leaves.len()
    );

    // Copy VALID-CRC leaf A onto leaf B's slot! CRC32C of the page itself is 100% VALID,
    // yet `PageRef` `(expected_id, expected_birth_generation)` MUST catch the misdirected write!
    let corrupted = Arc::new(store.crash_drop_all_unsynced());
    assert!(corrupted.inject_misdirected_write(leaves[0], leaves[1]));

    let detected = match Database::open(
        corrupted,
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
    ) {
        Err(_) => true,
        Ok(db) => {
            let v_err = db.verify_inline_merkle_v2().is_err();
            let a_err = db.audit_allocator().is_err();
            let _ = db.shutdown();
            v_err || a_err
        }
    };
    assert!(
        detected,
        "MISDIRECTED WRITE (leaf {} -> leaf {}) was NOT detected despite PageRef checks!",
        leaves[0], leaves[1]
    );
}

#[test]
fn tigerbeetle_phantom_lost_write_old_generation_page_caught() {
    let (store, _, _, _) = build_multi_page_v2_db();

    // Capture EVERY stable page at gen=3 (leaves + branches + physical root), then commit &
    // checkpoint enough multi-account mutations so retired pages exit quarantine
    // (`death_gen + 2 <= cur_gen`) and get REUSED at a higher generation with fresh contents —
    // then inject the OLD valid-CRC gen=3 image back onto disk!
    let (root3, _) = collect_live_leaf_ids(&store);
    let mut old_images: BTreeMap<PageId, [u8; 4096]> = BTreeMap::new();
    for pid in 2..root3.next_id {
        if let Some(img) = store.copy_stable_page(pid) {
            old_images.insert(pid, img);
        }
    }

    let db = Database::open(
        store.clone(),
        Config {
            cache_bytes: 0,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut parent = db.head_block();
    for blk in 4..=12u64 {
        let mut accounts = Vec::with_capacity(40);
        for k in 0..40u64 {
            let a = AccountHash(keccak256(&(blk * 10_000 + k).to_le_bytes()));
            let st = AccountState {
                nonce: blk,
                balance: U256::from_u64(blk * 12345 + k),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accounts.push((a, Some(st)));
        }
        let bhash = keccak256(&format!("tb-phantom-{blk}").into_bytes());
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts,
                storage: vec![],
                wiped_storages: vec![],
            })
            .unwrap();
        db.checkpoint_through(bhash).unwrap();
        parent = rec.visible.block;
    }
    db.shutdown().unwrap();
    drop(db);

    // Find ANY page ID from `old_images` that is now live at a NEWER birth_generation (> gen 3)!
    let (root_end, leaves_end) = collect_live_leaf_ids(&store);
    let mut reused_pid = None;
    for pid in std::iter::once(root_end.physical_root.id).chain(leaves_end) {
        if old_images.contains_key(&pid) {
            let raw = store.read_pages(&[pid]).unwrap().outcomes.pop().unwrap().unwrap();
            let view = KvPageView::decode(&raw, None, None, Some(root_end.next_id)).unwrap();
            if view.header.own_ref.birth_generation > root3.generation {
                reused_pid = Some(pid);
                break;
            }
        }
    }
    let pid = reused_pid.expect("expected at least one reused page ID across 9 checkpoints");
    let phantom_store = Arc::new(store.crash_drop_all_unsynced());
    assert!(phantom_store.inject_phantom_old_page(pid, &old_images[&pid]));

    // Opening / auditing MUST reject the stale valid-CRC page via birth_generation mismatch!
    let caught = match Database::open(
        phantom_store,
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
    ) {
        Err(_) => true,
        Ok(d) => {
            let v_err = d.verify_inline_merkle_v2().is_err();
            let a_err = d.audit_allocator().is_err();
            let _ = d.shutdown();
            v_err || a_err
        }
    };
    assert!(
        caught,
        "PHANTOM / LOST WRITE reverting reused page {pid} to gen 3 was NOT caught!"
    );
}

#[test]
fn tigerbeetle_zeroed_page_and_double_root_corruption_fail_closed() {
    let (store, _, _, _) = build_multi_page_v2_db();
    let (_root, leaves) = collect_live_leaf_ids(&store);

    // 1. Firmware TRIM zeroing a live leaf page -> MUST fail closed!
    let zero_store = Arc::new(store.crash_drop_all_unsynced());
    assert!(zero_store.zero_stable_page(leaves[0]));
    let caught_zero = match Database::open(
        zero_store,
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
    ) {
        Err(_) => true,
        Ok(d) => {
            let err = d.verify_inline_merkle_v2().is_err() || d.audit_allocator().is_err();
            let _ = d.shutdown();
            err
        }
    };
    assert!(caught_zero, "zeroed live page was NOT rejected!");

    // 2. BOTH RootPage slots corrupted -> MUST return Err (never panic, never open as empty genesis!)
    let both_bad = Arc::new(store.crash_drop_all_unsynced());
    assert!(both_bad.flip_stable_bit(0, 48, 3));
    assert!(both_bad.flip_stable_bit(1, 48, 3));
    assert!(
        Database::open(both_bad, Config::default()).is_err(),
        "corrupting BOTH RootPage slots MUST fail closed!"
    );
}

#[test]
fn tigerbeetle_nested_crash_during_recovery_12_consecutive_reboots() {
    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tb-nested-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v2(
        store.clone(),
        Config {
            cache_bytes: 64 * 1024,
            row_cache_bytes: 32 * 1024,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();
    db.shutdown().unwrap();
    drop(db);

    let mut oracle_by_hash: BTreeMap<H256, OracleWorld> = BTreeMap::new();
    oracle_by_hash.insert(genesis.hash, (genesis, BTreeMap::new(), BTreeMap::new()));

    // 12 back-to-back crash-during-recovery cycles: reopen -> commit 1..2 blocks -> checkpoint ->
    // crash immediately with random out-of-order NVMe sectors & torn root -> reopen & audit!
    for reboot in 1..=12u64 {
        let db = Database::open(
            store.clone(),
            Config {
                cache_bytes: if reboot % 2 == 0 { 0 } else { 64 * 1024 },
                row_cache_bytes: if reboot % 3 == 0 { 0 } else { 32 * 1024 },
                auto_checkpoint: false,
                async_checkpoint: false,
                ..Default::default()
            },
        )
        .unwrap();
        let dur = db.durable_head();
        let (exp_blk, mut accts, mut stors) = oracle_by_hash[&dur.block.hash].clone();
        assert_eq!(dur.block, exp_blk);
        assert_eq!(
            db.verify_inline_merkle_v2().unwrap(),
            oracle_state_root(&accts, &stors)
        );
        let audit = db.audit_allocator().unwrap();
        assert_eq!(
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
            audit.next_id - 2
        );

        let a = AccountHash(keccak256(&(reboot * 77).to_le_bytes()));
        let s = SlotHash(keccak256(&(reboot * 99).to_le_bytes()));
        let st = AccountState {
            nonce: reboot,
            balance: U256::from_u64(reboot * 5000 + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let v = U256::from_u64(reboot * 333 + 1);
        accts.insert(a, st);
        stors.entry(a).or_default().insert(s, v);

        let next_num = exp_blk.number + 1;
        let bhash = keccak256(&format!("tb-reboot-{reboot}-n{next_num}").into_bytes());
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: exp_blk,
                block_number: next_num,
                block_hash: bhash,
                accounts: vec![(a, Some(st))],
                storage: vec![(a, vec![(s, Some(v))])],
                wiped_storages: vec![],
            })
            .unwrap();
        assert_eq!(rec.state_root, oracle_state_root(&accts, &stors));
        oracle_by_hash.insert(bhash, (rec.visible.block, accts.clone(), stors.clone()));

        if reboot % 2 == 1 {
            db.checkpoint_through(bhash).unwrap();
        }
        // Pull the power plug right away!
        let next_store = Arc::new(store.crash_random_power_loss(0xC4A5_0000 + reboot, true));
        let _ = db.shutdown();
        store = next_store;
    }

    // Final reopen check
    let final_db = Database::open(store, Config::default()).unwrap();
    let dur = final_db.durable_head();
    let (_, exp_accts, exp_stors) = &oracle_by_hash[&dur.block.hash];
    assert_eq!(
        final_db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(exp_accts, exp_stors)
    );
    let snap = final_db.begin_read(At::Head).unwrap();
    for (&a, &st) in exp_accts {
        let mut want = st;
        want.storage_root = exp_stors
            .get(&a)
            .map_or(EMPTY_TRIE_HASH, ethrexdb::sim::oracle_storage_root);
        assert_eq!(snap.get_account_direct(a).unwrap(), Some(want));
    }
    drop(snap);
    final_db.shutdown().unwrap();
}
