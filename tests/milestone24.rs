#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::sync::Arc;
use std::thread;

use ethrexdb::merkle_v2::{MptChildRef, SubtreeSummary, V2DeepAnchorCache};
use ethrexdb::{
    AccountHash, AccountState, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, NibblePath, PosixFileStore, SlotHash, U256,
    keccak256,
};

fn synth_acct(i: u64) -> AccountHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&i.to_le_bytes());
    buf[8..].copy_from_slice(b"m24_acct");
    AccountHash(keccak256(&buf))
}

fn synth_slot(acct_i: u64, slot_i: u64) -> SlotHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&acct_i.to_le_bytes());
    buf[8..].copy_from_slice(&slot_i.to_le_bytes());
    SlotHash(keccak256(&buf))
}

fn synth_summary(seed: u64) -> SubtreeSummary {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&seed.to_le_bytes());
    SubtreeSummary::BranchAt {
        branch_path: ethrexdb::CompactPath::empty(),
        branch_ref: MptChildRef::Hash(keccak256(&buf)),
    }
}

fn prefix_d2(i: usize) -> NibblePath {
    let hi = ((i >> 4) & 0x0f) as u8;
    let lo = (i & 0x0f) as u8;
    NibblePath::from_nibbles(&[hi, lo]).expect("valid D=2 nibble path")
}

#[test]
fn milestone24_lockfree_upper_pin_snapshot_and_16_thread_reads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("m24_upper_pins.dat");

    // Bulk-load a Format v5 DB with 512 accounts x 40 slots = 20,480 slots so `FanOutPage`
    // (level >= 2) + 256 subtrees are populated.
    let mut accounts: Vec<BulkFlatAccount> = Vec::with_capacity(512);
    for a in 0..512u64 {
        let acct = synth_acct(a);
        let mut slots = Vec::with_capacity(40);
        for s in 0..40u64 {
            let slot = synth_slot(a, s);
            let val = U256::from_u64(1_000_000 + a * 100 + s);
            slots.push((slot, val));
        }
        slots.sort_unstable_by_key(|(s, _)| *s);
        let st = AccountState {
            nonce: a + 1,
            balance: U256::from_u64(10_000 + a),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accounts.push((acct, st, slots));
    }
    accounts.sort_unstable_by_key(|(a, _, _)| *a);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .row_cache_bytes(4 * 1024 * 1024);
    {
        let store = Arc::new(PosixFileStore::create_new(&path).expect("create posix store"));
        let (_db, _stats, _root) = Database::bulk_load_v5_streaming(
            store,
            cfg,
            1,
            H256::ZERO,
            BulkConfig::default(),
            accounts.clone().into_iter().map(Ok::<_, BulkError>),
        )
        .expect("bulk load v5");
    }

    // Reopen cold: `build_prefix_jump_table` fetches all <= 256 FanOutPage children in ONE shot
    // and populates the lock-free `UpperTreePinSnapshot` immediately!
    let store = Arc::new(PosixFileStore::open(&path).expect("reopen posix store"));
    let db = Arc::new(Database::open(store, cfg).expect("cold reopen v5"));
    assert!(
        db.upper_pin_snapshot_len() > 0,
        "cold reopen must populate lock-free UpperTreePinSnapshot for FanOutPage / L2+ pages"
    );
    let (jt_targets, _) = db.prefix_jump_table_info().expect("prefix jump table");
    assert!(jt_targets >= 256, "FanOutPage subtrees should be indexed");

    let expected = Arc::new(accounts);
    let mut handles = Vec::with_capacity(16);
    for tid in 0..16usize {
        let db_c = Arc::clone(&db);
        let exp_c = Arc::clone(&expected);
        handles.push(thread::spawn(move || {
            let snap = db_c.begin_read(At::Head).expect("begin_read head");
            // Exercise direct point reads & mixed batch reads concurrently across 16 threads.
            for iter in 0..8usize {
                let base = (tid * 32 + (iter % 2) * 7) % exp_c.len();
                let mut acct_batch = Vec::with_capacity(16);
                let mut slot_batch = Vec::with_capacity(32);
                for k in 0..16usize {
                    let idx = (base + k) % exp_c.len();
                    let (a, ref st, ref slots) = exp_c[idx];
                    let got_a = snap
                        .get_account_direct(a)
                        .expect("get_account_direct")
                        .expect("account exists");
                    assert_eq!(got_a.nonce, st.nonce);
                    assert_eq!(got_a.balance, st.balance);
                    let (s0, v0) = slots[k % slots.len()];
                    let got_s = snap
                        .get_storage_direct(a, s0)
                        .expect("get_storage_direct")
                        .expect("slot exists");
                    assert_eq!(got_s, v0.0);
                    acct_batch.push(a);
                    slot_batch.push((a, slots[(k + 1) % slots.len()].0));
                    slot_batch.push((a, slots[(k + 2) % slots.len()].0));
                }
                let (got_accts, got_slots) =
                    snap.multi_get_mixed_direct(&acct_batch, &slot_batch);
                assert_eq!(got_accts.len(), acct_batch.len());
                assert_eq!(got_slots.len(), slot_batch.len());
                for (i, got_a) in got_accts.iter().enumerate() {
                    let idx = (base + i) % exp_c.len();
                    assert_eq!(
                        got_a.as_ref().expect("acct ok").as_ref().unwrap().nonce,
                        exp_c[idx].1.nonce
                    );
                }
                for (i, got_s) in got_slots.iter().enumerate() {
                    let idx = (base + i / 2) % exp_c.len();
                    let slot_idx = (i / 2 + 1 + (i % 2)) % exp_c[idx].2.len();
                    assert_eq!(
                        got_s.as_ref().expect("slot ok").unwrap(),
                        exp_c[idx].2[slot_idx].1.0
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("reader thread");
    }

    let cstats = db.cache_stats();
    assert!(
        cstats.hits > 0,
        "StripedCounter must aggregate hits across all 16 threads"
    );
    let rstats = db.row_cache_stats();
    assert!(
        rstats.account_hits + rstats.storage_hits > 0,
        "HotRowCache StripedCounter must aggregate warm hits across all 16 threads"
    );
}

#[test]
fn milestone24_v2_deep_anchor_multi_gib_scaling_and_pinned_cap_soundness() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;

    // 1. Verify multi-GiB scaling tiers.
    let st_1g = V2DeepAnchorCache::new_for_cache_bytes(gib).unwrap().stats();
    assert_eq!(st_1g.d4_capacity, 65_536);
    assert_eq!(st_1g.d5_capacity, 131_072);
    assert_eq!(st_1g.storage_capacity, 131_072);
    assert_eq!(st_1g.max_deep_pinned_contracts, 48);
    assert_eq!(st_1g.max_pinned_entries, 32_768);

    let st_1500m = V2DeepAnchorCache::new_for_cache_bytes(1_536 * mib)
        .unwrap()
        .stats();
    assert_eq!(st_1500m.d5_capacity, 262_144);
    assert_eq!(st_1500m.storage_capacity, 262_144);
    assert_eq!(st_1500m.max_deep_pinned_contracts, 64);
    assert_eq!(st_1500m.max_pinned_entries, 65_536);

    let st_4g = V2DeepAnchorCache::new_for_cache_bytes(4 * gib)
        .unwrap()
        .stats();
    assert_eq!(st_4g.d5_capacity, 262_144);
    assert_eq!(st_4g.storage_capacity, 262_144);
    assert_eq!(st_4g.max_deep_pinned_contracts, 64);
    assert_eq!(st_4g.max_pinned_entries, 65_536);

    // 2. Verify hard `max_pinned_entries` cap enforcement, overflow routing to SIEVE,
    //    strict single-tier ownership, checkpoint updates, wipes, and 2-epoch MVCC isolation!
    let cap = 32usize;
    let ep1 = V2DeepAnchorCache::new_for_cache_bytes_with_pin_cap(256 * mib, cap)
        .expect("deep anchor cache");
    assert_eq!(ep1.stats().max_pinned_entries, cap);

    let hot_a = synth_acct(1);
    let hot_b = synth_acct(2);

    // Insert 64 D=2 anchors for `hot_a` and 64 D=2 anchors for `hot_b` (128 total > cap=32).
    // After 2 touches each contract promotes into `pinned`, filling `pinned_shards` to `cap=32`
    // and cleanly routing the remaining 96 entries into SIEVE (`storage_shards`)!
    for i in 0..64usize {
        ep1.insert_storage(hot_a, prefix_d2(i), 1, synth_summary(100 + i as u64));
        ep1.insert_storage(hot_b, prefix_d2(i), 1, synth_summary(200 + i as u64));
    }

    let st = ep1.stats();
    assert!(
        st.pinned_entries <= cap,
        "pinned_entries {} must never exceed max_pinned_entries {}",
        st.pinned_entries,
        cap
    );
    assert_eq!(st.pinned_entries, cap, "pinned tier should fill to cap");
    assert_eq!(
        st.pinned_entries + st.storage_entries,
        128,
        "strict single-tier ownership: every key must reside in EITHER pinned OR SIEVE, never both"
    );

    // Every single inserted key must be readable with exact summary.
    for i in 0..64usize {
        assert_eq!(
            ep1.get_storage(hot_a, prefix_d2(i)),
            Some((1, synth_summary(100 + i as u64)))
        );
        assert_eq!(
            ep1.get_storage(hot_b, prefix_d2(i)),
            Some((1, synth_summary(200 + i as u64)))
        );
    }

    // Advance epoch 1 -> 2: update one pinned key + one overflowed-to-SIEVE key on `hot_a`,
    // and SELFDESTRUCT-wipe `hot_b`!
    let mut wiped = HashSet::new();
    wiped.insert(hot_b);
    let updates = vec![
        (
            (
                hot_a,
                ethrexdb::CompactAnchorPrefix::from_nibble_path(&prefix_d2(5)).unwrap(),
            ),
            Some((2, synth_summary(9_005))),
        ),
        (
            (
                hot_a,
                ethrexdb::CompactAnchorPrefix::from_nibble_path(&prefix_d2(60)).unwrap(),
            ),
            Some((2, synth_summary(9_060))),
        ),
    ];
    let ep2 = ep1.clone_with_checkpoint_updates(&[], &[], &wiped, &updates);

    // Epoch 2 sees fresh updates (zero stale shadowing!) and None for wiped `hot_b`.
    assert_eq!(
        ep2.get_storage(hot_a, prefix_d2(5)),
        Some((2, synth_summary(9_005)))
    );
    assert_eq!(
        ep2.get_storage(hot_a, prefix_d2(60)),
        Some((2, synth_summary(9_060)))
    );
    assert_eq!(
        ep2.get_storage(hot_a, prefix_d2(10)),
        Some((1, synth_summary(110)))
    );
    for i in 0..64usize {
        assert_eq!(ep2.get_storage(hot_b, prefix_d2(i)), None);
    }

    // Epoch 1 (1 epoch behind) MUST still serve untouched `hot_a` keys (zero mid-block 0% cliff!)
    // while returning `None` for mutated keys `(hot_a, 5)`, `(hot_a, 60)` and wiped `hot_b`!
    assert_eq!(ep1.get_storage(hot_a, prefix_d2(5)), None);
    assert_eq!(ep1.get_storage(hot_a, prefix_d2(60)), None);
    assert_eq!(ep1.get_storage(hot_b, prefix_d2(0)), None);
    assert_eq!(
        ep1.get_storage(hot_a, prefix_d2(10)),
        Some((1, synth_summary(110)))
    );
    assert_eq!(
        ep1.get_storage(hot_a, prefix_d2(55)),
        Some((1, synth_summary(155)))
    );

    // After wiping `hot_b`, pinned entry slots were freed cleanly so new hot contracts can pin
    // without leaking `pinned_entry_count`!
    let st_after_wipe = ep2.stats();
    assert!(st_after_wipe.pinned_entries < cap);
    let hot_c = synth_acct(3);
    for i in 0..40usize {
        ep2.insert_storage(hot_c, prefix_d2(i), 1, synth_summary(300 + i as u64));
    }
    let st_final = ep2.stats();
    assert_eq!(st_final.pinned_entries, cap);
    assert_eq!(
        st_final.pinned_entries + st_final.storage_entries,
        64 + 40,
        "strict single-tier ownership must hold after wipe + refill"
    );
}
