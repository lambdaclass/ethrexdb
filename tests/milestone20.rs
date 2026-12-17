#![forbid(unsafe_code)]

//! Milestone 20 Verification Suite (Zero Format v5 On-Disk Changes):
//! 1. Single-wave coalesced `multi_get_mixed_direct[_with_stats]` + `multi_get_accounts_direct`
//!    parity across Format v5 (`DataV5`), overlays, `SELFDESTRUCT`+recreate wipes, `.sflt` Ribbon
//!    empty-slot rejections, duplicates, and `HotRowCache` warming.
//! 2. Slot-guided `V2BlockCommitSession::prefetch_touched_with_slots[_owned]` warming BOTH
//!    `physical_root` leaves AND `merkle_root` `D = 4` `Tag 4` + `D = 0..=2` `Tag 5` anchors
//!    into `V2DeepAnchorCache` in ONE coalesced `merkle_root` `io_uring` wave during `exec`!

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use tempfile::tempdir;

use ethrexdb::codec::AccountState;
use ethrexdb::io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
use ethrexdb::io::uring::{IoUringDirectStore, RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH};
use ethrexdb::merkle_v2::{MptChildRef, SubtreeSummary, V2DeepAnchorCache};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, EthrexStateStore, FlatBlockUpdate, H256, NibblePath, PageStore, SlotHash,
    U256, keccak256,
};

fn hash_tag(tag: &[u8], i: u64) -> H256 {
    let mut buf = Vec::with_capacity(tag.len() + 8);
    buf.extend_from_slice(tag);
    buf.extend_from_slice(&i.to_le_bytes());
    keccak256(&buf)
}

fn slot_h(c: u64, s: u64) -> SlotHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&c.to_le_bytes());
    buf[8..].copy_from_slice(&s.to_le_bytes());
    SlotHash(keccak256(&buf))
}

fn make_account(nonce: u64, balance: u64, storage_root: H256) -> AccountState {
    AccountState {
        nonce,
        balance: U256::from_u64(balance),
        storage_root,
        code_hash: EMPTY_KECCAK_HASH,
    }
}

#[test]
fn milestone20_multi_get_mixed_direct_single_wave_and_overlay_sflt_parity() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m20_mixed_v5.dat");

    let mut accts: Vec<AccountHash> = Vec::with_capacity(400);
    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(400);
    for ci in 0..400u64 {
        let a = AccountHash(hash_tag(b"m20_mixed_acct", ci));
        accts.push(a);
        let nslots = if ci < 4 { 400 } else { 20 };
        let mut slots = Vec::with_capacity(nslots);
        for si in 0..nslots as u64 {
            slots.push((slot_h(ci, si), U256::from_u64(ci * 100_000 + si + 1)));
        }
        bulk.push((a, make_account(ci + 1, 10_000 + ci, EMPTY_TRIE_HASH), slots));
    }
    bulk.sort_unstable_by_key(|x| x.0);

    let cfg = Config {
        cache_bytes: 32 * 1024 * 1024,
        row_cache_bytes: 4 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let (adapter, _, _) = EthrexStateStore::bulk_load_v5_streaming_path(
        &db_path,
        cfg,
        1,
        hash_tag(b"m20_blk", 1),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<BulkFlatAccount, BulkError>),
    )
    .unwrap();
    assert!(adapter.is_format_v5());
    adapter.build_storage_filter_ribbon(4 * 1024 * 1024, 7).unwrap();

    // Commit an uncheckpointed overlay block with account edits, slot adds/deletes, and a
    // SELFDESTRUCT+recreate wipe on `accts[2]`!
    let parent = adapter.state_view(At::Head).unwrap().block();
    let wiped_acct = accts[2];
    let rec2 = adapter
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: hash_tag(b"m20_blk", 2),
            accounts: vec![
                (accts[0], Some(make_account(999, 777_777, EMPTY_TRIE_HASH))),
                (wiped_acct, Some(make_account(1, 55, EMPTY_TRIE_HASH))),
                (accts[5], None), // deleted account
            ],
            storage: vec![
                (
                    accts[0],
                    vec![
                        (slot_h(0, 0), Some(U256::from_u64(9_999_999))),
                        (slot_h(0, 1), None), // deleted slot
                        (slot_h(0, 9_999), Some(U256::from_u64(42))), // brand-new slot
                    ],
                ),
                (
                    wiped_acct,
                    vec![(slot_h(2, 0), Some(U256::from_u64(888)))], // post-wipe slot
                ),
            ],
            wiped_storages: vec![wiped_acct],
        })
        .unwrap();
    assert_eq!(rec2.visible.block.number, 2);

    // Build a large mixed batch (> 32 cold keys -> triggers single-wave collect+admit fast path!):
    // includes overlay hits, disk hits, deleted account, wiped/stale slots, .sflt absent slots,
    // shared owners between accounts & slots, and duplicates!
    let mut query_accts: Vec<AccountHash> = Vec::new();
    let mut query_slots: Vec<(AccountHash, SlotHash)> = Vec::new();
    for ci in 0..80u64 {
        query_accts.push(accts[ci as usize]);
    }
    // Duplicate + missing accounts.
    query_accts.push(accts[0]);
    query_accts.push(AccountHash(hash_tag(b"m20_missing_acct", 12345)));

    for ci in 0..80u64 {
        let a = accts[ci as usize];
        query_slots.push((a, slot_h(ci, 0)));
        query_slots.push((a, slot_h(ci, 1)));
        // Absent slot rejected by .sflt with 0 disk I/O!
        query_slots.push((a, slot_h(ci, 777_777)));
    }
    // Extra slots on accounts NOT in `query_accts` (exercises coalesced owner + slot fetch!).
    for ci in 100..150u64 {
        let a = accts[ci as usize];
        query_slots.push((a, slot_h(ci, 5)));
    }
    // New overlay slot + post-wipe live & stale slots.
    query_slots.push((accts[0], slot_h(0, 9_999)));
    query_slots.push((wiped_acct, slot_h(2, 0)));
    query_slots.push((wiped_acct, slot_h(2, 10))); // stale pre-wipe slot -> MUST be None!
    query_slots.push((accts[5], slot_h(5, 0))); // deleted owner -> MUST be None!

    let view = adapter.state_view(At::Head).unwrap();
    let (got_accts, got_slots, cold_stats) =
        view.multi_get_mixed_direct_with_stats(&query_accts, &query_slots);
    assert_eq!(got_accts.len(), query_accts.len());
    assert_eq!(got_slots.len(), query_slots.len());
    assert!(
        cold_stats.dependent_rounds <= 2,
        "expected single-wave coalesced mixed read, got {} rounds",
        cold_stats.dependent_rounds
    );

    // Bit-for-bit parity against individual direct typed lookups!
    for (i, &a) in query_accts.iter().enumerate() {
        let exp = view.get_account_direct(a).unwrap();
        assert_eq!(
            got_accts[i].as_ref().unwrap(),
            &exp,
            "multi_get_mixed_direct account mismatch at idx {i}"
        );
    }
    for (i, &(a, s)) in query_slots.iter().enumerate() {
        let exp = view.get_storage_direct(a, s).unwrap();
        assert_eq!(
            got_slots[i].as_ref().unwrap(),
            &exp,
            "multi_get_mixed_direct storage mismatch at idx {i}"
        );
    }
    // Verify wiped stale slot & deleted owner strictly returned None!
    assert_eq!(got_slots[got_slots.len() - 2].as_ref().unwrap(), &None);
    assert_eq!(got_slots[got_slots.len() - 1].as_ref().unwrap(), &None);

    // Second warm call MUST hit HotRowCache / S3FifoPageCache with ZERO disk page fetches!
    let (warm_accts, warm_slots, warm_stats) =
        view.multi_get_mixed_direct_with_stats(&query_accts, &query_slots);
    assert_eq!(warm_stats.pages_fetched, 0, "warm mixed batch hit disk!");
    assert_eq!(
        warm_accts
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>(),
        got_accts
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        warm_slots
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>(),
        got_slots
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
    );

    // Also verify `multi_get_accounts_direct` parity.
    let direct_accts = view.multi_get_accounts_direct(&query_accts);
    for (i, &a) in query_accts.iter().enumerate() {
        assert_eq!(
            direct_accts[i].as_ref().unwrap(),
            &view.get_account_direct(a).unwrap()
        );
    }

    drop(view);
    adapter.shutdown().unwrap();
}

#[test]
fn milestone20_slot_guided_merkle_root_anchor_warming_populates_d4_and_d0_to_d2() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m20_anchor_warm_v5.dat");

    // Create a Format v5 DB with:
    // - 300 accounts sharing a 3-nibble prefix `0xabc` -> guarantees `D = 3` splits into `D = 4` `Tag 4` anchors!
    // - 2 mega-contracts with 2,500 slots each -> guarantees `D = 0`, `D = 1`, and `D = 2` `Tag 5` anchors!
    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(302);
    let mut dense_accts: Vec<AccountHash> = Vec::with_capacity(300);
    for i in 0..300u64 {
        let mut raw = hash_tag(b"m20_d4_acct", i).0;
        raw[0] = 0xab;
        raw[1] = (raw[1] & 0x0f) | 0xc0; // force prefix `0xabc`
        let a = AccountHash(H256(raw));
        dense_accts.push(a);
        bulk.push((a, make_account(1, 1_000 + i, EMPTY_TRIE_HASH), Vec::new()));
    }

    let mut mega_accts = Vec::new();
    let mut mega_sample_slots: Vec<(AccountHash, SlotHash)> = Vec::new();
    for m in 0..2u64 {
        let mut raw = hash_tag(b"m20_mega", m).0;
        raw[0] = 0xab;
        raw[1] = (raw[1] & 0x0f) | 0xc0;
        let a = AccountHash(H256(raw));
        mega_accts.push(a);
        let mut slots = Vec::with_capacity(2_500);
        for si in 0..2_500u64 {
            let s = slot_h(500 + m, si);
            slots.push((s, U256::from_u64(si + 1)));
            if si < 24 {
                mega_sample_slots.push((a, s));
            }
        }
        bulk.push((a, make_account(1, 50_000, EMPTY_TRIE_HASH), slots));
    }
    bulk.sort_unstable_by_key(|x| x.0);

    let cfg = Config {
        cache_bytes: 32 * 1024 * 1024,
        row_cache_bytes: 2 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };

    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m20_warm_blk", 1),
            BulkConfig::default(),
            bulk.into_iter().map(Ok::<BulkFlatAccount, BulkError>),
        )
        .unwrap();
        db.shutdown().unwrap();
    }

    // Reopen COLD via `IoUringDirectStore` (`QD=256` on Linux, fallback Posix) so `V2DeepAnchorCache`
    // starts 100% empty!
    #[cfg(target_os = "linux")]
    let store: Arc<dyn PageStore> = match IoUringDirectStore::open(
        &db_path,
        RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH,
        4,
    ) {
        Ok(u) => Arc::new(u),
        Err(_) => Arc::new(PosixFileStore::open(&db_path).unwrap()),
    };
    #[cfg(not(target_os = "linux"))]
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());

    let db = Database::open(store, cfg).unwrap();
    assert!(db.is_format_v5());

    let parent = db.begin_read(At::Head).unwrap().block();
    let mut sess = db
        .begin_v2_block_session(parent, 2, hash_tag(b"m20_warm_blk", 2))
        .unwrap();
    let before = db.v2_deep_anchor_stats().expect("deep anchor cache initialized");
    assert_eq!(before.d4_entries, 0);
    assert_eq!(before.storage_entries + before.pinned_entries, 0);

    // Trigger Milestone 20 slot-guided single-wave `merkle_root` + `physical_root` warming!
    let mut touched_accts = dense_accts[..16].to_vec();
    touched_accts.extend_from_slice(&mega_accts);
    sess.prefetch_touched_with_slots(&touched_accts, &mega_sample_slots);

    // Wait briefly for the background `prefetch_jobs` wave to populate `V2DeepAnchorCache`.
    let mut warmed_d4 = 0usize;
    let mut warmed_stor = 0usize;
    for _ in 0..200 {
        let st = db.v2_deep_anchor_stats().unwrap();
        warmed_d4 = st.d4_entries;
        warmed_stor = st.storage_entries + st.pinned_entries;
        if warmed_d4 > 0 && warmed_stor >= 4 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    eprintln!(
        "[M20 Slot-Guided merkle_root Warming] warmed BEFORE finish(): d4_entries={warmed_d4}, tag5_entries={warmed_stor}"
    );
    assert!(
        warmed_d4 > 0,
        "expected prefetch_touched_with_slots to warm D=4 Tag 4 anchors into V2DeepAnchorCache!"
    );
    assert!(
        warmed_stor >= 4,
        "expected prefetch_touched_with_slots to warm D=0..=2 Tag 5 anchors into V2DeepAnchorCache, got {warmed_stor}"
    );

    // Commit mutations across those warmed accounts & mega-contract slots and verify canonical root!
    let mut final_accounts = Vec::new();
    for (idx, &a) in dense_accts.iter().take(8).enumerate() {
        final_accounts.push((a, Some(make_account(2, 9_000 + idx as u64, EMPTY_TRIE_HASH))));
    }
    let mut final_storage = Vec::new();
    for &(a, s) in &mega_sample_slots[..8] {
        final_storage.push((a, vec![(s, Some(U256::from_u64(555_555)))]));
    }
    let receipt = sess
        .finish(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: hash_tag(b"m20_warm_blk", 2),
            accounts: final_accounts,
            storage: final_storage,
            wiped_storages: Vec::new(),
        })
        .unwrap();

    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        receipt.visible.block.state_root
    );
    db.scrub_all_pages().expect("scrub v5 after M20 session");
    db.shutdown().unwrap();
}

fn dummy_summary(tag: u64) -> SubtreeSummary {
    SubtreeSummary::BranchAt {
        branch_path: ethrexdb::CompactPath::empty(),
        branch_ref: MptChildRef::Hash(hash_tag(b"m20b_sum", tag)),
    }
}

fn sort_bulk_accounts(accounts: &mut [BulkFlatAccount]) {
    accounts.sort_by_key(|(a, _, _)| *a);
    for (_, _, slots) in accounts.iter_mut() {
        slots.sort_by_key(|(s, _)| *s);
    }
}

#[test]
fn milestone20b_fix1_lpt_spec_storage_priority_and_exec_worker_cap() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m20b_fix1.db");

    // Seed 24 contracts x 32 slots + 128 EOAs on Format v5.
    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut contracts = Vec::new();
    let mut eoas = Vec::new();
    for c in 0..24u64 {
        let acct = AccountHash(hash_tag(b"m20b_fix1_c", c));
        contracts.push(acct);
        let mut slots = Vec::with_capacity(32);
        for s in 0..32u64 {
            slots.push((slot_h(c, s), U256::from_u64(10_000 + c * 100 + s)));
        }
        initial.push((acct, make_account(1, 500 + c, EMPTY_TRIE_HASH), slots));
    }
    for e in 0..128u64 {
        let acct = AccountHash(hash_tag(b"m20b_fix1_eoa", e));
        eoas.push(acct);
        initial.push((acct, make_account(1, 100 + e, EMPTY_TRIE_HASH), Vec::new()));
    }
    sort_bulk_accounts(&mut initial);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(4);
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let (db, _, _) = Database::bulk_load_v5_streaming(
        store,
        cfg,
        1,
        hash_tag(b"m20b_fix1_blk", 1),
        BulkConfig::default(),
        initial.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();

    // Verify tuned exec worker cap (`10` on >=12-core, `4..=8` on 6..=8-core, `1..=3` on <6-core).
    let avail = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let cap = db.v2_max_exec_spec_workers();
    if avail >= 12 {
        assert!((4..=10).contains(&cap), "expected 4..=10 on {avail} cores, got {cap}");
    } else if avail >= 6 {
        assert!((4..=8).contains(&cap), "expected 4..=8 on {avail} cores, got {cap}");
    } else {
        assert!((1..=3).contains(&cap), "expected 1..=3 on {avail} cores, got {cap}");
    }

    // Flood BOTH state account updates AND storage contract updates during exec; LPT 2:1 priority
    // must keep `stor_ready` high instead of starving contracts behind state jobs!
    let parent = db.begin_read(At::Head).unwrap().block();
    let mut sess = db
        .begin_v2_block_session(parent, 2, hash_tag(b"m20b_fix1_blk", 2))
        .unwrap();

    let mut accounts = Vec::new();
    let mut storage = Vec::new();
    for (i, &eoa) in eoas.iter().take(64).enumerate() {
        let acc = make_account(2, 999 + i as u64, EMPTY_TRIE_HASH);
        accounts.push((eoa, Some(acc)));
    }
    sess.submit_account_deltas(&accounts);
    for (c, &acct) in contracts.iter().enumerate() {
        let delta = vec![
            (slot_h(c as u64, 0), Some(U256::from_u64(77_000 + c as u64))),
            (slot_h(c as u64, 15), None),
            (slot_h(c as u64, 999), Some(U256::from_u64(88_000 + c as u64))),
        ];
        sess.submit_storage_deltas(acct, &delta, false);
        storage.push((acct, delta));
    }
    // Give background speculative workers a brief window simulating EVM exec time.
    std::thread::sleep(Duration::from_millis(60));

    let receipt = sess
        .finish(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: hash_tag(b"m20b_fix1_blk", 2),
            accounts,
            storage,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let tel = receipt.session_telemetry;
    eprintln!(
        "[M20b Fix #1 LPT] cap={cap} stor_ready={}/{} ({:.1}%) b_ready={}/{} ({:.1}%)",
        tel.stor_ready,
        tel.stor_total,
        tel.storage_overlap_pct(),
        tel.b_ready,
        tel.b_total,
        tel.state_overlap_pct()
    );
    assert!(
        tel.stor_total == 24 && tel.stor_ready >= 16,
        "expected LPT priority to complete most contracts during exec, got {}/{}",
        tel.stor_ready,
        tel.stor_total
    );
    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        receipt.visible.block.state_root
    );
    db.shutdown().unwrap();
}

#[test]
fn milestone20b_fix2_deep_anchor_cache_mid_block_checkpoint_high_hit_rate_and_mvcc() {
    // Part A: Direct 2-epoch MVCC unit proof on `V2DeepAnchorCache`:
    // A handle at `epoch == current_epoch - 1` MUST sustain >95% hits on untouched D=4 / D=5 /
    // Tag 5 (SIEVE + pinned) entries while returning `None` on every mutated or wiped key (ZERO
    // epoch-2 leakage!), and MUST drop all entries once 2 epochs behind (`epoch <= current - 2`).
    let cache_e1 = V2DeepAnchorCache::new_for_cache_bytes(64 * 1024 * 1024).unwrap();
    let n = 200u64;
    let p_d0 = NibblePath::empty();
    let p_d2 = NibblePath::from_nibbles(&[3, 7]).unwrap();

    let mut d4_keys: Vec<usize> = Vec::with_capacity(n as usize);
    let mut d5_keys: Vec<u32> = Vec::with_capacity(n as usize);
    let mut accts = Vec::with_capacity(n as usize);
    for i in 0..n {
        let k4 = ((i * 257) as usize) & 0xFFFF;
        let k5 = ((i * 4099) as u32) & 0xF_FFFF;
        let acct = AccountHash(hash_tag(b"m20b_fix2_acct", i));
        d4_keys.push(k4);
        d5_keys.push(k5);
        accts.push(acct);

        cache_e1.insert_d4(k4, dummy_summary(10_000 + i));
        cache_e1.insert_d5(k5, dummy_summary(20_000 + i));
        // Promote first 16 contracts into the HotContractPinTable too!
        let touches = if i < 16 { 6 } else { 1 };
        for _ in 0..touches {
            cache_e1.insert_storage(acct, p_d0, 1, dummy_summary(30_000 + i));
            cache_e1.insert_storage(acct, p_d2, 1, dummy_summary(40_000 + i));
        }
    }

    // Mutate ONLY 4 keys of each kind + wipe 1 contract (including pinned contract 0!).
    let mutated_indices = [0usize, 1, 50, 150];
    let wiped_idx = 2usize; // pinned contract 2 wiped!
    let mut d4_updates = Vec::new();
    let mut d5_updates = Vec::new();
    let mut stor_updates = Vec::new();
    let cp_d0 = ethrexdb::CompactAnchorPrefix::from_nibble_path(&p_d0).unwrap();
    let cp_d2 = ethrexdb::CompactAnchorPrefix::from_nibble_path(&p_d2).unwrap();
    for &idx in &mutated_indices {
        d4_updates.push((d4_keys[idx], Some(dummy_summary(90_000 + idx as u64))));
        d5_updates.push((d5_keys[idx], Some(dummy_summary(91_000 + idx as u64))));
        stor_updates.push((
            (accts[idx], cp_d0),
            Some((2, dummy_summary(92_000 + idx as u64))),
        ));
        stor_updates.push(((accts[idx], cp_d2), None));
    }
    let mut wiped = HashSet::new();
    wiped.insert(accts[wiped_idx]);

    let cache_e2 = cache_e1.clone_with_checkpoint_updates(
        &d4_updates,
        &d5_updates,
        &wiped,
        &stor_updates,
    );

    // 1. Epoch-1 handle MUST return `None` for ALL mutated keys and wiped owner!
    for &idx in &mutated_indices {
        assert_eq!(cache_e1.get_d4(d4_keys[idx]), None, "e1 leaked d4[{idx}]");
        assert!(!cache_e1.contains_d4(d4_keys[idx]));
        assert_eq!(cache_e1.get_d5(d5_keys[idx]), None, "e1 leaked d5[{idx}]");
        assert!(!cache_e1.contains_d5(d5_keys[idx]));
        assert_eq!(
            cache_e1.get_storage(accts[idx], p_d0),
            None,
            "e1 leaked stor d0[{idx}]"
        );
        assert_eq!(
            cache_e1.get_storage(accts[idx], p_d2),
            None,
            "e1 leaked stor d2[{idx}]"
        );
    }
    assert_eq!(cache_e1.get_storage(accts[wiped_idx], p_d0), None);
    assert_eq!(cache_e1.get_storage(accts[wiped_idx], p_d2), None);

    // 2. Epoch-1 handle MUST STILL HIT >95% on ALL untouched D=4, D=5, and Tag 5 entries with
    //    their exact epoch-1 summaries!
    let mut d4_hits = 0usize;
    let mut d5_hits = 0usize;
    let mut stor_hits = 0usize;
    let mut total_untouched = 0usize;
    for i in 0..n as usize {
        if mutated_indices.contains(&i) || i == wiped_idx {
            continue;
        }
        total_untouched += 1;
        if let Some(s) = cache_e1.get_d4(d4_keys[i]) {
            assert_eq!(s, dummy_summary(10_000 + i as u64));
            d4_hits += 1;
        }
        if let Some(s) = cache_e1.get_d5(d5_keys[i]) {
            assert_eq!(s, dummy_summary(20_000 + i as u64));
            d5_hits += 1;
        }
        if let Some((owner_gen, s)) = cache_e1.get_storage(accts[i], p_d0) {
            assert_eq!(owner_gen, 1);
            assert_eq!(s, dummy_summary(30_000 + i as u64));
            stor_hits += 1;
        }
    }
    let d4_pct = (d4_hits as f64) * 100.0 / (total_untouched as f64);
    let d5_pct = (d5_hits as f64) * 100.0 / (total_untouched as f64);
    let stor_pct = (stor_hits as f64) * 100.0 / (total_untouched as f64);
    eprintln!(
        "[M20b Fix #2 2-Epoch MVCC] e1 hit rates after mid-block e1->e2 ckpt: d4={d4_pct:.1}%, d5={d5_pct:.1}%, stor={stor_pct:.1}%"
    );
    assert!(d4_pct > 95.0, "expected >95% d4 hits at e-1, got {d4_pct:.1}%");
    assert!(d5_pct > 95.0, "expected >95% d5 hits at e-1, got {d5_pct:.1}%");
    assert!(
        stor_pct > 95.0,
        "expected >95% storage hits at e-1, got {stor_pct:.1}%"
    );

    // 3. Epoch-2 handle sees exact new values + wipe.
    for &idx in &mutated_indices {
        assert_eq!(
            cache_e2.get_d4(d4_keys[idx]),
            Some(dummy_summary(90_000 + idx as u64))
        );
        assert_eq!(
            cache_e2.get_storage(accts[idx], p_d0),
            Some((2, dummy_summary(92_000 + idx as u64)))
        );
        assert_eq!(cache_e2.get_storage(accts[idx], p_d2), None);
    }
    assert_eq!(cache_e2.get_storage(accts[wiped_idx], p_d0), None);

    // 4. Second checkpoint advance (e2 -> e3): e1 (now 2 epochs behind!) MUST return `None`
    //    for everything, while e2 (1 epoch behind!) sustains >95% hits and zero e3 leakage!
    let e3_d4 = vec![(d4_keys[10], Some(dummy_summary(777_777)))];
    let empty_wipes = HashSet::new();
    let cache_e3 = cache_e2.clone_with_checkpoint_updates(&e3_d4, &[], &empty_wipes, &[]);
    assert_eq!(cache_e1.get_d4(d4_keys[20]), None);
    assert_eq!(cache_e1.get_storage(accts[20], p_d0), None);
    assert_eq!(cache_e2.get_d4(d4_keys[10]), None, "e2 leaked e3 d4[10]");
    assert_eq!(
        cache_e2.get_d4(d4_keys[20]),
        Some(dummy_summary(10_020)),
        "e2 missed untouched d4[20]"
    );
    assert_eq!(
        cache_e3.get_d4(d4_keys[10]),
        Some(dummy_summary(777_777))
    );

    // Part B: E2E Format v5 DB test where a mid-block async checkpoint advances the disk epoch
    // while a `V2BlockCommitSession` is in-flight — must compute the exact canonical state root!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m20b_fix2_e2e.db");
    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut db_accts = Vec::new();
    for i in 0..64u64 {
        let a = AccountHash(hash_tag(b"m20b_fix2_db", i));
        db_accts.push(a);
        let slots = (0..16u64)
            .map(|s| (slot_h(i, s), U256::from_u64(100 + i * 16 + s)))
            .collect();
        initial.push((a, make_account(1, 1000 + i, EMPTY_TRIE_HASH), slots));
    }
    sort_bulk_accounts(&mut initial);
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(1);
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let (db, _, _) = Database::bulk_load_v5_streaming(
        store,
        cfg,
        1,
        hash_tag(b"m20b_fix2_blk", 1),
        BulkConfig::default(),
        initial.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();

    // Commit block 2 (stays in ring), then open session for block 3 while checkpointing block 2
    // mid-session!
    let p1 = db.begin_read(At::Head).unwrap().block();
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: p1,
            block_number: 2,
            block_hash: hash_tag(b"m20b_fix2_blk", 2),
            accounts: vec![(db_accts[0], Some(make_account(2, 2000, EMPTY_TRIE_HASH)))],
            storage: vec![(db_accts[0], vec![(slot_h(0, 0), Some(U256::from_u64(999)))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();

    let mut sess3 = db
        .begin_v2_block_session(r2.visible.block, 3, hash_tag(b"m20b_fix2_blk", 3))
        .unwrap();
    sess3.prefetch_touched_with_slots(&db_accts[1..16], &[(db_accts[1], slot_h(1, 0))]);
    // Force checkpoint of block 2 RIGHT IN THE MIDDLE of block 3's session!
    db.checkpoint_through(r2.visible.block.hash).unwrap();

    let r3 = sess3
        .finish(FlatBlockUpdate {
            parent: r2.visible.block,
            block_number: 3,
            block_hash: hash_tag(b"m20b_fix2_blk", 3),
            accounts: vec![(db_accts[1], Some(make_account(3, 3000, EMPTY_TRIE_HASH)))],
            storage: vec![(db_accts[1], vec![(slot_h(1, 0), Some(U256::from_u64(888)))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(r3.visible.block.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        r3.visible.block.state_root
    );
    db.scrub_all_pages().expect("scrub after mid-block ckpt");
    db.shutdown().unwrap();
}

#[test]
fn milestone20b_fix3_preallocate_page_frames_zero_fault_recycle_and_clean_drop() {
    // 1. Config defaults & recommended_mainnet auto-enablement:
    assert!(!Config::default().preallocate_page_frames);
    assert!(Config::recommended_mainnet(512 * 1024 * 1024).preallocate_page_frames);
    assert!(Config::recommended_mainnet(2 * 1024 * 1024 * 1024).preallocate_page_frames);
    assert!(!Config::recommended_mainnet(256 * 1024 * 1024).preallocate_page_frames);

    // 2. Build a Format v5 DB with enough pages to exercise BOTH initial pre-faulted pool pops
    //    AND eviction recycling!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m20b_fix3.db");
    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut probe_keys: Vec<(AccountHash, SlotHash, U256)> = Vec::new();
    for c in 0..48u64 {
        let acct = AccountHash(hash_tag(b"m20b_fix3_c", c));
        let mut slots = Vec::with_capacity(64);
        for s in 0..64u64 {
            let val = U256::from_u64(50_000 + c * 1_000 + s);
            slots.push((slot_h(c, s), val));
            if s % 4 == 0 {
                probe_keys.push((acct, slot_h(c, s), val));
            }
        }
        initial.push((acct, make_account(1, 1_000 + c, EMPTY_TRIE_HASH), slots));
    }
    sort_bulk_accounts(&mut initial);

    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            Config::default().cache_bytes(4 * 1024 * 1024),
            1,
            hash_tag(b"m20b_fix3_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        db.shutdown().unwrap();
    }

    // Reopen with tiny preallocated cache (`256 KiB` -> ~58 frames, smaller than the DB so reads
    // force BOTH pre-faulted pops AND S3-FIFO evictions -> pool recycles!) over `IoUringDirectStore`
    // on Linux (fallback Posix).
    #[cfg(target_os = "linux")]
    let store: Arc<dyn PageStore> = match IoUringDirectStore::open(
        &db_path,
        RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH,
        4,
    ) {
        Ok(u) => Arc::new(u),
        Err(_) => Arc::new(PosixFileStore::open(&db_path).unwrap()),
    };
    #[cfg(not(target_os = "linux"))]
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());

    let cfg = Config::default()
        .cache_bytes(128 * 1024)
        .preallocate_page_frames(true);
    let db = Database::open(Arc::clone(&store), cfg).unwrap();

    let cap = db.cache_stats().capacity_frames;
    let init_pool = db.page_frame_pool_stats();
    assert!(cap > 0);
    assert!(
        init_pool.max_frames > 0 && init_pool.max_frames <= cap,
        "expected bounded transient PageFramePool (0 < {} <= {cap})",
        init_pool.max_frames
    );
    assert_eq!(
        init_pool.preallocated_frames as usize, init_pool.max_frames,
        "expected all {} transient I/O pool frames pre-allocated at open",
        init_pool.max_frames
    );

    // Run two full cold/evicting mixed read waves and verify 100% exact values + frame recycling!
    let snap = db.begin_read(At::Head).unwrap();
    let stor_queries: Vec<(AccountHash, SlotHash)> =
        probe_keys.iter().map(|&(a, s, _)| (a, s)).collect();
    for pass in 0..2 {
        let (_, vals) = snap.multi_get_mixed_direct(&[], &stor_queries);
        for (idx, res) in vals.into_iter().enumerate() {
            assert_eq!(
                res.unwrap(),
                Some(probe_keys[idx].2.0),
                "pass {pass} mismatch at key {idx}"
            );
        }
    }

    let after_pool = db.page_frame_pool_stats();
    let cstats = db.cache_stats();
    eprintln!(
        "[M20b Fix #3 PageFramePool] cap={cap} prealloc={} pops={} recycles={} avail={} evictions={}",
        after_pool.preallocated_frames,
        after_pool.pops,
        after_pool.recycles,
        after_pool.available_frames,
        cstats.evictions
    );
    assert!(
        after_pool.pops > 0,
        "expected read_pages to pop pre-faulted frames from PageFramePool"
    );
    assert!(
        after_pool.recycles > 0 && cstats.evictions > 0,
        "expected S3-FIFO evictions to recycle sole-owner frames back into PageFramePool"
    );

    // Explicit shutdown + drop MUST detach the pool from `store` cleanly even while `store` lives!
    drop(snap);
    db.shutdown().unwrap();
    drop(db);
    // Verify `store` still works cleanly after pool detachment (falls back to normal alloc).
    let rb = store.read_pages(&[0]).unwrap();
    assert!(rb.outcomes[0].is_ok());
}
