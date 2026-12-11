#![forbid(unsafe_code)]

//! Milestone 20 Verification Suite (Zero Format v5 On-Disk Changes):
//! 1. Single-wave coalesced `multi_get_mixed_direct[_with_stats]` + `multi_get_accounts_direct`
//!    parity across Format v5 (`DataV5`), overlays, `SELFDESTRUCT`+recreate wipes, `.sflt` Ribbon
//!    empty-slot rejections, duplicates, and `HotRowCache` warming.
//! 2. Slot-guided `V2BlockCommitSession::prefetch_touched_with_slots[_owned]` warming BOTH
//!    `physical_root` leaves AND `merkle_root` `D = 4` `Tag 4` + `D = 0..=2` `Tag 5` anchors
//!    into `V2DeepAnchorCache` in ONE coalesced `merkle_root` `io_uring` wave during `exec`!

use std::sync::Arc;
use std::time::Duration;

use tempfile::tempdir;

use ethrexdb::codec::AccountState;
use ethrexdb::io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
use ethrexdb::io::uring::{IoUringDirectStore, RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, EthrexStateStore, FlatBlockUpdate, H256, PageStore, SlotHash, U256, keccak256,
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
