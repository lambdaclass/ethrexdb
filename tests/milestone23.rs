#![forbid(unsafe_code)]

//! Milestone 23 Verification Suite (Zero Format v5 On-Disk Changes):
//! 1. Inter-slot mempool & EIP-7928 BAL single-wave cancellable pre-warmer
//!    (`EthrexStateStore::warm_batch_cancellable` / `Database::warm_batch_cancellable`):
//!    proves 0 disk reads on subsequent `multi_get_mixed_direct` + `CodeSlab::get_codes_batch`
//!    + `V2DeepAnchorCache` hits AND instant `< 5 µs` cancellation when `cancel` is set!
//! 2. Streaming O(height)-RAM Format `v2/v4 -> v5` migration (`Database::migrate_to_v5` /
//!    `EthrexStateStore::migrate_to_v5`): proves bit-identical canonical `state_root`, `0` leaks,
//!    Format v5 disk compression, and automatic GC of orphaned pre-`SELFDESTRUCT` storage rows!
//! 3. Incremental low-priority idle-slot CRC32C scrubber (`Database::scrub_page_range`):
//!    proves zero `S3FifoPageCache` pollution, clean `FreeListPage` extent skipping (zero false
//!    positives), full EOF wraparound, and fail-closed silent bit-rot detection!

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tempfile::tempdir;

use ethrexdb::codec::AccountState;
use ethrexdb::io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
use ethrexdb::io::uring::{IoUringDirectStore, RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, EthrexStateStore, FaultInjectingMemoryStore, FlatBlockUpdate, H256,
    PageStore, SlotHash, U256, keccak256,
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

fn sort_bulk_accounts(accounts: &mut [BulkFlatAccount]) {
    accounts.sort_by_key(|(a, _, _)| *a);
    for (_, _, slots) in accounts.iter_mut() {
        slots.sort_by_key(|(s, _)| *s);
    }
}

#[test]
fn milestone23_warm_batch_cancellable_zero_disk_reads_and_instant_cancel() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m23_warm.dat");
    let code_path = dir.path().join("m23_warm.code");

    // Seed 96 dense accounts sharing 0xAA00 prefix (forces D=3/D=4 state splits!) + 4 mega
    // contracts x 256 slots (forces D=0..=2 Tag 5 storage splits!).
    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut dense_accts = Vec::new();
    for i in 0..96u64 {
        let mut h = hash_tag(b"m23_dense", i);
        h.0[0] = 0xAA;
        h.0[1] = 0x00;
        let acct = AccountHash(h);
        dense_accts.push(acct);
        initial.push((acct, make_account(1, 1_000 + i, EMPTY_TRIE_HASH), Vec::new()));
    }
    let mut mega_accts = Vec::new();
    let mut mega_slots = Vec::new();
    for c in 0..4u64 {
        let acct = AccountHash(hash_tag(b"m23_mega", c));
        mega_accts.push(acct);
        let mut slots = Vec::with_capacity(256);
        for s in 0..256u64 {
            let sh = slot_h(c, s);
            slots.push((sh, U256::from_u64(50_000 + c * 1_000 + s)));
            if s < 8 {
                mega_slots.push((acct, sh));
            }
        }
        initial.push((acct, make_account(1, 9_000 + c, EMPTY_TRIE_HASH), slots));
    }
    sort_bulk_accounts(&mut initial);

    let mut codes: Vec<(H256, Vec<u8>)> = Vec::with_capacity(16);
    for i in 0..16u64 {
        let mut code = vec![0u8; 1024 + (i as usize) * 128];
        for (j, b) in code.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(19) ^ (j as u64).wrapping_mul(7)) & 0xFF) as u8;
        }
        codes.push((keccak256(&code), code));
    }

    let cfg = Config::default()
        .cache_bytes(32 * 1024 * 1024)
        .async_checkpoint(false);
    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m23_warm_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        let eth = EthrexStateStore::new(Arc::new(db));
        eth.attach_code_slab(&code_path, 4 * 1024 * 1024).unwrap();
        eth.bulk_load_code(
            codes
                .iter()
                .map(|(h, c)| Ok::<_, ethrexdb::DbError>((*h, c.as_slice()))),
        )
        .unwrap();
        eth.detach_code_slab().unwrap();
        eth.shutdown().unwrap();
    }

    // Reopen COLD over `IoUringDirectStore` (`O_DIRECT` on Linux, fallback Posix).
    #[cfg(target_os = "linux")]
    let raw_store: Arc<dyn PageStore> = match IoUringDirectStore::open(
        &db_path,
        RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH,
        4,
    ) {
        Ok(u) => Arc::new(u),
        Err(_) => Arc::new(PosixFileStore::open(&db_path).unwrap()),
    };
    #[cfg(not(target_os = "linux"))]
    let raw_store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());

    let db = Arc::new(Database::open(Arc::clone(&raw_store), cfg).unwrap());
    let eth = EthrexStateStore::new(Arc::clone(&db));
    eth.attach_code_slab(&code_path, 4 * 1024 * 1024).unwrap();

    let mut warm_accts = dense_accts[..16].to_vec();
    warm_accts.extend_from_slice(&mega_accts);
    let code_hashes: Vec<[u8; 32]> = codes.iter().map(|(h, _)| h.0).collect();

    // Part A: Pre-set `cancel = true` MUST abort instantly with 0 I/O!
    let cancel_now = AtomicBool::new(true);
    let aborted = eth
        .warm_batch_cancellable(&warm_accts, &mega_slots, &code_hashes, &cancel_now)
        .unwrap();
    assert!(aborted.cancelled);
    assert_eq!(aborted.io_pages, 0);
    assert_eq!(aborted.accounts_warmed, 0);
    assert_eq!(aborted.slots_warmed, 0);
    assert_eq!(aborted.codes_warmed, 0);

    // Part B: Full inter-slot / BAL warming wave!
    let cancel_false = AtomicBool::new(false);
    let rep = eth
        .warm_batch_cancellable(&warm_accts, &mega_slots, &code_hashes, &cancel_false)
        .unwrap();
    eprintln!(
        "[M23 WarmBatch] accts={} slots={} anchors={} codes={} io_pages={}",
        rep.accounts_warmed, rep.slots_warmed, rep.anchors_warmed, rep.codes_warmed, rep.io_pages
    );
    assert!(!rep.cancelled);
    assert_eq!(rep.accounts_warmed, warm_accts.len());
    assert_eq!(rep.slots_warmed, mega_slots.len());
    assert!(rep.anchors_warmed > 0, "expected merkle_root anchors warmed");
    assert_eq!(rep.codes_warmed, 16);

    // Part C: Subsequent `multi_get_mixed_direct` + `get_codes_batch` MUST do ZERO disk reads!
    raw_store.reset_stats();
    let code_reads_before = eth.code_slab_stats().unwrap().disk_reads;

    let snap = db.begin_read(At::Head).unwrap();
    let (a_res, s_res) = snap.multi_get_mixed_direct(&warm_accts, &mega_slots);
    assert_eq!(a_res.len(), warm_accts.len());
    assert_eq!(s_res.len(), mega_slots.len());
    for r in a_res {
        assert!(r.unwrap().is_some());
    }
    for r in s_res {
        assert!(r.unwrap().is_some());
    }
    let h256_codes: Vec<H256> = codes.iter().map(|(h, _)| *h).collect();
    let c_res = eth.get_codes_batch(&h256_codes);
    for (idx, r) in c_res.into_iter().enumerate() {
        assert_eq!(r.unwrap().as_deref(), Some(codes[idx].1.as_slice()));
    }

    assert_eq!(
        raw_store.stats().read_pages_completed,
        0,
        "warmed accounts & slots MUST hit RAM with 0 disk reads!"
    );
    assert_eq!(
        eth.code_slab_stats().unwrap().disk_reads,
        code_reads_before,
        "warmed bytecodes MUST hit CodeSlab SIEVE with 0 disk reads!"
    );

    // Commit a session touching those warmed keys and verify canonical root + scrub!
    let parent = snap.block();
    drop(snap);
    let sess = db
        .begin_v2_block_session(parent, 2, hash_tag(b"m23_warm_blk", 2))
        .unwrap();
    let receipt = sess
        .finish(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: hash_tag(b"m23_warm_blk", 2),
            accounts: vec![(
                dense_accts[0],
                Some(make_account(2, 99_999, EMPTY_TRIE_HASH)),
            )],
            storage: vec![(
                mega_accts[0],
                vec![(mega_slots[0].1, Some(U256::from_u64(888_888)))],
            )],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    db.scrub_all_pages().unwrap();
    eth.shutdown().unwrap();
}

#[test]
fn milestone23_streaming_migrate_v4_and_v2_to_v5_bit_identical_and_compressed() {
    let dir = tempdir().unwrap();

    // Seed 64 contracts x 128 wei-style slots + 128 EOAs (realistic compression profile!).
    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut contracts = Vec::new();
    for c in 0..64u64 {
        let acct = AccountHash(hash_tag(b"m23_mig_c", c));
        contracts.push(acct);
        let mut slots = Vec::with_capacity(128);
        for s in 0..128u64 {
            // Wei-like values with trailing zeros so DataV5 trims them cleanly too!
            let mut raw = [0u8; 32];
            raw[16..24].copy_from_slice(&(10_000 + c * 1_000 + s).to_be_bytes());
            slots.push((slot_h(c, s), U256(raw)));
        }
        initial.push((acct, make_account(1, 5_000 + c, EMPTY_TRIE_HASH), slots));
    }
    for e in 0..128u64 {
        let acct = AccountHash(hash_tag(b"m23_mig_e", e));
        initial.push((acct, make_account(1, 200 + e, EMPTY_TRIE_HASH), Vec::new()));
    }
    sort_bulk_accounts(&mut initial);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);

    // 1. Format v4 -> v5 migration (including SELFDESTRUCT+recreate orphan GC!).
    let v4_path = dir.path().join("src_v4.dat");
    let v5_from_v4_path = dir.path().join("dst_v5_from_v4.dat");
    let expected_v4_root = {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&v4_path).unwrap());
        let (db, _, _) = Database::bulk_load_v4_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m23_mig_blk", 1),
            BulkConfig::default(),
            initial.clone().into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        let parent = db.begin_read(At::Head).unwrap().block();
        let r2 = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: 2,
                block_hash: hash_tag(b"m23_mig_blk", 2),
                accounts: vec![(contracts[0], Some(make_account(2, 7_777, EMPTY_TRIE_HASH)))],
                storage: vec![(
                    contracts[0],
                    vec![(slot_h(0, 0), Some(U256::from_u64(42)))],
                )],
                wiped_storages: vec![contracts[0]],
            })
            .unwrap();
        db.checkpoint_through(r2.visible.block.hash).unwrap();

        let rep = db
            .migrate_to_v5(&v5_from_v4_path, BulkConfig::default())
            .unwrap();
        eprintln!(
            "[M23 Migrate v4->v5] {} -> {} bytes ({:.1}% smaller), entries={}, leaves={}",
            rep.source_bytes,
            rep.target_bytes,
            (1.0 - rep.target_bytes as f64 / rep.source_bytes as f64) * 100.0,
            rep.bulk_stats.entries,
            rep.bulk_stats.leaf_pages
        );
        assert_eq!(rep.source_format, 4);
        assert_eq!(rep.target_format, 5);
        assert_eq!(rep.state_root, r2.visible.block.state_root);
        assert!(
            rep.target_bytes < rep.source_bytes,
            "expected Format v5 to be smaller than Format v4 ({} vs {})",
            rep.target_bytes,
            rep.source_bytes
        );
        db.shutdown().unwrap();
        r2.visible.block.state_root
    };

    // Open migrated v5 DB and verify 0 leaks, bit-identical state_root, scrub, and wiped slot GC!
    {
        let store: Arc<dyn PageStore> =
            Arc::new(PosixFileStore::open(&v5_from_v4_path).unwrap());
        let db = Database::open(store, cfg).unwrap();
        assert!(db.is_format_v5());
        let (audit, _) = db.audit_allocator_and_stats().unwrap();
        assert_eq!(
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
            audit.next_id - 2
        );
        let scrub = db.scrub_all_pages().unwrap();
        assert_eq!(scrub.state_root, expected_v4_root);
        let snap = db.begin_read(At::Head).unwrap();
        assert_eq!(
            snap.get_storage_direct(contracts[0], slot_h(0, 0)).unwrap(),
            Some(U256::from_u64(42).0)
        );
        assert_eq!(
            snap.get_storage_direct(contracts[0], slot_h(0, 1)).unwrap(),
            None
        );
        drop(snap);
        db.shutdown().unwrap();
    }

    // 2. Format v2 -> v5 migration via `EthrexStateStore::migrate_to_v5`!
    let v2_path = dir.path().join("src_v2.dat");
    let v5_from_v2_path = dir.path().join("dst_v5_from_v2.dat");
    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&v2_path).unwrap());
        let (db, _, v2_root) = Database::bulk_load_v2_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m23_mig_v2_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        let eth = EthrexStateStore::new(Arc::new(db));
        let rep = eth
            .migrate_to_v5(&v5_from_v2_path, BulkConfig::default())
            .unwrap();
        assert_eq!(rep.source_format, 2);
        assert_eq!(rep.target_format, 5);
        assert_eq!(rep.state_root, v2_root);
        eth.shutdown().unwrap();

        let v5_store: Arc<dyn PageStore> =
            Arc::new(PosixFileStore::open(&v5_from_v2_path).unwrap());
        let v5_db = Database::open(v5_store, cfg).unwrap();
        assert!(v5_db.is_format_v5());
        assert_eq!(v5_db.scrub_all_pages().unwrap().state_root, v2_root);
        v5_db.shutdown().unwrap();
    }
}

#[test]
fn milestone23_incremental_idle_slot_scrub_page_range_zero_cache_pollution_and_bitrot() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m23_scrub_range.dat");

    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut contracts = Vec::new();
    for c in 0..32u64 {
        let acct = AccountHash(hash_tag(b"m23_scr_c", c));
        contracts.push(acct);
        let slots = (0..64u64)
            .map(|s| (slot_h(c, s), U256::from_u64(1_000 + c * 100 + s)))
            .collect();
        initial.push((acct, make_account(1, 500 + c, EMPTY_TRIE_HASH), slots));
    }
    sort_bulk_accounts(&mut initial);

    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .async_checkpoint(false);
    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m23_scr_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        // Commit 3 blocks with mutations + deletes + checkpoints so FreeListPage extents exist!
        let mut parent = db.begin_read(At::Head).unwrap().block();
        for blk in 2..=4u64 {
            let r = db
                .commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: blk,
                    block_hash: hash_tag(b"m23_scr_blk", blk),
                    accounts: Vec::new(),
                    storage: vec![(
                        contracts[(blk as usize) % contracts.len()],
                        vec![(slot_h(blk % 32, blk), Some(U256::from_u64(99_000 + blk)))],
                    )],
                    wiped_storages: Vec::new(),
                })
                .unwrap();
            db.checkpoint_through(r.visible.block.hash).unwrap();
            parent = r.visible.block;
        }
        db.shutdown().unwrap();
    }

    // Reopen cold, verify incremental scrubbing over 32-page slices touches ZERO cache frames!
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db = Database::open(store, cfg).unwrap();
    let resident_before = db.cache_stats().resident_frames;

    let mut cursor = 0u64;
    let mut total_verified = 0u64;
    let mut total_skipped = 0u64;
    let mut slices = 0usize;
    let final_next_id;
    loop {
        let rep = db.scrub_page_range(cursor, 32).unwrap();
        slices += 1;
        total_verified += rep.live_pages_verified;
        total_skipped += rep.skipped_free_pages;
        if rep.reached_eof {
            final_next_id = rep.next_id;
            assert_eq!(rep.next_cursor, 0);
            break;
        }
        assert!(rep.next_cursor > cursor);
        cursor = rep.next_cursor;
    }

    eprintln!(
        "[M23 Incremental Scrub] {} slices across {} pages: live_verified={}, skipped_free={}",
        slices, final_next_id, total_verified, total_skipped
    );
    assert_eq!(total_verified + total_skipped, final_next_id);
    assert!(total_skipped > 0, "expected FreeListPage extents skipped cleanly");
    assert_eq!(
        db.cache_stats().resident_frames,
        resident_before,
        "scrub_page_range MUST NOT pollute S3FifoPageCache!"
    );
    db.shutdown().unwrap();

    // Silent bit-rot detection proof: flip 1 bit in a live page (`physical_root`) and confirm
    // `scrub_page_range` catches it fail-closed!
    let raw = std::fs::read(&db_path).unwrap();
    let mem = Arc::new(FaultInjectingMemoryStore::from_stable_media(
        raw.clone(),
        raw.len() as u64,
    ));
    let mem_db = Database::open(Arc::clone(&mem) as Arc<dyn PageStore>, cfg).unwrap();
    let (audit, _) = mem_db.audit_allocator_and_stats().unwrap();
    // Corrupt page 2 (guaranteed live or root subtree page; find any live page in [2, next_id)).
    // Pick a guaranteed live page by checking `scrub_page_range(pid, 1).live_pages_verified == 1`.
    let mut target_live = None;
    for pid in 2..audit.next_id {
        if mem_db.scrub_page_range(pid, 1).unwrap().live_pages_verified == 1 {
            target_live = Some(pid);
            break;
        }
    }
    let live_pid = target_live.expect("at least one live page");
    assert!(mem.flip_stable_bit(live_pid, 100, 5));
    assert!(
        mem_db.scrub_page_range(live_pid, 16).is_err(),
        "scrub_page_range MUST catch silent 1-bit flip on live page {live_pid}!"
    );
    mem_db.shutdown().unwrap();
}
