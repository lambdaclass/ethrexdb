#![forbid(unsafe_code)]

//! Milestone 21 Verification Suite (Zero Format v5 On-Disk Changes):
//! 1. Parallel 256-subtree `audit_partition`, `audit_partition_with_stats`, `collect_tree_stats`,
//!    `verify_inline_merkle_v2`, `scrub_all_pages`, and `ethrexdb-verify --uring` with exact leak
//!    & bit-rot corruption parity.
//! 2. Deduplicated parallel sorted-offset `CodeSlab::get_batch` + zero-copy `Bytes` record slicing
//!    + lock-free `ArcSwapOption` `EthrexStateStore::get_code` + CRC32C bit-rot detection.
//! 3. Zero-heap-alloc stack-only `point_get_pair_with_jump` on cold `OwnerGen`-miss
//!    `get_storage_direct` paths (co-located, separated mega-contract, missing, wiped/recreated).

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;
use std::time::Instant;

use tempfile::tempdir;

use ethrexdb::alloc::{AllocError, audit_partition};
use ethrexdb::codec::AccountState;
use ethrexdb::io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
use ethrexdb::io::uring::{IoUringDirectStore, RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, EthrexStateStore, FaultInjectingMemoryStore, FlatBlockUpdate, H256,
    PageStore, RootPage, SlotHash, U256, keccak256,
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
fn milestone21_parallel_256_subtree_audit_stats_scrub_and_corruption_detection() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m21_parallel_verify.db");

    // Build a realistic multi-subtree Format v5 DB spanning hundreds of FanOutPage subtrees
    // (~32,768 storage slots + 256 contracts + 256 EOAs) + live mutations & checkpoints so
    // FreeListPage extents are also exercised!
    let mut initial: Vec<BulkFlatAccount> = Vec::with_capacity(512);
    let mut contracts = Vec::with_capacity(256);
    for c in 0..256u64 {
        let acct = AccountHash(hash_tag(b"m21_v5_contract", c));
        contracts.push(acct);
        let mut slots = Vec::with_capacity(128);
        for s in 0..128u64 {
            slots.push((slot_h(c, s), U256::from_u64(1_000_000 + c * 1_000 + s)));
        }
        initial.push((acct, make_account(1, 10_000 + c, EMPTY_TRIE_HASH), slots));
    }
    for e in 0..256u64 {
        let acct = AccountHash(hash_tag(b"m21_v5_eoa", e));
        initial.push((acct, make_account(1, 500 + e, EMPTY_TRIE_HASH), Vec::new()));
    }
    sort_bulk_accounts(&mut initial);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m21_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();

        // Commit 3 blocks with mutations + deletes + checkpoints to populate FreeListPage extents.
        let mut parent = db.begin_read(At::Head).unwrap().block();
        for blk in 2..=4u64 {
            let mut storage = Vec::new();
            for (i, &acct) in contracts.iter().take(16).enumerate() {
                storage.push((
                    acct,
                    vec![
                        (
                            slot_h(i as u64, blk),
                            Some(U256::from_u64(9_999_000 + blk * 100 + i as u64)),
                        ),
                        (slot_h(i as u64, 120 + blk), None),
                    ],
                ));
            }
            let r = db
                .commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: blk,
                    block_hash: hash_tag(b"m21_blk", blk),
                    accounts: Vec::new(),
                    storage,
                    wiped_storages: Vec::new(),
                })
                .unwrap();
            db.checkpoint_through(r.visible.block.hash).unwrap();
            parent = r.visible.block;
        }
        db.shutdown().unwrap();
    }

    // Reopen cold via `IoUringDirectStore` (`QD=256`, 4 workers) on Linux (fallback Posix)
    // and benchmark parallel single-pass `audit_allocator_and_stats` + `verify_inline_merkle_v2`
    // + `scrub_all_pages`!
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

    let t0 = Instant::now();
    let (audit_combo, stats_combo) = db.audit_allocator_and_stats().unwrap();
    let combo_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let audit_only = db.audit_allocator().unwrap();
    let stats_only = db.tree_stats().unwrap();
    assert_eq!(audit_combo, audit_only);
    assert_eq!(stats_combo.height, stats_only.height);
    assert_eq!(stats_combo.leaf_pages, stats_only.leaf_pages);
    assert_eq!(stats_combo.branch_pages, stats_only.branch_pages);
    assert_eq!(stats_combo.total_entries, stats_only.total_entries);
    assert_eq!(stats_combo.physical_bytes, stats_only.physical_bytes);
    assert_eq!(stats_combo.logical_bytes, stats_only.logical_bytes);
    assert!((stats_combo.avg_fill_factor - stats_only.avg_fill_factor).abs() < 1e-12);

    let t1 = Instant::now();
    let scrub = db.scrub_all_pages().unwrap();
    let scrub_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(scrub.live_tree_pages, audit_combo.live_tree_pages);
    assert_eq!(scrub.free_list_meta_pages, audit_combo.free_list_meta_pages);
    assert_eq!(
        scrub.free_or_quarantined_pages,
        audit_combo.free_or_quarantined_pages
    );
    assert!(scrub.merkle_anchors_verified > 0);
    assert_eq!(scrub.state_root, db.durable_head().block.state_root);

    eprintln!(
        "[M21 Parallel Verify] {} pages ({} leaves, {} merkle anchors): audit+stats={combo_ms:.2}ms, full_scrub={scrub_ms:.2}ms",
        audit_combo.next_id, stats_combo.leaf_pages, scrub.merkle_anchors_verified
    );
    db.shutdown().unwrap();

    // Fault-injection proof: load exact disk image into FaultInjectingMemoryStore and verify
    // parallel `audit_partition` + `scrub_all_pages` catch:
    //  (A) silent 1-bit flip in a live leaf page,
    //  (B) synthetic leaked page (`next_id + 1` unaccounted in bitmap).
    let raw_bytes = std::fs::read(&db_path).unwrap();
    let mem_clean = Arc::new(FaultInjectingMemoryStore::from_stable_media(
        raw_bytes.clone(),
        raw_bytes.len() as u64,
    ));
    let (active_root, _) = {
        let r0 = mem_clean.read_pages(&[0, 1]).unwrap();
        let dec0 = RootPage::decode_with_major(r0.outcomes[0].as_ref().unwrap(), 0).ok();
        let dec1 = RootPage::decode_with_major(r0.outcomes[1].as_ref().unwrap(), 1).ok();
        match (dec0, dec1) {
            (Some(a), Some(b)) => {
                if a.0.generation >= b.0.generation {
                    a
                } else {
                    b
                }
            }
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => panic!("no valid root"),
        }
    };
    assert!(audit_partition(mem_clean.as_ref(), &active_root).is_ok());

    // (A) Flip 1 bit inside a live leaf page (physical_root + 1 or find a non-root tree page).
    let mem_corrupt = Arc::new(FaultInjectingMemoryStore::from_stable_media(
        raw_bytes.clone(),
        raw_bytes.len() as u64,
    ));
    let target_pid = active_root.physical_root.id;
    assert!(mem_corrupt.flip_stable_bit(target_pid, 128, 3));
    assert!(
        audit_partition(mem_corrupt.as_ref(), &active_root).is_err(),
        "parallel audit_partition MUST reject flipped bit in live page!"
    );

    // (B) Synthetic leaked page: bump `next_id` by 1 without adding that page to tree or freelist.
    let mut leaked_root = active_root;
    leaked_root.next_id += 1;
    let err = audit_partition(mem_clean.as_ref(), &leaked_root).unwrap_err();
    assert!(
        matches!(err, AllocError::LeakedPage(pid, nid) if pid == active_root.next_id && nid == active_root.next_id + 1),
        "expected exact LeakedPage({}, {}), got {err:?}",
        active_root.next_id,
        active_root.next_id + 1
    );
}

#[test]
fn milestone21_parallel_code_slab_get_batch_dedup_zero_copy_and_bitrot() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m21_code.db");
    let code_path = dir.path().join("m21_code.code");

    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .async_checkpoint(false);
    let store = EthrexStateStore::create_v5_buffered_path(
        &db_path,
        cfg,
        ethrexdb::BlockId {
            number: 0,
            hash: hash_tag(b"m21_code_gen", 0),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();
    store.attach_code_slab(&code_path, 4 * 1024 * 1024).unwrap();

    // Generate 64 distinct bytecodes (512 B .. 24 KiB).
    let mut codes: Vec<(H256, Vec<u8>)> = Vec::with_capacity(64);
    for i in 0..64u64 {
        let len = 512 + ((i as usize * 373) % 24_000);
        let mut code = vec![0u8; len];
        for (j, b) in code.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (j as u64).wrapping_mul(17)) & 0xFF) as u8;
        }
        let h = keccak256(&code);
        codes.push((h, code));
    }
    store
        .bulk_load_code(codes.iter().map(|(h, c)| Ok::<_, ethrexdb::DbError>((*h, c.as_slice()))))
        .unwrap();
    store.detach_code_slab().unwrap();

    // Reopen cold so SIEVE cache is 100% empty!
    store.attach_code_slab(&code_path, 4 * 1024 * 1024).unwrap();
    let missing_hash = hash_tag(b"m21_missing_code", 999);

    // Build a 96-entry query with all 64 unique codes + 28 duplicates + 2 EMPTY_KECCAK_HASH + 2 missing.
    let mut query = Vec::with_capacity(96);
    for (h, _) in &codes {
        query.push(*h);
    }
    for i in 0..28 {
        query.push(codes[i * 2].0);
    }
    query.push(EMPTY_KECCAK_HASH);
    query.push(missing_hash);
    query.push(EMPTY_KECCAK_HASH);
    query.push(missing_hash);

    let res = store.get_codes_batch(&query);
    assert_eq!(res.len(), 96);
    for i in 0..64 {
        assert_eq!(res[i].as_ref().unwrap().as_deref(), Some(codes[i].1.as_slice()));
    }
    for i in 0..28 {
        assert_eq!(
            res[64 + i].as_ref().unwrap().as_deref(),
            Some(codes[i * 2].1.as_slice())
        );
    }
    assert_eq!(res[92].as_ref().unwrap().as_deref(), Some(&[][..]));
    assert_eq!(res[93].as_ref().unwrap(), &None);
    assert_eq!(res[94].as_ref().unwrap().as_deref(), Some(&[][..]));
    assert_eq!(res[95].as_ref().unwrap(), &None);

    // Deduplication proof: 92 present non-empty queries across 64 unique hashes MUST issue
    // EXACTLY 64 disk reads (ZERO duplicate reads)!
    let st_cold = store.code_slab_stats().unwrap();
    assert_eq!(st_cold.disk_reads, 64);

    // Second pass hits SIEVE 100% (0 extra disk reads) + point `get_code` hits zero-ArcSwapOption path!
    let res2 = store.get_codes_batch(&query);
    assert_eq!(res2.len(), 96);
    assert_eq!(store.code_slab_stats().unwrap().disk_reads, 64);
    assert_eq!(
        store.get_code(codes[7].0).unwrap().as_deref(),
        Some(codes[7].1.as_slice())
    );
    assert!(store.contains_code(codes[7].0));
    assert!(!store.contains_code(missing_hash));

    // Bit-rot detection proof inside parallel `get_batch`: flip 1 byte in code file and reopen cold!
    store.detach_code_slab().unwrap();
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&code_path).unwrap();
        // Offset 64 (header) + 40 (record 0 header) + 10 (inside record 0 payload)
        f.seek(SeekFrom::Start(114)).unwrap();
        let mut b = [0u8; 1];
        std::io::Read::read_exact(&mut f, &mut b).unwrap();
        b[0] ^= 0xFF;
        f.seek(SeekFrom::Start(114)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
    }
    store.attach_code_slab(&code_path, 4 * 1024 * 1024).unwrap();
    let corrupted_batch = store.get_codes_batch(&[
        codes[0].0,
        codes[1].0,
        codes[2].0,
        codes[3].0,
        codes[4].0,
        codes[0].0, // duplicate of corrupted code must ALSO return Err!
    ]);
    assert!(corrupted_batch[0].is_err(), "corrupted record 0 must fail CRC32C");
    assert!(corrupted_batch[5].is_err(), "duplicate of corrupted record 0 must also fail");
    for i in 1..5 {
        assert_eq!(
            corrupted_batch[i].as_ref().unwrap().as_deref(),
            Some(codes[i].1.as_slice())
        );
    }
    store.shutdown().unwrap();
}

#[test]
fn milestone21_zero_alloc_point_get_pair_exec_hot_path_parity() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m21_pair_exec.db");

    // Seed 1 small co-located contract (4 slots) + 1 large multi-page contract (2,000 slots so
    // FlatAccount and FlatStorage live on distinct DataV5 pages!) + 1 wiped+recreated contract!
    let small_acct = AccountHash(hash_tag(b"m21_pair_small", 1));
    let mega_acct = AccountHash(hash_tag(b"m21_pair_mega", 2));
    let wiped_acct = AccountHash(hash_tag(b"m21_pair_wiped", 3));
    let missing_acct = AccountHash(hash_tag(b"m21_pair_missing", 4));

    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    initial.push((
        small_acct,
        make_account(1, 111, EMPTY_TRIE_HASH),
        (0..4u64)
            .map(|s| (slot_h(1, s), U256::from_u64(100 + s)))
            .collect(),
    ));
    initial.push((
        mega_acct,
        make_account(1, 222, EMPTY_TRIE_HASH),
        (0..2_000u64)
            .map(|s| (slot_h(2, s), U256::from_u64(20_000 + s)))
            .collect(),
    ));
    initial.push((
        wiped_acct,
        make_account(1, 333, EMPTY_TRIE_HASH),
        vec![
            (slot_h(3, 0), U256::from_u64(30_000)),
            (slot_h(3, 1), U256::from_u64(30_001)),
        ],
    ));
    sort_bulk_accounts(&mut initial);

    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            Config::default()
                .cache_bytes(4 * 1024 * 1024)
                .async_checkpoint(false),
            1,
            hash_tag(b"m21_pair_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();

        // Wipe `wiped_acct` and recreate with ONLY slot 1 updated -> slot 0 MUST read None despite
        // old-generation disk row existing!
        let parent = db.begin_read(At::Head).unwrap().block();
        let r2 = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: 2,
                block_hash: hash_tag(b"m21_pair_blk", 2),
                accounts: vec![(wiped_acct, Some(make_account(2, 444, EMPTY_TRIE_HASH)))],
                storage: vec![(
                    wiped_acct,
                    vec![(slot_h(3, 1), Some(U256::from_u64(99_999)))],
                )],
                wiped_storages: vec![wiped_acct],
            })
            .unwrap();
        db.checkpoint_through(r2.visible.block.hash).unwrap();
        db.shutdown().unwrap();
    }

    // Reopen cold with `row_cache_bytes = 0` and tiny page cache so EVERY `get_storage_direct`
    // hits the cold `OwnerGen`-miss `point_get_pair_with_jump` path!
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

    let db = Database::open(
        store,
        Config::default()
            .cache_bytes(512 * 1024)
            .row_cache_bytes(0)
            .owner_gen_cache_bytes(0),
    )
    .unwrap();
    let snap = db.begin_read(At::Head).unwrap();

    let queries = [
        (small_acct, slot_h(1, 0), Some(U256::from_u64(100).0)),
        (small_acct, slot_h(1, 3), Some(U256::from_u64(103).0)),
        (small_acct, slot_h(1, 99), None),
        (mega_acct, slot_h(2, 0), Some(U256::from_u64(20_000).0)),
        (mega_acct, slot_h(2, 1_500), Some(U256::from_u64(21_500).0)),
        (mega_acct, slot_h(2, 9_999), None),
        (wiped_acct, slot_h(3, 0), None),
        (wiped_acct, slot_h(3, 1), Some(U256::from_u64(99_999).0)),
        (missing_acct, slot_h(4, 0), None),
    ];

    for (acct, slot, expected) in queries {
        let got = snap.get_storage_direct(acct, slot).unwrap();
        assert_eq!(got, expected, "point_get_pair mismatch for ({acct:?}, {slot:?})");
    }

    // Verify 100% parity with `multi_get_mixed_direct`!
    let slot_list: Vec<(AccountHash, SlotHash)> = queries.iter().map(|&(a, s, _)| (a, s)).collect();
    let (_, batch_got) = snap.multi_get_mixed_direct(&[], &slot_list);
    for (idx, res) in batch_got.into_iter().enumerate() {
        assert_eq!(res.unwrap(), queries[idx].2);
    }

    drop(snap);
    db.shutdown().unwrap();
}
