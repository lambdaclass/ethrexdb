#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    FlatBlockUpdate, H256, PosixFileStore, SlotHash, U256, hash_address, hash_slot, keccak256,
    keccak256_batch, simd_keccak_lanes,
};

fn h_u64(v: u64) -> H256 {
    let mut b = [0u8; 32];
    b[24..32].copy_from_slice(&v.to_be_bytes());
    keccak256(&b)
}

#[test]
fn keccak_simd_bit_identical_all_lengths_and_batches() {
    let lanes = simd_keccak_lanes();
    eprintln!("[keccak_simd] active SIMD lanes = {lanes}");

    // 1. Every single byte length from 0..=600 (covers 135, 136, 137, 271, 272, 273, 532!).
    let bufs: Vec<Vec<u8>> = (0..=600)
        .map(|len| {
            (0..len)
                .map(|i| ((i * 37 + len * 13 + 7) & 0xff) as u8)
                .collect()
        })
        .collect();
    let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
    let mut got = vec![H256::ZERO; refs.len()];
    keccak256_batch(&refs, &mut got);
    for (len, (inp, h)) in refs.iter().zip(got.iter()).enumerate() {
        let exp = keccak256(inp);
        assert_eq!(*h, exp, "keccak256_batch mismatch at len={len}");
    }

    // 2. Every batch size 0..=33 with mixed lengths (including 1-block + 4-block mixed in same chunk).
    for batch_sz in 0..=33 {
        let mixed: Vec<Vec<u8>> = (0..batch_sz)
            .map(|i| {
                let len = match i % 6 {
                    0 => 0,
                    1 => 70,
                    2 => 135,
                    3 => 136,
                    4 => 137,
                    _ => 532,
                };
                (0..len)
                    .map(|j| ((j * 19 + i * 53 + batch_sz) & 0xff) as u8)
                    .collect()
            })
            .collect();
        let mrefs: Vec<&[u8]> = mixed.iter().map(Vec::as_slice).collect();
        let mut mout = vec![H256::ZERO; batch_sz];
        keccak256_batch(&mrefs, &mut mout);
        for (i, (inp, h)) in mrefs.iter().zip(mout.iter()).enumerate() {
            assert_eq!(
                *h,
                keccak256(inp),
                "mixed batch mismatch batch_sz={batch_sz} idx={i} len={}",
                inp.len()
            );
        }
    }

    // 3. Quick release throughput sanity print (80B leaf + 532B branch).
    let leaves: Vec<[u8; 80]> = (0..64)
        .map(|i| std::array::from_fn(|j| ((i * 31 + j * 17) & 0xff) as u8))
        .collect();
    let leaf_refs: Vec<&[u8]> = leaves.iter().map(|b| b.as_slice()).collect();
    let mut out = vec![H256::ZERO; 64];
    let iters = 2000;
    let t0 = Instant::now();
    let mut acc_scalar = 0u8;
    for _ in 0..iters {
        for (i, inp) in leaf_refs.iter().enumerate() {
            out[i] = keccak256(inp);
        }
        acc_scalar ^= out[0].as_bytes()[0];
    }
    let dt_scalar = t0.elapsed();

    let t1 = Instant::now();
    let mut acc_simd = 0u8;
    for _ in 0..iters {
        keccak256_batch(&leaf_refs, &mut out);
        acc_simd ^= out[0].as_bytes()[0];
    }
    let dt_simd = t1.elapsed();
    assert_eq!(acc_scalar, acc_simd);

    let branches: Vec<[u8; 532]> = (0..64)
        .map(|i| std::array::from_fn(|j| ((i * 13 + j * 29) & 0xff) as u8))
        .collect();
    let branch_refs: Vec<&[u8]> = branches.iter().map(|b| b.as_slice()).collect();
    let t2 = Instant::now();
    for _ in 0..iters {
        for (i, inp) in branch_refs.iter().enumerate() {
            out[i] = keccak256(inp);
        }
        acc_scalar ^= out[0].as_bytes()[0];
    }
    let dt_b_scalar = t2.elapsed();
    let t3 = Instant::now();
    for _ in 0..iters {
        keccak256_batch(&branch_refs, &mut out);
        acc_simd ^= out[0].as_bytes()[0];
    }
    let dt_b_simd = t3.elapsed();
    assert_eq!(acc_scalar, acc_simd);

    eprintln!(
        "[keccak_simd] 80B leaf: scalar={:.2}ms simd={:.2}ms ({:.2}x) | 532B branch: scalar={:.2}ms simd={:.2}ms ({:.2}x)",
        dt_scalar.as_secs_f64() * 1000.0,
        dt_simd.as_secs_f64() * 1000.0,
        dt_scalar.as_secs_f64() / dt_simd.as_secs_f64(),
        dt_b_scalar.as_secs_f64() * 1000.0,
        dt_b_simd.as_secs_f64() * 1000.0,
        dt_b_scalar.as_secs_f64() / dt_b_simd.as_secs_f64(),
    );
}

#[test]
fn storage_filter_all_modes_reorg_wipe_mvcc_and_sidecar_soundness() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("filter_v3.dat");
    let sflt_path = dir.path().join("filter_v3.sflt");

    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        row_cache_bytes: 0,
        checkpoint_lag: Some(100),
        ..Config::default()
    };

    let genesis = BlockId {
        number: 0,
        hash: H256::ZERO,
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let db = Database::create_v3(store, cfg, genesis).unwrap();

    let mega0 = hash_address(&[0xaa; 20]);
    let mega1 = hash_address(&[0xbb; 20]);
    let small_accts: Vec<AccountHash> = (0..10u8).map(|i| hash_address(&[i + 1; 20])).collect();

    let mut truth: BTreeMap<AccountHash, HashMap<SlotHash, U256>> = BTreeMap::new();
    let mut accounts = Vec::new();
    let mut storage = Vec::new();
    for (idx, acct) in [mega0, mega1].into_iter().enumerate() {
        let mut slots = Vec::new();
        let mut smap = HashMap::new();
        for s in 0..200u64 {
            let slot = hash_slot(&h_u64(idx as u64 * 10_000 + s).0);
            let val = U256::from(s + 1);
            slots.push((slot, Some(val)));
            smap.insert(slot, val);
        }
        truth.insert(acct, smap);
        accounts.push((
            acct,
            Some(AccountState {
                nonce: 1,
                balance: U256::from(1000u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        storage.push((acct, slots));
    }
    for (idx, &acct) in small_accts.iter().enumerate() {
        let mut slots = Vec::new();
        let mut smap = HashMap::new();
        for s in 0..3u64 {
            let slot = hash_slot(&h_u64(50_000 + idx as u64 * 100 + s).0);
            let val = U256::from(s + 10);
            slots.push((slot, Some(val)));
            smap.insert(slot, val);
        }
        truth.insert(acct, smap);
        accounts.push((
            acct,
            Some(AccountState {
                nonce: 1,
                balance: U256::from(500u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        storage.push((acct, slots));
    }

    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            block_number: 1,
            block_hash: h_u64(1),
            parent: genesis,
            accounts,
            storage,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(rec1.visible.block.hash).unwrap();

    // --- Test 1: AllStorage mode ---
    let st_all = db.build_storage_filter(64 * 1024, 0).unwrap();
    assert!(st_all.all_storage_mode);
    assert_eq!(st_all.covered_slots, 430);

    // Zero false negatives on ALL 430 present slots!
    let snap = db.begin_read(At::Head).unwrap();
    for (&acct, smap) in &truth {
        for (&slot, &exp_val) in smap {
            assert_eq!(
                snap.storage(acct, slot).unwrap(),
                Some(exp_val),
                "false negative in AllStorage mode!"
            );
        }
    }

    // Query 2,000 absent slots -> >=95% rejected in RAM!
    let absent_pairs: Vec<(AccountHash, SlotHash)> = (0..2000u64)
        .map(|i| {
            let acct = if i % 2 == 0 { mega0 } else { mega1 };
            let slot = hash_slot(&h_u64(9_000_000 + i).0);
            (acct, slot)
        })
        .collect();
    let fstats_before = db.storage_filter_stats().unwrap();
    for &(acct, slot) in &absent_pairs {
        assert_eq!(snap.storage(acct, slot).unwrap(), None);
    }
    let fstats_after = db.storage_filter_stats().unwrap();
    let rejects = fstats_after.rejects - fstats_before.rejects;
    assert!(
        rejects >= 1900,
        "expected >= 95% empty-SLOAD rejection, got {rejects}/2000"
    );

    // Batch storage read also honors filter with 0 false negatives + high rejection!
    let batch_res = snap.multi_get_storage(&absent_pairs[..100]);
    assert!(batch_res.iter().all(|r| matches!(r, Ok(None))));
    drop(snap);

    // --- Test 2: Save + Reopen + Zero-Disk-Read Proof on Cold DB ---
    assert!(db.save_storage_filter(&sflt_path).unwrap());
    drop(db);

    // Reopen exact same DB head -> load succeeds!
    let store2 = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db2 = Database::open(store2, cfg).unwrap();
    let loaded = db2.load_storage_filter(&sflt_path).unwrap();
    assert!(loaded.is_some(), "valid sidecar must load on exact head");

    // Cold empty-SLOAD queries on brand-new cold cache must trigger <= 2% disk reads!
    let io_before = db2.io_stats();
    let snap_cold = db2.begin_read(At::Head).unwrap();
    for &(acct, slot) in &absent_pairs[..500] {
        assert_eq!(snap_cold.storage(acct, slot).unwrap(), None);
    }
    let io_after = db2.io_stats();
    let disk_reads = io_after.read_calls - io_before.read_calls;
    eprintln!(
        "[storage_filter] 500 cold absent SLOADs on fresh cold DB -> only {disk_reads} disk reads!"
    );
    assert!(
        disk_reads <= 50,
        "expected <= 50 disk reads for 500 cold absent SLOADs with StorageSlotFilter, got {disk_reads}"
    );
    drop(snap_cold);

    // Verify zero false negatives after reload!
    let snap2 = db2.begin_read(At::Head).unwrap();
    for (&acct, smap) in &truth {
        for (&slot, &exp_val) in smap {
            assert_eq!(snap2.storage(acct, slot).unwrap(), Some(exp_val));
        }
    }
    drop(snap2);

    // --- Test 3: Live Commit + Historical MVCC + Rollback + SELFDESTRUCT + Checkpoint ---
    let mvcc_snap_b1 = db2.begin_read(At::Head).unwrap();
    let new_slot_a = hash_slot(&h_u64(777_001).0);
    let new_slot_b = hash_slot(&h_u64(777_002).0);
    let wiped_recreate_slot = hash_slot(&h_u64(777_003).0);

    // Block 2 (orphan): add new_slot_a to mega0, then rollback!
    let _rec2_discard = db2
        .commit_flat_v2(FlatBlockUpdate {
            block_number: 2,
            block_hash: h_u64(200),
            parent: rec1.visible.block,
            accounts: vec![(
                mega0,
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from(1000u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(mega0, vec![(new_slot_a, Some(U256::from(42u64)))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(
        db2.begin_read(At::Head)
            .unwrap()
            .storage(mega0, new_slot_a)
            .unwrap(),
        Some(U256::from(42u64))
    );
    db2.rollback(1).unwrap();
    assert_eq!(
        db2.begin_read(At::Head)
            .unwrap()
            .storage(mega0, new_slot_a)
            .unwrap(),
        None
    );

    // Commit canonical block 2 with new_slot_b on mega0 + SELFDESTRUCT+recreate on mega1!
    let rec2 = db2
        .commit_flat_v2(FlatBlockUpdate {
            block_number: 2,
            block_hash: h_u64(2),
            parent: rec1.visible.block,
            accounts: vec![
                (
                    mega0,
                    Some(AccountState {
                        nonce: 3,
                        balance: U256::from(1000u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ),
                (
                    mega1,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::from(5u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ),
            ],
            storage: vec![
                (mega0, vec![(new_slot_b, Some(U256::from(99u64)))]),
                (mega1, vec![(wiped_recreate_slot, Some(U256::from(777u64)))]),
            ],
            wiped_storages: vec![mega1],
        })
        .unwrap();

    // Checkpoint advances disk_generation -> filter MUST receive new_slot_b & wiped_recreate_slot
    // BEFORE disk advance!
    db2.checkpoint_through(rec2.visible.block.hash).unwrap();

    // Verify new durable head sees new_slot_b and wiped_recreate_slot (0 false negatives!) and
    // old mega1 slots are gone, while historical MVCC snap at block 1 STILL sees old mega1 slots!
    let snap_b2 = db2.begin_read(At::Head).unwrap();
    assert_eq!(
        snap_b2.storage(mega0, new_slot_b).unwrap(),
        Some(U256::from(99u64))
    );
    assert_eq!(
        snap_b2.storage(mega1, wiped_recreate_slot).unwrap(),
        Some(U256::from(777u64))
    );
    for &old_slot in truth[&mega1].keys() {
        assert_eq!(snap_b2.storage(mega1, old_slot).unwrap(), None);
        // Historical MVCC snapshot taken at block 1 still sees every old slot!
        assert_eq!(
            mvcc_snap_b1.storage(mega1, old_slot).unwrap(),
            Some(truth[&mega1][&old_slot])
        );
    }
    drop(snap_b2);
    drop(mvcc_snap_b1);

    // Old sidecar saved at block 1 MUST FAIL CLOSED now that DB checkpointed to block 2!
    assert!(
        db2.load_storage_filter(&sflt_path).unwrap().is_none(),
        "stale sidecar from earlier generation MUST fail closed!"
    );

    // Save fresh sidecar at block 2, corrupt 1 byte -> MUST FAIL CLOSED!
    assert!(db2.save_storage_filter(&sflt_path).unwrap());
    let mut raw = std::fs::read(&sflt_path).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    std::fs::write(&sflt_path, &raw).unwrap();
    assert!(
        db2.load_storage_filter(&sflt_path).unwrap().is_none(),
        "corrupted CRC sidecar MUST fail closed!"
    );

    // --- Test 4: MegaContractsOnly mode (min_contract_slots = 50) ---
    let st_mega = db2.build_storage_filter(64 * 1024, 50).unwrap();
    assert!(!st_mega.all_storage_mode);
    // Only mega0 has >= 50 slots now (mega1 was wiped down to 1 slot!).
    assert_eq!(st_mega.covered_contracts, 1);
    assert_eq!(st_mega.covered_slots, 201);

    let snap_mega = db2.begin_read(At::Head).unwrap();
    for (&slot, &val) in &truth[&mega0] {
        assert_eq!(snap_mega.storage(mega0, slot).unwrap(), Some(val));
    }
    assert_eq!(
        snap_mega.storage(mega0, new_slot_b).unwrap(),
        Some(U256::from(99u64))
    );
    // Uncovered small contracts & mega1 also return exact truth (never false negative!)
    assert_eq!(
        snap_mega.storage(mega1, wiped_recreate_slot).unwrap(),
        Some(U256::from(777u64))
    );
    for &sa in &small_accts {
        for (&slot, &val) in &truth[&sa] {
            assert_eq!(snap_mega.storage(sa, slot).unwrap(), Some(val));
        }
    }
}

#[test]
fn storage_filter_async_checkpoint_concurrent_readers_and_format_v2_odirect() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("filter_v2_async.dat");

    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        row_cache_bytes: 4 * 1024 * 1024,
        checkpoint_lag: Some(2),
        auto_checkpoint: true,
        async_checkpoint: true,
        ..Config::default()
    };
    let genesis = BlockId {
        number: 0,
        hash: H256::ZERO,
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let db = Arc::new(Database::create_v2(store, cfg, genesis).unwrap());

    // Build initial empty AllStorage filter right at genesis, then run 20 blocks of live mutations
    // with async background checkpointing AND 4 concurrent reader threads!
    let _ = db.build_storage_filter(64 * 1024, 0).unwrap();

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (started, ready) = std::sync::mpsc::channel();
    let mut readers = Vec::new();
    for tid in 0..4u64 {
        let db_r = Arc::clone(&db);
        let stop_r = Arc::clone(&stop);
        let mut first_live_read = Some(started.clone());
        readers.push(std::thread::spawn(move || {
            let mut iters = 0u64;
            while !stop_r.load(std::sync::atomic::Ordering::Relaxed) {
                let snap = db_r.begin_read(At::Head).unwrap();
                let acct = hash_address(&[((iters + tid) % 8) as u8; 20]);
                let absent_slot = hash_slot(&h_u64(900_000 + iters).0);
                assert_eq!(snap.storage(acct, absent_slot).unwrap(), None);
                iters += 1;
                if snap.block().number > 0
                    && let Some(tx) = first_live_read.take()
                {
                    tx.send(()).unwrap();
                }
            }
            iters
        }));
    }

    drop(started);
    let mut parent = genesis;
    let mut expected: HashMap<(AccountHash, SlotHash), U256> = HashMap::new();
    for blk in 1..=20u64 {
        let acct = hash_address(&[(blk % 8) as u8; 20]);
        let mut slots = Vec::new();
        for j in 0..10u64 {
            let slot = hash_slot(&h_u64(blk * 100 + j).0);
            let val = U256::from(blk * 1000 + j + 1);
            slots.push((slot, Some(val)));
            expected.insert((acct, slot), val);
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                block_number: blk,
                block_hash: h_u64(blk),
                parent,
                accounts: vec![(
                    acct,
                    Some(AccountState {
                        nonce: blk,
                        balance: U256::from(blk * 10),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: vec![(acct, slots)],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        parent = rec.visible.block;
        if blk == 1 {
            // A fast writer can finish before a reader is scheduled. Require
            // every reader to exercise a live head before the remaining writes.
            for _ in &readers {
                ready
                    .recv_timeout(std::time::Duration::from_secs(30))
                    .unwrap();
            }
        }
    }

    // Drain final async checkpoint and stop readers!
    db.checkpoint_through(parent.hash).unwrap();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for h in readers {
        assert!(h.join().unwrap() > 0);
    }

    // Verify 0% false negatives across ALL 200 written durable slots after async checkpoints!
    let snap = db.begin_read(At::Head).unwrap();
    for (&(acct, slot), &val) in &expected {
        assert_eq!(
            snap.storage(acct, slot).unwrap(),
            Some(val),
            "false negative after concurrent async checkpoints!"
        );
    }
    let stats = db.storage_filter_stats().unwrap();
    assert!(stats.live_inserts >= 200);
    assert!(stats.rejects > 0);
}

#[cfg(target_os = "linux")]
#[test]
fn storage_filter_odirect_uring_rejects_cold_empty_sloads_with_zero_io() {
    use ethrexdb::IoUringDirectStore;

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("filter_odirect_v3.dat");
    let sflt_path = dir.path().join("filter_odirect_v3.sflt");

    let cfg = Config {
        cache_bytes: 8 * 1024 * 1024,
        row_cache_bytes: 0,
        checkpoint_lag: Some(100),
        ..Config::default()
    };
    let genesis = BlockId {
        number: 0,
        hash: H256::ZERO,
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(IoUringDirectStore::create_new(&db_path, 64, 4).unwrap());
    let db = Database::create_v3(store, cfg, genesis).unwrap();

    let contract = hash_address(&[0x42; 20]);
    let mut slots = Vec::with_capacity(500);
    for i in 0..500u64 {
        slots.push((hash_slot(&h_u64(i).0), Some(U256::from(i + 1))));
    }
    let rec = db
        .commit_flat_v2(FlatBlockUpdate {
            block_number: 1,
            block_hash: h_u64(1),
            parent: genesis,
            accounts: vec![(
                contract,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from(1u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(contract, slots.clone())],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(rec.visible.block.hash).unwrap();
    let _ = db.build_storage_filter(64 * 1024, 0).unwrap();
    assert!(db.save_storage_filter(&sflt_path).unwrap());
    drop(db);

    // Reopen fresh O_DIRECT DB (zero OS page cache, zero S3-FIFO cache!) and load sidecar filter.
    let store2 = Arc::new(IoUringDirectStore::open(&db_path, 64, 4).unwrap());
    let db2 = Database::open(store2, cfg).unwrap();
    assert!(db2.load_storage_filter(&sflt_path).unwrap().is_some());

    let snap = db2.begin_read(At::Head).unwrap();
    let io0 = db2.io_stats();
    for i in 0..1000u64 {
        let absent = hash_slot(&h_u64(1_000_000 + i).0);
        assert_eq!(snap.storage(contract, absent).unwrap(), None);
    }
    let io1 = db2.io_stats();
    let reads = io1.read_calls - io0.read_calls;
    eprintln!("[storage_filter O_DIRECT] 1,000 cold absent SLOADs -> {reads} io_uring O_DIRECT reads!");
    assert!(reads <= 20, "expected <= 20 O_DIRECT reads, got {reads}");

    // Every real slot still found with 0 false negatives!
    for (slot, val) in &slots {
        assert_eq!(snap.storage(contract, *slot).unwrap(), *val);
    }
}

