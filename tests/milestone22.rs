#![forbid(unsafe_code)]

//! Milestone 22 Verification Suite (Zero Format v5 On-Disk Changes):
//! 1. Zero-downtime online MVCC hot backup (`Database::snapshot_to_file` &
//!    `EthrexStateStore::snapshot_to_file`) executing concurrently with live Format v5 commits,
//!    `SELFDESTRUCT`+recreate wipes, background async checkpoints, and compaction — verifying
//!    0 leaks, bit-identical canonical `state_root`, full `scrub_all_pages()`, and cryptographic
//!    `get_proof_v5` on every hot-copied snapshot!
//! 2. Core-0 `build_v2_inline_merkle_overlay` refactor parity: `SlotSliceRef::Multi` duplicate
//!    contract/slot last-write-wins ordering, inline `OverlayBloom` + `accounts_sorted` +
//!    `storage_by_account`, parallel `parent_accounts_batch_with_pool` (`>= 32` cold accounts),
//!    and parallel `run_unified_wave` decode (`>= 64` anchors).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tempfile::tempdir;

use ethrexdb::codec::AccountState;
use ethrexdb::io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
use ethrexdb::io::uring::{IoUringDirectStore, RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, EthrexStateStore, FlatBlockUpdate, H256, NibblePath, PageStore, SlotHash,
    U256, keccak256, verify_mpt_proof,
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
fn milestone22_zero_downtime_online_mvcc_hot_backup_under_concurrent_commits_and_compaction() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m22_live_src.dat");

    let mut initial: Vec<BulkFlatAccount> = Vec::with_capacity(256);
    let mut contracts = Vec::with_capacity(128);
    for c in 0..128u64 {
        let acct = AccountHash(hash_tag(b"m22_snap_c", c));
        contracts.push(acct);
        let slots = (0..64u64)
            .map(|s| (slot_h(c, s), U256::from_u64(10_000 + c * 100 + s)))
            .collect();
        initial.push((acct, make_account(1, 5_000 + c, EMPTY_TRIE_HASH), slots));
    }
    for e in 0..128u64 {
        let acct = AccountHash(hash_tag(b"m22_snap_e", e));
        initial.push((acct, make_account(1, 100 + e, EMPTY_TRIE_HASH), Vec::new()));
    }
    sort_bulk_accounts(&mut initial);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(1)
        .max_pending_sealed(8);

    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m22_snap_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        db.shutdown().unwrap();
    }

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

    let db = Arc::new(Database::open(raw_store, cfg).unwrap());
    let eth_store = EthrexStateStore::new(Arc::clone(&db));
    let done = Arc::new(AtomicBool::new(false));

    // Spawn concurrent hot-backup thread taking 3 online MVCC snapshots while blocks 2..=26 commit
    // and checkpoint continuously on the main thread!
    let snap_store = eth_store.clone();
    let snap_done = Arc::clone(&done);
    let snap_dir = dir.path().to_path_buf();
    let backup_handle = std::thread::spawn(move || {
        let mut reports = Vec::new();
        for idx in 0..3usize {
            let dst = snap_dir.join(format!("hot_backup_{idx}.dat"));
            let t0 = Instant::now();
            let rep = snap_store.snapshot_to_file(&dst).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[M22 Online Hot Backup #{idx}] gen={} blk=#{} pages={} ({:.2} ms)",
                rep.generation, rep.block_number, rep.total_pages, ms
            );
            reports.push(rep);
            if !snap_done.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(8));
            }
        }
        reports
    });

    // Live writer: commit 25 Format v5 blocks with `V2BlockCommitSession`, wipes, and checkpoints!
    let mut parent = db.begin_read(At::Head).unwrap().block();
    for blk in 2..=26u64 {
        let mut sess = db
            .begin_v2_block_session(parent, blk, hash_tag(b"m22_snap_blk", blk))
            .unwrap();
        let wiped = if blk % 5 == 0 {
            vec![contracts[(blk as usize) % contracts.len()]]
        } else {
            Vec::new()
        };
        let mut storage = Vec::new();
        for k in 0..8usize {
            let c_idx = ((blk as usize) * 7 + k) % contracts.len();
            let delta = vec![
                (
                    slot_h(c_idx as u64, blk % 64),
                    Some(U256::from_u64(500_000 + blk * 100 + k as u64)),
                ),
                (slot_h(c_idx as u64, (blk + 31) % 64), None),
            ];
            sess.submit_storage_deltas(contracts[c_idx], &delta, wiped.contains(&contracts[c_idx]));
            storage.push((contracts[c_idx], delta));
        }
        let accounts = vec![(
            contracts[(blk as usize) % contracts.len()],
            Some(make_account(blk, 9_000 + blk, EMPTY_TRIE_HASH)),
        )];
        sess.submit_account_deltas(&accounts);
        let receipt = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: hash_tag(b"m22_snap_blk", blk),
                accounts,
                storage,
                wiped_storages: wiped,
            })
            .unwrap();
        if blk % 4 == 0 {
            db.checkpoint_through(receipt.visible.block.hash).unwrap();
        }
        parent = receipt.visible.block;
    }
    done.store(true, Ordering::Relaxed);
    let reports = backup_handle.join().unwrap();

    // Verify EVERY single hot backup independently:
    //  1. Opens cleanly as Format v5
    //  2. `audit_allocator_and_stats()` -> 0 leaks!
    //  3. `scrub_all_pages()` -> bit-identical canonical `state_root`!
    //  4. Cryptographic `get_proof_v5` passes `verify_mpt_proof`!
    for rep in &reports {
        assert_eq!(rep.format_major, 5);
        assert!(rep.total_pages >= 2);
        let snap_io: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&rep.path).unwrap());
        let snap_db = Database::open(
            snap_io,
            Config::default()
                .cache_bytes(8 * 1024 * 1024)
                .async_checkpoint(false),
        )
        .unwrap();
        assert!(snap_db.is_format_v5());
        assert_eq!(snap_db.durable_head().generation, rep.generation);
        assert_eq!(snap_db.durable_head().block.state_root, rep.state_root);

        let (audit, stats) = snap_db.audit_allocator_and_stats().unwrap();
        assert_eq!(audit.next_id, rep.total_pages);
        assert!(stats.leaf_pages > 0);

        let scrub = snap_db.scrub_all_pages().unwrap();
        assert_eq!(scrub.state_root, rep.state_root);

        let view = snap_db.begin_read(At::Head).unwrap();
        let proof = view
            .get_proof_v5(contracts[0], &[slot_h(0, 0), slot_h(0, 999)])
            .unwrap();
        let acct_rlp = proof.state.map(|a| a.encode_rlp());
        let verified_rlp = verify_mpt_proof(
            rep.state_root,
            &NibblePath::from_account(contracts[0]),
            &proof.account_proof,
        )
        .unwrap();
        assert_eq!(verified_rlp, acct_rlp);
        snap_db.shutdown().unwrap();
    }

    // Source DB must also remain 100% healthy!
    db.checkpoint_through(parent.hash).unwrap();
    db.scrub_all_pages().unwrap();
    db.shutdown().unwrap();
}

#[test]
fn milestone22_finish_core0_inline_bloom_multi_slot_slices_and_parallel_parent_decode() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m22_core0_parity.dat");

    // Seed 96 contracts x 48 slots + 96 EOAs so `parent_accounts_batch_with_pool` (`>= 32`)
    // and `run_unified_wave` parallel decode (`>= 64`) BOTH trigger in a single block!
    let mut initial: Vec<BulkFlatAccount> = Vec::with_capacity(192);
    let mut contracts = Vec::with_capacity(96);
    let mut eoas = Vec::with_capacity(96);
    for c in 0..96u64 {
        let acct = AccountHash(hash_tag(b"m22_c0_c", c));
        contracts.push(acct);
        let slots = (0..48u64)
            .map(|s| (slot_h(c, s), U256::from_u64(1_000 + c * 64 + s)))
            .collect();
        initial.push((acct, make_account(1, 2_000 + c, EMPTY_TRIE_HASH), slots));
    }
    for e in 0..96u64 {
        let acct = AccountHash(hash_tag(b"m22_c0_e", e));
        eoas.push(acct);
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
            hash_tag(b"m22_c0_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        db.shutdown().unwrap();
    }

    // Reopen COLD so `parent_accounts_batch_with_pool` & `run_unified_wave` both take parallel paths!
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db = Database::open(store, cfg).unwrap();
    let parent = db.begin_read(At::Head).unwrap().block();

    // Craft adversarial `FlatBlockUpdate` with:
    // - 80 cold account mutations (`>= 32` -> triggers parallel `parent_accounts_batch_with_pool`)
    // - 72 contracts mutated (`>= 64` anchors -> triggers parallel `run_unified_wave` decode)
    // - Contract 0 appearing TWICE in `update.storage` (`SlotSliceRef::Multi`) with overlapping
    //   same-slot overwrites (`slot 0`: 111 -> 222 -> 333; `slot 1`: 444 -> Some(ZERO) delete!)
    // - Contract 1 wiped (`SELFDESTRUCT`) & recreated with new slot!
    // - EOA 0 deleted (`Some(None)`)!
    let mut accounts = Vec::new();
    accounts.push((eoas[0], None)); // deleted account!
    for (i, &eoa) in eoas.iter().skip(1).take(79).enumerate() {
        accounts.push((eoa, Some(make_account(2, 7_000 + i as u64, EMPTY_TRIE_HASH))));
    }
    accounts.push((contracts[1], Some(make_account(2, 8_888, EMPTY_TRIE_HASH))));

    let mut storage = Vec::new();
    // Contract 0 — first slice
    storage.push((
        contracts[0],
        vec![
            (slot_h(0, 0), Some(U256::from_u64(111))),
            (slot_h(0, 1), Some(U256::from_u64(444))),
            (slot_h(0, 0), Some(U256::from_u64(222))),
        ],
    ));
    // Contract 1 — wiped & recreated
    storage.push((
        contracts[1],
        vec![(slot_h(1, 5), Some(U256::from_u64(77_777)))],
    ));
    // Contracts 2..72
    for (c, &acct) in contracts.iter().enumerate().take(72).skip(2) {
        storage.push((
            acct,
            vec![
                (slot_h(c as u64, 0), Some(U256::from_u64(90_000 + c as u64))),
                (slot_h(c as u64, 2), None),
            ],
        ));
    }
    // Contract 0 — SECOND slice (must win over first slice in producer order!)
    storage.push((
        contracts[0],
        vec![
            (slot_h(0, 0), Some(U256::from_u64(333))),
            (slot_h(0, 1), Some(U256::ZERO)), // zero normalizes to delete!
            (slot_h(0, 500), Some(U256::from_u64(555))),
        ],
    ));

    let receipt = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: hash_tag(b"m22_c0_blk", 2),
            accounts,
            storage,
            wiped_storages: vec![contracts[1]],
        })
        .unwrap();

    // Verify uncommitted overlay reads (`OverlayBloom` + `accounts_sorted` + `storage_by_account`)!
    {
        let snap = db.begin_read(At::Head).unwrap();
        assert_eq!(snap.get_account_direct(eoas[0]).unwrap(), None);
        assert_eq!(
            snap.get_storage_direct(contracts[0], slot_h(0, 0)).unwrap(),
            Some(U256::from_u64(333).0)
        );
        assert_eq!(
            snap.get_storage_direct(contracts[0], slot_h(0, 1)).unwrap(),
            None
        );
        assert_eq!(
            snap.get_storage_direct(contracts[0], slot_h(0, 500))
                .unwrap(),
            Some(U256::from_u64(555).0)
        );
        assert_eq!(
            snap.get_storage_direct(contracts[1], slot_h(1, 0)).unwrap(),
            None // wiped!
        );
        assert_eq!(
            snap.get_storage_direct(contracts[1], slot_h(1, 5)).unwrap(),
            Some(U256::from_u64(77_777).0)
        );
        // Proof over uncommitted overlay exercises `accounts_sorted` & `storage_by_account`!
        let proof = snap
            .get_proof_v5(contracts[0], &[slot_h(0, 0), slot_h(0, 1), slot_h(0, 500)])
            .unwrap();
        let acct_rlp = proof.state.map(|a| a.encode_rlp());
        let verified_rlp = verify_mpt_proof(
            receipt.visible.block.state_root,
            &NibblePath::from_account(contracts[0]),
            &proof.account_proof,
        )
        .unwrap();
        assert_eq!(verified_rlp, acct_rlp);
    }

    // Checkpoint and verify exact Yellow Paper state root + full scrub!
    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        receipt.visible.block.state_root
    );
    db.scrub_all_pages().unwrap();
    db.shutdown().unwrap();
}
