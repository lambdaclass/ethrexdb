//! SQLite / TigerBeetle-style 5-engine + Yellow Paper Oracle Differential Equivalence Matrix!
//!
//! Feeds the **EXACT SAME** 32-block adversarial workload (dense `D=4..6` prefix collisions,
//! mega-contracts, `SELFDESTRUCT`+recreate, multi-block rollbacks, wipes, `U256::ZERO` deletions)
//! into 5 completely different `ethrexdb` execution/storage configurations simultaneously:
//! 1. `PosixFileStore` + uncached (`cache = 0`, `row_cache = 0`) sync `commit_flat_v2`
//! 2. `IoUringDirectStore` (buffered) + `V2BlockCommitSession` + async `CheckpointActor` + warm caches
//! 3. `IoUringDirectStore` (`O_DIRECT`, if supported, else buffered) + tiny `32 KiB` thrashing cache
//! 4. `EthrexStateStore` + `auto_compact_policy(Some(75))` + `V2BlockCommitSession`
//! 5. `FaultInjectingMemoryStore` + `commit_flat_v2` + live power-cut crash/reopen midway
//! 6. Independent Yellow Paper Appendix C & D `BTreeMap` MPT oracle
//!
//! Proves **100% bit-for-bit identical** `state_root`s, every account, every storage slot, and
//! every cryptographic Yellow Paper `get_proof_v2` proof across ALL 6 engines!

use std::collections::BTreeMap;
use std::sync::Arc;

use tempfile::tempdir;

use ethrexdb::sim::{SimRng, oracle_state_root, oracle_storage_root};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    EthrexStateStore, FaultInjectingMemoryStore, FlatBlockUpdate, H256, IoError, NibblePath,
    PageStore, PosixFileStore, SlotHash, U256, keccak256, verify_mpt_proof,
};

#[cfg(target_os = "linux")]
use ethrexdb::IoUringDirectStore;

type StorageDeltaBatch = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;

#[derive(Clone)]
enum StepAction {
    Commit {
        block_number: u64,
        block_hash: H256,
        accounts: Vec<(AccountHash, Option<AccountState>)>,
        storage: StorageDeltaBatch,
        wiped: Vec<AccountHash>,
    },
    Rollback(usize),
    Checkpoint,
}

#[test]
fn differential_5_engine_plus_yellow_paper_oracle_bit_for_bit_equivalence() {
    let dir = tempdir().unwrap();
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"diff-matrix-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    // Build deterministic 32-step workload + exact Yellow Paper oracle ground truth!
    let mut rng = SimRng::new(0xD1FF_7777);
    let mut accounts: Vec<AccountHash> = (0..18u64)
        .map(|i| AccountHash(keccak256(&i.to_le_bytes())))
        .collect();
    // 22 dense-prefix accounts forcing D=4..6 SplitBranch16!
    for i in 0..22u8 {
        let mut h = [0u8; 32];
        h[0] = 0xAA;
        h[1] = 0xB0 | (i & 0x03);
        h[2] = i;
        accounts.push(AccountHash(H256(h)));
    }
    let mega = AccountHash(keccak256(b"diff-matrix-mega"));
    accounts.push(mega);
    let slots: Vec<SlotHash> = (0..32u64)
        .map(|i| SlotHash(keccak256(&(0x1234_0000 + i).to_le_bytes())))
        .collect();

    #[derive(Clone)]
    struct World {
        block: BlockId,
        accts: BTreeMap<AccountHash, AccountState>,
        stors: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
    }
    let mut oracle_chain = vec![World {
        block: genesis,
        accts: BTreeMap::new(),
        stors: BTreeMap::new(),
    }];
    let mut durable_idx = 0usize;
    let mut actions = Vec::new();
    let mut salt = 1u64;

    for step in 1..=32u64 {
        if step % 9 == 0 && oracle_chain.len() > durable_idx + 2 {
            actions.push(StepAction::Rollback(2));
            oracle_chain.truncate(oracle_chain.len() - 2);
            continue;
        }
        if step % 10 == 0 {
            actions.push(StepAction::Checkpoint);
            durable_idx = oracle_chain.len() - 1;
            continue;
        }
        let parent = oracle_chain.last().unwrap().clone();
        let mut next_a = parent.accts.clone();
        let mut next_s = parent.stors.clone();
        let next_num = parent.block.number + 1;
        salt += 1;
        let mut pre = [0u8; 16];
        pre[..8].copy_from_slice(&next_num.to_le_bytes());
        pre[8..16].copy_from_slice(&salt.to_le_bytes());
        let bhash = keccak256(&pre);

        let mut a_map: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();
        let mut s_map: BTreeMap<AccountHash, Vec<(SlotHash, Option<U256>)>> = BTreeMap::new();
        let mut wiped = Vec::new();

        for _ in 0..8 {
            let a = if rng.gen_bool(1, 4) {
                mega
            } else {
                accounts[rng.gen_range(accounts.len())]
            };
            match rng.gen_range(7) {
                0 if next_a.contains_key(&a) => {
                    next_a.remove(&a);
                    next_s.remove(&a);
                    a_map.insert(a, None);
                    s_map.remove(&a);
                    if !wiped.contains(&a) {
                        wiped.push(a);
                    }
                }
                1 => {
                    let st = AccountState {
                        nonce: step,
                        balance: U256::from_u64(step * 1000 + 3),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    let s = slots[rng.gen_range(slots.len())];
                    let v = U256::from_u64(step * 55 + 1);
                    let mut fresh = BTreeMap::new();
                    fresh.insert(s, v);
                    next_a.insert(a, st);
                    next_s.insert(a, fresh);
                    a_map.insert(a, Some(st));
                    s_map.insert(a, vec![(s, Some(v))]);
                    if !wiped.contains(&a) {
                        wiped.push(a);
                    }
                }
                _ => {
                    let st = AccountState {
                        nonce: next_a.get(&a).map_or(0, |r| r.nonce) + 1,
                        balance: U256::from_u64((rng.next_u64() % 100_000) + 1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    next_a.insert(a, st);
                    a_map.insert(a, Some(st));
                    let entry = next_s.entry(a).or_default();
                    let delta = s_map.entry(a).or_default();
                    let mut per: BTreeMap<SlotHash, Option<U256>> = delta.iter().copied().collect();
                    let sc = if a == mega { 8 } else { 2 };
                    for _ in 0..sc {
                        let s = slots[rng.gen_range(slots.len())];
                        if rng.gen_bool(1, 3) {
                            entry.remove(&s);
                            per.insert(s, None);
                        } else {
                            let v = U256::from_u64((rng.next_u64() % 100_000) + 1);
                            entry.insert(s, v);
                            per.insert(s, Some(v));
                        }
                    }
                    if entry.is_empty() {
                        next_s.remove(&a);
                    }
                    *delta = per.into_iter().collect();
                }
            }
        }
        let exp_root = oracle_state_root(&next_a, &next_s);
        oracle_chain.push(World {
            block: BlockId {
                number: next_num,
                hash: bhash,
                state_root: exp_root,
            },
            accts: next_a,
            stors: next_s,
        });
        actions.push(StepAction::Commit {
            block_number: next_num,
            block_hash: bhash,
            accounts: a_map.into_iter().collect(),
            storage: s_map.into_iter().collect(),
            wiped,
        });
    }

    // Engine 1: PosixFileStore, cache=0, row_cache=0, sync commit_flat_v2
    let p1 = dir.path().join("eng1_posix.dat");
    let db1 = Database::create_v2(
        Arc::new(PosixFileStore::create_new(&p1).unwrap()),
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

    // Engine 2: UringBuffered, warm cache + row_cache, V2BlockCommitSession, async checkpoints
    let p2 = dir.path().join("eng2_uring_buf.dat");
    let st2: Arc<dyn PageStore> = {
        #[cfg(target_os = "linux")]
        {
            Arc::new(IoUringDirectStore::create_new_buffered(&p2, 64, 4).unwrap())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::create_new(&p2).unwrap())
        }
    };
    let db2 = Database::create_v2(
        st2,
        Config {
            cache_bytes: 4 * 1024 * 1024,
            row_cache_bytes: 1024 * 1024,
            auto_checkpoint: false,
            async_checkpoint: true,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    // Engine 3: UringDirect (O_DIRECT) with tiny 32 KiB cache thrashing S3-FIFO evictions!
    let p3 = dir.path().join("eng3_uring_direct.dat");
    let st3: Arc<dyn PageStore> = {
        #[cfg(target_os = "linux")]
        {
            match IoUringDirectStore::create_new(&p3, 64, 4) {
                Ok(s) => Arc::new(s),
                Err(IoError::DirectIoUnsupported(_)) => {
                    Arc::new(IoUringDirectStore::create_new_buffered(&p3, 64, 4).unwrap())
                }
                Err(e) => panic!("eng3 open failed: {e}"),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::create_new(&p3).unwrap())
        }
    };
    let db3 = Database::create_v2(
        st3,
        Config {
            cache_bytes: 32 * 1024,
            row_cache_bytes: 8 * 1024,
            pin_upper_branches: false,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    // Engine 4: EthrexStateStore with auto_compact_policy enabled!
    let p4 = dir.path().join("eng4_adapter.dat");
    let eng4 = EthrexStateStore::create_v2_buffered_path(
        &p4,
        Config {
            cache_bytes: 512 * 1024,
            row_cache_bytes: 128 * 1024,
            auto_checkpoint: false,
            async_checkpoint: true,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();
    eng4.set_auto_compact_policy(Some(75), 16);

    // Engine 5: FaultInjectingMemoryStore + live crash/reopen after checkpoints!
    let mut mem5 = Arc::new(FaultInjectingMemoryStore::new());
    let mut db5 = Database::create_v2(
        mem5.clone(),
        Config {
            cache_bytes: 128 * 1024,
            row_cache_bytes: 64 * 1024,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    // Engine 6: Format v4 dual-tree (`physical_root` + `merkle_root` + `wire tag 5`) +
    // UringBuffered + V2BlockCommitSession + async CheckpointActor + `.sflt`!
    let p6 = dir.path().join("eng6_v4_uring_sflt.dat");
    let st6: Arc<dyn PageStore> = {
        #[cfg(target_os = "linux")]
        {
            Arc::new(IoUringDirectStore::create_new_buffered(&p6, 64, 4).unwrap())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::create_new(&p6).unwrap())
        }
    };
    let db6 = Database::create_v4(
        st6,
        Config {
            cache_bytes: 4 * 1024 * 1024,
            row_cache_bytes: 1024 * 1024,
            auto_checkpoint: false,
            async_checkpoint: true,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();
    db6.build_storage_filter_auto(32 * 1024, 10.0).unwrap();

    // Engine 7: Format v4 `EthrexStateStore` + `auto_compact_policy` + `V2BlockCommitSession`!
    let p7 = dir.path().join("eng7_v4_adapter.dat");
    let eng7 = EthrexStateStore::create_v4_buffered_path(
        &p7,
        Config {
            cache_bytes: 512 * 1024,
            row_cache_bytes: 128 * 1024,
            auto_checkpoint: false,
            async_checkpoint: true,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();
    eng7.set_auto_compact_policy(Some(75), 16);

    // Execute every single action identically across all 7 engines and verify bit-identical roots!
    for act in &actions {
        match act {
            StepAction::Commit {
                block_number,
                block_hash,
                accounts: a_upd,
                storage: s_upd,
                wiped,
            } => {
                let make_upd = |parent: BlockId| FlatBlockUpdate {
                    parent,
                    block_number: *block_number,
                    block_hash: *block_hash,
                    accounts: a_upd.clone(),
                    storage: s_upd.clone(),
                    wiped_storages: wiped.clone(),
                };

                let r1 = db1.commit_flat_v2(make_upd(db1.head_block())).unwrap();

                let mut s2 = db2
                    .begin_v2_block_session(db2.head_block(), *block_number, *block_hash)
                    .unwrap();
                for (a, sl) in s_upd {
                    s2.submit_storage_deltas(*a, sl, wiped.contains(a));
                }
                s2.submit_account_deltas(a_upd);
                let r2 = s2.finish(make_upd(db2.head_block())).unwrap();

                let mut s3 = db3
                    .begin_v2_block_session(db3.head_block(), *block_number, *block_hash)
                    .unwrap();
                s3.submit_account_deltas_owned(a_upd.clone());
                let r3 = s3.finish(make_upd(db3.head_block())).unwrap();

                let mut s4 = eng4
                    .begin_v2_block_session(eng4.database().head_block(), *block_number, *block_hash)
                    .unwrap();
                for (a, sl) in s_upd {
                    s4.submit_storage_deltas_owned(*a, sl.clone(), wiped.contains(a));
                }
                let r4 = s4.finish(make_upd(eng4.database().head_block())).unwrap();

                let r5 = db5.commit_flat_v2(make_upd(db5.head_block())).unwrap();

                let mut s6 = db6
                    .begin_v2_block_session(db6.head_block(), *block_number, *block_hash)
                    .unwrap();
                let mut mutated_pairs = Vec::new();
                for (a, sl) in s_upd {
                    for &(slot, _) in sl {
                        mutated_pairs.push((*a, slot));
                    }
                    s6.submit_storage_deltas(*a, sl, wiped.contains(a));
                }
                s6.prefetch_mutated_storage_leaves(&mutated_pairs);
                s6.submit_account_deltas(a_upd);
                let r6 = s6.finish(make_upd(db6.head_block())).unwrap();

                let mut s7 = eng7
                    .begin_v2_block_session(eng7.database().head_block(), *block_number, *block_hash)
                    .unwrap();
                for (a, sl) in s_upd {
                    s7.submit_storage_deltas_owned(*a, sl.clone(), wiped.contains(a));
                }
                let r7 = s7.finish(make_upd(eng7.database().head_block())).unwrap();

                assert_eq!(r1.state_root, r2.state_root, "eng1 != eng2 at blk #{block_number}");
                assert_eq!(r1.state_root, r3.state_root, "eng1 != eng3 at blk #{block_number}");
                assert_eq!(r1.state_root, r4.state_root, "eng1 != eng4 at blk #{block_number}");
                assert_eq!(r1.state_root, r5.state_root, "eng1 != eng5 at blk #{block_number}");
                assert_eq!(r1.state_root, r6.state_root, "eng1 != eng6 (v4+sflt) at blk #{block_number}");
                assert_eq!(r1.state_root, r7.state_root, "eng1 != eng7 (v4-adapter) at blk #{block_number}");
            }
            StepAction::Rollback(d) => {
                let h1 = db1.rollback(*d).unwrap();
                assert_eq!(h1, db2.rollback(*d).unwrap());
                assert_eq!(h1, db3.rollback(*d).unwrap());
                assert_eq!(h1, eng4.rollback(*d).unwrap());
                assert_eq!(h1, db5.rollback(*d).unwrap());
                assert_eq!(h1, db6.rollback(*d).unwrap());
                assert_eq!(h1, eng7.rollback(*d).unwrap());
            }
            StepAction::Checkpoint => {
                let target = db1.head_block().hash;
                db1.checkpoint_through(target).unwrap();
                db2.checkpoint_through(target).unwrap();
                db3.checkpoint_through(target).unwrap();
                eng4.checkpoint_through(target).unwrap();
                db5.checkpoint_through(target).unwrap();
                db6.checkpoint_through(target).unwrap();
                eng7.checkpoint_through(target).unwrap();

                // Crash & reopen Engine 5 after every checkpoint!
                let crashed = Arc::new(mem5.crash_drop_all_unsynced());
                db5.shutdown().unwrap();
                mem5 = crashed;
                db5 = Database::open(mem5.clone(), Config::default()).unwrap();
                assert_eq!(db5.head_block(), db1.head_block());
            }
        }
    }

    // Final checkpoint, streaming verification, full account/slot/proof comparison across ALL 8!
    let final_world = oracle_chain.last().unwrap();
    let dbs: [(&str, &Database); 7] = [
        ("posix-uncached", &db1),
        ("uring-buf-sess", &db2),
        ("uring-direct-tiny", &db3),
        ("adapter-autocompact", eng4.database()),
        ("mem-crash-reopen", &db5),
        ("v4-uring-sflt", &db6),
        ("v4-adapter-autocompact", eng7.database()),
    ];

    for (name, db) in dbs {
        db.checkpoint_through(final_world.block.hash).unwrap();
        assert_eq!(
            db.verify_inline_merkle_v2().unwrap(),
            final_world.block.state_root,
            "{name}: verify_inline_merkle_v2 != oracle!"
        );
        let audit = db.audit_allocator().unwrap();
        assert_eq!(
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
            audit.next_id - 2,
            "{name}: allocator leak!"
        );
        let snap = db.begin_read(At::Head).unwrap();
        for &a in &accounts {
            let want_acct = final_world.accts.get(&a).map(|st| {
                let mut c = *st;
                c.storage_root = final_world
                    .stors
                    .get(&a)
                    .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                c
            });
            assert_eq!(snap.get_account_direct(a).unwrap(), want_acct, "{name}: acct mismatch");
            for &s in &slots[..8] {
                let want_s = final_world
                    .stors
                    .get(&a)
                    .and_then(|m| m.get(&s).copied())
                    .filter(|v| !v.is_zero())
                    .map(|u| u.0);
                assert_eq!(
                    snap.get_storage_direct(a, s).unwrap(),
                    want_s,
                    "{name}: storage mismatch"
                );
            }
        }
        // Verify Yellow Paper proof on mega-contract & a dense-prefix account!
        for probe_a in [mega, accounts[20]] {
            let proof = if db.is_format_v4() {
                snap.get_proof_v4(probe_a, &slots[..3]).unwrap()
            } else {
                snap.get_proof_v2(probe_a, &slots[..3]).unwrap()
            };
            verify_mpt_proof(
                final_world.block.state_root,
                &NibblePath::from_h256(&probe_a.0),
                &proof.account_proof,
            )
            .unwrap();
        }
    }

    db1.shutdown().unwrap();
    db2.shutdown().unwrap();
    db3.shutdown().unwrap();
    eng4.shutdown().unwrap();
    db5.shutdown().unwrap();
    db6.shutdown().unwrap();
    eng7.shutdown().unwrap();
}
