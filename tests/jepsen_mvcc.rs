use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use ethrexdb::codec::rlp_encode_u256;
use ethrexdb::sim::{SimRng, oracle_state_root, oracle_storage_root};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, InjectedFault, NibblePath,
    SlotHash, U256, keccak256, verify_mpt_proof,
};

#[derive(Clone, Debug)]
struct CanonicalBlock {
    block: BlockId,
    accounts: BTreeMap<AccountHash, AccountState>,
    storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
    /// Monotonic logical sequence number when this block was rolled back (`None` if still live).
    rolled_back_at_ns: Option<u64>,
}

#[derive(Clone, Debug)]
struct ReadHistoryEntry {
    thread_id: usize,
    invoke_ns: u64,
    complete_ns: u64,
    block_hash: H256,
    block_number: u64,
    disk_gen: u64,
}

fn jepsen_accounts() -> Vec<AccountHash> {
    let mut out = Vec::with_capacity(28);
    for i in 0..16u64 {
        out.push(AccountHash(keccak256(&i.to_le_bytes())));
    }
    // 10 dense prefix collision accounts (triggering SplitBranch16)
    for i in 0..10u8 {
        let mut h = [0u8; 32];
        h[0] = 0x55;
        h[1] = 0xA0 | (i & 0x01);
        h[2] = i;
        out.push(AccountHash(H256(h)));
    }
    // 2 hot contracts
    out.push(AccountHash(keccak256(b"jepsen-mega-0")));
    out.push(AccountHash(keccak256(b"jepsen-mega-1")));
    out
}

fn jepsen_slots() -> Vec<SlotHash> {
    (0..24u64)
        .map(|i| SlotHash(keccak256(&(0xBEEF_0000 + i).to_le_bytes())))
        .collect()
}

fn make_hash(num: u64, salt: u64) -> H256 {
    let mut pre = [0u8; 16];
    pre[..8].copy_from_slice(&num.to_le_bytes());
    pre[8..16].copy_from_slice(&salt.to_le_bytes());
    keccak256(&pre)
}

#[test]
fn jepsen_concurrent_16_reader_mvcc_linearizability_with_async_ckpt_reorgs_wipes_and_compaction() {
    run_jepsen_concurrent_16_reader_mvcc(false);
}

#[test]
fn jepsen_v4_concurrent_16_reader_mvcc_linearizability_with_async_ckpt_reorgs_wipes_and_compaction()
{
    run_jepsen_concurrent_16_reader_mvcc(true);
}

fn run_jepsen_concurrent_16_reader_mvcc(use_v4: bool) {
    let t0 = Instant::now();
    let now_ns = || t0.elapsed().as_nanos() as u64;

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(if use_v4 {
            b"jepsen-v4-genesis"
        } else {
            b"jepsen-genesis"
        }),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 512 * 1024,
        row_cache_bytes: 256 * 1024,
        ring_capacity: 16,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(3),
        ..Default::default()
    };
    let db = Arc::new(if use_v4 {
        let d = Database::create_v4(store, cfg, genesis).unwrap();
        d.build_storage_filter_auto(32 * 1024, 10.0).unwrap();
        d
    } else {
        Database::create_v2(store, cfg, genesis).unwrap()
    });

    let accounts = Arc::new(jepsen_accounts());
    let slots = Arc::new(jepsen_slots());

    let registry: Arc<RwLock<HashMap<H256, CanonicalBlock>>> = Arc::new(RwLock::new(HashMap::new()));
    registry.write().unwrap().insert(
        genesis.hash,
        CanonicalBlock {
            block: genesis,
            accounts: BTreeMap::new(),
            storages: BTreeMap::new(),
            rolled_back_at_ns: None,
        },
    );

    let stop = Arc::new(AtomicBool::new(false));
    let total_reads = Arc::new(AtomicU64::new(0));
    let total_proofs = Arc::new(AtomicU64::new(0));
    let histories: Arc<Mutex<Vec<ReadHistoryEntry>>> = Arc::new(Mutex::new(Vec::new()));

    // Spawn 16 concurrent Jepsen reader/proof-verifier workers!
    let mut readers = Vec::with_capacity(16);
    for tid in 0..16usize {
        let db = db.clone();
        let accounts = accounts.clone();
        let slots = slots.clone();
        let registry = registry.clone();
        let stop = stop.clone();
        let total_reads = total_reads.clone();
        let total_proofs = total_proofs.clone();
        let histories = histories.clone();

        readers.push(std::thread::spawn(move || {
            let mut rng = SimRng::new(0x1E95_0000 + tid as u64);
            let mut local_hist = Vec::with_capacity(512);
            let mut prev_disk_gen = 0u64;

            while !stop.load(Ordering::Relaxed) {
                let invoke_ns = t0.elapsed().as_nanos() as u64;
                let snap = db.begin_read(At::Head).expect("begin_read must succeed");
                let blk = snap.block();
                let disk_gen = snap.disk_generation();

                // Disk generation observed by a single thread must be monotonically non-decreasing!
                assert!(
                    disk_gen >= prev_disk_gen,
                    "thread {tid}: non-monotonic disk_gen {disk_gen} < {prev_disk_gen}"
                );
                prev_disk_gen = disk_gen;

                // Look up the exact canonical state for `blk.hash`.
                let expected = {
                    let guard = registry.read().unwrap();
                    guard
                        .get(&blk.hash)
                        .cloned()
                        .unwrap_or_else(|| panic!("thread {tid}: observed unknown block {blk:?}"))
                };

                assert_eq!(blk, expected.block, "thread {tid}: BlockId mismatch");
                // Linearizability check: if this block was rolled back BEFORE we even invoked
                // `begin_read`, observing it would be a phantom rolled-back read!
                if let Some(rb_ns) = expected.rolled_back_at_ns {
                    assert!(
                        invoke_ns <= rb_ns,
                        "thread {tid}: PHANTOM READ of rolled-back block #{} (invoke={invoke_ns} > rb={rb_ns})",
                        blk.number
                    );
                }

                // Atomic MVCC consistency check: sample 8 accounts & 8 slots inside this snapshot —
                // EVERY single read must agree with ONE exact `expected` block!
                for _ in 0..8 {
                    let a = accounts[rng.gen_range(accounts.len())];
                    let exp_acct = expected.accounts.get(&a).map(|st| {
                        let mut c = *st;
                        c.storage_root = expected
                            .storages
                            .get(&a)
                            .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                        c
                    });
                    let got_acct = snap.get_account_direct(a).expect("get_account_direct");
                    assert_eq!(
                        got_acct, exp_acct,
                        "thread {tid}: TORN ACCOUNT READ at block #{} for {a:?}",
                        blk.number
                    );

                    let s = slots[rng.gen_range(slots.len())];
                    let exp_slot = expected
                        .storages
                        .get(&a)
                        .and_then(|m| m.get(&s).copied())
                        .filter(|v| !v.is_zero())
                        .map(|u| u.0);
                    let got_slot = snap.get_storage_direct(a, s).expect("get_storage_direct");
                    assert_eq!(
                        got_slot, exp_slot,
                        "thread {tid}: TORN STORAGE READ at block #{} for ({a:?}, {s:?})",
                        blk.number
                    );
                }

                // Every 4th reader also verifies cryptographic Yellow Paper inclusion/exclusion proofs!
                if tid % 4 == 0 {
                    let a = accounts[rng.gen_range(accounts.len())];
                    let probe = [slots[rng.gen_range(slots.len())]];
                    let proof = if use_v4 {
                        snap.get_proof_v4(a, &probe).expect("get_proof_v4")
                    } else {
                        snap.get_proof_v2(a, &probe).expect("get_proof_v2")
                    };
                    let verified = verify_mpt_proof(
                        blk.state_root,
                        &NibblePath::from_h256(&a.0),
                        &proof.account_proof,
                    )
                    .expect("account proof must verify against snap.state_root()");
                    let exp_rlp = expected.accounts.get(&a).map(|st| {
                        let mut c = *st;
                        c.storage_root = expected
                            .storages
                            .get(&a)
                            .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                        c.encode_rlp()
                    });
                    assert_eq!(verified, exp_rlp, "thread {tid}: account proof payload mismatch");

                    let sroot = proof.state.map_or(EMPTY_TRIE_HASH, |st| st.storage_root);
                    for sp in &proof.storage_proofs {
                        let sv = verify_mpt_proof(
                            sroot,
                            &NibblePath::from_h256(&sp.slot.0),
                            &sp.proof,
                        )
                        .expect("storage proof must verify");
                        let exp_s = expected
                            .storages
                            .get(&a)
                            .and_then(|m| m.get(&sp.slot).copied())
                            .filter(|v| !v.is_zero())
                            .map(|v| {
                                let mut rlp = Vec::new();
                                rlp_encode_u256(&v, &mut rlp);
                                rlp
                            });
                        assert_eq!(sv, exp_s, "thread {tid}: storage proof payload mismatch");
                    }
                    total_proofs.fetch_add(1, Ordering::Relaxed);
                }

                let complete_ns = t0.elapsed().as_nanos() as u64;
                total_reads.fetch_add(1, Ordering::Relaxed);
                if local_hist.len() < 256 {
                    local_hist.push(ReadHistoryEntry {
                        thread_id: tid,
                        invoke_ns,
                        complete_ns,
                        block_hash: blk.hash,
                        block_number: blk.number,
                        disk_gen,
                    });
                }
            }
            histories.lock().unwrap().extend(local_hist);
        }));
    }

    // Writer thread: drives 75 chaotic blocks with wipes, recreates, session overlap, rollbacks,
    // competing forks, and live online compaction while 16 readers hammer the DB!
    let mut rng = SimRng::new(0x1E95_CAFE_0001);
    let mut chain: Vec<CanonicalBlock> = vec![registry.read().unwrap()[&genesis.hash].clone()];
    let mut salt: u64 = 1;
    let mut rolled_back_hashes: HashSet<H256> = HashSet::new();

    for step in 0..75usize {
        let action = rng.gen_range(100);
        if action < 72 {
            let parent = chain.last().unwrap().clone();
            let mut next_accts = parent.accounts.clone();
            let mut next_stors = parent.storages.clone();
            let next_num = parent.block.number + 1;
            salt += 1;
            let next_hash = make_hash(next_num, salt);

            let mut acct_updates: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();
            let mut stor_updates: BTreeMap<AccountHash, Vec<(SlotHash, Option<U256>)>> =
                BTreeMap::new();
            let mut wiped_set: BTreeMap<AccountHash, ()> = BTreeMap::new();

            for _ in 0..(1 + rng.gen_range(6)) {
                let a = accounts[rng.gen_range(accounts.len())];
                match rng.gen_range(8) {
                    0 if next_accts.contains_key(&a) => {
                        next_accts.remove(&a);
                        next_stors.remove(&a);
                        acct_updates.insert(a, None);
                        wiped_set.insert(a, ());
                        stor_updates.remove(&a);
                    }
                    1 => {
                        // Same-block SELFDESTRUCT + recreate
                        let st = AccountState {
                            nonce: (step as u64) + 1,
                            balance: U256::from_u64((rng.next_u64() % 50_000) + 1),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        };
                        next_accts.insert(a, st);
                        let s = slots[rng.gen_range(slots.len())];
                        let v = U256::from_u64((rng.next_u64() % 50_000) + 1);
                        let mut m = BTreeMap::new();
                        m.insert(s, v);
                        next_stors.insert(a, m);
                        acct_updates.insert(a, Some(st));
                        wiped_set.insert(a, ());
                        stor_updates.insert(a, vec![(s, Some(v))]);
                    }
                    _ => {
                        let st = AccountState {
                            nonce: next_accts.get(&a).map_or(0, |r| r.nonce) + 1,
                            balance: U256::from_u64((rng.next_u64() % 500_000) + 1),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        };
                        next_accts.insert(a, st);
                        acct_updates.insert(a, Some(st));
                        let entry = next_stors.entry(a).or_default();
                        let delta = stor_updates.entry(a).or_default();
                        let mut per_slot: BTreeMap<SlotHash, Option<U256>> =
                            delta.iter().copied().collect();
                        for _ in 0..(1 + rng.gen_range(4)) {
                            let s = slots[rng.gen_range(slots.len())];
                            if rng.gen_bool(1, 3) {
                                entry.remove(&s);
                                per_slot.insert(s, None);
                            } else {
                                let v = U256::from_u64((rng.next_u64() % 500_000) + 1);
                                entry.insert(s, v);
                                per_slot.insert(s, Some(v));
                            }
                        }
                        if entry.is_empty() {
                            next_stors.remove(&a);
                        }
                        *delta = per_slot.into_iter().collect();
                    }
                }
            }

            let exp_root = oracle_state_root(&next_accts, &next_stors);
            let new_block = BlockId {
                number: next_num,
                hash: next_hash,
                state_root: exp_root,
            };
            // Pre-register BEFORE publishing to the DB so concurrent readers immediately find it!
            let canon = CanonicalBlock {
                block: new_block,
                accounts: next_accts,
                storages: next_stors,
                rolled_back_at_ns: None,
            };
            registry.write().unwrap().insert(next_hash, canon.clone());

            let update = FlatBlockUpdate {
                parent: parent.block,
                block_number: next_num,
                block_hash: next_hash,
                accounts: acct_updates.into_iter().collect(),
                storage: stor_updates.into_iter().collect(),
                wiped_storages: wiped_set.keys().copied().collect(),
            };
            let receipt = if rng.gen_bool(1, 2) {
                let mut sess = db
                    .begin_v2_block_session(parent.block, next_num, next_hash)
                    .unwrap();
                for (a, sl) in &update.storage {
                    let w = update.wiped_storages.contains(a);
                    sess.submit_storage_deltas(*a, sl, w);
                }
                sess.submit_account_deltas(&update.accounts);
                sess.finish(update).unwrap()
            } else {
                db.commit_flat_v2(update).unwrap()
            };
            assert_eq!(receipt.visible.block, new_block);
            chain.push(canon);
        } else if action < 88 {
            // Try rolling back 1..=2 unsealed blocks.
            let dur_hash = db.durable_head().block.hash;
            if let Some(dur_idx) = chain.iter().position(|c| c.block.hash == dur_hash)
                && dur_idx + 1 < chain.len()
            {
                let max_d = (chain.len() - 1 - dur_idx).min(2);
                let depth = 1 + rng.gen_range(max_d);
                if db.rollback(depth).is_ok() {
                    let rb_ts = now_ns();
                    let new_len = chain.len() - depth;
                    let mut guard = registry.write().unwrap();
                    for popped in &chain[new_len..] {
                        rolled_back_hashes.insert(popped.block.hash);
                        if let Some(rec) = guard.get_mut(&popped.block.hash) {
                            rec.rolled_back_at_ns = Some(rb_ts);
                        }
                    }
                    chain.truncate(new_len);
                }
            }
        } else {
            // Live online compaction concurrently with 16 active readers + async CheckpointActor!
            let _ = db.compact_underfilled_pages(80, 12).unwrap();
        }
        std::thread::yield_now();
    }

    // Final durable checkpoint & verify.
    let tip = chain.last().unwrap().block.hash;
    db.checkpoint_through(tip).unwrap();
    stop.store(true, Ordering::Relaxed);
    for h in readers {
        h.join().expect("reader thread must not panic");
    }

    let reads = total_reads.load(Ordering::Relaxed);
    let proofs = total_proofs.load(Ordering::Relaxed);
    assert!(reads >= 200, "expected heavy concurrent MVCC traffic, got {reads}");
    assert!(proofs >= 20, "expected concurrent verified proofs, got {proofs}");

    // Post-hoc history integrity check across all recorded events (per-thread real-time order +
    // monotonic durable generation + zero phantom rolled-back reads).
    let hist = histories.lock().unwrap();
    let guard = registry.read().unwrap();
    let mut last_by_thread: HashMap<usize, (u64, u64)> = HashMap::new();
    for ev in hist.iter() {
        assert!(ev.invoke_ns <= ev.complete_ns);
        if let Some(&(prev_complete, prev_gen)) = last_by_thread.get(&ev.thread_id) {
            assert!(
                ev.invoke_ns >= prev_complete,
                "thread {}: overlapping local history intervals",
                ev.thread_id
            );
            assert!(
                ev.disk_gen >= prev_gen,
                "thread {}: non-monotonic disk_gen {} < {}",
                ev.thread_id,
                ev.disk_gen,
                prev_gen
            );
        }
        last_by_thread.insert(ev.thread_id, (ev.complete_ns, ev.disk_gen));
        let rec = &guard[&ev.block_hash];
        assert_eq!(rec.block.number, ev.block_number);
        if let Some(rb_ns) = rec.rolled_back_at_ns {
            assert!(ev.invoke_ns <= rb_ns);
        }
    }

    db.verify_inline_merkle_v2().unwrap();
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    drop(hist);
    Arc::try_unwrap(db).ok().expect("unique db").shutdown().unwrap();
}

#[test]
fn jepsen_nemesis_offline_outage_and_power_cut_crash_linearizability() {
    run_jepsen_nemesis_offline_and_power_cut(false);
}

#[test]
fn jepsen_v4_nemesis_offline_outage_and_power_cut_crash_linearizability() {
    run_jepsen_nemesis_offline_and_power_cut(true);
}

fn run_jepsen_nemesis_offline_and_power_cut(use_v4: bool) {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(if use_v4 {
            b"jepsen-v4-nemesis-genesis"
        } else {
            b"jepsen-nemesis-genesis"
        }),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 128 * 1024,
        ring_capacity: 16,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(2),
        ..Default::default()
    };
    let db = Arc::new(if use_v4 {
        Database::create_v4(store.clone(), cfg, genesis).unwrap()
    } else {
        Database::create_v2(store.clone(), cfg, genesis).unwrap()
    });

    let accounts = Arc::new(jepsen_accounts());
    let slots = Arc::new(jepsen_slots());

    let durable_known: Arc<RwLock<HashMap<H256, CanonicalBlock>>> =
        Arc::new(RwLock::new(HashMap::new()));
    durable_known.write().unwrap().insert(
        genesis.hash,
        CanonicalBlock {
            block: genesis,
            accounts: BTreeMap::new(),
            storages: BTreeMap::new(),
            rolled_back_at_ns: None,
        },
    );

    let stop = Arc::new(AtomicBool::new(false));
    let reader_ok_ops = Arc::new(AtomicU64::new(0));
    let reader_offline_errs = Arc::new(AtomicU64::new(0));

    // Spawn 8 concurrent readers that tolerate transient offline storage errors cleanly
    // while strictly asserting zero torn reads whenever a snapshot succeeds!
    let mut readers = Vec::new();
    for tid in 0..8usize {
        let db = db.clone();
        let accounts = accounts.clone();
        let slots = slots.clone();
        let known = durable_known.clone();
        let stop = stop.clone();
        let ok_ops = reader_ok_ops.clone();
        let off_errs = reader_offline_errs.clone();

        readers.push(std::thread::spawn(move || {
            let mut rng = SimRng::new(0x0FF1_1000 + tid as u64);
            while !stop.load(Ordering::Relaxed) {
                let snap = match db.begin_read(At::Head) {
                    Ok(s) => s,
                    Err(_) => {
                        off_errs.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                let blk = snap.block();
                let exp = known.read().unwrap().get(&blk.hash).cloned();
                let Some(expected) = exp else {
                    continue;
                };
                let a = accounts[rng.gen_range(accounts.len())];
                match snap.get_account_direct(a) {
                    Ok(got) => {
                        let want = expected.accounts.get(&a).map(|st| {
                            let mut c = *st;
                            c.storage_root = expected
                                .storages
                                .get(&a)
                                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                            c
                        });
                        assert_eq!(got, want, "torn account read during offline chaos!");
                        ok_ops.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(DbError::Io(_)) | Err(DbError::Tree(_)) => {
                        off_errs.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => panic!("unexpected reader error during offline chaos: {e}"),
                }
                let s = slots[rng.gen_range(slots.len())];
                match snap.get_storage_direct(a, s) {
                    Ok(got) => {
                        let want = expected
                            .storages
                            .get(&a)
                            .and_then(|m| m.get(&s).copied())
                            .filter(|v| !v.is_zero())
                            .map(|u| u.0);
                        assert_eq!(got, want, "torn storage read during offline chaos!");
                        ok_ops.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(DbError::Io(_)) | Err(DbError::Tree(_)) => {
                        off_errs.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => panic!("unexpected storage reader error during offline chaos: {e}"),
                }
            }
        }));
    }

    // Spawn Nemesis thread flipping storage offline/online & injecting transient ENOSPC!
    let nemesis_store = store.clone();
    let nemesis_stop = stop.clone();
    let nemesis = std::thread::spawn(move || {
        let mut cycle = 0u64;
        while !nemesis_stop.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(2));
            if cycle.is_multiple_of(3) {
                nemesis_store.set_offline(true);
                std::thread::sleep(Duration::from_millis(2));
                nemesis_store.set_offline(false);
            } else if cycle % 3 == 1 {
                nemesis_store.push_write_fault(Some(InjectedFault::NoSpace));
            }
            cycle += 1;
        }
        nemesis_store.clear_faults();
    });

    // Commit blocks while Nemesis toggles storage offline/online.
    let mut rng = SimRng::new(0x0FF1_CAFE);
    let mut cur = durable_known.read().unwrap()[&genesis.hash].clone();
    for step in 1..=30u64 {
        let mut next_accts = cur.accounts.clone();
        let mut next_stors = cur.storages.clone();
        let a = accounts[rng.gen_range(accounts.len())];
        let s = slots[rng.gen_range(slots.len())];
        let st = AccountState {
            nonce: step,
            balance: U256::from_u64(step * 1000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let v = U256::from_u64(step * 77 + 1);
        next_accts.insert(a, st);
        next_stors.entry(a).or_default().insert(s, v);
        let root = oracle_state_root(&next_accts, &next_stors);
        let blk = BlockId {
            number: step,
            hash: make_hash(step, 99),
            state_root: root,
        };
        let canon = CanonicalBlock {
            block: blk,
            accounts: next_accts,
            storages: next_stors,
            rolled_back_at_ns: None,
        };
        durable_known.write().unwrap().insert(blk.hash, canon.clone());

        let upd = FlatBlockUpdate {
            parent: cur.block,
            block_number: step,
            block_hash: blk.hash,
            accounts: vec![(a, Some(st))],
            storage: vec![(a, vec![(s, Some(v))])],
            wiped_storages: vec![],
        };
        match db.commit_flat_v2(upd) {
            Ok(r) => {
                assert_eq!(r.visible.block, blk);
                cur = canon;
            }
            Err(DbError::Io(_))
            | Err(DbError::Tree(_))
            | Err(DbError::Alloc(_))
            | Err(DbError::WriterTainted) => {
                // Storage went offline or ENOSPC hit during background/sync flush — pull the plug!
                break;
            }
            Err(e) => panic!("unexpected commit error under nemesis: {e}"),
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    // Pull the power plug abruptly while readers & async CheckpointActor were active!
    let crashed_store = Arc::new(store.crash_random_power_loss(0xDEAD_BEEF_1234, true));
    stop.store(true, Ordering::Relaxed);
    nemesis.join().unwrap();
    for h in readers {
        h.join().expect("reader thread must not panic during outage");
    }
    store.clear_faults();
    let _ = Arc::try_unwrap(db).ok().expect("unique db").shutdown();

    // Reopen from crashed NVMe image and prove strict crash linearizability!
    let recovered = Database::open(crashed_store, Config::default())
        .expect("reopen after offline nemesis + power cut must succeed");
    let rec_dur = recovered.durable_head();
    let expected = durable_known
        .read()
        .unwrap()
        .get(&rec_dur.block.hash)
        .cloned()
        .expect("recovered durable head must be an exact known committed block");
    assert_eq!(rec_dur.block, expected.block);

    recovered
        .verify_inline_merkle_v2()
        .expect("post-crash inline-merkle audit must pass");
    let audit = recovered.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2,
        "post-crash allocator must have 0 leaks"
    );

    let snap = recovered.begin_read(At::Head).unwrap();
    for &a in accounts.iter() {
        let want = expected.accounts.get(&a).map(|st| {
            let mut c = *st;
            c.storage_root = expected
                .storages
                .get(&a)
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
            c
        });
        assert_eq!(snap.get_account_direct(a).unwrap(), want);
    }
    recovered.shutdown().unwrap();
}
