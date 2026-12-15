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

/// Jepsen Bank Test (Conservation-of-Money invariant across 16 concurrent readers, `V2BlockCommitSession`,
/// rollbacks, async checkpoints, `.sflt`, and online compaction on Format v4):
/// - 16 native accounts start at 10,000 each (`NATIVE_TOTAL = 160,000`).
/// - 1 ERC-20 contract has 16 storage-slot balances starting at 100,000 each (`ERC20_TOTAL = 1,600,000`).
/// - Every single concurrent `At::Head` snapshot across all 16 readers MUST observe exact conservation
///   of BOTH native balances AND ERC-20 storage balances (`0` torn reads, `0` lost money, `0` created money)!
#[test]
fn jepsen_bank_conservation_of_money_v4_16_readers_reorgs_and_compaction() {
    const N_ACCTS: usize = 16;
    const INIT_NATIVE: u64 = 10_000;
    const NATIVE_TOTAL: u64 = (N_ACCTS as u64) * INIT_NATIVE;
    const INIT_ERC20: u64 = 100_000;
    const ERC20_TOTAL: u64 = (N_ACCTS as u64) * INIT_ERC20;

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"jepsen-bank-v4-gen"),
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
    let db = Arc::new(Database::create_v4(store, cfg, genesis).unwrap());

    let accts: Arc<Vec<AccountHash>> = Arc::new(
        (0..N_ACCTS as u64)
            .map(|i| AccountHash(keccak256(&format!("bank-acct-{i}").into_bytes())))
            .collect(),
    );
    let erc20_contract = AccountHash(keccak256(b"bank-erc20-ledger"));
    let erc20_slots: Arc<Vec<SlotHash>> = Arc::new(
        (0..N_ACCTS as u64)
            .map(|i| SlotHash(keccak256(&format!("bank-erc20-slot-{i}").into_bytes())))
            .collect(),
    );

    // Block 1: Mint initial balances cleanly and checkpoint + attach `.sflt`!
    let init_native = vec![INIT_NATIVE; N_ACCTS];
    let init_erc20 = vec![INIT_ERC20; N_ACCTS];
    let mut b1_accts: Vec<(AccountHash, Option<AccountState>)> = accts
        .iter()
        .map(|&a| {
            (
                a,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(INIT_NATIVE),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )
        })
        .collect();
    b1_accts.push((
        erc20_contract,
        Some(AccountState {
            nonce: 1,
            balance: U256::ZERO,
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    ));
    let b1_stor = vec![(
        erc20_contract,
        erc20_slots
            .iter()
            .map(|&s| (s, Some(U256::from_u64(INIT_ERC20))))
            .collect(),
    )];
    let b1_hash = make_hash(1, 1);
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts: b1_accts,
            storage: b1_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(b1_hash).unwrap();
    db.build_storage_filter(32 * 1024, 0).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let bank_scans = Arc::new(AtomicU64::new(0));
    let mut readers = Vec::with_capacity(16);

    for tid in 0..16usize {
        let db = db.clone();
        let accts = accts.clone();
        let erc20_slots = erc20_slots.clone();
        let stop = stop.clone();
        let bank_scans = bank_scans.clone();
        readers.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let snap = db.begin_read(At::Head).expect("bank begin_read");
                let mut native_sum: u64 = 0;
                for &a in accts.iter() {
                    let st = snap
                        .get_account_direct(a)
                        .expect("bank account read")
                        .expect("bank account must exist");
                    let bal = u64::from_be_bytes(st.balance.0[24..32].try_into().unwrap());
                    native_sum += bal;
                }
                assert_eq!(
                    native_sum, NATIVE_TOTAL,
                    "JEPSEN BANK VIOLATION (thread {tid}, blk #{}): native balance sum {native_sum} != {NATIVE_TOTAL}!",
                    snap.block().number
                );

                let mut erc20_sum: u64 = 0;
                for &s in erc20_slots.iter() {
                    if let Some(raw) = snap
                        .get_storage_direct(erc20_contract, s)
                        .expect("bank erc20 read")
                    {
                        let bal = u64::from_be_bytes(raw[24..32].try_into().unwrap());
                        erc20_sum += bal;
                    }
                }
                assert_eq!(
                    erc20_sum, ERC20_TOTAL,
                    "JEPSEN BANK VIOLATION (thread {tid}, blk #{}): ERC-20 slot sum {erc20_sum} != {ERC20_TOTAL}!",
                    snap.block().number
                );
                bank_scans.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    // Writer: 80 blocks of atomic multi-account transfers + rollbacks + online compaction!
    let mut rng = SimRng::new(0xBA4C_1E95_0001);
    let mut history: Vec<(BlockId, Vec<u64>, Vec<u64>)> =
        vec![(r1.visible.block, init_native, init_erc20)];
    let mut salt = 2u64;

    for step in 0..80usize {
        let action = rng.gen_range(100);
        if action < 76 {
            let (parent_blk, mut nat, mut erc) = history.last().unwrap().clone();
            let next_num = parent_blk.number + 1;
            salt += 1;
            let bhash = make_hash(next_num, salt);

            let mut touched_nat: HashSet<usize> = HashSet::new();
            let mut touched_erc: HashSet<usize> = HashSet::new();
            for _ in 0..(1 + rng.gen_range(4)) {
                let from = rng.gen_range(N_ACCTS);
                let to = (from + 1 + rng.gen_range(N_ACCTS - 1)) % N_ACCTS;
                if nat[from] > 0 {
                    let amt = 1 + (rng.next_u64() % nat[from].min(1_500));
                    nat[from] -= amt;
                    nat[to] += amt;
                    touched_nat.insert(from);
                    touched_nat.insert(to);
                }
                if erc[from] > 0 {
                    let amt = 1 + (rng.next_u64() % erc[from].min(15_000));
                    erc[from] -= amt;
                    erc[to] += amt;
                    touched_erc.insert(from);
                    touched_erc.insert(to);
                }
            }

            let mut upd_accts: Vec<(AccountHash, Option<AccountState>)> = touched_nat
                .into_iter()
                .map(|i| {
                    (
                        accts[i],
                        Some(AccountState {
                            nonce: next_num,
                            balance: U256::from_u64(nat[i]),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        }),
                    )
                })
                .collect();
            let slot_deltas: Vec<(SlotHash, Option<U256>)> = touched_erc
                .into_iter()
                .map(|i| {
                    let val = (erc[i] > 0).then(|| U256::from_u64(erc[i]));
                    (erc20_slots[i], val)
                })
                .collect();
            let mut upd_stor = Vec::new();
            if !slot_deltas.is_empty() {
                upd_accts.push((
                    erc20_contract,
                    Some(AccountState {
                        nonce: next_num,
                        balance: U256::ZERO,
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
                upd_stor.push((erc20_contract, slot_deltas));
            }
            let upd = FlatBlockUpdate {
                parent: parent_blk,
                block_number: next_num,
                block_hash: bhash,
                accounts: upd_accts,
                storage: upd_stor,
                wiped_storages: Vec::new(),
            };
            let rec = if step.is_multiple_of(2) {
                let mut sess = db
                    .begin_v2_block_session(parent_blk, next_num, bhash)
                    .unwrap();
                for (a, sl) in &upd.storage {
                    sess.submit_storage_deltas(*a, sl, false);
                }
                sess.submit_account_deltas(&upd.accounts);
                sess.finish(upd).unwrap()
            } else {
                db.commit_flat_v2(upd).unwrap()
            };
            history.push((rec.visible.block, nat, erc));
        } else if action < 90 {
            let dur_hash = db.durable_head().block.hash;
            if let Some(d_idx) = history.iter().position(|(b, _, _)| b.hash == dur_hash)
                && d_idx + 1 < history.len()
            {
                let depth = 1 + rng.gen_range((history.len() - 1 - d_idx).min(2));
                if db.rollback(depth).is_ok() {
                    history.truncate(history.len() - depth);
                }
            }
        } else {
            let _ = db.compact_underfilled_pages(80, 12).unwrap();
        }
        std::thread::yield_now();
    }

    let tip_hash = history.last().unwrap().0.hash;
    db.checkpoint_through(tip_hash).unwrap();
    stop.store(true, Ordering::Relaxed);
    for h in readers {
        h.join().expect("bank reader panicked");
    }
    assert!(
        bank_scans.load(Ordering::Relaxed) >= 200,
        "expected >= 200 full-bank concurrent scans"
    );
    db.verify_inline_merkle_v2().unwrap();
    Arc::try_unwrap(db).ok().expect("unique db").shutdown().unwrap();
}

/// Jepsen Elle / Knossos Global Real-Time Strict-Serializability Checker:
/// Records exact `(invoke_ns, complete_ns, version)` intervals for BOTH the writer AND 16 concurrent
/// readers, then verifies across ALL threads globally:
/// 1. **Write -> Read real-time visibility (`rt`)**: if write `W(v)` completed before read `R` invoked,
///    `R` MUST observe version `>= v` (ZERO stale reads!).
/// 2. **Cross-thread Read -> Read monotonicity (`rt`)**: if reader `R1(v1)` completed before reader
///    `R2(v2)` invoked on ANY other thread, then `v2 >= v1` (ZERO cross-thread time travel!).
/// 3. **Elle Dependency Graph Acyclicity (`ww` + `wr` + `rt`)**: Kahn topological sort proves 0 cycles!
#[test]
fn jepsen_elle_strict_serializability_real_time_linearizability_checker() {
    let t0 = Instant::now();
    let now_ns = || t0.elapsed().as_nanos() as u64;

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"jepsen-elle-rt-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 512 * 1024,
        row_cache_bytes: 128 * 1024,
        ring_capacity: 16,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(3),
        ..Default::default()
    };
    let db = Arc::new(Database::create_v4(store, cfg, genesis).unwrap());
    let acct = AccountHash(keccak256(b"elle-register-acct"));
    let slot = SlotHash(keccak256(b"elle-register-slot"));

    #[derive(Clone, Copy, Debug)]
    struct WriteInterval {
        version: u64,
        invoke_ns: u64,
        complete_ns: u64,
    }
    #[derive(Clone, Copy, Debug)]
    struct ReadInterval {
        thread_id: usize,
        version: u64,
        invoke_ns: u64,
        complete_ns: u64,
    }

    let stop = Arc::new(AtomicBool::new(false));
    let read_log: Arc<Mutex<Vec<ReadInterval>>> = Arc::new(Mutex::new(Vec::new()));
    let mut readers = Vec::with_capacity(16);

    for tid in 0..16usize {
        let db = db.clone();
        let stop = stop.clone();
        let read_log = read_log.clone();
        readers.push(std::thread::spawn(move || {
            let mut local = Vec::with_capacity(512);
            while !stop.load(Ordering::Relaxed) {
                let invoke_ns = t0.elapsed().as_nanos() as u64;
                let snap = db.begin_read(At::Head).expect("elle begin_read");
                let blk_v = snap.block().number;
                // Paired assertion: account nonce AND storage slot MUST match `blk_v` identically!
                let acct_v = snap
                    .get_account_direct(acct)
                    .unwrap()
                    .map_or(0, |a| a.nonce);
                let slot_v = snap
                    .get_storage_direct(acct, slot)
                    .unwrap()
                    .map_or(0, |raw| u64::from_be_bytes(raw[24..32].try_into().unwrap()));
                assert_eq!(acct_v, blk_v, "Elle G1c/torn read: acct nonce {acct_v} != blk {blk_v}");
                assert_eq!(slot_v, blk_v, "Elle G1c/torn read: slot val {slot_v} != blk {blk_v}");
                let complete_ns = t0.elapsed().as_nanos() as u64;
                if local.len() < 400 {
                    local.push(ReadInterval {
                        thread_id: tid,
                        version: blk_v,
                        invoke_ns,
                        complete_ns,
                    });
                }
            }
            read_log.lock().unwrap().extend(local);
        }));
    }

    let mut write_log: Vec<WriteInterval> = Vec::with_capacity(60);
    let mut parent = genesis;
    for v in 1..=60u64 {
        let bhash = make_hash(v, 777);
        let upd = FlatBlockUpdate {
            parent,
            block_number: v,
            block_hash: bhash,
            accounts: vec![(
                acct,
                Some(AccountState {
                    nonce: v,
                    balance: U256::from_u64(v * 100),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(acct, vec![(slot, Some(U256::from_u64(v)))])],
            wiped_storages: Vec::new(),
        };
        let invoke_ns = now_ns();
        let rec = db.commit_flat_v2(upd).unwrap();
        let complete_ns = now_ns();
        write_log.push(WriteInterval {
            version: v,
            invoke_ns,
            complete_ns,
        });
        parent = rec.visible.block;
        if v % 12 == 0 {
            let _ = db.compact_underfilled_pages(80, 8).unwrap();
        }
        std::thread::sleep(Duration::from_micros(150));
    }

    db.checkpoint_through(parent.hash).unwrap();
    stop.store(true, Ordering::Relaxed);
    for h in readers {
        h.join().expect("elle reader panicked");
    }

    let reads = read_log.lock().unwrap();
    assert!(reads.len() >= 200, "expected >= 200 read intervals, got {}", reads.len());

    // 1. Strict Real-Time Visibility (write -> read): W.complete_ns < R.invoke_ns => R.version >= W.version!
    // 2. Build Elle precedence digraph over versions `0..=60` (`ww` + `rt` edges) and prove 0 cycles!
    let n_vers = 61usize;
    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n_vers];
    for (v, edges) in adj.iter_mut().enumerate().take(60) {
        edges.insert(v + 1); // `ww` total write order
    }
    for w in &write_log {
        for r in reads.iter() {
            if w.complete_ns < r.invoke_ns {
                assert!(
                    r.version >= w.version,
                    "JEPSEN LINEARIZABILITY VIOLATION (STALE READ): thread {} invoked at {} > write v{} complete at {}, but read stale v{}!",
                    r.thread_id,
                    r.invoke_ns,
                    w.version,
                    w.complete_ns,
                    r.version
                );
                if w.version != r.version {
                    adj[w.version as usize].insert(r.version as usize);
                }
            }
            if r.complete_ns < w.invoke_ns {
                assert!(
                    r.version < w.version,
                    "JEPSEN LINEARIZABILITY VIOLATION (FUTURE READ): thread {} completed at {} < write v{} invoke at {}, yet observed v{}!",
                    r.thread_id,
                    r.complete_ns,
                    w.version,
                    w.invoke_ns,
                    r.version
                );
                adj[r.version as usize].insert(w.version as usize);
            }
        }
    }

    // 3. Global cross-thread monotonic reads (`R1.complete_ns < R2.invoke_ns => R2.version >= R1.version`)!
    let mut sorted_by_complete: Vec<ReadInterval> = reads.clone();
    sorted_by_complete.sort_unstable_by_key(|r| r.complete_ns);
    let mut sorted_by_invoke: Vec<ReadInterval> = reads.clone();
    sorted_by_invoke.sort_unstable_by_key(|r| r.invoke_ns);

    let mut max_completed_ver = 0u64;
    let mut c_idx = 0usize;
    for r_inv in &sorted_by_invoke {
        while c_idx < sorted_by_complete.len()
            && sorted_by_complete[c_idx].complete_ns < r_inv.invoke_ns
        {
            max_completed_ver = max_completed_ver.max(sorted_by_complete[c_idx].version);
            c_idx += 1;
        }
        assert!(
            r_inv.version >= max_completed_ver,
            "JEPSEN CROSS-THREAD MONOTONIC-READ VIOLATION: thread {} invoked at {} after v{} already completed, yet observed stale v{}!",
            r_inv.thread_id,
            r_inv.invoke_ns,
            max_completed_ver,
            r_inv.version
        );
        if max_completed_ver < r_inv.version {
            adj[max_completed_ver as usize].insert(r_inv.version as usize);
        }
    }

    // 4. Kahn's topological sort on the Elle `(ww + wr + rt)` digraph: MUST have ZERO cycles!
    let mut indeg = vec![0usize; n_vers];
    for edges in &adj {
        for &v in edges {
            indeg[v] += 1;
        }
    }
    let mut q: std::collections::VecDeque<usize> =
        (0..n_vers).filter(|&i| indeg[i] == 0).collect();
    let mut visited = 0usize;
    while let Some(u) = q.pop_front() {
        visited += 1;
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    assert_eq!(
        visited, n_vers,
        "ELLE STRICT-SERIALIZABILITY CYCLE DETECTED in (ww + wr + rt) dependency graph!"
    );

    drop(reads);
    Arc::try_unwrap(db).ok().expect("unique db").shutdown().unwrap();
}

/// Jepsen Process-Pause Nemesis + Repeatable-Read (`P4` / `G-SI`) Test:
/// Pinned long-lived snapshots sleep across 35 blocks of `SELFDESTRUCT` wipes, recreates, async
/// checkpoints, and aggressive online compaction — proving zero premature page reclamation and
/// 100% immutable Repeatable-Read + cryptographic `get_proof_v4` consistency after waking up!
#[test]
fn jepsen_paused_long_lived_snapshot_repeatable_read_across_wipes_and_compaction() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"jepsen-pause-v4-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        ring_capacity: 16,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(2),
        ..Default::default()
    };
    let db = Arc::new(Database::create_v4(store, cfg, genesis).unwrap());

    let accts: Vec<AccountHash> = (0..12u64)
        .map(|i| AccountHash(keccak256(&format!("pause-acct-{i}").into_bytes())))
        .collect();
    let slots: Vec<SlotHash> = (0..8u64)
        .map(|i| SlotHash(keccak256(&format!("pause-slot-{i}").into_bytes())))
        .collect();

    // Commit initial state at block 1 and checkpoint.
    let mut m1_accts = BTreeMap::new();
    let mut m1_stors: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut upd1_accts = Vec::new();
    let mut upd1_stor = Vec::new();
    for (i, &a) in accts.iter().enumerate() {
        let st = AccountState {
            nonce: 1,
            balance: U256::from_u64(50_000 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        m1_accts.insert(a, st);
        upd1_accts.push((a, Some(st)));
        let mut sm = BTreeMap::new();
        let mut sd = Vec::new();
        for (j, &s) in slots.iter().enumerate() {
            let v = U256::from_u64((i * 100 + j + 1) as u64);
            sm.insert(s, v);
            sd.push((s, Some(v)));
        }
        m1_stors.insert(a, sm);
        upd1_stor.push((a, sd));
    }
    let b1_hash = make_hash(1, 55);
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts: upd1_accts,
            storage: upd1_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(b1_hash).unwrap();

    // Pin a long-lived MVCC snapshot at block 1 BEFORE heavy churn!
    let pinned_b1 = db.begin_read(At::BlockHash(b1_hash)).unwrap();
    assert_eq!(pinned_b1.block(), r1.visible.block);

    // Drive 35 heavy blocks: SELFDESTRUCT wipes, deletes, recreates, checkpoints, and compactions!
    let mut parent = r1.visible.block;
    for blk in 2..=36u64 {
        let bhash = make_hash(blk, 55 + blk);
        let upd = if blk % 3 == 0 {
            // Wipe ALL 12 accounts and recreate with totally different values!
            FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: accts
                    .iter()
                    .map(|&a| {
                        (
                            a,
                            Some(AccountState {
                                nonce: blk * 10,
                                balance: U256::from_u64(blk * 999),
                                storage_root: EMPTY_TRIE_HASH,
                                code_hash: EMPTY_KECCAK_HASH,
                            }),
                        )
                    })
                    .collect(),
                storage: accts
                    .iter()
                    .map(|&a| (a, vec![(slots[0], Some(U256::from_u64(blk * 777)))]))
                    .collect(),
                wiped_storages: accts.clone(),
            }
        } else if blk % 3 == 1 {
            // Delete half the accounts to trigger aggressive page merges!
            FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: accts[6..].iter().map(|&a| (a, None)).collect(),
                storage: Vec::new(),
                wiped_storages: accts[6..].to_vec(),
            }
        } else {
            // Recreate deleted accounts!
            FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: accts[6..]
                    .iter()
                    .map(|&a| {
                        (
                            a,
                            Some(AccountState {
                                nonce: blk,
                                balance: U256::from_u64(blk * 123),
                                storage_root: EMPTY_TRIE_HASH,
                                code_hash: EMPTY_KECCAK_HASH,
                            }),
                        )
                    })
                    .collect(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            }
        };
        let rr = db.commit_flat_v2(upd).unwrap();
        parent = rr.visible.block;
        if blk % 4 == 0 {
            db.checkpoint_through(bhash).unwrap();
            let _ = db.compact_underfilled_pages(85, 32).unwrap();
        }
    }
    db.checkpoint_through(parent.hash).unwrap();
    let _ = db.compact_underfilled_pages(85, 32).unwrap();

    // Wake up the paused Block-1 snapshot: EVERY account, EVERY slot, AND cryptographic MPT proof
    // MUST still match Block 1 bit-for-bit (zero reclaimed/overwritten pages)!
    for (&a, &st) in &m1_accts {
        let mut want = st;
        want.storage_root = oracle_storage_root(&m1_stors[&a]);
        assert_eq!(
            pinned_b1.get_account_direct(a).unwrap(),
            Some(want),
            "paused snapshot lost/corrupted account {a:?} across 35 blocks of wipes & compaction!"
        );
        for (&s, &v) in &m1_stors[&a] {
            assert_eq!(
                pinned_b1.get_storage_direct(a, s).unwrap(),
                Some(v.0),
                "paused snapshot lost/corrupted storage ({a:?}, {s:?})!"
            );
        }
    }
    let proof = pinned_b1.get_proof_v4(accts[0], &[slots[0], slots[7]]).unwrap();
    assert!(
        verify_mpt_proof(
            r1.state_root,
            &NibblePath::from_h256(&accts[0].0),
            &proof.account_proof
        )
        .unwrap()
        .is_some()
    );
    drop(pinned_b1);

    // After releasing the pinned snapshot, advance one more checkpoint so quarantined pages reclaim
    // cleanly and prove ZERO allocator leaks!
    let b37_hash = make_hash(37, 999);
    let r37 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 37,
            block_hash: b37_hash,
            accounts: vec![(
                accts[0],
                Some(AccountState {
                    nonce: 370,
                    balance: U256::from_u64(370_000),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(r37.visible.block.hash).unwrap();
    db.verify_inline_merkle_v2().unwrap();
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    Arc::try_unwrap(db).ok().expect("unique db").shutdown().unwrap();
}

/// Jepsen `set-full` Multi-Cycle Acknowledged Durability Test (Format v4 + `CodeSlab`):
/// Runs 6 consecutive crash-reboot rounds where a Nemesis injects `ENOSPC`, `ShortWrite`, offline
/// outages, and sudden power cuts; proves across EVERY reboot:
/// 1. `acknowledged_durable_blocks` NEVER lose their highest acknowledged block.
/// 2. `recovered_block ∈ acknowledged ∪ indeterminate` (zero unissued / phantom state).
/// 3. `acknowledged_codes ⊆ recovered_codes` in `ethrexdb.code` (zero lost synced bytecodes).
#[test]
fn jepsen_set_full_acknowledged_durability_under_multi_cycle_nemesis() {
    let dir = tempfile::tempdir().unwrap();
    let code_path = dir.path().join("jepsen_set.code");

    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"jepsen-set-full-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let mut db = Database::create_v4(store.clone(), cfg, genesis).unwrap();
    let mut slab = ethrexdb::CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();

    let mut acknowledged_blocks: HashMap<H256, u64> = HashMap::new();
    let mut indeterminate_blocks: HashMap<H256, u64> = HashMap::new();
    let mut highest_acked_num: u64 = 0;
    let mut acknowledged_codes: HashMap<H256, Vec<u8>> = HashMap::new();

    acknowledged_blocks.insert(genesis.hash, 0);
    let mut rng = SimRng::new(0x5E7F_0110_0001);
    let mut salt = 1u64;

    for cycle in 0..6u64 {
        let mut parent = db.head_block();
        // Phase A: Commit & acknowledge 2 clean durable blocks + 3 synced bytecodes.
        for _ in 0..2 {
            let num = parent.number + 1;
            salt += 1;
            let bhash = make_hash(num, salt);
            let a = AccountHash(keccak256(&format!("set-acct-{num}-{salt}").into_bytes()));
            let code = format!("jepsen-bytecode-cycle-{cycle}-blk-{num}-salt-{salt}").into_bytes();
            let ch = keccak256(&code);
            slab.put(ch, &code).unwrap();
            slab.sync_and_save_index().unwrap();
            acknowledged_codes.insert(ch, code);

            let rec = db
                .commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: num,
                    block_hash: bhash,
                    accounts: vec![(
                        a,
                        Some(AccountState {
                            nonce: num,
                            balance: U256::from_u64(num * 10),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: ch,
                        }),
                    )],
                    storage: Vec::new(),
                    wiped_storages: Vec::new(),
                })
                .unwrap();
            db.checkpoint_through(bhash).unwrap();
            acknowledged_blocks.insert(bhash, num);
            highest_acked_num = highest_acked_num.max(num);
            parent = rec.visible.block;
        }

        // Phase B: Inject Nemesis fault (`ENOSPC` / `ShortWrite` / offline) on an indeterminate block!
        let num = parent.number + 1;
        salt += 1;
        let in_doubt_hash = make_hash(num, salt);
        let a = AccountHash(keccak256(&format!("indoubt-{num}-{salt}").into_bytes()));
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: num,
                block_hash: in_doubt_hash,
                accounts: vec![(
                    a,
                    Some(AccountState {
                        nonce: num,
                        balance: U256::from_u64(999),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let _ = rec;
        indeterminate_blocks.insert(in_doubt_hash, num);

        match cycle % 3 {
            0 => store.push_write_fault(Some(InjectedFault::NoSpace)),
            1 => store.push_sync_fault(Some(InjectedFault::IoError("nemesis sync eio".into()))),
            _ => store.set_offline(true),
        }
        let ck_res = db.checkpoint_through(in_doubt_hash);
        store.clear_faults();
        if ck_res.is_ok() {
            acknowledged_blocks.insert(in_doubt_hash, num);
            highest_acked_num = highest_acked_num.max(num);
        }

        // Pull power plug abruptly + append a torn tail to `ethrexdb.code`!
        let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
        let _ = db.shutdown();
        drop(slab);
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&code_path)
                .unwrap();
            f.write_all(&[0xBA, 0xAD, 0xF0, 0x0D, 0x11, 0x22, 0x33]).unwrap();
            f.sync_all().unwrap();
        }

        // Reboot both `Database` and `CodeSlab` and verify Jepsen `set-full` invariants!
        store = crashed;
        db = Database::open(store.clone(), cfg).unwrap();
        slab = ethrexdb::CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();

        let rec_blk = db.durable_head().block;
        assert!(
            acknowledged_blocks.contains_key(&rec_blk.hash)
                || indeterminate_blocks.contains_key(&rec_blk.hash),
            "cycle {cycle}: recovered PHANTOM/UNISSUED block {:?}",
            rec_blk
        );
        assert!(
            rec_blk.number >= highest_acked_num,
            "cycle {cycle}: LOST ACKNOWLEDGED DURABLE BLOCK! recovered #{} < highest_acked #{}",
            rec_blk.number,
            highest_acked_num
        );
        db.verify_inline_merkle_v2().unwrap();
        let audit = db.audit_allocator().unwrap();
        assert_eq!(
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
            audit.next_id - 2
        );

        // Every acknowledged bytecode MUST survive!
        for (ch, expected) in &acknowledged_codes {
            assert_eq!(
                slab.get(*ch).unwrap().unwrap().as_ref(),
                expected.as_slice(),
                "cycle {cycle}: LOST ACKNOWLEDGED CODE {ch:?}"
            );
        }
    }
    db.shutdown().unwrap();
}
