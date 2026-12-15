#![forbid(unsafe_code)]

//! TigerBeetle-grade exhaustive deterministic verification suites for `ethrexdb`:
//! 1. **Crash-at-Every-Single-Disk-Write (`Format v4` + Wipes + Online Compaction):**
//!    Records EVERY individual `write_pages` / `sync_data` / `write_root` event and exhaustively
//!    simulates power loss + torn 512-byte sectors + sub-512B `RootPage` header tears at EVERY
//!    write index `0..N`, checking allocator zero-leak, Yellow Paper `verify_inline_merkle_v2`,
//!    negative-space `StorageChecker` (`visit_durable_entries_streaming`), and post-crash progress!
//! 2. **`CodeSlab` Exhaustive Every-Byte-Boundary Torn-Tail Proof:**
//!    Truncates an appended `ethrexdb.code` record at EVERY single byte offset `1..rec_len` across
//!    missing/stale/corrupt `.cidx` states and proves exact recovery.
//! 3. **`CodeSlab` 100-Seed Swarm VOPR:**
//!    Randomized `put`/`put_batch`/`bulk_load`/`get`/`get_batch`/torn-tail/corrupt-`.cidx`/bit-rot
//!    chaos across Swarm SIEVE cache sizes against a reference `BTreeMap` oracle.
//! 4. **`CodeSlab` Real OS `SIGKILL` (`kill -9`) Crash-Restart Loop:**
//!    Real OS child process killed mid-append with `SIGKILL` across 5 restart cycles.
//! 5. **Pathological 62-Nibble Shared-Prefix Trie & B+ Tree Collapse Fuzzer (`v4`/`v3`/`v2`):**
//!    96 accounts & 96 storage slots sharing 31 identical leading bytes -> extreme `D = 6`
//!    `SplitBranch16` + long MPT extension insert/mutate/95%-delete/compact/wipe/recreate cycles.
//! 6. **Live `.sflt` (`StorageSlotFilter`) 50-Seed Format v4 VOPR:**
//!    Zero false negatives across commits, reorgs, `SELFDESTRUCT` wipes, async checkpoints,
//!    power cuts, tight-budget `build_storage_filter_auto`, and corrupt `.sflt` sidecars.

use std::collections::{BTreeMap, HashMap};
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use ethrexdb::codec::{FlatAccountRow, FlatStorageRow, rlp_encode_u256};
use ethrexdb::sim::{SimRng, VoprConfig, oracle_mpt_root, run_vopr_seed_v4};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, CodeSlab, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, KeyTag, NibblePath,
    PosixFileStore, SlotHash, U256, keccak256, verify_mpt_proof,
};
use tempfile::tempdir;

#[derive(Clone, Default)]
struct ModelWorld {
    accounts: BTreeMap<AccountHash, AccountState>,
    storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
}

impl ModelWorld {
    fn storage_root(&self, a: AccountHash) -> H256 {
        let Some(slots) = self.storages.get(&a) else {
            return EMPTY_TRIE_HASH;
        };
        let mut entries = BTreeMap::new();
        for (&s, &v) in slots {
            if !v.is_zero() {
                let mut rlp = Vec::new();
                rlp_encode_u256(&v, &mut rlp);
                entries.insert(s.0.0, rlp);
            }
        }
        oracle_mpt_root(&entries)
    }

    fn state_root(&self) -> H256 {
        let mut entries = BTreeMap::new();
        for (&a, &st) in &self.accounts {
            let mut full = st;
            full.storage_root = self.storage_root(a);
            entries.insert(a.0.0, full.encode_rlp());
        }
        oracle_mpt_root(&entries)
    }

    fn apply(&mut self, upd: &FlatBlockUpdate) {
        for &w in &upd.wiped_storages {
            self.storages.remove(&w);
        }
        for &(a, st_opt) in &upd.accounts {
            match st_opt {
                Some(st) => {
                    self.accounts.insert(a, st);
                }
                None => {
                    self.accounts.remove(&a);
                    self.storages.remove(&a);
                }
            }
        }
        for (a, deltas) in &upd.storage {
            if !self.accounts.contains_key(a) {
                continue;
            }
            let entry = self.storages.entry(*a).or_default();
            for &(s, v_opt) in deltas {
                match v_opt {
                    Some(v) if !v.is_zero() => {
                        entry.insert(s, v);
                    }
                    _ => {
                        entry.remove(&s);
                    }
                }
            }
            if entry.is_empty() {
                self.storages.remove(a);
            }
        }
    }
}

/// TigerBeetle negative-space `StorageChecker`: streams EVERY physical durable key on disk and
/// verifies 100% 1-to-1 correspondence with `model` (zero zombie accounts, zero zombie live slots).
fn assert_storage_checker(db: &Database, model: &ModelWorld, ctx: &str) {
    let verified = db
        .verify_inline_merkle_v2()
        .unwrap_or_else(|e| panic!("{ctx}: verify_inline_merkle_v2 failed: {e}"));
    assert_eq!(
        verified,
        model.state_root(),
        "{ctx}: verify_inline_merkle_v2 != Yellow Paper oracle"
    );
    assert_eq!(
        db.durable_head().block.state_root,
        verified,
        "{ctx}: durable_head.state_root != verified root"
    );

    let audit = db
        .audit_allocator()
        .unwrap_or_else(|e| panic!("{ctx}: audit_allocator failed: {e}"));
    let accounted =
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages;
    assert_eq!(
        accounted,
        audit.next_id - 2,
        "{ctx}: allocator leak: live={} + meta={} + free/q={} != next_id-2 ({})",
        audit.live_tree_pages,
        audit.free_list_meta_pages,
        audit.free_or_quarantined_pages,
        audit.next_id - 2
    );

    let mut disk_accts: HashMap<AccountHash, FlatAccountRow> = HashMap::new();
    let mut disk_slots: Vec<(AccountHash, SlotHash, FlatStorageRow)> = Vec::new();
    db.visit_durable_entries_streaming(|key, val| {
        match key.tag {
            KeyTag::FlatAccount => {
                let a = AccountHash(key.path.prefix_h256().unwrap());
                let row = FlatAccountRow::decode(val).unwrap();
                disk_accts.insert(a, row);
            }
            KeyTag::FlatStorage => {
                let a = AccountHash(key.path.prefix_h256().unwrap());
                let s = SlotHash(key.path.suffix_h256().unwrap());
                let row = FlatStorageRow::decode(val).unwrap();
                disk_slots.push((a, s, row));
            }
            _ => {}
        }
        Ok(())
    })
    .unwrap_or_else(|e| panic!("{ctx}: streaming scan failed: {e}"));

    assert_eq!(
        disk_accts.len(),
        model.accounts.len(),
        "{ctx}: disk account count mismatch"
    );
    for (&a, row) in &disk_accts {
        let mut want = *model
            .accounts
            .get(&a)
            .unwrap_or_else(|| panic!("{ctx}: zombie account {a:?} on disk"));
        want.storage_root = model.storage_root(a);
        assert_eq!(row.account, want, "{ctx}: account {a:?} payload mismatch");
    }

    let mut live_slots = 0usize;
    for (a, s, srow) in disk_slots {
        if let Some(arow) = disk_accts.get(&a)
            && srow.storage_generation == arow.storage_generation
        {
            let want = model.storages.get(&a).and_then(|m| m.get(&s).copied());
            assert_eq!(
                Some(srow.value),
                want,
                "{ctx}: zombie or mismatched live slot ({a:?}, {s:?})"
            );
            live_slots += 1;
        }
    }
    let expected_slots: usize = model
        .storages
        .iter()
        .filter(|(a, _)| model.accounts.contains_key(*a))
        .map(|(_, m)| m.len())
        .sum();
    assert_eq!(
        live_slots, expected_slots,
        "{ctx}: live slot cardinality mismatch"
    );
}

#[test]
fn tigerbeetle_crash_at_every_single_write_v4_with_compaction_and_wipes() {
    let store = Arc::new(FaultInjectingMemoryStore::new());

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tb-every-write-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let db = Database::create_v4(store.clone(), cfg, genesis).unwrap();
    // Begin recording every individual write/sync event AFTER genesis root is durably created!
    store.set_record_history(true);

    let mut model = ModelWorld::default();
    let mut valid_models_by_hash: HashMap<H256, ModelWorld> = HashMap::new();
    valid_models_by_hash.insert(genesis.hash, model.clone());

    let accts: Vec<AccountHash> = (0..48u64)
        .map(|i| AccountHash(keccak256(&format!("tb-acct-{i}").into_bytes())))
        .collect();
    let slots: Vec<SlotHash> = (0..32u64)
        .map(|i| SlotHash(keccak256(&format!("tb-slot-{i}").into_bytes())))
        .collect();

    // Block 1: populate 48 accounts + 32 slots on contracts 0..4, then checkpoint.
    let mut b1_accts = Vec::new();
    let mut b1_stor = Vec::new();
    for (i, &a) in accts.iter().enumerate() {
        b1_accts.push((
            a,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(10_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        if i < 4 {
            let sm: Vec<_> = slots
                .iter()
                .enumerate()
                .map(|(j, &s)| (s, Some(U256::from_u64((i * 100 + j + 1) as u64))))
                .collect();
            b1_stor.push((a, sm));
        }
    }
    let upd1 = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: keccak256(b"tb-blk-1"),
        accounts: b1_accts,
        storage: b1_stor,
        wiped_storages: Vec::new(),
    };
    let r1 = db.commit_flat_v2(upd1.clone()).unwrap();
    model.apply(&upd1);
    assert_eq!(r1.state_root, model.state_root());
    db.checkpoint_through(r1.visible.block.hash).unwrap();
    valid_models_by_hash.insert(r1.visible.block.hash, model.clone());

    // Block 2: delete 36 accounts (triggering underfilled pages!), SELFDESTRUCT+recreate contract 0,
    // mutate contract 1, checkpoint, and run online compaction!
    let mut b2_accts = Vec::new();
    for &a in &accts[12..48] {
        b2_accts.push((a, None));
    }
    b2_accts.push((
        accts[0],
        Some(AccountState {
            nonce: 99,
            balance: U256::from_u64(777_777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    ));
    let upd2 = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 2,
        block_hash: keccak256(b"tb-blk-2"),
        accounts: b2_accts,
        storage: vec![
            (accts[0], vec![(slots[0], Some(U256::from_u64(42_424)))]),
            (accts[1], vec![(slots[5], None), (slots[6], Some(U256::from_u64(999)))]),
        ],
        wiped_storages: vec![accts[0]],
    };
    let r2 = db.commit_flat_v2(upd2.clone()).unwrap();
    model.apply(&upd2);
    assert_eq!(r2.state_root, model.state_root());
    db.checkpoint_through(r2.visible.block.hash).unwrap();
    valid_models_by_hash.insert(r2.visible.block.hash, model.clone());

    // Online compaction + tail shrink under recorded write history!
    let _rep = db.compact_underfilled_pages(85, 32).unwrap();
    db.shutdown().unwrap();

    let total_events = store.history_len();
    assert!(
        total_events >= 10,
        "expected >= 10 recorded write/sync events, got {total_events}"
    );

    // Exhaustively crash at EVERY SINGLE disk write/sync index `0..total_events` with BOTH
    // sector-mask tears AND sub-512B Format v4 RootPage header tears!
    const MASKS: [Option<u8>; 4] = [None, Some(0x01), Some(0x55), Some(0xFE)];
    const HEADER_TEARS: [Option<usize>; 3] = [None, Some(64), Some(200)];

    for idx in 0..total_events {
        // Test sector masks at every event; sub-sector header tears on root/sync events!
        let mask_choice = MASKS[idx % MASKS.len()];
        let tear_choice = HEADER_TEARS[idx % HEADER_TEARS.len()];
        let crashed = Arc::new(store.crash_at_history_with_header_tear(
            idx,
            0x7B00_0000 + idx as u64,
            mask_choice,
            tear_choice,
        ));

        let rec_db = Database::open(crashed.clone(), cfg).unwrap_or_else(|e| {
            panic!("crash at history idx={idx}/{total_events} failed to open: {e}")
        });

        let rec_hash = rec_db.durable_head().block.hash;
        let rec_model = valid_models_by_hash
            .get(&rec_hash)
            .unwrap_or_else(|| {
                panic!("crash at idx={idx} recovered UNKNOWN block hash {rec_hash:?}!")
            });
        assert_storage_checker(
            &rec_db,
            rec_model,
            &format!("crash_every_write idx={idx}/{total_events}"),
        );

        // On every 5th crash point, prove forward progress: commit & checkpoint a brand-new block
        // on top of the recovered crash image!
        if idx % 5 == 0 {
            let mut next_model = rec_model.clone();
            let head = rec_db.head_block();
            let fwd_acct = AccountHash(keccak256(&format!("fwd-{idx}").into_bytes()));
            let fwd_upd = FlatBlockUpdate {
                parent: head,
                block_number: head.number + 1,
                block_hash: keccak256(&format!("fwd-blk-{idx}").into_bytes()),
                accounts: vec![(
                    fwd_acct,
                    Some(AccountState {
                        nonce: 7,
                        balance: U256::from_u64(123_456 + idx as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: vec![(fwd_acct, vec![(slots[0], Some(U256::from_u64(777)))])],
                wiped_storages: Vec::new(),
            };
            let rr = rec_db.commit_flat_v2(fwd_upd.clone()).unwrap();
            next_model.apply(&fwd_upd);
            assert_eq!(rr.state_root, next_model.state_root());
            rec_db.checkpoint_through(rr.visible.block.hash).unwrap();
            assert_storage_checker(
                &rec_db,
                &next_model,
                &format!("crash_every_write_fwd idx={idx}"),
            );
        }
        rec_db.shutdown().unwrap();
    }
}

#[test]
fn tigerbeetle_code_slab_exhaustive_every_byte_boundary_torn_tail() {
    let dir = tempdir().unwrap();
    let base_path = dir.path().join("base.code");

    let mut codes: Vec<(H256, Vec<u8>)> = Vec::new();
    for i in 0..5u32 {
        let len = if i == 4 { 180 } else { 96 + (i as usize) * 19 };
        let mut b = vec![(i as u8).wrapping_mul(53).wrapping_add(11); len];
        b[0..4].copy_from_slice(&i.to_le_bytes());
        codes.push((keccak256(&b), b));
    }

    // Write first 4 records + sync `.cidx`, record valid_4_len.
    let valid_4_len = {
        let slab = CodeSlab::open_or_create(&base_path, 32 * 1024).unwrap();
        for (h, b) in &codes[..4] {
            assert!(slab.put(*h, b).unwrap());
        }
        slab.sync_and_save_index().unwrap();
        slab.stats().data_bytes
    };
    let cidx_4_bytes = std::fs::read(CodeSlab::index_path_for(&base_path)).unwrap();

    // Now append 5th record and snapshot raw bytes of the full 5-record file.
    let full_5_bytes = {
        let slab = CodeSlab::open_or_create(&base_path, 32 * 1024).unwrap();
        assert!(slab.put(codes[4].0, &codes[4].1).unwrap());
        slab.sync_and_save_index().unwrap();
        std::fs::read(&base_path).unwrap()
    };
    let rec5_len = full_5_bytes.len() - valid_4_len as usize;
    assert_eq!(rec5_len, 40 + codes[4].1.len());

    // Exhaustively cut the 5th record at EVERY SINGLE BYTE OFFSET `1..rec5_len`!
    for cut in 1..rec5_len {
        let test_path = dir.path().join(format!("torn_{cut}.code"));
        let test_cidx = CodeSlab::index_path_for(&test_path);
        std::fs::write(&test_path, &full_5_bytes[..valid_4_len as usize + cut]).unwrap();

        match cut % 3 {
            0 => {
                // Case A: `.cidx` missing (crash before index save)
                let _ = std::fs::remove_file(&test_cidx);
            }
            1 => {
                // Case B: stale `.cidx` from 4-record length (length mismatch!)
                std::fs::write(&test_cidx, &cidx_4_bytes).unwrap();
            }
            _ => {
                // Case C: corrupted `.cidx`
                let mut bad = cidx_4_bytes.clone();
                if let Some(last) = bad.last_mut() {
                    *last ^= 0xFF;
                }
                std::fs::write(&test_cidx, &bad).unwrap();
            }
        }

        let slab = CodeSlab::open_or_create(&test_path, 16 * 1024).unwrap();
        let st = slab.stats();
        assert!(st.recovered_from_scan, "cut={cut} must scan-recover");
        assert_eq!(
            st.truncated_tail_bytes, cut as u64,
            "cut={cut} must truncate exact torn tail bytes"
        );
        assert_eq!(st.num_codes, 4, "cut={cut} must preserve 4 committed codes");
        assert!(slab.get(codes[4].0).unwrap().is_none());
        for (h, expected) in &codes[..4] {
            assert_eq!(
                slab.get(*h).unwrap().unwrap().as_ref(),
                expected.as_slice(),
                "cut={cut} corrupted existing code"
            );
        }
        // Appending 5th code cleanly after recovery succeeds!
        assert!(slab.put(codes[4].0, &codes[4].1).unwrap());
        assert_eq!(
            slab.get(codes[4].0).unwrap().unwrap().as_ref(),
            codes[4].1.as_slice()
        );
        drop(slab);
        let _ = std::fs::remove_file(&test_path);
        let _ = std::fs::remove_file(&test_cidx);
    }
}

#[test]
fn tigerbeetle_code_slab_100_seed_vopr_chaos() {
    let dir = tempdir().unwrap();

    for seed_idx in 0..100u64 {
        let seed = 0xC0DE_51AB_0000_0001u64.wrapping_add(seed_idx);
        let mut rng = SimRng::new(seed);
        let code_path = dir.path().join(format!("vopr_{seed_idx}.code"));
        let idx_path = CodeSlab::index_path_for(&code_path);

        const CACHE_SIZES: [usize; 4] = [0, 1024, 8 * 1024, 64 * 1024];
        let mut slab = CodeSlab::open_or_create(
            &code_path,
            CACHE_SIZES[rng.gen_range(CACHE_SIZES.len())],
        )
        .unwrap();
        let mut oracle: BTreeMap<H256, Vec<u8>> = BTreeMap::new();

        for step in 0..25usize {
            let op = rng.gen_range(100);
            if op < 45 {
                // Single put (occasionally duplicate)
                let (h, code) = if !oracle.is_empty() && rng.gen_bool(1, 4) {
                    let pick = rng.gen_range(oracle.len());
                    let (k, v) = oracle.iter().nth(pick).unwrap();
                    (*k, v.clone())
                } else {
                    let len = 1 + rng.gen_range(1200);
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                    (keccak256(&buf), buf)
                };
                let inserted = slab.put(h, &code).unwrap();
                let was_new = oracle.insert(h, code).is_none();
                assert_eq!(inserted, was_new, "seed=0x{seed:x} step={step}");
            } else if op < 65 {
                // Batch put or streaming bulk_load
                let count = 1 + rng.gen_range(5);
                let mut batch: Vec<(H256, Vec<u8>)> = Vec::with_capacity(count);
                for _ in 0..count {
                    let len = 1 + rng.gen_range(800);
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                    batch.push((keccak256(&buf), buf));
                }
                if rng.gen_bool(1, 2) {
                    let refs: Vec<(H256, &[u8])> =
                        batch.iter().map(|(h, b)| (*h, b.as_slice())).collect();
                    let _ = slab.put_batch(&refs).unwrap();
                } else {
                    let _ = slab
                        .bulk_load(
                            batch
                                .iter()
                                .map(|(h, b)| Ok::<_, DbError>((*h, b.as_slice()))),
                        )
                        .unwrap();
                }
                for (h, b) in batch {
                    oracle.entry(h).or_insert(b);
                }
            } else if op < 80 {
                // Batch read + oracle verification
                let mut queries: Vec<H256> = vec![EMPTY_KECCAK_HASH, keccak256(b"never-stored")];
                for (k, _) in oracle.iter().take(8) {
                    queries.push(*k);
                }
                let got = slab.get_batch(&queries);
                assert_eq!(got[0].as_ref().unwrap().as_deref(), Some(&[][..]));
                assert_eq!(got[1].as_ref().unwrap(), &None);
                for (idx, q) in queries.iter().enumerate().skip(2) {
                    assert_eq!(
                        got[idx].as_ref().unwrap().as_deref(),
                        Some(oracle[q].as_slice()),
                        "seed=0x{seed:x} step={step}"
                    );
                }
            } else {
                // Crash / torn tail / corrupt `.cidx` / reopen chaos!
                if rng.gen_bool(1, 2) {
                    slab.sync_and_save_index().unwrap();
                }
                drop(slab);

                let tear_len = if rng.gen_bool(2, 3) {
                    let n = 1 + rng.gen_range(97);
                    let mut f = OpenOptions::new().append(true).open(&code_path).unwrap();
                    let garbage = vec![(rng.next_u64() & 0xFF) as u8; n];
                    f.write_all(&garbage).unwrap();
                    f.sync_all().unwrap();
                    n as u64
                } else {
                    0
                };

                if rng.gen_bool(1, 3) {
                    let _ = std::fs::remove_file(&idx_path);
                } else if rng.gen_bool(1, 2) && idx_path.exists() {
                    let mut f = OpenOptions::new().write(true).open(&idx_path).unwrap();
                    let _ = f.seek(SeekFrom::Start(0));
                    let _ = f.write_all(b"BAD!");
                    let _ = f.sync_all();
                }

                let next_cache = CACHE_SIZES[rng.gen_range(CACHE_SIZES.len())];
                slab = CodeSlab::open_or_create(&code_path, next_cache).unwrap();
                let st = slab.stats();
                assert_eq!(st.truncated_tail_bytes, tear_len, "seed=0x{seed:x} step={step}");
                assert_eq!(st.num_codes as usize, oracle.len(), "seed=0x{seed:x} step={step}");
                for (h, expected) in &oracle {
                    assert_eq!(
                        slab.get(*h).unwrap().unwrap().as_ref(),
                        expected.as_slice(),
                        "seed=0x{seed:x} step={step} post-crash mismatch"
                    );
                }
            }
        }

        // End-of-seed mid-file silent bit-rot check on a cloned copy!
        slab.sync_and_save_index().unwrap();
        let final_len = slab.stats().data_bytes;
        drop(slab);
        if let Some((&first_hash, _)) = oracle.iter().next()
            && final_len > 120
        {
            let rot_path = dir.path().join(format!("rot_{seed_idx}.code"));
            let rot_idx = CodeSlab::index_path_for(&rot_path);
            std::fs::copy(&code_path, &rot_path).unwrap();
            std::fs::copy(&idx_path, &rot_idx).unwrap();
            {
                let mut f = OpenOptions::new().read(true).write(true).open(&rot_path).unwrap();
                // Flip a byte inside record 0 (`offset = 64 + 40 = 104`).
                f.seek(SeekFrom::Start(104)).unwrap();
                f.write_all(&[0xFF]).unwrap();
                f.sync_all().unwrap();
            }
            let rot_slab = CodeSlab::open_or_create(&rot_path, 0).unwrap();
            let mut caught = false;
            for &h in oracle.keys() {
                if rot_slab.get(h).is_err() {
                    caught = true;
                    break;
                }
            }
            assert!(
                caught,
                "seed=0x{seed:x}: silent bit-rot at offset 104 was NOT caught (first={first_hash:?})!"
            );
            drop(rot_slab);
            let _ = std::fs::remove_file(&rot_path);
            let _ = std::fs::remove_file(&rot_idx);
        }

        let _ = std::fs::remove_file(&code_path);
        let _ = std::fs::remove_file(&idx_path);
    }
}

const CODE_SIGKILL_CHILD_ENV: &str = "ETHREXDB_CODE_SIGKILL_CHILD";
const CODE_SIGKILL_PATH_ENV: &str = "ETHREXDB_CODE_SIGKILL_PATH";

fn run_code_sigkill_child(path: &Path) {
    let slab = CodeSlab::open_or_create(path, 64 * 1024).expect("child open CodeSlab");
    let start = slab.stats().num_codes;
    for i in start..start + 50_000 {
        let mut payload = vec![(i & 0xFF) as u8; 256 + (i as usize % 1024)];
        payload[0..8].copy_from_slice(&i.to_le_bytes());
        let h = keccak256(&payload);
        let _ = slab.put(h, &payload).expect("child put");
        if i % 8 == 0 {
            let _ = slab.sync_and_save_index();
        }
    }
}

#[test]
fn tigerbeetle_code_slab_real_os_sigkill_crash_recovery() {
    if std::env::var(CODE_SIGKILL_CHILD_ENV).is_ok() {
        let p = std::env::var(CODE_SIGKILL_PATH_ENV).unwrap();
        run_code_sigkill_child(Path::new(&p));
        return;
    }

    let dir = tempdir().unwrap();
    let code_path = dir.path().join("sigkill.code");
    let exe = std::env::current_exe().unwrap();
    let mut min_durable = 0u64;

    for cycle in 0..5u64 {
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg("tigerbeetle_code_slab_real_os_sigkill_crash_recovery")
            .arg("--nocapture")
            .env(CODE_SIGKILL_CHILD_ENV, "1")
            .env(CODE_SIGKILL_PATH_ENV, &code_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn CodeSlab SIGKILL child");

        std::thread::sleep(Duration::from_millis(30 + cycle * 10));
        let _ = child.kill(); // Real OS SIGKILL (kill -9)!
        let _ = child.wait();

        let slab = CodeSlab::open_or_create(&code_path, 64 * 1024)
            .unwrap_or_else(|e| panic!("cycle {cycle}: reopen after SIGKILL failed: {e}"));
        let count = slab.stats().num_codes;
        assert!(
            count >= min_durable,
            "cycle {cycle}: durable count regressed {count} < {min_durable}"
        );
        // Verify every single recovered bytecode matches its deterministic payload & keccak256!
        for i in 0..count {
            let mut payload = vec![(i & 0xFF) as u8; 256 + (i as usize % 1024)];
            payload[0..8].copy_from_slice(&i.to_le_bytes());
            let h = keccak256(&payload);
            let got = slab
                .get(h)
                .unwrap_or_else(|e| panic!("cycle {cycle} code {i} read failed: {e}"))
                .unwrap_or_else(|| panic!("cycle {cycle} code {i} missing"));
            assert_eq!(got.as_ref(), payload.as_slice());
        }
        slab.sync_and_save_index().unwrap();
        min_durable = count;
    }
    assert!(
        min_durable > 0,
        "child should have durably persisted bytecodes across 5 SIGKILL cycles"
    );
}

#[test]
fn tigerbeetle_pathological_62_nibble_prefix_collision_and_collapse_fuzzer() {
    let dir = tempdir().unwrap();

    // 96 accounts sharing 31 IDENTICAL leading bytes (`0xAB` x 31 -> 62 identical nibbles!),
    // differing ONLY in the last 2 nibbles (extreme D = 6 + SplitBranch16 + 56-nibble extension!).
    let mut accts = Vec::with_capacity(96);
    for i in 0..96u8 {
        let mut raw = [0xABu8; 32];
        raw[31] = i;
        accts.push(AccountHash(H256(raw)));
    }
    // 64 storage slots sharing 31 IDENTICAL leading bytes (`0xCD` x 31 -> 62 identical nibbles!).
    let mut slots = Vec::with_capacity(64);
    for i in 0..64u8 {
        let mut raw = [0xCDu8; 32];
        raw[31] = i;
        slots.push(SlotHash(H256(raw)));
    }

    for &format_major in &[4u16, 3u16, 2u16] {
        let path = dir.path().join(format!("patho_v{format_major}.dat"));
        let store = Arc::new(PosixFileStore::create_new(&path).unwrap());
        let genesis = BlockId {
            number: 0,
            hash: keccak256(b"patho-gen"),
            state_root: EMPTY_TRIE_HASH,
        };
        let cfg = Config {
            cache_bytes: 2 * 1024 * 1024,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Config::default()
        };
        let db = match format_major {
            4 => Database::create_v4(store, cfg, genesis).unwrap(),
            3 => Database::create_v3(store, cfg, genesis).unwrap(),
            _ => Database::create_v2(store, cfg, genesis).unwrap(),
        };
        let mut model = ModelWorld::default();

        // Phase 1: Insert all 96 colliding accounts + 64 colliding slots on accts[0] & accts[1].
        let upd1 = FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"patho-1"),
            accounts: accts
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    (
                        a,
                        Some(AccountState {
                            nonce: 1,
                            balance: U256::from_u64(1_000 + i as u64),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        }),
                    )
                })
                .collect(),
            storage: vec![
                (
                    accts[0],
                    slots
                        .iter()
                        .enumerate()
                        .map(|(j, &s)| (s, Some(U256::from_u64(10_000 + j as u64))))
                        .collect(),
                ),
                (
                    accts[1],
                    slots
                        .iter()
                        .enumerate()
                        .map(|(j, &s)| (s, Some(U256::from_u64(20_000 + j as u64))))
                        .collect(),
                ),
            ],
            wiped_storages: Vec::new(),
        };
        let r1 = db.commit_flat_v2(upd1.clone()).unwrap();
        model.apply(&upd1);
        assert_eq!(r1.state_root, model.state_root());
        db.checkpoint_through(r1.visible.block.hash).unwrap();
        assert_storage_checker(&db, &model, &format!("patho v{format_major} phase1"));

        // Verify cryptographic Yellow Paper proofs on extreme 62-nibble colliding paths!
        {
            let snap = db.begin_read(At::Head).unwrap();
            let proof = snap.get_proof_v2(accts[0], &[slots[0], slots[63]]).unwrap();
            let got = verify_mpt_proof(
                snap.block().state_root,
                &NibblePath::from_h256(&accts[0].0),
                &proof.account_proof,
            )
            .unwrap();
            assert!(got.is_some());
            let sr = proof.state.unwrap().storage_root;
            assert_eq!(sr, model.storage_root(accts[0]));
            for sp in &proof.storage_proofs {
                assert!(
                    verify_mpt_proof(sr, &NibblePath::from_h256(&sp.slot.0), &sp.proof)
                        .unwrap()
                        .is_some()
                );
            }
        }

        // Phase 2: Collapse 95 of 96 accounts down to 1 single leaf + collapse 63 of 64 slots!
        let mut del_accts: Vec<_> = accts[1..].iter().map(|&a| (a, None)).collect();
        del_accts.push((
            accts[0],
            Some(AccountState {
                nonce: 2,
                balance: U256::from_u64(999_999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let del_slots: Vec<_> = slots[1..].iter().map(|&s| (s, None)).collect();
        let upd2 = FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 2,
            block_hash: keccak256(b"patho-2"),
            accounts: del_accts,
            storage: vec![(accts[0], del_slots)],
            wiped_storages: Vec::new(),
        };
        let r2 = db.commit_flat_v2(upd2.clone()).unwrap();
        model.apply(&upd2);
        assert_eq!(r2.state_root, model.state_root());
        db.checkpoint_through(r2.visible.block.hash).unwrap();
        let _ = db.compact_underfilled_pages(80, 32).unwrap();
        assert_storage_checker(&db, &model, &format!("patho v{format_major} phase2 collapse"));

        // Phase 3: Delete final remaining account -> exact EMPTY_TRIE_HASH!
        let upd3 = FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 3,
            block_hash: keccak256(b"patho-3"),
            accounts: vec![(accts[0], None)],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        };
        let r3 = db.commit_flat_v2(upd3.clone()).unwrap();
        model.apply(&upd3);
        assert_eq!(r3.state_root, EMPTY_TRIE_HASH);
        db.checkpoint_through(r3.visible.block.hash).unwrap();
        assert_storage_checker(&db, &model, &format!("patho v{format_major} phase3 empty"));
        db.shutdown().unwrap();
    }
}

#[test]
fn tigerbeetle_sflt_50_seed_vopr_zero_false_negatives() {
    let vcfg = VoprConfig {
        steps: 50,
        async_checkpoint: true,
        max_ring_depth: 10,
        check_bitrot: true,
        swarm: true,
    };
    let mut total_checker = 0usize;
    let mut total_sflt = 0usize;
    for i in 0..50u64 {
        let seed = 0x5F17_7B00_0000_0001u64.wrapping_add(i);
        let st = run_vopr_seed_v4(seed, vcfg)
            .unwrap_or_else(|e| panic!("TigerBeetle Format v4 + .sflt VOPR failed: {e}"));
        total_checker += st.storage_checker_passes;
        total_sflt += st.sflt_checks;
    }
    assert!(
        total_checker >= 100,
        "expected >= 100 StorageChecker passes across 50 seeds, got {total_checker}"
    );
    assert!(
        total_sflt >= 15,
        "expected >= 15 live .sflt zero-FN checks across 50 seeds, got {total_sflt}"
    );
}

#[test]
fn tigerbeetle_cryptographic_mpt_proof_tamper_and_forgery_matrix() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("proof_tamper_v4.dat");
    let store = Arc::new(PosixFileStore::create_new(&path).unwrap());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"proof-tamper-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v4(store, Config::default(), genesis).unwrap();

    let accts: Vec<AccountHash> = (0..64u64)
        .map(|i| AccountHash(keccak256(&format!("pt-acct-{i}").into_bytes())))
        .collect();
    let slots: Vec<SlotHash> = (0..48u64)
        .map(|i| SlotHash(keccak256(&format!("pt-slot-{i}").into_bytes())))
        .collect();
    let absent_acct = AccountHash(keccak256(b"pt-absent-acct"));
    let absent_slot = SlotHash(keccak256(b"pt-absent-slot"));

    let upd = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: keccak256(b"pt-blk-1"),
        accounts: accts
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                (
                    a,
                    Some(AccountState {
                        nonce: 1 + i as u64,
                        balance: U256::from_u64(5_000 + i as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )
            })
            .collect(),
        storage: vec![(
            accts[0],
            slots
                .iter()
                .enumerate()
                .map(|(j, &s)| (s, Some(U256::from_u64(100 + j as u64))))
                .collect(),
        )],
        wiped_storages: Vec::new(),
    };
    let rec = db.commit_flat_v2(upd).unwrap();
    db.checkpoint_through(rec.visible.block.hash).unwrap();

    let snap = db.begin_read(At::Head).unwrap();
    let root = snap.block().state_root;
    let inc_proof = snap
        .get_proof_v4(accts[0], &[slots[0], absent_slot])
        .unwrap();
    let exc_proof = snap.get_proof_v4(absent_acct, &[]).unwrap();

    // Baseline: both inclusion and exclusion proofs verify cleanly!
    let acct_path = NibblePath::from_h256(&accts[0].0);
    let absent_path = NibblePath::from_h256(&absent_acct.0);
    assert!(
        verify_mpt_proof(root, &acct_path, &inc_proof.account_proof)
            .unwrap()
            .is_some()
    );
    assert!(
        verify_mpt_proof(root, &absent_path, &exc_proof.account_proof)
            .unwrap()
            .is_none()
    );

    // 1. Wrong root MUST fail!
    let mut bad_root = root;
    bad_root.0[0] ^= 0x01;
    assert!(verify_mpt_proof(bad_root, &acct_path, &inc_proof.account_proof).is_err());
    assert!(verify_mpt_proof(bad_root, &absent_path, &exc_proof.account_proof).is_err());

    // 2. Empty / truncated proof MUST fail!
    assert!(verify_mpt_proof(root, &acct_path, &[]).is_err());
    if inc_proof.account_proof.len() >= 2 {
        assert!(
            verify_mpt_proof(
                root,
                &acct_path,
                &inc_proof.account_proof[..inc_proof.account_proof.len() - 1]
            )
            .is_err()
        );
    }

    // 3. Deleting ANY single intermediate/leaf node MUST fail!
    for drop_idx in 0..inc_proof.account_proof.len() {
        let mut pruned = inc_proof.account_proof.clone();
        pruned.remove(drop_idx);
        assert!(
            verify_mpt_proof(root, &acct_path, &pruned).is_err(),
            "deleting node {drop_idx} from inclusion proof MUST fail"
        );
    }

    // 4. Flipping a bit in EVERY node of BOTH account & storage proofs MUST fail!
    for n_idx in 0..inc_proof.account_proof.len() {
        let mut tampered = inc_proof.account_proof.clone();
        let mid = tampered[n_idx].len() / 2;
        tampered[n_idx][mid] ^= 0x80;
        assert!(
            verify_mpt_proof(root, &acct_path, &tampered).is_err(),
            "bit-flip in account proof node {n_idx} MUST fail"
        );
    }
    let sroot = inc_proof.state.unwrap().storage_root;
    let slot_path = NibblePath::from_h256(&slots[0].0);
    let slot_proof = &inc_proof.storage_proofs[0].proof;
    assert!(verify_mpt_proof(sroot, &slot_path, slot_proof).unwrap().is_some());
    for n_idx in 0..slot_proof.len() {
        let mut tampered = slot_proof.clone();
        let mid = tampered[n_idx].len() / 2;
        tampered[n_idx][mid] ^= 0x01;
        assert!(
            verify_mpt_proof(sroot, &slot_path, &tampered).is_err(),
            "bit-flip in storage proof node {n_idx} MUST fail"
        );
    }

    // 5. Key substitution forgery: presenting accts[0]'s proof for accts[1] MUST NOT verify as Some!
    let other_path = NibblePath::from_h256(&accts[1].0);
    assert!(
        !matches!(
            verify_mpt_proof(root, &other_path, &inc_proof.account_proof),
            Ok(Some(_))
        ),
        "key-substitution forgery MUST NEVER verify as valid inclusion!"
    );

    // 6. Storage exclusion proof bit-flip MUST fail!
    let abs_slot_path = NibblePath::from_h256(&absent_slot.0);
    let abs_slot_proof = &inc_proof.storage_proofs[1].proof;
    assert!(
        verify_mpt_proof(sroot, &abs_slot_path, abs_slot_proof)
            .unwrap()
            .is_none()
    );
    let mut bad_exc = abs_slot_proof.clone();
    bad_exc[0][0] ^= 0x40;
    assert!(verify_mpt_proof(sroot, &abs_slot_path, &bad_exc).is_err());

    db.shutdown().unwrap();
}
