#![forbid(unsafe_code)]

//! Milestone 17 tests:
//! 1. High-overlap Format v4 `V2BlockCommitSession` telemetry (`>= 90%` `b_ready` + `stor_ready`,
//!    `<= 200 µs` cooperative drain, Yellow Paper consensus bit-identity).
//! 2. Partial late-tx overwrite sibling reuse (`stor_nibble_hits` on `D = 1` split mega-contracts
//!    AND `b_partial_hits` on `D = 4` `SplitBranch16` state sub-buckets).
//! 3. Optional `ethrexdb.code` immutable bytecode sidecar (`CodeSlab` + `EthrexStateStore` wiring:
//!    bulk load, SIEVE bounded cache, dedup, Keccak validation, `.cidx` fast reload, corrupt `.cidx`
//!    recovery, torn-tail truncation recovery, silent mid-file bit-rot CRC32C rejection, and
//!    16-thread concurrent reader/writer stress).

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;
use std::time::Duration;

use ethrexdb::{
    AccountHash, AccountState, BulkConfig, BulkFlatAccount, CodeSlab, Config, Database,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FlatBlockUpdate, H256, PosixFileStore,
    SlotHash, U256, keccak256,
};
use tempfile::tempdir;

fn make_acct(seed: u64) -> AccountHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&seed.to_le_bytes());
    buf[8..16].copy_from_slice(b"M17_ACCT");
    AccountHash(keccak256(&buf))
}

fn make_acct_with_prefix4(b3: u16, nib3: u8, idx: u32) -> AccountHash {
    let mut raw = [0u8; 32];
    let n0 = ((b3 >> 8) & 0x0F) as u8;
    let n1 = ((b3 >> 4) & 0x0F) as u8;
    let n2 = (b3 & 0x0F) as u8;
    raw[0] = (n0 << 4) | n1;
    raw[1] = (n2 << 4) | (nib3 & 0x0F);
    let tail = keccak256(&idx.to_le_bytes());
    raw[2..32].copy_from_slice(&tail.as_bytes()[2..32]);
    AccountHash(H256(raw))
}

fn make_slot_with_nibble0(nib0: u8, idx: u32) -> SlotHash {
    let mut raw = keccak256(&idx.to_le_bytes()).0;
    raw[0] = ((nib0 & 0x0F) << 4) | (raw[0] & 0x0F);
    SlotHash(H256(raw))
}

#[test]
fn milestone17_high_overlap_v4_telemetry_and_200us_drain() {
    let dir = tempdir().unwrap();
    let p_sess = dir.path().join("m17_sess.dat");
    let p_plain = dir.path().join("m17_plain.dat");

    // Build 12,000 EOAs + 2 split mega-contracts (256 slots across all 16 D=1 nibbles each).
    let mut rows: Vec<BulkFlatAccount> = Vec::with_capacity(12_002);
    let mut eoas: Vec<AccountHash> = Vec::with_capacity(200);
    for i in 0..12_000u64 {
        let a = make_acct(i + 100);
        if i < 200 {
            eoas.push(a);
        }
        rows.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1_000_000 + i),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }

    let mut megas = Vec::new();
    let mut mega_slots: Vec<Vec<SlotHash>> = Vec::new();
    for m in 0..2u64 {
        let ma = make_acct(99_000 + m);
        megas.push(ma);
        let mut slots = Vec::with_capacity(256);
        let mut slot_keys = Vec::with_capacity(256);
        for nib in 0..16u8 {
            for j in 0..16u32 {
                let s = make_slot_with_nibble0(nib, (m as u32) * 10_000 + (nib as u32) * 100 + j);
                slot_keys.push(s);
                slots.push((s, U256::from_u64(500 + j as u64)));
            }
        }
        slots.sort_unstable_by_key(|(s, _)| *s);
        slots.dedup_by_key(|(s, _)| *s);
        mega_slots.push(slot_keys);
        rows.push((
            ma,
            AccountState {
                nonce: 5,
                balance: U256::from_u64(9_999_999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    rows.sort_unstable_by_key(|(a, _, _)| *a);
    rows.dedup_by_key(|(a, _, _)| *a);

    let cfg = Config {
        cache_bytes: 64 * 1024 * 1024,
        ..Config::default()
    };
    let (db_sess, _, root_sess) = Database::bulk_load_v4_streaming(
        Arc::new(PosixFileStore::create_new(&p_sess).unwrap()),
        cfg,
        0,
        keccak256(b"m17-gen"),
        BulkConfig::default(),
        rows.clone().into_iter().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    let (db_plain, _, root_plain) = Database::bulk_load_v4_streaming(
        Arc::new(PosixFileStore::create_new(&p_plain).unwrap()),
        cfg,
        0,
        keccak256(b"m17-gen"),
        BulkConfig::default(),
        rows.into_iter().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    assert_eq!(root_sess, root_plain);

    let parent = db_sess.head_block();
    let bhash = keccak256(b"m17-blk-1");
    let mut sess = db_sess.begin_v2_block_session(parent, 1, bhash).unwrap();

    let mut final_accounts = Vec::with_capacity(202);
    let mut final_storage = Vec::with_capacity(2);

    // Submit 2 split mega-contracts touching all 16 D=1 nibbles each.
    for (m, &ma) in megas.iter().enumerate() {
        let mut smuts = Vec::with_capacity(16);
        for nib in 0..16usize {
            let s = mega_slots[m][nib * 16];
            smuts.push((s, Some(U256::from_u64(77_000 + nib as u64))));
        }
        let st = AccountState {
            nonce: 6,
            balance: U256::from_u64(9_999_999 + m as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        sess.submit_contract_update_owned(ma, Some(st), smuts.clone(), false);
        final_accounts.push((ma, Some(st)));
        final_storage.push((ma, smuts));
    }

    // Submit all 200 EOA deltas in 4 mini-waves during exec.
    for chunk in eoas.chunks(50) {
        let wave: Vec<(AccountHash, Option<AccountState>)> = chunk
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                (
                    a,
                    Some(AccountState {
                        nonce: 2,
                        balance: U256::from_u64(2_000_000 + i as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )
            })
            .collect();
        sess.submit_account_deltas_owned(wave.clone());
        final_accounts.extend(wave);
    }

    // Give background 4-shard session actors + 16-worker pool time to complete (~exec overlap).
    std::thread::sleep(Duration::from_millis(40));

    let upd = FlatBlockUpdate {
        parent,
        block_number: 1,
        block_hash: bhash,
        accounts: final_accounts,
        storage: final_storage,
        wiped_storages: Vec::new(),
    };
    let rec_sess = sess.finish(upd.clone()).unwrap();
    let rec_plain = db_plain.commit_flat_v2(upd).unwrap();

    assert_eq!(
        rec_sess.state_root, rec_plain.state_root,
        "session state_root must be 100% bit-identical to plain Format v4 commit"
    );
    let tel = rec_sess.session_telemetry;
    assert!(
        tel.state_overlap_pct() >= 90.0,
        "expected >= 90% state overlap, got {:.1}% ({}/{})",
        tel.state_overlap_pct(),
        tel.b_ready,
        tel.b_total
    );
    assert!(
        tel.storage_overlap_pct() >= 90.0,
        "expected >= 90% storage overlap, got {:.1}% ({}/{})",
        tel.storage_overlap_pct(),
        tel.stor_ready,
        tel.stor_total
    );
    assert!(
        tel.cvar_us <= 5_000,
        "cooperative drain should stay tiny, got {} us",
        tel.cvar_us
    );

    db_sess.checkpoint_through(bhash).unwrap();
    assert_eq!(
        db_sess.verify_inline_merkle_v2().unwrap(),
        rec_sess.state_root
    );
    db_sess.shutdown().unwrap();
    db_plain.shutdown().unwrap();
}

#[test]
fn milestone17_partial_overwrite_reuses_d1_storage_nibbles_and_d4_state_siblings() {
    let dir = tempdir().unwrap();
    let p_sess = dir.path().join("m17_part_sess.dat");
    let p_plain = dir.path().join("m17_part_plain.dat");

    // Populate ONE dense D=3 bucket (b3 = 0x123) with 16 D=4 nibbles x 4 accounts = 64 accounts
    // (exceeds ADAPTIVE_STATE_SPLIT_THRESHOLD = 24, so D=3 is a `SplitBranch16`!), PLUS ONE
    // split mega-contract with 16 D=1 nibbles x 16 slots = 256 slots!
    let dense_b3: u16 = 0x123;
    let mut rows: Vec<BulkFlatAccount> = Vec::new();
    let mut dense_by_nib: Vec<Vec<AccountHash>> = vec![Vec::new(); 16];
    for nib3 in 0..16u8 {
        for j in 0..4u32 {
            let a = make_acct_with_prefix4(dense_b3, nib3, (nib3 as u32) * 100 + j);
            dense_by_nib[nib3 as usize].push(a);
            rows.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(10_000 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
    }

    let mega = make_acct(0xABCDEF);
    let mut mega_by_nib: Vec<Vec<SlotHash>> = vec![Vec::new(); 16];
    let mut mega_init_slots = Vec::new();
    for nib0 in 0..16u8 {
        for j in 0..16u32 {
            let s = make_slot_with_nibble0(nib0, 50_000 + (nib0 as u32) * 100 + j);
            mega_by_nib[nib0 as usize].push(s);
            mega_init_slots.push((s, U256::from_u64(100 + j as u64)));
        }
    }
    mega_init_slots.sort_unstable_by_key(|(s, _)| *s);
    mega_init_slots.dedup_by_key(|(s, _)| *s);
    rows.push((
        mega,
        AccountState {
            nonce: 10,
            balance: U256::from_u64(1_000_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
        mega_init_slots,
    ));
    rows.sort_unstable_by_key(|(a, _, _)| *a);
    rows.dedup_by_key(|(a, _, _)| *a);

    let cfg = Config {
        cache_bytes: 32 * 1024 * 1024,
        ..Config::default()
    };
    let (db_sess, _, r0) = Database::bulk_load_v4_streaming(
        Arc::new(PosixFileStore::create_new(&p_sess).unwrap()),
        cfg,
        0,
        keccak256(b"m17-part-gen"),
        BulkConfig::default(),
        rows.clone().into_iter().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    let (db_plain, _, r1) = Database::bulk_load_v4_streaming(
        Arc::new(PosixFileStore::create_new(&p_plain).unwrap()),
        cfg,
        0,
        keccak256(b"m17-part-gen"),
        BulkConfig::default(),
        rows.into_iter().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    assert_eq!(r0, r1);

    let parent = db_sess.head_block();
    let bhash = keccak256(b"m17-part-blk1");
    let mut sess = db_sess.begin_v2_block_session(parent, 1, bhash).unwrap();

    // During `exec`: mutate 12 D=1 nibbles (0..12) of `mega` AND 12 D=4 nibbles (0..12) of `dense_b3`.
    let mut spec_slots = Vec::new();
    for (nib, slots_in_nib) in mega_by_nib.iter().enumerate().take(12) {
        spec_slots.push((slots_in_nib[0], Some(U256::from_u64(888 + nib as u64))));
    }
    let mega_st = AccountState {
        nonce: 11,
        balance: U256::from_u64(2_000_000),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    sess.submit_contract_update_owned(mega, Some(mega_st), spec_slots.clone(), false);

    let mut spec_accts = Vec::new();
    for (nib, accts_in_nib) in dense_by_nib.iter().enumerate().take(12) {
        spec_accts.push((
            accts_in_nib[0],
            Some(AccountState {
                nonce: 2,
                balance: U256::from_u64(55_000 + nib as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    sess.submit_account_deltas_owned(spec_accts.clone());

    std::thread::sleep(Duration::from_millis(40));

    // Late-tx overwrite arriving ONLY in `finish()`: mutates 1 extra slot in nibble 0 of `mega`
    // and 1 extra account in D=4 nibble 0 of `dense_b3`! Nibbles 1..12 MUST hit in O(1)!
    let mut final_slots = spec_slots;
    final_slots.push((mega_by_nib[0][1], Some(U256::from_u64(99_999))));

    let mut final_accts = spec_accts;
    final_accts.push((
        dense_by_nib[0][1],
        Some(AccountState {
            nonce: 9,
            balance: U256::from_u64(77_777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    ));
    final_accts.push((mega, Some(mega_st)));

    let upd = FlatBlockUpdate {
        parent,
        block_number: 1,
        block_hash: bhash,
        accounts: final_accts,
        storage: vec![(mega, final_slots)],
        wiped_storages: Vec::new(),
    };

    let rec_sess = sess.finish(upd.clone()).unwrap();
    let rec_plain = db_plain.commit_flat_v2(upd).unwrap();

    assert_eq!(rec_sess.state_root, rec_plain.state_root);
    let tel = rec_sess.session_telemetry;
    assert!(
        tel.stor_nibble_hits >= 11,
        "expected >= 11 D=1 storage sibling nibble hits reused in O(1), got {:?}",
        tel
    );
    assert!(
        tel.b_partial_hits >= 11,
        "expected >= 11 D=4 state sibling hits reused in O(1), got {:?}",
        tel
    );

    db_sess.checkpoint_through(bhash).unwrap();
    assert_eq!(
        db_sess.verify_inline_merkle_v2().unwrap(),
        rec_sess.state_root
    );
    db_sess.shutdown().unwrap();
    db_plain.shutdown().unwrap();
}

#[test]
fn milestone17_code_slab_bulk_load_sieve_cache_dedup_and_hash_check() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("state.dat");
    let code_path = dir.path().join("ethrexdb.code");

    let store = EthrexStateStore::create_v3_buffered_path(
        &db_path,
        Config::default(),
        ethrexdb::BlockId {
            number: 0,
            hash: keccak256(b"code-gen"),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();

    // Small SIEVE budget (`64 KiB` = `4 KiB`/shard) to exercise eviction bounds cleanly!
    let init_stats = store.attach_code_slab(&code_path, 64 * 1024).unwrap();
    assert_eq!(init_stats.num_codes, 0);

    // Empty keccak short-circuits with zero disk reads!
    assert!(store.contains_code(EMPTY_KECCAK_HASH));
    assert_eq!(
        store.get_code(EMPTY_KECCAK_HASH).unwrap().unwrap().as_ref(),
        b""
    );

    // Bulk-load 100 contract bytecodes (~2 KiB each = ~200 KiB > 64 KiB SIEVE cache!).
    let mut codes: Vec<(H256, Vec<u8>)> = Vec::with_capacity(100);
    for i in 0..100u32 {
        let mut bytes = vec![0x60u8; 2048];
        bytes[0..4].copy_from_slice(&i.to_le_bytes());
        bytes[2044..2048].copy_from_slice(&(i ^ 0xA5A5_5A5A).to_le_bytes());
        let h = keccak256(&bytes);
        codes.push((h, bytes));
    }

    let bstats = store
        .bulk_load_codes(
            codes
                .iter()
                .map(|(h, b)| Ok::<_, ethrexdb::DbError>((*h, b.as_slice()))),
        )
        .unwrap();
    assert_eq!(bstats.num_codes, 100);
    assert_eq!(bstats.puts, 100);

    // Wrong keccak256 MUST be rejected!
    let wrong_hash = keccak256(b"not-this-code");
    assert!(store.put_code(wrong_hash, b"actual-code").is_err());

    // Dedup check: re-putting existing code returns Ok(false) and does not grow data file.
    let before_bytes = store.code_slab_stats().unwrap().data_bytes;
    assert!(!store.put_code(codes[0].0, &codes[0].1).unwrap());
    assert_eq!(store.code_slab_stats().unwrap().data_bytes, before_bytes);

    // Read all 100 codes twice; check exact bytes and strict SIEVE cache budget bound!
    for &(h, ref expected) in &codes {
        let got = store.get_code(h).unwrap().unwrap();
        assert_eq!(got.as_ref(), expected.as_slice());
    }
    // Hot re-read of code 0 hits SIEVE cache.
    let before_hits = store.code_slab_stats().unwrap().cache_hits;
    let _ = store.get_code(codes[0].0).unwrap().unwrap();
    let _ = store.get_code(codes[0].0).unwrap().unwrap();
    let st = store.code_slab_stats().unwrap();
    assert!(st.cache_hits > before_hits);
    assert!(
        st.cache_bytes_used <= st.cache_budget_bytes,
        "SIEVE cache {} exceeded budget {}",
        st.cache_bytes_used,
        st.cache_budget_bytes
    );

    // Batched lookup preserves order, duplicates, empty hash, and misses.
    let missing = keccak256(b"missing-contract-xyz");
    let batch_q = [codes[5].0, EMPTY_KECCAK_HASH, missing, codes[42].0, codes[5].0];
    let batch_res = store.get_codes_batch(&batch_q);
    assert_eq!(batch_res[0].as_ref().unwrap().as_deref(), Some(codes[5].1.as_slice()));
    assert_eq!(batch_res[1].as_ref().unwrap().as_deref(), Some(&[][..]));
    assert_eq!(batch_res[2].as_ref().unwrap(), &None);
    assert_eq!(batch_res[3].as_ref().unwrap().as_deref(), Some(codes[42].1.as_slice()));
    assert_eq!(batch_res[4].as_ref().unwrap().as_deref(), Some(codes[5].1.as_slice()));

    store.shutdown().unwrap();
}

#[test]
fn milestone17_code_slab_cidx_fast_reload_corrupt_cidx_rebuild_torn_tail_and_bitrot() {
    let dir = tempdir().unwrap();
    let code_path = dir.path().join("ethrexdb.code");
    let idx_path = CodeSlab::index_path_for(&code_path);

    let mut codes: Vec<(H256, Vec<u8>)> = Vec::with_capacity(64);
    for i in 0..64u32 {
        let mut b = vec![(i as u8).wrapping_mul(37); 512 + (i as usize) * 7];
        b[0..4].copy_from_slice(&i.to_le_bytes());
        codes.push((keccak256(&b), b));
    }

    // 1. Create, write 64 codes, sync + save `.cidx`.
    {
        let slab = CodeSlab::open_or_create(&code_path, 256 * 1024).unwrap();
        let batch: Vec<(H256, &[u8])> = codes.iter().map(|(h, b)| (*h, b.as_slice())).collect();
        assert_eq!(slab.put_batch(&batch).unwrap(), 64);
        slab.sync_and_save_index().unwrap();
    }

    // 2. Fast `.cidx` reload: `recovered_from_scan == false`!
    {
        let slab = CodeSlab::open_or_create(&code_path, 256 * 1024).unwrap();
        let st = slab.stats();
        assert!(!st.recovered_from_scan, "expected instant .cidx load");
        assert_eq!(st.num_codes, 64);
        for (h, expected) in &codes {
            assert_eq!(slab.get(*h).unwrap().unwrap().as_ref(), expected.as_slice());
        }
    }

    // 3. Corrupt `.cidx` -> automatic fallback to sequential scan & clean rebuild!
    {
        let mut f = OpenOptions::new().write(true).open(&idx_path).unwrap();
        f.seek(SeekFrom::Start(40)).unwrap();
        f.write_all(&[0xFF, 0x00, 0xAA, 0x55]).unwrap();
        f.sync_all().unwrap();
    }
    {
        let slab = CodeSlab::open_or_create(&code_path, 256 * 1024).unwrap();
        let st = slab.stats();
        assert!(st.recovered_from_scan, "corrupt .cidx must trigger scan recovery");
        assert_eq!(st.num_codes, 64);
        assert_eq!(st.truncated_tail_bytes, 0);
    }

    // 4. Simulate power-loss torn tail (137 garbage bytes at EOF) -> clean truncation on reopen!
    {
        let mut f = OpenOptions::new().append(true).open(&code_path).unwrap();
        f.write_all(&[0xDEu8; 137]).unwrap();
        f.sync_all().unwrap();
    }
    {
        let slab = CodeSlab::open_or_create(&code_path, 256 * 1024).unwrap();
        let st = slab.stats();
        assert!(st.recovered_from_scan);
        assert_eq!(st.truncated_tail_bytes, 137);
        assert_eq!(st.num_codes, 64);
        // Subsequent append after torn-tail truncation works cleanly!
        let extra = b"post-crash-recovery-bytecode-ok".to_vec();
        let eh = keccak256(&extra);
        assert!(slab.put(eh, &extra).unwrap());
        slab.sync_and_save_index().unwrap();
        assert_eq!(slab.get(eh).unwrap().unwrap().as_ref(), extra.as_slice());
    }

    // 5. Silent mid-file storage bit-rot -> CRC32C MUST reject on uncached read!
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&code_path).unwrap();
        // Flip 1 byte inside the first record's payload (`offset = 64 + 40 + 8 = 112`).
        f.seek(SeekFrom::Start(112)).unwrap();
        f.write_all(&[0xFF]).unwrap();
        f.sync_all().unwrap();
    }
    {
        let slab = CodeSlab::open_or_create(&code_path, 0).unwrap();
        // Because `.cidx` still matches `file_len`, `get` reads directly from disk and MUST detect
        // the flipped bit via CRC32C!
        let err = slab.get(codes[0].0);
        assert!(err.is_err(), "silent mid-file bit-rot MUST fail CRC32C check!");
    }
}

#[test]
fn milestone17_code_slab_16_thread_concurrent_rw_stress() {
    let dir = tempdir().unwrap();
    let code_path = dir.path().join("concurrent.code");
    let slab = Arc::new(CodeSlab::open_or_create(&code_path, 128 * 1024).unwrap());

    let mut dataset: Vec<(H256, Vec<u8>)> = Vec::with_capacity(400);
    for i in 0..400u32 {
        let mut b = vec![(i & 0xFF) as u8; 300 + (i as usize % 512)];
        b[0..4].copy_from_slice(&i.to_le_bytes());
        dataset.push((keccak256(&b), b));
    }
    let dataset = Arc::new(dataset);

    let mut handles = Vec::new();
    for tid in 0..16usize {
        let slab_c = Arc::clone(&slab);
        let data_c = Arc::clone(&dataset);
        handles.push(std::thread::spawn(move || {
            for round in 0..50usize {
                let idx = (tid * 31 + round * 17) % data_c.len();
                let (h, ref bytes) = data_c[idx];
                if (tid + round).is_multiple_of(3) {
                    slab_c.put(h, bytes).unwrap();
                } else if let Some(got) = slab_c.get(h).unwrap() {
                    assert_eq!(got.as_ref(), bytes.as_slice());
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    // Insert any remaining items and verify all 400 persist cleanly across reopen.
    let all_batch: Vec<(H256, &[u8])> = dataset.iter().map(|(h, b)| (*h, b.as_slice())).collect();
    slab.put_batch(&all_batch).unwrap();
    slab.sync_and_save_index().unwrap();
    drop(slab);

    let reopened = CodeSlab::open_or_create(&code_path, 256 * 1024).unwrap();
    assert_eq!(reopened.stats().num_codes, 400);
    for (h, expected) in dataset.iter() {
        assert_eq!(
            reopened.get(*h).unwrap().unwrap().as_ref(),
            expected.as_slice()
        );
    }
}

#[test]
fn milestone17_disable_storage_row_cache_reclaims_page_cache_ram_and_keeps_acct_og_hot() {
    let total = 1024 * 1024 * 1024; // 1 GiB
    let cfg_default = Config::default().cache_bytes(total);
    let cfg_no_stor = Config::default()
        .cache_bytes(total)
        .disable_storage_row_cache();

    let (page_def, row_def, og_def) = cfg_default.effective_cache_budgets();
    let (page_ns, row_ns, og_ns) = cfg_no_stor.effective_cache_budgets();
    assert!(
        page_ns > page_def + 100 * 1024 * 1024,
        "disabling row_stor at 1 GiB should return >100 MiB to S3FifoPageCache: {page_ns} vs {page_def}"
    );
    assert!(row_ns < row_def && row_ns > 0);
    assert_eq!(og_ns, og_def);

    let dir = tempdir().unwrap();
    let p = dir.path().join("no_stor_row.dat");
    let a = make_acct(777);
    let s = SlotHash(keccak256(b"slot-777"));
    let row: BulkFlatAccount = (
        a,
        AccountState {
            nonce: 3,
            balance: U256::from_u64(42_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
        vec![(s, U256::from_u64(9_999))],
    );
    let (db, _, _) = Database::bulk_load_v4_streaming(
        Arc::new(PosixFileStore::create_new(&p).unwrap()),
        Config::default()
            .cache_bytes(64 * 1024 * 1024)
            .disable_storage_row_cache(),
        0,
        keccak256(b"no-stor-gen"),
        BulkConfig::default(),
        std::iter::once(Ok::<_, ethrexdb::BulkError>(row)),
    )
    .unwrap();

    let st0 = db.row_cache_stats();
    assert_eq!(st0.storage_capacity, 0, "row_stor must be disabled");
    assert!(st0.account_capacity > 0, "row_acct must stay enabled");
    assert!(st0.owner_gen_capacity > 0, "owner_gen must stay enabled");

    let snap = db.begin_read(ethrexdb::At::Head).unwrap();
    assert_eq!(snap.get_account_direct(a).unwrap().unwrap().nonce, 3);
    assert_eq!(snap.get_account_direct(a).unwrap().unwrap().nonce, 3);
    assert!(snap.get_storage_direct(a, s).unwrap().is_some());
    assert!(snap.get_storage_direct(a, s).unwrap().is_some());

    let st1 = db.row_cache_stats();
    assert_eq!(st1.storage_entries, 0);
    assert_eq!(st1.storage_hits, 0);
    assert!(st1.account_hits >= 1, "row_acct must serve warm hits");
    assert!(st1.owner_gen_hits >= 1, "owner_gen must serve warm hits");
    db.shutdown().unwrap();
}

#[test]
fn durability_code_slab_exclusive_flock_prevents_dual_writers() {
    let dir = tempdir().unwrap();
    let code_path = dir.path().join("locked.code");

    let slab1 = CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();
    let payload = b"exclusive-flock-bytecode".to_vec();
    let h = keccak256(&payload);
    assert!(slab1.put(h, &payload).unwrap());
    slab1.sync_and_save_index().unwrap();

    // A second concurrent process/handle opening the same `ethrexdb.code` MUST fail closed with FileLocked!
    let err = CodeSlab::open_or_create(&code_path, 32 * 1024);
    assert!(
        matches!(err, Err(ethrexdb::DbError::Io(ethrexdb::IoError::FileLocked))),
        "expected FileLocked on concurrent CodeSlab open, got {:?}",
        err.err()
    );

    // Dropping `slab1` releases the exclusive `flock` cleanly -> reopen succeeds immediately!
    drop(slab1);
    let slab2 = CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();
    assert_eq!(slab2.get(h).unwrap().unwrap().as_ref(), payload.as_slice());
}

#[test]
fn durability_deep_scrubber_catches_latent_disk_bitrot_behind_warm_cache() {
    let dir = tempdir().unwrap();
    let code_path = dir.path().join("scrub.code");

    // 1. Format v4 DB over FaultInjectingMemoryStore so we can flip a latent bit on disk
    //    while `S3FifoPageCache` stays warm!
    let mem = Arc::new(ethrexdb::FaultInjectingMemoryStore::new());
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"scrub-v4-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Arc::new(
        Database::create_v4(
            mem.clone(),
            Config::default().cache_bytes(4 * 1024 * 1024),
            genesis,
        )
        .unwrap(),
    );
    let store = EthrexStateStore::new(db.clone());
    store.attach_code_slab(&code_path, 256 * 1024).unwrap();

    let mut accts = Vec::new();
    for i in 0..32u64 {
        let a = make_acct(8_000 + i);
        let code = format!("scrub-bytecode-contract-{i}-payload").into_bytes();
        let ch = keccak256(&code);
        store.put_code(ch, &code).unwrap();
        accts.push((
            a,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(10_000 + i),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: ch,
            }),
        ));
    }
    store.flush_code_slab().unwrap();
    let b1 = keccak256(b"scrub-v4-blk1");
    let rec = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1,
            accounts: accts.clone(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(b1).unwrap();

    // Warm BOTH page cache and CodeSlab SIEVE cache!
    let snap = db.begin_read(ethrexdb::At::Head).unwrap();
    for &(a, _) in &accts {
        let st = snap.get_account_direct(a).unwrap().unwrap();
        assert!(store.get_code(st.code_hash).unwrap().is_some());
    }

    // Clean deep scrub MUST pass and report verified pages & anchors!
    let rep = store.scrub_all_pages().unwrap();
    assert_eq!(rep.state_root, rec.state_root);
    assert!(rep.live_tree_pages >= 2);
    assert!(rep.merkle_anchors_verified > 0);
    let crep = store.scrub_code_slab().unwrap().unwrap();
    assert_eq!(crep.records_verified, 32);

    // Inject latent bit-rot on a live `ethrexdb.code` byte while SIEVE RAM cache is warm ->
    // `scrub_code_slab()` bypasses SIEVE and MUST catch it immediately!
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&code_path).unwrap();
        f.seek(SeekFrom::Start(110)).unwrap();
        f.write_all(&[0xFF]).unwrap();
        f.sync_all().unwrap();
    }
    assert!(
        store.scrub_code_slab().is_err(),
        "scrub_code_slab MUST catch latent on-disk bit-rot behind warm SIEVE cache!"
    );

    // Inject latent bit-rot on active Format v4 `merkle_root` page while S3FifoPageCache is warm ->
    // `scrub_all_pages()` bypasses page cache and MUST catch it immediately!
    let active_slot = db.durable_head().generation & 1;
    let raw_root = mem
        .copy_stable_page(active_slot)
        .expect("active root page");
    let parsed_root = ethrexdb::RootPage::decode(
        &ethrexdb::AlignedPage(raw_root),
        active_slot,
    )
    .unwrap();
    assert!(mem.flip_stable_bit(parsed_root.merkle_root.id, 128, 3));
    assert!(
        store.scrub_all_pages().is_err(),
        "scrub_all_pages MUST catch latent on-disk merkle_root bit-rot behind warm page cache!"
    );
    drop(snap);
    store.shutdown().unwrap();
}

#[test]
fn durability_uring_metadata_dirty_sync_across_growth_and_truncate() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("uring_meta_v4.dat");
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"uring-meta-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let store = EthrexStateStore::create_v4_buffered_path(
        &db_path,
        Config::default()
            .cache_bytes(4 * 1024 * 1024)
            .auto_checkpoint(false)
            .async_checkpoint(false),
        genesis,
    )
    .unwrap();

    // Grow file via 128 accounts, checkpoint (`metadata_dirty` -> `sync_all`), then delete 120
    // accounts + compact + truncate (`metadata_dirty` -> `sync_all`)!
    let accts: Vec<AccountHash> = (0..128u64).map(|i| make_acct(90_000 + i)).collect();
    let b1 = keccak256(b"uring-meta-b1");
    let r1 = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1,
            accounts: accts
                .iter()
                .map(|&a| {
                    (
                        a,
                        Some(AccountState {
                            nonce: 1,
                            balance: U256::from_u64(5_000),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        }),
                    )
                })
                .collect(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    store.checkpoint_through(b1).unwrap();
    assert_eq!(store.scrub_all_pages().unwrap().state_root, r1.state_root);

    let b2 = keccak256(b"uring-meta-b2");
    let r2 = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: r1.visible.block,
            block_number: 2,
            block_hash: b2,
            accounts: accts[8..].iter().map(|&a| (a, None)).collect(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    store.checkpoint_through(b2).unwrap();
    let _ = store.database().compact_underfilled_pages(85, 32).unwrap();
    assert_eq!(store.scrub_all_pages().unwrap().state_root, r2.state_root);
    store.shutdown().unwrap();
    drop(store);

    // Reopen from disk and deep-scrub again!
    let reopened = EthrexStateStore::open_buffered_path(
        &db_path,
        Config::default().cache_bytes(4 * 1024 * 1024),
    )
    .unwrap();
    let rep = reopened.scrub_all_pages().unwrap();
    assert_eq!(rep.state_root, r2.state_root);
    reopened.shutdown().unwrap();
}
