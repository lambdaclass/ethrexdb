#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, BulkFlatAccount, Config,
    Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexAccountUpdate, EthrexStateStore,
    FlatBlockUpdate, H256, PageStore, PosixFileStore, SlotHash, U256, hash_address, keccak256,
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

fn make_account(nonce: u64, balance: u64, code_hash: H256) -> AccountState {
    AccountState {
        nonce,
        balance: U256::from_u64(balance),
        storage_root: EMPTY_TRIE_HASH,
        code_hash,
    }
}

fn sort_bulk_accounts(accounts: &mut [BulkFlatAccount]) {
    accounts.sort_by_key(|(a, _, _)| *a);
    for (_, _, slots) in accounts.iter_mut() {
        slots.sort_by_key(|(s, _)| *s);
    }
}

#[test]
fn milestone25_adaptive_exec_cap_config_override_and_1_to_1_fairness() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Verify `Config::exec_spec_worker_cap` override modes (`None`, `Some(2)`, `Some(0)`).
    let path_fixed = dir.path().join("m25_cap_fixed.dat");
    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&path_fixed).unwrap());
        let cfg = Config::default()
            .cache_bytes(8 * 1024 * 1024)
            .exec_spec_worker_cap(Some(2));
        let db = Database::create_v5(
            store,
            cfg,
            BlockId {
                number: 0,
                hash: H256::ZERO,
                state_root: EMPTY_TRIE_HASH,
            },
        )
        .unwrap();
        assert_eq!(db.v2_max_exec_spec_workers(), 2);
        assert_eq!(db.v2_relief_exec_spec_workers(), 2);
        db.shutdown().unwrap();
    }
    let path_uncapped = dir.path().join("m25_cap_zero.dat");
    {
        let store: Arc<dyn PageStore> =
            Arc::new(PosixFileStore::create_new(&path_uncapped).unwrap());
        let cfg = Config::default()
            .cache_bytes(8 * 1024 * 1024)
            .exec_spec_worker_cap(Some(0));
        let db = Database::create_v5(
            store,
            cfg,
            BlockId {
                number: 0,
                hash: H256::ZERO,
                state_root: EMPTY_TRIE_HASH,
            },
        )
        .unwrap();
        assert_eq!(
            db.v2_max_exec_spec_workers(),
            db.v2_relief_exec_spec_workers()
        );
        assert!(db.v2_max_exec_spec_workers() >= 2);
        db.shutdown().unwrap();
    }

    // 2. Verify default adaptive cap (`None`) + balanced 1:1 `spec_storage`/`spec_state` fairness:
    //    flood BOTH 96 EOAs and 32 contracts during exec -> BOTH `b_ready` AND `stor_ready` hit
    //    high overlap without starving either lane!
    let path_fair = dir.path().join("m25_fair.dat");
    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut contracts = Vec::new();
    let mut eoas = Vec::new();
    for c in 0..32u64 {
        let acct = AccountHash(hash_tag(b"m25_fair_c", c));
        contracts.push(acct);
        let mut slots = Vec::with_capacity(32);
        for s in 0..32u64 {
            slots.push((slot_h(c, s), U256::from_u64(5_000 + c * 100 + s)));
        }
        initial.push((acct, make_account(1, 500 + c, EMPTY_KECCAK_HASH), slots));
    }
    for e in 0..96u64 {
        let acct = AccountHash(hash_tag(b"m25_fair_e", e));
        eoas.push(acct);
        initial.push((acct, make_account(1, 100 + e, EMPTY_KECCAK_HASH), Vec::new()));
    }
    sort_bulk_accounts(&mut initial);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(4);
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&path_fair).unwrap());
    let (db, _, _) = Database::bulk_load_v5_streaming(
        store,
        cfg,
        1,
        hash_tag(b"m25_fair_blk", 1),
        BulkConfig::default(),
        initial.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();

    assert!(
        db.v2_relief_exec_spec_workers() >= db.v2_max_exec_spec_workers(),
        "adaptive relief cap must be >= gentle base cap"
    );

    let parent = db.begin_read(At::Head).unwrap().block();
    let mut sess = db
        .begin_v2_block_session(parent, 2, hash_tag(b"m25_fair_blk", 2))
        .unwrap();

    let mut accounts = Vec::new();
    let mut storage = Vec::new();
    for (i, &eoa) in eoas.iter().enumerate() {
        let acc = make_account(2, 2_000 + i as u64, EMPTY_KECCAK_HASH);
        accounts.push((eoa, Some(acc)));
        sess.submit_account_deltas(&[(eoa, Some(acc))]);
    }
    for (c, &acct) in contracts.iter().enumerate() {
        let delta = vec![
            (slot_h(c as u64, 0), Some(U256::from_u64(99_000 + c as u64))),
            (slot_h(c as u64, 10), None),
            (slot_h(c as u64, 777), Some(U256::from_u64(88_000 + c as u64))),
        ];
        sess.submit_storage_deltas(acct, &delta, false);
        storage.push((acct, delta));
    }

    // Brief exec window so adaptive relief + 1:1 scheduler finish both lanes.
    std::thread::sleep(Duration::from_millis(80));

    let receipt = sess
        .finish(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: hash_tag(b"m25_fair_blk", 2),
            accounts,
            storage,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let tel = receipt.session_telemetry;
    assert!(
        tel.stor_ready >= 16,
        "1:1 scheduler + adaptive relief must deliver high stor_ready, got {tel:?}"
    );
    assert!(
        tel.b_ready >= 48,
        "1:1 scheduler + adaptive relief must deliver high b_ready, got {tel:?}"
    );

    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        receipt.visible.block.state_root
    );
    db.scrub_all_pages().expect("scrub after M25 fairness test");
    db.shutdown().unwrap();
}

#[test]
fn milestone25_session_actor_coalesced_ingress_batch_prefetch_and_dedup() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m25_coalesce.dat");

    let mut initial: Vec<BulkFlatAccount> = Vec::new();
    let mut contracts = Vec::new();
    let mut eoas = Vec::new();
    for c in 0..32u64 {
        let acct = AccountHash(hash_tag(b"m25_coal_c", c));
        contracts.push(acct);
        let mut slots = Vec::with_capacity(48);
        for s in 0..48u64 {
            slots.push((slot_h(c, s), U256::from_u64(1_000 + c * 100 + s)));
        }
        initial.push((acct, make_account(1, 500 + c, EMPTY_KECCAK_HASH), slots));
    }
    for e in 0..64u64 {
        let acct = AccountHash(hash_tag(b"m25_coal_e", e));
        eoas.push(acct);
        initial.push((acct, make_account(1, 100 + e, EMPTY_KECCAK_HASH), Vec::new()));
    }
    sort_bulk_accounts(&mut initial);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(4);
    {
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&path).unwrap());
        let (db, _, _) = Database::bulk_load_v5_streaming(
            store,
            cfg,
            1,
            hash_tag(b"m25_coal_blk", 1),
            BulkConfig::default(),
            initial.into_iter().map(Ok::<_, BulkError>),
        )
        .unwrap();
        db.shutdown().unwrap();
    }

    // Cold reopen!
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&path).unwrap());
    let db = Database::open(store, cfg).unwrap();
    let parent = db.begin_read(At::Head).unwrap().block();

    // First test an aborted burst session: dropping mid-burst must cleanly discard queued ingress.
    {
        let mut aborted = db
            .begin_v2_block_session(parent, 2, hash_tag(b"m25_coal_abort", 2))
            .unwrap();
        for (c, &acct) in contracts.iter().take(16).enumerate() {
            aborted.submit_contract_update(
                acct,
                Some(make_account(99, 999, EMPTY_KECCAK_HASH)),
                &[(slot_h(c as u64, 0), Some(U256::from_u64(42)))],
                false,
            );
        }
        // Drop without finish!
    }

    // Now run a real burst with duplicate back-to-back updates to the SAME contracts + EOAs,
    // proving deduplication + coalesced wave warming + bit-identical final root!
    let mut sess = db
        .begin_v2_block_session(parent, 2, hash_tag(b"m25_coal_blk", 2))
        .unwrap();
    let mut final_accounts = Vec::new();
    let mut final_storage = Vec::new();

    for (c, &acct) in contracts.iter().enumerate() {
        let slot0 = slot_h(c as u64, 0);
        let slot1 = slot_h(c as u64, 1);
        let st_v1 = make_account(2, 700 + c as u64, EMPTY_KECCAK_HASH);
        let st_v2 = make_account(3, 900 + c as u64, EMPTY_KECCAK_HASH);
        // Back-to-back updates to the same contract in the same burst (v2 overrides v1!).
        sess.submit_contract_update(acct, Some(st_v1), &[(slot0, Some(U256::from_u64(111)))], false);
        sess.submit_contract_update(
            acct,
            Some(st_v2),
            &[
                (slot0, Some(U256::from_u64(222 + c as u64))),
                (slot1, Some(U256::from_u64(333 + c as u64))),
            ],
            false,
        );
        final_accounts.push((acct, Some(st_v2)));
        final_storage.push((
            acct,
            vec![
                (slot0, Some(U256::from_u64(222 + c as u64))),
                (slot1, Some(U256::from_u64(333 + c as u64))),
            ],
        ));
    }
    for (i, &eoa) in eoas.iter().enumerate() {
        let st = make_account(2, 5_000 + i as u64, EMPTY_KECCAK_HASH);
        sess.submit_account_deltas(&[(eoa, Some(st))]);
        final_accounts.push((eoa, Some(st)));
    }

    // Wait briefly for coalesced prefetch + fanout to populate deep anchor cache before finish().
    let mut warmed_stor_anchors = 0usize;
    for _ in 0..100 {
        if let Some(st) = db.v2_deep_anchor_stats() {
            warmed_stor_anchors = st.storage_entries + st.pinned_entries;
            if warmed_stor_anchors >= 16 {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        warmed_stor_anchors >= 16,
        "coalesced ingress prefetch must warm Tag 5 anchors into V2DeepAnchorCache before finish(), got {warmed_stor_anchors}"
    );
    // Allow Wave 3 worker hashing to settle before finish() cancels pending spec jobs.
    std::thread::sleep(Duration::from_millis(30));

    let receipt = sess
        .finish(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: hash_tag(b"m25_coal_blk", 2),
            accounts: final_accounts,
            storage: final_storage,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert!(
        receipt.session_telemetry.stor_ready >= 16,
        "expected coalesced contracts to be ready before finish(): {:?}",
        receipt.session_telemetry
    );

    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        receipt.visible.block.state_root
    );
    db.scrub_all_pages().expect("scrub after coalesced burst");
    db.shutdown().unwrap();
}

#[test]
fn milestone25_state_view_get_account_and_code_direct_and_batch() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("m25_view_code.dat");
    let code_path = dir.path().join("m25_view_code.code");

    let store_io: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let db = Arc::new(
        Database::create_v5(
            store_io,
            Config::default().cache_bytes(8 * 1024 * 1024),
            BlockId {
                number: 0,
                hash: H256::ZERO,
                state_root: EMPTY_TRIE_HASH,
            },
        )
        .unwrap(),
    );
    let state_store = EthrexStateStore::new(db);
    state_store
        .attach_code_slab(&code_path, 4 * 1024 * 1024)
        .unwrap();

    let eoa_addr = [0x11u8; 20];
    let contract_addr = [0x22u8; 20];
    let missing_code_addr = [0x33u8; 20];
    let absent_addr = [0x44u8; 20];

    let contract_code = vec![0x60, 0x80, 0x60, 0x40, 0x52, 0xfe, 0x00, 0xab];
    let contract_code_hash = keccak256(&contract_code);
    let missing_code_hash = keccak256(b"not_inserted_into_code_slab");

    state_store
        .put_code(contract_code_hash, &contract_code)
        .unwrap();

    let eoa_state = make_account(7, 123_456, EMPTY_KECCAK_HASH);
    let contract_state = make_account(2, 999, contract_code_hash);
    let missing_code_state = make_account(1, 55, missing_code_hash);

    let parent = state_store.state_view(At::Head).unwrap().block();
    let _vis = state_store
        .apply_account_updates(
            parent,
            BlockId {
                number: 1,
                hash: hash_tag(b"m25_view_blk", 1),
                state_root: EMPTY_TRIE_HASH,
            },
            &[
                EthrexAccountUpdate {
                    address: eoa_addr,
                    info: Some(eoa_state),
                    removed: false,
                    removed_storage: false,
                    added_storage: Vec::new(),
                },
                EthrexAccountUpdate {
                    address: contract_addr,
                    info: Some(contract_state),
                    removed: false,
                    removed_storage: false,
                    added_storage: Vec::new(),
                },
                EthrexAccountUpdate {
                    address: missing_code_addr,
                    info: Some(missing_code_state),
                    removed: false,
                    removed_storage: false,
                    added_storage: Vec::new(),
                },
            ],
            None,
        )
        .unwrap();

    let view = state_store.state_view(At::Head).unwrap();

    // 1. EOA: returns `Some((state, Some(empty)))` with zero CodeSlab lookup!
    let (got_eoa, got_eoa_code) = view
        .get_account_and_code_direct(eoa_addr)
        .unwrap()
        .expect("eoa present");
    assert_eq!(got_eoa, eoa_state);
    assert_eq!(got_eoa_code.as_deref(), Some(&[][..]));

    // 2. Contract with bytecode in CodeSlab: zero-copy exact match via both raw & hashed APIs!
    let (got_c, got_c_code) = view
        .get_account_and_code_direct(contract_addr)
        .unwrap()
        .expect("contract present");
    assert_eq!(got_c, contract_state);
    assert_eq!(got_c_code.as_deref(), Some(contract_code.as_slice()));

    let (got_c2, got_c2_code) = view
        .get_account_and_code_hashed(hash_address(&contract_addr))
        .unwrap()
        .expect("contract hashed present");
    assert_eq!(got_c2, contract_state);
    assert_eq!(got_c2_code.as_deref(), Some(contract_code.as_slice()));

    // 3. Contract whose bytecode isn't in CodeSlab returns `Some((state, None))`.
    let (got_mc, got_mc_code) = view
        .get_account_and_code_direct(missing_code_addr)
        .unwrap()
        .expect("missing-code contract present");
    assert_eq!(got_mc, missing_code_state);
    assert!(got_mc_code.is_none());

    // 4. Absent account returns `None`.
    assert!(
        view.get_account_and_code_direct(absent_addr)
            .unwrap()
            .is_none()
    );

    // 5. Batched `multi_get_accounts_and_codes_hashed` matches 1:1 in input order!
    let batch = view
        .multi_get_accounts_and_codes_hashed(&[
            hash_address(&eoa_addr),
            hash_address(&contract_addr),
            hash_address(&missing_code_addr),
            hash_address(&absent_addr),
        ])
        .unwrap();
    assert_eq!(batch.len(), 4);
    assert_eq!(batch[0].as_ref().unwrap().0, eoa_state);
    assert_eq!(batch[0].as_ref().unwrap().1.as_deref(), Some(&[][..]));
    assert_eq!(batch[1].as_ref().unwrap().0, contract_state);
    assert_eq!(
        batch[1].as_ref().unwrap().1.as_deref(),
        Some(contract_code.as_slice())
    );
    assert_eq!(batch[2].as_ref().unwrap().0, missing_code_state);
    assert!(batch[2].as_ref().unwrap().1.is_none());
    assert!(batch[3].is_none());

    // 6. Detaching CodeSlab gracefully returns `None` for non-empty contract code while EOAs still
    //    return `Some(Bytes::new())`!
    state_store.detach_code_slab().unwrap();
    let (_, after_detach_code) = view
        .get_account_and_code_direct(contract_addr)
        .unwrap()
        .expect("contract still present");
    assert!(after_detach_code.is_none());
    let (_, after_detach_eoa) = view
        .get_account_and_code_direct(eoa_addr)
        .unwrap()
        .expect("eoa still present");
    assert_eq!(after_detach_eoa.as_deref(), Some(&[][..]));
}
