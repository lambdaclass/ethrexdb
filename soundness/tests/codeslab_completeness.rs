#![forbid(unsafe_code)]

//! Reverse Reachable-Account `CodeSlab` Completeness Oracle Lifecycle Suite
//! (`soundness/tests/codeslab_completeness.rs`).
//!
//! Uses [`verify_reachable_codeslab_completeness`] — which exhaustively enumerates EVERY live
//! account from ONE coherent pinned `ReadSnapshot` boundary via `EthrexStateView::visit_live_accounts`
//! (strictly `O(overlay_accounts)` RAM, zero per-contract hash set, ZERO caller-supplied candidate
//! list!) — across:
//! 1. Uncheckpointed live overlays (including overlay-only contracts),
//! 2. Equal-height 1-block & depth-2 multi-block reorgs across competing contract deployments,
//! 3. Separate-block `SELFDESTRUCT` account deletion followed by later-block recreation with
//!    distinct bytecode,
//! 4. Durable checkpoint + `.lidx` + M58 `DeltaLeafOverlay` + real online compaction,
//! 5. Torn/corrupted `.cidx` sidecar contents AND torn tail bytes on `.code`,
//! 6. Abrupt power-loss window for a `.code` append that was not flushed before a checkpoint of
//!    the `Database` itself, as its automatic checkpoints are (proving the oracle actively detects
//!    the missing bytecode when the `.code` tail is lost, and passes when `flush_code_slab()`
//!    comes first, as in `EthrexStateStore::checkpoint_through`),
//! 7. Structurally valid (valid CRC32C) but **STALE** `.cidx` (`data_file_len < .code len`)
//!    triggering clean sequential recovery scan with `truncated_tail_bytes == 0`.

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, CodeSlab, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, EthrexStateStore, FlatBlockUpdate, H256, PosixFileStore, U256, keccak256,
};
use ethrexdb_soundness::codeslab_oracle::{
    CodeCompletenessViolation, verify_reachable_codeslab_completeness,
};
use tempfile::tempdir;

fn make_contract_code(tag: &str, seed: u64) -> (H256, Vec<u8>) {
    let mut code = vec![0x60, 0x80, 0x60, 0x40, 0x52, 0x34, 0x80, 0x15];
    code.extend_from_slice(tag.as_bytes());
    code.extend_from_slice(&seed.to_le_bytes());
    for i in 0..8u64 {
        code.extend_from_slice(&keccak256(&(seed * 31 + i).to_le_bytes()).0[..8]);
    }
    (keccak256(&code), code)
}

#[test]
fn codeslab_reverse_reachable_completeness_full_lifecycle() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("codeslab_lifecycle.db");
    let code_path = dir.path().join("codeslab_lifecycle.code");
    let cidx_path = CodeSlab::index_path_for(&code_path);

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s0-codeslab-lifecycle-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let make_cfg = || {
        Config::default()
            .ring_capacity(16)
            .auto_checkpoint(false)
            .async_checkpoint(false)
            .cache_bytes(4 * 1024 * 1024)
    };

    let file_store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let db = Arc::new(Database::create_v6(file_store, make_cfg(), genesis).unwrap());
    let store = EthrexStateStore::new(db);
    store.attach_code_slab(&code_path, 1024 * 1024).unwrap();

    let eoas: Vec<AccountHash> = (0u64..80)
        .map(|i| AccountHash(keccak256(&format!("s0-cs-eoa-{i}").into_bytes())))
        .collect();
    let c_shared_1 = AccountHash(keccak256(b"s0-cs-shared-1"));
    let c_shared_2 = AccountHash(keccak256(b"s0-cs-shared-2"));
    let c_fork_a1 = AccountHash(keccak256(b"s0-cs-fork-a1"));
    let c_fork_a2 = AccountHash(keccak256(b"s0-cs-fork-a2"));
    let c_fork_b = AccountHash(keccak256(b"s0-cs-fork-b"));
    let c_sd = AccountHash(keccak256(b"s0-cs-selfdestruct"));

    let (h_shared, code_shared) = make_contract_code("shared-erc20", 1);
    let (h_a1, code_a1) = make_contract_code("fork-a-depth1", 2);
    let (h_a2, code_a2) = make_contract_code("fork-a-depth2", 3);
    let (h_b, code_b) = make_contract_code("fork-b-canonical", 4);
    let (h_sd_v1, code_sd_v1) = make_contract_code("create2-v1", 5);
    let (h_sd_v2, code_sd_v2) = make_contract_code("create2-v2", 6);

    store
        .put_codes_batch(&[(h_shared, code_shared.as_slice()), (h_sd_v1, code_sd_v1.as_slice())])
        .unwrap();
    store.flush_code_slab().unwrap();

    let mut b1_accts: Vec<(AccountHash, Option<AccountState>)> = eoas
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            (
                a,
                Some(AccountState {
                    nonce: i as u64 + 1,
                    balance: U256::from_u64(1_000 + i as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )
        })
        .collect();
    b1_accts.push((
        c_shared_1,
        Some(AccountState {
            nonce: 1,
            balance: U256::ZERO,
            storage_root: EMPTY_TRIE_HASH,
            code_hash: h_shared,
        }),
    ));
    b1_accts.push((
        c_shared_2,
        Some(AccountState {
            nonce: 1,
            balance: U256::ZERO,
            storage_root: EMPTY_TRIE_HASH,
            code_hash: h_shared,
        }),
    ));
    b1_accts.push((
        c_sd,
        Some(AccountState {
            nonce: 1,
            balance: U256::from_u64(50),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: h_sd_v1,
        }),
    ));
    let r1 = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"s0-cs-blk-1"),
            accounts: b1_accts,
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();

    let slab = store.code_slab().unwrap();
    let rep_ov1 = verify_reachable_codeslab_completeness(
        &store.state_view(At::Head).unwrap(),
        &slab,
        true,
    )
    .unwrap();
    assert_eq!(rep_ov1.live_accounts_checked, 83);
    assert_eq!(rep_ov1.contract_accounts_checked, 3);
    assert_eq!(rep_ov1.non_empty_codes_verified, 3);

    store.checkpoint_through(r1.visible.block.hash).unwrap();
    store.build_leaf_directory().unwrap();

    // Multi-block Fork A (#2_A -> #3_A) deploying two distinct contracts, then depth-2 reorg!
    store
        .put_codes_batch(&[(h_a1, code_a1.as_slice()), (h_a2, code_a2.as_slice())])
        .unwrap();
    let r2_a = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: r1.visible.block,
            block_number: 2,
            block_hash: keccak256(b"s0-cs-blk-2-fork-A"),
            accounts: vec![(
                c_fork_a1,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(7),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: h_a1,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let _r3_a = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: r2_a.visible.block,
            block_number: 3,
            block_hash: keccak256(b"s0-cs-blk-3-fork-A"),
            accounts: vec![(
                c_fork_a2,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(8),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: h_a2,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let rep_3a = verify_reachable_codeslab_completeness(
        &store.state_view(At::Head).unwrap(),
        &slab,
        true,
    )
    .unwrap();
    assert_eq!(rep_3a.live_accounts_checked, 85);
    assert_eq!(rep_3a.non_empty_codes_verified, 5);

    assert_eq!(store.rollback(2).unwrap(), r1.visible.block);

    // Separate-block SELFDESTRUCT deletion of `c_sd` + 60 EOAs in #2_B!
    let mut del_b2: Vec<(AccountHash, Option<AccountState>)> =
        eoas[20..80].iter().map(|&a| (a, None)).collect();
    del_b2.push((c_sd, None));
    let r2_b = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: r1.visible.block,
            block_number: 2,
            block_hash: keccak256(b"s0-cs-blk-2-fork-B-del"),
            accounts: del_b2,
            storage: Vec::new(),
            wiped_storages: vec![c_sd],
        })
        .unwrap();
    let rep_2b = verify_reachable_codeslab_completeness(
        &store.state_view(At::Head).unwrap(),
        &slab,
        true,
    )
    .unwrap();
    assert_eq!(rep_2b.live_accounts_checked, 22);
    assert_eq!(rep_2b.contract_accounts_checked, 2);
    assert_eq!(rep_2b.non_empty_codes_verified, 2);

    // Later-block (#3_B) recreation of `c_sd` with brand-new bytecode `h_sd_v2` + `c_fork_b`!
    store
        .put_codes_batch(&[(h_b, code_b.as_slice()), (h_sd_v2, code_sd_v2.as_slice())])
        .unwrap();
    store.flush_code_slab().unwrap();
    let r3_b = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: r2_b.visible.block,
            block_number: 3,
            block_hash: keccak256(b"s0-cs-blk-3-fork-B-recreate"),
            accounts: vec![
                (
                    c_fork_b,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::from_u64(9),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: h_b,
                    }),
                ),
                (
                    c_sd,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::from_u64(99),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: h_sd_v2,
                    }),
                ),
            ],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();

    store.checkpoint_through(r3_b.visible.block.hash).unwrap();
    let compact = store.database().compact_underfilled_pages(95, 128).unwrap();
    assert!(
        compact.pages_merged > 0 || compact.tail_pages_reclaimed > 0,
        "expected real online compaction merges/reclaim in CodeSlab lifecycle, got {compact:?}"
    );
    let rep_post_compact = verify_reachable_codeslab_completeness(
        &store.state_view(At::Head).unwrap(),
        &slab,
        true,
    )
    .unwrap();
    assert_eq!(rep_post_compact.live_accounts_checked, 24);
    assert_eq!(rep_post_compact.contract_accounts_checked, 4);
    assert_eq!(rep_post_compact.non_empty_codes_verified, 4);

    drop(slab);
    store.shutdown().unwrap();
    drop(store);

    // Corrupt `.cidx` with torn garbage AND append 7 torn tail bytes to `.code`!
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&cidx_path).unwrap();
        let len = f.metadata().unwrap().len();
        assert!(len >= 36);
        f.seek(SeekFrom::Start(len - 8)).unwrap();
        f.write_all(&[0xFF; 8]).unwrap();
        f.sync_all().unwrap();
    }
    {
        let mut f = OpenOptions::new().append(true).open(&code_path).unwrap();
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33]).unwrap();
        f.sync_all().unwrap();
    }

    let reopened_file = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let reopened_db = Arc::new(Database::open(reopened_file, make_cfg()).unwrap());
    let reopened_store = EthrexStateStore::new(reopened_db);
    let slab_stats = reopened_store
        .attach_code_slab(&code_path, 1024 * 1024)
        .unwrap();
    assert!(slab_stats.recovered_from_scan);
    assert_eq!(slab_stats.truncated_tail_bytes, 7);

    let rec_slab = reopened_store.code_slab().unwrap();
    let rep_recovered = verify_reachable_codeslab_completeness(
        &reopened_store.state_view(At::Head).unwrap(),
        &rec_slab,
        true,
    )
    .unwrap();
    assert_eq!(rep_recovered.live_accounts_checked, 24);
    assert_eq!(rep_recovered.contract_accounts_checked, 4);
    assert_eq!(rep_recovered.non_empty_codes_verified, 4);

    reopened_store.scrub_all_pages().unwrap();
    assert_eq!(
        reopened_store.verify_inline_merkle_v2().unwrap(),
        r3_b.visible.block.state_root
    );
    drop(rec_slab);
    reopened_store.shutdown().unwrap();
}

#[test]
fn codeslab_unflushed_power_loss_window_and_stale_valid_cidx_recovery() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("window.db");
    let code_path = dir.path().join("window.code");
    let cidx_path = CodeSlab::index_path_for(&code_path);

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s0-cs-window-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let make_cfg = || {
        Config::default()
            .ring_capacity(8)
            .auto_checkpoint(false)
            .async_checkpoint(false)
            .cache_bytes(1024 * 1024)
    };

    let c1 = AccountHash(keccak256(b"s0-cs-win-c1"));
    let c2 = AccountHash(keccak256(b"s0-cs-win-c2"));
    let (h1, code1) = make_contract_code("win-c1", 101);
    let (h2, code2) = make_contract_code("win-c2", 102);

    let file_store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let db = Arc::new(Database::create_v6(file_store, make_cfg(), genesis).unwrap());
    let store = EthrexStateStore::new(db);
    store.attach_code_slab(&code_path, 0).unwrap();

    // Block 1: put_code, flushed by the store's checkpoint_through (durable baseline!).
    store.put_code(h1, &code1).unwrap();
    let r1 = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"s0-cs-win-b1"),
            accounts: vec![(
                c1,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::ZERO,
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: h1,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    store.checkpoint_through(r1.visible.block.hash).unwrap();

    // Snapshot the durable `.code` length & valid `.cidx` from Block 1 (L1)!
    let synced_len_l1 = std::fs::metadata(&code_path).unwrap().len();
    let stale_valid_cidx = std::fs::read(&cidx_path).unwrap();
    assert!(synced_len_l1 > 0 && stale_valid_cidx.len() >= 36);

    // Block 2: append `code2` WITHOUT calling `flush_code_slab()`, then checkpoint the `Database`
    // directly, which does not know about the slab!
    store.put_code(h2, &code2).unwrap();
    let r2 = store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent: r1.visible.block,
            block_number: 2,
            block_hash: keccak256(b"s0-cs-win-b2"),
            accounts: vec![(
                c2,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::ZERO,
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: h2,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    store
        .database()
        .checkpoint_through(r2.visible.block.hash)
        .unwrap();
    assert_eq!(std::fs::read(&cidx_path).unwrap(), stale_valid_cidx);

    // Case A (Unflushed-code durability window): simulate power loss losing unsynced `.code`
    // bytes beyond `synced_len_l1` (NO `shutdown()`!) -> oracle MUST detect `MissingCode` for `c2`!
    {
        let crash_db = dir.path().join("crash_unflushed.db");
        let crash_code = dir.path().join("crash_unflushed.code");
        let crash_cidx = CodeSlab::index_path_for(&crash_code);
        std::fs::copy(&db_path, &crash_db).unwrap();
        let code_bytes = std::fs::read(&code_path).unwrap();
        assert!(code_bytes.len() as u64 > synced_len_l1);
        std::fs::write(&crash_code, &code_bytes[..synced_len_l1 as usize]).unwrap();
        std::fs::write(&crash_cidx, &stale_valid_cidx).unwrap();

        let rec_db = Arc::new(
            Database::open(Arc::new(PosixFileStore::open(&crash_db).unwrap()), make_cfg()).unwrap(),
        );
        let rec_store = EthrexStateStore::new(rec_db);
        rec_store.attach_code_slab(&crash_code, 0).unwrap();
        let rec_slab = rec_store.code_slab().unwrap();
        let err = verify_reachable_codeslab_completeness(
            &rec_store.state_view(At::Head).unwrap(),
            &rec_slab,
            true,
        )
        .unwrap_err();
        assert_eq!(
            err,
            CodeCompletenessViolation::MissingCode {
                account: c2,
                code_hash: h2,
            },
            "losing unsynced .code tail after DB checkpoint MUST be caught by CodeSlab completeness oracle!"
        );
        drop(rec_slab);
        rec_store.shutdown().unwrap();
    }

    // Case B (Structurally valid CRC32C but STALE `.cidx` after `.code` is synced at L2 > L1,
    // e.g., power cut between `data.sync_all()` and atomic `.cidx` rename — NO `shutdown()`!):
    store.flush_code_slab().unwrap();
    let synced_len_l2 = std::fs::metadata(&code_path).unwrap().len();
    assert!(synced_len_l2 > synced_len_l1);
    {
        let stale_db = dir.path().join("crash_stale_cidx.db");
        let stale_code = dir.path().join("crash_stale_cidx.code");
        let stale_cidx = CodeSlab::index_path_for(&stale_code);
        std::fs::copy(&db_path, &stale_db).unwrap();
        std::fs::copy(&code_path, &stale_code).unwrap();
        // Install Block 1's structurally valid (CRC32C-valid!) but stale `.cidx` (L1 < L2)!
        std::fs::write(&stale_cidx, &stale_valid_cidx).unwrap();

        let rec_db = Arc::new(
            Database::open(Arc::new(PosixFileStore::open(&stale_db).unwrap()), make_cfg()).unwrap(),
        );
        let rec_store = EthrexStateStore::new(rec_db);
        let stats = rec_store.attach_code_slab(&stale_code, 0).unwrap();
        assert!(
            stats.recovered_from_scan,
            "structurally valid but stale .cidx (data_file_len L1 < L2) MUST trigger sequential scan!"
        );
        assert_eq!(
            stats.truncated_tail_bytes, 0,
            "synced .code file at L2 must have 0 truncated tail bytes"
        );
        let rec_slab = rec_store.code_slab().unwrap();
        let rep = verify_reachable_codeslab_completeness(
            &rec_store.state_view(At::Head).unwrap(),
            &rec_slab,
            true,
        )
        .unwrap();
        assert_eq!(rep.live_accounts_checked, 2);
        assert_eq!(rep.contract_accounts_checked, 2);
        assert_eq!(rep.non_empty_codes_verified, 2);
        drop(rec_slab);
        rec_store.shutdown().unwrap();
    }

    store.shutdown().unwrap();
}
