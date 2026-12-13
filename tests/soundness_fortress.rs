#![forbid(unsafe_code)]

//! **Phase 3 Soundness Fortress** — Adversarial Fault-Injection, Multi-Process `SIGKILL`,
//! Format v7 (`DataV7`) Footer + `.lidx` Sidecar Fail-Closed Corruption, and Concurrent MVCC
//! Snapshot Isolation Stress Suite.
//!
//! Covers four orthogonal soundness dimensions:
//! 1. **Real OS `SIGKILL` (`kill -9`) on Format v7 + `.lidx` + `.sflt` + `CodeSlab`**:
//!    Spawns real child OS processes hammering commits, `SELFDESTRUCT`+recreate wipes,
//!    async checkpoints, online compactions, `.lidx`/`.sflt` sidecars, and `CodeSlab` syncs;
//!    kills the child mid-flight with `SIGKILL`, then verifies on every recovery:
//!    - Bit-identical Yellow Paper `state_root` (independent reference recomputation +
//!      `verify_inline_merkle_v2` + `scrub_all_pages` + `audit_allocator`),
//!    - Cryptographic `eth_getProof` (`get_proof_v6` + `verify_mpt_proof`) for accounts & slots,
//!    - `CodeSlab` bytecode durability & `.cidx` recovery,
//!    - `.lidx` & `.sflt` fail-closed mismatch rejection and post-rebuild consistency.
//! 2. **Adversarial `DataV7` Footer Corruption Fail-Closed Matrix**:
//!    Raw bit-flips, unknown `footer_flags`, out-of-bounds `footer_off`, truncated headers/records,
//!    non-zero reserved bytes, overlapping/unsorted records, empty `non_empty_mask`, invalid
//!    `MptChildRef`, stale `storage_generation`, AND live on-disk `DataV7` page footer corruption.
//! 3. **Adversarial `.lidx` Sidecar Corruption & OOM-Bomb Fail-Closed Matrix**:
//!    Truncations, trailing bytes, bad magic/version/flags, bit-flips across every section,
//!    single-field `LeafDirIdentity` mismatches, sparse OOM-bomb headers, and stale sidecars.
//! 4. **Concurrent Multi-Reader MVCC Isolation Stress across Format v7 + `.lidx` +
//!    `HotStorageBucketCache` + `HotStateBucketCache` + `.sflt` + `HotRowCache`**:
//!    Concurrent readers pin `At::Head` and historical `At::Block` snapshots across active
//!    writes, `SELFDESTRUCT`+recreate wipes, reorg rollbacks, async checkpoints, and compactions,
//!    verifying exact account/slot values AND cryptographic `eth_getProof`s concurrently.

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, RwLock};
use std::time::{Duration, Instant};

use ethrexdb::codec::{FlatAccountRow, FlatStorageRow, StorageAnchorLoc, rlp_encode_u256};
use ethrexdb::merkle_v2::{
    compute_summary_from_sorted_accounts, compute_summary_from_sorted_flat,
};
use ethrexdb::page::{
    AlignedPage, FORMAT_MAJOR_V7, KvPageView, LeafBoundaryProof, ORDINARY_HEADER_LEN, PAGE_SIZE,
    PageError, PageKind, PageRef, encode_data_v7_page, page_crc32c,
};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, CodeSlab, Config, Database, DbKey, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FlatBlockUpdate, H256, LeafDirIdentity, LeafDirectory, NibblePath,
    PosixFileStore, RootPage, SlotHash, U256, default_lidx_path, keccak256, verify_mpt_proof,
};

// ============================================================================
// Shared deterministic Yellow Paper oracle helpers
// ============================================================================

fn det_acct(prefix_tag: &str, idx: u64) -> AccountHash {
    AccountHash(keccak256(&format!("{prefix_tag}-acct-{idx}").into_bytes()))
}

fn det_slot(acct_idx: u64, slot_idx: u64) -> SlotHash {
    let mut buf = [0u8; 24];
    buf[..8].copy_from_slice(b"fortslot");
    buf[8..16].copy_from_slice(&acct_idx.to_le_bytes());
    buf[16..24].copy_from_slice(&slot_idx.to_le_bytes());
    SlotHash(keccak256(&buf))
}

fn det_bytecode(block_num: u64, acct_idx: u64) -> Vec<u8> {
    let mut code = Vec::with_capacity(96);
    code.extend_from_slice(&[0x60, 0x80, 0x60, 0x40, 0x52]); // standard EVM prologue
    code.extend_from_slice(&block_num.to_le_bytes());
    code.extend_from_slice(&acct_idx.to_le_bytes());
    for k in 0..10u64 {
        let h = keccak256(&(block_num * 1_000 + acct_idx * 17 + k).to_le_bytes());
        code.extend_from_slice(&h.0[..8]);
    }
    code
}

/// Independently computes the canonical Ethereum Yellow Paper MPT `state_root` (and per-account
/// `storage_root`s) purely from logical `(accounts, storage)` maps, with ZERO database involvement.
fn compute_yellow_paper_state_root(
    accounts: &BTreeMap<AccountHash, AccountState>,
    storage: &BTreeMap<(AccountHash, SlotHash), U256>,
) -> (H256, BTreeMap<AccountHash, H256>) {
    let mut by_owner: BTreeMap<AccountHash, Vec<(NibblePath, Vec<u8>)>> = BTreeMap::new();
    for (&(acct, slot), &val) in storage {
        if val != U256::ZERO {
            let mut rlp = Vec::with_capacity(33);
            rlp_encode_u256(&val, &mut rlp);
            by_owner
                .entry(acct)
                .or_default()
                .push((NibblePath::from_h256(&slot.0), rlp));
        }
    }

    let mut storage_roots: BTreeMap<AccountHash, H256> = BTreeMap::new();
    let mut sorted_accounts: Vec<(NibblePath, AccountState)> = Vec::with_capacity(accounts.len());
    for (&acct, &base_state) in accounts {
        let sroot = if let Some(slots) = by_owner.get_mut(&acct) {
            slots.sort_by_key(|(p, _)| *p);
            compute_summary_from_sorted_flat(slots).to_root_hash()
        } else {
            EMPTY_TRIE_HASH
        };
        storage_roots.insert(acct, sroot);
        let mut resolved = base_state;
        resolved.storage_root = sroot;
        sorted_accounts.push((NibblePath::from_account(acct), resolved));
    }
    sorted_accounts.sort_by_key(|(p, _)| *p);
    let state_root = compute_summary_from_sorted_accounts(&sorted_accounts).to_root_hash();
    (state_root, storage_roots)
}

fn recompute_ordinary_crc(page: &mut AlignedPage) {
    let crc = page_crc32c(&page.0, 8);
    page.0[8..12].copy_from_slice(&crc.to_le_bytes());
}

// ============================================================================
// 1. Multi-Process Real `SIGKILL` Crash Recovery on Format v7 + .lidx + .sflt + CodeSlab
// ============================================================================

const SIGKILL_V7_CONTRACTS: u64 = 12;
const SIGKILL_V7_EOAS: u64 = 16;
const SIGKILL_V7_SLOTS: u64 = 8; // >= 4 slots per contract => DataV7 footers actively generated!

fn sigkill_v7_block_hash(num: u64) -> H256 {
    keccak256(&format!("fortress-sigkill-v7-block-{num}").into_bytes())
}

fn sigkill_v7_genesis() -> BlockId {
    BlockId {
        number: 0,
        hash: sigkill_v7_block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    }
}

type StorageUpdateBatch = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;

struct DeterministicV7Block {
    accounts_update: Vec<(AccountHash, Option<AccountState>)>,
    storage_update: StorageUpdateBatch,
    wiped_storages: Vec<AccountHash>,
    codes: Vec<(H256, Vec<u8>)>,
}

/// Deterministic block transition at height `num >= 1`:
/// - Updates EOAs and multi-slot contracts (8 slots each -> triggers DataV7 BucketAuthRecords)
/// - Every 4th block performs a real `SELFDESTRUCT`+recreate wipe on a rotating contract
/// - Produces fresh contract bytecode for `CodeSlab`
fn build_sigkill_v7_block_delta(num: u64) -> DeterministicV7Block {
    let mut accounts_update = Vec::new();
    let mut storage_update = Vec::new();
    let mut wiped_storages = Vec::new();
    let mut codes = Vec::new();

    let wipe_target = if num > 1 && num.is_multiple_of(4) {
        Some((num / 4) % SIGKILL_V7_CONTRACTS)
    } else {
        None
    };

    for i in 0..SIGKILL_V7_CONTRACTS {
        let a = det_acct("skv7-c", i);
        let code = det_bytecode(num, i);
        let ch = keccak256(&code);
        if num == 1 || i == (num % SIGKILL_V7_CONTRACTS) || wipe_target == Some(i) {
            codes.push((ch, code));
        }

        let is_wiped = wipe_target == Some(i);
        if is_wiped {
            wiped_storages.push(a);
        }

        // Write all accounts on block 1, then update a rotating subset + wiped contract each block.
        if num == 1 || is_wiped || (i % 3 == num % 3) {
            let effective_code_hash = if num == 1 || i == (num % SIGKILL_V7_CONTRACTS) || is_wiped {
                ch
            } else {
                // Keep code hash deterministic based on last block that rotated this contract.
                let last_code_blk = (1..=num)
                    .rev()
                    .find(|&b| {
                        b == 1
                            || i == (b % SIGKILL_V7_CONTRACTS)
                            || (b > 1 && b.is_multiple_of(4) && (b / 4) % SIGKILL_V7_CONTRACTS == i)
                    })
                    .unwrap_or(1);
                keccak256(&det_bytecode(last_code_blk, i))
            };
            accounts_update.push((
                a,
                Some(AccountState {
                    nonce: num * 10 + i + 1,
                    balance: U256::from_u64(num * 50_000 + i * 13 + 7),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: effective_code_hash,
                }),
            ));

            let mut slot_deltas = Vec::new();
            for j in 0..SIGKILL_V7_SLOTS {
                if is_wiped {
                    // Recreate 5 of the 8 slots after wipe (leaving 3 wiped slots absent!).
                    if j < 5 {
                        slot_deltas.push((
                            det_slot(i, j),
                            Some(U256::from_u64(num * 100_000 + i * 100 + j + 11)),
                        ));
                    }
                } else if num == 1 || (j + num).is_multiple_of(2) {
                    slot_deltas.push((
                        det_slot(i, j),
                        Some(U256::from_u64(num * 100_000 + i * 100 + j + 1)),
                    ));
                }
            }
            if !slot_deltas.is_empty() {
                storage_update.push((a, slot_deltas));
            }
        }
    }

    for i in 0..SIGKILL_V7_EOAS {
        if num == 1 || (i % 4 == num % 4) {
            let e = det_acct("skv7-e", i);
            accounts_update.push((
                e,
                Some(AccountState {
                    nonce: num + i + 1,
                    balance: U256::from_u64(num * 1_000 + i * 19 + 3),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
    }

    DeterministicV7Block {
        accounts_update,
        storage_update,
        wiped_storages,
        codes,
    }
}

/// Replay deterministic deltas `1..=target_block` in pure memory to build the exact Yellow Paper
/// expected state, expected `state_root`, and synced bytecodes.
#[allow(clippy::type_complexity)]
fn expected_sigkill_v7_state(
    target_block: u64,
) -> (
    H256,
    BTreeMap<AccountHash, AccountState>,
    BTreeMap<(AccountHash, SlotHash), U256>,
    BTreeMap<H256, Vec<u8>>,
) {
    let mut accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();
    let mut codes: BTreeMap<H256, Vec<u8>> = BTreeMap::new();

    for num in 1..=target_block {
        let delta = build_sigkill_v7_block_delta(num);
        for (h, code) in delta.codes {
            codes.insert(h, code);
        }
        for wiped in delta.wiped_storages {
            slots.retain(|&(a, _), _| a != wiped);
        }
        for (a, st_opt) in delta.accounts_update {
            if let Some(st) = st_opt {
                accts.insert(a, st);
            } else {
                accts.remove(&a);
            }
        }
        for (a, slot_deltas) in delta.storage_update {
            for (s, v_opt) in slot_deltas {
                if let Some(v) = v_opt.filter(|u| *u != U256::ZERO) {
                    slots.insert((a, s), v);
                } else {
                    slots.remove(&(a, s));
                }
            }
        }
    }

    let (state_root, storage_roots) = compute_yellow_paper_state_root(&accts, &slots);
    for (a, st) in &mut accts {
        st.storage_root = *storage_roots.get(a).unwrap_or(&EMPTY_TRIE_HASH);
    }
    (state_root, accts, slots, codes)
}

fn sflt_path_for(db_path: &Path) -> std::path::PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(".sflt");
    std::path::PathBuf::from(os)
}

fn code_path_for(db_path: &Path) -> std::path::PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(".code");
    std::path::PathBuf::from(os)
}

fn run_sigkill_v7_child(db_path: &Path, progress_path: &Path) {
    let lidx_path = default_lidx_path(db_path);
    let sflt_path = sflt_path_for(db_path);
    let code_path = code_path_for(db_path);

    let store = Arc::new(PosixFileStore::open(db_path).expect("child open posix v7"));
    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 512 * 1024)
        .hot_subtree_cache_bytes_strict(2 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(0)
        .max_pending_sealed(4);
    let db = Database::open(store, cfg).expect("child open v7 db");
    let _ = db.load_leaf_directory(&lidx_path);
    let _ = db.load_storage_filter(&sflt_path);
    let slab = CodeSlab::open_or_create(&code_path, 64 * 1024).expect("child open code slab");

    let mut progress_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(progress_path)
        .expect("open child progress watermark file");

    let mut head = db.durable_head().block;
    let start_num = head.number + 1;

    for num in start_num..start_num + 2_000 {
        let delta = build_sigkill_v7_block_delta(num);
        // Write & sync bytecodes BEFORE checkpointing the block that references them (strict WAL order!).
        for (ch, code) in delta.codes {
            let _ = slab.put(ch, &code).expect("slab put");
        }
        slab.sync_and_save_index().expect("slab sync");
        let _ = writeln!(progress_file, "CODE:{num}");
        let _ = progress_file.flush();

        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head,
                block_number: num,
                block_hash: sigkill_v7_block_hash(num),
                accounts: delta.accounts_update,
                storage: delta.storage_update,
                wiped_storages: delta.wiped_storages,
            })
            .expect("child commit_flat_v2");
        head = rec.visible.block;

        if num.is_multiple_of(2) && db.checkpoint_through(head.hash).is_ok() {
            let _ = writeln!(progress_file, "CKPT:{num}");
            let _ = progress_file.flush();
        }
        if num.is_multiple_of(5) {
            let _ = db.compact_underfilled_pages(85, 32);
        }
        if num.is_multiple_of(6) {
            if db.leaf_directory_stats().is_none() {
                let _ = db.build_leaf_directory();
            }
            let _ = db.save_leaf_directory(&lidx_path);
            let _ = db.save_storage_filter(&sflt_path);
        }
    }
}

fn read_child_watermarks(progress_path: &Path) -> (u64, u64) {
    let Ok(contents) = std::fs::read_to_string(progress_path) else {
        return (0, 0);
    };
    let mut max_ckpt = 0u64;
    let mut max_code = 0u64;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("CKPT:")
            && let Ok(n) = rest.trim().parse::<u64>()
        {
            max_ckpt = max_ckpt.max(n);
        } else if let Some(rest) = line.strip_prefix("CODE:")
            && let Ok(n) = rest.trim().parse::<u64>()
        {
            max_code = max_code.max(n);
        }
    }
    (max_ckpt, max_code)
}

fn verify_sigkill_v7_recovery(
    db_path: &Path,
    prev_block: u64,
    acked_ckpt: u64,
    acked_code: u64,
) -> u64 {
    let lidx_path = default_lidx_path(db_path);
    let sflt_path = sflt_path_for(db_path);
    let code_path = code_path_for(db_path);

    let store = Arc::new(PosixFileStore::open(db_path).expect("parent reopen posix v7"));
    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 512 * 1024)
        .hot_subtree_cache_bytes_strict(2 * 1024 * 1024)
        .async_checkpoint(false);
    let db = Database::open(store, cfg).expect("Database::open v7 after SIGKILL must succeed");
    assert_eq!(db.format_major(), FORMAT_MAJOR_V7);

    // 1. Allocator partition audit + deep scrub (verifies CRC32C, v6 anchors, AND DataV7 footers!).
    db.audit_allocator()
        .expect("allocator audit after v7 SIGKILL must pass");
    let scrub = db
        .scrub_all_pages()
        .expect("scrub_all_pages after v7 SIGKILL must pass");

    // 2. Assert BEFORE parent writes that child actually made durable progress AND ZERO acknowledged
    //    checkpoints were lost across SIGKILL!
    let recovered = db.durable_head().block;
    let rec_num = recovered.number;
    assert!(
        rec_num > prev_block,
        "child made ZERO durable progress before SIGKILL (recovered={rec_num} <= prev={prev_block})!"
    );
    assert!(
        rec_num >= acked_ckpt,
        "DURABILITY LOSS: acknowledged checkpoint {acked_ckpt} lost after SIGKILL (recovered={rec_num})!"
    );
    assert_eq!(recovered.hash, sigkill_v7_block_hash(rec_num));

    let (expected_root, expected_accts, expected_slots, expected_codes) =
        expected_sigkill_v7_state(rec_num);
    assert_eq!(
        recovered.state_root, expected_root,
        "recovered block {rec_num} state_root diverged from Yellow Paper reference!"
    );
    assert_eq!(scrub.state_root, expected_root);
    assert_eq!(
        db.verify_inline_merkle_v2()
            .expect("verify_inline_merkle_v2 after SIGKILL"),
        expected_root
    );

    // 3. Verify CodeSlab recovery: EVERY synced contract bytecode up to `max(rec_num, acked_code)`
    //    (including historical bytecodes no longer referenced by current accounts!) is intact!
    let slab =
        CodeSlab::open_or_create(&code_path, 64 * 1024).expect("reopen CodeSlab after SIGKILL");
    let code_watermark = rec_num.max(acked_code);
    let (_, _, _, all_synced_codes) = expected_sigkill_v7_state(code_watermark);
    for (ch, expected_code) in &all_synced_codes {
        let got = slab
            .get(*ch)
            .expect("CodeSlab::get")
            .unwrap_or_else(|| {
                panic!("missing synced bytecode {ch:?} (watermark={code_watermark}, rec={rec_num})")
            });
        assert_eq!(got.as_ref(), expected_code.as_slice());
        assert_eq!(keccak256(got.as_ref()), *ch);
    }
    for (acct, st) in &expected_accts {
        if st.code_hash != EMPTY_KECCAK_HASH {
            let expected_code = expected_codes
                .get(&st.code_hash)
                .expect("deterministic code map has code_hash");
            let got = slab
                .get(st.code_hash)
                .expect("CodeSlab::get")
                .unwrap_or_else(|| {
                    panic!("missing code for {acct:?} at recovered block {rec_num}")
                });
            assert_eq!(got.as_ref(), expected_code.as_slice());
        }
    }

    // 4. Verify `.sflt` & `.lidx` sidecar reload (either exact match or fail-closed Ok(None)),
    //    then ensure both are attached & consistent before probing every key!
    if db
        .load_storage_filter(&sflt_path)
        .expect("load_storage_filter")
        .is_none()
    {
        db.build_storage_filter(64 * 1024, 1)
            .expect("rebuild storage filter");
        db.save_storage_filter(&sflt_path)
            .expect("save storage filter");
    }
    if db
        .load_leaf_directory(&lidx_path)
        .expect("load_leaf_directory")
        .is_none()
    {
        db.build_leaf_directory().expect("rebuild leaf directory");
        db.save_leaf_directory(&lidx_path)
            .expect("save leaf directory");
    }
    assert!(db.leaf_directory_stats().is_some());

    // 5. Probe EVERY account & storage slot (including wiped/absent slots!) via `.lidx` + `.sflt`!
    let snap = db.begin_read(At::Head).unwrap();
    for (&a, &want_st) in &expected_accts {
        let got = snap.account(a).unwrap().expect("recovered account exists");
        assert_eq!(got, want_st, "account mismatch on {a:?} at block {rec_num}");
    }
    for i in 0..SIGKILL_V7_CONTRACTS {
        let a = det_acct("skv7-c", i);
        for j in 0..SIGKILL_V7_SLOTS {
            let s = det_slot(i, j);
            let want = expected_slots.get(&(a, s)).copied();
            assert_eq!(
                snap.storage(a, s).unwrap(),
                want,
                "storage() mismatch on ({i},{j}) at block {rec_num}"
            );
            assert_eq!(
                snap.get_storage_direct(a, s).unwrap(),
                want.map(|u| u.0),
                "get_storage_direct() mismatch on ({i},{j}) at block {rec_num}"
            );
        }
    }

    // 6. Cryptographic `eth_getProof` (`get_proof_v6` + `verify_mpt_proof`) against `expected_root`!
    let proof_targets = [
        det_acct("skv7-c", 0),
        det_acct("skv7-c", (rec_num / 4) % SIGKILL_V7_CONTRACTS),
        det_acct("skv7-e", 0),
        det_acct("skv7-absent", 999),
    ];
    for (idx, &target) in proof_targets.iter().enumerate() {
        let probe_slots: Vec<SlotHash> = if idx < 2 {
            vec![
                det_slot(if idx == 0 { 0 } else { (rec_num / 4) % SIGKILL_V7_CONTRACTS }, 0),
                det_slot(if idx == 0 { 0 } else { (rec_num / 4) % SIGKILL_V7_CONTRACTS }, 7),
            ]
        } else {
            Vec::new()
        };
        let proof = snap
            .get_proof_v6(target, &probe_slots)
            .expect("get_proof_v6 after SIGKILL");
        assert_eq!(proof.account, target);
        assert_eq!(proof.storage_proofs.len(), probe_slots.len());
        let verified_acct =
            verify_mpt_proof(expected_root, &NibblePath::from_account(target), &proof.account_proof)
                .expect("verify_mpt_proof account");
        if let Some(want_st) = expected_accts.get(&target) {
            assert_eq!(proof.state, Some(*want_st));
            assert_eq!(verified_acct.as_deref(), Some(want_st.encode_rlp().as_slice()));
            for (sp, &expected_slot) in proof.storage_proofs.iter().zip(&probe_slots) {
                assert_eq!(sp.slot, expected_slot);
                let expected_val = expected_slots
                    .get(&(target, expected_slot))
                    .copied()
                    .unwrap_or(U256::ZERO);
                assert_eq!(sp.value, expected_val);
                let verified_slot = verify_mpt_proof(
                    want_st.storage_root,
                    &NibblePath::from_h256(&expected_slot.0),
                    &sp.proof,
                )
                .expect("verify_mpt_proof storage");
                if expected_val != U256::ZERO {
                    let mut rlp = Vec::new();
                    rlp_encode_u256(&expected_val, &mut rlp);
                    assert_eq!(verified_slot.as_deref(), Some(rlp.as_slice()));
                } else {
                    assert!(verified_slot.is_none());
                }
            }
        } else {
            assert!(proof.state.is_none());
            assert!(verified_acct.is_none());
        }
    }
    drop(snap);

    // 7. Commit & checkpoint next deterministic block on top of recovered DB!
    let next_num = rec_num + 1;
    let delta = build_sigkill_v7_block_delta(next_num);
    for (ch, code) in delta.codes {
        let _ = slab.put(ch, &code).unwrap();
    }
    slab.sync_and_save_index().unwrap();
    let rec = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: recovered,
            block_number: next_num,
            block_hash: sigkill_v7_block_hash(next_num),
            accounts: delta.accounts_update,
            storage: delta.storage_update,
            wiped_storages: delta.wiped_storages,
        })
        .expect("post-recovery commit_flat_v2");
    db.checkpoint_through(rec.visible.block.hash)
        .expect("post-recovery checkpoint");
    let (next_expected_root, _, _, _) = expected_sigkill_v7_state(next_num);
    assert_eq!(rec.visible.block.state_root, next_expected_root);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), next_expected_root);
    db.audit_allocator().unwrap();
    db.build_leaf_directory().unwrap();
    db.save_leaf_directory(&lidx_path).unwrap();
    db.save_storage_filter(&sflt_path).unwrap();
    db.shutdown().unwrap();
    drop(db);

    // Verify open-less readonly `.lidx` sidecar check passes against disk!
    let ro_store = PosixFileStore::open_read_only(db_path).expect("open_read_only v7");
    let verified = LeafDirectory::verify_from_store_readonly(&lidx_path, &ro_store)
        .expect("verify_from_store_readonly")
        .expect("freshly saved .lidx must verify cleanly");
    assert_eq!(verified.1, FORMAT_MAJOR_V7);
    assert_eq!(verified.2, next_num);

    next_num
}

#[test]
fn sigkill_crash_recovery_format_v7_lidx_sflt_codeslab() {
    if let Ok(child_db) = std::env::var("ETHREXDB_FORTRESS_SIGKILL_V7_DB") {
        let progress = std::env::var("ETHREXDB_FORTRESS_SIGKILL_PROGRESS")
            .expect("missing ETHREXDB_FORTRESS_SIGKILL_PROGRESS");
        run_sigkill_v7_child(Path::new(&child_db), Path::new(&progress));
        return;
    }

    let dir = tempfile::tempdir_in("/tmp").expect("tempdir in /tmp");
    let db_path = dir.path().join("fortress_v7_sigkill.db");
    let lidx_path = default_lidx_path(&db_path);
    let sflt_path = sflt_path_for(&db_path);
    let code_path = code_path_for(&db_path);

    // Initialize genesis Format v7 DB + block 1 + .lidx + .sflt + CodeSlab.
    {
        let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 512 * 1024)
            .hot_subtree_cache_bytes_strict(2 * 1024 * 1024)
            .async_checkpoint(false);
        let db = Database::create_v7(store, cfg, sigkill_v7_genesis()).unwrap();
        let slab = CodeSlab::open_or_create(&code_path, 64 * 1024).unwrap();
        let d1 = build_sigkill_v7_block_delta(1);
        for (ch, code) in d1.codes {
            let _ = slab.put(ch, &code).unwrap();
        }
        slab.sync_and_save_index().unwrap();
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: sigkill_v7_genesis(),
                block_number: 1,
                block_hash: sigkill_v7_block_hash(1),
                accounts: d1.accounts_update,
                storage: d1.storage_update,
                wiped_storages: d1.wiped_storages,
            })
            .unwrap();
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        db.build_leaf_directory().unwrap();
        db.save_leaf_directory(&lidx_path).unwrap();
        db.build_storage_filter(64 * 1024, 1).unwrap();
        db.save_storage_filter(&sflt_path).unwrap();
        db.shutdown().unwrap();
    }

    let exe = std::env::current_exe().expect("current test binary path");
    let mut prev_block = 1u64;
    let extra_jitter_ms = [15u64, 25, 35, 45, 55, 65];

    for (cycle, &jitter_ms) in extra_jitter_ms.iter().enumerate() {
        let progress_path = dir.path().join(format!("progress_cycle_{cycle}.log"));
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg("sigkill_crash_recovery_format_v7_lidx_sflt_codeslab")
            .arg("--nocapture")
            .env("ETHREXDB_FORTRESS_SIGKILL_V7_DB", &db_path)
            .env("ETHREXDB_FORTRESS_SIGKILL_PROGRESS", &progress_path)
            .spawn()
            .expect("spawn Format v7 SIGKILL child");

        // Wait until the child has genuinely committed & checkpointed past `prev_block`,
        // then let it hammer commits/async checkpoints/compactions for `jitter_ms` before kill -9!
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            let (acked_ckpt, _) = read_child_watermarks(&progress_path);
            if acked_ckpt > prev_block {
                break;
            }
            if let Some(early) = child.try_wait().expect("try_wait child") {
                panic!("SIGKILL child exited prematurely in cycle {cycle}: {early:?}");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(jitter_ms));

        child.kill().expect("SIGKILL child must still be running");
        let status = child.wait().expect("wait SIGKILL child");
        assert!(
            status.code().is_none(),
            "cycle {cycle}: expected signal termination (SIGKILL), got exit status {status:?}"
        );

        let (acked_ckpt, acked_code) = read_child_watermarks(&progress_path);
        assert!(
            acked_ckpt > prev_block,
            "cycle {cycle}: child never acknowledged a checkpoint past {prev_block}!"
        );

        prev_block = verify_sigkill_v7_recovery(&db_path, prev_block, acked_ckpt, acked_code);
    }
}

// ============================================================================
// 2. Adversarial Corrupted / Truncated / Bit-Flipped DataV7 Footer Fail-Closed Suite
// ============================================================================

fn build_valid_v7_footer_page() -> (AlignedPage, PageRef, AccountHash, u64) {
    let mut entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
    let acct = det_acct("corrupt-v7-c", 7);
    let sgen = 5u64;

    // Leading sentinel account so the contract's bucket is strictly interior.
    let pre = AccountHash(H256([0x00u8; 32]));
    entries.push((
        DbKey::flat_account(pre),
        FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 1,
                balance: U256::from_u64(1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        }
        .encode_v6(StorageAnchorLoc::Unknown),
    ));

    // Contract with 6 storage slots at generation `sgen = 5`.
    entries.push((
        DbKey::flat_account(acct),
        FlatAccountRow {
            storage_generation: sgen,
            account: AccountState {
                nonce: 3,
                balance: U256::from_u64(999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        }
        .encode_v6(StorageAnchorLoc::Inline),
    ));
    for j in 0..6u64 {
        let mut h = keccak256(&format!("v7-corrupt-slot-{j}").into_bytes()).0;
        h[0] = ((j as u8 * 2) << 4) | (h[0] & 0x0f);
        entries.push((
            DbKey::flat_storage(acct, SlotHash(H256(h))),
            FlatStorageRow {
                storage_generation: sgen,
                value: U256::from_u64(1_000 + j),
            }
            .encode()
            .unwrap(),
        ));
    }

    // Trailing sentinel account so the contract's bucket is strictly interior.
    let post = AccountHash(H256([0xffu8; 32]));
    entries.push((
        DbKey::flat_account(post),
        FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 2,
                balance: U256::from_u64(2),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        }
        .encode_v6(StorageAnchorLoc::Unknown),
    ));

    entries.sort_by_key(|(k, _)| *k);
    let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let own_ref = PageRef::new(99, 3);
    let page = encode_data_v7_page(own_ref, &slices, LeafBoundaryProof::SINGLE_LEAF_TREE)
        .expect("encode valid DataV7 page");
    let view = KvPageView::decode(&page, Some(own_ref), Some(PageKind::DataV7), None)
        .expect("decode valid DataV7 page");
    assert!(view.has_footer(), "valid DataV7 page must contain a footer");
    assert!(view.footer_record_count() >= 1);
    let empty_pfx = NibblePath::default();
    assert!(
        view.lookup_storage_bucket_auth(acct, empty_pfx, sgen)
            .is_some(),
        "valid DataV7 footer must match exact (acct, EMPTY, sgen)"
    );
    // Stale/future storage_generation MUST NEVER hit!
    assert!(
        view.lookup_storage_bucket_auth(acct, empty_pfx, sgen + 1)
            .is_none(),
        "DataV7 footer MUST reject mismatched storage_generation"
    );
    assert!(
        view.lookup_storage_bucket_auth(acct, empty_pfx, sgen - 1)
            .is_none(),
        "DataV7 footer MUST reject older storage_generation"
    );

    (page, own_ref, acct, sgen)
}

#[test]
fn adversarial_corrupt_data_v7_footer_fail_closed() {
    let (valid_page, own_ref, _acct, _sgen) = build_valid_v7_footer_page();
    let footer_off = u16::from_le_bytes([valid_page.0[18], valid_page.0[19]]) as usize;
    assert!(footer_off < PAGE_SIZE);

    // 1. Raw single-bit flips across magic, header, payload, footer header, footer records, and CRC -> fail closed!
    for &offset in &[
        0usize,
        18,
        20,
        ORDINARY_HEADER_LEN + 2,
        footer_off,
        footer_off + 2,
        footer_off + 4,
        PAGE_SIZE - 1,
    ] {
        let mut p = valid_page.clone();
        p.0[offset] ^= 0x01;
        let err = KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None).unwrap_err();
        if offset == 0 {
            assert!(
                matches!(err, PageError::InvalidMagic),
                "raw bit-flip in magic byte must fail with InvalidMagic, got {err:?}"
            );
        } else {
            assert!(
                matches!(err, PageError::CrcMismatch { .. }),
                "raw bit-flip at offset {offset} must fail CRC32C, got {err:?}"
            );
        }
    }

    // 2. Recomputed CRC + unknown footer_flags -> UnsupportedFooterFlags!
    for bad_flags in [0x0001u16, 0x0080, 0x8000, 0xffff] {
        let mut p = valid_page.clone();
        p.0[20..22].copy_from_slice(&bad_flags.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        let err = KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None).unwrap_err();
        assert!(
            matches!(err, PageError::UnsupportedFooterFlags(f) if f == bad_flags),
            "bad footer_flags {bad_flags:#x} must fail closed, got {err:?}"
        );
    }

    // 3. Recomputed CRC + invalid footer_off bounds -> InvalidFooter or InvalidDirectoryBounds!
    for bad_off in [
        0u16,
        (ORDINARY_HEADER_LEN - 1) as u16,
        (ORDINARY_HEADER_LEN + 1) as u16, // overlaps slot directory / payload
        (PAGE_SIZE - 3) as u16,           // < 4-byte footer header
        (PAGE_SIZE + 1) as u16,           // > PAGE_SIZE
    ] {
        let mut p = valid_page.clone();
        p.0[18..20].copy_from_slice(&bad_off.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        let err = KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None).unwrap_err();
        assert!(
            matches!(
                err,
                PageError::InvalidFooter(_)
                    | PageError::InvalidDirectoryBounds { .. }
                    | PageError::InvalidCellLayout { .. }
            ),
            "bad footer_off {bad_off} must fail closed, got {err:?}"
        );
    }

    // 4. Recomputed CRC + non-zero reserved footer header bytes -> NonZeroPadding!
    {
        let mut p = valid_page.clone();
        p.0[footer_off + 2] = 0x01;
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None),
            Err(PageError::NonZeroPadding)
        ));
    }

    // 5. Recomputed CRC + record_count == 0 or record_count inflated -> InvalidFooter!
    for bad_cnt in [0u16, 255u16] {
        let mut p = valid_page.clone();
        p.0[footer_off..footer_off + 2].copy_from_slice(&bad_cnt.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 6. Recomputed CRC + non-zero reserved record header byte -> NonZeroPadding!
    {
        let mut p = valid_page.clone();
        p.0[footer_off + 5] = 0xff;
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None),
            Err(PageError::NonZeroPadding)
        ));
    }

    // 7. Recomputed CRC + slot range inverted (first_slot >= end_slot) & out-of-bounds end_slot -> InvalidFooter!
    {
        let mut p = valid_page.clone();
        let rec_off = footer_off + 4;
        // Set first_slot = 5, end_slot = 5 (empty range).
        p.0[rec_off + 2..rec_off + 4].copy_from_slice(&5u16.to_le_bytes());
        p.0[rec_off + 4..rec_off + 6].copy_from_slice(&5u16.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None),
            Err(PageError::InvalidFooter(_))
        ));

        let mut p2 = valid_page.clone();
        // Set end_slot = 999 (> entry_count).
        p2.0[rec_off + 4..rec_off + 6].copy_from_slice(&999u16.to_le_bytes());
        recompute_ordinary_crc(&mut p2);
        assert!(matches!(
            KvPageView::decode(&p2, Some(own_ref), Some(PageKind::DataV7), None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 8. Recomputed CRC + empty non_empty_mask == 0 -> InvalidFooter!
    {
        let mut p = valid_page.clone();
        let rec_off = footer_off + 4;
        p.0[rec_off + 6..rec_off + 8].copy_from_slice(&0u16.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 9. Recomputed CRC + truncated footer (shift footer_off forward by 1 byte) -> fail closed!
    {
        let mut p = valid_page.clone();
        let shifted = (footer_off + 1) as u16;
        p.0[18..20].copy_from_slice(&shifted.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        let err = KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV7), None).unwrap_err();
        assert!(
            matches!(
                err,
                PageError::InvalidFooter(_)
                    | PageError::NonZeroPadding
                    | PageError::InvalidCellLayout { .. }
            ),
            "truncated shifted footer must fail closed, got {err:?}"
        );
    }

    // 10. Live on-disk Format v7 database test:
    //     (a) Raw bit-flip in an on-disk DataV7 leaf page footer -> scrub_all_pages & verify_inline_merkle_v2 FAIL CLOSED!
    //     (b) Recomputed-CRC forged BucketAuthRecord hash inside an on-disk DataV7 footer -> scrub_all_pages FAILS CLOSED!
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("adversarial_v7_footer_disk.db");
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"adv-v7-disk-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let expected_root;
    {
        let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Database::create_v7(store, Config::default().async_checkpoint(false), genesis)
            .unwrap();
        let mut accounts = Vec::new();
        let mut storage = Vec::new();
        for i in 0..8u64 {
            let c = det_acct("disk-v7-c", i);
            accounts.push((
                c,
                Some(AccountState {
                    nonce: i + 1,
                    balance: U256::from_u64(10_000 + i),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
            let mut cs = Vec::new();
            for j in 0..7u64 {
                cs.push((det_slot(i, j), Some(U256::from_u64(500 + i * 16 + j))));
            }
            storage.push((c, cs));
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: genesis,
                block_number: 1,
                block_hash: keccak256(b"adv-v7-disk-blk1"),
                accounts,
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        expected_root = rec.visible.block.state_root;
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        assert_eq!(db.scrub_all_pages().unwrap().state_root, expected_root);
        db.shutdown().unwrap();
    }

    // Locate a GUARANTEED LIVE DataV7 leaf page belonging to the winning `physical_root`
    // (by resolving our contract via `LeafDirectory::build_from_store_readonly`, NOT physical scan!).
    let file_bytes = std::fs::read(&db_path).unwrap();
    let (live_dir, _, _) = {
        let ro = PosixFileStore::open_read_only(&db_path).unwrap();
        LeafDirectory::build_from_store_readonly(&ro).unwrap()
    };
    let mut target_pid: Option<(usize, usize, u64)> = None;
    for i in 0..8u64 {
        let c = det_acct("disk-v7-c", i);
        let s0 = det_slot(i, 0);
        if let Some(pref) = live_dir.lookup_storage(&c.0.0, &s0.0.0) {
            let pid = pref.id as usize;
            let mut ap = AlignedPage::zeroed();
            ap.0.copy_from_slice(&file_bytes[pid * PAGE_SIZE..(pid + 1) * PAGE_SIZE]);
            if let Ok(view) = KvPageView::decode(&ap, Some(pref), Some(PageKind::DataV7), None)
                && view.has_footer()
            {
                target_pid = Some((pid, view.header.footer_off as usize, i));
                break;
            }
        }
    }
    let (v7_pid, v7_footer_off, v7_contract_idx) =
        target_pid.expect("winning physical_root must contain a live DataV7 leaf with embedded footer");

    // (a) Raw bit-flip inside the live on-disk footer (CRC mismatch) -> MUST fail closed on scrub,
    //     verify_inline_merkle_v2, AND ordinary `commit_flat_v2` touching that contract!
    let corrupt_crc_path = dir.path().join("corrupt_crc_v7.db");
    {
        let mut bytes = file_bytes.clone();
        bytes[v7_pid * PAGE_SIZE + v7_footer_off + 8] ^= 0x80;
        std::fs::write(&corrupt_crc_path, &bytes).unwrap();
    }
    {
        let store = Arc::new(PosixFileStore::open(&corrupt_crc_path).unwrap());
        let db = Database::open(store, Config::default().async_checkpoint(false)).unwrap();
        assert!(
            db.scrub_all_pages().is_err(),
            "raw bit-flip in live on-disk DataV7 footer MUST fail scrub_all_pages!"
        );
        assert!(
            db.verify_inline_merkle_v2().is_err(),
            "raw bit-flip in live on-disk DataV7 footer MUST fail verify_inline_merkle_v2!"
        );
        let head = db.durable_head().block;
        let c = det_acct("disk-v7-c", v7_contract_idx);
        let commit_res = db.commit_flat_v2(FlatBlockUpdate {
            parent: head,
            block_number: 2,
            block_hash: keccak256(b"adv-v7-disk-blk2-corrupt"),
            accounts: Vec::new(),
            storage: vec![(c, vec![(det_slot(v7_contract_idx, 0), Some(U256::from_u64(9999)))])],
            wiped_storages: Vec::new(),
        });
        assert!(
            commit_res.is_err(),
            "ordinary commit_flat_v2 touching CRC-corrupted DataV7 leaf MUST fail closed!"
        );
        db.shutdown().unwrap();
    }

    // (b) Forged hash inside BucketAuthRecord WITH valid recomputed CRC -> scrub_all_pages MUST catch it!
    let forged_footer_path = dir.path().join("forged_footer_v7.db");
    {
        let mut bytes = file_bytes;
        let mut ap = AlignedPage::zeroed();
        ap.0.copy_from_slice(&bytes[v7_pid * PAGE_SIZE..(v7_pid + 1) * PAGE_SIZE]);
        // Flip the very last byte of the embedded footer (guaranteed inside a BucketAuthRecord child_ref hash/RLP!).
        ap.0[PAGE_SIZE - 1] ^= 0x55;
        recompute_ordinary_crc(&mut ap);
        bytes[v7_pid * PAGE_SIZE..(v7_pid + 1) * PAGE_SIZE].copy_from_slice(&ap.0);
        std::fs::write(&forged_footer_path, &bytes).unwrap();
    }
    {
        let store = Arc::new(PosixFileStore::open(&forged_footer_path).unwrap());
        let db = Database::open(store, Config::default().async_checkpoint(false)).unwrap();
        assert!(
            db.scrub_all_pages().is_err(),
            "forged DataV7 BucketAuthRecord hash (even with valid CRC!) MUST fail scrub_all_pages!"
        );
        let merkle_err = db
            .verify_inline_merkle_v2()
            .expect_err("forged DataV7 BucketAuthRecord hash MUST also fail verify_inline_merkle_v2!");
        assert!(
            merkle_err.to_string().contains("BucketAuthRecord hash mismatch"),
            "unexpected error for forged DataV7 footer: {merkle_err}"
        );
        db.shutdown().unwrap();
    }
}

// ============================================================================
// 3. Adversarial Corrupted / Truncated / OOM-Bomb / Stale `.lidx` Sidecar Suite
// ============================================================================

fn recompute_lidx_crc(buf: &mut [u8]) {
    let body_len = buf.len() - 4;
    let crc = crc32c::crc32c(&buf[..body_len]);
    buf[body_len..].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn adversarial_corrupt_lidx_sidecar_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("adversarial_lidx.db");
    let lidx_path = default_lidx_path(&db_path);
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"adv-lidx-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    let identity: LeafDirIdentity;
    {
        let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Database::create_v7(store, Config::default().async_checkpoint(false), genesis)
            .unwrap();
        let mut accounts = Vec::new();
        let mut storage = Vec::new();
        for i in 0..40u64 {
            let c = det_acct("lidx-c", i);
            accounts.push((
                c,
                Some(AccountState {
                    nonce: i + 1,
                    balance: U256::from_u64(1_000 + i),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
            let mut cs = Vec::new();
            for j in 0..8u64 {
                cs.push((det_slot(i, j), Some(U256::from_u64(10 + i * 32 + j))));
            }
            storage.push((c, cs));
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: genesis,
                block_number: 1,
                block_hash: keccak256(b"adv-lidx-blk1"),
                accounts,
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        let stats = db.build_leaf_directory().unwrap();
        assert!(stats.leaf_count >= 2, "expected multiple leaves in .lidx");
        assert!(db.save_leaf_directory(&lidx_path).unwrap());
        db.shutdown().unwrap();
    }

    // Read winning RootPage identity from disk.
    {
        let ro = PosixFileStore::open_read_only(&db_path).unwrap();
        let mut p0 = AlignedPage::zeroed();
        let mut p1 = AlignedPage::zeroed();
        let mut f = File::open(&db_path).unwrap();
        f.read_exact(&mut p0.0).unwrap();
        f.read_exact(&mut p1.0).unwrap();
        let r0 = RootPage::decode_with_major(&p0, 0).ok().map(|(r, _)| r);
        let r1 = RootPage::decode_with_major(&p1, 1).ok().map(|(r, _)| r);
        let winner = match (r0, r1) {
            (Some(a), Some(b)) => {
                if a.generation >= b.generation {
                    a
                } else {
                    b
                }
            }
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => panic!("no valid root"),
        };
        identity = LeafDirIdentity::from_root_page(&winner);
        assert!(
            LeafDirectory::verify_from_store_readonly(&lidx_path, &ro)
                .unwrap()
                .is_some()
        );
    }

    let valid_bytes = std::fs::read(&lidx_path).unwrap();
    assert!(valid_bytes.len() > 256);
    let tmp = dir.path().join("mutated.lidx");

    // 1. Missing file -> Ok(None)
    assert!(
        LeafDirectory::load_from_path(&dir.path().join("does_not_exist.lidx"), identity)
            .unwrap()
            .is_none()
    );

    // 2. Truncations (0 bytes, 10 bytes, header-1, body mid-point, trailer-1) & trailing garbage byte -> Ok(None)!
    for trunc_len in [
        0usize,
        10,
        159,
        195,
        valid_bytes.len() / 2,
        valid_bytes.len() - 1,
    ] {
        std::fs::write(&tmp, &valid_bytes[..trunc_len]).unwrap();
        assert!(
            LeafDirectory::load_from_path(&tmp, identity)
                .unwrap()
                .is_none(),
            "truncated .lidx ({trunc_len} B) must fail closed!"
        );
    }
    {
        let mut extended = valid_bytes.clone();
        extended.push(0x00);
        std::fs::write(&tmp, &extended).unwrap();
        assert!(
            LeafDirectory::load_from_path(&tmp, identity)
                .unwrap()
                .is_none(),
            "trailing garbage byte in .lidx must fail closed!"
        );
    }

    // 3. Single-bit flips across header, fanout mask, bucket offsets, entries, and CRC trailer -> Ok(None)!
    for &pos in &[
        0usize,
        8,
        12,
        24,
        40,
        100,
        160,
        192,
        valid_bytes.len() / 2,
        valid_bytes.len() - 8,
        valid_bytes.len() - 1,
    ] {
        let mut flipped = valid_bytes.clone();
        flipped[pos] ^= 0x01;
        std::fs::write(&tmp, &flipped).unwrap();
        assert!(
            LeafDirectory::load_from_path(&tmp, identity)
                .unwrap()
                .is_none(),
            "bit-flip at byte {pos} in .lidx must fail closed!"
        );
    }

    // 4. Recomputed-CRC bad magic, bad version, unknown flags -> Ok(None)!
    for (label, mutate) in [
        ("bad_magic", Box::new(|b: &mut Vec<u8>| b[7] = b'9') as Box<dyn Fn(&mut Vec<u8>)>),
        ("bad_version", Box::new(|b: &mut Vec<u8>| b[8..12].copy_from_slice(&2u32.to_le_bytes()))),
        ("bad_flags", Box::new(|b: &mut Vec<u8>| b[12..16].copy_from_slice(&0xffffu32.to_le_bytes()))),
    ] {
        let mut b = valid_bytes.clone();
        mutate(&mut b);
        recompute_lidx_crc(&mut b);
        std::fs::write(&tmp, &b).unwrap();
        assert!(
            LeafDirectory::load_from_path(&tmp, identity)
                .unwrap()
                .is_none(),
            ".lidx {label} must fail closed!"
        );
    }

    // 5. Valid CRC, but EVERY SINGLE LeafDirIdentity field mutated individually -> Ok(None)!
    let mut bad_identities = Vec::new();
    {
        let mut id = identity;
        id.db_uuid[0] ^= 0xff;
        bad_identities.push(("db_uuid", id));
    }
    {
        let mut id = identity;
        id.state_root.0[0] ^= 0x01;
        bad_identities.push(("state_root", id));
    }
    {
        let mut id = identity;
        id.block_hash.0[31] ^= 0x01;
        bad_identities.push(("block_hash", id));
    }
    {
        let mut id = identity;
        id.snapshot_gen += 1;
        bad_identities.push(("snapshot_gen", id));
    }
    {
        let mut id = identity;
        id.physical_root.id += 1;
        bad_identities.push(("physical_root.id", id));
    }
    {
        let mut id = identity;
        id.physical_root.birth_generation += 1;
        bad_identities.push(("physical_root.birth_generation", id));
    }
    {
        let mut id = identity;
        id.next_id += 1;
        bad_identities.push(("next_id", id));
    }
    for (field, bad_id) in bad_identities {
        assert!(
            LeafDirectory::load_from_path(&lidx_path, bad_id)
                .unwrap()
                .is_none(),
            "mismatched LeafDirIdentity.{field} MUST fail closed!"
        );
    }

    // 6. Isolated OOM-bomb / count-bound header checks (each header count field mutated
    //    individually with valid CRC -> rejected instantaneously with ZERO OOM!).
    for (label, off, is_u64) in [
        ("base_entries_len", 72usize, false),
        ("multi_owners_len", 76, false),
        ("multi_slot_entries_len", 80, false),
        ("overrides_len", 84, false),
        ("total_leaf_count", 88, true),
    ] {
        let mut bomb = valid_bytes.clone();
        if is_u64 {
            bomb[off..off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        } else {
            bomb[off..off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        recompute_lidx_crc(&mut bomb);
        std::fs::write(&tmp, &bomb).unwrap();
        assert!(
            LeafDirectory::load_from_path(&tmp, identity)
                .unwrap()
                .is_none(),
            "isolated OOM-bomb .lidx header ({label}) must fail closed!"
        );
    }

    // 7. Adversarially misdirected `.lidx` (valid CRC & identity, but every `base_entries[k].page_id`
    //    overwritten to point to page 2 — a wrong/branch page!) -> LiveLeafInteriorTheorem MUST catch
    //    every misdirection, fall back to the authoritative CoW B+ tree, and return 100% exact data!
    {
        let mut misdirected = valid_bytes.clone();
        let base_entries_len =
            u32::from_le_bytes(misdirected[72..76].try_into().unwrap()) as usize;
        assert!(base_entries_len >= 2);
        let base_entries_off = 160 + 32 + 65_537 * 4;
        for idx in 0..base_entries_len {
            let pid_off = base_entries_off + idx * 8 + 4;
            misdirected[pid_off..pid_off + 4].copy_from_slice(&2u32.to_le_bytes());
        }
        recompute_lidx_crc(&mut misdirected);
        let misdirected_path = dir.path().join("misdirected.lidx");
        std::fs::write(&misdirected_path, &misdirected).unwrap();

        let store = Arc::new(PosixFileStore::open(&db_path).unwrap());
        let cfg = Config::default()
            .row_cache_bytes(0)
            .async_checkpoint(false);
        let db = Database::open(store, cfg).unwrap();
        let loaded = db.load_leaf_directory(&misdirected_path).unwrap();
        assert!(
            loaded.is_some(),
            "structurally valid misdirected .lidx should load so we can test runtime LiveLeafInteriorTheorem fallback"
        );
        let snap = db.begin_read(At::Head).unwrap();
        for i in 0..40u64 {
            let c = det_acct("lidx-c", i);
            let st = snap.account(c).unwrap().expect("account must still resolve exactly");
            assert_eq!(st.nonce, i + 1);
            assert_eq!(st.balance, U256::from_u64(1_000 + i));
            for j in 0..8u64 {
                let s = det_slot(i, j);
                assert_eq!(
                    snap.get_storage_direct(c, s).unwrap(),
                    Some(U256::from_u64(10 + i * 32 + j).0),
                    "LiveLeafInteriorTheorem failed to fall back on misdirected .lidx ({i},{j})!"
                );
            }
        }
        let ls = db.leaf_directory_stats().unwrap();
        assert!(
            ls.fallbacks > 0,
            "expected LiveLeafInteriorTheorem fallbacks on misdirected .lidx, got {ls:?}"
        );
        drop(snap);
        db.shutdown().unwrap();
    }

    // 8. Advance DB by 1 checkpoint, reopen, and verify the old block-1 `.lidx` sidecar fails closed!
    {
        let store = Arc::new(PosixFileStore::open(&db_path).unwrap());
        let db = Database::open(store, Config::default().async_checkpoint(false)).unwrap();
        let head = db.durable_head().block;
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head,
                block_number: 2,
                block_hash: keccak256(b"adv-lidx-blk2"),
                accounts: vec![(
                    det_acct("lidx-c", 0),
                    Some(AccountState {
                        nonce: 777,
                        balance: U256::from_u64(999_999),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        // Stale block-1 `.lidx` MUST NOT attach to block-2 DB!
        assert!(
            db.load_leaf_directory(&lidx_path).unwrap().is_none(),
            "stale pre-checkpoint .lidx sidecar must fail closed!"
        );
        db.shutdown().unwrap();
    }
}

// ============================================================================
// 4. Concurrent Multi-Reader MVCC Snapshot Isolation Stress across
//    Format v7 + `.lidx` + HotStorageBucketCache + HotStateBucketCache
// ============================================================================

#[derive(Clone)]
struct ExpectedBlockSnapshot {
    block: BlockId,
    accounts: BTreeMap<AccountHash, AccountState>,
    storage: BTreeMap<(AccountHash, SlotHash), U256>,
}

fn det_prefixed_acct(prefix_tag: &str, idx: u64, nibs: &[u8]) -> AccountHash {
    let mut h = keccak256(&format!("{prefix_tag}-acct-{idx}").into_bytes()).0;
    for (i, &nib) in nibs.iter().enumerate() {
        if (i & 1) == 0 {
            h[i >> 1] = (h[i >> 1] & 0x0f) | ((nib & 0x0f) << 4);
        } else {
            h[i >> 1] = (h[i >> 1] & 0xf0) | (nib & 0x0f);
        }
    }
    AccountHash(H256(h))
}

fn det_prefixed_slot(acct_idx: u64, slot_idx: u64, first_nib: u8) -> SlotHash {
    let mut h = det_slot(acct_idx, slot_idx).0.0;
    h[0] = ((first_nib & 0x0f) << 4) | (h[0] & 0x0f);
    SlotHash(H256(h))
}

#[test]
fn concurrent_mvcc_v7_lidx_hot_bucket_cache_isolation_stress() {
    const NUM_CONTRACTS: u64 = 10;
    const NUM_EOAS: u64 = 11; // 8 EOAs in 0x2a5 (DataV7 state footer) + 3 EOAs in 0x7c1 (HotStateBucketCache)!
    const SLOTS_PER_CONTRACT: u64 = 8;
    const SMALL_BUCKET_SLOTS: u64 = 3; // 2..=3 slots => below DataV7 footer min (4), exercises HotStorageBucketCache!
    const BIG_CONTRACT_SLOTS: u64 = 28; // > storage_split_threshold => exercises D=1 DataV7 storage footers!
    const WRITER_ROUNDS: u64 = 48;
    const NUM_READERS: usize = 4;

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("mvcc_v7_stress.db");
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"mvcc-v7-stress-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config::with_two_tier_cache(4 * 1024 * 1024, 512 * 1024)
        .disable_storage_row_cache()
        .hot_subtree_cache_bytes_strict(4 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(2)
        .max_pending_sealed(8);
    let db = Arc::new(Database::create_v7(store, cfg, genesis).unwrap());

    let contracts: Vec<AccountHash> = (0..NUM_CONTRACTS)
        .map(|i| det_acct("mvcc-v7-c", i))
        .collect();
    // Cluster EOAs into two D=3 state buckets (0x2a5 and 0x7c1, 8 accounts each) so
    // HotStateBucketCache AND DataV7 state footers are heavily exercised!
    let eoas: Vec<AccountHash> = (0..NUM_EOAS)
        .map(|i| {
            let pfx: &[u8] = if i < 8 { &[0x2, 0xa, 0x5] } else { &[0x7, 0xc, 0x1] };
            det_prefixed_acct("mvcc-v7-e", i, pfx)
        })
        .collect();
    // Build slot list for contracts[0] (big split contract with 28 slots across nibbles 0..3).
    let big_slots: Vec<SlotHash> = (0..BIG_CONTRACT_SLOTS)
        .map(|j| det_prefixed_slot(0, 100 + j, (j % 4) as u8))
        .collect();

    // Seed block 1 + checkpoint + attach `.lidx` + `.sflt` so all caches & sidecars are active!
    let mut cur_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut cur_slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();
    let mut head_block: BlockId;
    {
        let mut accounts = Vec::new();
        let mut storage = Vec::new();
        for (i, &c) in contracts.iter().enumerate() {
            let st = AccountState {
                nonce: 1 + i as u64,
                balance: U256::from_u64(10_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accounts.push((c, Some(st)));
            cur_accts.insert(c, st);
            let mut cs = Vec::new();
            // contracts[1] holds 3 slots (2..=3) so HotStorageBucketCache inserts & hits directly,
            // while contracts[0] (28+8 slots) & contracts[2..] (8 slots) exercise DataV7 footers!
            let n_slots = if i == 1 {
                SMALL_BUCKET_SLOTS
            } else {
                SLOTS_PER_CONTRACT
            };
            for j in 0..n_slots {
                let s = det_slot(i as u64, j);
                let v = U256::from_u64(1_000 + (i as u64) * 32 + j);
                cs.push((s, Some(v)));
                cur_slots.insert((c, s), v);
            }
            if i == 0 {
                for (j, &s) in big_slots.iter().enumerate() {
                    let v = U256::from_u64(50_000 + j as u64);
                    cs.push((s, Some(v)));
                    cur_slots.insert((c, s), v);
                }
            }
            storage.push((c, cs));
        }
        for (i, &e) in eoas.iter().enumerate() {
            let st = AccountState {
                nonce: 1,
                balance: U256::from_u64(5_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accounts.push((e, Some(st)));
            cur_accts.insert(e, st);
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: genesis,
                block_number: 1,
                block_hash: keccak256(b"mvcc-v7-blk-1"),
                accounts,
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        head_block = rec.visible.block;
        db.checkpoint_through(head_block.hash).unwrap();
        db.build_leaf_directory().unwrap();
        db.build_storage_filter(64 * 1024, 1).unwrap();
    }

    let (init_root, init_sroots) = compute_yellow_paper_state_root(&cur_accts, &cur_slots);
    assert_eq!(head_block.state_root, init_root);
    for (a, st) in &mut cur_accts {
        st.storage_root = *init_sroots.get(a).unwrap_or(&EMPTY_TRIE_HASH);
    }

    // Shared immutable ground-truth history indexed by block_hash so readers can verify any
    // pinned snapshot (`At::Head` or historical `At::Block`) even after rollbacks/checkpoints!
    let history: Arc<RwLock<HashMap<H256, ExpectedBlockSnapshot>>> = Arc::new(RwLock::new({
        let mut m = HashMap::new();
        m.insert(
            head_block.hash,
            ExpectedBlockSnapshot {
                block: head_block,
                accounts: cur_accts.clone(),
                storage: cur_slots.clone(),
            },
        );
        m
    }));
    let recent_hashes: Arc<RwLock<Vec<H256>>> = Arc::new(RwLock::new(vec![head_block.hash]));
    let done = Arc::new(AtomicBool::new(false));
    let reader_ops = Arc::new(AtomicU64::new(0));
    let reader_proofs = Arc::new(AtomicU64::new(0));
    let historical_hits = Arc::new(AtomicU64::new(0));
    let start_barrier = Arc::new(Barrier::new(NUM_READERS + 1));

    // Spawn 4 concurrent MVCC reader threads pinning snapshots across writes, wipes, rollbacks,
    // checkpoints, and compactions!
    let mut readers = Vec::with_capacity(NUM_READERS);
    for tid in 0..NUM_READERS {
        let db_r = Arc::clone(&db);
        let hist_r = Arc::clone(&history);
        let recent_r = Arc::clone(&recent_hashes);
        let done_r = Arc::clone(&done);
        let ops_r = Arc::clone(&reader_ops);
        let proofs_r = Arc::clone(&reader_proofs);
        let hist_hits_r = Arc::clone(&historical_hits);
        let barrier_r = Arc::clone(&start_barrier);
        let contracts_r = contracts.clone();
        let eoas_r = eoas.clone();
        let big_slots_r = big_slots.clone();

        readers.push(std::thread::spawn(move || {
            barrier_r.wait();
            let mut iter = 0u64;
            while !done_r.load(Ordering::Acquire) || iter < 8 {
                iter += 1;
                // Alternate between pinning `At::Head` and a recent historical block!
                let snap = if iter.is_multiple_of(3) {
                    let target_hash = {
                        let rec = recent_r.read().unwrap();
                        let idx = ((iter as usize) + tid) % rec.len();
                        rec[idx]
                    };
                    match db_r.begin_read(At::BlockHash(target_hash)) {
                        Ok(s) => {
                            assert_eq!(
                                s.block().hash,
                                target_hash,
                                "At::BlockHash returned wrong block hash!"
                            );
                            hist_hits_r.fetch_add(1, Ordering::Relaxed);
                            s
                        }
                        Err(_) => db_r.begin_read(At::Head).unwrap(),
                    }
                } else {
                    db_r.begin_read(At::Head).unwrap()
                };

                let snap_block = snap.block();
                // Writer inserts into `history` strictly BEFORE `commit_flat_v2`, so an absent
                // oracle entry indicates a real protocol bug (fail immediately, never spin!).
                let expected = hist_r
                    .read()
                    .unwrap()
                    .get(&snap_block.hash)
                    .cloned()
                    .unwrap_or_else(|| {
                        panic!(
                            "missing oracle entry for published block #{} ({:?})",
                            snap_block.number, snap_block.hash
                        )
                    });
                assert_eq!(snap_block.state_root, expected.block.state_root);

                // Hold the MVCC snapshot pin across a brief yield so the writer actively commits,
                // wipes, rolls back, checkpoints, and compacts WHILE this snapshot is pinned!
                if iter.is_multiple_of(4) {
                    std::thread::sleep(Duration::from_millis(2));
                }

                // Verify ALL accounts and storage slots (exercises `.lidx`, `.sflt`, `HotRowCache`,
                // `HotStorageBucketCache`, `HotStateBucketCache`, and `PrevEpochDirtyBuckets`!).
                for &e in &eoas_r {
                    assert_eq!(
                        snap.account(e).unwrap(),
                        expected.accounts.get(&e).copied(),
                        "MVCC EOA isolation breach on tid={tid} blk={}",
                        snap_block.number
                    );
                }
                for (i, &c) in contracts_r.iter().enumerate() {
                    assert_eq!(
                        snap.account(c).unwrap(),
                        expected.accounts.get(&c).copied(),
                        "MVCC contract isolation breach on tid={tid} blk={}",
                        snap_block.number
                    );
                    for j in 0..SLOTS_PER_CONTRACT {
                        let s = det_slot(i as u64, j);
                        let want = expected.storage.get(&(c, s)).copied();
                        assert_eq!(
                            snap.get_storage_direct(c, s).unwrap(),
                            want.map(|u| u.0),
                            "MVCC direct storage isolation breach on tid={tid} blk={} c={i} s={j}",
                            snap_block.number
                        );
                    }
                    if i == 0 {
                        for &bs in &big_slots_r {
                            let want = expected.storage.get(&(c, bs)).copied();
                            assert_eq!(
                                snap.get_storage_direct(c, bs).unwrap(),
                                want.map(|u| u.0),
                                "MVCC big_slot isolation breach on tid={tid} blk={}",
                                snap_block.number
                            );
                        }
                    }
                }

                // Verify cryptographic `eth_getProof` concurrently on the pinned snapshot!
                if iter % 5 == (tid as u64 % 5) {
                    let c_idx = ((iter as usize) + tid) % contracts_r.len();
                    let target_c = contracts_r[c_idx];
                    let probe_slots = [
                        det_slot(c_idx as u64, 0),
                        det_slot(c_idx as u64, SLOTS_PER_CONTRACT - 1),
                    ];
                    let proof = snap.get_proof_v6(target_c, &probe_slots).unwrap();
                    assert_eq!(proof.account, target_c);
                    assert_eq!(proof.storage_proofs.len(), probe_slots.len());
                    let verified_a = verify_mpt_proof(
                        expected.block.state_root,
                        &NibblePath::from_account(target_c),
                        &proof.account_proof,
                    )
                    .expect("concurrent verify_mpt_proof account");
                    if let Some(want_st) = expected.accounts.get(&target_c) {
                        assert_eq!(proof.state, Some(*want_st));
                        assert_eq!(verified_a.as_deref(), Some(want_st.encode_rlp().as_slice()));
                        for (sp, &expected_slot) in proof.storage_proofs.iter().zip(&probe_slots) {
                            assert_eq!(sp.slot, expected_slot);
                            let expected_val = expected
                                .storage
                                .get(&(target_c, expected_slot))
                                .copied()
                                .unwrap_or(U256::ZERO);
                            assert_eq!(sp.value, expected_val);
                            let verified_s = verify_mpt_proof(
                                want_st.storage_root,
                                &NibblePath::from_h256(&expected_slot.0),
                                &sp.proof,
                            )
                            .expect("concurrent verify_mpt_proof storage");
                            if expected_val != U256::ZERO {
                                let mut rlp = Vec::new();
                                rlp_encode_u256(&expected_val, &mut rlp);
                                assert_eq!(verified_s.as_deref(), Some(rlp.as_slice()));
                            } else {
                                assert!(verified_s.is_none());
                            }
                        }
                    } else {
                        assert!(proof.state.is_none());
                        assert!(verified_a.is_none());
                    }
                    proofs_r.fetch_add(1, Ordering::Relaxed);
                }

                ops_r.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    // Writer loop: commits, wipes + recreates (including wiping hot-cached `contracts[1]` once
    // HotStorageBucketCache hits are witnessed!), reorg rollbacks, checkpoints, and compactions!
    start_barrier.wait();
    let mut chain_stack: Vec<ExpectedBlockSnapshot> = vec![ExpectedBlockSnapshot {
        block: head_block,
        accounts: cur_accts.clone(),
        storage: cur_slots.clone(),
    }];
    let mut seq = 1u64;
    let mut hot_contract_wiped = false;

    let mut total_lidx_activity = 0u64;
    for round in 1..=WRITER_ROUNDS {
        // Every 9th round: test reorg rollback (if we have uncheckpointed depth >= 1)!
        if round.is_multiple_of(9) && chain_stack.len() >= 2 {
            let durable_num = db.durable_head().block.number;
            if head_block.number > durable_num {
                let rolled = db.rollback(1).expect("concurrent rollback");
                chain_stack.pop();
                let top = chain_stack.last().unwrap();
                assert_eq!(rolled.hash, top.block.hash);
                assert_eq!(rolled.state_root, top.block.state_root);
                head_block = top.block;
                cur_accts = top.accounts.clone();
                cur_slots = top.storage.clone();
                continue;
            }
        }

        seq += 1;
        let next_num = head_block.number + 1;
        let bhash = keccak256(&format!("mvcc-v7-round-{round}-seq-{seq}").into_bytes());
        let is_wipe = round.is_multiple_of(4);
        let target_c_idx = (2 + (round % (NUM_CONTRACTS - 2))) as usize; // wipe contracts[2..], keep [0] (DataV7) & [1] (HotStorageBucketCache) hot!
        let target_c = contracts[target_c_idx];
        let other_c_idx = (2 + ((round + 1) % (NUM_CONTRACTS - 2))) as usize;
        let other_c = contracts[other_c_idx];
        let target_e = eoas[(round % NUM_EOAS) as usize];

        let mut accounts_delta = Vec::new();
        let mut storage_delta = Vec::new();
        let mut wiped = Vec::new();

        // Always touch one slot in `contracts[0]` (DataV7 footer path) AND `contracts[1]`
        // (3-slot bucket -> HotStorageBucketCache insert/hit/invalidation path)!
        // At round 24 (after `HotStorageBucketCache` hits are witnessed on `contracts[1]`),
        // explicitly SELFDESTRUCT+recreate `contracts[1]` to stress hot-cache wipe invalidation!
        {
            let bs = big_slots[(round as usize) % big_slots.len()];
            let bv = U256::from_u64(900_000 + seq * 13 + round);
            storage_delta.push((contracts[0], vec![(bs, Some(bv))]));
            cur_slots.insert((contracts[0], bs), bv);

            if round == 24 && db.hot_subtree_cache_stats().hits > 0 {
                wiped.push(contracts[1]);
                cur_slots.retain(|&(a, _), _| a != contracts[1]);
                let mut recreated_c1 = Vec::new();
                for j in 0..SMALL_BUCKET_SLOTS {
                    let s = det_slot(1, j);
                    let v = U256::from_u64(800_000 + seq * 19 + j);
                    recreated_c1.push((s, Some(v)));
                    cur_slots.insert((contracts[1], s), v);
                }
                storage_delta.push((contracts[1], recreated_c1));
                let mut st1 = cur_accts[&contracts[1]];
                st1.nonce += 1;
                accounts_delta.push((contracts[1], Some(st1)));
                cur_accts.insert(contracts[1], st1);
                hot_contract_wiped = true;
            } else {
                let sm_slot = det_slot(1, round % SMALL_BUCKET_SLOTS);
                let sm_val = U256::from_u64(700_000 + seq * 17 + round);
                storage_delta.push((contracts[1], vec![(sm_slot, Some(sm_val))]));
                cur_slots.insert((contracts[1], sm_slot), sm_val);
            }
        }

        if is_wipe {
            wiped.push(target_c);
            cur_slots.retain(|&(a, _), _| a != target_c);
            let new_st = AccountState {
                nonce: seq * 10 + 1,
                balance: U256::from_u64(seq * 777 + 5),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accounts_delta.push((target_c, Some(new_st)));
            cur_accts.insert(target_c, new_st);
            let mut recreated = Vec::new();
            for j in 0..5u64 {
                let s = det_slot(target_c_idx as u64, j);
                let v = U256::from_u64(seq * 10_000 + j + 9);
                recreated.push((s, Some(v)));
                cur_slots.insert((target_c, s), v);
            }
            storage_delta.push((target_c, recreated));
        } else {
            let mut st_other = cur_accts[&other_c];
            st_other.nonce += 1;
            st_other.balance = U256::from_u64(seq * 333 + 11);
            accounts_delta.push((other_c, Some(st_other)));
            cur_accts.insert(other_c, st_other);
            let s_upd = det_slot(other_c_idx as u64, round % SLOTS_PER_CONTRACT);
            let s_del = det_slot(other_c_idx as u64, (round + 3) % SLOTS_PER_CONTRACT);
            let new_val = U256::from_u64(seq * 5_000 + round);
            storage_delta.push((
                other_c,
                vec![
                    (s_upd, Some(new_val)),
                    (
                        s_del,
                        if round.is_multiple_of(3) {
                            None
                        } else {
                            Some(U256::from_u64(seq + 1))
                        },
                    ),
                ],
            ));
            cur_slots.insert((other_c, s_upd), new_val);
            if round.is_multiple_of(3) {
                cur_slots.remove(&(other_c, s_del));
            } else {
                cur_slots.insert((other_c, s_del), U256::from_u64(seq + 1));
            }
        }

        let mut e_st = cur_accts[&target_e];
        e_st.nonce += 1;
        e_st.balance = U256::from_u64(seq * 99 + 1);
        accounts_delta.push((target_e, Some(e_st)));
        cur_accts.insert(target_e, e_st);

        // Compute independent Yellow Paper state root BEFORE committing & publish into `history`
        // BEFORE `commit_flat_v2` so readers observing the new `At::Head` immediately find it!
        let (want_root, want_sroots) = compute_yellow_paper_state_root(&cur_accts, &cur_slots);
        let mut resolved_accts = cur_accts.clone();
        for (a, st) in &mut resolved_accts {
            st.storage_root = *want_sroots.get(a).unwrap_or(&EMPTY_TRIE_HASH);
        }
        let expected_blk = BlockId {
            number: next_num,
            hash: bhash,
            state_root: want_root,
        };
        let snap_rec = ExpectedBlockSnapshot {
            block: expected_blk,
            accounts: resolved_accts.clone(),
            storage: cur_slots.clone(),
        };
        history.write().unwrap().insert(bhash, snap_rec.clone());

        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head_block,
                block_number: next_num,
                block_hash: bhash,
                accounts: accounts_delta,
                storage: storage_delta,
                wiped_storages: wiped,
            })
            .expect("concurrent writer commit_flat_v2");
        assert_eq!(
            rec.visible.block.state_root, want_root,
            "round {round} state_root mismatch against Yellow Paper oracle!"
        );
        head_block = rec.visible.block;
        cur_accts = resolved_accts;
        chain_stack.push(snap_rec);
        {
            let mut rh = recent_hashes.write().unwrap();
            rh.push(head_block.hash);
            if rh.len() > 8 {
                rh.remove(0);
            }
        }

        if round.is_multiple_of(5) {
            db.checkpoint_through(head_block.hash)
                .expect("concurrent checkpoint_through");
        }
        if round.is_multiple_of(12) && round < WRITER_ROUNDS {
            if let Some(ls) = db.leaf_directory_stats() {
                total_lidx_activity += ls.hits + ls.fallbacks;
            }
            db.compact_underfilled_pages(85, 16)
                .expect("concurrent compact_underfilled_pages must succeed");
            if db.leaf_directory_stats().is_none() {
                db.build_leaf_directory()
                    .expect("concurrent build_leaf_directory must succeed");
            }
        }
    }

    done.store(true, Ordering::Release);
    for h in readers {
        h.join().expect("reader thread panicked!");
    }

    // Final post-stress deep soundness audit!
    db.checkpoint_through(head_block.hash).unwrap();
    db.audit_allocator().unwrap();
    let scrub = db.scrub_all_pages().unwrap();
    assert_eq!(scrub.state_root, head_block.state_root);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), head_block.state_root);

    let total_reads = reader_ops.load(Ordering::Relaxed);
    let total_proofs = reader_proofs.load(Ordering::Relaxed);
    let total_hist = historical_hits.load(Ordering::Relaxed);
    assert!(total_reads >= 32, "expected >= 32 full MVCC snapshot scans, got {total_reads}");
    assert!(total_proofs >= 4, "expected >= 4 concurrent MPT proof checks, got {total_proofs}");
    assert!(
        total_hist >= 4,
        "expected >= 4 verified historical At::BlockHash reads, got {total_hist}"
    );
    assert!(
        hot_contract_wiped,
        "expected hot-cached contracts[1] to be wiped after witnessed HotStorageBucketCache hits"
    );

    let lidx_stats = db.leaf_directory_stats();
    let hot_stor = db.hot_subtree_cache_stats();
    let hot_state = db.hot_state_cache_stats();
    let v7_footers = db.v7_footer_stats();
    assert!(
        v7_footers.storage_auth_hits > 0 && v7_footers.state_auth_hits > 0,
        "expected DataV7 embedded footer storage & state hits > 0: {v7_footers:?}"
    );
    assert!(
        hot_stor.inserts > 0 && hot_stor.hits > 0,
        "expected HotStorageBucketCache inserts & hits > 0: stor={hot_stor:?}"
    );
    assert!(
        hot_state.inserts > 0 && hot_state.hits > 0,
        "expected HotStateBucketCache inserts & hits > 0: state={hot_state:?}"
    );
    if let Some(ls) = lidx_stats {
        total_lidx_activity += ls.hits + ls.fallbacks;
    }
    assert!(
        total_lidx_activity > 0,
        "expected .lidx lookup activity across run: last={lidx_stats:?}"
    );

    db.shutdown().unwrap();
    let _ = OpenOptions::new().read(true).open(&db_path).unwrap().seek(SeekFrom::Start(0));
}
