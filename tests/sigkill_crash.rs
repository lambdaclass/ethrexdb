#![forbid(unsafe_code)]

//! Real OS-level `SIGKILL` (`kill -9`) power-loss / crash-recovery harness.
//!
//! Spawns a real child OS process committing & checkpointing deterministic Ethereum blocks
//! onto an on-disk database file (both `PosixFileStore` and Linux `IoUringDirectStore`),
//! terminates the child abruptly mid-flight via `Child::kill()` (`SIGKILL`), then reopens
//! the database in the parent process and verifies:
//! 1. Clean recovery to a consistent durable block `N` (`0 <= N`),
//! 2. Exact deterministic state for every account and storage slot at recovered block `N`,
//! 3. Full `[2, next_id)` allocator partition audit passes with zero leaks or corruption,
//! 4. Continued commits & checkpoints succeed cleanly on top of the recovered database.

use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    FORMAT_MAJOR_V2, FORMAT_MAJOR_V4, FlatBlockUpdate, H256, NibblePath, PageStore, PathUpdate,
    PosixFileStore, SlotHash, StateDiff, U256, keccak256, verify_mpt_proof,
};

#[cfg(target_os = "linux")]
use ethrexdb::{IoError, IoUringDirectStore};

const NUM_ACCOUNTS: u64 = 40;
const SLOTS_PER_ACCT: u64 = 6;

fn block_id(num: u64) -> BlockId {
    BlockId {
        number: num,
        hash: keccak256(&format!("sigkill-block-{num}").into_bytes()),
        state_root: keccak256(&format!("sigkill-root-{num}").into_bytes()),
    }
}

fn acct(i: u64) -> AccountHash {
    AccountHash(keccak256(&i.to_le_bytes()))
}

fn slot(i: u64, j: u64) -> SlotHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&i.to_le_bytes());
    buf[8..16].copy_from_slice(&j.to_le_bytes());
    SlotHash(keccak256(&buf))
}

fn build_block_diff(num: u64) -> StateDiff {
    let mut state_updates = Vec::with_capacity(NUM_ACCOUNTS as usize);
    let mut storage_updates = Vec::with_capacity(NUM_ACCOUNTS as usize);
    for i in 0..NUM_ACCOUNTS {
        let a = acct(i);
        state_updates.push(PathUpdate::FlatAccount {
            account: a,
            state: Some(AccountState {
                nonce: num * 100 + i + 1,
                balance: U256::from_u64(num * 10_000 + i + 7),
                storage_root: H256(keccak256(&(num * 1000 + i).to_le_bytes()).0),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        });
        let mut slots = Vec::with_capacity(SLOTS_PER_ACCT as usize);
        for j in 0..SLOTS_PER_ACCT {
            slots.push(PathUpdate::FlatStorage {
                slot: slot(i, j),
                value: Some(U256::from_u64(num * 1_000_000 + i * 100 + j + 1)),
            });
        }
        storage_updates.push((a, slots));
    }
    StateDiff {
        parent: block_id(num - 1),
        block: block_id(num),
        state_updates,
        storage_updates,
        wiped_storages: Vec::new(),
    }
}

fn verify_recovered_db(path: &Path, use_uring: bool) -> u64 {
    let store: Arc<dyn PageStore> = if use_uring {
        #[cfg(target_os = "linux")]
        {
            // After an abrupt SIGKILL, Linux releases `io_uring` `register_files` kernel
            // `struct file` refcounts asynchronously on a kworker (~1–20 ms after waitpid),
            // so retry transient `FileLocked` briefly like a real crash-restart supervisor.
            let mut attempt = 0u32;
            loop {
                match IoUringDirectStore::open(path, 256, 2) {
                    Ok(s) => break Arc::new(s),
                    Err(IoError::FileLocked) if attempt < 200 => {
                        attempt += 1;
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => panic!("reopen uring db after SIGKILL failed: {e}"),
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::open(path).expect("reopen posix db"))
        }
    } else {
        Arc::new(PosixFileStore::open(path).expect("reopen posix db"))
    };

    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 1024 * 1024).async_checkpoint(false);
    let db = Database::open(store, cfg).expect("Database::open after SIGKILL must succeed");

    // 1. Full [2, next_id) allocator partition audit must pass with zero leaks/corruption!
    db.audit_allocator()
        .expect("allocator audit after SIGKILL must pass");

    // 2. Verify every single account & storage slot matches the exact recovered durable block `n`.
    let recovered_num = db.durable_head().block.number;
    assert_eq!(db.durable_head().block, block_id(recovered_num));
    let snap = db.begin_read(At::Head).unwrap();

    if recovered_num > 0 {
        for i in 0..NUM_ACCOUNTS {
            let a = acct(i);
            let st = snap
                .account(a)
                .unwrap()
                .expect("recovered account must exist");
            assert_eq!(st.nonce, recovered_num * 100 + i + 1);
            assert_eq!(st.balance, U256::from_u64(recovered_num * 10_000 + i + 7));
            for j in 0..SLOTS_PER_ACCT {
                let v = snap
                    .storage(a, slot(i, j))
                    .unwrap()
                    .expect("recovered slot must exist");
                assert_eq!(
                    v,
                    U256::from_u64(recovered_num * 1_000_000 + i * 100 + j + 1)
                );
            }
        }
    }

    // 3. Verify we can cleanly commit & checkpoint another block on top of the recovered DB!
    let next_num = recovered_num + 1;
    let diff = build_block_diff(next_num);
    db.commit_block(diff).unwrap();
    db.checkpoint_through(block_id(next_num).hash).unwrap();
    db.audit_allocator()
        .expect("allocator audit after post-recovery commit must pass");

    next_num
}

fn run_child_writer(path: &Path, use_uring: bool) {
    let store: Arc<dyn PageStore> = if use_uring {
        #[cfg(target_os = "linux")]
        {
            Arc::new(IoUringDirectStore::open(path, 256, 2).expect("child open uring"))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::open(path).expect("child open posix"))
        }
    } else {
        Arc::new(PosixFileStore::open(path).expect("child open posix"))
    };

    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(0)
        .max_pending_sealed(4);
    let db = Database::open(store, cfg).expect("child open db");
    let start_num = db.durable_head().block.number + 1;

    // Hammer commits + async checkpoints continuously until parent sends SIGKILL!
    for next_num in start_num..start_num + 5_000 {
        let diff = build_block_diff(next_num);
        db.commit_block(diff).unwrap();
        if next_num.is_multiple_of(3) {
            let _ = db.checkpoint_through(block_id(next_num).hash);
        }
    }
}

fn run_sigkill_loop(use_uring: bool, cycles: usize) {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db_path = dir.path().join(if use_uring {
        "sigkill_uring.db"
    } else {
        "sigkill_posix.db"
    });

    // Initialize genesis DB.
    {
        let store: Arc<dyn PageStore> = if use_uring {
            #[cfg(target_os = "linux")]
            {
                match IoUringDirectStore::create_new(&db_path, 256, 2) {
                    Ok(s) => Arc::new(s),
                    Err(IoError::DirectIoUnsupported(reason)) => {
                        eprintln!("Skipping O_DIRECT SIGKILL test: {reason}");
                        return;
                    }
                    Err(e) => panic!("unexpected uring create error: {e}"),
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                return;
            }
        } else {
            Arc::new(PosixFileStore::create_new(&db_path).unwrap())
        };
        let db = Database::create(
            store,
            Config::default().async_checkpoint(false),
            block_id(0),
            None,
        )
        .unwrap();
        db.commit_block(build_block_diff(1)).unwrap();
        db.checkpoint_through(block_id(1).hash).unwrap();
    }

    let exe = std::env::current_exe().expect("current test binary path");
    let test_name = if use_uring {
        "real_os_sigkill_crash_recovery_uring_direct"
    } else {
        "real_os_sigkill_crash_recovery_posix"
    };

    let mut prev_block = 1u64;
    for cycle in 0..cycles {
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg(test_name)
            .arg("--nocapture")
            .env("ETHREXDB_SIGKILL_CHILD_DB", &db_path)
            .env(
                "ETHREXDB_SIGKILL_CHILD_BACKEND",
                if use_uring { "uring" } else { "posix" },
            )
            .spawn()
            .expect("spawn child writer");

        // Let the child write & checkpoint for a staggered window (35..95 ms), then kill -9!
        std::thread::sleep(Duration::from_millis(35 + (cycle as u64) * 20));
        let _ = child.kill(); // Sends real SIGKILL on Linux/Unix!
        let _ = child.wait();

        let new_tip = verify_recovered_db(&db_path, use_uring);
        assert!(
            new_tip > prev_block,
            "recovered tip {new_tip} must advance past prior durable block {prev_block}"
        );
        prev_block = new_tip;
    }
}

#[test]
fn real_os_sigkill_crash_recovery_posix() {
    if let Ok(path) = std::env::var("ETHREXDB_SIGKILL_CHILD_DB") {
        let use_uring = std::env::var("ETHREXDB_SIGKILL_CHILD_BACKEND").as_deref() == Ok("uring");
        run_child_writer(Path::new(&path), use_uring);
        return;
    }
    run_sigkill_loop(false, 4);
}

#[cfg(target_os = "linux")]
#[test]
fn real_os_sigkill_crash_recovery_uring_direct() {
    if let Ok(path) = std::env::var("ETHREXDB_SIGKILL_CHILD_DB") {
        let use_uring = std::env::var("ETHREXDB_SIGKILL_CHILD_BACKEND").as_deref() == Ok("uring");
        run_child_writer(Path::new(&path), use_uring);
        return;
    }
    run_sigkill_loop(true, 4);
}

fn build_v2_block_update(parent: BlockId, num: u64) -> FlatBlockUpdate {
    let mut accounts = Vec::with_capacity(NUM_ACCOUNTS as usize);
    let mut storage = Vec::with_capacity(NUM_ACCOUNTS as usize);
    for i in 0..NUM_ACCOUNTS {
        let a = acct(i);
        accounts.push((
            a,
            Some(AccountState {
                nonce: num * 100 + i + 1,
                balance: U256::from_u64(num * 10_000 + i + 7),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let mut slots = Vec::with_capacity(SLOTS_PER_ACCT as usize);
        for j in 0..SLOTS_PER_ACCT {
            slots.push((
                slot(i, j),
                Some(U256::from_u64(num * 1_000_000 + i * 100 + j + 1)),
            ));
        }
        storage.push((a, slots));
    }
    FlatBlockUpdate {
        parent,
        block_number: num,
        block_hash: keccak256(&format!("sigkill-v2-block-{num}").into_bytes()),
        accounts,
        storage,
        wiped_storages: Vec::new(),
    }
}

fn open_v2_sigkill_store(path: &Path) -> Arc<dyn PageStore> {
    #[cfg(target_os = "linux")]
    {
        let mut attempt = 0u32;
        loop {
            match IoUringDirectStore::open_buffered(path, 256, 2) {
                Ok(s) => break Arc::new(s),
                Err(IoError::FileLocked) if attempt < 200 => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("reopen buffered uring v2 db after SIGKILL failed: {e}"),
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        Arc::new(PosixFileStore::open(path).expect("reopen posix v2 db"))
    }
}

fn run_child_writer_v2(path: &Path) {
    let store = open_v2_sigkill_store(path);
    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(0)
        .max_pending_sealed(4);
    let db = Database::open(store, cfg).expect("child open v2 db");
    let start_num = db.durable_head().block.number + 1;

    for next_num in start_num..start_num + 5_000 {
        let update = build_v2_block_update(db.head_block(), next_num);
        let receipt = db.commit_flat_v2(update).unwrap();
        if next_num.is_multiple_of(3) {
            let _ = db.checkpoint_through(receipt.visible.block.hash);
        }
    }
}

fn verify_recovered_v2_db(path: &Path) -> u64 {
    let store = open_v2_sigkill_store(path);
    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 1024 * 1024).async_checkpoint(false);
    let db = Database::open(store, cfg).expect("Database::open v2 after SIGKILL must succeed");
    assert_eq!(db.format_major(), FORMAT_MAJOR_V2);
    assert!(db.is_format_v2());

    // 1. Full [2, next_id) allocator partition audit must pass with zero leaks/corruption!
    db.audit_allocator()
        .expect("v2 allocator audit after SIGKILL must pass");

    // 2. Full Yellow Paper inline-Merkle recomputation must match durable state_root bit-for-bit!
    let verified_root = db
        .verify_inline_merkle_v2()
        .expect("v2 inline-Merkle verify after SIGKILL must pass");
    assert_eq!(verified_root, db.durable_head().block.state_root);

    let recovered_num = db.durable_head().block.number;
    let snap = db.begin_read(At::Head).unwrap();
    if recovered_num > 0 {
        for i in 0..NUM_ACCOUNTS {
            let a = acct(i);
            let st = snap
                .get_account_direct(a)
                .unwrap()
                .expect("recovered v2 account must exist");
            assert_eq!(st.nonce, recovered_num * 100 + i + 1);
            assert_eq!(st.balance, U256::from_u64(recovered_num * 10_000 + i + 7));
            for j in 0..SLOTS_PER_ACCT {
                let v = snap
                    .storage(a, slot(i, j))
                    .unwrap()
                    .expect("recovered v2 slot must exist");
                assert_eq!(
                    v,
                    U256::from_u64(recovered_num * 1_000_000 + i * 100 + j + 1)
                );
            }
        }
        // Verify on-demand Yellow Paper proof after SIGKILL recovery!
        let a0 = acct(0);
        let p0 = snap.get_proof_v2(a0, &[slot(0, 0)]).unwrap();
        let st0 = p0.state.unwrap();
        assert_eq!(
            verify_mpt_proof(verified_root, &NibblePath::from_account(a0), &p0.account_proof)
                .unwrap(),
            Some(st0.encode_rlp())
        );
    }

    // 3. Verify continued Format v2 commits & checkpoints succeed cleanly after crash recovery!
    let next_num = recovered_num + 1;
    let receipt = db
        .commit_flat_v2(build_v2_block_update(db.head_block(), next_num))
        .unwrap();
    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), receipt.state_root);
    db.audit_allocator()
        .expect("v2 allocator audit after post-recovery commit must pass");

    next_num
}

#[test]
fn real_os_sigkill_crash_recovery_v2_inline_merkle() {
    if let Ok(path) = std::env::var("ETHREXDB_SIGKILL_V2_CHILD_DB") {
        run_child_writer_v2(Path::new(&path));
        return;
    }

    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db_path = dir.path().join("sigkill_v2_inline_merkle.db");

    {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> =
            Arc::new(IoUringDirectStore::create_new_buffered(&db_path, 256, 2).unwrap());
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

        let db = Database::create_v2(
            store,
            Config::default().async_checkpoint(false),
            BlockId {
                number: 0,
                hash: keccak256(b"sigkill-v2-block-0"),
                state_root: EMPTY_TRIE_HASH,
            },
        )
        .unwrap();
        let r1 = db
            .commit_flat_v2(build_v2_block_update(db.head_block(), 1))
            .unwrap();
        db.checkpoint_through(r1.visible.block.hash).unwrap();
    }

    let exe = std::env::current_exe().expect("current test binary path");
    let mut prev_block = 1u64;
    for cycle in 0..4usize {
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg("real_os_sigkill_crash_recovery_v2_inline_merkle")
            .arg("--nocapture")
            .env("ETHREXDB_SIGKILL_V2_CHILD_DB", &db_path)
            .spawn()
            .expect("spawn v2 child writer");

        std::thread::sleep(Duration::from_millis(45 + (cycle as u64) * 25));
        let _ = child.kill();
        let _ = child.wait();

        let new_tip = verify_recovered_v2_db(&db_path);
        assert!(
            new_tip > prev_block,
            "recovered v2 tip {new_tip} must advance past prior durable block {prev_block}"
        );
        prev_block = new_tip;
    }
}

fn run_child_writer_v4(path: &Path) {
    let store = open_v2_sigkill_store(path);
    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(0)
        .max_pending_sealed(4);
    let db = Database::open(store, cfg).expect("child open v4 db");
    assert_eq!(db.format_major(), FORMAT_MAJOR_V4);
    let start_num = db.durable_head().block.number + 1;

    for next_num in start_num..start_num + 5_000 {
        let update = build_v2_block_update(db.head_block(), next_num);
        let receipt = db.commit_flat_v2(update).unwrap();
        if next_num.is_multiple_of(3) {
            let _ = db.checkpoint_through(receipt.visible.block.hash);
        }
    }
}

fn verify_recovered_v4_db(path: &Path) -> u64 {
    let store = open_v2_sigkill_store(path);
    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 1024 * 1024).async_checkpoint(false);
    let db = Database::open(store, cfg).expect("Database::open v4 after SIGKILL must succeed");
    assert_eq!(db.format_major(), FORMAT_MAJOR_V4);
    assert!(db.is_format_v4());

    // 1. Full [2, next_id) allocator partition audit across BOTH `physical_root` AND `merkle_root`!
    db.audit_allocator()
        .expect("v4 dual-tree allocator audit after SIGKILL must pass");

    // 2. Full Yellow Paper inline-Merkle recomputation must match durable state_root bit-for-bit!
    let verified_root = db
        .verify_inline_merkle_v2()
        .expect("v4 inline-Merkle verify after SIGKILL must pass");
    assert_eq!(verified_root, db.durable_head().block.state_root);

    let recovered_num = db.durable_head().block.number;
    let snap = db.begin_read(At::Head).unwrap();
    if recovered_num > 0 {
        for i in 0..NUM_ACCOUNTS {
            let a = acct(i);
            let st = snap
                .get_account_direct(a)
                .unwrap()
                .expect("recovered v4 account must exist");
            assert_eq!(st.nonce, recovered_num * 100 + i + 1);
            assert_eq!(st.balance, U256::from_u64(recovered_num * 10_000 + i + 7));
            for j in 0..SLOTS_PER_ACCT {
                let v = snap
                    .storage(a, slot(i, j))
                    .unwrap()
                    .expect("recovered v4 slot must exist");
                assert_eq!(
                    v,
                    U256::from_u64(recovered_num * 1_000_000 + i * 100 + j + 1)
                );
            }
        }
        // Verify on-demand Yellow Paper proof via `get_proof_v4` after SIGKILL recovery!
        let a0 = acct(0);
        let p0 = snap.get_proof_v4(a0, &[slot(0, 0)]).unwrap();
        let st0 = p0.state.unwrap();
        assert_eq!(
            verify_mpt_proof(verified_root, &NibblePath::from_account(a0), &p0.account_proof)
                .unwrap(),
            Some(st0.encode_rlp())
        );
    }
    drop(snap);

    // 3. Continued Format v4 commits & checkpoints must succeed cleanly after crash recovery!
    let next_num = recovered_num + 1;
    let receipt = db
        .commit_flat_v2(build_v2_block_update(db.head_block(), next_num))
        .unwrap();
    db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), receipt.state_root);
    db.audit_allocator()
        .expect("v4 dual-tree allocator audit after post-recovery commit must pass");

    next_num
}

#[test]
fn real_os_sigkill_crash_recovery_v4_dual_tree() {
    if let Ok(path) = std::env::var("ETHREXDB_SIGKILL_V4_CHILD_DB") {
        run_child_writer_v4(Path::new(&path));
        return;
    }

    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db_path = dir.path().join("sigkill_v4_dual_tree.db");

    {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> =
            Arc::new(IoUringDirectStore::create_new_buffered(&db_path, 64, 2).unwrap());
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

        let db = Database::create_v4(
            store,
            Config::default().async_checkpoint(false),
            BlockId {
                number: 0,
                hash: keccak256(b"sigkill-v4-block-0"),
                state_root: EMPTY_TRIE_HASH,
            },
        )
        .unwrap();
        let r1 = db
            .commit_flat_v2(build_v2_block_update(db.head_block(), 1))
            .unwrap();
        db.checkpoint_through(r1.visible.block.hash).unwrap();
    }

    let exe = std::env::current_exe().expect("current test binary path");
    let mut prev_block = 1u64;
    for cycle in 0..4usize {
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg("real_os_sigkill_crash_recovery_v4_dual_tree")
            .arg("--nocapture")
            .env("ETHREXDB_SIGKILL_V4_CHILD_DB", &db_path)
            .spawn()
            .expect("spawn v4 child writer");

        std::thread::sleep(Duration::from_millis(45 + (cycle as u64) * 25));
        let _ = child.kill();
        let _ = child.wait();

        let new_tip = verify_recovered_v4_db(&db_path);
        assert!(
            new_tip > prev_block,
            "recovered v4 tip {new_tip} must advance past prior durable block {prev_block}"
        );
        prev_block = new_tip;
    }
}
