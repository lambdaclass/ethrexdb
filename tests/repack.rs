//! `ethrexdb-repack` keeps the state, fills pages as asked, and leaves its source alone.

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use ethrexdb::bulk::BulkError;
use ethrexdb::codec::AccountState;
use ethrexdb::key::{AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, SlotHash, U256, keccak256};
use ethrexdb::{BulkConfig, Config, Database, EthrexStateStore, PosixFileStore};

fn config() -> Config {
    Config::default().cache_bytes(8 << 20).auto_checkpoint(false).async_checkpoint(false)
}

fn repack(src: &Path, dst: &Path, fill: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ethrexdb-repack"))
        .args([src, dst])
        .args(["--leaf-fill", fill, "--branch-fill", "0.97"])
        .output()
        .unwrap()
}

#[test]
fn repack_keeps_the_state_and_packs_denser() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.dat");
    let mut accounts: Vec<_> = (0..3000u64)
        .map(|c| {
            let slots = if c < 3 { 5000 } else { c % 30 };
            let mut slots: Vec<_> = (0..slots)
                .map(|s| (SlotHash(keccak256(&[c.to_be_bytes(), s.to_be_bytes()].concat())), U256::from_u64(s * 7 + 1)))
                .collect();
            slots.sort_by_key(|(slot, _)| *slot);
            let state = AccountState {
                nonce: c + 1,
                balance: U256::from_u64(c * 1_000_003),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            (AccountHash(keccak256(&c.to_be_bytes())), state, slots)
        })
        .collect();
    accounts.sort_by_key(|(account, ..)| *account);
    let (store, _, root) = EthrexStateStore::bulk_load_v6_streaming_path(
        &src,
        config(),
        7,
        keccak256(b"block"),
        BulkConfig::default(),
        accounts.iter().cloned().map(Ok::<_, BulkError>),
    )
    .unwrap();
    store.database().shutdown().unwrap();
    drop(store);
    let before = std::fs::read(&src).unwrap();

    let mut sizes = Vec::new();
    for fill in ["0.70", "0.95"] {
        let dst = dir.path().join(format!("{fill}.dat"));
        let out = repack(&src, &dst, fill);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let db = Database::open(Arc::new(PosixFileStore::open(&dst).unwrap()), config()).unwrap();
        assert_eq!(db.durable_head().block.state_root, root);
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), root);
        let filter = dir.path().join(format!("{fill}.dat.sflt"));
        assert!(db.load_storage_filter(&filter).unwrap().is_some());
        db.shutdown().unwrap();
        sizes.push(std::fs::metadata(&dst).unwrap().len());
        assert!(!repack(&src, &dst, fill).status.success(), "must not overwrite");
    }
    assert!(sizes[1] * 10 < sizes[0] * 9, "{sizes:?}");
    assert_eq!(std::fs::read(&src).unwrap(), before);
}
