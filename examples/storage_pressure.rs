//! Compare original-slot reads and commit I/O for raw and coalesced writes.
use ethrexdb::{
    AccountHash, AccountState, At, BulkConfig, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, PageStore, SlotHash, U256,
    keccak256,
};
use std::sync::Arc;

fn key(id: u64) -> (AccountHash, SlotHash) {
    (
        AccountHash(keccak256(&id.to_be_bytes())),
        SlotHash(keccak256(&id.to_le_bytes())),
    )
}

fn fixture() -> ethrexdb::Result<(Database, Arc<FaultInjectingMemoryStore>)> {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let config = Config {
        cache_bytes: 256 << 10,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let account = AccountState {
        nonce: 1,
        balance: U256::from_u64(1),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let mut records = (1..=16384)
        .map(|id| {
            let (a, s) = key(id);
            (a, account, vec![(s, U256::from_u64(id))])
        })
        .collect::<Vec<_>>();
    records.push((
        key(0).0,
        account,
        (1..=4096).map(|i| (key(i).1, U256::from_u64(i))).collect(),
    ));
    let (db, _, _) = Database::bulk_load_v6(
        store.clone(),
        config,
        1,
        keccak256(b"seed"),
        BulkConfig::default(),
        records,
    )?;
    db.build_leaf_directory()?;
    db.clear_cache();
    store.reset_stats();
    Ok((db, store))
}

fn main() -> ethrexdb::Result<()> {
    for shape in ["repeated", "one_owner", "many_owners"] {
        let mut root = None;
        for coalesce in [false, true] {
            let (db, store) = fixture()?;
            let snap = db.begin_read(At::Head)?;
            let mut writes = Vec::new();
            let mut original = std::collections::HashSet::new();
            for i in 1..=128 {
                let id = if shape == "repeated" { 1 } else { i };
                let a = if shape == "many_owners" {
                    key(i).0
                } else {
                    key(0).0
                };
                let s = key(id).1;
                if original.insert((a, s)) {
                    assert_eq!(snap.storage(a, s)?, Some(U256::from_u64(id)));
                }
                writes.push((a, vec![(s, Some(U256::from_u64(i + 1024)))]));
            }
            if coalesce && shape == "repeated" {
                writes = vec![writes.pop().unwrap()];
            }
            let write_count = writes.len();
            let original_pages = store.stats().read_pages_completed;
            let receipt = db.commit_flat_v2(FlatBlockUpdate {
                parent: snap.block(),
                block_number: 2,
                block_hash: keccak256(b"update"),
                accounts: vec![],
                storage: writes,
                wiped_storages: vec![],
            })?;
            let commit_pages = store.stats().read_pages_completed - original_pages;
            let actual = receipt.visible.block.state_root;
            assert_eq!(*root.get_or_insert(actual), actual);
            println!(
                "coalesce={coalesce} shape={shape} writes={write_count} unique={} original_pages={original_pages} commit_pages={commit_pages}",
                original.len()
            );
        }
    }
    Ok(())
}
