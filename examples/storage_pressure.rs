//! Synthetic v6 probe for admission under scans and the split between
//! original-slot reads and applying a set of final writes.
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
    let (db, store) = fixture()?;
    for guard in [false, true] {
        db.set_leaf_admission_guard(guard);
        db.clear_cache();
        let snap = db.begin_read(At::Head)?;
        for phase in 0..2 {
            let hot = 1 + phase * 100;
            let demand = || -> ethrexdb::Result<u64> {
                let before = store.stats().read_pages_completed;
                for id in hot..hot + 40 {
                    let (a, s) = key(id);
                    assert_eq!(snap.storage(a, s)?, Some(U256::from_u64(id)));
                }
                Ok(store.stats().read_pages_completed - before)
            };
            let first = demand()?;
            let second = demand()?;
            let before = db.cache_stats();
            let bypasses = db.admission_stats().prefetch_bypasses;
            let mut hot_pages = 0;
            for wave in 0..32 {
                let start = 1000 + phase * 5000 + wave * 128;
                let hints = (start..start + 128).map(key).collect::<Vec<_>>();
                snap.prefetch_storage(&hints);
                hot_pages += demand()?;
            }
            let after = db.cache_stats();
            println!(
                "guard={guard} phase={phase} first={first} second={second} hot_demand_pages={hot_pages} evictions={} bypasses={}",
                after.evictions - before.evictions,
                db.admission_stats().prefetch_bypasses - bypasses
            );
        }
    }
    drop(db);
    for shape in ["repeated", "one_owner", "many_owners"] {
        let mut root = None;
        for guard in [false, true] {
            let (db, store) = fixture()?;
            db.set_leaf_admission_guard(guard);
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
                "guard={guard} shape={shape} writes=128 unique={} original_pages={original_pages} commit_pages={commit_pages}",
                original.len()
            );
        }
    }
    Ok(())
}
