//! Measure page counts with sufficient lead time for every accepted hint.
//! This is a headroom probe. Never wait for hints in an execution worker.
use ethrexdb::{
    AccountHash, AccountState, At, BulkConfig, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, Mithril, PageStore, SlotHash, U256, keccak256,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn key(id: u64) -> (AccountHash, SlotHash) {
    (
        AccountHash(keccak256(&id.to_be_bytes())),
        SlotHash(keccak256(&id.to_le_bytes())),
    )
}

fn main() -> ethrexdb::Result<()> {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let config = Config {
        cache_bytes: 8 << 20,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let account = AccountState {
        nonce: 1,
        balance: U256::from_u64(7),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let records = (1..=4096)
        .map(|i| {
            let (owner, slot) = key(i);
            (owner, account, vec![(slot, U256::from_u64(i))])
        })
        .collect::<Vec<_>>();
    let (db, _, _) = Database::bulk_load_v6(
        store.clone(),
        config,
        1,
        keccak256(b"mithril"),
        BulkConfig::default(),
        records,
    )?;
    db.build_leaf_directory()?;
    println!(
        "pattern    budget    demand_pages   prefetch_pages   total_pages   predicted_then_used"
    );
    for (pattern, delta) in [("repeat", 1000), ("changed", 2000)] {
        for budget in [0, 128] {
            let mut model = Mithril::new(64 << 20);
            let snap = db.begin_read(At::Head)?;
            for _ in 0..3 {
                let mut train = model.begin_block(&snap, 0);
                for i in 1..=128 {
                    train.reset_transaction();
                    for id in [i, i + 1000] {
                        let (a, s) = key(id);
                        train.observe(a, s);
                    }
                }
            }
            db.clear_cache();
            store.reset_stats();
            let mut block = model.begin_block(&snap, budget);
            let mut demand = 0;
            for i in 1..=128 {
                block.reset_transaction();
                for id in [i, i + delta] {
                    let (a, s) = key(id);
                    let before = store.stats().read_pages_completed;
                    assert_eq!(snap.storage(a, s)?, Some(U256::from_u64(id)));
                    demand += store.stats().read_pages_completed - before;
                    // Each trained trigger here has exactly one successor.
                    block.observe(a, s);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        let stats = block.stats();
                        if stats.completed_jobs == stats.submitted_keys {
                            break;
                        }
                        assert!(Instant::now() < deadline, "worker timed out");
                        std::thread::yield_now();
                    }
                }
            }
            let stats = block.stats();
            let total = store.stats().read_pages_completed;
            println!(
                "{pattern:8} {budget:8} {demand:15} {:16} {total:13} {:21}",
                total - demand,
                stats.later_requested
            );
        }
    }
    Ok(())
}
