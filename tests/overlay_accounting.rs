#![forbid(unsafe_code)]

//! Overlay byte and count accessors used to schedule checkpoints under memory pressure.

use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, BlockId, Config, Database, DbError, EthrexStateStore,
    FaultInjectingMemoryStore, FlatBlockUpdate, RingError, SlotHash, U256, keccak256,
};

fn create(budget: usize) -> Database {
    Database::create_v6(
        Arc::new(FaultInjectingMemoryStore::new()),
        Config::default()
            .cache_bytes(16 << 20)
            .overlay_budget_bytes(budget)
            .auto_checkpoint(false)
            .async_checkpoint(false),
        BlockId::default(),
    )
    .unwrap()
}

/// A block touching `width` accounts with one slot each.
fn commit(db: &Database, number: u64, width: u64) -> Result<BlockId, DbError> {
    let accounts: Vec<AccountHash> = (0..width)
        .map(|i| AccountHash(keccak256(format!("account-{number}-{i}").as_bytes())))
        .collect();
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: number,
        block_hash: keccak256(format!("block-{number}").as_bytes()),
        accounts: accounts
            .iter()
            .map(|&a| {
                let state = AccountState {
                    nonce: number,
                    ..Default::default()
                };
                (a, Some(state))
            })
            .collect(),
        storage: accounts
            .iter()
            .map(|&a| {
                let slot = SlotHash(keccak256(a.0.as_bytes()));
                (a, vec![(slot, Some(U256::from_u64(number)))])
            })
            .collect(),
        wiped_storages: vec![],
    })?;
    Ok(db.head_block())
}

#[test]
fn overlay_bytes_track_commits_and_checkpoints() {
    let db = create(512 << 20);
    assert_eq!(db.overlay_budget_bytes(), 512 << 20);
    assert_eq!(db.overlay_bytes_used(), 0);
    assert_eq!(db.unsealed_overlay_count(), 0);

    let mut used = vec![0usize];
    let mut blocks = Vec::new();
    for number in 1..=3 {
        blocks.push(commit(&db, number, 40 * number).unwrap());
        let now = db.overlay_bytes_used();
        assert!(
            now > *used.last().unwrap(),
            "block {number} adds overlay bytes"
        );
        used.push(now);
        assert_eq!(db.unsealed_overlay_count(), number as usize);
        assert_eq!(db.active_overlay_count(), number as usize);
    }

    // Checkpointing the first two blocks releases exactly their bytes.
    db.checkpoint_through(blocks[1].hash).unwrap();
    assert_eq!(db.overlay_bytes_used(), used[3] - used[2]);
    assert_eq!(db.unsealed_overlay_count(), 1);
    assert_eq!(db.pending_sealed_count(), 0);

    db.checkpoint_through(blocks[2].hash).unwrap();
    assert_eq!(db.overlay_bytes_used(), 0);
    assert_eq!(db.unsealed_overlay_count(), 0);
}

#[test]
fn overlay_budget_error_matches_reported_usage() {
    let probe = create(0);
    assert_eq!(probe.overlay_budget_bytes(), 0, "zero disables the limit");
    commit(&probe, 1, 50).unwrap();
    let per_block = probe.overlay_bytes_used();
    drop(probe);

    // Room for two blocks of this shape, not three.
    let budget = per_block * 5 / 2;
    let db = create(budget);
    assert_eq!(db.overlay_budget_bytes(), budget);
    commit(&db, 1, 50).unwrap();
    commit(&db, 2, 50).unwrap();
    let before = db.overlay_bytes_used();
    assert!(before <= budget);
    match commit(&db, 3, 50) {
        Err(DbError::Ring(RingError::OverlayBudgetExceeded { used, budget: b })) => {
            assert_eq!(b, budget);
            assert!(used > budget);
            assert!(used > before, "projection includes the rejected block");
        }
        other => panic!("expected OverlayBudgetExceeded, got {other:?}"),
    }
    assert_eq!(
        db.overlay_bytes_used(),
        before,
        "a rejected block holds no bytes"
    );
    assert_eq!(db.unsealed_overlay_count(), 2);
}

#[test]
fn store_facade_reports_database_accounting() {
    let db = Arc::new(create(64 << 20));
    let store = EthrexStateStore::new(db.clone());
    commit(&db, 1, 10).unwrap();
    assert_eq!(store.overlay_bytes_used(), db.overlay_bytes_used());
    assert!(store.overlay_bytes_used() > 0);
    assert_eq!(store.overlay_budget_bytes(), 64 << 20);
    assert_eq!(store.unsealed_overlay_count(), 1);
}
