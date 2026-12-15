//! Paired warm v6 finish() timings on one pinned parent, with no speculative hits.
#![forbid(unsafe_code)]
use ethrexdb::{
    AccountHash, AccountState, BlockId, Config, Database, FaultInjectingMemoryStore,
    FlatBlockUpdate, SlotHash, U256, keccak256, sim::oracle_state_root,
};
use std::{collections::BTreeMap, sync::Arc, time::Instant};

fn owner(bucket: u8, member: u8) -> AccountHash {
    let mut h = keccak256(&[bucket, member]);
    h.0[0] = bucket;
    h.0[1] &= 15;
    AccountHash(h)
}

fn main() -> ethrexdb::Result<()> {
    let db = Database::create_v6(
        Arc::new(FaultInjectingMemoryStore::new()),
        Config::default()
            .async_checkpoint(false)
            .auto_checkpoint(false),
        BlockId::default(),
    )?;
    db.set_dependency_merkle_enabled(false);
    let state = AccountState {
        nonce: 1,
        ..Default::default()
    };
    let accounts: BTreeMap<_, _> = (0..128)
        .flat_map(|b| (0..64).map(move |m| (owner(b, m), state)))
        .collect();
    let parent = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"parent"),
            accounts: accounts.keys().map(|&a| (a, Some(state))).collect(),
            storage: vec![],
            wiped_storages: vec![],
        })?
        .visible
        .block;
    db.checkpoint_through(parent.hash)?;
    println!("buckets,owners_per_bucket,plan,finish_p50_us,finish_p95_us,chained_per_block");
    for (buckets, count) in [(8, 1), (32, 1), (32, 2), (128, 1)] {
        let slot = SlotHash(keccak256(b"slot"));
        let mut storage = BTreeMap::new();
        let mut update = FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: keccak256(&[buckets, count]),
            accounts: vec![],
            storage: vec![],
            wiped_storages: vec![],
        };
        for b in 0..buckets {
            for m in 0..count {
                let addr = owner(b, m);
                let value = U256::from_u64(1 + u64::from(m));
                storage.insert(addr, BTreeMap::from([(slot, value)]));
                update.storage.push((addr, vec![(slot, Some(value))]));
            }
        }
        let root = oracle_state_root(&accounts, &storage);
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..110 {
            for arm in [round % 2, 1 - round % 2] {
                db.set_dependency_merkle_enabled(arm == 1);
                let before = db.dependency_merkle_buckets();
                let session = db.begin_v2_block_session(parent, 2, update.block_hash)?;
                let block = update.clone();
                let start = Instant::now();
                let receipt = session.finish(block)?;
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(receipt.state_root, root);
                assert_eq!(
                    db.dependency_merkle_buckets() - before,
                    if arm == 1 { u64::from(buckets) } else { 0 }
                );
                if round >= 10 {
                    samples[arm].push(elapsed);
                }
                assert_eq!(db.rollback(1)?, parent);
            }
        }
        for (arm, mut ns) in samples.into_iter().enumerate() {
            ns.sort_unstable();
            let name = ["usual", "dependent"][arm];
            println!(
                "{buckets},{count},{name},{:.1},{:.1},{}",
                (ns[49] + ns[50]) as f64 / 2000.,
                ns[94] as f64 / 1000.,
                arm * usize::from(buckets)
            );
        }
    }
    Ok(())
}
