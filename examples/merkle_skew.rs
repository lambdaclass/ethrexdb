//! Warm v6 storage Merkle benchmark. Run the same file against both revisions.
//! Compare finish() with the same pinned parent after each rollback.
//! Pass --overlay to keep the parent anchors in the uncheckpointed overlay.
#![forbid(unsafe_code)]
use ethrexdb::{
    AccountHash, AccountState, BlockId, Config, Database, FaultInjectingMemoryStore,
    FlatBlockUpdate, SlotHash, U256, keccak256, sim::oracle_state_root,
};
use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

fn slot(byte: u8, third: u8, index: u64) -> SlotHash {
    let mut hash = keccak256(&index.to_be_bytes());
    hash.0[0] = byte;
    hash.0[1] = (third << 4) | (hash.0[1] & 15);
    SlotHash(hash)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let db = Database::create_v6(
        Arc::new(FaultInjectingMemoryStore::new()),
        Config::default()
            .cache_bytes(32 << 20)
            .row_cache_bytes(2 << 20)
            .async_checkpoint(false)
            .auto_checkpoint(false),
        BlockId::default(),
    )?;
    let owner = AccountHash(keccak256(b"heavy"));
    let state = AccountState {
        nonce: 1,
        ..Default::default()
    };
    let mut base = BTreeMap::new();
    for b in 0..=255 {
        for n in 0..16 {
            let count = if b >> 4 == 10 { 40 } else { 2 };
            for i in 0..count {
                base.insert(slot(b, n, i), U256::from_u64(i + 1));
            }
        }
    }
    let update = |parent: BlockId, writes: Vec<_>| FlatBlockUpdate {
        parent,
        block_number: parent.number + 1,
        block_hash: keccak256(&parent.number.to_be_bytes()),
        accounts: vec![(owner, Some(state))],
        storage: vec![(owner, writes)],
        wiped_storages: vec![],
    };
    let initial = update(
        db.head_block(),
        base.iter().map(|(&s, &v)| (s, Some(v))).collect(),
    );
    let parent = db.commit_flat_v2(initial)?.visible.block;
    if !std::env::args().any(|arg| arg == "--overlay") {
        db.checkpoint_through(parent.hash)?;
    }
    println!("case,writes,finish_p50_us,finish_p95_us,storage_p50_us");
    for (case, count) in [
        ("light", 4),
        ("spread", 256),
        ("one_byte", 256),
        ("late_overwrite", 256),
    ] {
        let mut changes = vec![];
        for i in 0..count {
            let k = match case {
                "one_byte" => slot(0xa1, (i % 16) as u8, i / 16),
                "late_overwrite" => slot(0xa0 + (i % 16) as u8, (i / 16) as u8, 0),
                _ => slot(i as u8, 0, 0),
            };
            changes.push((k, Some(U256::from_u64(5000 + i))));
        }
        let mut final_writes = changes.clone();
        final_writes[0].1 = Some(U256::MAX);
        let mut expected = base.clone();
        for &(k, v) in &final_writes {
            expected.insert(k, v.unwrap());
        }
        let root = oracle_state_root(
            &BTreeMap::from([(owner, state)]),
            &BTreeMap::from([(owner, expected)]),
        );
        let mut wall = vec![];
        let mut storage = vec![];
        for r in 0..45 {
            let block = update(parent, final_writes.clone());
            let mut session =
                db.begin_v2_block_session(parent, block.block_number, block.block_hash)?;
            if case == "late_overwrite" {
                session.submit_contract_update_owned(owner, Some(state), changes.clone(), false);
                // Allow speculative hashing to finish before delivering the late write.
                std::thread::sleep(Duration::from_millis(5));
            }
            let t = Instant::now();
            let receipt = session.finish(block)?;
            let elapsed = t.elapsed().as_nanos();
            assert_eq!(receipt.state_root, root);
            if r >= 5 {
                wall.push(elapsed);
                storage.push(receipt.session_telemetry.stor_merkle_us);
            }
            assert_eq!(db.rollback(1)?, parent);
        }
        wall.sort_unstable();
        storage.sort_unstable();
        println!(
            "{case},{count},{:.1},{:.1},{}",
            wall[19] as f64 / 1000.,
            wall[37] as f64 / 1000.,
            storage[19]
        );
    }
    Ok(())
}
