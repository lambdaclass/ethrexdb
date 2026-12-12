//! Compare a complete flat update per candidate with one shared prefix plus
//! private suffixes. Both arms start from the same warmed, durable v6 snapshot.
#![forbid(unsafe_code)]
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BranchLimits, Config, Database,
    FaultInjectingMemoryStore, FlatBlockUpdate, H256, SlotHash, U256, keccak256,
};
use std::{hint::black_box, sync::Arc, time::Instant};

const CANDIDATES: u64 = 8;
const FORKS: usize = 100_000;

fn edits(parent: BlockId, id: u64, accounts: u64, slots: u64) -> FlatBlockUpdate {
    let mut update = FlatBlockUpdate {
        parent,
        block_number: 2,
        block_hash: keccak256(&id.to_le_bytes()),
        accounts: vec![],
        storage: vec![],
        wiped_storages: vec![],
    };
    for i in 0..accounts {
        let key = AccountHash(keccak256(&i.to_le_bytes()));
        let mut changes = Vec::new();
        for s in 0..slots {
            changes.push((
                SlotHash(keccak256(&s.to_le_bytes())),
                Some(U256::from_u64(1 + id + s)),
            ));
        }
        update.accounts.push((
            key,
            Some(AccountState {
                nonce: id,
                ..Default::default()
            }),
        ));
        update.storage.push((key, changes));
    }
    update
}

fn timed(mut work: impl FnMut() -> Vec<H256>) -> (u128, Vec<H256>) {
    let start = Instant::now();
    let roots = black_box(work());
    (start.elapsed().as_nanos(), roots)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let db = Database::create_v6(
        Arc::new(FaultInjectingMemoryStore::new()),
        Config::default()
            .cache_bytes(16 << 20)
            .row_cache_bytes(2 << 20)
            .auto_checkpoint(false)
            .async_checkpoint(false),
        BlockId::default(),
    )?;
    let mut initial = edits(db.head_block(), 1, 256, 32);
    initial.block_number = 1;
    let head = db.commit_flat_v2(initial)?.visible.block;
    db.checkpoint_through(head.hash)?;
    let base = db.begin_branch(At::Head, BranchLimits::default())?;
    let start = Instant::now();
    for _ in 0..FORKS {
        drop(black_box(base.fork()));
    }
    eprintln!(
        "fork and drop: {:.1} ns/op",
        start.elapsed().as_nanos() as f64 / FORKS as f64
    );
    println!("prefix_accounts,candidates,full_us,shared_us,speedup");
    for n in [2, 8, 64, 256] {
        let prefix = edits(head, 2, n, 4);
        let prefix_tip = base.apply(&prefix)?.block();
        let mut suffixes = vec![];
        let mut merged = vec![];
        for id in 3..3 + CANDIDATES {
            let suffix = edits(prefix_tip, id, 2, 1);
            let mut whole = prefix.clone();
            whole.block_hash = suffix.block_hash;
            whole.accounts[..2].copy_from_slice(&suffix.accounts);
            for (entry, delta) in whole.storage.iter_mut().zip(&suffix.storage) {
                entry.1[0] = delta.1[0];
            }
            suffixes.push(suffix);
            merged.push(whole);
        }
        let full = || {
            merged
                .iter()
                .map(|u| base.apply(u).unwrap().state_root())
                .collect::<Vec<_>>()
        };
        let shared = || {
            let checkpoint = base.apply(&prefix).unwrap();
            suffixes
                .iter()
                .map(|u| checkpoint.fork().apply(u).unwrap().state_root())
                .collect::<Vec<_>>()
        };
        assert_eq!(full(), shared());
        let (mut a, mut b) = (vec![], vec![]);
        for round in 0..20 {
            let (x, y) = if round % 2 == 0 {
                (timed(full), timed(shared))
            } else {
                let y = timed(shared);
                (timed(full), y)
            };
            assert_eq!(x.1, y.1);
            a.push(x.0);
            b.push(y.0);
        }
        a.sort_unstable();
        b.sort_unstable();
        let first = (a[9] + a[10]) as f64 / 2000.;
        let second = (b[9] + b[10]) as f64 / 2000.;
        println!(
            "{n},{CANDIDATES},{first:.1},{second:.1},{:.2}",
            first / second
        );
    }
    assert_eq!(db.head_block(), head);
    Ok(())
}
