//! Compare warm point reads with the full cost of preparing, using and dropping a view.
//! Run with cargo run --release --locked --example prepared_reads.
//! Append `-- --pipeline` to compare scheduling across groups of accounts.
#![forbid(unsafe_code)]

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EthrexStateView,
    FaultInjectingMemoryStore, FlatBlockUpdate, SlotHash, U256, keccak256,
};
use std::{
    hint::black_box,
    sync::{Arc, atomic::AtomicBool, mpsc::sync_channel},
    thread,
    time::Instant,
};

struct Group<'a> {
    owners: &'a [AccountHash],
    keys: &'a [(AccountHash, SlotHash)],
    accounts: &'a [(AccountHash, Option<AccountState>)],
    slots: &'a [(AccountHash, SlotHash, Option<U256>)],
}

impl Group<'_> {
    fn prepare(&self, base: &EthrexStateView) -> ethrexdb::Result<EthrexStateView> {
        let budget = self.owners.len() + self.keys.len();
        Ok(base
            .prepare_reads(self.owners, self.keys, budget, &AtomicBool::new(false))?
            .expect("all hints fit and cancellation is disabled"))
    }
}

fn median_us(mut samples: Vec<u128>) -> f64 {
    samples.sort_unstable();
    let mid = samples.len() / 2;
    (samples[mid - 1] + samples[mid]) as f64 / 2000.0
}

fn pipeline(base: &EthrexStateView, all: Group<'_>) -> ethrexdb::Result<()> {
    const ARMS: [&str; 4] = ["direct", "bulk", "serial_groups", "pipeline"];
    println!("accounts_per_group,passes,arm,first_group_us,total_us");
    for size in [16, 32, 64] {
        // The fixture has eight slots per owner, including one absent slot.
        let groups: Vec<_> = (0..all.owners.len())
            .step_by(size)
            .map(|i| Group {
                owners: &all.owners[i..i + size],
                keys: &all.keys[i * 8..(i + size) * 8],
                accounts: &all.accounts[i..i + size],
                slots: &all.slots[i * 8..(i + size) * 8],
            })
            .collect();
        thread::scope(|scope| -> ethrexdb::Result<()> {
            // Keep a worker alive across trials. A rendezvous lets it prepare
            // just one group ahead while the consumer checks the current one.
            let (start, requests) = sync_channel::<()>(0);
            let (send, ready) = sync_channel(0);
            let work = &groups;
            scope.spawn(move || {
                for () in requests {
                    for group in work {
                        if send.send(group.prepare(base)).is_err() {
                            return;
                        }
                    }
                }
            });
            for passes in [1, 4, 8] {
                let mut first = [const { Vec::new() }; 4];
                let mut total = [const { Vec::new() }; 4];
                // Rotate each arm through every position, discarding one warm-up cycle.
                for round in 0..44 {
                    for position in 0..4 {
                        let arm = (position + round) % 4;
                        let now = Instant::now();
                        if arm == 3 {
                            start.send(()).unwrap();
                        }
                        let bulk = (arm == 1).then(|| all.prepare(base)).transpose()?;
                        let mut first_ns = 0;
                        for (i, group) in groups.iter().enumerate() {
                            let local = match arm {
                                2 => Some(group.prepare(base)?),
                                3 => Some(ready.recv().unwrap()?),
                                _ => None,
                            };
                            let view = local.as_ref().or(bulk.as_ref()).unwrap_or(base);
                            for _ in 0..passes {
                                assert!(
                                    black_box(view).matches_reads(group.accounts, group.slots)?
                                );
                            }
                            if i == 0 {
                                first_ns = now.elapsed().as_nanos();
                            }
                        }
                        drop(bulk);
                        let total_ns = now.elapsed().as_nanos();
                        if round >= 4 {
                            first[arm].push(first_ns);
                            total[arm].push(total_ns);
                        }
                    }
                }
                for ((arm, first), total) in ARMS.into_iter().zip(first).zip(total) {
                    println!(
                        "{size},{passes},{arm},{:.1},{:.1}",
                        median_us(first),
                        median_us(total)
                    );
                }
            }
            Ok(())
        })?;
    }
    Ok(())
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
    let mut update = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: keccak256(b"example"),
        accounts: vec![],
        storage: vec![],
        wiped_storages: vec![],
    };
    let mut owners = Vec::new();
    let mut keys = Vec::new();
    for i in 0..128u64 {
        let a = AccountHash(keccak256(&i.to_be_bytes()));
        owners.push(a);
        update.accounts.push((
            a,
            Some(AccountState {
                nonce: i,
                ..Default::default()
            }),
        ));
        let mut slots = Vec::new();
        for j in 0..8u64 {
            let slot = SlotHash(keccak256(&j.to_be_bytes()));
            keys.push((a, slot));
            // Include a known absence in every group.
            if j != 7 {
                slots.push((slot, Some(U256::from_u64(i * 8 + j + 1))));
            }
        }
        update.storage.push((a, slots));
    }
    let head = db.commit_flat_v2(update)?.visible.block;
    db.checkpoint_through(head.hash)?;
    let base = EthrexStateView::new(db.begin_read(At::Head)?);
    let accounts: Vec<_> = owners
        .iter()
        .map(|&a| (a, base.get_account_direct(a).unwrap()))
        .collect();
    let slots: Vec<_> = keys
        .iter()
        .map(|&(a, s)| (a, s, base.storage_at_hashed(a, s).unwrap()))
        .collect();
    if std::env::args().nth(1).as_deref() == Some("--pipeline") {
        pipeline(
            &base,
            Group {
                owners: &owners,
                keys: &keys,
                accounts: &accounts,
                slots: &slots,
            },
        )?;
        return Ok(());
    }
    let cancel = AtomicBool::new(false);
    let budget = owners.len() + keys.len();
    println!("passes,slot_coverage_pct,direct_us,prepared_including_build_us,speedup");
    for passes in [1, 2, 4, 8] {
        for pct in [50, 100] {
            let hints = &keys[..keys.len() * pct / 100];
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..40 {
                for arm in [round % 2, 1 - round % 2] {
                    let start = Instant::now();
                    let prepared = if arm == 1 {
                        Some(
                            base.prepare_reads(&owners, hints, budget, &cancel)?
                                .unwrap(),
                        )
                    } else {
                        None
                    };
                    let view = prepared.as_ref().unwrap_or(&base);
                    for _ in 0..passes {
                        assert!(black_box(view).matches_reads(&accounts, &slots)?);
                    }
                    drop(prepared);
                    samples[arm].push(start.elapsed().as_nanos());
                }
            }
            let [direct, prepared] = samples.map(median_us);
            println!(
                "{passes},{pct},{direct:.1},{prepared:.1},{:.2}",
                direct / prepared
            );
        }
    }
    Ok(())
}
