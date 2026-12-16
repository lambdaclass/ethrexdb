//! Paired Linux NVMe benchmark for storage reads and non-durable v2 updates.
//! Run from the repository root. The temporary v6 fixture lives under target/.
#![forbid(unsafe_code)]

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("storage_latency needs Linux io_uring and O_DIRECT");
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use ethrexdb::{
        AccountHash, AccountState, At, BulkConfig, Config, Database, EMPTY_KECCAK_HASH,
        EMPTY_TRIE_HASH, FlatBlockUpdate, IoUringDirectStore, Mithril, PageStore, SlotHash, U256,
        keccak256,
    };
    use std::{
        sync::{Arc, atomic::AtomicBool},
        time::Instant,
    };

    const OWNERS: u64 = 8192;
    const SLOTS: u64 = 8;
    const ROUNDS: usize = 120;
    const BATCH: u64 = 64;
    let dir = tempfile::tempdir_in("target")?;
    let filter = dir.path().join("test.sflt");
    let store = Arc::new(IoUringDirectStore::create_new(
        dir.path().join("test.db"),
        64,
        12,
    )?);
    let config = Config {
        cache_bytes: 16 << 20,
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
    let owner = |n: u64| AccountHash(keccak256(&n.to_be_bytes()));
    let slot = |n: u64| SlotHash(keccak256(&n.to_le_bytes()));
    let records = (0..OWNERS)
        .map(|i| {
            (
                owner(i),
                account,
                (0..SLOTS)
                    .map(|j| (slot(j), U256::from_u64(i * SLOTS + j + 1)))
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let (db, _, _) = Database::bulk_load_v6(
        store.clone(),
        config,
        1,
        keccak256(b"seed"),
        BulkConfig::default(),
        records,
    )?;
    db.set_leaf_admission_guard(false);
    db.build_leaf_directory()?;
    let stats =
        db.build_storage_filter_l3_hot_from_snapshot(64 << 20, 7, 2, &AtomicBool::new(false))?;
    println!(
        "owners={}/{} filter_bytes={} rounds={ROUNDS} batch={BATCH}",
        if stats.all_storage_mode {
            OWNERS as usize
        } else {
            stats.covered_contracts
        },
        OWNERS,
        stats.memory_bytes
    );
    assert!(stats.all_storage_mode || stats.covered_contracts == OWNERS as usize);
    assert_eq!(stats.covered_slots, OWNERS * SLOTS);
    assert!(db.save_storage_filter(&filter)?);
    let parent = db.begin_read(At::Head)?.block();
    for predict in [false, true] {
        for warm in [false, true] {
            for (shape, writes) in [
                ("present", false),
                ("absent", false),
                ("mixed", false),
                ("present", true),
                ("absent", true),
            ] {
                if predict && shape != "present" {
                    continue;
                }
                let mut model = Mithril::new(if predict { 63 << 20 } else { 0 });
                if predict {
                    assert!(model.history_bytes() > 0);
                }
                let mut samples = [Vec::new(), Vec::new()];
                for round in 0..ROUNDS {
                    let keys = (0..BATCH)
                        .map(|k| {
                            let i = ((round as u64 * BATCH + k) * 4051) % OWNERS;
                            let j = (i / 17) % SLOTS;
                            let absent = shape == "absent" || (shape == "mixed" && k % 2 == 0);
                            (
                                owner(i),
                                slot(if absent { j + SLOTS } else { j }),
                                (!absent).then(|| U256::from_u64(i * SLOTS + j + 1)),
                            )
                        })
                        .collect::<Vec<_>>();
                    if predict {
                        let snap = db.begin_read(At::Head)?;
                        for _ in 0..3 {
                            let mut train = model.begin_block(&snap, 0);
                            for transaction in keys.chunks(8) {
                                train.reset_transaction();
                                for &(a, s, _) in transaction {
                                    train.observe(a, s);
                                }
                            }
                        }
                    }
                    let mut root = None;
                    for arm in [round % 2, 1 - round % 2] {
                        if arm == 0 && !predict {
                            db.clear_storage_filter();
                        } else {
                            assert!(db.load_storage_filter(&filter)?.is_some());
                        }
                        db.clear_cache();
                        for pass in 0..=usize::from(warm) {
                            let snap = db.begin_read(At::Head)?;
                            assert_eq!(snap.block(), parent);
                            let update = writes.then(|| FlatBlockUpdate {
                                parent,
                                block_number: 2,
                                block_hash: keccak256(&(round as u64).to_be_bytes()),
                                accounts: vec![],
                                storage: keys
                                    .iter()
                                    .map(|&(a, s, _)| (a, vec![(s, Some(U256::from_u64(100_000)))]))
                                    .collect(),
                                wiped_storages: vec![],
                            });
                            let mut values = Vec::with_capacity(keys.len());
                            store.reset_stats();
                            let start = Instant::now();
                            let mut hints = (predict && arm == 1)
                                .then(|| model.begin_block(&snap, BATCH as usize));
                            for transaction in keys.chunks(8) {
                                if let Some(block) = &mut hints {
                                    block.reset_transaction();
                                }
                                for &(a, s, _) in transaction {
                                    if let Some(block) = &mut hints {
                                        block.observe(a, s);
                                    }
                                    values.push(snap.storage(a, s)?);
                                }
                            }
                            let early = hints
                                .as_ref()
                                .map_or(0, |h| h.stats().completed_before_request);
                            drop(hints);
                            let reads = start.elapsed();
                            let pages = store.stats().read_pages_completed;
                            let start = Instant::now();
                            let result = update.map(|u| db.commit_flat_v2(u)).transpose()?;
                            let apply = start.elapsed();
                            // Outside timing, isolate the next arm from outstanding I/O.
                            while model.outstanding_jobs() > 0 {
                                assert!(start.elapsed().as_secs() < 5);
                                std::thread::yield_now();
                            }
                            let total_pages = store.stats().read_pages_completed;
                            assert!(
                                values
                                    .iter()
                                    .eq(keys.iter().map(|(_, _, expected)| expected))
                            );
                            drop(snap);
                            if let Some(receipt) = result {
                                let actual = receipt.visible.block.state_root;
                                assert_ne!(actual, parent.state_root);
                                assert_eq!(*root.get_or_insert(actual), actual);
                                assert_eq!(db.rollback(1)?, parent);
                            }
                            if pass == usize::from(warm) {
                                samples[arm].push([
                                    reads.as_nanos(),
                                    apply.as_nanos(),
                                    (reads + apply).as_nanos(),
                                    pages as u128,
                                    total_pages as u128,
                                    early as u128,
                                ]);
                            }
                        }
                    }
                }
                let median = |arm: usize, col: usize| {
                    let mut v = samples[arm].iter().map(|s| s[col]).collect::<Vec<_>>();
                    v.sort_unstable();
                    (v[ROUNDS / 2 - 1] + v[ROUNDS / 2]) as f64 / 2.
                };
                let wins = samples[0]
                    .iter()
                    .zip(&samples[1])
                    .filter(|(a, b)| b[2] < a[2])
                    .count();
                let experiment = if predict { "mithril" } else { "filter" };
                print!("{experiment} warm={warm} writes={writes} {shape} wins={wins}/{ROUNDS}");
                for (col, label) in [
                    "read_us",
                    "apply_us",
                    "total_us",
                    "read_pages",
                    "total_pages",
                    "early",
                ]
                .iter()
                .enumerate()
                {
                    let scale = if col < 3 { 1000. } else { 1. };
                    print!(
                        " {label}={:.1}->{:.1}",
                        median(0, col) / scale,
                        median(1, col) / scale
                    );
                }
                for quantile in [95, 99] {
                    let tail = |arm: usize| {
                        let mut v = samples[arm].iter().map(|s| s[2]).collect::<Vec<_>>();
                        v.sort_unstable();
                        v[(ROUNDS * quantile).div_ceil(100) - 1] as f64 / 1000.
                    };
                    print!(" p{quantile}_us={:.1}->{:.1}", tail(0), tail(1));
                }
                println!();
            }
        }
    }
    Ok(())
}
