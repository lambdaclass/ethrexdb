#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, Config, Database, DbKey,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FlatBlockUpdate, NibblePath, PageStore, PathUpdate,
    PosixFileStore, SlotHash, StateDiff, U256, keccak256, verify_mpt_proof,
};
use ethrexdb::codec::{FlatAccountRow, FlatStorageRow};

#[cfg(target_os = "linux")]
use ethrexdb::IoUringDirectStore;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Posix,
    UringDirect,
    UringBuffered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Workload {
    MultiGet,
    PointGet,
    RandomWrite,
    BlockCommit,
    MerkleV2,
    GigagasV2,
    SessionV2,
    DeepD6V2,
    V3VsV2,
    V4VsV3,
    V7VsV6,
    M14,
}

#[derive(Clone, Debug)]
struct Args {
    backend: Backend,
    workload: Workload,
    seed: u64,
    cache_bytes: usize,
    row_cache_bytes: usize,
    owner_gen_cache_bytes: usize,
    pin_upper_branches: bool,
    hot_pct: usize,
    queue_depth: usize,
    workers: usize,
    readers: usize,
    num_accounts: usize,
    num_slots: usize,
    batch_size: usize,
    batches: usize,
    cold: bool,
    warm_upper: bool,
    cold_leaves: bool,
    blocks: usize,
    slots_per_block: usize,
    db_path: Option<PathBuf>,
    reuse_db: bool,
    bulk_load: bool,
    target_fill: f64,
    async_checkpoint: bool,
    checkpoint_lag: usize,
    max_pending_sealed: usize,
    warm_cache: bool,
    json: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            backend: Backend::Posix,
            workload: Workload::MultiGet,
            seed: 42,
            cache_bytes: 64 * 1024 * 1024,
            row_cache_bytes: 0,
            owner_gen_cache_bytes: 0,
            pin_upper_branches: true,
            hot_pct: 0,
            queue_depth: 512,
            workers: 1,
            readers: 1,
            num_accounts: 50_000,
            num_slots: 200_000,
            batch_size: 64,
            batches: 200,
            cold: false,
            warm_upper: false,
            cold_leaves: false,
            blocks: 50,
            slots_per_block: 1000,
            db_path: None,
            reuse_db: false,
            bulk_load: true,
            target_fill: 0.88,
            async_checkpoint: false,
            checkpoint_lag: 4,
            max_pending_sealed: 32,
            warm_cache: false,
            json: false,
        }
    }
}

fn parse_args() -> Args {
    let mut args = Args::default();
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        let key = raw[i].as_str();
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            raw.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value for {key}"))
        };
        match key {
            "--backend" => {
                args.backend = match next(&mut i).as_str() {
                    "posix" => Backend::Posix,
                    "uring-direct" => Backend::UringDirect,
                    "uring-buffered" => Backend::UringBuffered,
                    other => panic!("unknown backend: {other}"),
                };
            }
            "--workload" => {
                args.workload = match next(&mut i).as_str() {
                    "multiget" => Workload::MultiGet,
                    "point-get" => Workload::PointGet,
                    "random-write" => Workload::RandomWrite,
                    "block-commit" => Workload::BlockCommit,
                    "merkle-v2" => Workload::MerkleV2,
                    "gigagas-v2" => Workload::GigagasV2,
                    "session-v2" => Workload::SessionV2,
                    "deep-d6-v2" => Workload::DeepD6V2,
                    "v3-vs-v2" => Workload::V3VsV2,
                    "v4-vs-v3" | "v5-vs-v4" | "v6-vs-v5" => Workload::V4VsV3,
                    "v7-vs-v6" => Workload::V7VsV6,
                    "m14" => Workload::M14,
                    other => panic!("unknown workload: {other}"),
                };
            }
            "--seed" => args.seed = next(&mut i).parse().unwrap(),
            "--cache-bytes" => args.cache_bytes = next(&mut i).parse().unwrap(),
            "--row-cache-bytes" => args.row_cache_bytes = next(&mut i).parse().unwrap(),
            "--owner-gen-bytes" => args.owner_gen_cache_bytes = next(&mut i).parse().unwrap(),
            "--no-pin-upper" => args.pin_upper_branches = false,
            "--hot-pct" => args.hot_pct = next(&mut i).parse().unwrap(),
            "--queue-depth" => args.queue_depth = next(&mut i).parse().unwrap(),
            "--workers" => args.workers = next(&mut i).parse().unwrap(),
            "--readers" => args.readers = next(&mut i).parse().unwrap(),
            "--num-accounts" => args.num_accounts = next(&mut i).parse().unwrap(),
            "--num-slots" => args.num_slots = next(&mut i).parse().unwrap(),
            "--batch-size" => args.batch_size = next(&mut i).parse().unwrap(),
            "--batches" => args.batches = next(&mut i).parse().unwrap(),
            "--cold" => args.cold = true,
            "--warm-upper" => args.warm_upper = true,
            "--cold-leaves" => args.cold_leaves = true,
            "--blocks" => args.blocks = next(&mut i).parse().unwrap(),
            "--slots-per-block" => args.slots_per_block = next(&mut i).parse().unwrap(),
            "--db-path" => args.db_path = Some(PathBuf::from(next(&mut i))),
            "--reuse-db" => args.reuse_db = true,
            "--bulk-load" => args.bulk_load = true,
            "--no-bulk-load" => args.bulk_load = false,
            "--target-fill" => args.target_fill = next(&mut i).parse().unwrap(),
            "--async-checkpoint" => args.async_checkpoint = true,
            "--sync-checkpoint" => args.async_checkpoint = false,
            "--checkpoint-lag" => args.checkpoint_lag = next(&mut i).parse().unwrap(),
            "--max-pending-sealed" => args.max_pending_sealed = next(&mut i).parse().unwrap(),
            "--warm-cache" => args.warm_cache = true,
            "--json" => args.json = true,
            "--help" | "-h" => {
                println!(
                    "ethrexdb-bench [--backend posix|uring-direct] [--workload multiget|random-write|block-commit]\n\
                     [--seed N] [--cache-bytes N] [--queue-depth N] [--workers N] [--readers N]\n\
                     [--num-accounts N] [--num-slots N] [--batch-size N] [--batches N] [--cold] [--warm-upper]\n\
                     [--blocks N] [--slots-per-block N] [--db-path PATH] [--reuse-db] [--json]"
                );
                std::process::exit(0);
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }
    args
}

/// Fast deterministic SplitMix64 PRNG.
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

#[inline]
fn acct_key(idx: usize) -> AccountHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&(idx as u64).to_le_bytes());
    buf[8..16].copy_from_slice(b"ETHRXACT");
    AccountHash(keccak256(&buf))
}

#[inline]
fn slot_key(acct_idx: usize, slot_idx: usize) -> SlotHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&(acct_idx as u64).to_le_bytes());
    buf[8..16].copy_from_slice(&(slot_idx as u64).to_le_bytes());
    SlotHash(keccak256(&buf))
}

fn open_store(
    backend: Backend,
    path: &Path,
    create_new: bool,
    queue_depth: usize,
    workers: usize,
) -> Arc<dyn PageStore> {
    match backend {
        Backend::Posix => {
            if create_new {
                Arc::new(PosixFileStore::create_new(path).expect("create POSIX store"))
            } else {
                Arc::new(PosixFileStore::open(path).expect("open POSIX store"))
            }
        }
        Backend::UringDirect | Backend::UringBuffered => {
            let direct_io = matches!(backend, Backend::UringDirect);
            #[cfg(target_os = "linux")]
            {
                if create_new {
                    Arc::new(
                        IoUringDirectStore::create_new_with_options(
                            path,
                            queue_depth,
                            workers,
                            direct_io,
                        )
                        .expect("create IoUringDirectStore"),
                    )
                } else {
                    Arc::new(
                        IoUringDirectStore::open_with_options(
                            path,
                            queue_depth,
                            workers,
                            direct_io,
                        )
                        .expect("open IoUringDirectStore"),
                    )
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (queue_depth, workers, create_new, direct_io);
                panic!("io_uring backend is only supported on Linux");
            }
        }
    }
}

fn populate_database(path: &Path, args: &Args) -> Database {
    if path.exists() {
        std::fs::remove_file(path).expect("remove old db file");
    }
    let store = open_store(
        args.backend,
        path,
        true,
        args.queue_depth,
        args.workers,
    );
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"ethrexdb-bench-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    let cfg = Config {
        cache_bytes: args.cache_bytes,
        row_cache_bytes: args.row_cache_bytes,
        owner_gen_cache_bytes: args.owner_gen_cache_bytes,
        hot_subtree_cache_bytes: 0,
        hot_subtree_cache_env_override: true,
        storage_row_cache_bytes: None,
        pin_upper_branches: args.pin_upper_branches,
        preallocate_page_frames: args.cache_bytes >= 512 * 1024 * 1024,
        ring_capacity: 64,
        overlay_budget_bytes: 512 * 1024 * 1024,
        auto_checkpoint: args.async_checkpoint,
        async_checkpoint: args.async_checkpoint,
        checkpoint_lag: Some(args.checkpoint_lag),
        max_pending_sealed: args.max_pending_sealed,
        exec_spec_worker_cap: None,
    };

    if args.bulk_load {
        let mut entries: Vec<(DbKey, Vec<u8>)> =
            Vec::with_capacity(args.num_accounts + args.num_slots);
        let slots_per_acct = args
            .num_slots
            .checked_div(args.num_accounts)
            .map_or(0, |v| v.max(1));
        let mut remaining = args.num_slots;
        for a in 0..args.num_accounts {
            let acct = acct_key(a);
            let st = AccountState {
                nonce: (a as u64) + 1,
                balance: U256::from_u64(((a as u64) + 1) * 1_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            entries.push((
                DbKey::flat_account(acct),
                FlatAccountRow {
                    storage_generation: 1,
                    account: st,
                }
                .encode(),
            ));
            let take = remaining.min(slots_per_acct);
            for s in 0..take {
                let val = U256::from_u64(((a * 1009 + s + 1) as u64) | 1);
                entries.push((
                    DbKey::flat_storage(acct, slot_key(a, s)),
                    FlatStorageRow {
                        storage_generation: 1,
                        value: val,
                    }
                    .encode()
                    .unwrap(),
                ));
            }
            remaining -= take;
        }
        entries.sort_unstable_by_key(|(ka, _)| *ka);
        let (db, _stats) = Database::bulk_load(
            store,
            cfg,
            genesis,
            BulkConfig::with_fill(args.target_fill),
            entries.into_iter().map(Ok::<_, BulkError>),
        )
        .expect("bulk load populated db");
        return db;
    }

    let mut state_updates = Vec::with_capacity(args.num_accounts);
    for a in 0..args.num_accounts {
        state_updates.push(PathUpdate::FlatAccount {
            account: acct_key(a),
            state: Some(AccountState {
                nonce: (a as u64) + 1,
                balance: U256::from_u64(((a as u64) + 1) * 1_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        });
    }

    let mut storage_map: Vec<(AccountHash, Vec<PathUpdate>)> = Vec::new();
    if args.num_accounts > 0 && args.num_slots > 0 {
        let slots_per_acct = (args.num_slots / args.num_accounts).max(1);
        let mut remaining = args.num_slots;
        for a in 0..args.num_accounts {
            if remaining == 0 {
                break;
            }
            let take = remaining.min(slots_per_acct);
            let mut ups = Vec::with_capacity(take);
            for s in 0..take {
                ups.push(PathUpdate::FlatStorage {
                    slot: slot_key(a, s),
                    value: Some(U256::from_u64(((a * 1009 + s + 1) as u64) | 1)),
                });
            }
            storage_map.push((acct_key(a), ups));
            remaining -= take;
        }
    }

    let init_diff = StateDiff {
        parent: genesis,
        block: genesis,
        state_updates,
        storage_updates: storage_map,
        wiped_storages: Vec::new(),
    };

    Database::create(store, cfg, genesis, Some(init_diff)).expect("create populated db")
}

fn percentile_us(sorted: &[u64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)] as f64 / 1_000.0
}

fn peak_rss_kib() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:")
                    && let Some(tok) = rest.split_whitespace().next()
                    && let Ok(v) = tok.parse::<u64>()
                {
                    return v;
                }
            }
        }
    }
    0
}

fn main() {
    let args = parse_args();
    let db_path = args.db_path.clone().unwrap_or_else(|| {
        PathBuf::from(format!("/tmp/ethrexdb-bench-{}.db", std::process::id()))
    });
    let cleanup = args.db_path.is_none();

    if args.workload == Workload::MerkleV2 {
        run_merkle_v2(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }
    if args.workload == Workload::GigagasV2 {
        run_gigagas_v2(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }
    if args.workload == Workload::SessionV2 {
        run_session_v2(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }
    if args.workload == Workload::DeepD6V2 {
        run_deep_d6_v2(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }
    if args.workload == Workload::V3VsV2 {
        run_v3_vs_v2(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }
    if args.workload == Workload::V4VsV3 {
        run_v4_vs_v3(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }
    if args.workload == Workload::V7VsV6 {
        run_v7_vs_v6(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }
    if args.workload == Workload::M14 {
        run_m14(&db_path, &args);
        if cleanup {
            let _ = std::fs::remove_file(&db_path);
        }
        return;
    }

    let t_setup = Instant::now();
    let db = if args.reuse_db && db_path.exists() {
        let store = open_store(
            args.backend,
            &db_path,
            false,
            args.queue_depth,
            args.workers,
        );
        let cfg = Config {
            cache_bytes: args.cache_bytes,
            row_cache_bytes: args.row_cache_bytes,
            owner_gen_cache_bytes: args.owner_gen_cache_bytes,
            hot_subtree_cache_bytes: 0,
        hot_subtree_cache_env_override: true,
            storage_row_cache_bytes: None,
            pin_upper_branches: args.pin_upper_branches,
            preallocate_page_frames: args.cache_bytes >= 512 * 1024 * 1024,
            ring_capacity: 64,
            overlay_budget_bytes: 512 * 1024 * 1024,
            auto_checkpoint: args.async_checkpoint,
            async_checkpoint: args.async_checkpoint,
            checkpoint_lag: Some(args.checkpoint_lag),
            max_pending_sealed: args.max_pending_sealed,
            exec_spec_worker_cap: None,
        };
        Database::open(store, cfg).expect("open existing db")
    } else {
        populate_database(&db_path, &args)
    };
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;
    let tree_stats = db.tree_stats().expect("tree stats");

    match args.workload {
        Workload::MultiGet => run_multiget(&db, &args, tree_stats, setup_ms),
        Workload::PointGet => run_point_get(&db, &args, tree_stats, setup_ms),
        Workload::RandomWrite => run_random_write(&db, &args, tree_stats, setup_ms),
        Workload::BlockCommit => run_block_commit(&db, &args, tree_stats, setup_ms),
        Workload::MerkleV2
        | Workload::GigagasV2
        | Workload::SessionV2
        | Workload::DeepD6V2
        | Workload::V3VsV2
        | Workload::V4VsV3
        | Workload::V7VsV6
        | Workload::M14 => {
            unreachable!()
        }
    }

    drop(db);
    if cleanup {
        let _ = std::fs::remove_file(&db_path);
    }
}

fn run_multiget(db: &Database, args: &Args, tree_stats: ethrexdb::TreeStats, setup_ms: f64) {
    let mut rng = Rng64::new(args.seed);
    let slots_per_acct = args
        .num_slots
        .checked_div(args.num_accounts)
        .map_or(1, |v| v.max(1));

    let num_readers = args.readers.max(1);
    let hot_accts = (args.num_accounts / 50).max(1); // 2% hot working set when `--hot-pct > 0`

    // Pre-generate per-reader deterministic storage batch queries.
    let mut reader_batches: Vec<Vec<Vec<(AccountHash, SlotHash)>>> =
        Vec::with_capacity(num_readers);
    for r in 0..num_readers {
        let mut trng = Rng64::new(args.seed.wrapping_add((r as u64).wrapping_mul(0x9e37_79b9)));
        let mut batches: Vec<Vec<(AccountHash, SlotHash)>> = Vec::with_capacity(args.batches);
        for _ in 0..args.batches {
            let mut q = Vec::with_capacity(args.batch_size);
            for _ in 0..args.batch_size {
                let a = if args.hot_pct > 0 && trng.gen_range(100) < args.hot_pct {
                    trng.gen_range(hot_accts)
                } else {
                    trng.gen_range(args.num_accounts.max(1))
                };
                let s = trng.gen_range(slots_per_acct);
                q.push((acct_key(a), slot_key(a, s)));
            }
            batches.push(q);
        }
        reader_batches.push(batches);
    }
    let _ = &mut rng;

    if args.warm_upper {
        // Warm branch levels by doing a small scan of keys distributed across the keyspace
        let snap = db.begin_read(At::Head).unwrap();
        let warm_q: Vec<(AccountHash, SlotHash)> = (0..256)
            .map(|i| {
                let a = (i * 997) % args.num_accounts.max(1);
                (acct_key(a), slot_key(a, 0))
            })
            .collect();
        let _ = snap.multi_get_storage(&warm_q);
        if args.cold_leaves {
            let _ = db.advise_dontneed();
        }
    }

    if args.cold {
        db.clear_cache();
        let _ = db.advise_dontneed();
    }
    db.reset_io_stats();

    let mut latencies_ns = Vec::with_capacity(args.batches * num_readers);
    let mut total_rounds = 0u64;
    let mut min_rounds = u64::MAX;
    let mut max_rounds = 0u64;
    let mut total_pages_fetched = 0u64;
    let mut total_hits = 0u64;
    let mut total_misses = 0u64;
    let mut found_count = 0usize;

    let wall_start = Instant::now();
    if num_readers == 1 {
        let snap = db.begin_read(At::Head).unwrap();
        for q in &reader_batches[0] {
            if args.cold {
                db.clear_cache();
                let _ = db.advise_dontneed();
            } else if args.cold_leaves {
                let _ = db.advise_dontneed();
            }
            let t0 = Instant::now();
            let (res, tstats) = snap.multi_get_storage_with_stats(q);
            let dt = t0.elapsed().as_nanos() as u64;
            latencies_ns.push(dt);
            total_rounds += tstats.dependent_rounds;
            min_rounds = min_rounds.min(tstats.dependent_rounds);
            max_rounds = max_rounds.max(tstats.dependent_rounds);
            total_pages_fetched += tstats.pages_fetched;
            total_hits += tstats.cache_hits;
            total_misses += tstats.cache_misses;
            found_count += res.iter().filter(|r| matches!(r, Ok(Some(_)))).count();
        }
    } else {
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_readers);
            for batches in &reader_batches {
                handles.push(s.spawn(move || {
                    let snap = db.begin_read(At::Head).unwrap();
                    let mut lats = Vec::with_capacity(batches.len());
                    let mut rounds = 0u64;
                    let mut rmin = u64::MAX;
                    let mut rmax = 0u64;
                    let mut pf = 0u64;
                    let mut hits = 0u64;
                    let mut misses = 0u64;
                    let mut found = 0usize;
                    for q in batches {
                        let t0 = Instant::now();
                        let (res, tstats) = snap.multi_get_storage_with_stats(q);
                        lats.push(t0.elapsed().as_nanos() as u64);
                        rounds += tstats.dependent_rounds;
                        rmin = rmin.min(tstats.dependent_rounds);
                        rmax = rmax.max(tstats.dependent_rounds);
                        pf += tstats.pages_fetched;
                        hits += tstats.cache_hits;
                        misses += tstats.cache_misses;
                        found += res.iter().filter(|r| matches!(r, Ok(Some(_)))).count();
                    }
                    (lats, rounds, rmin, rmax, pf, hits, misses, found)
                }));
            }
            for h in handles {
                let (lats, rounds, rmin, rmax, pf, hits, misses, found) = h.join().unwrap();
                latencies_ns.extend(lats);
                total_rounds += rounds;
                min_rounds = min_rounds.min(rmin);
                max_rounds = max_rounds.max(rmax);
                total_pages_fetched += pf;
                total_hits += hits;
                total_misses += misses;
                found_count += found;
            }
        });
    }
    let wall_s = wall_start.elapsed().as_secs_f64();
    let io = db.io_stats();
    let cstats = db.cache_stats();

    latencies_ns.sort_unstable();
    let p50 = percentile_us(&latencies_ns, 0.50);
    let p95 = percentile_us(&latencies_ns, 0.95);
    let p99 = percentile_us(&latencies_ns, 0.99);
    let avg_us =
        (latencies_ns.iter().sum::<u64>() as f64) / (latencies_ns.len().max(1) as f64) / 1_000.0;
    let total_batches = args.batches * num_readers;
    let total_keys = total_batches * args.batch_size;
    let keys_per_sec = total_keys as f64 / wall_s;
    let avg_rounds = total_rounds as f64 / total_batches.max(1) as f64;
    let avg_pages = total_pages_fetched as f64 / total_batches.max(1) as f64;
    let sqes_per_enter = if io.uring_enters > 0 {
        io.uring_sqes_submitted as f64 / io.uring_enters as f64
    } else {
        0.0
    };
    let rss_kib = peak_rss_kib();

    if args.json {
        println!(
            "{{\"workload\":\"multiget\",\"backend\":\"{:?}\",\"batch_size\":{},\"batches\":{},\"cold\":{},\"warm_upper\":{},\"cache_bytes\":{},\"queue_depth\":{},\"setup_ms\":{:.2},\"p50_us\":{:.2},\"p95_us\":{:.2},\"p99_us\":{:.2},\"avg_us\":{:.2},\"keys_per_sec\":{:.1},\"found\":{},\"rounds_avg\":{:.2},\"rounds_min\":{},\"rounds_max\":{},\"pages_per_batch\":{:.2},\"read_calls\":{},\"uring_enters\":{},\"uring_sqes\":{},\"sqes_per_enter\":{:.2},\"cache_hits\":{},\"cache_misses\":{},\"read_bytes\":{},\"tree_height\":{},\"leaf_pages\":{},\"branch_pages\":{},\"total_entries\":{},\"fill_factor\":{:.4},\"peak_rss_kib\":{}}}",
            args.backend,
            args.batch_size,
            args.batches,
            args.cold,
            args.warm_upper,
            args.cache_bytes,
            args.queue_depth,
            setup_ms,
            p50,
            p95,
            p99,
            avg_us,
            keys_per_sec,
            found_count,
            avg_rounds,
            min_rounds,
            max_rounds,
            avg_pages,
            io.read_calls,
            io.uring_enters,
            io.uring_sqes_submitted,
            sqes_per_enter,
            total_hits,
            total_misses,
            io.read_bytes,
            tree_stats.height,
            tree_stats.leaf_pages,
            tree_stats.branch_pages,
            tree_stats.total_entries,
            tree_stats.avg_fill_factor,
            rss_kib
        );
    } else {
        println!(
            "MultiGet-{} [{:?}] cold={} warm_upper={} cache={}B | p50={:.1}us p95={:.1}us p99={:.1}us avg={:.1}us | {:.0} keys/s | rounds={:.2} [{},{}] | pages/batch={:.1} | uring_enters={} sqes/enter={:.1} | tree H={} leaves={} fill={:.1}% | hits={} misses={} | RSS={} KiB (found={}/{})",
            args.batch_size,
            args.backend,
            args.cold,
            args.warm_upper,
            cstats.budget_bytes,
            p50,
            p95,
            p99,
            avg_us,
            keys_per_sec,
            avg_rounds,
            min_rounds,
            max_rounds,
            avg_pages,
            io.uring_enters,
            sqes_per_enter,
            tree_stats.height,
            tree_stats.leaf_pages,
            tree_stats.avg_fill_factor * 100.0,
            total_hits,
            total_misses,
            rss_kib,
            found_count,
            total_keys,
        );
    }
}

fn run_block_commit(db: &Database, args: &Args, initial_stats: ethrexdb::TreeStats, setup_ms: f64) {
    let mut rng = Rng64::new(args.seed ^ 0xbeef);
    let slots_per_acct = args
        .num_slots
        .checked_div(args.num_accounts)
        .map_or(1, |v| v.max(1));

    db.reset_io_stats();
    let mut parent = db.head_block();
    let mut publish_ns = Vec::with_capacity(args.blocks);
    let mut ckpt_ns = Vec::with_capacity(args.blocks);
    let mut logical_bytes = 0u64;
    let mut total_splits = 0u64;
    let mut total_merges = 0u64;
    let mut total_dirty_pages = 0u64;

    let wall_start = Instant::now();
    for b in 1..=args.blocks {
        let mut state_updates = Vec::new();
        let mut storage_updates = Vec::new();
        let accts_touched = (args.slots_per_block / 4).max(1);
        for i in 0..accts_touched {
            let a_idx = rng.gen_range(args.num_accounts.max(1));
            let a = acct_key(a_idx);
            state_updates.push(PathUpdate::FlatAccount {
                account: a,
                state: Some(AccountState {
                    nonce: (b as u64) * 1000 + i as u64,
                    balance: U256::from_u64(((b * 97 + i + 1) as u64) * 1000),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            });
            logical_bytes += 48;

            let slots_here = (args.slots_per_block / accts_touched).max(1);
            let mut supds = Vec::with_capacity(slots_here);
            for _ in 0..slots_here {
                let s_idx = rng.gen_range(slots_per_acct + 16);
                let val = U256::from_u64(rng.next_u64() | 1);
                supds.push(PathUpdate::FlatStorage {
                    slot: slot_key(a_idx, s_idx),
                    value: Some(val),
                });
                logical_bytes += 80;
            }
            storage_updates.push((a, supds));
        }

        let num = parent.number + 1;
        let block = BlockId {
            number: num,
            hash: keccak256(&num.to_le_bytes()),
            state_root: keccak256(&(num ^ 0x1234).to_le_bytes()),
        };
        let diff = StateDiff {
            parent,
            block,
            state_updates,
            storage_updates,
            wiped_storages: Vec::new(),
        };

        if args.warm_cache {
            // Mirror real Ethereum execution: EVM reads touched accounts into S3FifoPageCache
            // before calling commit_block at the end of engine_newPayload!
            let touched: Vec<AccountHash> = diff
                .state_updates
                .iter()
                .filter_map(|u| match u {
                    PathUpdate::FlatAccount { account, .. } => Some(*account),
                    _ => None,
                })
                .collect();
            let snap = db.begin_read(At::Head).expect("begin_read warm");
            let _ = snap.multi_get_accounts(&touched);
        }

        let t0 = Instant::now();
        db.commit_block(diff).expect("commit block");
        publish_ns.push(t0.elapsed().as_nanos() as u64);

        if !args.async_checkpoint {
            let t1 = Instant::now();
            db.checkpoint_through(block.hash).expect("checkpoint block");
            ckpt_ns.push(t1.elapsed().as_nanos() as u64);

            let mm = db.last_mutation_metrics();
            total_splits += mm.data_splits + mm.branch_splits;
            total_merges += mm.merges;
            total_dirty_pages += mm.dirty_pages;
        }
        parent = block;
    }
    let commit_wall_s = wall_start.elapsed().as_secs_f64();
    let final_drain_ms = if args.async_checkpoint {
        let td = Instant::now();
        db.checkpoint_through(parent.hash)
            .expect("final async checkpoint drain");
        let mm = db.last_mutation_metrics();
        total_splits += mm.data_splits + mm.branch_splits;
        total_merges += mm.merges;
        total_dirty_pages += mm.dirty_pages;
        td.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };
    let wall_s = wall_start.elapsed().as_secs_f64();
    let total_ckpts = db.total_checkpoints();
    let io = db.io_stats();
    let final_stats = db.tree_stats().expect("final tree stats");

    publish_ns.sort_unstable();
    ckpt_ns.sort_unstable();
    let pub_p50 = percentile_us(&publish_ns, 0.50);
    let pub_p95 = percentile_us(&publish_ns, 0.95);
    let pub_p99 = percentile_us(&publish_ns, 0.99);
    let ckpt_p50 = percentile_us(&ckpt_ns, 0.50);
    let ckpt_p95 = percentile_us(&ckpt_ns, 0.95);
    let ckpt_p99 = percentile_us(&ckpt_ns, 0.99);
    let blocks_per_sec = args.blocks as f64 / wall_s;
    let commit_blocks_per_sec = args.blocks as f64 / commit_wall_s;
    let write_amp = if logical_bytes > 0 {
        io.write_bytes as f64 / logical_bytes as f64
    } else {
        0.0
    };
    let sync_avg_us = if io.sync_calls > 0 {
        (io.sync_total_ns as f64 / io.sync_calls as f64) / 1_000.0
    } else {
        0.0
    };
    let rss_kib = peak_rss_kib();

    if args.json {
        println!(
            "{{\"workload\":\"block-commit\",\"backend\":\"{:?}\",\"async_checkpoint\":{},\"checkpoint_lag\":{},\"blocks\":{},\"slots_per_block\":{},\"setup_ms\":{:.2},\"publish_p50_us\":{:.2},\"publish_p95_us\":{:.2},\"publish_p99_us\":{:.2},\"checkpoint_p50_us\":{:.2},\"checkpoint_p95_us\":{:.2},\"checkpoint_p99_us\":{:.2},\"commit_blocks_per_sec\":{:.2},\"blocks_per_sec\":{:.2},\"final_drain_ms\":{:.2},\"total_checkpoints\":{},\"logical_bytes\":{},\"write_bytes\":{},\"write_amp\":{:.2},\"sync_calls\":{},\"sync_avg_us\":{:.2},\"dirty_pages\":{},\"splits\":{},\"merges\":{},\"tree_height_start\":{},\"tree_height_end\":{},\"fill_factor\":{:.4},\"peak_rss_kib\":{}}}",
            args.backend,
            args.async_checkpoint,
            args.checkpoint_lag,
            args.blocks,
            args.slots_per_block,
            setup_ms,
            pub_p50,
            pub_p95,
            pub_p99,
            ckpt_p50,
            ckpt_p95,
            ckpt_p99,
            commit_blocks_per_sec,
            blocks_per_sec,
            final_drain_ms,
            total_ckpts,
            logical_bytes,
            io.write_bytes,
            write_amp,
            io.sync_calls,
            sync_avg_us,
            total_dirty_pages,
            total_splits,
            total_merges,
            initial_stats.height,
            final_stats.height,
            final_stats.avg_fill_factor,
            rss_kib
        );
    } else {
        println!(
            "BlockCommit ({} slots/blk x {} blks, async={} lag={}) [{:?}] | publish p50={:.1}us p95={:.1}us p99={:.1}us | durable ckpt p50={:.1}us p95={:.1}us p99={:.1}us | commit={:.1} blk/s durable={:.1} blk/s (ckpts={}, drain={:.1}ms) | write_amp={:.2}x ({} MiB) | sync_avg={:.1}us | H={} fill={:.1}% | RSS={} KiB",
            args.slots_per_block,
            args.blocks,
            args.async_checkpoint,
            args.checkpoint_lag,
            args.backend,
            pub_p50,
            pub_p95,
            pub_p99,
            ckpt_p50,
            ckpt_p95,
            ckpt_p99,
            commit_blocks_per_sec,
            blocks_per_sec,
            total_ckpts,
            final_drain_ms,
            write_amp,
            io.write_bytes / (1024 * 1024),
            sync_avg_us,
            final_stats.height,
            final_stats.avg_fill_factor * 100.0,
            rss_kib,
        );
    }
}

fn run_random_write(db: &Database, args: &Args, initial_stats: ethrexdb::TreeStats, setup_ms: f64) {
    // RandomWrite exercises uniform + skewed updates + deletes and reports write amp, splits/merges, fill.
    let mut rng = Rng64::new(args.seed ^ 0x5555);
    let slots_per_acct = args
        .num_slots
        .checked_div(args.num_accounts)
        .map_or(1, |v| v.max(1));

    db.reset_io_stats();
    let mut parent = db.head_block();
    let mut logical_bytes = 0u64;
    let mut total_splits = 0u64;
    let mut total_merges = 0u64;
    let mut total_dirty = 0u64;
    let mut ckpt_ns = Vec::with_capacity(args.blocks);

    let wall_start = Instant::now();
    for _b in 1..=args.blocks {
        let mut storage_updates = Vec::new();
        for _ in 0..args.slots_per_block {
            // 50% hot skewed accounts (first 1%), 50% uniform across all accounts
            let a_idx = if (rng.next_u64() & 1) == 0 {
                rng.gen_range((args.num_accounts / 100).max(1))
            } else {
                rng.gen_range(args.num_accounts.max(1))
            };
            let s_idx = rng.gen_range(slots_per_acct + 8);
            let is_delete = rng.next_u64().is_multiple_of(10);
            let val = if is_delete {
                None
            } else {
                Some(U256::from_u64(rng.next_u64() | 1))
            };
            storage_updates.push((acct_key(a_idx), vec![PathUpdate::FlatStorage { slot: slot_key(a_idx, s_idx), value: val }]));
            logical_bytes += if is_delete { 64 } else { 80 };
        }
        let num = parent.number + 1;
        let block = BlockId {
            number: num,
            hash: keccak256(&(num + 999_999).to_le_bytes()),
            state_root: keccak256(&(num ^ 0x9999).to_le_bytes()),
        };
        db.commit_block(StateDiff {
            parent,
            block,
            state_updates: Vec::new(),
            storage_updates,
            wiped_storages: Vec::new(),
        })
        .unwrap();
        let t0 = Instant::now();
        db.checkpoint_through(block.hash).unwrap();
        ckpt_ns.push(t0.elapsed().as_nanos() as u64);
        let mm = db.last_mutation_metrics();
        total_splits += mm.data_splits + mm.branch_splits;
        total_merges += mm.merges;
        total_dirty += mm.dirty_pages;
        parent = block;
    }
    let wall_s = wall_start.elapsed().as_secs_f64();
    let io = db.io_stats();
    let final_stats = db.tree_stats().unwrap();
    ckpt_ns.sort_unstable();
    let write_amp = if logical_bytes > 0 {
        io.write_bytes as f64 / logical_bytes as f64
    } else {
        0.0
    };
    let ops_per_sec = (args.blocks * args.slots_per_block) as f64 / wall_s;
    let rss_kib = peak_rss_kib();

    if args.json {
        println!(
            "{{\"workload\":\"random-write\",\"backend\":\"{:?}\",\"batches\":{},\"ops_per_batch\":{},\"setup_ms\":{:.2},\"p50_us\":{:.2},\"p95_us\":{:.2},\"p99_us\":{:.2},\"ops_per_sec\":{:.1},\"logical_bytes\":{},\"write_bytes\":{},\"write_amp\":{:.2},\"dirty_pages\":{},\"splits\":{},\"merges\":{},\"tree_height_start\":{},\"tree_height_end\":{},\"fill_factor\":{:.4},\"peak_rss_kib\":{}}}",
            args.backend,
            args.blocks,
            args.slots_per_block,
            setup_ms,
            percentile_us(&ckpt_ns, 0.50),
            percentile_us(&ckpt_ns, 0.95),
            percentile_us(&ckpt_ns, 0.99),
            ops_per_sec,
            logical_bytes,
            io.write_bytes,
            write_amp,
            total_dirty,
            total_splits,
            total_merges,
            initial_stats.height,
            final_stats.height,
            final_stats.avg_fill_factor,
            rss_kib,
        );
    } else {
        println!(
            "RandomWrite ({} ops x {}) [{:?}] | p50={:.1}us p99={:.1}us | {:.0} ops/s | write_amp={:.2}x | dirty_pages={} splits={} merges={} | H={} fill={:.1}% | RSS={} KiB",
            args.slots_per_block,
            args.blocks,
            args.backend,
            percentile_us(&ckpt_ns, 0.50),
            percentile_us(&ckpt_ns, 0.99),
            ops_per_sec,
            write_amp,
            total_dirty,
            total_splits,
            total_merges,
            final_stats.height,
            final_stats.avg_fill_factor * 100.0,
            rss_kib,
        );
    }
}

/// Single-key `ethrex` `exec`-style point-read benchmark (simulating ~160k individual `storage()`,
/// `account()`, `trie_db_get()`, and zero-copy `trie_db_get_with()` calls per block).
fn run_point_get(db: &Database, args: &Args, tree_stats: ethrexdb::TreeStats, setup_ms: f64) {
    let mut rng = Rng64::new(args.seed);
    let slots_per_acct = args
        .num_slots
        .checked_div(args.num_accounts)
        .map_or(1, |v| v.max(1));
    let total_ops = args.batches * args.batch_size;
    let hot_accts = (args.num_accounts / 50).max(1);

    let mut pairs: Vec<(AccountHash, SlotHash)> = Vec::with_capacity(total_ops);
    let mut tdb_keys: Vec<Vec<u8>> = Vec::with_capacity(total_ops);
    for _ in 0..total_ops {
        let a_idx = if args.hot_pct > 0 && rng.gen_range(100) < args.hot_pct {
            rng.gen_range(hot_accts)
        } else {
            rng.gen_range(args.num_accounts)
        };
        let s_idx = rng.gen_range(slots_per_acct);
        let a = acct_key(a_idx);
        let s = slot_key(a_idx, s_idx);
        pairs.push((a, s));
        let mut nibs = Vec::with_capacity(131);
        for &b in a.as_bytes() {
            nibs.push(b >> 4);
            nibs.push(b & 0x0f);
        }
        nibs.push(16);
        nibs.push(17);
        for &b in s.as_bytes() {
            nibs.push(b >> 4);
            nibs.push(b & 0x0f);
        }
        nibs.push(16);
        tdb_keys.push(nibs);
    }

    let snap = db.begin_read(At::Head).expect("begin_read");
    if args.warm_cache {
        for &(a, s) in &pairs {
            let _ = snap.storage(a, s).expect("warmup storage");
        }
    }
    if args.cold {
        db.clear_cache();
    }

    // 1. Direct `snap.storage(a, s)` point reads
    let t0 = Instant::now();
    let mut found_storage = 0usize;
    for &(a, s) in &pairs {
        if snap.storage(a, s).expect("storage").is_some() {
            found_storage += 1;
        }
    }
    let storage_s = t0.elapsed().as_secs_f64();

    // 2. Zero-copy `snap.trie_db_get_with(raw_nibbles, |opt| ...)` (`get_pinned` style)
    let t1 = Instant::now();
    let mut tdb_with_bytes = 0usize;
    for rk in &tdb_keys {
        tdb_with_bytes += snap
            .trie_db_get_with(rk, |opt| opt.map_or(0, <[u8]>::len))
            .expect("trie_db_get_with");
    }
    let tdb_with_s = t1.elapsed().as_secs_f64();

    // 3. Allocating `snap.trie_db_get(raw_nibbles)`
    let t2 = Instant::now();
    let mut tdb_bytes = 0usize;
    for rk in &tdb_keys {
        if let Some(b) = snap.trie_db_get(rk).expect("trie_db_get") {
            tdb_bytes += b.len();
        }
    }
    let tdb_s = t2.elapsed().as_secs_f64();

    // 4. Legacy 1-key `multi_get_storage(&[(a, s)])` baseline for direct apples-to-apples comparison
    let t3 = Instant::now();
    let mut found_batch1 = 0usize;
    for &(a, s) in &pairs {
        if snap.multi_get_storage(&[(a, s)]).pop().unwrap().unwrap().is_some() {
            found_batch1 += 1;
        }
    }
    let batch1_s = t3.elapsed().as_secs_f64();
    assert_eq!(found_storage, found_batch1);
    assert_eq!(tdb_with_bytes, tdb_bytes);

    let ns_per = |secs: f64| (secs * 1e9) / (total_ops.max(1) as f64);
    let mops = |secs: f64| (total_ops as f64) / secs.max(1e-9) / 1e6;
    let rstats = db.row_cache_stats();
    println!(
        "PointGet ({} ops, H={}, setup={:.0}ms) [{:?}] | storage={:.2}ms ({:.0}ns/op, {:.2}M/s) | trie_db_get_with={:.2}ms ({:.0}ns/op, {:.2}M/s) | trie_db_get={:.2}ms ({:.0}ns/op, {:.2}M/s) | old_batch1={:.2}ms ({:.0}ns/op, {:.2}M/s) | speedup={:.2}x | og_hits={} row_hits={}",
        total_ops,
        tree_stats.height,
        setup_ms,
        args.backend,
        storage_s * 1e3,
        ns_per(storage_s),
        mops(storage_s),
        tdb_with_s * 1e3,
        ns_per(tdb_with_s),
        mops(tdb_with_s),
        tdb_s * 1e3,
        ns_per(tdb_s),
        mops(tdb_s),
        batch1_s * 1e3,
        ns_per(batch1_s),
        mops(batch1_s),
        batch1_s / storage_s.max(1e-9),
        rstats.owner_gen_hits,
        rstats.storage_hits,
    );
}

/// Format v2 Unified Inline-Merkle benchmark: bulk-loads co-located flat accounts + storage
/// (ZERO separate StateTrieNodes / StorageTrieNodes RLP blobs) and commits `args.blocks` blocks
/// computing exact Ethereum Yellow Paper `storage_root`s + `state_root` incrementally in-page!
fn run_merkle_v2(db_path: &Path, args: &Args) {
    if db_path.exists() {
        let _ = std::fs::remove_file(db_path);
    }
    let slots_per_acct = args
        .num_slots
        .checked_div(args.num_accounts)
        .map_or(1, |v| v.max(1));

    let t_gen = Instant::now();
    let mut flat_accounts = Vec::with_capacity(args.num_accounts);
    for a_idx in 0..args.num_accounts {
        let a = acct_key(a_idx);
        let mut slots = Vec::with_capacity(slots_per_acct);
        for s_idx in 0..slots_per_acct {
            slots.push((slot_key(a_idx, s_idx), U256::from_u64((a_idx * 100 + s_idx + 1) as u64)));
        }
        let st = AccountState {
            nonce: (a_idx as u64) + 1,
            balance: U256::from_u64(((a_idx + 1) * 1000) as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        flat_accounts.push((a, st, slots));
    }

    let store = open_store(args.backend, db_path, true, args.queue_depth, args.workers);
    let cfg = Config {
        cache_bytes: args.cache_bytes,
        row_cache_bytes: args.row_cache_bytes,
        owner_gen_cache_bytes: args.owner_gen_cache_bytes,
        hot_subtree_cache_bytes: 0,
        hot_subtree_cache_env_override: true,
        storage_row_cache_bytes: None,
        pin_upper_branches: args.pin_upper_branches,
        preallocate_page_frames: args.cache_bytes >= 512 * 1024 * 1024,
        ring_capacity: 64,
        overlay_budget_bytes: 512 * 1024 * 1024,
        auto_checkpoint: args.async_checkpoint,
        async_checkpoint: args.async_checkpoint,
        checkpoint_lag: Some(args.checkpoint_lag),
        max_pending_sealed: args.max_pending_sealed,
        exec_spec_worker_cap: None,
    };
    let bulk_cfg = BulkConfig {
        target_leaf_fill: args.target_fill,
        ..Default::default()
    };
    let (db, bstats, gen_root) = Database::bulk_load_v2(
        store,
        cfg,
        0,
        keccak256(b"merkle-v2-genesis"),
        bulk_cfg,
        flat_accounts,
    )
    .expect("bulk_load_v2");
    let setup_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let file_bytes = std::fs::metadata(db_path).map_or(0, |m| m.len());

    let mut rng = Rng64::new(args.seed);
    let mut commit_ns = Vec::with_capacity(args.blocks);
    let mut total_dirty_buckets = 0usize;
    if args.cold {
        db.clear_cache();
        let _ = db.advise_dontneed();
    }
    let t_run = Instant::now();

    for b in 1..=args.blocks {
        let mut accounts = Vec::new();
        let mut storage = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let ops_in_block = args.slots_per_block.max(1);
        for _ in 0..ops_in_block {
            let a_idx = rng.gen_range(args.num_accounts);
            let a = acct_key(a_idx);
            let s_idx = rng.gen_range(slots_per_acct);
            let s = slot_key(a_idx, s_idx);
            let val = U256::from_u64(rng.next_u64() | 1);
            if seen.insert(a) {
                accounts.push((
                    a,
                    Some(AccountState {
                        nonce: (b as u64) + (a_idx as u64),
                        balance: U256::from_u64((b as u64) * 1000),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
            }
            storage.push((a, vec![(s, Some(val))]));
        }
        let parent = db.head_block();
        let t0 = Instant::now();
        let receipt = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: b as u64,
                block_hash: keccak256(&(b as u64).to_le_bytes()),
                accounts,
                storage,
                wiped_storages: vec![],
            })
            .expect("commit_flat_v2");
        commit_ns.push(t0.elapsed().as_nanos() as u64);
        total_dirty_buckets += receipt.dirty_state_buckets;
    }

    let head = db.head_block();
    db.checkpoint_through(head.hash).expect("final checkpoint");
    let wall_s = t_run.elapsed().as_secs_f64();
    commit_ns.sort_unstable();
    let t_ver = Instant::now();
    let verified_root = db.verify_inline_merkle_v2().expect("verify_inline_merkle_v2");
    let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(verified_root, head.state_root);
    let rss_kib = peak_rss_kib();

    println!(
        "MerkleV2 ({} blocks x {} ops, {} accts / {} slots, H={}, format=v{}) [{:?}] | bulk={:.0}ms file={:.2}MiB entries={} fill={:.1}% | commit_v2 p50={:.2}ms p95={:.2}ms p99={:.2}ms avg_dirty_buckets={:.1} | wall={:.2}s ({:.1} blks/s) | verify={:.1}ms root={:?} gen_root={:?} | RSS={} KiB",
        args.blocks,
        args.slots_per_block,
        args.num_accounts,
        args.num_slots,
        bstats.tree_height,
        db.format_major(),
        args.backend,
        setup_ms,
        file_bytes as f64 / (1024.0 * 1024.0),
        bstats.entries,
        bstats.leaf_fill_factor * 100.0,
        percentile_us(&commit_ns, 0.50) / 1000.0,
        percentile_us(&commit_ns, 0.95) / 1000.0,
        percentile_us(&commit_ns, 0.99) / 1000.0,
        total_dirty_buckets as f64 / args.blocks.max(1) as f64,
        wall_s,
        args.blocks as f64 / wall_s.max(1e-9),
        verify_ms,
        verified_root,
        gen_root,
        rss_kib,
    );
}

/// Glamsterdam / Gigagas Format v2 stress benchmark:
/// - `args.num_accounts` normal accounts + 4 mega-contracts with `10,000` storage slots EACH
///   (exercising multi-level adaptive `Tag 5` `SplitBranchAt` anchors).
/// - Heavy `args.slots_per_block` (e.g. `1,000–2,000`) mutated slots/block (20% hitting the
///   10,000-slot mega-contracts, 80% across normal accounts) with block-wide coalesced prefetch +
///   parallel storage & state merkleization.
/// - Concurrent `args.readers` threads running `get_account_direct`, `get_storage_direct`, and
///   verified `get_proof_v2` alongside active async checkpoints.
fn run_gigagas_v2(db_path: &Path, args: &Args) {
    if db_path.exists() {
        let _ = std::fs::remove_file(db_path);
    }
    const NUM_MEGA: usize = 4;
    const MEGA_SLOTS: usize = 10_000;
    let slots_per_acct = args
        .num_slots
        .checked_div(args.num_accounts)
        .map_or(1, |v| v.max(1));

    let t_gen = Instant::now();
    let mut flat_accounts = Vec::with_capacity(args.num_accounts + NUM_MEGA);
    let mut mega_accts = Vec::with_capacity(NUM_MEGA);
    for m in 0..NUM_MEGA {
        let a = AccountHash(keccak256(&format!("gigagas-mega-{m}").into_bytes()));
        mega_accts.push(a);
        let mut slots = Vec::with_capacity(MEGA_SLOTS);
        for s_idx in 0..MEGA_SLOTS {
            let mut buf = [0u8; 16];
            buf[..8].copy_from_slice(&(m as u64 + 1_000_000).to_le_bytes());
            buf[8..16].copy_from_slice(&(s_idx as u64).to_le_bytes());
            slots.push((SlotHash(keccak256(&buf)), U256::from_u64((s_idx + 1) as u64)));
        }
        flat_accounts.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(b"mega-erc20"),
            },
            slots,
        ));
    }
    for a_idx in 0..args.num_accounts {
        let a = acct_key(a_idx);
        let mut slots = Vec::with_capacity(slots_per_acct);
        for s_idx in 0..slots_per_acct {
            slots.push((
                slot_key(a_idx, s_idx),
                U256::from_u64((a_idx * 100 + s_idx + 1) as u64),
            ));
        }
        flat_accounts.push((
            a,
            AccountState {
                nonce: (a_idx as u64) + 1,
                balance: U256::from_u64(((a_idx + 1) * 1000) as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }

    flat_accounts.sort_unstable_by_key(|(a, _, _)| *a);
    let store = open_store(args.backend, db_path, true, args.queue_depth, args.workers);
    let cfg = Config {
        cache_bytes: args.cache_bytes,
        row_cache_bytes: args.row_cache_bytes,
        owner_gen_cache_bytes: args.owner_gen_cache_bytes,
        hot_subtree_cache_bytes: 0,
        hot_subtree_cache_env_override: true,
        storage_row_cache_bytes: None,
        pin_upper_branches: args.pin_upper_branches,
        preallocate_page_frames: args.cache_bytes >= 512 * 1024 * 1024,
        ring_capacity: 64,
        overlay_budget_bytes: 512 * 1024 * 1024,
        auto_checkpoint: args.async_checkpoint,
        async_checkpoint: args.async_checkpoint,
        checkpoint_lag: Some(args.checkpoint_lag),
        max_pending_sealed: args.max_pending_sealed,
        exec_spec_worker_cap: None,
    };
    let bulk_cfg = BulkConfig {
        target_leaf_fill: args.target_fill,
        ..Default::default()
    };
    let (db, bstats, _gen_root) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        keccak256(b"gigagas-v2-genesis"),
        bulk_cfg,
        flat_accounts.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v2_streaming");
    let setup_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let file_bytes = std::fs::metadata(db_path).map_or(0, |m| m.len());

    if args.cold {
        db.clear_cache();
        let _ = db.advise_dontneed();
    }

    let db = Arc::new(db);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader_ops = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let proof_ops = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let num_readers = args.readers;

    let mut commit_ns = Vec::with_capacity(args.blocks);
    let mut total_dirty_buckets = 0usize;
    let t_run = Instant::now();

    std::thread::scope(|scope| {
        let mut r_handles = Vec::with_capacity(num_readers);
        for rid in 0..num_readers {
            let db_r = Arc::clone(&db);
            let stop_r = Arc::clone(&stop);
            let rops_r = Arc::clone(&reader_ops);
            let pops_r = Arc::clone(&proof_ops);
            let num_accts = args.num_accounts;
            let seed = args.seed;
            r_handles.push(scope.spawn(move || {
                let mut trng = Rng64::new(seed ^ ((rid as u64 + 1) * 0x9e37_79b9));
                let mut local_ops = 0u64;
                let mut local_proofs = 0u64;
                while !stop_r.load(std::sync::atomic::Ordering::Relaxed) {
                    let snap = db_r.begin_read(At::Head).expect("reader begin_read");
                    for step in 0..64u64 {
                        let a_idx = trng.gen_range(num_accts);
                        let a = acct_key(a_idx);
                        let s = slot_key(a_idx, trng.gen_range(slots_per_acct));
                        let _ = snap.get_account_direct(a).expect("reader acct");
                        let _ = snap.get_storage_direct(a, s).expect("reader slot");
                        local_ops += 2;
                        if step == 0 {
                            let proof = snap.get_proof_v2(a, &[]).expect("reader proof");
                            let st = proof.state.expect("acct exists");
                            let ok = verify_mpt_proof(
                                snap.state_root(),
                                &NibblePath::from_account(a),
                                &proof.account_proof,
                            )
                            .expect("verify proof");
                            assert_eq!(ok, Some(st.encode_rlp()));
                            local_proofs += 1;
                        }
                    }
                }
                rops_r.fetch_add(local_ops, std::sync::atomic::Ordering::Relaxed);
                pops_r.fetch_add(local_proofs, std::sync::atomic::Ordering::Relaxed);
            }));
        }

        let mut rng = Rng64::new(args.seed);
        for b in 1..=args.blocks {
            let mut accounts = Vec::new();
            let mut storage = Vec::new();
            let mut seen = std::collections::HashSet::new();
            let ops_in_block = args.slots_per_block.max(1);
            for op in 0..ops_in_block {
                if op.is_multiple_of(5) {
                    // 20% hit the 10,000-slot USDT/WETH-style mega-contracts!
                    let m = rng.gen_range(NUM_MEGA);
                    let a = mega_accts[m];
                    let s_idx = rng.gen_range(MEGA_SLOTS);
                    let mut buf = [0u8; 16];
                    buf[..8].copy_from_slice(&(m as u64 + 1_000_000).to_le_bytes());
                    buf[8..16].copy_from_slice(&(s_idx as u64).to_le_bytes());
                    let s = SlotHash(keccak256(&buf));
                    storage.push((a, vec![(s, Some(U256::from_u64(rng.next_u64() | 1)))]));
                } else {
                    let a_idx = rng.gen_range(args.num_accounts);
                    let a = acct_key(a_idx);
                    let s = slot_key(a_idx, rng.gen_range(slots_per_acct));
                    if seen.insert(a) {
                        accounts.push((
                            a,
                            Some(AccountState {
                                nonce: (b as u64) + (a_idx as u64),
                                balance: U256::from_u64((b as u64) * 1000),
                                storage_root: EMPTY_TRIE_HASH,
                                code_hash: EMPTY_KECCAK_HASH,
                            }),
                        ));
                    }
                    storage.push((a, vec![(s, Some(U256::from_u64(rng.next_u64() | 1)))]));
                }
            }
            let parent = db.head_block();
            let t0 = Instant::now();
            let receipt = db
                .commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: b as u64,
                    block_hash: keccak256(&(b as u64 + 0x4444).to_le_bytes()),
                    accounts,
                    storage,
                    wiped_storages: vec![],
                })
                .expect("commit_flat_v2 gigagas");
            commit_ns.push(t0.elapsed().as_nanos() as u64);
            total_dirty_buckets += receipt.dirty_state_buckets;
        }

        let head = db.head_block();
        db.checkpoint_through(head.hash).expect("final gigagas checkpoint");
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for h in r_handles {
            h.join().expect("reader thread");
        }
    });

    let wall_s = t_run.elapsed().as_secs_f64();
    commit_ns.sort_unstable();
    let head = db.head_block();
    let t_ver = Instant::now();
    let verified_root = db.verify_inline_merkle_v2().expect("streaming verify_inline_merkle_v2");
    let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(verified_root, head.state_root);
    let rss_kib = peak_rss_kib();
    let rops = reader_ops.load(std::sync::atomic::Ordering::Relaxed);
    let pops = proof_ops.load(std::sync::atomic::Ordering::Relaxed);
    let total_write_ops = (args.blocks * args.slots_per_block.max(1)) as f64;

    println!(
        "GigagasV2 ({} blks x {} ops, {} accts + {}x{}k mega-contracts, {} readers, cold={}) [{:?}] | bulk={:.0}ms file={:.2}MiB entries={} fill={:.1}% | commit_v2 p50={:.2}ms p95={:.2}ms p99={:.2}ms dirty_b={:.1} | {:.1} blks/s ({:.0} writes/s) | readers={:.0} ops/s ({} proofs verified) | stream_verify={:.1}ms | RSS={} KiB",
        args.blocks,
        args.slots_per_block,
        args.num_accounts,
        NUM_MEGA,
        MEGA_SLOTS / 1000,
        num_readers,
        args.cold,
        args.backend,
        setup_ms,
        file_bytes as f64 / (1024.0 * 1024.0),
        bstats.entries,
        bstats.leaf_fill_factor * 100.0,
        percentile_us(&commit_ns, 0.50) / 1000.0,
        percentile_us(&commit_ns, 0.95) / 1000.0,
        percentile_us(&commit_ns, 0.99) / 1000.0,
        total_dirty_buckets as f64 / args.blocks.max(1) as f64,
        args.blocks as f64 / wall_s.max(1e-9),
        total_write_ops / wall_s.max(1e-9),
        rops as f64 / wall_s.max(1e-9),
        pops,
        verify_ms,
        rss_kib,
    );
}

/// Realistic `ethrex` `V2BlockCommitSession` exec/merkle overlap benchmark (`~95%` state hit +
/// `~86%` storage hit, with 4×10,000-slot WETH/USDT/USDC-style mega-contracts sitting inside
/// dirty `D = 4` state buckets!) measuring pure post-exec `finish()` drain latency.
fn run_session_v2(db_path: &Path, args: &Args) {
    use ethrexdb::{BulkConfig, BulkError, BulkFlatAccount, FlatBlockUpdate};

    const NUM_MEGA: usize = 4;
    const MEGA_SLOTS: usize = 10_000;

    if db_path.exists() {
        std::fs::remove_file(db_path).expect("remove old session-v2 db");
    }
    let store = open_store(
        args.backend,
        db_path,
        true,
        args.queue_depth,
        args.workers,
    );
    let cfg = Config {
        cache_bytes: args.cache_bytes,
        row_cache_bytes: args.row_cache_bytes,
        owner_gen_cache_bytes: args.owner_gen_cache_bytes,
        hot_subtree_cache_bytes: 0,
        hot_subtree_cache_env_override: true,
        storage_row_cache_bytes: None,
        pin_upper_branches: args.pin_upper_branches,
        preallocate_page_frames: args.cache_bytes >= 512 * 1024 * 1024,
        ring_capacity: 64,
        overlay_budget_bytes: 512 * 1024 * 1024,
        auto_checkpoint: args.async_checkpoint,
        async_checkpoint: args.async_checkpoint,
        checkpoint_lag: Some(args.checkpoint_lag),
        max_pending_sealed: args.max_pending_sealed,
        exec_spec_worker_cap: None,
    };

    let t_setup = Instant::now();
    let slots_per_acct = args
        .num_slots
        .checked_div(args.num_accounts)
        .map_or(1, |v| v.max(1));

    let mut mega_accts: Vec<AccountHash> = Vec::with_capacity(NUM_MEGA);
    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(args.num_accounts + NUM_MEGA);

    for m in 0..NUM_MEGA {
        let a = AccountHash(keccak256(&(m as u64 + 2_000_000).to_le_bytes()));
        mega_accts.push(a);
        let mut slots = Vec::with_capacity(MEGA_SLOTS);
        for s_idx in 0..MEGA_SLOTS {
            let mut buf = [0u8; 16];
            buf[..8].copy_from_slice(&(m as u64 + 2_000_000).to_le_bytes());
            buf[8..16].copy_from_slice(&(s_idx as u64).to_le_bytes());
            slots.push((SlotHash(keccak256(&buf)), U256::from_u64((s_idx as u64) + 1)));
        }
        slots.sort_unstable_by_key(|(s, _)| *s);
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(10_000_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }

    for a_idx in 0..args.num_accounts {
        let a = acct_key(a_idx);
        let mut slots = Vec::with_capacity(slots_per_acct);
        for s_idx in 0..slots_per_acct {
            slots.push((
                slot_key(a_idx, s_idx),
                U256::from_u64(((a_idx + s_idx + 1) as u64) * 7),
            ));
        }
        slots.sort_unstable_by_key(|(s, _)| *s);
        bulk.push((
            a,
            AccountState {
                nonce: (a_idx as u64) + 1,
                balance: U256::from_u64(((a_idx as u64) + 1) * 1000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk.sort_unstable_by_key(|(a, _, _)| *a);
    let (db, bstats, _) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        keccak256(b"ethrexdb-session-v2-genesis"),
        BulkConfig {
            target_leaf_fill: args.target_fill,
            ..BulkConfig::default()
        },
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v2_streaming session-v2");
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;

    let mut rng = Rng64::new(args.seed);
    let mut finish_ns: Vec<u64> = Vec::with_capacity(args.blocks);
    let mut total_dirty_buckets = 0usize;
    let mut steady_b_ready = 0usize;
    let mut steady_b_total = 0usize;
    let mut steady_stor_ready = 0usize;
    let mut steady_stor_total = 0usize;
    let mut steady_nib_hits = 0usize;
    let mut steady_cvar_us = 0u64;
    let mut steady_dropped = 0u64;
    let mut steady_sup = 0u64;
    let steady_start_idx = args.blocks / 3;

    for b in 1..=args.blocks {
        let parent = db.head_block();
        let bhash = keccak256(&(b as u64 + 0x9999).to_le_bytes());
        let mut session = db
            .begin_v2_block_session(parent, b as u64, bhash)
            .expect("begin_v2_block_session");

        let ops_in_block = args.slots_per_block.max(100);
        let mut final_accounts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
        let mut final_storage: Vec<ethrexdb::AccountStorageDelta> = Vec::new();
        let mut seen = std::collections::HashSet::new();

        // 1. 4 mega-contracts mutated on 10 slots each; 2 hit session, 2 MISS session (exact
        //    worst-case hot multi-tx DeFi contract miss!).
        for (m, &ma) in mega_accts.iter().enumerate() {
            let mut slot_muts = Vec::with_capacity(10);
            for _ in 0..10 {
                let s_idx = rng.gen_range(MEGA_SLOTS);
                let mut buf = [0u8; 16];
                buf[..8].copy_from_slice(&(m as u64 + 2_000_000).to_le_bytes());
                buf[8..16].copy_from_slice(&(s_idx as u64).to_le_bytes());
                slot_muts.push((SlotHash(keccak256(&buf)), Some(U256::from_u64(rng.next_u64() | 1))));
            }
            let st = AccountState {
                nonce: (b as u64) + 10,
                balance: U256::from_u64(10_000_000_000 + b as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            if m < 2 {
                session.submit_contract_update(ma, Some(st), &slot_muts, false);
            }
            final_accounts.push((ma, Some(st)));
            final_storage.push((ma, slot_muts));
        }

        // 2. Remaining ~500 ops: ~80% EOA / balance-only (95% submitted during exec), ~20%
        //    small contracts (85% submitted during exec).
        let mut eoa_batch = Vec::with_capacity(64);
        for op in 0..ops_in_block {
            let a_idx = rng.gen_range(args.num_accounts);
            let a = acct_key(a_idx);
            if !seen.insert(a) {
                continue;
            }
            let st = AccountState {
                nonce: (b as u64) + (a_idx as u64),
                balance: U256::from_u64((b as u64) * 1000 + op as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            final_accounts.push((a, Some(st)));
            if op.is_multiple_of(5) {
                let s = slot_key(a_idx, rng.gen_range(slots_per_acct));
                let sm = vec![(s, Some(U256::from_u64(rng.next_u64() | 1)))];
                if !op.is_multiple_of(35) {
                    session.submit_contract_update(a, Some(st), &sm, false);
                }
                final_storage.push((a, sm));
            } else if !op.is_multiple_of(20) {
                eoa_batch.push((a, Some(st)));
                if eoa_batch.len() >= 32 {
                    session.submit_account_deltas(&eoa_batch);
                    eoa_batch.clear();
                }
            }
        }
        if !eoa_batch.is_empty() {
            session.submit_account_deltas(&eoa_batch);
        }

        // Simulate real `ethrex` EVM execution overlapping background `V2WorkerPool` work!
        std::thread::sleep(std::time::Duration::from_millis(6));

        let t0 = Instant::now();
        let receipt = session
            .finish(FlatBlockUpdate {
                parent,
                block_number: b as u64,
                block_hash: bhash,
                accounts: final_accounts,
                storage: final_storage,
                wiped_storages: Vec::new(),
            })
            .expect("session.finish");
        finish_ns.push(t0.elapsed().as_nanos() as u64);
        total_dirty_buckets += receipt.dirty_state_buckets;
        if b > steady_start_idx {
            let tel = receipt.session_telemetry;
            steady_b_ready += tel.b_ready;
            steady_b_total += tel.b_total;
            steady_stor_ready += tel.stor_ready;
            steady_stor_total += tel.stor_total;
            steady_nib_hits += tel.stor_nibble_hits;
            steady_cvar_us += tel.cvar_us;
            steady_dropped += tel.spec_dropped;
            steady_sup += tel.spec_superseded;
        }
    }

    let head = db.head_block();
    db.checkpoint_through(head.hash)
        .expect("final session-v2 checkpoint");
    let verified_root = db
        .verify_inline_merkle_v2()
        .expect("verify_inline_merkle_v2");
    assert_eq!(verified_root, head.state_root);

    // Report steady-state (second half of blocks, once cache warm) + overall!
    let steady_start = finish_ns.len() / 3;
    let steady_cnt = (finish_ns.len() - steady_start).max(1);
    let mut steady = finish_ns[steady_start..].to_vec();
    steady.sort_unstable();
    finish_ns.sort_unstable();
    let max_ms = steady.last().copied().unwrap_or(0) as f64 / 1_000_000.0;
    let rss_kib = peak_rss_kib();
    let b_pct = if steady_b_total == 0 {
        100.0
    } else {
        100.0 * steady_b_ready as f64 / steady_b_total as f64
    };
    let s_pct = if steady_stor_total == 0 {
        100.0
    } else {
        100.0 * steady_stor_ready as f64 / steady_stor_total as f64
    };
    println!(
        "SessionV2 ({} blks x {} ops, {} accts + {}x{}k mega, lag={}) [{:?}] | bulk={:.0}ms entries={} | finish() steady p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms (all p50={:.2}ms p95={:.2}ms) dirty_b={:.1} | overlap b={}/{}({:.1}%) stor={}/{}({:.1}%) nib_hits={} cvar={:.0}us drop={} sup={} | RSS={} KiB",
        args.blocks,
        args.slots_per_block,
        args.num_accounts,
        NUM_MEGA,
        MEGA_SLOTS / 1000,
        args.checkpoint_lag,
        args.backend,
        setup_ms,
        bstats.entries,
        percentile_us(&steady, 0.50) / 1000.0,
        percentile_us(&steady, 0.95) / 1000.0,
        percentile_us(&steady, 0.99) / 1000.0,
        max_ms,
        percentile_us(&finish_ns, 0.50) / 1000.0,
        percentile_us(&finish_ns, 0.95) / 1000.0,
        total_dirty_buckets as f64 / args.blocks.max(1) as f64,
        steady_b_ready,
        steady_b_total,
        b_pct,
        steady_stor_ready,
        steady_stor_total,
        s_pct,
        steady_nib_hits,
        steady_cvar_us as f64 / steady_cnt as f64,
        steady_dropped,
        steady_sup,
        rss_kib,
    );
}

/// Milestone 9: Deep `D = 6` mainnet-density benchmark comparing uncached (`cache_bytes = 0`, deep
/// anchor cache OFF) vs Milestone 9 (`V2DeepAnchorCache` `D = 4` direct + hot `D = 5`/`Tag 5` +
/// coalesced wave anchor loads + `V2BlockCommitSession` overlap), measuring `drain` latency and
/// exact 4 KiB page reads per block!
fn run_deep_d6_v2(db_path: &Path, args: &Args) {
    // Pack accounts into 32 dense `D = 3` prefixes (~1,500 accounts each -> guaranteed `D = 5/6`
    // splits!) PLUS 4 deep-split mega-contracts (each with 6,000 slots packed into 1 `D = 2`
    // prefix -> guaranteed `D = 4/5` `Tag 5` splits, matching 500 GB mainnet USDT/USDC/WETH!).
    const DENSE_BUCKETS: usize = 32;
    const ACCTS_PER_BUCKET: usize = 1_500;
    const NUM_MEGA: usize = 4;
    const MEGA_SLOTS: usize = 6_000;

    type BulkAcctRecord = (AccountHash, AccountState, Vec<(SlotHash, U256)>);
    let mut records: Vec<BulkAcctRecord> =
        Vec::with_capacity(DENSE_BUCKETS * ACCTS_PER_BUCKET + NUM_MEGA);
    let mut dense_accts: Vec<AccountHash> = Vec::with_capacity(DENSE_BUCKETS * ACCTS_PER_BUCKET);
    let mut mega_accts: Vec<(AccountHash, Vec<SlotHash>)> = Vec::with_capacity(NUM_MEGA);

    for b in 0..DENSE_BUCKETS {
        let p0 = (b >> 4) as u8;
        let p1 = (b & 0x0f) as u8;
        for i in 0..ACCTS_PER_BUCKET {
            let mut h = keccak256(&((b as u64) << 32 | i as u64).to_le_bytes()).0;
            h[0] = (p0 << 4) | p1;
            h[1] = (h[1] & 0x0f) | 0xa0; // Forces all 1,500 accounts under 1 `D = 3` bucket!
            let a = AccountHash(ethrexdb::H256(h));
            let st = AccountState {
                nonce: 1,
                balance: U256::from_u64(10_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            dense_accts.push(a);
            records.push((a, st, Vec::new()));
        }
    }
    for m in 0..NUM_MEGA {
        let mut ah = keccak256(&format!("deep-d6-mega-{m}").into_bytes()).0;
        ah[0] = m as u8;
        ah[1] = 0xa0;
        let acct = AccountHash(ethrexdb::H256(ah));
        let mut slots: Vec<(SlotHash, U256)> = (0..MEGA_SLOTS as u32)
            .map(|i| {
                let mut sh = keccak256(&((m as u64) << 32 | i as u64).to_le_bytes()).0;
                sh[0] = 0xde; // Forces all 6,000 slots under 1 `D = 2` prefix -> D=4/5 splits!
                (SlotHash(ethrexdb::H256(sh)), U256::from_u64(100 + i as u64))
            })
            .collect();
        slots.sort_by_key(|(s, _)| *s);
        slots.dedup_by_key(|(s, _)| *s);
        let slot_keys: Vec<SlotHash> = slots.iter().map(|(s, _)| *s).collect();
        mega_accts.push((acct, slot_keys));
        records.push((
            acct,
            AccountState {
                nonce: 10,
                balance: U256::from_u64(1_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    records.sort_by_key(|(a, _, _)| *a);
    records.dedup_by_key(|(a, _, _)| *a);

    let run_mode = |label: &str, path: &Path, cache_bytes: usize, use_session: bool| {
        let _ = std::fs::remove_file(path);
        let store = open_store(args.backend, path, true, args.queue_depth, args.workers);
        let cfg = Config {
            cache_bytes,
            row_cache_bytes: if cache_bytes > 0 { 16 * 1024 * 1024 } else { 0 },
            auto_checkpoint: args.async_checkpoint,
            async_checkpoint: args.async_checkpoint,
            checkpoint_lag: Some(args.checkpoint_lag),
            max_pending_sealed: args.max_pending_sealed,
            ring_capacity: args.checkpoint_lag.max(16) + 16,
            ..Default::default()
        };
        let t_bulk = Instant::now();
        let (db, bstats, _) = Database::bulk_load_v2_streaming(
            store,
            cfg,
            0,
            keccak256(b"deep-d6-genesis"),
            BulkConfig::default(),
            records.iter().cloned().map(Ok::<_, BulkError>),
        )
        .expect("bulk_load_v2_streaming deep-d6");
        let bulk_ms = t_bulk.elapsed().as_secs_f64() * 1000.0;

        let mut rng = Rng64::new(args.seed ^ 0xD6D6_0001);
        let mut lat_ns: Vec<u64> = Vec::with_capacity(args.blocks);
        let mut steady_pages_read: u64 = 0;
        let mut steady_b_ready: usize = 0;
        let mut steady_b_total: usize = 0;
        let mut steady_stor_ready: usize = 0;
        let mut steady_stor_total: usize = 0;
        let mut steady_cvar_us: u64 = 0;
        let steady_start = args.blocks / 3;
        let ops_per_blk = args.slots_per_block.clamp(64, 400);

        for b in 1..=args.blocks {
            let parent = db.head_block();
            let bhash = keccak256(&format!("deep-d6-blk-{b}").into_bytes());
            let mut final_accounts = Vec::with_capacity(ops_per_blk);
            let mut final_storage = Vec::with_capacity(NUM_MEGA);

            for &(acct, ref skeys) in &mega_accts {
                let mut sm = Vec::with_capacity(8);
                for _ in 0..8 {
                    let s = skeys[rng.gen_range(skeys.len())];
                    sm.push((s, Some(U256::from_u64(rng.next_u64() | 1))));
                }
                final_accounts.push((
                    acct,
                    Some(AccountState {
                        nonce: 10 + b as u64,
                        balance: U256::from_u64(1_000_000 + b as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
                final_storage.push((acct, sm));
            }
            for _ in 0..(ops_per_blk.saturating_sub(NUM_MEGA * 8)) {
                let a = dense_accts[rng.gen_range(dense_accts.len())];
                final_accounts.push((
                    a,
                    Some(AccountState {
                        nonce: 1 + b as u64,
                        balance: U256::from_u64(rng.next_u64() | 1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
            }

            if b == steady_start + 1 {
                db.reset_io_stats();
            }

            if use_session {
                let mut sess = db
                    .begin_v2_block_session(parent, b as u64, bhash)
                    .expect("begin_v2_block_session");
                let touched: Vec<AccountHash> = final_accounts.iter().map(|(a, _)| *a).collect();
                sess.prefetch_touched_owned(touched);
                for (m, &(acct, st_opt)) in final_accounts.iter().take(NUM_MEGA).enumerate() {
                    if m < NUM_MEGA - 1 {
                        sess.submit_contract_update_owned(
                            acct,
                            st_opt,
                            final_storage[m].1.clone(),
                            false,
                        );
                    }
                }
                let eoa_sub: Vec<_> = final_accounts
                    .iter()
                    .skip(NUM_MEGA)
                    .enumerate()
                    .filter(|(i, _)| !i.is_multiple_of(10))
                    .map(|(_, &x)| x)
                    .collect();
                sess.submit_account_deltas_owned(eoa_sub);
                std::thread::sleep(std::time::Duration::from_millis(4));

                let t0 = Instant::now();
                db.reset_io_stats();
                let rec = sess
                    .finish(FlatBlockUpdate {
                        parent,
                        block_number: b as u64,
                        block_hash: bhash,
                        accounts: final_accounts,
                        storage: final_storage,
                        wiped_storages: Vec::new(),
                    })
                    .expect("session.finish");
                lat_ns.push(t0.elapsed().as_nanos() as u64);
                if b > steady_start {
                    steady_pages_read += db.io_stats().read_pages_completed;
                    steady_b_ready += rec.session_telemetry.b_ready;
                    steady_b_total += rec.session_telemetry.b_total;
                    steady_stor_ready += rec.session_telemetry.stor_ready;
                    steady_stor_total += rec.session_telemetry.stor_total;
                    steady_cvar_us += rec.session_telemetry.cvar_us;
                }
            } else {
                db.reset_io_stats();
                let t0 = Instant::now();
                let _ = db
                    .commit_flat_v2(FlatBlockUpdate {
                        parent,
                        block_number: b as u64,
                        block_hash: bhash,
                        accounts: final_accounts,
                        storage: final_storage,
                        wiped_storages: Vec::new(),
                    })
                    .expect("commit_flat_v2");
                lat_ns.push(t0.elapsed().as_nanos() as u64);
                if b > steady_start {
                    steady_pages_read += db.io_stats().read_pages_completed;
                }
            }
        }

        let head = db.head_block();
        db.checkpoint_through(head.hash).expect("final checkpoint");
        assert_eq!(
            db.verify_inline_merkle_v2().expect("verify_inline_merkle_v2"),
            head.state_root
        );
        let deep = db.v2_deep_anchor_stats();
        let steady_cnt = args.blocks.saturating_sub(steady_start).max(1);
        let mut steady = lat_ns[steady_start..].to_vec();
        steady.sort_unstable();
        let deep_str = match deep {
            None => "None".to_string(),
            Some(d) => {
                let pct = |h: u64, m: u64| -> f64 {
                    if h + m == 0 {
                        0.0
                    } else {
                        100.0 * h as f64 / (h + m) as f64
                    }
                };
                format!(
                    "d4={}/{}({:.1}%) d5={}/{}({:.1}%) stor={}/{}({:.1}%) ents=({},{},{})",
                    d.d4_hits,
                    d.d4_hits + d.d4_misses,
                    pct(d.d4_hits, d.d4_misses),
                    d.d5_hits,
                    d.d5_hits + d.d5_misses,
                    pct(d.d5_hits, d.d5_misses),
                    d.storage_hits,
                    d.storage_hits + d.storage_misses,
                    pct(d.storage_hits, d.storage_misses),
                    d.d4_entries,
                    d.d5_entries,
                    d.storage_entries,
                )
            }
        };
        let ovl_str = if use_session {
            let bp = if steady_b_total == 0 {
                100.0
            } else {
                100.0 * steady_b_ready as f64 / steady_b_total as f64
            };
            let sp = if steady_stor_total == 0 {
                100.0
            } else {
                100.0 * steady_stor_ready as f64 / steady_stor_total as f64
            };
            format!(
                " | ovl b={steady_b_ready}/{steady_b_total}({bp:.1}%) stor={steady_stor_ready}/{steady_stor_total}({sp:.1}%) cvar={:.0}us",
                steady_cvar_us as f64 / steady_cnt as f64
            )
        } else {
            String::new()
        };
        println!(
            "DeepD6V2 [{label}] ({} blks x {} ops, {} dense D=6 accts + {}x{}k D=5 mega, [{:?}]) | bulk={:.0}ms leaves={} | steady p50={:.2}ms p95={:.2}ms p99={:.2}ms | steady_page_reads/blk={:.1}{ovl_str} | {deep_str}",
            args.blocks,
            ops_per_blk,
            dense_accts.len(),
            NUM_MEGA,
            MEGA_SLOTS / 1000,
            args.backend,
            bulk_ms,
            bstats.leaf_pages,
            percentile_us(&steady, 0.50) / 1000.0,
            percentile_us(&steady, 0.95) / 1000.0,
            percentile_us(&steady, 0.99) / 1000.0,
            steady_pages_read as f64 / steady_cnt as f64,
        );
        db.shutdown().expect("shutdown");
    drop(db);
        let _ = std::fs::remove_file(path);
    };

    let p_uncached = db_path.with_extension("d6_uncached.dat");
    let p_m10_plain = db_path.with_extension("d6_m10_plain.dat");
    let p_m10_sess = db_path.with_extension("d6_m10_sess.dat");
    run_mode("uncached_plain", &p_uncached, 0, false);
    run_mode(
        "M10_guided_plain",
        &p_m10_plain,
        args.cache_bytes.max(1016 * 1024 * 1024),
        false,
    );
    run_mode(
        "M10_guided_session",
        &p_m10_sess,
        args.cache_bytes.max(1016 * 1024 * 1024),
        true,
    );
}

/// Head-to-head Format v2 vs Format v3 (`FanOutPage` + compact `BranchV3`) structural & latency benchmark.
fn run_v3_vs_v2(db_path: &Path, args: &Args) {
    let n_accts = args.num_accounts.max(100_000);
    let n_slots_per_mega = 10_000usize;
    let n_megas = 4usize;

    let mut accounts: Vec<ethrexdb::BulkFlatAccount> = Vec::with_capacity(n_accts);
    for i in 0..n_accts {
        let ah = acct_key(i);
        let mut slots = Vec::new();
        if i < n_megas {
            slots.reserve(n_slots_per_mega);
            for s in 0..n_slots_per_mega {
                slots.push((slot_key(i, s), U256::from_u64((s + 1) as u64)));
            }
        } else if i % 2 == 0 {
            slots.push((slot_key(i, 0), U256::from_u64((i + 1) as u64)));
        }
        accounts.push((
            ah,
            AccountState {
                nonce: (i as u64) % 100,
                balance: U256::from_u64(1_000_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    accounts.sort_by_key(|(ah, _, _)| *ah);
    let probe_accts: Vec<AccountHash> = (0..16_384)
        .map(|i| accounts[(i * 7919) % accounts.len()].0)
        .collect();
    let bhash0 = keccak256(b"v3-vs-v2-genesis");

    let run_fmt = |label: &str, v3: bool, path: &Path, keep_file: bool| -> ethrexdb::H256 {
        let _ = std::fs::remove_file(path);
        let store = open_store(args.backend, path, true, args.queue_depth, args.workers);
        let cfg = Config::default()
            .cache_bytes(args.cache_bytes)
            .row_cache_bytes(0) // Measure pure B+tree + jump-table + BranchV3 routing!
            .owner_gen_cache_bytes(0)
            .pin_upper_branches(true)
            .async_checkpoint(true)
            .checkpoint_lag(16);

        let t0 = Instant::now();
        let (db, bstats, root) = if v3 {
            Database::bulk_load_v3_streaming(
                store,
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                accounts.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v3")
        } else {
            Database::bulk_load_v2_streaming(
                store,
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                accounts.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v2")
        };
        let bulk_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Warm all leaves via 1 pass, then time 16-thread pure-tree point lookups (row_cache = 0)!
        let snap = db.begin_read(At::Head).expect("snap");
        for &a in &probe_accts {
            let _ = snap.get_account_direct(a).expect("warm");
        }
        db.rebuild_prefix_jump_table();
        let jt_info = db.prefix_jump_table_info().unwrap_or((0, 0));

        let readers = args.readers.max(1);
        let t_rd = Instant::now();
        std::thread::scope(|s| {
            for r in 0..readers {
                let db_ref = &db;
                let probes = &probe_accts;
                s.spawn(move || {
                    let sp = db_ref.begin_read(At::Head).expect("snap");
                    let mut found = 0usize;
                    for pass in 0..4 {
                        for idx in (r..probes.len()).step_by(readers) {
                            let a = probes[(idx + pass * 17) % probes.len()];
                            if sp.get_account_direct(a).expect("read").is_some() {
                                found += 1;
                            }
                        }
                    }
                    assert!(found > 0);
                });
            }
        });
        let rd_s = t_rd.elapsed().as_secs_f64();
        let total_ops = (probe_accts.len() * 4) as f64;
        let ops_per_s = total_ops / rd_s;
        let ns_per_op = (rd_s * 1e9) / total_ops;
        let fanout = if bstats.branch_pages > 0 {
            bstats.leaf_pages as f64 / bstats.branch_pages as f64
        } else {
            0.0
        };
        println!(
            "V3VsV2 [{label}] ({} accts, [{:?}], {}t pure-tree) | bulk={:.0}ms H={} leaves={} branches={} (leaves/branch={:.1}) fill={:.1}% jt=({},{}) | read={:.2}M ops/s ({:.0}ns/op)",
            accounts.len(),
            args.backend,
            readers,
            bulk_ms,
            bstats.tree_height,
            bstats.leaf_pages,
            bstats.branch_pages,
            fanout,
            bstats.avg_fill_factor * 100.0,
            jt_info.0,
            jt_info.1,
            ops_per_s / 1e6,
            ns_per_op,
        );
        drop(snap);
        db.shutdown().expect("shutdown");
    drop(db);
        if !keep_file {
            let _ = std::fs::remove_file(path);
        }
        root
    };

    let p_v2 = db_path.with_extension("cmp_v2.dat");
    let root_v2 = run_fmt("Format_v2", false, &p_v2, false);
    let root_v3 = run_fmt("Format_v3", true, db_path, args.db_path.is_some());
    assert_eq!(root_v2, root_v3, "Format v2 and Format v3 state roots MUST match!");
}

fn run_v4_vs_v3(db_path: &Path, args: &Args) {
    use ethrexdb::{BulkFlatAccount, FlatBlockUpdate, H256};

    // Build a dense deep-split workload mimicking 500 GB Mainnet's D=5/6 state + D=3..5 mega-contracts:
    // 48,000 dense accounts concentrated into 32 D=3 buckets (~1,500 accts/bucket -> D=5/6!) +
    // 8 mega-contracts × 8,000 slots each (64,000 slots -> deep D=4 storage anchor trees!).
    let num_accts = 48_000usize;
    let num_megas = 8usize;
    let slots_per_mega = 8_000usize;
    let blocks = args.blocks.clamp(8, 32);

    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(num_accts);
    let mut mega_accts: Vec<AccountHash> = Vec::with_capacity(num_megas);
    let mut mega_slots: Vec<Vec<SlotHash>> = Vec::with_capacity(num_megas);
    let mut dense_accts: Vec<AccountHash> = Vec::with_capacity(num_accts);

    for i in 0..num_accts {
        let mut h = keccak256(&format!("v4cmp-acct-{i}").into_bytes()).0;
        // Pack into 32 D=3 buckets (`0x000..0x01f`) to force deep D=5/6 state splits!
        h[0] = (i & 1) as u8;
        h[1] = (h[1] & 0x0f) | (((i >> 1) & 0x0f) as u8) << 4;
        let acct = AccountHash(H256(h));
        dense_accts.push(acct);
        let mut slots = Vec::new();
        if i < num_megas {
            mega_accts.push(acct);
            let mut slist = Vec::with_capacity(slots_per_mega);
            for s in 0..slots_per_mega {
                let sh = SlotHash(keccak256(&format!("v4cmp-s-{i}-{s}").into_bytes()));
                slist.push(sh);
                slots.push((sh, U256::from_u64((s + 1) as u64)));
            }
            slots.sort_unstable_by_key(|(s, _)| *s);
            mega_slots.push(slist);
        }
        bulk.push((
            acct,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1_000_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk.sort_unstable_by_key(|(a, _, _)| *a);
    let bhash0 = keccak256(b"v4-vs-v3-genesis");

    let run_one = |label: &str, major: u16, path: &Path| -> H256 {
        let _ = std::fs::remove_file(path);
        let store = open_store(args.backend, path, true, args.queue_depth, args.workers);
        let cfg = Config::default()
            .cache_bytes(args.cache_bytes)
            .row_cache_bytes(4 * 1024 * 1024)
            .pin_upper_branches(true)
            .auto_checkpoint(true)
            .async_checkpoint(true)
            .checkpoint_lag(16);
        let t0 = Instant::now();
        let (db, bstats, init_root) = match major {
            6 => Database::bulk_load_v6_streaming(
                store,
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v6"),
            5 => Database::bulk_load_v5_streaming(
                store,
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v5"),
            4 => Database::bulk_load_v4_streaming(
                store,
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v4"),
            _ => Database::bulk_load_v3_streaming(
                store,
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v3"),
        };
        let bulk_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mstats = db.merkle_tree_stats().expect("merkle stats");
        db.shutdown().expect("shutdown init");
        drop(db);

        // Cold reopen so anchors & leaves start genuinely cold on block 1!
        let store2 = open_store(args.backend, path, false, args.queue_depth, args.workers);
        let db = Database::open(store2, cfg).expect("reopen");
        assert_eq!(db.state_root(), init_root);

        let mut cold_ms = 0.0f64;
        let mut cold_io_calls = 0u64;
        let mut cold_io_pages = 0u64;
        let mut steady_lat_ms: Vec<f64> = Vec::with_capacity(blocks);
        let mut steady_io_calls = 0u64;
        let mut steady_io_pages = 0u64;

        for blk in 1..=blocks {
            let parent = db.head_block();
            let bhash = keccak256(&format!("v4cmp-blk-{blk}").into_bytes());
            let mut upd_accts = Vec::with_capacity(64);
            let mut upd_stor = Vec::with_capacity(num_megas);
            let mut stor_hints = Vec::new();
            for j in 0..48usize {
                let a = dense_accts[(blk * 131 + j * 997) % dense_accts.len()];
                upd_accts.push((
                    a,
                    Some(AccountState {
                        nonce: (blk + 1) as u64,
                        balance: U256::from_u64(2_000_000 + (blk * 100 + j) as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
            }
            for m in 0..num_megas {
                let mut smuts = Vec::with_capacity(16);
                for k in 0..16usize {
                    let s = mega_slots[m][(blk * 47 + k * 499) % slots_per_mega];
                    smuts.push((s, Some(U256::from_u64((blk * 10_000 + m * 100 + k + 1) as u64))));
                    stor_hints.push((mega_accts[m], s));
                }
                upd_stor.push((mega_accts[m], smuts));
            }

            let io0 = db.io_stats();
            let tb = Instant::now();
            let rec = db
                .commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: blk as u64,
                    block_hash: bhash,
                    accounts: upd_accts,
                    storage: upd_stor,
                    wiped_storages: Vec::new(),
                })
                .expect("commit");
            let dt = tb.elapsed().as_secs_f64() * 1000.0;
            let io1 = db.io_stats();
            let calls = io1.read_calls - io0.read_calls;
            let pages = io1.read_pages_completed - io0.read_pages_completed;
            if blk == 1 {
                cold_ms = dt;
                cold_io_calls = calls;
                cold_io_pages = pages;
            } else {
                steady_lat_ms.push(dt);
                steady_io_calls += calls;
                steady_io_pages += pages;
            }
            let _ = rec.state_root;
        }
        let final_root = db.state_root();
        steady_lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = steady_lat_ms[steady_lat_ms.len() / 2];
        let p95 = steady_lat_ms[(steady_lat_ms.len() * 95) / 100];
        let avg_calls = steady_io_calls as f64 / steady_lat_ms.len().max(1) as f64;
        let avg_pages = steady_io_pages as f64 / steady_lat_ms.len().max(1) as f64;
        let m_desc = match mstats {
            Some(ms) => format!(
                "merkle_root(H={}, leaves={}, branches={})",
                ms.height, ms.leaf_pages, ms.branch_pages
            ),
            None => "unified".to_string(),
        };
        println!(
            "V6VsV5VsV4 [{label}] ({:?}, cache={}MiB) | bulk={bulk_ms:.0}ms size={:.2}MiB (leaves={}, branches={}) {m_desc} | cold_blk1={cold_ms:.2}ms (io_calls={cold_io_calls}, io_pages={cold_io_pages}) | steady p50={p50:.2}ms p95={p95:.2}ms (io_calls/blk={avg_calls:.1}, io_pages/blk={avg_pages:.1})",
            args.backend,
            args.cache_bytes / (1024 * 1024),
            bstats.physical_bytes as f64 / (1024.0 * 1024.0),
            bstats.leaf_pages,
            bstats.branch_pages,
        );
        db.shutdown().expect("shutdown");
        drop(db);
        let _ = std::fs::remove_file(path);
        final_root
    };

    let p_v4 = db_path.with_extension("cmp_v4.dat");
    let p_v5 = db_path.with_extension("cmp_v5.dat");
    let p_v6 = db_path.with_extension("cmp_v6.dat");
    let r4 = run_one("Format_v4", 4, &p_v4);
    let r5 = run_one("Format_v5", 5, &p_v5);
    let r6 = run_one("Format_v6", 6, &p_v6);
    assert_eq!(r4, r5, "Format v4 and Format v5 final state roots MUST match!");
    assert_eq!(r5, r6, "Format v5 and Format v6 final state roots MUST match!");
}

fn run_v7_vs_v6(db_path: &Path, args: &Args) {
    use ethrexdb::{BulkFlatAccount, FlatBlockUpdate, H256};

    // Dense Ethereum-like workload covering ALL three unsplit bucket populations:
    // 1. 48,000 EOAs concentrated into 32 D=3 buckets -> deep D=5/6/7 unsplit state buckets (~8-16 accts)
    // 2. 400 small/medium contracts (8..=16 slots each) -> unsplit D=0 storage buckets
    // 3. 16 mega-contracts x 3,072 slots each (49,152 slots) -> D=2 unsplit storage buckets (~12 slots/bucket)
    let num_accts = 48_000usize;
    let num_megas = 16usize;
    let slots_per_mega = 3_072usize;
    let num_small_contracts = 400usize;
    let blocks = args.blocks.clamp(20, 48);

    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(num_accts);
    let mut mega_accts: Vec<AccountHash> = Vec::with_capacity(num_megas);
    let mut mega_slots: Vec<Vec<SlotHash>> = Vec::with_capacity(num_megas);
    let mut small_accts: Vec<AccountHash> = Vec::with_capacity(num_small_contracts);
    let mut small_slots: Vec<Vec<SlotHash>> = Vec::with_capacity(num_small_contracts);
    let mut dense_accts: Vec<AccountHash> = Vec::with_capacity(num_accts);

    for i in 0..num_accts {
        let mut h = keccak256(&format!("v7cmp-acct-{i}").into_bytes()).0;
        h[0] = (i & 1) as u8;
        h[1] = (h[1] & 0x0f) | (((i >> 1) & 0x0f) as u8) << 4;
        let acct = AccountHash(H256(h));
        dense_accts.push(acct);
        let mut slots = Vec::new();
        if i < num_megas {
            mega_accts.push(acct);
            let mut slist = Vec::with_capacity(slots_per_mega);
            for s in 0..slots_per_mega {
                let sh = SlotHash(keccak256(&format!("v7cmp-m-{i}-{s}").into_bytes()));
                slist.push(sh);
                slots.push((sh, U256::from_u64((s + 1) as u64)));
            }
            slots.sort_unstable_by_key(|(s, _)| *s);
            mega_slots.push(slist);
        } else if i < num_megas + num_small_contracts {
            small_accts.push(acct);
            let nslots = 8 + (i % 9); // 8..=16 slots -> D=0 unsplit storage buckets!
            let mut slist = Vec::with_capacity(nslots);
            for s in 0..nslots {
                let sh = SlotHash(keccak256(&format!("v7cmp-sm-{i}-{s}").into_bytes()));
                slist.push(sh);
                slots.push((sh, U256::from_u64((s + 100) as u64)));
            }
            slots.sort_unstable_by_key(|(s, _)| *s);
            small_slots.push(slist);
        }
        bulk.push((
            acct,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1_000_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk.sort_unstable_by_key(|(a, _, _)| *a);
    let bhash0 = keccak256(b"v7-vs-v6-genesis");

    struct BenchResult {
        root: H256,
        file_bytes: u64,
        leaf_pages: u64,
        cold_0b_cold_ms: f64,
        cold_0b_p50_ms: f64,
        cold_0b_p99_ms: f64,
        cold_0b_drain_ms: f64,
        warm_p50_ms: f64,
        warm_p99_ms: f64,
        warm_post_ckpt_ms: f64,
        warm_drain_ms: f64,
        footer_stor_hits: u64,
        footer_state_hits: u64,
        footer_misses: u64,
    }

    let make_block_update = |blk: usize, parent: ethrexdb::BlockId| -> FlatBlockUpdate {
        let bhash = keccak256(&format!("v7cmp-blk-{blk}").into_bytes());
        let mut upd_accts = Vec::with_capacity(64);
        let mut upd_stor = Vec::with_capacity(num_megas + 32);
        // 64 EOA account updates across distinct unsplit state buckets.
        for j in 0..64usize {
            let idx = (num_megas + num_small_contracts)
                + ((blk * 173 + j * 709) % (num_accts - num_megas - num_small_contracts));
            let a = dense_accts[idx];
            upd_accts.push((
                a,
                Some(AccountState {
                    nonce: (blk + 1) as u64,
                    balance: U256::from_u64(2_000_000 + (blk * 100 + j) as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        // 32 small-contract D=0 unsplit storage updates (1 slot each).
        for j in 0..32usize {
            let ci = (blk * 29 + j * 11) % num_small_contracts;
            let s = small_slots[ci][(blk + j) % small_slots[ci].len()];
            upd_stor.push((
                small_accts[ci],
                vec![(s, Some(U256::from_u64((blk * 1_000 + j + 7) as u64)))],
            ));
        }
        // 8 mega-contracts x 16 slots each across distinct D=3/4 unsplit storage buckets.
        for m in 0..num_megas {
            let mut smuts = Vec::with_capacity(16);
            for k in 0..16usize {
                let s = mega_slots[m][(blk * 47 + k * 499) % slots_per_mega];
                smuts.push((s, Some(U256::from_u64((blk * 10_000 + m * 100 + k + 1) as u64))));
            }
            upd_stor.push((mega_accts[m], smuts));
        }
        FlatBlockUpdate {
            parent,
            block_number: blk as u64,
            block_hash: bhash,
            accounts: upd_accts,
            storage: upd_stor,
            wiped_storages: Vec::new(),
        }
    };

    let run_one = |label: &str, major: u16, run_dir: &Path| -> BenchResult {
        let path = run_dir.join(format!("cmp_v{major}.dat"));
        let store = open_store(args.backend, &path, true, args.queue_depth, args.workers);
        let init_cfg = Config::default()
            .cache_bytes(args.cache_bytes)
            .row_cache_bytes(4 * 1024 * 1024)
            .hot_subtree_cache_bytes_strict(0)
            .pin_upper_branches(true)
            .auto_checkpoint(false)
            .async_checkpoint(false);
        let t0 = Instant::now();
        let (db, bstats, init_root) = if major == 7 {
            Database::bulk_load_v7_streaming(
                store,
                init_cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v7")
        } else {
            Database::bulk_load_v6_streaming(
                store,
                init_cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .expect("bulk_load_v6")
        };
        let bulk_ms = t0.elapsed().as_secs_f64() * 1000.0;
        db.shutdown().expect("shutdown bulk");
        drop(db);
        let file_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

        // Phase A: Cold 0 B hot_subtree_cache mode (strictly 0 B, simulates cold 1 GiB SIGMA!).
        let cold_path = run_dir.join(format!("v{major}_cold0b.dat"));
        std::fs::copy(&path, &cold_path).expect("copy db for cold 0B run");
        let cold_cfg = Config::default()
            .cache_bytes(args.cache_bytes)
            .row_cache_bytes(4 * 1024 * 1024)
            .hot_subtree_cache_bytes_strict(0)
            .pin_upper_branches(true)
            .auto_checkpoint(true)
            .async_checkpoint(true)
            .checkpoint_lag(16);
        let cold_eff_hot = cold_cfg.effective_all_cache_budgets().3;
        let store_c = open_store(args.backend, &cold_path, false, args.queue_depth, args.workers);
        let db_c = Database::open(store_c, cold_cfg).expect("open cold 0B");
        assert_eq!(db_c.state_root(), init_root);
        let mut cold_0b_cold_ms = 0.0f64;
        let mut cold_lats: Vec<f64> = Vec::with_capacity(blocks);
        for blk in 1..=blocks {
            let upd = make_block_update(blk, db_c.head_block());
            let tb = Instant::now();
            let _ = db_c.commit_flat_v2(upd).expect("commit cold 0B");
            let dt = tb.elapsed().as_secs_f64() * 1000.0;
            if blk == 1 {
                cold_0b_cold_ms = dt;
            } else {
                cold_lats.push(dt);
            }
        }
        let t_drain_c = Instant::now();
        let _ = db_c.checkpoint_through(db_c.head_block().hash).expect("drain cold 0B");
        let cold_0b_drain_ms = t_drain_c.elapsed().as_secs_f64() * 1000.0;
        let fstats_c = db_c.v7_footer_stats();
        let root_c = db_c.state_root();
        db_c.shutdown().expect("shutdown cold 0B");
        drop(db_c);

        cold_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cold_0b_p50_ms = cold_lats[cold_lats.len() / 2];
        let cold_0b_p99_ms = cold_lats[(cold_lats.len() * 99) / 100];

        // Phase B: Warm mode (strict 16 MiB hot_subtree_cache + explicit 16-block checkpoint boundary!).
        let warm_cfg = Config::default()
            .cache_bytes(args.cache_bytes)
            .row_cache_bytes(4 * 1024 * 1024)
            .hot_subtree_cache_bytes_strict(16 * 1024 * 1024)
            .pin_upper_branches(true)
            .auto_checkpoint(true)
            .async_checkpoint(true)
            .checkpoint_lag(16);
        let warm_eff_hot = warm_cfg.effective_all_cache_budgets().3;
        let store_w = open_store(args.backend, &path, false, args.queue_depth, args.workers);
        let db_w = Database::open(store_w, warm_cfg).expect("open warm");
        let mut warm_lats: Vec<f64> = Vec::with_capacity(blocks);
        let mut warm_post_ckpt_ms = 0.0f64;
        for blk in 1..=blocks {
            if blk == 17 {
                // Force synchronous 16-block checkpoint boundary so hot caches invalidate!
                let _ = db_w.checkpoint_through(db_w.head_block().hash).expect("ckpt 16");
            }
            let upd = make_block_update(blk, db_w.head_block());
            let tb = Instant::now();
            let _ = db_w.commit_flat_v2(upd).expect("commit warm");
            let dt = tb.elapsed().as_secs_f64() * 1000.0;
            if blk == 17 {
                warm_post_ckpt_ms = dt;
            }
            if blk > 1 {
                warm_lats.push(dt);
            }
        }
        let t_drain_w = Instant::now();
        let _ = db_w.checkpoint_through(db_w.head_block().hash).expect("drain warm");
        let warm_drain_ms = t_drain_w.elapsed().as_secs_f64() * 1000.0;
        let root_w = db_w.state_root();
        assert_eq!(root_c, root_w, "{label}: cold 0B vs warm state_root mismatch!");
        db_w.shutdown().expect("shutdown warm");
        drop(db_w);

        warm_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let warm_p50_ms = warm_lats[warm_lats.len() / 2];
        let warm_p99_ms = warm_lats[(warm_lats.len() * 99) / 100];

        println!(
            "{label}: size={:.2} MiB (leaves={}, bulk={:.1}ms) | \
             0B-hot({}B): cold1={:.2}ms p50={:.2}ms p99={:.2}ms drain={:.2}ms | \
             warm({}MiB): p50={:.2}ms p99={:.2}ms post_ckpt17={:.2}ms drain={:.2}ms | \
             v7_footer(stor_hits={} state_hits={} misses={})",
            file_bytes as f64 / (1024.0 * 1024.0),
            bstats.leaf_pages,
            bulk_ms,
            cold_eff_hot,
            cold_0b_cold_ms,
            cold_0b_p50_ms,
            cold_0b_p99_ms,
            cold_0b_drain_ms,
            warm_eff_hot / (1024 * 1024),
            warm_p50_ms,
            warm_p99_ms,
            warm_post_ckpt_ms,
            warm_drain_ms,
            fstats_c.storage_auth_hits,
            fstats_c.state_auth_hits,
            fstats_c.footer_misses,
        );
        BenchResult {
            root: root_w,
            file_bytes,
            leaf_pages: bstats.leaf_pages,
            cold_0b_cold_ms,
            cold_0b_p50_ms,
            cold_0b_p99_ms,
            cold_0b_drain_ms,
            warm_p50_ms,
            warm_p99_ms,
            warm_post_ckpt_ms,
            warm_drain_ms,
            footer_stor_hits: fstats_c.storage_auth_hits,
            footer_state_hits: fstats_c.state_auth_hits,
            footer_misses: fstats_c.footer_misses,
        }
    };

    let base_dir = db_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    let run_dir = base_dir.join(format!(
        "ethrexdb-v7-vs-v6-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&run_dir).expect("create isolated v7-vs-v6 temp dir");
    let r6 = run_one("Format_v6", 6, &run_dir);
    let r7 = run_one("Format_v7", 7, &run_dir);
    let _ = std::fs::remove_dir_all(&run_dir);
    assert_eq!(r6.root, r7.root, "Format v6 and Format v7 final state roots MUST match!");
    let disk_delta_pct =
        ((r7.file_bytes as f64 / r6.file_bytes.max(1) as f64) - 1.0) * 100.0;
    let cold_speedup = r6.cold_0b_p50_ms / r7.cold_0b_p50_ms.max(0.001);
    let warm_speedup = r6.warm_p50_ms / r7.warm_p50_ms.max(0.001);
    let post_ckpt_speedup = r6.warm_post_ckpt_ms / r7.warm_post_ckpt_ms.max(0.001);
    println!(
        "SUMMARY v7-vs-v6: disk_overhead={:+.2}% (leaves {} vs {}) | \
         0B-hot p50 speedup={:.2}x (p99 {:.2}ms vs {:.2}ms, cold1 {:.2}ms vs {:.2}ms, drain {:.2}ms vs {:.2}ms) | \
         warm p50 speedup={:.2}x (p99 {:.2}ms vs {:.2}ms, drain {:.2}ms vs {:.2}ms) | \
         post-ckpt17 speedup={:.2}x | v7_footer_hits={} (stor={} state={}, misses={})",
        disk_delta_pct,
        r7.leaf_pages,
        r6.leaf_pages,
        cold_speedup,
        r7.cold_0b_p99_ms,
        r6.cold_0b_p99_ms,
        r7.cold_0b_cold_ms,
        r6.cold_0b_cold_ms,
        r7.cold_0b_drain_ms,
        r6.cold_0b_drain_ms,
        warm_speedup,
        r7.warm_p99_ms,
        r6.warm_p99_ms,
        r7.warm_drain_ms,
        r6.warm_drain_ms,
        post_ckpt_speedup,
        r7.footer_stor_hits + r7.footer_state_hits,
        r7.footer_stor_hits,
        r7.footer_state_hits,
        r7.footer_misses,
    );
}

fn run_m14(db_path: &Path, args: &Args) {
    use ethrexdb::{BulkFlatAccount, H256, keccak256_batch, simd_keccak_lanes};

    // 1. Multi-Lane SIMD Keccak-256 microbench (80B leaves + 532B branches).
    let lanes = simd_keccak_lanes();
    let leaves: Vec<[u8; 80]> = (0..64)
        .map(|i| std::array::from_fn(|j| ((i * 31 + j * 17) & 0xff) as u8))
        .collect();
    let leaf_refs: Vec<&[u8]> = leaves.iter().map(|b| b.as_slice()).collect();
    let branches: Vec<[u8; 532]> = (0..64)
        .map(|i| std::array::from_fn(|j| ((i * 13 + j * 29) & 0xff) as u8))
        .collect();
    let branch_refs: Vec<&[u8]> = branches.iter().map(|b| b.as_slice()).collect();
    let mut out = vec![H256::ZERO; 64];
    let iters = 10_000usize;

    let t0 = Instant::now();
    let mut s_acc = 0u8;
    for _ in 0..iters {
        for (i, inp) in leaf_refs.iter().enumerate() {
            out[i] = keccak256(inp);
        }
        s_acc ^= out[0].as_bytes()[0];
    }
    let leaf_scalar_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut v_acc = 0u8;
    for _ in 0..iters {
        keccak256_batch(&leaf_refs, &mut out);
        v_acc ^= out[0].as_bytes()[0];
    }
    let leaf_simd_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s_acc, v_acc);

    let t2 = Instant::now();
    for _ in 0..iters {
        for (i, inp) in branch_refs.iter().enumerate() {
            out[i] = keccak256(inp);
        }
        s_acc ^= out[0].as_bytes()[0];
    }
    let br_scalar_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    for _ in 0..iters {
        keccak256_batch(&branch_refs, &mut out);
        v_acc ^= out[0].as_bytes()[0];
    }
    let br_simd_ms = t3.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s_acc, v_acc);

    println!(
        "M14 Keccak-SIMD (lanes={lanes}, 640k hashes) | 80B leaf: scalar={leaf_scalar_ms:.2}ms simd={leaf_simd_ms:.2}ms ({:.2}x) | 532B branch: scalar={br_scalar_ms:.2}ms simd={br_simd_ms:.2}ms ({:.2}x)",
        leaf_scalar_ms / leaf_simd_ms,
        br_scalar_ms / br_simd_ms,
    );

    // 2. Empty-SLOAD rejection benchmark on Format v3 mega-contract DB (`O_DIRECT` or chosen backend).
    let num_slots = args.num_slots.max(100_000);
    let num_contracts = 4usize;
    let slots_per_c = num_slots / num_contracts;
    let mut contracts: Vec<AccountHash> = (0..num_contracts)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0..8].copy_from_slice(&(i as u64 + 1).to_be_bytes());
            AccountHash(keccak256(&b))
        })
        .collect();
    contracts.sort_unstable();

    let mut bulk_accounts: Vec<BulkFlatAccount> = Vec::with_capacity(num_contracts);
    for (ci, &acct) in contracts.iter().enumerate() {
        let mut slots = Vec::with_capacity(slots_per_c);
        for s in 0..slots_per_c {
            let mut b = [0u8; 32];
            b[0..8].copy_from_slice(&(ci as u64).to_be_bytes());
            b[8..16].copy_from_slice(&(s as u64).to_be_bytes());
            slots.push((SlotHash(keccak256(&b)), U256::from((s + 1) as u64)));
        }
        slots.sort_unstable_by_key(|(s, _)| *s);
        bulk_accounts.push((
            acct,
            AccountState {
                nonce: 1,
                balance: U256::from(1000u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }

    let bhash0 = keccak256(b"m14-genesis");
    let cfg = Config {
        cache_bytes: 8 * 1024 * 1024,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        hot_subtree_cache_bytes: 0,
        hot_subtree_cache_env_override: true,
        storage_row_cache_bytes: None,
        pin_upper_branches: true,
        preallocate_page_frames: false,
        ring_capacity: 16,
        overlay_budget_bytes: 64 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        checkpoint_lag: Some(16),
        max_pending_sealed: 16,
        exec_spec_worker_cap: None,
    };
    let store = open_store(args.backend, db_path, true, args.queue_depth, args.workers);
    let (db, _bstats, _root) = Database::bulk_load_v3_streaming(
        store,
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk_accounts.into_iter().map(Ok::<_, ethrexdb::BulkError>),
    )
    .expect("bulk_load_v3_streaming");
    let sflt_path = db_path.with_extension("sflt");
    let t_bld = Instant::now();
    let fstats = db
        .build_storage_filter(4 * 1024 * 1024, 0)
        .expect("build_storage_filter");
    let build_ms = t_bld.elapsed().as_secs_f64() * 1000.0;
    let t_save = Instant::now();
    assert!(db.save_storage_filter(&sflt_path).expect("save sflt"));
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
    db.shutdown().expect("shutdown");
    drop(db);

    let probes: Vec<(AccountHash, SlotHash)> = (0..10_000usize)
        .map(|i| {
            let acct = contracts[i % num_contracts];
            let mut b = [0u8; 32];
            b[0..8].copy_from_slice(&0xdead_beef_u64.to_be_bytes());
            b[8..16].copy_from_slice(&(i as u64).to_be_bytes());
            (acct, SlotHash(keccak256(&b)))
        })
        .collect();

    // Run A: Cold reopen WITHOUT StorageSlotFilter
    let store_a = open_store(args.backend, db_path, false, args.queue_depth, args.workers);
    let db_a = Database::open(store_a, cfg).expect("open A");
    let snap_a = db_a.begin_read(At::Head).expect("snap A");
    let io_a0 = db_a.io_stats();
    let ta = Instant::now();
    for &(acct, slot) in &probes {
        assert_eq!(snap_a.storage(acct, slot).expect("sload A"), None);
    }
    let dt_a_ms = ta.elapsed().as_secs_f64() * 1000.0;
    let reads_a = db_a.io_stats().read_calls - io_a0.read_calls;
    drop(snap_a);
    db_a.shutdown().expect("shutdown A");
    drop(db_a);

    // Run B: Cold reopen WITH StorageSlotFilter loaded from `.sflt` sidecar!
    let store_b = open_store(args.backend, db_path, false, args.queue_depth, args.workers);
    let db_b = Database::open(store_b, cfg).expect("open B");
    let t_load = Instant::now();
    let loaded = db_b
        .load_storage_filter(&sflt_path)
        .expect("load sflt")
        .expect("sidecar valid");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let snap_b = db_b.begin_read(At::Head).expect("snap B");
    let io_b0 = db_b.io_stats();
    let tb = Instant::now();
    for &(acct, slot) in &probes {
        assert_eq!(snap_b.storage(acct, slot).expect("sload B"), None);
    }
    let dt_b_ms = tb.elapsed().as_secs_f64() * 1000.0;
    let reads_b = db_b.io_stats().read_calls - io_b0.read_calls;
    let after_stats = db_b.storage_filter_stats().unwrap();
    drop(snap_b);
    db_b.shutdown().expect("shutdown B");
    drop(db_b);
    let _ = std::fs::remove_file(&sflt_path);

    println!(
        "M14 Empty-SLOAD ({num_slots} slots, {:?}, 10k cold absent SLOADs) | build={build_ms:.1}ms save={save_ms:.1}ms load={load_ms:.1}ms mem={:.1}KiB ({} slots)",
        args.backend,
        fstats.memory_bytes as f64 / 1024.0,
        loaded.covered_slots,
    );
    println!(
        "  NO-FILTER: {dt_a_ms:.2}ms ({:.2}us/op) io_reads={reads_a} | WITH-FILTER: {dt_b_ms:.2}ms ({:.2}us/op) io_reads={reads_b} | speedup={:.1}x io_reduction={:.2}% (rejects={}/{})",
        dt_a_ms * 1000.0 / probes.len() as f64,
        dt_b_ms * 1000.0 / probes.len() as f64,
        dt_a_ms / dt_b_ms,
        (1.0 - (reads_b as f64 / reads_a.max(1) as f64)) * 100.0,
        after_stats.rejects,
        after_stats.checks,
    );
}
