mod engines;
mod sys;
mod workload;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::engines::{
    COLD_CACHE_BYTES, EngineId, EngineMetadata, LoadResult, ReadPhaseResult, SFLT_BUDGET_BYTES,
    WARM_CACHE_BYTES, WritePhaseResult, run_cold_batch_storage, run_load_phase, run_read_subphase,
    run_write_phase,
};
use crate::sys::{HardwareInfo, MAX_COLD_RESIDENCY_PCT};
use crate::workload::{
    BatchLatencyStats, ContractLayout, DatasetSpec, OpLatencyStats, QuerySuite,
    generate_block_mutations, write_sorted_fixture,
};

#[derive(Clone, Debug)]
struct Cli {
    accounts: usize,
    slots: usize,
    seed: u64,
    warm_ops: usize,
    os_ops: usize,
    cold_ops: usize,
    miss_warm_ops: usize,
    miss_cold_ops: usize,
    batch_count: usize,
    batch_size: usize,
    commit_blocks: usize,
    commit_slots: usize,
    commit_accounts: usize,
    data_dir: PathBuf,
    output: PathBuf,
    engines: Vec<EngineId>,
    keep_dbs: bool,
    // Internal isolated worker subprocess mode:
    worker_engine: Option<EngineId>,
    worker_phase: Option<String>,
    worker_run_dir: Option<PathBuf>,
    worker_result_file: Option<PathBuf>,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            accounts: 400_000,
            slots: 8_000_000,
            seed: 0xE74E_DB06_2026_0001,
            warm_ops: 250_000,
            os_ops: 100_000,
            cold_ops: 10_000,
            miss_warm_ops: 100_000,
            miss_cold_ops: 10_000,
            batch_count: 250,
            batch_size: 64,
            commit_blocks: 100,
            commit_slots: 500,
            commit_accounts: 100,
            data_dir: std::env::temp_dir(),
            output: PathBuf::from("suite_a_results.json"),
            engines: EngineId::all().to_vec(),
            keep_dbs: false,
            worker_engine: None,
            worker_phase: None,
            worker_run_dir: None,
            worker_result_file: None,
        }
    }
}

fn parse_cli() -> Cli {
    let mut cli = Cli::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let k = args[i].as_str();
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value for {k}"))
        };
        match k {
            "--accounts" => cli.accounts = next(&mut i).parse().expect("--accounts"),
            "--slots" => cli.slots = next(&mut i).parse().expect("--slots"),
            "--seed" => {
                let s = next(&mut i);
                cli.seed = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
                {
                    u64::from_str_radix(hex, 16).expect("--seed hex")
                } else {
                    s.parse().expect("--seed")
                };
            }
            "--warm-ops" => cli.warm_ops = next(&mut i).parse().expect("--warm-ops"),
            "--os-ops" => cli.os_ops = next(&mut i).parse().expect("--os-ops"),
            "--cold-ops" => cli.cold_ops = next(&mut i).parse().expect("--cold-ops"),
            "--miss-warm-ops" => cli.miss_warm_ops = next(&mut i).parse().expect("--miss-warm-ops"),
            "--miss-cold-ops" => cli.miss_cold_ops = next(&mut i).parse().expect("--miss-cold-ops"),
            "--batch-count" => cli.batch_count = next(&mut i).parse().expect("--batch-count"),
            "--batch-size" => cli.batch_size = next(&mut i).parse().expect("--batch-size"),
            "--commit-blocks" => cli.commit_blocks = next(&mut i).parse().expect("--commit-blocks"),
            "--commit-slots" => cli.commit_slots = next(&mut i).parse().expect("--commit-slots"),
            "--commit-accounts" => {
                cli.commit_accounts = next(&mut i).parse().expect("--commit-accounts")
            }
            "--data-dir" => cli.data_dir = PathBuf::from(next(&mut i)),
            "--output" => cli.output = PathBuf::from(next(&mut i)),
            "--engines" => {
                let mut seen = BTreeSet::new();
                cli.engines = next(&mut i)
                    .split(',')
                    .map(|s| {
                        let eng = EngineId::from_str(s.trim())
                            .unwrap_or_else(|| panic!("unknown engine {s}"));
                        assert!(
                            seen.insert(eng),
                            "duplicate engine id in --engines: {}",
                            eng.as_str()
                        );
                        eng
                    })
                    .collect();
                assert!(!cli.engines.is_empty(), "--engines must not be empty");
            }
            "--keep-dbs" => cli.keep_dbs = true,
            "--worker-engine" => {
                let s = next(&mut i);
                cli.worker_engine = Some(EngineId::from_str(&s).expect("--worker-engine"));
            }
            "--worker-phase" => cli.worker_phase = Some(next(&mut i)),
            "--worker-run-dir" => cli.worker_run_dir = Some(PathBuf::from(next(&mut i))),
            "--worker-result" => cli.worker_result_file = Some(PathBuf::from(next(&mut i))),
            "--help" | "-h" => {
                eprintln!(
                    "ethrexdb-compare-bench [--accounts N] [--slots N] [--seed 0xHEX] [--data-dir PARENT] [--output JSON] [--engines list] [--keep-dbs]"
                );
                std::process::exit(0);
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }
    cli
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BenchmarkConfig {
    warm_cache_mib: usize,
    cold_cache_mib: usize,
    sflt_budget_mib: usize,
    warm_ops: usize,
    os_ops: usize,
    cold_ops: usize,
    miss_warm_ops: usize,
    miss_cold_ops: usize,
    batch_count: usize,
    batch_size: usize,
    commit_blocks: usize,
    commit_slots_per_block: usize,
    commit_accounts_per_block: usize,
    zipf_exponent: f64,
    zipf_method: String,
    bulk_load_input_method: String,
    cold_eviction_method: String,
    max_cold_residency_pct: f64,
    isolation_method: String,
    parity_method: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct EngineFullResult {
    metadata: EngineMetadata,
    load: LoadResult,
    reads: ReadPhaseResult,
    writes: WritePhaseResult,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SuiteAReport {
    schema_version: u32,
    ethrexdb_commit: String,
    hardware: HardwareInfo,
    config: BenchmarkConfig,
    dataset: DatasetSpec,
    parity_verified: bool,
    engines: Vec<EngineFullResult>,
}

struct RunDirGuard {
    path: PathBuf,
    keep: bool,
}

impl Drop for RunDirGuard {
    fn drop(&mut self) {
        if !self.keep
            && let Err(e) = fs::remove_dir_all(&self.path)
        {
            eprintln!(
                "warning: failed to clean up run dir {}: {e}",
                self.path.display()
            );
        }
    }
}

/// Create a unique, exclusively owned run directory inside `parent` so cleanup can NEVER delete
/// pre-existing user files or collide with concurrent benchmark runs.
fn create_exclusive_run_dir(parent: &Path) -> PathBuf {
    fs::create_dir_all(parent).expect("create --data-dir parent");
    let pid = std::process::id();
    for attempt in 0..1000u64 {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let candidate = parent.join(format!("ethrexdb-bench-run-{pid}-{ns}-{attempt}"));
        match fs::create_dir(&candidate) {
            Ok(()) => return candidate,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!(
                "failed to create exclusive run dir {}: {e}",
                candidate.display()
            ),
        }
    }
    panic!(
        "exhausted attempts to create unique run directory under {}",
        parent.display()
    );
}

fn spawn_worker(cli: &Cli, run_dir: &Path, engine: EngineId, phase: &str, result_file: &Path) {
    let exe = std::env::current_exe().expect("current_exe");
    let mut cmd = Command::new(exe);
    cmd.args([
        "--accounts",
        &cli.accounts.to_string(),
        "--slots",
        &cli.slots.to_string(),
        "--seed",
        &format!("0x{:016x}", cli.seed),
        "--warm-ops",
        &cli.warm_ops.to_string(),
        "--os-ops",
        &cli.os_ops.to_string(),
        "--cold-ops",
        &cli.cold_ops.to_string(),
        "--miss-warm-ops",
        &cli.miss_warm_ops.to_string(),
        "--miss-cold-ops",
        &cli.miss_cold_ops.to_string(),
        "--batch-count",
        &cli.batch_count.to_string(),
        "--batch-size",
        &cli.batch_size.to_string(),
        "--commit-blocks",
        &cli.commit_blocks.to_string(),
        "--commit-slots",
        &cli.commit_slots.to_string(),
        "--commit-accounts",
        &cli.commit_accounts.to_string(),
        "--worker-engine",
        engine.as_str(),
        "--worker-phase",
        phase,
        "--worker-run-dir",
        run_dir.to_str().unwrap(),
        "--worker-result",
        result_file.to_str().unwrap(),
    ]);
    let status = cmd.status().expect("spawn worker subprocess");
    assert!(
        status.success(),
        "worker subprocess failed for engine={} phase={} (status={status})",
        engine.as_str(),
        phase
    );
}

fn run_worker(cli: &Cli, run_dir: &Path, engine: EngineId, phase: &str, result_file: &Path) {
    let layout = ContractLayout::build(cli.seed, cli.accounts, cli.slots);
    let eng_dir = run_dir.join(engine.as_str());
    let fixture_path = run_dir.join("sorted_dataset_fixture.bin");
    match phase {
        "load" => {
            let res = run_load_phase(engine, &eng_dir, &fixture_path, &layout);
            fs::write(result_file, serde_json::to_vec_pretty(&res).unwrap()).unwrap();
        }
        "write" => {
            let blocks = generate_block_mutations(
                &layout,
                cli.commit_blocks,
                cli.commit_slots,
                cli.commit_accounts,
            );
            let res = run_write_phase(engine, &eng_dir, &blocks);
            fs::write(result_file, serde_json::to_vec_pretty(&res).unwrap()).unwrap();
        }
        "cold_batch_storage" => {
            let queries = QuerySuite::generate(
                &layout,
                cli.warm_ops,
                cli.os_ops,
                cli.cold_ops,
                cli.miss_warm_ops,
                cli.miss_cold_ops,
                cli.batch_count,
                cli.batch_size,
            );
            let res = run_cold_batch_storage(engine, &eng_dir, &queries);
            fs::write(result_file, serde_json::to_vec_pretty(&res).unwrap()).unwrap();
        }
        read_subphase => {
            let queries = QuerySuite::generate(
                &layout,
                cli.warm_ops,
                cli.os_ops,
                cli.cold_ops,
                cli.miss_warm_ops,
                cli.miss_cold_ops,
                cli.batch_count,
                cli.batch_size,
            );
            let res = run_read_subphase(engine, &eng_dir, read_subphase, &queries);
            fs::write(result_file, serde_json::to_vec_pretty(&res).unwrap()).unwrap();
        }
    }
}

fn detect_git_commit() -> String {
    Command::new("git")
        .args(["rev-parse", "--short=7", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn main() {
    let cli = parse_cli();
    if let (Some(eng), Some(phase), Some(run_dir), Some(res_file)) = (
        cli.worker_engine,
        cli.worker_phase.as_deref(),
        cli.worker_run_dir.as_deref(),
        cli.worker_result_file.as_deref(),
    ) {
        run_worker(&cli, run_dir, eng, phase, res_file);
        return;
    }

    let run_dir = create_exclusive_run_dir(&cli.data_dir);
    let _run_dir_guard = RunDirGuard {
        path: run_dir.clone(),
        keep: cli.keep_dbs,
    };
    let worker_tmp = run_dir.join("_worker_results");
    fs::create_dir(&worker_tmp).expect("create worker tmp");

    let layout = ContractLayout::build(cli.seed, cli.accounts, cli.slots);
    let dataset = layout.dataset_spec();
    let hardware = HardwareInfo::detect();

    eprintln!(
        "=== EthrexDB Comparison Benchmark Suite ===\nHost: {} | CPU: {} ({} threads) | RAM: {:.1} GiB | Kernel: {}\nDataset: {} accounts, {} storage slots ({:.1} MiB logical KV, seed={}, keccak_fp={})\nExclusive run dir: {}",
        hardware.hostname,
        hardware.cpu_model,
        hardware.logical_cpus,
        hardware.total_ram_gib,
        hardware.kernel,
        dataset.num_accounts,
        dataset.num_slots,
        dataset.logical_total_bytes as f64 / (1024.0 * 1024.0),
        dataset.seed_hex,
        dataset.dataset_keccak256_prefix,
        run_dir.display(),
    );

    let fixture_path = run_dir.join("sorted_dataset_fixture.bin");
    eprintln!("Generating shared pre-sorted binary fixture once for all engines...");
    write_sorted_fixture(&layout, &fixture_path).expect("write shared sorted fixture");
    eprintln!(
        "Shared fixture ready ({:.1} MiB).",
        fs::metadata(&fixture_path).unwrap().len() as f64 / (1024.0 * 1024.0)
    );

    let mut engine_results = Vec::with_capacity(cli.engines.len());

    for &eng in &cli.engines {
        eprintln!(
            "\n--- Engine: {} ({}) ---",
            eng.as_str(),
            eng.metadata().semantic_tier
        );

        // 1. Independent Bulk Load (every engine streams the exact same pre-sorted fixture!)
        let load_path = worker_tmp.join(format!("{}_load.json", eng.as_str()));
        spawn_worker(&cli, &run_dir, eng, "load", &load_path);
        let load: LoadResult = serde_json::from_slice(&fs::read(&load_path).unwrap()).unwrap();
        eprintln!(
            "  [load] total={:.1}ms (bulk={:.1}ms, sidecars={:.1}ms) | disk={:.1} MiB (alloc={:.1} MiB, {:.1} B/key) | WA={:.2}x | peakRSS={:.1} MiB",
            load.total_load_ms,
            load.bulk_load_ms,
            load.sidecars_ms,
            load.disk_bytes as f64 / (1024.0 * 1024.0),
            load.disk_allocated_bytes as f64 / (1024.0 * 1024.0),
            load.bytes_per_key,
            load.write_amplification,
            load.peak_rss_mib,
        );

        // 2. Isolated Read Subphases
        let run_r = |phase: &str| -> OpLatencyStats {
            let res_path = worker_tmp.join(format!("{}_{phase}.json", eng.as_str()));
            spawn_worker(&cli, &run_dir, eng, phase, &res_path);
            let st: OpLatencyStats = serde_json::from_slice(&fs::read(&res_path).unwrap()).unwrap();
            eprintln!(
                "  [{phase:20}] ops/s={:10.1} | p50={:7.2}us p95={:7.2}us p99={:7.2}us | rss={:6.1}MiB{}",
                st.ops_per_sec,
                st.p50_us,
                st.p95_us,
                st.p99_us,
                st.peak_rss_mib,
                st.resident_pct_after_evict
                    .map(|p| format!(" | mincore={p:.2}%"))
                    .unwrap_or_default(),
            );
            st
        };

        let warm_zipf_storage = run_r("warm_zipf_storage");
        let warm_zipf_accounts = run_r("warm_zipf_accounts");
        let os_uniform_storage = run_r("os_uniform_storage");
        let cold_uniform_storage = run_r("cold_uniform_storage");

        let batch_path = worker_tmp.join(format!("{}_cold_batch_storage.json", eng.as_str()));
        spawn_worker(&cli, &run_dir, eng, "cold_batch_storage", &batch_path);
        let cold_batch_storage: BatchLatencyStats =
            serde_json::from_slice(&fs::read(&batch_path).unwrap()).unwrap();
        eprintln!(
            "  [cold_batch_storage  ] ops/s={:10.1} | amort={:6.2}us/key | batch p50={:6.3}ms p95={:6.3}ms p99={:6.3}ms | rss={:6.1}MiB | mincore={:.2}%",
            cold_batch_storage.ops_per_sec,
            cold_batch_storage.amortized_us_per_key,
            cold_batch_storage.p50_batch_ms,
            cold_batch_storage.p95_batch_ms,
            cold_batch_storage.p99_batch_ms,
            cold_batch_storage.peak_rss_mib,
            cold_batch_storage.resident_pct_after_evict.unwrap_or(0.0),
        );

        let warm_missing_storage = run_r("warm_missing_storage");
        let cold_missing_storage = run_r("cold_missing_storage");

        let reads = ReadPhaseResult {
            warm_zipf_storage,
            warm_zipf_accounts,
            os_uniform_storage,
            cold_uniform_storage,
            cold_batch_storage,
            warm_missing_storage,
            cold_missing_storage,
        };

        // 3. Sustained Durable Block Commits + Post-Write Reopen Verification
        let write_path = worker_tmp.join(format!("{}_write.json", eng.as_str()));
        spawn_worker(&cli, &run_dir, eng, "write", &write_path);
        let writes: WritePhaseResult =
            serde_json::from_slice(&fs::read(&write_path).unwrap()).unwrap();
        eprintln!(
            "  [write_{:03}_blocks   ] muts={} ({}a/{}p/{}d) | mean={:6.2}ms p50={:6.2}ms p95={:6.2}ms p99={:6.2}ms | WA={:6.2}x | peakRSS={:6.1}MiB | reopen_ok={}",
            writes.blocks,
            writes.total_mutations,
            writes.account_updates,
            writes.slot_puts,
            writes.slot_deletes,
            writes.mean_block_ms,
            writes.p50_block_ms,
            writes.p95_block_ms,
            writes.p99_block_ms,
            writes.write_amplification,
            writes.peak_rss_mib,
            writes.post_write_reopen_verified,
        );

        engine_results.push(EngineFullResult {
            metadata: eng.metadata(),
            load,
            reads,
            writes,
        });
    }

    // Verify full-byte Keccak-256 read parity & exact hit/miss counts across >= 2 engines!
    let mut expected_checks: BTreeMap<&'static str, (String, usize, usize)> = BTreeMap::new();
    for er in &engine_results {
        let checks: [(&'static str, &str, usize, usize); 7] = [
            (
                "warm_zipf_storage",
                &er.reads.warm_zipf_storage.checksum_keccak256,
                er.reads.warm_zipf_storage.hits,
                er.reads.warm_zipf_storage.misses,
            ),
            (
                "warm_zipf_accounts",
                &er.reads.warm_zipf_accounts.checksum_keccak256,
                er.reads.warm_zipf_accounts.hits,
                er.reads.warm_zipf_accounts.misses,
            ),
            (
                "os_uniform_storage",
                &er.reads.os_uniform_storage.checksum_keccak256,
                er.reads.os_uniform_storage.hits,
                er.reads.os_uniform_storage.misses,
            ),
            (
                "cold_uniform_storage",
                &er.reads.cold_uniform_storage.checksum_keccak256,
                er.reads.cold_uniform_storage.hits,
                er.reads.cold_uniform_storage.misses,
            ),
            (
                "cold_batch_storage",
                &er.reads.cold_batch_storage.checksum_keccak256,
                er.reads.cold_batch_storage.hits,
                er.reads.cold_batch_storage.misses,
            ),
            (
                "warm_missing_storage",
                &er.reads.warm_missing_storage.checksum_keccak256,
                er.reads.warm_missing_storage.hits,
                er.reads.warm_missing_storage.misses,
            ),
            (
                "cold_missing_storage",
                &er.reads.cold_missing_storage.checksum_keccak256,
                er.reads.cold_missing_storage.hits,
                er.reads.cold_missing_storage.misses,
            ),
        ];
        for (name, csum, hits, misses) in checks {
            if let Some((prev_csum, prev_hits, prev_misses)) = expected_checks.get(name) {
                assert_eq!(
                    (prev_csum.as_str(), *prev_hits, *prev_misses),
                    (csum, hits, misses),
                    "PARITY MISMATCH on {name} for engine {}",
                    er.metadata.id
                );
            } else {
                expected_checks.insert(name, (csum.to_string(), hits, misses));
            }
        }
    }

    // Verify all EthrexDB configurations produced bit-identical genesis & post-write state roots!
    let load_roots: Vec<(&str, &str)> = engine_results
        .iter()
        .filter_map(|e| {
            e.load
                .state_root
                .as_deref()
                .map(|r| (e.metadata.id.as_str(), r))
        })
        .collect();
    for pair in load_roots.windows(2) {
        assert_eq!(
            pair[0].1, pair[1].1,
            "EthrexDB load state_root mismatch between {} and {}",
            pair[0].0, pair[1].0
        );
    }
    let write_roots: Vec<(&str, &str)> = engine_results
        .iter()
        .filter_map(|e| {
            e.writes
                .final_state_root
                .as_deref()
                .map(|r| (e.metadata.id.as_str(), r))
        })
        .collect();
    for pair in write_roots.windows(2) {
        assert_eq!(
            pair[0].1, pair[1].1,
            "EthrexDB post-write state_root mismatch between {} and {}",
            pair[0].0, pair[1].0
        );
    }

    let distinct_engines: BTreeSet<&str> = engine_results
        .iter()
        .map(|e| e.metadata.id.as_str())
        .collect();
    assert_eq!(
        distinct_engines.len(),
        engine_results.len(),
        "duplicate engine configurations are not permitted"
    );
    let parity_verified = distinct_engines.len() >= 2;
    if parity_verified {
        eprintln!(
            "\n=== FULL-BYTE KECCAK-256 READ PARITY: 100% BIT-IDENTICAL ACROSS ALL {} ENGINES ===",
            engine_results.len()
        );
    } else {
        eprintln!("\n=== SINGLE-ENGINE RUN: cross-engine parity_verified=false ===");
    }

    let report = SuiteAReport {
        schema_version: 2,
        ethrexdb_commit: detect_git_commit(),
        hardware,
        config: BenchmarkConfig {
            warm_cache_mib: WARM_CACHE_BYTES / (1024 * 1024),
            cold_cache_mib: COLD_CACHE_BYTES / (1024 * 1024),
            sflt_budget_mib: SFLT_BUDGET_BYTES / (1024 * 1024),
            warm_ops: cli.warm_ops,
            os_ops: cli.os_ops,
            cold_ops: cli.cold_ops,
            miss_warm_ops: cli.miss_warm_ops,
            miss_cold_ops: cli.miss_cold_ops,
            batch_count: cli.batch_count,
            batch_size: cli.batch_size,
            commit_blocks: cli.commit_blocks,
            commit_slots_per_block: cli.commit_slots,
            commit_accounts_per_block: cli.commit_accounts,
            zipf_exponent: 1.05,
            zipf_method: "Exact Hörmann-Derflinger discrete Zipf(1.05) over full 0..N universe with coprime modular permutation across contracts".to_string(),
            bulk_load_input_method: "Pre-generated sorted binary fixture warmed in OS page cache before timing (zero synthetic hashing/sorting inside engine timers)".to_string(),
            cold_eviction_method: "Fail-closed posix_fadvise(POSIX_FADV_DONTNEED) + mincore(2) residency check; EthrexDB direct uses Linux io_uring O_DIRECT".to_string(),
            max_cold_residency_pct: MAX_COLD_RESIDENCY_PCT,
            isolation_method: "Separate fresh subprocess per engine and per phase for exact /proc/self/status VmHWM and /proc/self/io write_bytes".to_string(),
            parity_method: format!(
                "Full-byte streaming Keccak-256 computed outside timed read loops over every storage byte (32B) and every comparable account byte (72B) plus exact hit/miss counts across >= 2 distinct engines; every engine reopened after {} durable block commits to verify final values of all touched accounts and slots",
                cli.commit_blocks
            ),
        },
        dataset,
        parity_verified,
        engines: engine_results,
    };

    if let Some(parent) = cli.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).expect("create output parent dir");
    }
    fs::write(&cli.output, serde_json::to_string_pretty(&report).unwrap())
        .expect("write output JSON");
    eprintln!("Wrote Suite A results to {}", cli.output.display());
}
