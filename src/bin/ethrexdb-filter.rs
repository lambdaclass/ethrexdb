#![forbid(unsafe_code)]

//! Standalone `ethrexdb-filter` CLI for building & verifying crash-safe `.sflt`
//! (`StorageSlotFilter`) sidecar files on any existing Format v1/v2/v3/v4 `ethrexdb` database!
//!
//! Uses Milestone 15's 256-subtree parallel streaming builder (256-page `1 MiB` coalesced `io_uring`
//! leaf batches per worker, zero cross-core atomic contention) and budget-aware auto top-K
//! selection (`--auto` / `--min-bpk`) so tight `SIGMA` budgets (`256–512 MiB`) never saturate!
//!
//! ## Usage
//! ```text
//! ethrexdb-filter build <db.dat> [--out <db.sflt>] [--budget-mib 512] [--min-bpk 10.0] [--min-slots N] [--uring] [--direct]
//! ethrexdb-filter verify <db.dat> [--sflt <db.sflt>] [--uring] [--direct]
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{Config, Database, PageStore, PosixFileStore};
#[cfg(target_os = "linux")]
use ethrexdb::{IoUringDirectStore, RECOMMENDED_ETHREX_QUEUE_DEPTH, RECOMMENDED_ETHREX_WORKERS};

fn usage() {
    eprintln!(
        "Usage:\n  \
         ethrexdb-filter build <db_path> [--out <sflt_path>] [--budget-mib <MiB>] [--min-bpk <f64>] [--min-slots <N>] [--ribbon] [--fp-bits 7|8] [--uring] [--direct]\n  \
         ethrexdb-filter verify <db_path> [--sflt <sflt_path>] [--uring] [--direct]\n\n\
         Modes for `build`:\n  \
         - RECOMMENDED (Mainnet L3-Hot Ribbon): `--ribbon --budget-mib 64 --fp-bits 7` (~64 MiB L3-resident,\n    \
           22 ms load, beats both no-sflt and 1.6 GiB full filters on UTILITY & 32 GiB SIGMA!).\n  \
         - `--ribbon [--fp-bits 7|8]` (Milestone 18/19): 4,096-sub-shard L3-resident Standard Ribbon +\n    \
           Lock-Free Live Delta (`EDBSFLT2`): ~7.4–7.5 bpk at r=7 (-27% RAM) or ~8.5 bpk at r=8.\n  \
         - Default (auto top-K Bloom): `--budget-mib <MiB> --min-bpk <f64>` (default: 2048 MiB, 10.0 bpk).\n  \
         - Explicit `--min-slots 0`: AllStorage Bloom mode clamped to `--budget-mib`.\n  \
         - Explicit `--min-slots N` (`N > 0`): MegaContractsOnly Bloom for contracts with >= N slots."
    );
}

fn default_sflt_path(db_path: &Path) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(".sflt");
    PathBuf::from(os)
}

fn open_store(path: &Path, use_uring: bool, direct_io: bool) -> Result<Arc<dyn PageStore>, String> {
    if use_uring || direct_io {
        #[cfg(target_os = "linux")]
        {
            let store = IoUringDirectStore::open_with_options(
                path,
                RECOMMENDED_ETHREX_QUEUE_DEPTH.max(256),
                RECOMMENDED_ETHREX_WORKERS,
                direct_io,
            )
            .map_err(|e| format!("failed to open io_uring store (direct={direct_io}): {e}"))?;
            Ok(Arc::new(store))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = direct_io;
            Err("--uring/--direct is only supported on Linux".to_string())
        }
    } else {
        let store =
            PosixFileStore::open(path).map_err(|e| format!("failed to open POSIX store: {e}"))?;
        Ok(Arc::new(store))
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return ExitCode::SUCCESS;
    }

    let cmd = args[0].as_str();
    let mut db_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut budget_mib: usize = 2048;
    let mut min_bpk: f64 = 10.0;
    let mut min_slots: Option<u64> = None;
    let mut use_ribbon = false;
    let mut fp_bits: u8 = 7;
    let mut use_uring = cfg!(target_os = "linux");
    let mut direct_io = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "--sflt" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("missing value for {}", args[i - 1]);
                    return ExitCode::FAILURE;
                };
                out_path = Some(PathBuf::from(v));
            }
            "--budget-mib" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("invalid --budget-mib");
                    return ExitCode::FAILURE;
                };
                budget_mib = v.max(1);
            }
            "--min-bpk" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("invalid --min-bpk");
                    return ExitCode::FAILURE;
                };
                min_bpk = v;
            }
            "--min-slots" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("invalid --min-slots");
                    return ExitCode::FAILURE;
                };
                min_slots = Some(v);
            }
            "--ribbon" => use_ribbon = true,
            "--fp-bits" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u8>().ok()) else {
                    eprintln!("invalid --fp-bits (expected 7 or 8)");
                    return ExitCode::FAILURE;
                };
                fp_bits = v.clamp(7, 8);
            }
            "--uring" => use_uring = true,
            "--posix" => {
                use_uring = false;
                direct_io = false;
            }
            "--direct" => {
                use_uring = true;
                direct_io = true;
            }
            other if !other.starts_with('-') && db_path.is_none() => {
                db_path = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(db_path) = db_path else {
        eprintln!("missing <db_path>");
        usage();
        return ExitCode::FAILURE;
    };
    let sflt_path = out_path.unwrap_or_else(|| default_sflt_path(&db_path));

    let store = match open_store(&db_path, use_uring, direct_io) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cfg = Config {
        cache_bytes: 0,
        row_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = match Database::open(store, cfg) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("ERROR opening database {}: {e}", db_path.display());
            return ExitCode::FAILURE;
        }
    };
    let dur = db.durable_head();
    println!(
        "Opened {} (format=v{}, block=#{}, gen={}, state_root={:?})",
        db_path.display(),
        db.format_major(),
        dur.block.number,
        dur.generation,
        dur.block.state_root
    );

    match cmd {
        "build" => {
            let budget_bytes = budget_mib.saturating_mul(1024 * 1024);
            let t0 = Instant::now();
            let stats = if use_ribbon {
                db.build_storage_filter_ribbon(budget_bytes, fp_bits)
            } else {
                match min_slots {
                    Some(ms) => db.build_storage_filter(budget_bytes, ms),
                    None => db.build_storage_filter_auto(budget_bytes, min_bpk),
                }
            };
            let stats = match stats {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("ERROR building storage filter: {e}");
                    let _ = db.shutdown();
                    return ExitCode::FAILURE;
                }
            };
            let build_secs = t0.elapsed().as_secs_f64();
            let t_save = Instant::now();
            if let Err(e) = db.save_storage_filter(&sflt_path) {
                eprintln!("ERROR saving {}: {e}", sflt_path.display());
                let _ = db.shutdown();
                return ExitCode::FAILURE;
            }
            let save_secs = t_save.elapsed().as_secs_f64();
            let mode = if stats.all_storage_mode {
                "AllStorage"
            } else {
                "TopK/MegaContractsOnly"
            };
            println!(
                "BUILT {} in {:.2}s (save {:.2}s): backend={}, mode={}, mem={:.2} MiB, covered_slots={}, covered_contracts={}, bpk={:.2}, slots/s={:.0}",
                sflt_path.display(),
                build_secs,
                save_secs,
                if stats.is_ribbon {
                    format!("Ribbon(r={})", stats.fingerprint_bits)
                } else {
                    "Bloom(v1)".to_string()
                },
                mode,
                stats.memory_bytes as f64 / (1024.0 * 1024.0),
                stats.covered_slots,
                stats.covered_contracts,
                stats.bits_per_key(),
                stats.covered_slots as f64 / build_secs.max(1e-6),
            );
            let _ = db.shutdown();
            ExitCode::SUCCESS
        }
        "verify" => {
            let t0 = Instant::now();
            match db.load_storage_filter(&sflt_path) {
                Ok(Some(stats)) => {
                    println!(
                        "PASS {} loaded & CRC32C-verified in {:.2}ms: backend={}, mode={}, mem={:.2} MiB, covered_slots={}, covered_contracts={}, bpk={:.2}, gen={}",
                        sflt_path.display(),
                        t0.elapsed().as_secs_f64() * 1000.0,
                        if stats.is_ribbon {
                            format!("Ribbon(r={})", stats.fingerprint_bits)
                        } else {
                            "Bloom(v1)".to_string()
                        },
                        if stats.all_storage_mode {
                            "AllStorage"
                        } else {
                            "MegaContractsOnly"
                        },
                        stats.memory_bytes as f64 / (1024.0 * 1024.0),
                        stats.covered_slots,
                        stats.covered_contracts,
                        stats.bits_per_key(),
                        stats.disk_generation,
                    );
                    let _ = db.shutdown();
                    ExitCode::SUCCESS
                }
                Ok(None) => {
                    eprintln!(
                        "FAIL {}: sidecar missing, corrupt (CRC mismatch), or stale vs DB head!",
                        sflt_path.display()
                    );
                    let _ = db.shutdown();
                    ExitCode::FAILURE
                }
                Err(e) => {
                    eprintln!("ERROR reading {}: {e}", sflt_path.display());
                    let _ = db.shutdown();
                    ExitCode::FAILURE
                }
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            usage();
            let _ = db.shutdown();
            ExitCode::FAILURE
        }
    }
}
