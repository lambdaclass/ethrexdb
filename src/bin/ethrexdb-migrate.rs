#![forbid(unsafe_code)]

//! Streaming O(height)-RAM Format `v2/v3/v4 -> v5` migration tool (`ethrexdb-migrate`).
//!
//! Streams live flat accounts and live-incarnation storage slots from `<SRC_DB>` directly into
//! a fresh compressed Format v5 (`DataV5`) database at `<DST_V5_DB>`, verifying bit-identical
//! canonical Yellow Paper `state_root`, `sync_all`, and atomic rename + parent-dir `fsync`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{BulkConfig, Config, Database, PageStore, PosixFileStore};

#[cfg(target_os = "linux")]
use ethrexdb::IoUringDirectStore;

fn print_usage() {
    eprintln!(
        "Usage: ethrexdb-migrate <SRC_DB> <DST_DB> [--format <v5|v6|v7>] [--uring] [--json]\n\
         \n\
         Stream-migrates a Format v2/v3/v4/v5/v6/v7 ethrexdb file into a fresh Format v5 (default),\n\
         co-located leaf-Merkle Format v6, or embedded-Merkle-footer Format v7 DB in\n\
         O(height + largest D=3 bucket) RAM with bit-identical state_root and preserved genesis_hash."
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut use_uring = false;
    let mut json = false;
    let mut target_format: u16 = 5;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--uring" => use_uring = true,
            "--json" => json = true,
            "--format" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("v5") | Some("5") => target_format = 5,
                    Some("v6") | Some("6") => target_format = 6,
                    Some("v7") | Some("7") => target_format = 7,
                    other => {
                        eprintln!("Invalid --format value: {other:?} (expected v5, v6, or v7)");
                        print_usage();
                        return ExitCode::from(2);
                    }
                }
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("Unknown flag: {other}");
                print_usage();
                return ExitCode::from(2);
            }
            p => positional.push(PathBuf::from(p)),
        }
        i += 1;
    }

    if positional.len() != 2 {
        print_usage();
        return ExitCode::from(2);
    }
    let src_path = &positional[0];
    let dst_path = &positional[1];

    let t0 = Instant::now();
    let store: Arc<dyn PageStore> = if use_uring {
        #[cfg(target_os = "linux")]
        {
            match IoUringDirectStore::open(src_path, 256, 4) {
                Ok(s) => Arc::new(s),
                Err(e) => {
                    eprintln!("MIGRATE FAILED (open uring): {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            eprintln!("--uring is only supported on Linux");
            return ExitCode::from(2);
        }
    } else {
        match PosixFileStore::open(src_path) {
            Ok(s) => Arc::new(s),
            Err(e) => {
                eprintln!("MIGRATE FAILED (open posix): {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    let db = match Database::open(store, cfg) {
        Ok(db) => db,
        Err(e) => {
            eprintln!("MIGRATE FAILED (Database::open): {e}");
            return ExitCode::FAILURE;
        }
    };

    let report = match if target_format == 7 {
        db.migrate_to_v7(dst_path, BulkConfig::default())
    } else if target_format == 6 {
        db.migrate_to_v6(dst_path, BulkConfig::default())
    } else {
        db.migrate_to_v5(dst_path, BulkConfig::default())
    } {
        Ok(r) => r,
        Err(e) => {
            eprintln!("MIGRATE FAILED (migrate_to_v{target_format}): {e}");
            return ExitCode::FAILURE;
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let savings_pct = if report.source_bytes > 0 {
        (1.0 - (report.target_bytes as f64 / report.source_bytes as f64)) * 100.0
    } else {
        0.0
    };

    if json {
        println!(
            "{{\"status\":\"ok\",\"src\":{:?},\"dst\":{:?},\"source_format\":{},\"target_format\":{},\"block_number\":{},\"state_root\":\"{:?}\",\"source_bytes\":{},\"target_bytes\":{},\"savings_pct\":{:.2},\"entries\":{},\"leaf_pages\":{},\"elapsed_ms\":{:.2}}}",
            src_path.display().to_string(),
            report.dst_path.display().to_string(),
            report.source_format,
            report.target_format,
            report.block_number,
            report.state_root,
            report.source_bytes,
            report.target_bytes,
            savings_pct,
            report.bulk_stats.entries,
            report.bulk_stats.leaf_pages,
            elapsed_ms,
        );
    } else {
        println!(
            "MIGRATE PASS: {} (v{}) -> {} (v{}) in {:.2} ms\n\
             - Block #{} | state_root={:?} (bit-identical)\n\
             - Size: {} -> {} bytes ({:+.1}% compression) | entries={} leaves={}",
            src_path.display(),
            report.source_format,
            report.dst_path.display(),
            report.target_format,
            elapsed_ms,
            report.block_number,
            report.state_root,
            report.source_bytes,
            report.target_bytes,
            -savings_pct,
            report.bulk_stats.entries,
            report.bulk_stats.leaf_pages,
        );
    }

    ExitCode::SUCCESS
}
