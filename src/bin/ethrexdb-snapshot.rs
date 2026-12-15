#![forbid(unsafe_code)]

//! Crash-consistent MVCC snapshot tool for `ethrexdb` database files (`ethrexdb-snapshot`).
//!
//! Streams a consistent durable point-in-time snapshot of `<SRC_DB>` into `<DST_DB>` using
//! coalesced 1 MiB ascending batches, atomic temp-file + `sync_all` + `rename` + parent-dir
//! `fsync`, and optional Linux `io_uring` `O_DIRECT` reads (`--uring`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{Config, Database, PageStore, PosixFileStore};

#[cfg(target_os = "linux")]
use ethrexdb::IoUringDirectStore;

fn print_usage() {
    eprintln!(
        "Usage: ethrexdb-snapshot <SRC_DB> <DST_DB> [--uring] [--json]\n\
         \n\
         Creates a crash-consistent durable MVCC snapshot of <SRC_DB> at <DST_DB>."
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut use_uring = false;
    let mut json = false;

    for arg in &args {
        match arg.as_str() {
            "--uring" => use_uring = true,
            "--json" => json = true,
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
                    eprintln!("SNAPSHOT FAILED (open uring): {e}");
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
                eprintln!("SNAPSHOT FAILED (open posix): {e}");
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
            eprintln!("SNAPSHOT FAILED (Database::open): {e}");
            return ExitCode::FAILURE;
        }
    };

    let report = match db.snapshot_to_file(dst_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SNAPSHOT FAILED (snapshot_to_file): {e}");
            return ExitCode::FAILURE;
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mb_per_s = if elapsed_ms > 0.0 {
        (report.total_bytes as f64 / (1024.0 * 1024.0)) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };

    if json {
        println!(
            "{{\"status\":\"ok\",\"src\":{:?},\"dst\":{:?},\"format_major\":{},\"generation\":{},\"block_number\":{},\"state_root\":\"{:?}\",\"total_pages\":{},\"total_bytes\":{},\"elapsed_ms\":{:.2},\"mb_per_s\":{:.1}}}",
            src_path.display().to_string(),
            report.path.display().to_string(),
            report.format_major,
            report.generation,
            report.block_number,
            report.state_root,
            report.total_pages,
            report.total_bytes,
            elapsed_ms,
            mb_per_s,
        );
    } else {
        println!(
            "SNAPSHOT PASS: {} -> {} (format=v{}, {:.2} ms, {:.1} MiB/s)\n\
             - Durable head: gen={} block=#{} state_root={:?}\n\
             - Copied: {} bytes ({} pages)",
            src_path.display(),
            report.path.display(),
            report.format_major,
            elapsed_ms,
            mb_per_s,
            report.generation,
            report.block_number,
            report.state_root,
            report.total_bytes,
            report.total_pages,
        );
    }

    ExitCode::SUCCESS
}
