#![forbid(unsafe_code)]

//! Offline integrity scrubber for `ethrexdb` database files (`ethrex db verify`).
//!
//! Validates both alternating `RootPage` slots (`Page 0` / `Page 1`, CRC32C, UUID match,
//! generation parity), walks the entire reachable CoW B+ tree and free-list chain, and verifies
//! the exact `[2, next_id)` page ownership partition (zero leaked, double-owned, out-of-range,
//! or corrupt pages).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{Config, Database, PAGE_SIZE, PageStore, PosixFileStore};

#[cfg(target_os = "linux")]
use ethrexdb::IoUringDirectStore;

fn print_usage() {
    eprintln!(
        "Usage: ethrexdb-verify <DB_PATH> [--uring] [--json]\n\
         \n\
         Verifies root superblocks, full [2, next_id) allocator partition, CRC32C checksums,\n\
         and CoW B+ tree structural integrity."
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path: Option<PathBuf> = None;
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
            p => {
                if path.is_some() {
                    eprintln!("Unexpected extra positional argument: {p}");
                    print_usage();
                    return ExitCode::from(2);
                }
                path = Some(PathBuf::from(p));
            }
        }
    }

    let Some(db_path) = path else {
        print_usage();
        return ExitCode::from(2);
    };

    let t0 = Instant::now();
    let store: Arc<dyn PageStore> = if use_uring {
        #[cfg(target_os = "linux")]
        {
            match IoUringDirectStore::open(&db_path, 256, 4) {
                Ok(s) => Arc::new(s),
                Err(e) => {
                    eprintln!("VERIFY FAILED (open uring): {e}");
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
        match PosixFileStore::open(&db_path) {
            Ok(s) => Arc::new(s),
            Err(e) => {
                eprintln!("VERIFY FAILED (open posix): {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    let db = match Database::open(Arc::clone(&store), cfg) {
        Ok(db) => db,
        Err(e) => {
            eprintln!("VERIFY FAILED (Database::open): {e}");
            return ExitCode::FAILURE;
        }
    };

    if db.durable_delta_run_count() > 0
        && let Err(e) = db.flush_durable_delta_runs()
    {
        eprintln!("VERIFY FAILED (flush_durable_delta_runs): {e}");
        return ExitCode::FAILURE;
    }

    let file_bytes = match store.len_bytes() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("VERIFY FAILED (len_bytes): {e}");
            return ExitCode::FAILURE;
        }
    };

    let head = db.durable_head();
    let format_major = db.format_major();
    let (audit, stats) = match db.audit_allocator_and_stats() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("VERIFY FAILED (audit_allocator_and_stats): {e}");
            return ExitCode::FAILURE;
        }
    };
    if db.is_format_v2()
        && let Err(e) = db.verify_inline_merkle_v2()
    {
        eprintln!("VERIFY FAILED (inline_merkle_v2): {e}");
        return ExitCode::FAILURE;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if json {
        println!(
            "{{\"status\":\"ok\",\"format_major\":{},\"path\":{:?},\"file_bytes\":{},\"file_pages\":{},\"generation\":{},\"block_number\":{},\"next_id\":{},\"reachable_tree_pages\":{},\"free_list_pages\":{},\"free_or_quarantined_pages\":{},\"tree_height\":{},\"leaf_pages\":{},\"branch_pages\":{},\"total_entries\":{},\"avg_fill_factor\":{:.4},\"elapsed_ms\":{:.2}}}",
            format_major,
            db_path.display().to_string(),
            file_bytes,
            file_bytes / PAGE_SIZE as u64,
            head.generation,
            head.block.number,
            audit.next_id,
            audit.live_tree_pages,
            audit.free_list_meta_pages,
            audit.free_or_quarantined_pages,
            stats.height,
            stats.leaf_pages,
            stats.branch_pages,
            stats.total_entries,
            stats.avg_fill_factor,
            elapsed_ms,
        );
    } else {
        println!(
            "VERIFY PASS: {} (format=v{}, {:.2} ms)\n\
             - Durable head: gen={} block=#{} state_root={:?}\n\
             - File size: {} bytes ({} pages), next_id={}\n\
             - Allocator partition [2, {}): tree={} + free_list={} + free_or_quarantined={} (0 leaks)\n\
             - Tree shape: H={} leaves={} branches={} entries={} avg_fill={:.1}%",
            db_path.display(),
            format_major,
            elapsed_ms,
            head.generation,
            head.block.number,
            head.block.state_root,
            file_bytes,
            file_bytes / PAGE_SIZE as u64,
            audit.next_id,
            audit.next_id,
            audit.live_tree_pages,
            audit.free_list_meta_pages,
            audit.free_or_quarantined_pages,
            stats.height,
            stats.leaf_pages,
            stats.branch_pages,
            stats.total_entries,
            stats.avg_fill_factor * 100.0,
        );
    }

    ExitCode::SUCCESS
}
