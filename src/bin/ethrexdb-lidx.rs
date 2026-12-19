#![forbid(unsafe_code)]

//! Standalone `ethrexdb-lidx` CLI for building & verifying Milestone 57 1-hop `.lidx`
//! (`LeafDirectory`) sidecars strictly read-only from `L1` branches (ZERO `L0` leaf reads!).
//!
//! ## Usage
//! ```text
//! ethrexdb-lidx <db_path> [--out <path.lidx>] [--uring | --direct | --posix] [--verify]
//! ```

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::leaf_dir::{LeafDirectory, default_lidx_path};
use ethrexdb::{PageStore, PosixFileStore};
#[cfg(target_os = "linux")]
use ethrexdb::{IoUringDirectStore, RECOMMENDED_ETHREX_QUEUE_DEPTH, RECOMMENDED_ETHREX_WORKERS};

fn usage() {
    eprintln!(
        "Usage:\n  \
         ethrexdb-lidx <db_path> [--out <path.lidx>] [--uring | --direct | --posix] [--verify]\n\n\
         Builds a compact 1-hop `.lidx` LeafDirectory sidecar strictly read-only from `L1`\n\
         branch pages (zero `L0` leaf reads, zero writes to `<db_path>`)."
    );
}

fn paths_alias_same_file(db_path: &Path, out_path: &Path) -> bool {
    if db_path == out_path {
        return true;
    }
    if let (Ok(db_canon), Ok(out_canon)) = (std::fs::canonicalize(db_path), std::fs::canonicalize(out_path))
        && db_canon == out_canon
    {
        return true;
    }
    if let (Ok(db_meta), Ok(out_meta)) = (std::fs::metadata(db_path), std::fs::metadata(out_path))
        && db_meta.dev() == out_meta.dev()
        && db_meta.ino() == out_meta.ino()
    {
        return true;
    }
    false
}

fn open_store_readonly(
    path: &Path,
    use_uring: bool,
    direct_io: bool,
) -> Result<Arc<dyn PageStore>, String> {
    if use_uring || direct_io {
        #[cfg(target_os = "linux")]
        {
            match IoUringDirectStore::open_read_only_with_options(
                path,
                RECOMMENDED_ETHREX_QUEUE_DEPTH.max(256),
                RECOMMENDED_ETHREX_WORKERS,
                direct_io,
            ) {
                Ok(store) => Ok(Arc::new(store)),
                Err(e) if !direct_io => {
                    eprintln!(
                        "WARN: io_uring open failed ({e}); falling back to POSIX read-only store"
                    );
                    let store = PosixFileStore::open_read_only(path)
                        .map_err(|pe| format!("failed to open POSIX store read-only: {pe}"))?;
                    Ok(Arc::new(store))
                }
                Err(e) => Err(format!(
                    "failed to open io_uring read-only store (direct={direct_io}): {e}"
                )),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = direct_io;
            Err("--uring/--direct is only supported on Linux".to_string())
        }
    } else {
        let store = PosixFileStore::open_read_only(path)
            .map_err(|e| format!("failed to open POSIX read-only store: {e}"))?;
        Ok(Arc::new(store))
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return ExitCode::SUCCESS;
    }

    let mut db_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut use_uring = cfg!(target_os = "linux");
    let mut direct_io = false;
    let mut verify_only = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                usage();
                return ExitCode::SUCCESS;
            }
            "--out" | "--lidx" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("missing value for {}", args[i - 1]);
                    return ExitCode::FAILURE;
                };
                out_path = Some(PathBuf::from(v));
            }
            "--uring" => use_uring = true,
            "--direct" => {
                use_uring = true;
                direct_io = true;
            }
            "--posix" => {
                use_uring = false;
                direct_io = false;
            }
            "--verify" => verify_only = true,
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
    let lidx_path = out_path.unwrap_or_else(|| default_lidx_path(&db_path));

    let canonical_db_path = std::fs::canonicalize(&db_path).unwrap_or_else(|_| db_path.clone());
    if !verify_only
        && (paths_alias_same_file(&db_path, &lidx_path)
            || ethrexdb::is_delta_sidecar_destination(&db_path, &lidx_path)
            || ethrexdb::is_delta_sidecar_destination(&canonical_db_path, &lidx_path))
    {
        eprintln!(
            "ERROR: output sidecar path {} aliases input database or its durable delta-run sidecar {}",
            lidx_path.display(),
            db_path.display()
        );
        return ExitCode::FAILURE;
    }

    let store = match open_store_readonly(&db_path, use_uring, direct_io) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };

    if verify_only {
        let t0 = Instant::now();
        match LeafDirectory::verify_from_store_readonly(&lidx_path, store.as_ref()) {
            Ok(Some((loaded, format_major, block_number))) => {
                let stats = loaded.stats(0);
                println!(
                    "VERIFY PASS {} (format=v{}, block=#{}, gen={}): leaves={}, base_entries={}, multi_owners={}, multi_slots={}, overrides={}, ram={:.2} MiB, load={:.2}ms",
                    lidx_path.display(),
                    format_major,
                    block_number,
                    stats.snapshot_gen,
                    stats.leaf_count,
                    stats.base_entries,
                    stats.multi_owners,
                    stats.multi_slot_entries,
                    stats.birth_gen_overrides,
                    stats.memory_bytes as f64 / (1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
                return ExitCode::SUCCESS;
            }
            Ok(None) => {
                eprintln!(
                    "VERIFY FAIL {}: missing, corrupt (CRC mismatch), or stale vs DB head",
                    lidx_path.display()
                );
                return ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!("ERROR verifying {}: {e}", lidx_path.display());
                return ExitCode::FAILURE;
            }
        }
    }

    let t0 = Instant::now();
    let (dir, format_major, block_number) =
        match LeafDirectory::build_from_store_readonly(store.as_ref()) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("ERROR building .lidx from {}: {e}", db_path.display());
                return ExitCode::FAILURE;
            }
        };
    let build_secs = t0.elapsed().as_secs_f64();
    let io_stats = store.stats();

    let t_save = Instant::now();
    if let Err(e) = dir.save_to_path(&lidx_path) {
        eprintln!("ERROR saving {}: {e}", lidx_path.display());
        return ExitCode::FAILURE;
    }
    let save_secs = t_save.elapsed().as_secs_f64();
    let file_size = std::fs::metadata(&lidx_path).map(|m| m.len()).unwrap_or(0);
    let stats = dir.stats(0);

    println!(
        "BUILT {} from {} (format=v{}, block=#{}, gen={}) in {:.3}s (save {:.3}s):\n  \
         leaves={} base_entries={} multi_owners={} multi_slot_entries={} birth_gen_overrides={}\n  \
         ram={} bytes ({:.2} MiB) | file={} bytes ({:.2} MiB) | pages_read={} ({:.2} MiB)",
        lidx_path.display(),
        db_path.display(),
        format_major,
        block_number,
        stats.snapshot_gen,
        build_secs,
        save_secs,
        stats.leaf_count,
        stats.base_entries,
        stats.multi_owners,
        stats.multi_slot_entries,
        stats.birth_gen_overrides,
        stats.memory_bytes,
        stats.memory_bytes as f64 / (1024.0 * 1024.0),
        file_size,
        file_size as f64 / (1024.0 * 1024.0),
        io_stats.read_pages_completed,
        io_stats.read_bytes as f64 / (1024.0 * 1024.0),
    );
    ExitCode::SUCCESS
}
