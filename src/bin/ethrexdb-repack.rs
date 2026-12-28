#![forbid(unsafe_code)]

//! Offline repack of a Format v2..=v6 `ethrexdb.dat` into a fresh, densely filled Format v6 file.
//!
//! ```text
//! ethrexdb-repack <SRC.dat> <DST.dat> [--leaf-fill 0.88] [--branch-fill 0.90]
//! ```
//!
//! The source is opened read-only. `DST` appears only after the state root of the new file matched
//! the source's, together with a `.sflt` empty-slot filter built with the node's own parameters.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{BulkConfig, Config, Database, PageStore, PosixFileStore};

/// The node's `l3hot64m` filter: 64 MiB, 7-bit fingerprints.
const FILTER_BYTES: usize = 64 * 1024 * 1024;
const FILTER_FP_BITS: u8 = 7;

struct Args {
    src: PathBuf,
    dst: PathBuf,
    bulk: BulkConfig,
}

fn parse() -> Result<Args, String> {
    let mut paths = Vec::new();
    let mut bulk = BulkConfig::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut fill = || -> Result<f64, String> {
            it.next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("{arg} needs a number"))
        };
        match arg.as_str() {
            "--leaf-fill" => bulk.target_leaf_fill = fill()?,
            "--branch-fill" => bulk.target_branch_fill = fill()?,
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag}")),
            path => paths.push(PathBuf::from(path)),
        }
    }
    bulk.validate().map_err(|e| e.to_string())?;
    let [src, dst] = <[PathBuf; 2]>::try_from(paths).map_err(|_| "need SRC and DST".to_owned())?;
    Ok(Args { src, dst, bulk })
}

fn config() -> Config {
    Config::default().cache_bytes(16 * 1024 * 1024).async_checkpoint(false)
}

fn repack(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let source: Arc<dyn PageStore> = Arc::new(PosixFileStore::open_read_only_shared_lock(&args.src)?);
    let report = Database::open_read_only(source, config())?.migrate_to_v6(&args.dst, args.bulk)?;
    println!(
        "block={} state_root={:?} bytes {} -> {} entries={} leaves={} leaf_fill={:.4} seconds={:.0}",
        report.block_number,
        report.state_root,
        report.source_bytes,
        report.target_bytes,
        report.bulk_stats.entries,
        report.bulk_stats.leaf_pages,
        report.bulk_stats.leaf_fill_factor,
        started.elapsed().as_secs_f64(),
    );
    build_filter(&args.dst)
}

fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

fn build_filter(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(path)?);
    let db = Database::open(store, config())?;
    let stats = db.build_storage_filter_l3_hot(FILTER_BYTES, FILTER_FP_BITS)?;
    if !db.save_storage_filter(&sidecar(path, ".sflt"))? {
        return Err("the filter was not saved".into());
    }
    println!(
        "filter covered_contracts={} covered_slots={} bytes={}",
        stats.covered_contracts, stats.covered_slots, stats.memory_bytes
    );
    db.shutdown()?;
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("{e}\nUsage: ethrexdb-repack <SRC.dat> <DST.dat> [--leaf-fill F] [--branch-fill F]");
            return ExitCode::from(2);
        }
    };
    match repack(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("REPACK FAILED: {e}");
            ExitCode::FAILURE
        }
    }
}
