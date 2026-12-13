#![forbid(unsafe_code)]

//! `ethrexdb-sim` — TigerBeetle VOPR-style deterministic simulation CLI.
//!
//! Usage:
//!   ethrexdb-sim --seeds 50 --steps 80
//!   ethrexdb-sim --seed 0x1234abcd --steps 120 --format v2
//!   ethrexdb-sim --seeds 20 --steps 60 --async-ckpt --format both

use std::process::ExitCode;
use std::time::Instant;

use ethrexdb::sim::{
    VoprConfig, VoprStats, run_vopr_seed_v1, run_vopr_seed_v2, run_vopr_seed_v3, run_vopr_seed_v4,
    run_vopr_seed_v5, run_vopr_seed_v6, run_vopr_seed_v7,
};

fn parse_u64_hex_or_dec(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex seed '{s}': {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid seed '{s}': {e}"))
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut seeds_count: usize = 20;
    let mut base_seed: u64 = 0xE74E_DB00_0000_0001;
    let mut single_seed: Option<u64> = None;
    let mut steps: usize = 60;
    let mut format = "v2".to_string();
    let mut async_ckpt = false;
    let mut quiet = false;
    let mut time_secs: Option<u64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => {
                i += 1;
                seeds_count = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| {
                        eprintln!("--seeds requires an integer");
                        std::process::exit(2);
                    });
            }
            "--base-seed" => {
                i += 1;
                base_seed = parse_u64_hex_or_dec(args.get(i).map(String::as_str).unwrap_or(""))
                    .unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2);
                    });
            }
            "--seed" => {
                i += 1;
                single_seed = Some(
                    parse_u64_hex_or_dec(args.get(i).map(String::as_str).unwrap_or(""))
                        .unwrap_or_else(|e| {
                            eprintln!("{e}");
                            std::process::exit(2);
                        }),
                );
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| {
                        eprintln!("--steps requires an integer");
                        std::process::exit(2);
                    });
            }
            "--format" => {
                i += 1;
                format = args.get(i).cloned().unwrap_or_else(|| "v2".to_string());
            }
            "--async-ckpt" => {
                async_ckpt = true;
            }
            "--quiet" => {
                quiet = true;
            }
            "--time-secs" => {
                i += 1;
                time_secs = Some(
                    args.get(i)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| {
                            eprintln!("--time-secs requires an integer");
                            std::process::exit(2);
                        }),
                );
            }
            "-h" | "--help" => {
                println!(
                    "ethrexdb-sim — TigerBeetle VOPR deterministic simulation runner\n\
                     Options:\n\
                       --seeds <N>         Number of consecutive seeds to run (default: 20)\n\
                       --time-secs <N>     Continuous time-boxed VOPR fuzzing for N seconds\n\
                       --base-seed <U64>   Starting seed (hex 0x... or decimal)\n\
                       --seed <U64>        Run one exact seed (overrides --seeds)\n\
                       --steps <N>         Chaos operations per seed (default: 60)\n\
                       --format <v7|v6|v5|v4|v3|v2|v1|both|all> Format mode to simulate (default: v2)\n\
                       --async-ckpt        Enable concurrent spawned CheckpointActor during chaos\n\
                       --quiet             Print only final summary"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let vcfg = VoprConfig {
        steps,
        async_checkpoint: async_ckpt,
        max_ring_depth: 12,
        check_bitrot: true,
        swarm: true,
    };

    let t0 = Instant::now();
    let mut totals = VoprStats::default();
    let mut runs = 0usize;
    let mut seed_idx: u64 = 0;

    loop {
        let seed = if let Some(s) = single_seed {
            if seed_idx > 0 {
                break;
            }
            s
        } else if let Some(max_secs) = time_secs {
            if seed_idx > 0 && t0.elapsed().as_secs() >= max_secs {
                break;
            }
            base_seed.wrapping_add(seed_idx)
        } else {
            if (seed_idx as usize) >= seeds_count {
                break;
            }
            base_seed.wrapping_add(seed_idx)
        };
        seed_idx += 1;

        let do_v7 = format == "v7" || format == "all";
        let do_v6 = format == "v6" || format == "all";
        let do_v5 = format == "v5" || format == "all";
        let do_v4 = format == "v4" || format == "all";
        let do_v3 = format == "v3" || format == "all";
        let do_v2 = format == "v2" || format == "both" || format == "all";
        let do_v1 = format == "v1" || format == "both" || format == "all";
        if do_v7 {
            match run_vopr_seed_v7(seed, vcfg) {
                Ok(st) => {
                    runs += 1;
                    totals.commits += st.commits;
                    totals.session_commits += st.session_commits;
                    totals.session_aborts += st.session_aborts;
                    totals.rollbacks += st.rollbacks;
                    totals.checkpoints += st.checkpoints;
                    totals.compactions += st.compactions;
                    totals.offline_outages += st.offline_outages;
                    totals.io_faults += st.io_faults;
                    totals.power_loss_crashes += st.power_loss_crashes;
                    totals.bitrot_checks += st.bitrot_checks;
                    totals.proofs_verified += st.proofs_verified;
                    totals.storage_checker_passes += st.storage_checker_passes;
                    totals.sflt_checks += st.sflt_checks;
                    if !quiet {
                        println!(
                            "PASS [v7] SEED=0x{seed:016x} commits={} sess={} aborts={} reorgs={} ckpts={} compact={} offline={} faults={} crashes={} bitrot={} proofs={}",
                            st.commits,
                            st.session_commits,
                            st.session_aborts,
                            st.rollbacks,
                            st.checkpoints,
                            st.compactions,
                            st.offline_outages,
                            st.io_faults,
                            st.power_loss_crashes,
                            st.bitrot_checks,
                            st.proofs_verified
                        );
                    }
                }
                Err(err) => {
                    eprintln!("FAIL [v7] {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if do_v6 {
            match run_vopr_seed_v6(seed, vcfg) {
                Ok(st) => {
                    runs += 1;
                    totals.commits += st.commits;
                    totals.session_commits += st.session_commits;
                    totals.session_aborts += st.session_aborts;
                    totals.rollbacks += st.rollbacks;
                    totals.checkpoints += st.checkpoints;
                    totals.compactions += st.compactions;
                    totals.offline_outages += st.offline_outages;
                    totals.io_faults += st.io_faults;
                    totals.power_loss_crashes += st.power_loss_crashes;
                    totals.bitrot_checks += st.bitrot_checks;
                    totals.proofs_verified += st.proofs_verified;
                    totals.storage_checker_passes += st.storage_checker_passes;
                    totals.sflt_checks += st.sflt_checks;
                    if !quiet {
                        println!(
                            "PASS [v6] SEED=0x{seed:016x} commits={} sess={} aborts={} reorgs={} ckpts={} compact={} offline={} faults={} crashes={} bitrot={} proofs={}",
                            st.commits,
                            st.session_commits,
                            st.session_aborts,
                            st.rollbacks,
                            st.checkpoints,
                            st.compactions,
                            st.offline_outages,
                            st.io_faults,
                            st.power_loss_crashes,
                            st.bitrot_checks,
                            st.proofs_verified
                        );
                    }
                }
                Err(err) => {
                    eprintln!("FAIL [v6] {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if do_v5 {
            match run_vopr_seed_v5(seed, vcfg) {
                Ok(st) => {
                    runs += 1;
                    totals.commits += st.commits;
                    totals.session_commits += st.session_commits;
                    totals.session_aborts += st.session_aborts;
                    totals.rollbacks += st.rollbacks;
                    totals.checkpoints += st.checkpoints;
                    totals.compactions += st.compactions;
                    totals.offline_outages += st.offline_outages;
                    totals.io_faults += st.io_faults;
                    totals.power_loss_crashes += st.power_loss_crashes;
                    totals.bitrot_checks += st.bitrot_checks;
                    totals.proofs_verified += st.proofs_verified;
                    totals.storage_checker_passes += st.storage_checker_passes;
                    totals.sflt_checks += st.sflt_checks;
                    if !quiet {
                        println!(
                            "PASS [v5] SEED=0x{seed:016x} commits={} sess={} aborts={} reorgs={} ckpts={} compact={} offline={} faults={} crashes={} bitrot={} proofs={}",
                            st.commits,
                            st.session_commits,
                            st.session_aborts,
                            st.rollbacks,
                            st.checkpoints,
                            st.compactions,
                            st.offline_outages,
                            st.io_faults,
                            st.power_loss_crashes,
                            st.bitrot_checks,
                            st.proofs_verified
                        );
                    }
                }
                Err(err) => {
                    eprintln!("FAIL [v5] {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if do_v4 {
            match run_vopr_seed_v4(seed, vcfg) {
                Ok(st) => {
                    runs += 1;
                    totals.commits += st.commits;
                    totals.session_commits += st.session_commits;
                    totals.session_aborts += st.session_aborts;
                    totals.rollbacks += st.rollbacks;
                    totals.checkpoints += st.checkpoints;
                    totals.compactions += st.compactions;
                    totals.offline_outages += st.offline_outages;
                    totals.io_faults += st.io_faults;
                    totals.power_loss_crashes += st.power_loss_crashes;
                    totals.bitrot_checks += st.bitrot_checks;
                    totals.proofs_verified += st.proofs_verified;
                    totals.storage_checker_passes += st.storage_checker_passes;
                    totals.sflt_checks += st.sflt_checks;
                    if !quiet {
                        println!(
                            "PASS [v4] SEED=0x{seed:016x} commits={} sess={} aborts={} reorgs={} ckpts={} compact={} offline={} faults={} crashes={} bitrot={} proofs={}",
                            st.commits,
                            st.session_commits,
                            st.session_aborts,
                            st.rollbacks,
                            st.checkpoints,
                            st.compactions,
                            st.offline_outages,
                            st.io_faults,
                            st.power_loss_crashes,
                            st.bitrot_checks,
                            st.proofs_verified
                        );
                    }
                }
                Err(err) => {
                    eprintln!("FAIL [v4] {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if do_v3 {
            match run_vopr_seed_v3(seed, vcfg) {
                Ok(st) => {
                    runs += 1;
                    totals.commits += st.commits;
                    totals.session_commits += st.session_commits;
                    totals.session_aborts += st.session_aborts;
                    totals.rollbacks += st.rollbacks;
                    totals.checkpoints += st.checkpoints;
                    totals.compactions += st.compactions;
                    totals.offline_outages += st.offline_outages;
                    totals.io_faults += st.io_faults;
                    totals.power_loss_crashes += st.power_loss_crashes;
                    totals.bitrot_checks += st.bitrot_checks;
                    totals.proofs_verified += st.proofs_verified;
                    totals.storage_checker_passes += st.storage_checker_passes;
                    totals.sflt_checks += st.sflt_checks;
                    if !quiet {
                        println!(
                            "PASS [v3] SEED=0x{seed:016x} commits={} sess={} aborts={} reorgs={} ckpts={} compact={} offline={} faults={} crashes={} bitrot={} proofs={}",
                            st.commits,
                            st.session_commits,
                            st.session_aborts,
                            st.rollbacks,
                            st.checkpoints,
                            st.compactions,
                            st.offline_outages,
                            st.io_faults,
                            st.power_loss_crashes,
                            st.bitrot_checks,
                            st.proofs_verified
                        );
                    }
                }
                Err(err) => {
                    eprintln!("FAIL [v3] {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if do_v2 {
            match run_vopr_seed_v2(seed, vcfg) {
                Ok(st) => {
                    runs += 1;
                    totals.commits += st.commits;
                    totals.session_commits += st.session_commits;
                    totals.session_aborts += st.session_aborts;
                    totals.rollbacks += st.rollbacks;
                    totals.checkpoints += st.checkpoints;
                    totals.compactions += st.compactions;
                    totals.offline_outages += st.offline_outages;
                    totals.io_faults += st.io_faults;
                    totals.power_loss_crashes += st.power_loss_crashes;
                    totals.bitrot_checks += st.bitrot_checks;
                    totals.proofs_verified += st.proofs_verified;
                    totals.storage_checker_passes += st.storage_checker_passes;
                    totals.sflt_checks += st.sflt_checks;
                    if !quiet {
                        println!(
                            "PASS [v2] SEED=0x{seed:016x} commits={} sess={} aborts={} reorgs={} ckpts={} compact={} offline={} faults={} crashes={} bitrot={} proofs={}",
                            st.commits,
                            st.session_commits,
                            st.session_aborts,
                            st.rollbacks,
                            st.checkpoints,
                            st.compactions,
                            st.offline_outages,
                            st.io_faults,
                            st.power_loss_crashes,
                            st.bitrot_checks,
                            st.proofs_verified
                        );
                    }
                }
                Err(err) => {
                    eprintln!("FAIL [v2] {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if do_v1 {
            match run_vopr_seed_v1(seed, vcfg) {
                Ok(st) => {
                    runs += 1;
                    totals.commits += st.commits;
                    totals.rollbacks += st.rollbacks;
                    totals.checkpoints += st.checkpoints;
                    totals.offline_outages += st.offline_outages;
                    totals.power_loss_crashes += st.power_loss_crashes;
                    if !quiet {
                        println!(
                            "PASS [v1] SEED=0x{seed:016x} commits={} reorgs={} ckpts={} offline={} crashes={}",
                            st.commits,
                            st.rollbacks,
                            st.checkpoints,
                            st.offline_outages,
                            st.power_loss_crashes
                        );
                    }
                }
                Err(err) => {
                    eprintln!("FAIL [v1] {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "VOPR PASS: {} runs ({} steps/seed, async_ckpt={}, format={}) in {:.2}s | commits={} (sess={}, aborts={}) reorgs={} ckpts={} compact={} offline={} io_faults={} crashes={} bitrot={} proofs={} checker={} sflt={}",
        runs,
        steps,
        async_ckpt,
        format,
        elapsed,
        totals.commits,
        totals.session_commits,
        totals.session_aborts,
        totals.rollbacks,
        totals.checkpoints,
        totals.compactions,
        totals.offline_outages,
        totals.io_faults,
        totals.power_loss_crashes,
        totals.bitrot_checks,
        totals.proofs_verified,
        totals.storage_checker_passes,
        totals.sflt_checks
    );
    ExitCode::SUCCESS
}
