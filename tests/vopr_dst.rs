use ethrexdb::sim::{
    VoprConfig, run_vopr_seed_v1, run_vopr_seed_v2, run_vopr_seed_v3, run_vopr_seed_v4,
};

fn env_seed() -> Option<u64> {
    let s = std::env::var("SEED").ok()?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

#[test]
fn vopr_deterministic_v2_sync_chaos_offline_power_loss_and_bitrot() {
    let seeds: Vec<u64> = match env_seed() {
        Some(s) => vec![s],
        None => vec![
            0xE74E_DB02_0000_0001,
            0xE74E_DB02_0000_0002,
            0xE74E_DB02_0000_0003,
            0xE74E_DB02_0000_0004,
            0xE74E_DB02_0000_0005,
            0xE74E_DB02_0000_0006,
        ],
    };
    let cfg = VoprConfig {
        steps: 70,
        async_checkpoint: false,
        max_ring_depth: 12,
        check_bitrot: true,
        swarm: true,
    };
    let mut total_crashes = 0;
    let mut total_offline = 0;
    let mut total_proofs = 0;
    let mut total_bitrot = 0;
    for seed in seeds {
        let st = run_vopr_seed_v2(seed, cfg).unwrap_or_else(|e| panic!("{e}"));
        total_crashes += st.power_loss_crashes;
        total_offline += st.offline_outages;
        total_proofs += st.proofs_verified;
        total_bitrot += st.bitrot_checks;
    }
    assert!(total_crashes >= 6, "expected multiple power-loss crash recoveries");
    assert!(total_offline >= 3, "expected multiple offline outage recoveries");
    assert!(total_proofs >= 24, "expected Yellow Paper proofs verified");
    assert!(total_bitrot >= 6, "expected silent bit-rot detections");
}

#[test]
fn vopr_v2_async_checkpoint_actor_offline_outages_and_mid_io_crashes() {
    let seeds = [
        0xA51C_0000_0000_0001,
        0xA51C_0000_0000_0002,
        0xA51C_0000_0000_0003,
        0xA51C_0000_0000_0004,
    ];
    let cfg = VoprConfig {
        steps: 65,
        async_checkpoint: true,
        max_ring_depth: 12,
        check_bitrot: true,
        swarm: true,
    };
    for seed in seeds {
        let st = run_vopr_seed_v2(seed, cfg).unwrap_or_else(|e| panic!("{e}"));
        assert!(st.commits >= 10);
        assert!(st.power_loss_crashes >= 1);
    }
}

#[test]
fn vopr_deterministic_v1_chaos_offline_and_power_loss() {
    let seeds = [
        0xE74E_DB01_0000_0001,
        0xE74E_DB01_0000_0002,
        0xE74E_DB01_0000_0003,
        0xE74E_DB01_0000_0004,
    ];
    let cfg = VoprConfig {
        steps: 65,
        async_checkpoint: false,
        max_ring_depth: 12,
        check_bitrot: false,
        swarm: true,
    };
    for seed in seeds {
        let st = run_vopr_seed_v1(seed, cfg).unwrap_or_else(|e| panic!("{e}"));
        assert!(st.commits >= 10);
    }
}

#[test]
fn vopr_strict_bit_for_bit_seed_determinism_proof() {
    // TigerBeetle's #1 DST invariant: running the exact same SEED twice MUST produce identical
    // commits, reorgs, crashes, StorageChecker passes, .sflt checks, proofs, and final canonical
    // Ethereum state_root across ALL 4 formats (v1, v2, v3, v4)!
    let cfg = VoprConfig {
        steps: 60,
        async_checkpoint: false,
        max_ring_depth: 12,
        check_bitrot: true,
        swarm: true,
    };
    let v4_a = run_vopr_seed_v4(0x716E_4BEE_71E0_0004, cfg).unwrap();
    let v4_b = run_vopr_seed_v4(0x716E_4BEE_71E0_0004, cfg).unwrap();
    assert_eq!(v4_a, v4_b, "VOPR v4 simulation is non-deterministic!");

    let v3_a = run_vopr_seed_v3(0x716E_4BEE_71E0_0003, cfg).unwrap();
    let v3_b = run_vopr_seed_v3(0x716E_4BEE_71E0_0003, cfg).unwrap();
    assert_eq!(v3_a, v3_b, "VOPR v3 simulation is non-deterministic!");

    let s1 = run_vopr_seed_v2(0x716E_4BEE_71E0_0001, cfg).unwrap();
    let s2 = run_vopr_seed_v2(0x716E_4BEE_71E0_0001, cfg).unwrap();
    assert_eq!(s1, s2, "VOPR v2 simulation is non-deterministic!");

    let v1_a = run_vopr_seed_v1(0x716E_4BEE_71E0_0002, cfg).unwrap();
    let v1_b = run_vopr_seed_v1(0x716E_4BEE_71E0_0002, cfg).unwrap();
    assert_eq!(v1_a, v1_b, "VOPR v1 simulation is non-deterministic!");
}

#[test]
fn vopr_milestone9_deep_d6_anchor_cache_reorgs_async_ckpt_and_wipes() {
    // Dedicated Milestone 9 Swarm VOPR stress exercising `V2DeepAnchorCache` (`D=4`, `D=5`,
    // `Tag 5`) + coalesced wave anchor loads across reorgs, async checkpoints, `SELFDESTRUCT`
    // wipes, offline outages, and power-loss crash recovery.
    let sync_cfg = VoprConfig {
        steps: 85,
        async_checkpoint: false,
        max_ring_depth: 12,
        check_bitrot: true,
        swarm: true,
    };
    let async_cfg = VoprConfig {
        steps: 75,
        async_checkpoint: true,
        max_ring_depth: 12,
        check_bitrot: true,
        swarm: true,
    };
    for i in 0..4u64 {
        let st = run_vopr_seed_v2(0x0009_D600_0000_0001 + i, sync_cfg)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(st.commits >= 15);
    }
    for i in 0..3u64 {
        let st = run_vopr_seed_v2(0x0009_A51C_0000_0001 + i, async_cfg)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(st.commits >= 10);
    }
}
