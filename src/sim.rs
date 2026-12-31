#![forbid(unsafe_code)]

//! TigerBeetle VOPR / FoundationDB-inspired deterministic simulation engine for `ethrexdb`.
//!
//! Runs seeded (`SEED=0x...`), 100% reproducible adversarial simulations over
//! [`FaultInjectingMemoryStore`], injecting:
//! - normal commits & `V2BlockCommitSession` exec/merkle overlap + deliberate session aborts
//! - `SELFDESTRUCT` + same-block recreate + multi-block rollback & competing fork storms
//! - deep `D = 4..=6` nibble-collision `SplitBranch16` splits & collapses
//! - mega-contract storage bursts & full storage wipes
//! - live online compaction (`compact_underfilled_pages`) under pinned MVCC snapshots
//! - transient storage offline outages (`set_offline(true)` -> recovery), `ENOSPC`, `EIO`, `ShortWrite`
//! - sudden power cuts with out-of-order NVMe sector persistence & sub-512-byte torn root headers
//! - silent bit-rot verification on cloned durable snapshots (proving CRC32C rejection)
//!
//! After every crash/reopen and at end-of-seed, validates all 4 independent oracles:
//! 1. Independent Yellow Paper Appendix C & D MPT `state_root` / `storage_root` oracle
//! 2. `Database::verify_inline_merkle_v2()` (streaming full-tree inline-Merkle audit)
//! 3. `Database::audit_allocator()` (`0` page leaks across `[2, next_id)`)
//! 4. `ReadSnapshot::get_proof_v2()` + independent `verify_mpt_proof()` (inclusion & exclusion)

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use crate::codec::{
    FlatAccountRow, FlatStorageRow, rlp_encode_bytes, rlp_encode_list_header, rlp_encode_u256,
};
use crate::db::{At, Config, Database, DbError, FlatBlockUpdate};
use crate::diff::{PathUpdate, StateDiff};
use crate::io::PageStore;
use crate::io::fault::{FaultInjectingMemoryStore, InjectedFault};
use crate::key::{
    AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, KeyTag, NibblePath, SlotHash, U256,
    keccak256,
};
use crate::merkle_v2::{AnchorDensity, verify_mpt_proof};
use crate::page::{PAGE_SIZE, RootPage};
use crate::ring::BlockId;
use crate::AccountState;

/// Deterministic SplitMix64 PRNG (identical across OSes, architectures, and Rust versions).
#[derive(Clone, Debug)]
pub struct SimRng {
    state: u64,
}

impl SimRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    #[inline]
    pub fn gen_bool(&mut self, numerator: u64, denominator: u64) -> bool {
        (self.next_u64() % denominator) < numerator
    }
}

/// Configuration for a deterministic VOPR simulation run.
#[derive(Clone, Copy, Debug)]
pub struct VoprConfig {
    pub steps: usize,
    pub async_checkpoint: bool,
    pub max_ring_depth: usize,
    pub check_bitrot: bool,
    /// TigerBeetle-style Swarm Testing: deterministically randomize runtime cache/pinning/lag
    /// parameters per seed and across crash/reopen boundaries to expose edge-case combinations
    /// (tiny thrashing page caches, disabled row cache, unpinned branches, aggressive checkpoint
    /// lags, etc.) that static default configs miss.
    pub swarm: bool,
}

impl Default for VoprConfig {
    fn default() -> Self {
        Self {
            steps: 60,
            async_checkpoint: false,
            max_ring_depth: 12,
            check_bitrot: true,
            swarm: true,
        }
    }
}

/// Summary statistics returned by a successful VOPR seed run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VoprStats {
    pub seed: u64,
    pub commits: usize,
    pub session_commits: usize,
    pub session_aborts: usize,
    pub rollbacks: usize,
    pub checkpoints: usize,
    pub compactions: usize,
    pub offline_outages: usize,
    pub io_faults: usize,
    pub power_loss_crashes: usize,
    pub bitrot_checks: usize,
    pub proofs_verified: usize,
    /// TigerBeetle negative-space `StorageChecker` streaming full-tree passes verified.
    pub storage_checker_passes: usize,
    /// Live `StorageSlotFilter` (`.sflt`) builds + zero-false-negative verification passes.
    pub sflt_checks: usize,
    pub final_block: u64,
    pub final_generation: u64,
    pub final_state_root: H256,
}

fn build_vopr_db_cfg(vcfg: VoprConfig, rng: &mut SimRng, is_v1: bool) -> Config {
    if !vcfg.swarm {
        return Config {
            cache_bytes: if is_v1 { 256 * 1024 } else { 512 * 1024 },
            row_cache_bytes: if is_v1 { 128 * 1024 } else { 256 * 1024 },
            ring_capacity: vcfg.max_ring_depth,
            auto_checkpoint: vcfg.async_checkpoint,
            async_checkpoint: vcfg.async_checkpoint,
            checkpoint_lag: if vcfg.async_checkpoint { Some(4) } else { None },
            ..Default::default()
        };
    }

    // TigerBeetle Swarm Testing: vary cache sizes (including tiny thrashing caches and 0-byte
    // uncached paths), owner-gen cache, upper-branch pinning, and async checkpoint lag across
    // seeds and across crash-recovery reboots.
    const PAGE_CACHES: [usize; 5] = [0, 32 * 1024, 128 * 1024, 512 * 1024, 2 * 1024 * 1024];
    const ROW_CACHES: [usize; 4] = [0, 16 * 1024, 128 * 1024, 512 * 1024];
    const OWNER_GEN_CACHES: [usize; 3] = [0, 8 * 1024, 64 * 1024];
    const HOT_SUBTREE_CACHES: [usize; 4] = [0, 16 * 1024, 128 * 1024, 512 * 1024];
    let cache_bytes = PAGE_CACHES[rng.gen_range(PAGE_CACHES.len())];
    let row_cache_bytes = ROW_CACHES[rng.gen_range(ROW_CACHES.len())];
    let owner_gen_cache_bytes = OWNER_GEN_CACHES[rng.gen_range(OWNER_GEN_CACHES.len())];
    let hot_subtree_cache_bytes = HOT_SUBTREE_CACHES[rng.gen_range(HOT_SUBTREE_CACHES.len())];
    let storage_row_cache_bytes = if rng.gen_bool(1, 3) { Some(0) } else { None };
    let pin_upper_branches = rng.gen_bool(2, 3);
    let checkpoint_lag = if vcfg.async_checkpoint {
        Some([1usize, 2, 4, 6][rng.gen_range(4)])
    } else {
        None
    };

    Config {
        cache_bytes,
        row_cache_bytes,
        owner_gen_cache_bytes,
        hot_subtree_cache_bytes,
        storage_row_cache_bytes,
        pin_upper_branches,
        ring_capacity: vcfg.max_ring_depth,
        auto_checkpoint: vcfg.async_checkpoint,
        async_checkpoint: vcfg.async_checkpoint,
        checkpoint_lag,
        ..Default::default()
    }
}

// ============================================================================
// Independent Yellow Paper Appendix C & D Reference MPT Oracle
// ============================================================================

fn oracle_hp_encode(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
    let flag: u8 = if is_leaf { 2 } else { 0 };
    let mut out = Vec::with_capacity(nibbles.len() / 2 + 1);
    if nibbles.len() % 2 == 1 {
        out.push(((flag | 1) << 4) | nibbles[0]);
        for pair in nibbles[1..].as_chunks::<2>().0 {
            out.push((pair[0] << 4) | pair[1]);
        }
    } else {
        out.push(flag << 4);
        for pair in nibbles.as_chunks::<2>().0 {
            out.push((pair[0] << 4) | pair[1]);
        }
    }
    out
}

fn oracle_rlp_list(encoded_items: &[Vec<u8>]) -> Vec<u8> {
    let payload_len: usize = encoded_items.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(payload_len + 4);
    rlp_encode_list_header(payload_len, &mut out);
    for item in encoded_items {
        out.extend_from_slice(item);
    }
    out
}

fn oracle_child_ref(node_rlp: &[u8]) -> Vec<u8> {
    if node_rlp.is_empty() {
        vec![0x80]
    } else if node_rlp.len() < 32 {
        node_rlp.to_vec()
    } else {
        let mut out = Vec::with_capacity(33);
        rlp_encode_bytes(keccak256(node_rlp).as_bytes(), &mut out);
        out
    }
}

fn oracle_build_node(entries: &[(Vec<u8>, Vec<u8>)], depth: usize) -> Vec<u8> {
    if entries.is_empty() {
        return Vec::new();
    }
    if entries.len() == 1 {
        let hp = oracle_hp_encode(&entries[0].0[depth..], true);
        let mut item0 = Vec::new();
        rlp_encode_bytes(&hp, &mut item0);
        let mut item1 = Vec::new();
        rlp_encode_bytes(&entries[0].1, &mut item1);
        return oracle_rlp_list(&[item0, item1]);
    }
    let first = &entries[0].0;
    let last = &entries[entries.len() - 1].0;
    let mut lcp = depth;
    while lcp < first.len() && first[lcp] == last[lcp] {
        lcp += 1;
    }

    let mut branch_items: Vec<Vec<u8>> = Vec::with_capacity(17);
    for nib in 0..16u8 {
        let sub: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .filter(|(k, _)| k[lcp] == nib)
            .cloned()
            .collect();
        if sub.is_empty() {
            branch_items.push(vec![0x80]);
        } else {
            let child_rlp = oracle_build_node(&sub, lcp + 1);
            branch_items.push(oracle_child_ref(&child_rlp));
        }
    }
    branch_items.push(vec![0x80]);
    let branch_rlp = oracle_rlp_list(&branch_items);

    if lcp > depth {
        let hp = oracle_hp_encode(&first[depth..lcp], false);
        let mut item0 = Vec::new();
        rlp_encode_bytes(&hp, &mut item0);
        let item1 = oracle_child_ref(&branch_rlp);
        oracle_rlp_list(&[item0, item1])
    } else {
        branch_rlp
    }
}

pub fn oracle_mpt_root(entries: &BTreeMap<[u8; 32], Vec<u8>>) -> H256 {
    if entries.is_empty() {
        return EMPTY_TRIE_HASH;
    }
    let mut sorted: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let mut nibs = Vec::with_capacity(64);
        for &b in k {
            nibs.push(b >> 4);
            nibs.push(b & 0x0f);
        }
        sorted.push((nibs, v.clone()));
    }
    let root_rlp = oracle_build_node(&sorted, 0);
    keccak256(&root_rlp)
}

pub fn oracle_storage_root(slots: &BTreeMap<SlotHash, U256>) -> H256 {
    let mut m = BTreeMap::new();
    for (&s, &v) in slots {
        if !v.is_zero() {
            let mut rlp = Vec::new();
            rlp_encode_u256(&v, &mut rlp);
            m.insert(*s.as_bytes(), rlp);
        }
    }
    oracle_mpt_root(&m)
}

pub fn oracle_state_root(
    accounts: &BTreeMap<AccountHash, AccountState>,
    storages: &BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
) -> H256 {
    let mut m = BTreeMap::new();
    for (&a, &st) in accounts {
        let mut acct = st;
        acct.storage_root = storages
            .get(&a)
            .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
        m.insert(*a.as_bytes(), acct.encode_rlp());
    }
    oracle_mpt_root(&m)
}

#[derive(Clone, Debug)]
struct WorldState {
    block: BlockId,
    accounts: BTreeMap<AccountHash, AccountState>,
    storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
}

impl WorldState {
    fn genesis() -> Self {
        Self {
            block: BlockId {
                number: 0,
                hash: keccak256(b"vopr-genesis"),
                state_root: EMPTY_TRIE_HASH,
            },
            accounts: BTreeMap::new(),
            storages: BTreeMap::new(),
        }
    }
}

fn sim_accounts(seed: u64) -> Vec<AccountHash> {
    let mut out = Vec::with_capacity(58);
    // 24 uniform hashed accounts
    for i in 0..24u64 {
        let mut pre = [0u8; 16];
        pre[..8].copy_from_slice(&seed.to_le_bytes());
        pre[8..16].copy_from_slice(&i.to_le_bytes());
        out.push(AccountHash(keccak256(&pre)));
    }
    // 26 dense-prefix accounts all sharing 0xAB, 0xC* (forcing D=3..6 SplitBranch16 splits & collapses!)
    for i in 0..26u8 {
        let mut h = [0u8; 32];
        h[0] = 0xAB;
        h[1] = 0xC0 | (i & 0x03); // heavy collisions in D=4
        h[2] = if i < 22 { 0xD0 } else { 0xE0 | (i & 0x07) }; // D=5..6 collisions
        h[3] = i;
        h[31] = (seed as u8) ^ i;
        out.push(AccountHash(H256(h)));
    }
    // 2 mega-contract accounts (indices 50, 51)
    for m in 0..2u64 {
        let mut pre = [0u8; 16];
        pre[..8].copy_from_slice(&(seed ^ 0xDEAD_BEEF).to_le_bytes());
        pre[8..16].copy_from_slice(&(10_000 + m).to_le_bytes());
        out.push(AccountHash(keccak256(&pre)));
    }
    out
}

fn sim_slots(seed: u64, count: usize) -> Vec<SlotHash> {
    (0..count)
        .map(|i| {
            let mut pre = [0u8; 16];
            pre[..8].copy_from_slice(&(seed ^ 0x5107_5107).to_le_bytes());
            pre[8..16].copy_from_slice(&(i as u64).to_le_bytes());
            SlotHash(keccak256(&pre))
        })
        .collect()
}

fn make_block_hash(seed: u64, number: u64, salt: u64) -> H256 {
    let mut pre = [0u8; 24];
    pre[..8].copy_from_slice(&seed.to_le_bytes());
    pre[8..16].copy_from_slice(&number.to_le_bytes());
    pre[16..24].copy_from_slice(&salt.to_le_bytes());
    keccak256(&pre)
}

fn assert_world_matches_db_v2(
    db: &Database,
    expected: &WorldState,
    universe_accounts: &[AccountHash],
    universe_slots: &[SlotHash],
    rng: &mut SimRng,
    stats: &mut VoprStats,
    ctx: &str,
) -> Result<(), String> {
    let snap = db
        .begin_read(At::Head)
        .map_err(|e| format!("{ctx}: begin_read failed: {e}"))?;
    if snap.block().hash != expected.block.hash || snap.block().number != expected.block.number {
        return Err(format!(
            "{ctx}: head block mismatch: db={:?} expected={:?}",
            snap.block(),
            expected.block
        ));
    }
    if snap.block().state_root != expected.block.state_root {
        return Err(format!(
            "{ctx}: head state_root mismatch: db={:?} expected={:?}",
            snap.block().state_root,
            expected.block.state_root
        ));
    }
    for &a in universe_accounts {
        let got = snap
            .account(a)
            .map_err(|e| format!("{ctx}: snap.account({a:?}) failed: {e}"))?;
        let mut exp = expected.accounts.get(&a).copied();
        if let Some(ref mut st) = exp {
            st.storage_root = expected
                .storages
                .get(&a)
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
        }
        if got != exp {
            return Err(format!(
                "{ctx}: account {a:?} mismatch: db={got:?} expected={exp:?}"
            ));
        }
        // Also cross-check direct native typed read path.
        let got_direct = snap
            .get_account_direct(a)
            .map_err(|e| format!("{ctx}: get_account_direct({a:?}) failed: {e}"))?;
        if got_direct != exp {
            return Err(format!(
                "{ctx}: get_account_direct({a:?}) mismatch: db={got_direct:?} expected={exp:?}"
            ));
        }

        let exp_slots = expected.storages.get(&a);
        // Check all expected slots + a sample of universe slots (to catch stale post-wipe ghosts).
        for (idx, &s) in universe_slots.iter().enumerate() {
            if idx < 16 || exp_slots.is_some_and(|m| m.contains_key(&s)) {
                let want = exp_slots
                    .and_then(|m| m.get(&s).copied())
                    .filter(|v| !v.is_zero());
                let got_s = snap
                    .storage(a, s)
                    .map_err(|e| format!("{ctx}: snap.storage failed: {e}"))?;
                if got_s != want {
                    return Err(format!(
                        "{ctx}: storage ({a:?}, {s:?}) mismatch: db={got_s:?} expected={want:?}"
                    ));
                }
                let got_sd = snap
                    .get_storage_direct(a, s)
                    .map_err(|e| format!("{ctx}: get_storage_direct failed: {e}"))?;
                let want_bytes = want.map(|u| u.0);
                if got_sd != want_bytes {
                    return Err(format!(
                        "{ctx}: get_storage_direct ({a:?}, {s:?}) mismatch: db={got_sd:?} expected={want_bytes:?}"
                    ));
                }
            }
        }
    }

    // Verify 4 cryptographic Yellow Paper inclusion/exclusion proofs against snap.block().state_root!
    for _ in 0..4 {
        let a = universe_accounts[rng.gen_range(universe_accounts.len())];
        let probe_slots = vec![
            universe_slots[rng.gen_range(universe_slots.len())],
            universe_slots[rng.gen_range(universe_slots.len())],
        ];
        let proof = snap
            .get_proof_v2(a, &probe_slots)
            .map_err(|e| format!("{ctx}: get_proof_v2 failed: {e}"))?;
        let acct_path = NibblePath::from_h256(&a.0);
        let verified_acct = verify_mpt_proof(
            snap.block().state_root,
            &acct_path,
            &proof.account_proof,
        )
        .map_err(|e| format!("{ctx}: verify_mpt_proof(account) failed: {e}"))?;
        let exp_acct = expected.accounts.get(&a).map(|st| {
            let mut c = *st;
            c.storage_root = expected
                .storages
                .get(&a)
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
            c.encode_rlp()
        });
        if verified_acct != exp_acct {
            return Err(format!(
                "{ctx}: verified account proof payload mismatch for {a:?}"
            ));
        }
        let sroot = proof.state.map_or(EMPTY_TRIE_HASH, |st| st.storage_root);
        for sp in &proof.storage_proofs {
            let slot_path = NibblePath::from_h256(&sp.slot.0);
            let verified_slot = verify_mpt_proof(sroot, &slot_path, &sp.proof)
                .map_err(|e| format!("{ctx}: verify_mpt_proof(storage) failed: {e}"))?;
            let exp_val = expected
                .storages
                .get(&a)
                .and_then(|m| m.get(&sp.slot).copied())
                .filter(|v| !v.is_zero())
                .map(|v| {
                    let mut rlp = Vec::new();
                    rlp_encode_u256(&v, &mut rlp);
                    rlp
                });
            if verified_slot != exp_val {
                return Err(format!(
                    "{ctx}: verified storage proof payload mismatch for ({a:?}, {:?})",
                    sp.slot
                ));
            }
        }
        stats.proofs_verified += 1;
    }

    Ok(())
}

fn verify_durable_invariants_v2(
    db: &Database,
    durable_world: Option<&WorldState>,
    stats: Option<&mut VoprStats>,
    ctx: &str,
) -> Result<(), String> {
    let verified_root = db
        .verify_inline_merkle_v2()
        .map_err(|e| format!("{ctx}: verify_inline_merkle_v2 failed: {e}"))?;
    let dur_head = db.durable_head();
    if verified_root != dur_head.block.state_root {
        return Err(format!(
            "{ctx}: verify_inline_merkle_v2 root {verified_root:?} != durable_head.state_root {:?}",
            dur_head.block.state_root
        ));
    }
    let audit = db
        .audit_allocator()
        .map_err(|e| format!("{ctx}: audit_allocator failed: {e}"))?;
    let accounted =
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages;
    if accounted != audit.next_id - 2 {
        return Err(format!(
            "{ctx}: allocator page leak detected: live={} + meta={} + free/q={} != next_id-2 ({})",
            audit.live_tree_pages,
            audit.free_list_meta_pages,
            audit.free_or_quarantined_pages,
            audit.next_id - 2
        ));
    }

    // TigerBeetle-style negative-space `StorageChecker`: stream EVERY physical durable key on disk
    // and assert 100% 1-to-1 equivalence with the independent model (ZERO zombie accounts, ZERO
    // zombie live-incarnation storage slots, ZERO silent payload drift!).
    if let Some(world) = durable_world {
        let is_v6 = db.is_format_v6();
        let mut disk_accts: HashMap<AccountHash, (FlatAccountRow, crate::codec::StorageAnchorLoc)> =
            HashMap::new();
        let mut disk_slots: Vec<(AccountHash, SlotHash, FlatStorageRow)> = Vec::new();
        let mut v6_phys_anchors: std::collections::BTreeSet<crate::key::DbKey> =
            std::collections::BTreeSet::new();
        let mut v6_phys_d0_gens: HashMap<AccountHash, u64> = HashMap::new();
        let mut v6_merkle_d0_gens: HashMap<AccountHash, u64> = HashMap::new();
        db.visit_durable_entries_streaming(|key, val| {
            match key.tag {
                KeyTag::FlatAccount => {
                    let a = AccountHash(key.path.prefix_h256().expect("FlatAccount 64 nibbles"));
                    let (row, loc) = FlatAccountRow::decode_for_format(val, is_v6)
                        .map_err(|e| DbError::Io(crate::io::IoError::Injected(format!("{e}"))))?;
                    disk_accts.insert(a, (row, loc));
                }
                KeyTag::FlatStorage => {
                    let a = AccountHash(key.path.prefix_h256().expect("FlatStorage owner"));
                    let s = SlotHash(key.path.suffix_h256().expect("FlatStorage slot"));
                    let row = FlatStorageRow::decode(val)
                        .map_err(|e| DbError::Io(crate::io::IoError::Injected(format!("{e}"))))?;
                    disk_slots.push((a, s, row));
                }
                KeyTag::StateMerkleAnchor if is_v6 => {
                    if key.path.len() <= crate::merkle_v2::DEFAULT_STATE_ANCHOR_DEPTH {
                        return Err(DbError::Io(crate::io::IoError::Injected(format!(
                            "Format v6 physical_root StateMerkleAnchor {:?} has depth <= 3 (must live in merkle_root)",
                            key.path
                        ))));
                    }
                    let sum = crate::merkle_v2::SubtreeSummary::decode_for_format(val, true)
                        .map_err(|e| DbError::Io(crate::io::IoError::Injected(format!("{e}"))))?;
                    if !sum.is_leaf_split() {
                        return Err(DbError::Io(crate::io::IoError::Injected(format!(
                            "Format v6 physical_root StateMerkleAnchor {:?} is NOT leaf_split: {sum:?}",
                            key.path
                        ))));
                    }
                    v6_phys_anchors.insert(key);
                }
                KeyTag::StorageMerkleAnchor if is_v6 => {
                    let (sgen, sum) =
                        crate::merkle_v2::SubtreeSummary::decode_storage_for_format(val, true)
                            .map_err(|e| DbError::Io(crate::io::IoError::Injected(format!("{e}"))))?;
                    if !sum.is_leaf_split() {
                        return Err(DbError::Io(crate::io::IoError::Injected(format!(
                            "Format v6 physical_root StorageMerkleAnchor {:?} is NOT leaf_split: {sum:?}",
                            key.path
                        ))));
                    }
                    if key.path.len() == 64 {
                        let a = AccountHash(key.path.prefix_h256().expect("D=0 storage owner"));
                        v6_phys_d0_gens.insert(a, sgen);
                    }
                    v6_phys_anchors.insert(key);
                }
                _ => {}
            }
            Ok(())
        })
        .map_err(|e| format!("{ctx}: StorageChecker streaming scan failed: {e}"))?;

        if is_v6 {
            db.visit_durable_merkle_entries_streaming(|key, val| {
                if v6_phys_anchors.contains(&key) {
                    return Err(DbError::Io(crate::io::IoError::Injected(format!(
                        "Format v6 cross-tree DUPLICATE anchor {:?} present in BOTH physical_root and merkle_root!",
                        key
                    ))));
                }
                match key.tag {
                    KeyTag::StateMerkleAnchor => {
                        let sum =
                            crate::merkle_v2::SubtreeSummary::decode_for_format(val, true).map_err(|e| {
                                DbError::Io(crate::io::IoError::Injected(format!("{e}")))
                            })?;
                        if key.path.len() > crate::merkle_v2::DEFAULT_STATE_ANCHOR_DEPTH
                            && sum.is_leaf_split()
                        {
                            return Err(DbError::Io(crate::io::IoError::Injected(format!(
                                "Format v6 merkle_root D>3 StateMerkleAnchor {:?} is unexpectedly leaf_split!",
                                key.path
                            ))));
                        }
                    }
                    KeyTag::StorageMerkleAnchor => {
                        let (sgen, sum) =
                            crate::merkle_v2::SubtreeSummary::decode_storage_for_format(val, true)
                                .map_err(|e| {
                                    DbError::Io(crate::io::IoError::Injected(format!("{e}")))
                                })?;
                        if sum.is_leaf_split() {
                            return Err(DbError::Io(crate::io::IoError::Injected(format!(
                                "Format v6 merkle_root StorageMerkleAnchor {:?} is unexpectedly leaf_split!",
                                key.path
                            ))));
                        }
                        if key.path.len() == 64 {
                            let a = AccountHash(key.path.prefix_h256().expect("D=0 storage owner"));
                            v6_merkle_d0_gens.insert(a, sgen);
                        }
                    }
                    _ => {}
                }
                Ok(())
            })
            .map_err(|e| format!("{ctx}: Format v6 merkle_root StorageChecker failed: {e}"))?;
        }

        if disk_accts.len() != world.accounts.len() {
            return Err(format!(
                "{ctx}: StorageChecker account count mismatch: disk={} model={}",
                disk_accts.len(),
                world.accounts.len()
            ));
        }
        for (&a, (row, loc)) in &disk_accts {
            let Some(exp_st) = world.accounts.get(&a) else {
                return Err(format!(
                    "{ctx}: StorageChecker ZOMBIE account on disk: {a:?}"
                ));
            };
            let mut want = *exp_st;
            want.storage_root = world
                .storages
                .get(&a)
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
            if row.account != want {
                return Err(format!(
                    "{ctx}: StorageChecker account {a:?} mismatch: disk={:?} model={want:?}",
                    row.account
                ));
            }
            if is_v6 {
                let want_loc = if row.account.storage_root == EMPTY_TRIE_HASH {
                    crate::codec::StorageAnchorLoc::Unknown
                } else if v6_phys_d0_gens.get(&a).copied() == Some(row.storage_generation) {
                    crate::codec::StorageAnchorLoc::CoLocated
                } else if v6_merkle_d0_gens.get(&a).copied() == Some(row.storage_generation) {
                    crate::codec::StorageAnchorLoc::MerkleTree
                } else {
                    crate::codec::StorageAnchorLoc::Inline
                };
                if *loc != want_loc {
                    return Err(format!(
                        "{ctx}: Format v6 StorageAnchorLoc mismatch for {a:?}: disk={loc:?} expected={want_loc:?}"
                    ));
                }
            }
        }

        let mut live_slot_count = 0usize;
        for (a, s, srow) in disk_slots {
            // Only slots matching a live owner's current `storage_generation` are live; obsolete
            // pre-SELFDESTRUCT tombstones from older incarnations are logically invisible by design.
            if let Some((arow, _)) = disk_accts.get(&a)
                && srow.storage_generation == arow.storage_generation
            {
                let exp_v = world
                    .storages
                    .get(&a)
                    .and_then(|m| m.get(&s).copied())
                    .filter(|v| !v.is_zero());
                if exp_v != Some(srow.value) {
                    return Err(format!(
                        "{ctx}: StorageChecker ZOMBIE/MISMATCHED live slot ({a:?}, {s:?}): disk={:?} model={exp_v:?}",
                        srow.value
                    ));
                }
                live_slot_count += 1;
            }
        }
        let model_live_slots: usize = world
            .storages
            .iter()
            .filter(|(a, _)| world.accounts.contains_key(*a))
            .map(|(_, m)| m.values().filter(|v| !v.is_zero()).count())
            .sum();
        if live_slot_count != model_live_slots {
            return Err(format!(
                "{ctx}: StorageChecker live slot count mismatch: disk={live_slot_count} model={model_live_slots}"
            ));
        }
        if let Some(st) = stats {
            st.storage_checker_passes += 1;
        }
    }
    Ok(())
}

fn probe_silent_bitrot_v2(
    store: &FaultInjectingMemoryStore,
    rng: &mut SimRng,
    stats: &mut VoprStats,
    ctx: &str,
) -> Result<(), String> {
    let cloned = Arc::new(store.crash_drop_all_unsynced());
    let total_pages = cloned.stable_page_count();
    if total_pages <= 2 {
        return Ok(());
    }

    // 1. Flip a bit inside one RootPage header (slot 0 or 1): if gen >= 1, Database::open MUST
    //    reject the corrupted slot via CRC32C and cleanly recover the valid alternate slot!
    let base_open = Database::open(
        Arc::new(store.crash_drop_all_unsynced()),
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
    )
    .map_err(|e| format!("{ctx}: bitrot baseline open failed: {e}"))?;
    let base_gen = base_open.durable_head().generation;
    let _ = base_open.shutdown();

    if base_gen >= 1 {
        let root_copy = Arc::new(store.crash_drop_all_unsynced());
        let bad_slot = base_gen & 1;
        let alt_slot = bad_slot ^ 1;
        let file_len = root_copy.len_bytes().unwrap_or(0);
        let alt_valid_gen = root_copy
            .read_pages(&[alt_slot])
            .ok()
            .and_then(|mut b| b.outcomes.pop())
            .and_then(|r| r.ok())
            .and_then(|p| RootPage::decode_with_major(&p, alt_slot).ok())
            .and_then(|(r, _)| {
                if file_len >= r.next_id.saturating_mul(PAGE_SIZE as u64) {
                    Some(r.generation)
                } else {
                    None
                }
            });

        // Corrupt inside the 192-byte RootPage header (e.g. byte 16..176).
        let byte_pos = 16 + rng.gen_range(160);
        let bit = (rng.next_u64() & 7) as u8;
        assert!(root_copy.flip_stable_bit(bad_slot, byte_pos, bit));
        let open_res = Database::open(
            root_copy,
            Config {
                cache_bytes: 0,
                auto_checkpoint: false,
                ..Default::default()
            },
        );
        match alt_valid_gen {
            Some(expected_alt_gen) => {
                let recovered = open_res.map_err(|e| {
                    format!("{ctx}: single-root bitrot should fail over to gen {expected_alt_gen}, got {e}")
                })?;
                if recovered.durable_head().generation != expected_alt_gen {
                    return Err(format!(
                        "{ctx}: root bitrot failover expected gen {expected_alt_gen}, got {}",
                        recovered.durable_head().generation
                    ));
                }
                verify_durable_invariants_v2(
                    &recovered,
                    None,
                    None,
                    &format!("{ctx}/root_bitrot_failover"),
                )?;
                let _ = recovered.shutdown();
            }
            None => {
                // The alternate root slot was ALREADY torn by an in-flight power cut right before
                // this probe -> corrupting the sole remaining valid root slot MUST fail closed!
                match open_res {
                    Err(DbError::NoValidRoot) => {}
                    Err(e) => {
                        return Err(format!(
                            "{ctx}: double-root bitrot expected NoValidRoot, got {e}"
                        ));
                    }
                    Ok(_) => {
                        return Err(format!(
                            "{ctx}: double-root bitrot unexpectedly opened without error!"
                        ));
                    }
                }
            }
        }
        stats.bitrot_checks += 1;
    }

    // 2. Flip a bit inside a live reachable B+ tree page (tree_root): verify_inline_merkle_v2
    //    MUST detect CRC32C corruption rather than silently accepting tampered bytes!
    let tree_copy = Arc::new(store.crash_drop_all_unsynced());
    let active_slot = base_gen & 1;
    let raw_root = tree_copy
        .read_pages(&[active_slot])
        .map_err(|e| format!("{ctx}: read root page failed: {e}"))?
        .outcomes
        .pop()
        .unwrap()
        .map_err(|e| format!("{ctx}: root page outcome failed: {e}"))?;
    let active_root = RootPage::decode(&raw_root, active_slot)
        .map_err(|e| format!("{ctx}: decode active root failed: {e}"))?;
    let root_pid = active_root.physical_root.id;
    let merkle_pid = active_root.merkle_root.id;
    if root_pid >= 2 {
        let byte_pos = rng.gen_range(PAGE_SIZE);
        let bit = (rng.next_u64() & 7) as u8;
        assert!(tree_copy.flip_stable_bit(root_pid, byte_pos, bit));
        // Either Database::open (which immediately decodes the root page / anchor cache / jump table)
        // OR verify_inline_merkle_v2() MUST reject the bit-rotted page via CRC32C!
        match Database::open(
            tree_copy,
            Config {
                cache_bytes: 0,
                auto_checkpoint: false,
                ..Default::default()
            },
        ) {
            Err(_) => {
                // Caught immediately on open via CRC32C!
            }
            Ok(tampered) => {
                let res = tampered.verify_inline_merkle_v2();
                let _ = tampered.shutdown();
                if res.is_ok() {
                    return Err(format!(
                        "{ctx}: silent bit-rot on live root_pid={root_pid} byte={byte_pos} bit={bit} was NOT caught by CRC32C!"
                    ));
                }
            }
        }
        stats.bitrot_checks += 1;
    }

    // 3. TigerBeetle Format v4 Misdirected-Write & `merkle_root` Bit-Rot Probe:
    //    Copy valid-CRC `physical_root` over `merkle_root` (misdirected write!) -> MUST fail closed!
    if merkle_pid >= 2 && root_pid >= 2 && merkle_pid != root_pid {
        let misdir_copy = Arc::new(store.crash_drop_all_unsynced());
        assert!(misdir_copy.inject_misdirected_write(root_pid, merkle_pid));
        match Database::open(
            misdir_copy,
            Config {
                cache_bytes: 0,
                auto_checkpoint: false,
                ..Default::default()
            },
        ) {
            Err(_) => {}
            Ok(tampered) => {
                let res = tampered.verify_inline_merkle_v2();
                let _ = tampered.shutdown();
                if res.is_ok() {
                    return Err(format!(
                        "{ctx}: TigerBeetle misdirected write (physical_root {root_pid} -> merkle_root {merkle_pid}) was NOT caught!"
                    ));
                }
            }
        }
        stats.bitrot_checks += 1;
    }

    Ok(())
}

/// Run one deterministic VOPR simulation seed against **Format v2** (Inline-Merkle,
/// `V2SessionActor`, and `CheckpointActor`), returning detailed statistics or a reproducible error
/// string containing `SEED=0x...` and the failing step.
pub fn run_vopr_seed_v2(seed: u64, vcfg: VoprConfig) -> Result<VoprStats, String> {
    run_vopr_seed_inline_merkle(seed, vcfg, 2, AnchorDensity::Dense)
}

/// Run one deterministic VOPR simulation seed against **Format v3** (Paprika 256-way `FanOutPage`
/// root + compact `BranchV3` + Inline-Merkle + `V2SessionActor` + `CheckpointActor`).
pub fn run_vopr_seed_v3(seed: u64, vcfg: VoprConfig) -> Result<VoprStats, String> {
    run_vopr_seed_inline_merkle(seed, vcfg, 3, AnchorDensity::Dense)
}

/// Run one deterministic VOPR simulation seed against **Format v4** (dual-tree pure flat
/// `physical_root` + pure compact Merkle `merkle_root` + single-wave anchor fetch + `CheckpointActor`).
pub fn run_vopr_seed_v4(seed: u64, vcfg: VoprConfig) -> Result<VoprStats, String> {
    run_vopr_seed_inline_merkle(seed, vcfg, 4, AnchorDensity::Dense)
}

/// Run one deterministic VOPR simulation seed against **Format v5** (dual-tree v4 architecture +
/// `PageKind::DataV5` per-page key prefix & row compression + `CheckpointActor`).
pub fn run_vopr_seed_v5(seed: u64, vcfg: VoprConfig) -> Result<VoprStats, String> {
    run_vopr_seed_inline_merkle(seed, vcfg, 5, AnchorDensity::Dense)
}

/// Run one deterministic VOPR simulation seed against **Format v6** (true co-located leaf-Merkle
/// `physical_root` + compact upper `merkle_root` + `DataV5` + `CheckpointActor`).
pub fn run_vopr_seed_v6(seed: u64, vcfg: VoprConfig) -> Result<VoprStats, String> {
    run_vopr_seed_inline_merkle(seed, vcfg, 6, AnchorDensity::Dense)
}

/// [`run_vopr_seed_v6`] with a file that has [`AnchorDensity::Sparse`].
pub fn run_vopr_seed_v6_sparse(seed: u64, vcfg: VoprConfig) -> Result<VoprStats, String> {
    run_vopr_seed_inline_merkle(seed, vcfg, 6, AnchorDensity::Sparse)
}

fn run_vopr_seed_inline_merkle(
    seed: u64,
    vcfg: VoprConfig,
    format_major: u16,
    density: AnchorDensity,
) -> Result<VoprStats, String> {
    let mut rng = SimRng::new(seed);
    let mut stats = VoprStats {
        seed,
        ..Default::default()
    };
    let universe_accounts = sim_accounts(seed);
    let universe_slots = sim_slots(seed, 48);

    let genesis = WorldState::genesis();
    let mut store = Arc::new(FaultInjectingMemoryStore::new());

    let init_cfg = build_vopr_db_cfg(vcfg, &mut rng, false);
    let mut db = match format_major {
        6 => Database::create_v6_with_anchor_density(
            store.clone(),
            init_cfg,
            genesis.block,
            density,
        ),
        5 => Database::create_v5(store.clone(), init_cfg, genesis.block),
        4 => Database::create_v4(store.clone(), init_cfg, genesis.block),
        3 => Database::create_v3(store.clone(), init_cfg, genesis.block),
        _ => Database::create_v2(store.clone(), init_cfg, genesis.block),
    }
    .map_err(|e| format!("SEED=0x{seed:016x}: create_v{format_major} failed: {e}"))?;

    let mut history: Vec<WorldState> = vec![genesis.clone()];
    let mut durable_by_hash: HashMap<H256, WorldState> = HashMap::new();
    durable_by_hash.insert(genesis.block.hash, genesis);
    let mut salt_counter: u64 = 1;

    for step in 0..vcfg.steps {
        let ctx = format!("SEED=0x{seed:016x} step={step}");
        let action = rng.gen_range(100);

        // Keep uncommitted overlay depth safely below max_ring_depth unless testing rollback/ckpt.
        let durable_block_num = db.durable_head().block.number;
        let head_block_num = history.last().unwrap().block.number;
        let uncommitted = head_block_num.saturating_sub(durable_block_num) as usize;

        if action < 52 && uncommitted + 1 < vcfg.max_ring_depth {
            // === ACTION 1: Commit a new block (direct OR V2BlockCommitSession + optional abort) ===
            let parent_world = history.last().unwrap().clone();
            let mut next_accounts = parent_world.accounts.clone();
            let mut next_storages = parent_world.storages.clone();
            let next_num = parent_world.block.number + 1;
            salt_counter += 1;
            let next_hash = make_block_hash(seed, next_num, salt_counter);

            let num_muts = 1 + rng.gen_range(8);
            let mut acct_updates: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();
            let mut stor_updates: BTreeMap<AccountHash, Vec<(SlotHash, Option<U256>)>> =
                BTreeMap::new();
            let mut wiped_set: BTreeMap<AccountHash, ()> = BTreeMap::new();

            for _ in 0..num_muts {
                let a = if rng.gen_bool(1, 5) {
                    // Hit mega-contracts frequently to force D=1..3 storage splits & wipes.
                    universe_accounts[50 + rng.gen_range(2)]
                } else if rng.gen_bool(1, 2) {
                    // Hit dense 0xAB,0xC* prefix to force D=4..6 state splits & collapses.
                    universe_accounts[24 + rng.gen_range(26)]
                } else {
                    universe_accounts[rng.gen_range(24)]
                };

                let mode = rng.gen_range(10);
                if mode == 0 && next_accounts.contains_key(&a) {
                    // Pure SELFDESTRUCT (delete account + wipe storage).
                    next_accounts.remove(&a);
                    next_storages.remove(&a);
                    acct_updates.insert(a, None);
                    wiped_set.insert(a, ());
                    stor_updates.remove(&a);
                } else if mode == 1 {
                    // Same-block SELFDESTRUCT + recreate with fresh storage!
                    let st = AccountState {
                        nonce: (step as u64) + 1,
                        balance: U256::from_u64((rng.next_u64() % 100_000) + 1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    next_accounts.insert(a, st);
                    let mut fresh_map = BTreeMap::new();
                    let mut delta_slots = Vec::new();
                    let sc = 1 + rng.gen_range(4);
                    for _ in 0..sc {
                        let s = universe_slots[rng.gen_range(universe_slots.len())];
                        let v = U256::from_u64((rng.next_u64() % 9999) + 1);
                        fresh_map.insert(s, v);
                        delta_slots.push((s, Some(v)));
                    }
                    next_storages.insert(a, fresh_map);
                    acct_updates.insert(a, Some(st));
                    wiped_set.insert(a, ());
                    stor_updates.insert(a, delta_slots);
                } else {
                    // Normal upsert account + 0..6 storage slot sets/deletes (more on mega-contracts).
                    let prev_nonce = next_accounts.get(&a).map_or(0, |s| s.nonce);
                    let st = AccountState {
                        nonce: prev_nonce + 1,
                        balance: U256::from_u64((rng.next_u64() % 1_000_000) + 1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    next_accounts.insert(a, st);
                    acct_updates.insert(a, Some(st));

                    let is_mega = a == universe_accounts[50] || a == universe_accounts[51];
                    let slot_ops = if is_mega {
                        2 + rng.gen_range(12)
                    } else {
                        rng.gen_range(4)
                    };
                    if slot_ops > 0 {
                        let entry = next_storages.entry(a).or_default();
                        let delta = stor_updates.entry(a).or_default();
                        let mut per_slot: BTreeMap<SlotHash, Option<U256>> = BTreeMap::new();
                        for &(s, v) in delta.iter() {
                            per_slot.insert(s, v);
                        }
                        for _ in 0..slot_ops {
                            let s = universe_slots[rng.gen_range(universe_slots.len())];
                            if rng.gen_bool(1, 4) {
                                entry.remove(&s);
                                per_slot.insert(s, None);
                            } else {
                                let v = U256::from_u64((rng.next_u64() % 1_000_000) + 1);
                                entry.insert(s, v);
                                per_slot.insert(s, Some(v));
                            }
                        }
                        if entry.is_empty() {
                            next_storages.remove(&a);
                        }
                        *delta = per_slot.into_iter().collect();
                    }
                }
            }

            let wiped_storages: Vec<AccountHash> = wiped_set.keys().copied().collect();
            let update = FlatBlockUpdate {
                parent: parent_world.block,
                block_number: next_num,
                block_hash: next_hash,
                accounts: acct_updates.into_iter().collect(),
                storage: stor_updates.into_iter().collect(),
                wiped_storages,
            };

            // Optionally exercise V2SessionActor abort before real commit!
            if rng.gen_bool(1, 6) {
                let mut aborted = db
                    .begin_v2_block_session(parent_world.block, next_num, next_hash)
                    .map_err(|e| format!("{ctx}: begin_v2_block_session(abort) failed: {e}"))?;
                let touched: Vec<AccountHash> = update.accounts.iter().map(|(a, _)| *a).collect();
                aborted.prefetch_touched(&touched);
                if let Some((a, slots)) = update.storage.first() {
                    let wiped = update.wiped_storages.contains(a);
                    aborted.submit_storage_deltas(*a, slots, wiped);
                }
                drop(aborted);
                stats.session_aborts += 1;
            }

            let receipt = if rng.gen_bool(1, 2) {
                let mut sess = db
                    .begin_v2_block_session(parent_world.block, next_num, next_hash)
                    .map_err(|e| format!("{ctx}: begin_v2_block_session failed: {e}"))?;
                let touched: Vec<AccountHash> = update.accounts.iter().map(|(a, _)| *a).collect();
                sess.prefetch_touched_owned(touched);
                for (a, slots) in &update.storage {
                    let wiped = update.wiped_storages.contains(a);
                    // Exercise Milestone 8 multi-wave per-D=1 incremental storage & late-tx misses:
                    // submit first half of slots in wave 1, optionally drop the final slot from
                    // session submission so `finish()` must reuse partial `storage_children` hits!
                    let split_at = if slots.len() >= 2 && rng.gen_bool(1, 2) {
                        slots.len() - 1
                    } else {
                        slots.len()
                    };
                    if split_at >= 2 {
                        let mid = split_at / 2;
                        sess.submit_storage_deltas(*a, &slots[..mid], wiped);
                        if let Some((_, st)) = update.accounts.iter().find(|(k, _)| k == a) {
                            sess.submit_contract_update_owned(
                                *a,
                                *st,
                                slots[mid..split_at].to_vec(),
                                false,
                            );
                        } else {
                            sess.submit_storage_deltas_owned(
                                *a,
                                slots[mid..split_at].to_vec(),
                                false,
                            );
                        }
                    } else if let Some((_, st)) = update.accounts.iter().find(|(k, _)| k == a) {
                        sess.submit_contract_update(*a, *st, &slots[..split_at], wiped);
                    } else {
                        sess.submit_storage_deltas(*a, &slots[..split_at], wiped);
                    }
                }
                if !update.accounts.is_empty() {
                    // Occasionally omit the last account from `submit_account_deltas` to exercise
                    // partial `precombined_l3` fallback and mixed parent-account handoff!
                    let acct_cut = if update.accounts.len() >= 2 && rng.gen_bool(1, 3) {
                        update.accounts.len() - 1
                    } else {
                        update.accounts.len()
                    };
                    sess.submit_account_deltas_owned(update.accounts[..acct_cut].to_vec());
                }
                stats.session_commits += 1;
                sess.finish(update)
                    .map_err(|e| format!("{ctx}: V2BlockCommitSession::finish failed: {e}"))?
            } else {
                db.commit_flat_v2(update)
                    .map_err(|e| format!("{ctx}: commit_flat_v2 failed: {e}"))?
            };

            let exp_root = oracle_state_root(&next_accounts, &next_storages);
            if receipt.visible.block.state_root != exp_root {
                return Err(format!(
                    "{ctx}: state_root oracle mismatch! db={:?} oracle={:?}",
                    receipt.visible.block.state_root, exp_root
                ));
            }
            let new_world = WorldState {
                block: receipt.visible.block,
                accounts: next_accounts,
                storages: next_storages,
            };
            history.push(new_world.clone());
            // Record in durable_by_hash if async checkpointing may advance to it!
            durable_by_hash.insert(new_world.block.hash, new_world);
            stats.commits += 1;

            if step % 7 == 0 {
                assert_world_matches_db_v2(
                    &db,
                    history.last().unwrap(),
                    &universe_accounts,
                    &universe_slots,
                    &mut rng,
                    &mut stats,
                    &format!("{ctx}/post_commit"),
                )?;
            }
        } else if action < 64 && uncommitted > 0 {
            // === ACTION 2: Multi-block chain reorg / rollback ===
            if vcfg.async_checkpoint {
                // Re-sync durable floor so we only roll back to a valid block >= durable_head.
                let dur_hash = db.durable_head().block.hash;
                if let Some(dur_idx) = history.iter().position(|w| w.block.hash == dur_hash)
                    && dur_idx + 1 < history.len()
                {
                    let target_idx = dur_idx + rng.gen_range(history.len() - dur_idx - 1);
                    let depth = history.len() - 1 - target_idx;
                    match db.rollback(depth) {
                        Ok(_) => {
                            history.truncate(target_idx + 1);
                            stats.rollbacks += 1;
                        }
                        Err(DbError::Ring(_)) => {
                            // Async checkpoint advanced past target_hash concurrently — legal!
                        }
                        Err(e) => return Err(format!("{ctx}: rollback({depth}) failed: {e}")),
                    }
                }
            } else {
                let dur_hash = db.durable_head().block.hash;
                let dur_idx = history
                    .iter()
                    .position(|w| w.block.hash == dur_hash)
                    .ok_or_else(|| format!("{ctx}: durable head missing from history"))?;
                if dur_idx + 1 < history.len() {
                    let target_idx = dur_idx + rng.gen_range(history.len() - dur_idx - 1);
                    let depth = history.len() - 1 - target_idx;
                    db.rollback(depth)
                        .map_err(|e| format!("{ctx}: sync rollback({depth}) failed: {e}"))?;
                    history.truncate(target_idx + 1);
                    stats.rollbacks += 1;
                    assert_world_matches_db_v2(
                        &db,
                        history.last().unwrap(),
                        &universe_accounts,
                        &universe_slots,
                        &mut rng,
                        &mut stats,
                        &format!("{ctx}/post_rollback"),
                    )?;
                }
            }
        } else if action < 76 {
            // === ACTION 3: Clean checkpoint ===
            let target = history.last().unwrap().block.hash;
            let dur = db
                .checkpoint_through(target)
                .map_err(|e| format!("{ctx}: checkpoint_through failed: {e}"))?;
            let dur_world = history.last().unwrap().clone();
            durable_by_hash.insert(dur.block.hash, dur_world.clone());
            stats.checkpoints += 1;
            verify_durable_invariants_v2(
                &db,
                Some(&dur_world),
                Some(&mut stats),
                &format!("{ctx}/post_checkpoint"),
            )?;
            // Periodically build/refresh live `StorageSlotFilter` (`.sflt`) inside VOPR and verify
            // ZERO false negatives across every live slot!
            if rng.gen_bool(1, 3) {
                let _ = match rng.gen_range(4) {
                    0 => db.build_storage_filter(64 * 1024, 0),
                    1 => db.build_storage_filter_auto(32 * 1024, 10.0),
                    2 => db.build_storage_filter_ribbon(32 * 1024, if rng.gen_bool(1, 2) { 7 } else { 8 }),
                    _ => db.build_storage_filter_l3_hot(16 * 1024, 7),
                }
                .map_err(|e| format!("{ctx}: build_storage_filter failed: {e}"))?;
                let snap = db
                    .begin_read(At::Head)
                    .map_err(|e| format!("{ctx}: begin_read(sflt) failed: {e}"))?;
                for (&a, slots) in &dur_world.storages {
                    if !dur_world.accounts.contains_key(&a) {
                        continue;
                    }
                    for (&s, &v) in slots {
                        if v.is_zero() {
                            continue;
                        }
                        let got = snap
                            .get_storage_direct(a, s)
                            .map_err(|e| format!("{ctx}: sflt get_storage_direct failed: {e}"))?;
                        if got != Some(v.0) {
                            return Err(format!(
                                "{ctx}: StorageSlotFilter FALSE NEGATIVE on ({a:?}, {s:?}): got={got:?} want={v:?}"
                            ));
                        }
                    }
                }
                stats.sflt_checks += 1;
            }
            // Milestone 57: Periodically build/refresh live 1-hop `.lidx` (`LeafDirectory`) inside
            // VOPR so subsequent commits, checkpoints (retiring leaves!), rollbacks, compactions,
            // and MVCC readers continuously fuzz-test `.lidx` soundness against the oracle!
            if rng.gen_bool(1, 3) {
                let _ = db
                    .build_leaf_directory()
                    .map_err(|e| format!("{ctx}: build_leaf_directory failed: {e}"))?;
            }
        } else if action < 83 {
            // === ACTION 4: Live online compaction under a pinned MVCC snapshot ===
            let pinned_world = history.last().unwrap().clone();
            let pinned_snap = db
                .begin_read(At::Head)
                .map_err(|e| format!("{ctx}: begin_read(pinned) failed: {e}"))?;
            let _rep = db
                .compact_underfilled_pages(80, 16)
                .map_err(|e| format!("{ctx}: compact_underfilled_pages failed: {e}"))?;
            // Pinned snapshot must still see exact pre-compaction state!
            for &a in &universe_accounts[..12] {
                let exp = pinned_world.accounts.get(&a).map(|st| {
                    let mut c = *st;
                    c.storage_root = pinned_world
                        .storages
                        .get(&a)
                        .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                    c
                });
                let got = pinned_snap
                    .account(a)
                    .map_err(|e| format!("{ctx}: pinned snap read failed: {e}"))?;
                if got != exp {
                    return Err(format!("{ctx}: pinned snap corrupted across compaction!"));
                }
            }
            drop(pinned_snap);
            stats.compactions += 1;
        } else if action < 90 {
            // === ACTION 5: Storage / Node Offline Outage + Recovery ===
            store.set_offline(true);
            let target = history.last().unwrap().block.hash;
            let ckpt_res = db.checkpoint_through(target);
            // Bring storage back online!
            store.set_offline(false);
            stats.offline_outages += 1;

            match ckpt_res {
                Ok(_) => {
                    // Already checkpointed at target (no-op checkpoint required zero I/O).
                }
                Err(DbError::Io(_))
                | Err(DbError::Tree(_))
                | Err(DbError::Alloc(_))
                | Err(DbError::WriterTainted) => {
                    // Simulate rebooting after storage comes back online — verify zero data loss!
                    let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
                    let _ = db.shutdown();
                    store = crashed;
                    db = Database::open(store.clone(), build_vopr_db_cfg(vcfg, &mut rng, false))
                        .map_err(|e| format!("{ctx}: reopen after offline outage failed: {e}"))?;
                    let rec_hash = db.durable_head().block.hash;
                    let rec_world = durable_by_hash.get(&rec_hash).cloned().ok_or_else(|| {
                        format!("{ctx}: recovered unknown durable block {rec_hash:?} after offline outage")
                    })?;
                    history = vec![rec_world.clone()];
                    verify_durable_invariants_v2(
                        &db,
                        Some(&rec_world),
                        Some(&mut stats),
                        &format!("{ctx}/post_offline_reopen"),
                    )?;
                    assert_world_matches_db_v2(
                        &db,
                        &rec_world,
                        &universe_accounts,
                        &universe_slots,
                        &mut rng,
                        &mut stats,
                        &format!("{ctx}/post_offline_reopen"),
                    )?;
                    stats.power_loss_crashes += 1;
                }
                Err(e) => {
                    return Err(format!("{ctx}: unexpected error during offline outage: {e}"));
                }
            }
        } else if action < 95 {
            // === ACTION 6: Injected ENOSPC / EIO / ShortWrite mid-checkpoint + crash recovery ===
            let fault = match rng.gen_range(3) {
                0 => InjectedFault::NoSpace,
                1 => InjectedFault::IoError("nvme media error".into()),
                _ => InjectedFault::ShortWrite {
                    bytes: 1 + rng.gen_range(PAGE_SIZE - 1),
                },
            };
            if rng.gen_bool(1, 2) {
                store.push_write_fault(Some(fault));
            } else {
                store.push_sync_fault(Some(fault));
            }
            let target = history.last().unwrap().block.hash;
            let _ = db.checkpoint_through(target);
            store.clear_faults();
            stats.io_faults += 1;

            // Reboot from sudden power loss right after fault injection!
            let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
            let _ = db.shutdown();
            store = crashed;
            db = Database::open(store.clone(), build_vopr_db_cfg(vcfg, &mut rng, false))
                .map_err(|e| format!("{ctx}: reopen after I/O fault failed: {e}"))?;
            let rec_hash = db.durable_head().block.hash;
            let rec_world = durable_by_hash.get(&rec_hash).cloned().ok_or_else(|| {
                format!("{ctx}: recovered unknown durable block {rec_hash:?} after I/O fault")
            })?;
            history = vec![rec_world.clone()];
            verify_durable_invariants_v2(
                &db,
                Some(&rec_world),
                Some(&mut stats),
                &format!("{ctx}/post_io_fault_reopen"),
            )?;
            assert_world_matches_db_v2(
                &db,
                &rec_world,
                &universe_accounts,
                &universe_slots,
                &mut rng,
                &mut stats,
                &format!("{ctx}/post_io_fault_reopen"),
            )?;
            stats.power_loss_crashes += 1;
        } else {
            // === ACTION 7: Sudden live power cut (NVMe out-of-order sectors + torn root) ===
            if vcfg.async_checkpoint {
                // Let async CheckpointActor race briefly before pulling the plug!
                std::thread::sleep(Duration::from_millis(1));
            }
            let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
            let _ = db.shutdown();
            store = crashed;
            db = Database::open(store.clone(), build_vopr_db_cfg(vcfg, &mut rng, false))
                .map_err(|e| format!("{ctx}: reopen after sudden power cut failed: {e}"))?;
            let rec_hash = db.durable_head().block.hash;
            let rec_world = durable_by_hash.get(&rec_hash).cloned().ok_or_else(|| {
                format!("{ctx}: recovered unknown durable block {rec_hash:?} after power cut")
            })?;
            history = vec![rec_world.clone()];
            verify_durable_invariants_v2(
                &db,
                Some(&rec_world),
                Some(&mut stats),
                &format!("{ctx}/post_power_cut"),
            )?;
            assert_world_matches_db_v2(
                &db,
                &rec_world,
                &universe_accounts,
                &universe_slots,
                &mut rng,
                &mut stats,
                &format!("{ctx}/post_power_cut"),
            )?;
            stats.power_loss_crashes += 1;

            if vcfg.check_bitrot && rng.gen_bool(1, 2) {
                probe_silent_bitrot_v2(&store, &mut rng, &mut stats, &format!("{ctx}/bitrot"))?;
            }
        }
    }

    // TigerBeetle Liveness Recovery Phase: stop all fault injection, retry/drain any in-flight
    // async checkpoint work, require the sealed prefix to drop to 0, commit a fresh post-fault
    // liveness block and make it durable, then verify invariants, bit-rot detection, and clean shutdown.
    store.set_offline(false);
    store.clear_faults();
    let pre_liveness_target = history.last().unwrap().block.hash;
    db.checkpoint_through(pre_liveness_target)
        .map_err(|e| format!("SEED=0x{seed:016x}: liveness drain checkpoint failed: {e}"))?;
    db.wait_idle()
        .map_err(|e| format!("SEED=0x{seed:016x}: liveness wait_idle failed: {e}"))?;
    if db.pending_sealed_count() != 0 {
        return Err(format!(
            "SEED=0x{seed:016x}: liveness drain left {} pending sealed overlays",
            db.pending_sealed_count()
        ));
    }

    // Commit one deterministic liveness probe block after faults stop and require it to become
    // durable (proving the writer is not wedged after offline/ENOSPC/power-cut faults).
    {
        let parent_world = history.last().unwrap().clone();
        let next_num = parent_world.block.number + 1;
        salt_counter += 1;
        let next_hash = make_block_hash(seed ^ 0x11FE_0001, next_num, salt_counter);
        let probe_acct = universe_accounts[0];
        let probe_slot = universe_slots[0];
        let mut next_accounts = parent_world.accounts.clone();
        let mut next_storages = parent_world.storages.clone();
        let prev_nonce = next_accounts.get(&probe_acct).map_or(0, |s| s.nonce);
        let st = AccountState {
            nonce: prev_nonce + 1,
            balance: U256::from_u64(next_num.saturating_mul(17) + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let slot_val = U256::from_u64(next_num.saturating_mul(31) + 7);
        next_accounts.insert(probe_acct, st);
        next_storages
            .entry(probe_acct)
            .or_default()
            .insert(probe_slot, slot_val);
        let exp_root = oracle_state_root(&next_accounts, &next_storages);
        let update = FlatBlockUpdate {
            parent: parent_world.block,
            block_number: next_num,
            block_hash: next_hash,
            accounts: vec![(probe_acct, Some(st))],
            storage: vec![(probe_acct, vec![(probe_slot, Some(slot_val))])],
            wiped_storages: Vec::new(),
        };
        let receipt = db
            .commit_flat_v2(update)
            .map_err(|e| format!("SEED=0x{seed:016x}: liveness probe commit failed: {e}"))?;
        if receipt.visible.block.state_root != exp_root {
            return Err(format!(
                "SEED=0x{seed:016x}: liveness probe state_root mismatch: got {:?}, expected {:?}",
                receipt.visible.block.state_root, exp_root
            ));
        }
        let world = WorldState {
            block: receipt.visible.block,
            accounts: next_accounts,
            storages: next_storages,
        };
        history.push(world.clone());
        durable_by_hash.insert(world.block.hash, world);
        stats.commits += 1;
    }

    let final_target = history.last().unwrap().block.hash;
    let final_dur = db
        .checkpoint_through(final_target)
        .map_err(|e| format!("SEED=0x{seed:016x}: final checkpoint failed: {e}"))?;
    db.wait_idle()
        .map_err(|e| format!("SEED=0x{seed:016x}: final wait_idle failed: {e}"))?;
    if db.pending_sealed_count() != 0 {
        return Err(format!(
            "SEED=0x{seed:016x}: final liveness drain left {} pending sealed overlays",
            db.pending_sealed_count()
        ));
    }
    stats.checkpoints += 1;
    stats.final_block = final_dur.block.number;
    stats.final_generation = final_dur.generation;
    stats.final_state_root = final_dur.block.state_root;

    verify_durable_invariants_v2(
        &db,
        Some(history.last().unwrap()),
        Some(&mut stats),
        &format!("SEED=0x{seed:016x} final"),
    )?;
    assert_world_matches_db_v2(
        &db,
        history.last().unwrap(),
        &universe_accounts,
        &universe_slots,
        &mut rng,
        &mut stats,
        &format!("SEED=0x{seed:016x} final"),
    )?;
    if vcfg.check_bitrot {
        probe_silent_bitrot_v2(&store, &mut rng, &mut stats, &format!("SEED=0x{seed:016x} final_bitrot"))?;
    }
    db.shutdown()
        .map_err(|e| format!("SEED=0x{seed:016x}: clean shutdown failed: {e}"))?;
    Ok(stats)
}

/// Run one deterministic VOPR simulation seed against **Format v1** (`commit_block`,
/// rollbacks, wipes, offline outages, `ENOSPC`/sync faults, sudden power cuts, allocator audit).
pub fn run_vopr_seed_v1(seed: u64, vcfg: VoprConfig) -> Result<VoprStats, String> {
    let mut rng = SimRng::new(seed ^ 0xF1F1_0001);
    let mut stats = VoprStats {
        seed,
        ..Default::default()
    };
    let universe_accounts = sim_accounts(seed);
    let universe_slots = sim_slots(seed, 24);

    let genesis = WorldState::genesis();
    let mut store = Arc::new(FaultInjectingMemoryStore::new());

    let mut db = Database::create(
        store.clone(),
        build_vopr_db_cfg(vcfg, &mut rng, true),
        genesis.block,
        None,
    )
    .map_err(|e| format!("SEED=0x{seed:016x} [v1]: create failed: {e}"))?;

    let mut history: Vec<WorldState> = vec![genesis.clone()];
    let mut durable_by_hash: HashMap<H256, WorldState> = HashMap::new();
    durable_by_hash.insert(genesis.block.hash, genesis);
    let mut salt_counter: u64 = 1;

    for step in 0..vcfg.steps {
        let ctx = format!("SEED=0x{seed:016x} [v1] step={step}");
        let action = rng.gen_range(100);
        let dur_num = db.durable_head().block.number;
        let head_num = history.last().unwrap().block.number;
        let uncommitted = head_num.saturating_sub(dur_num) as usize;

        if action < 55 && uncommitted + 1 < vcfg.max_ring_depth {
            let parent = history.last().unwrap().clone();
            let mut next_accounts = parent.accounts.clone();
            let mut next_storages = parent.storages.clone();
            let next_num = parent.block.number + 1;
            salt_counter += 1;

            let mut state_updates = Vec::new();
            let mut storage_updates: BTreeMap<AccountHash, Vec<PathUpdate>> = BTreeMap::new();
            let mut wiped_storages = Vec::new();
            let mut touched_accts: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();

            for _ in 0..(1 + rng.gen_range(6)) {
                let a = universe_accounts[rng.gen_range(32)];
                if rng.gen_bool(1, 7) && next_accounts.contains_key(&a) {
                    next_accounts.remove(&a);
                    next_storages.remove(&a);
                    touched_accts.insert(a, None);
                    if !wiped_storages.contains(&a) {
                        wiped_storages.push(a);
                    }
                    storage_updates.remove(&a);
                } else {
                    let st = AccountState {
                        nonce: (step as u64) + 1,
                        balance: U256::from_u64((rng.next_u64() % 100_000) + 1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    next_accounts.insert(a, st);
                    touched_accts.insert(a, Some(st));
                    let s = universe_slots[rng.gen_range(universe_slots.len())];
                    let entry = next_storages.entry(a).or_default();
                    let val = if rng.gen_bool(1, 3) {
                        entry.remove(&s);
                        None
                    } else {
                        let v = U256::from_u64((rng.next_u64() % 100_000) + 1);
                        entry.insert(s, v);
                        Some(v)
                    };
                    if entry.is_empty() {
                        next_storages.remove(&a);
                    }
                    storage_updates
                        .entry(a)
                        .or_default()
                        .push(PathUpdate::FlatStorage { slot: s, value: val });
                }
            }
            for (a, st) in touched_accts {
                state_updates.push(PathUpdate::FlatAccount {
                    account: a,
                    state: st,
                });
            }
            let block = BlockId {
                number: next_num,
                hash: make_block_hash(seed ^ 0x1111, next_num, salt_counter),
                state_root: oracle_state_root(&next_accounts, &next_storages),
            };
            let diff = StateDiff {
                parent: parent.block,
                block,
                state_updates,
                storage_updates: storage_updates.into_iter().collect(),
                wiped_storages,
            };
            db.commit_block(diff)
                .map_err(|e| format!("{ctx}: commit_block failed: {e}"))?;
            let world = WorldState {
                block,
                accounts: next_accounts,
                storages: next_storages,
            };
            history.push(world.clone());
            durable_by_hash.insert(block.hash, world);
            stats.commits += 1;
        } else if action < 70 && uncommitted > 0 {
            let dur_hash = db.durable_head().block.hash;
            if let Some(dur_idx) = history.iter().position(|w| w.block.hash == dur_hash)
                && dur_idx + 1 < history.len()
            {
                let target_idx = dur_idx + rng.gen_range(history.len() - dur_idx - 1);
                let depth = history.len() - 1 - target_idx;
                match db.rollback(depth) {
                    Ok(_) => {
                        history.truncate(target_idx + 1);
                        stats.rollbacks += 1;
                    }
                    Err(DbError::Ring(_)) if vcfg.async_checkpoint => {}
                    Err(e) => return Err(format!("{ctx}: rollback({depth}) failed: {e}")),
                }
            }
        } else if action < 84 {
            let target = history.last().unwrap().block.hash;
            let dur = db
                .checkpoint_through(target)
                .map_err(|e| format!("{ctx}: checkpoint_through failed: {e}"))?;
            durable_by_hash.insert(dur.block.hash, history.last().unwrap().clone());
            stats.checkpoints += 1;
        } else if action < 92 {
            // Offline outage + crash recovery
            store.set_offline(true);
            let _ = db.checkpoint_through(history.last().unwrap().block.hash);
            store.set_offline(false);
            stats.offline_outages += 1;

            let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
            let _ = db.shutdown();
            store = crashed;
            db = Database::open(store.clone(), build_vopr_db_cfg(vcfg, &mut rng, true))
                .map_err(|e| format!("{ctx}: reopen after offline failed: {e}"))?;
            let rec_hash = db.durable_head().block.hash;
            let rec_world = durable_by_hash
                .get(&rec_hash)
                .cloned()
                .ok_or_else(|| format!("{ctx}: unknown durable block {rec_hash:?}"))?;
            history = vec![rec_world];
            stats.power_loss_crashes += 1;
        } else {
            // Sudden power cut + allocator audit + full state verification
            let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
            let _ = db.shutdown();
            store = crashed;
            db = Database::open(store.clone(), build_vopr_db_cfg(vcfg, &mut rng, true))
                .map_err(|e| format!("{ctx}: reopen after crash failed: {e}"))?;
            let rec_hash = db.durable_head().block.hash;
            let rec_world = durable_by_hash
                .get(&rec_hash)
                .cloned()
                .ok_or_else(|| format!("{ctx}: unknown durable block {rec_hash:?}"))?;
            let audit = db
                .audit_allocator()
                .map_err(|e| format!("{ctx}: audit_allocator failed: {e}"))?;
            if audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages
                != audit.next_id - 2
            {
                return Err(format!("{ctx}: v1 allocator page leak!"));
            }
            let snap = db
                .begin_read(At::Head)
                .map_err(|e| format!("{ctx}: begin_read failed: {e}"))?;
            for &a in &universe_accounts[..32] {
                if snap.account(a).map_err(|e| e.to_string())? != rec_world.accounts.get(&a).copied()
                {
                    return Err(format!("{ctx}: v1 account mismatch after power cut"));
                }
            }
            history = vec![rec_world];
            stats.power_loss_crashes += 1;
        }
    }

    let final_dur = db
        .checkpoint_through(history.last().unwrap().block.hash)
        .map_err(|e| format!("SEED=0x{seed:016x} [v1]: final checkpoint failed: {e}"))?;
    let audit = db
        .audit_allocator()
        .map_err(|e| format!("SEED=0x{seed:016x} [v1]: final audit failed: {e}"))?;
    if audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages
        != audit.next_id - 2
    {
        return Err(format!("SEED=0x{seed:016x} [v1]: final allocator leak!"));
    }
    stats.final_block = final_dur.block.number;
    stats.final_generation = final_dur.generation;
    stats.final_state_root = final_dur.block.state_root;
    db.shutdown()
        .map_err(|e| format!("SEED=0x{seed:016x} [v1]: shutdown failed: {e}"))?;
    Ok(stats)
}
