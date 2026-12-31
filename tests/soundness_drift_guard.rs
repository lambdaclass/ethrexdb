#![forbid(unsafe_code)]

//! **Un-Bypassable Model–Implementation Drift Guard** (`tests/soundness_drift_guard.rs`).
//!
//! Guarantees with **ZERO hot-path runtime overhead** that whenever ANYONE modifies a critical
//! on-disk format, superblock layout, commit/checkpoint protocol, allocator quarantine rule,
//! cache seqlock/invalidation protocol, or sidecar identity binding in `ethrexdb`, CI
//! automatically detects the drift and forces updating the formal TLA+ specifications and/or
//! soundness tests:
//!
//! 1. **Compile-Time Exhaustive Protocol Surface Lock (NO `_ =>` wildcards!):**
//!    - Exhaustive `match` over `PageKind`, `KeyTag`, `StorageAnchorLoc`, `NodeKind`,
//!      `PageLifetime`, `RetireUpdate`, and `At`.
//!    - Exhaustive field destructuring of `RootPage`, `PageRef`, `FreeExtent`, `LeafDirIdentity`,
//!      `CompactLeafEntry`, `MultiOwnerSpan`, `FlatAccountRow`, `FlatStorageRow`, `AccountState`,
//!      `AuditReport`, `HotBucketEntry`, `HotStateBucketEntry`, and `V2SessionTelemetry`.
//!    - Exact lock on `FORMAT_MAJOR_*`, `MAX_FORMAT_MAJOR`, `SUPPORTED_FORMAT_MAJORS`, core
//!      constants (`PAGE_SIZE`, `MAX_ROOT_SLOTS`, `FIRST_ORDINARY_PAGE_ID`,
//!      `MIN_EPOCH_QUARANTINE_DISTANCE`, `MAX_RETIRED_LEAVES`, etc.), and compile-time
//!      `soundness_layout_fingerprint()` locks on encapsulated private-field structs.
//! 2. **Bidirectional TLA+ Spec <-> Code <-> Rust BFS <-> Refinement Trace Registry Lock:**
//!    - Dynamically scans every `specs/*.tla` and `specs/*.cfg` and asserts exact 1-to-1 parity
//!      across `.tla`, `.cfg`, `tests/tla_model_check.rs`, `tests/tla_refinement_trace.rs`, and
//!      `specs/README.md` — including EVERY `INVARIANT`, EVERY `PROPERTY`, and EVERY `Next` action!
//! 3. **Protocol-Anchor Ordering Contract Tests (Comment-Stripped, Function-Scoped):**
//!    - Verifies the exact critical-section ordering of the 6 highest-risk durability/MVCC/cache
//!      protocols directly inside the named production functions without line-number fragility.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use ethrexdb::alloc::EpochAllocator;
use ethrexdb::codec::{FlatAccountRow, FlatStorageRow};
use ethrexdb::hot_subtree_cache::{MAX_AUTH_BUCKET_SLOTS, MIN_AUTH_BUCKET_SLOTS};
use ethrexdb::page::{
    BRANCH_V3_SLOT_BYTES, DIR_SLOT_BYTES, EXTENT_BYTES, FANOUT_CHILDREN, FORMAT_MINOR,
    MAX_EXTENTS_PER_PAGE, ORDINARY_HEADER_LEN, PAGE_MAGIC, PAGE_REF_48_BYTES, PAGE_SHIFT,
    ROOT_MAGIC,
};
use ethrexdb::storage_filter::{RIBBON_SHARDS_256, RIBBON_SHARDS_4096, RIBBON_SHARDS_16384};
use ethrexdb::{
    AccountHash, AccountState, At, AuditReport, BlockId, CodeSlab, CompactLeafEntry, CompactPath,
    Config, DATA_V5_SLOT_BYTES, Database, DbKey, DeltaLeafOverlay, DeltaLeafSpan, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FIRST_ORDINARY_PAGE_ID, FORMAT_MAJOR, FORMAT_MAJOR_V2, FORMAT_MAJOR_V3,
    FORMAT_MAJOR_V4, FORMAT_MAJOR_V5, FORMAT_MAJOR_V6, FaultInjectingMemoryStore, FlatBlockUpdate,
    FreeExtent, H256, HotBucketEntry, HotStateBucketCache, HotStateBucketEntry,
    HotStorageBucketCache, KeyTag, LIDX_MAGIC_V1, LIDX_VERSION_V1, LeafDirIdentity,
    MAX_DELTA_LEAF_SPANS, MAX_FORMAT_MAJOR, MAX_RETIRED_LEAVES, MAX_ROOT_SLOTS,
    MIN_EPOCH_QUARANTINE_DISTANCE, MultiOwnerSpan, NodeKind, PAGE_SIZE, PageKind, PageLifetime,
    PageRef, ROOT_HEADER_LEN, ROOT_HEADER_LEN_V4, RetireUpdate, RetiredLeafSet, RootPage,
    SUPPORTED_FORMAT_MAJORS, SlotHash, StorageAnchorLoc, StorageSlotFilter, U256,
    V2SessionTelemetry, keccak256,
};
use tempfile::tempdir;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

const fn fnv1a_64(vals: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < vals.len() {
        h ^= vals[i];
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

// ============================================================================
// PILLAR 1: COMPILE-TIME EXHAUSTIVE PROTOCOL SURFACE LOCK (ZERO `_ =>`!)
// ============================================================================

/// Exhaustive lock on `PageKind`: adding/renaming ANY on-disk page kind is a compile error
/// until its TLA+ model, allocator audit, scrubbers, and VOPR coverage are updated!
fn page_kind_soundness_coverage(kind: PageKind) -> (&'static str, u8) {
    match kind {
        PageKind::Root => ("DoubleRootAndEpochAlloc.tla + FormatV4DualTreeCommit.tla", 0),
        PageKind::Data => ("DoubleRootAndEpochAlloc.tla + CompactionAndTailTruncate.tla", 1),
        PageKind::Branch => ("DoubleRootAndEpochAlloc.tla + CompactionAndTailTruncate.tla", 2),
        PageKind::FreeList => ("DoubleRootAndEpochAlloc.tla + FormatV4DualTreeCommit.tla", 3),
        PageKind::FanOut => ("FormatV4DualTreeCommit.tla + LeafDirAndHotBucketCoherence.tla", 4),
        PageKind::BranchV3 => ("FormatV4DualTreeCommit.tla + LeafDirAndHotBucketCoherence.tla", 5),
        PageKind::DataV5 => ("LeafDirAndHotBucketCoherence.tla + Format v5/v6 VOPR", 6),
    }
}

/// Exhaustive lock on `KeyTag`: adding/renaming ANY physical B+ tree key tag is a compile error
/// until Format v1–v6 encoding, merkle reconciliation, `.sflt`, and `.lidx` coverage are updated!
fn key_tag_soundness_coverage(tag: KeyTag) -> (&'static str, u8) {
    match tag {
        KeyTag::StateNode => ("Format v1 MPT state node (VOPR + Differential Matrix)", 0),
        KeyTag::FlatAccount => ("StorageFilterAndWipeCoherence.tla + LeafDirAndHotBucketCoherence.tla", 1),
        KeyTag::StorageNode => ("Format v1 MPT storage node (VOPR + Differential Matrix)", 2),
        KeyTag::FlatStorage => ("StorageFilterAndWipeCoherence.tla + LeafDirAndHotBucketCoherence.tla", 3),
        KeyTag::StateMerkleAnchor => ("FormatV4DualTreeCommit.tla + LeafDirAndHotBucketCoherence.tla", 4),
        KeyTag::StorageMerkleAnchor => ("FormatV4DualTreeCommit.tla + LeafDirAndHotBucketCoherence.tla", 5),
    }
}

/// Exhaustive lock on `StorageAnchorLoc` (Format v6 2-bit `SlimAccount.flags` placement hint).
fn storage_anchor_loc_coverage(loc: StorageAnchorLoc) -> u8 {
    match loc {
        StorageAnchorLoc::Unknown => 0,
        StorageAnchorLoc::Inline => 1,
        StorageAnchorLoc::CoLocated => 2,
        StorageAnchorLoc::MerkleTree => 3,
    }
}

/// Exhaustive lock on `NodeKind` (Format v1 MPT node discriminator).
fn node_kind_coverage(kind: NodeKind) -> u8 {
    match kind {
        NodeKind::EmptyRoot => 0,
        NodeKind::Branch => 1,
        NodeKind::Extension => 2,
        NodeKind::Leaf => 3,
    }
}

/// Exhaustive lock on `PageLifetime` (PVLDB '26 hot/cold physical LBA allocator hint).
fn page_lifetime_coverage(lt: PageLifetime) -> &'static str {
    match lt {
        PageLifetime::Hot => "hot_zone [2, hot_zone_end)",
        PageLifetime::Cold => "cold_zone [hot_zone_end, next_id)",
    }
}

/// Exhaustive lock on `RetireUpdate` (`.lidx` MVCC `RetiredLeafSet` advancement outcome).
fn retire_update_coverage(upd: &RetireUpdate) -> &'static str {
    match upd {
        RetireUpdate::Unchanged => "LeafDirAndHotBucketCoherence.tla: CkptPublishDisk (unchanged)",
        RetireUpdate::Updated(_) => "LeafDirAndHotBucketCoherence.tla: CkptPublishDisk (retired+)",
        RetireUpdate::CapExceeded => "LeafDirAndHotBucketCoherence.tla: MAX_RETIRED_LEAVES auto-detach",
    }
}

/// Exhaustive lock on `At` (MVCC snapshot selector).
fn at_selector_coverage(at: &At) -> &'static str {
    match at {
        At::Head => "latest visible ring head",
        At::BlockHash(_) => "historical/buffered block hash",
        At::StateRoot(_) => "historical/buffered state root",
    }
}

#[test]
fn compile_time_exhaustive_enum_surface_lock() {
    // 1. PageKind: verify exact discriminant bijection across all 256 byte values!
    let mut valid_page_kinds = 0usize;
    for byte in 0..=u8::MAX {
        if let Ok(kind) = PageKind::try_from(byte) {
            let (spec, expected_disc) = page_kind_soundness_coverage(kind);
            assert!(!spec.is_empty());
            assert_eq!(kind as u8, expected_disc);
            assert_eq!(byte, expected_disc);
            valid_page_kinds += 1;
        }
    }
    assert_eq!(
        valid_page_kinds, 7,
        "DRIFT DETECTED: PageKind variant count changed from 7! Update TLA+ specs, alloc audit, and page_kind_soundness_coverage."
    );

    // 2. KeyTag: verify exact discriminant bijection across all 256 byte values!
    let mut valid_key_tags = 0usize;
    for byte in 0..=u8::MAX {
        if let Ok(tag) = KeyTag::try_from(byte) {
            let (spec, expected_disc) = key_tag_soundness_coverage(tag);
            assert!(!spec.is_empty());
            assert_eq!(tag as u8, expected_disc);
            assert_eq!(byte, expected_disc);
            valid_key_tags += 1;
        }
    }
    assert_eq!(
        valid_key_tags, 6,
        "DRIFT DETECTED: KeyTag variant count changed from 6! Update Format v1-v6 codecs, TLA+ models, and key_tag_soundness_coverage."
    );

    // 3. StorageAnchorLoc: verify exact 2-bit flag round-trip across 0..=3!
    for bits in 0..4u8 {
        let loc = StorageAnchorLoc::from_flags(bits << 2);
        assert_eq!(storage_anchor_loc_coverage(loc), bits);
        assert_eq!(loc.to_flag_bits(), bits << 2);
    }

    // 4. NodeKind: verify exact discriminant bijection across all 256 byte values (both decode & `as u8` encode)!
    let mut valid_node_kinds = 0usize;
    for byte in 0..=u8::MAX {
        if let Ok(kind) = NodeKind::try_from(byte) {
            assert_eq!(node_kind_coverage(kind), byte);
            assert_eq!(kind as u8, byte);
            valid_node_kinds += 1;
        }
    }
    assert_eq!(valid_node_kinds, 4);

    // 5. PageLifetime, RetireUpdate, At exhaustive coverage:
    assert_ne!(
        page_lifetime_coverage(PageLifetime::Hot),
        page_lifetime_coverage(PageLifetime::Cold)
    );
    assert!(!retire_update_coverage(&RetireUpdate::Unchanged).is_empty());
    assert!(!retire_update_coverage(&RetireUpdate::Updated(Arc::new(RetiredLeafSet::empty()))).is_empty());
    assert!(!retire_update_coverage(&RetireUpdate::CapExceeded).is_empty());
    assert!(!at_selector_coverage(&At::Head).is_empty());
    assert!(!at_selector_coverage(&At::BlockHash(H256::ZERO)).is_empty());
    assert!(!at_selector_coverage(&At::StateRoot(EMPTY_TRIE_HASH)).is_empty());
}

#[test]
fn compile_time_exhaustive_struct_field_surface_lock() {
    // 1. RootPage superblock: adding/renaming ANY field causes a compile error!
    let root = RootPage {
        generation: 0,
        db_uuid: [0u8; 16],
        genesis_hash: H256::ZERO,
        block_number: 0,
        block_hash: H256::ZERO,
        state_root: EMPTY_TRIE_HASH,
        physical_root: PageRef::new(2, 0),
        free_list_head: PageRef::NULL,
        next_id: 3,
        merkle_root: PageRef::NULL,
    };
    let RootPage {
        generation,
        db_uuid,
        genesis_hash,
        block_number,
        block_hash,
        state_root,
        physical_root,
        free_list_head,
        next_id,
        merkle_root,
    } = root;
    let PageRef {
        id: phys_id,
        birth_generation: phys_gen,
    } = physical_root;
    assert_eq!(
        (
            generation,
            db_uuid.len(),
            genesis_hash,
            block_number,
            block_hash,
            state_root,
            phys_id,
            phys_gen,
            free_list_head,
            next_id,
            merkle_root,
        ),
        (
            0,
            16,
            H256::ZERO,
            0,
            H256::ZERO,
            EMPTY_TRIE_HASH,
            2,
            0,
            PageRef::NULL,
            3,
            PageRef::NULL,
        )
    );

    // 2. FreeExtent: adding/renaming ANY field causes a compile error!
    let ext = FreeExtent {
        first_id: 2,
        page_count: 1,
        death_generation: 0,
    };
    let FreeExtent {
        first_id,
        page_count,
        death_generation,
    } = ext;
    assert_eq!((first_id, page_count, death_generation), (2, 1, 0));

    // 3. LeafDirIdentity + CompactLeafEntry + MultiOwnerSpan:
    let lidx_id = LeafDirIdentity::from_root_page(&root);
    let LeafDirIdentity {
        db_uuid: lid_uuid,
        state_root: lid_sr,
        block_hash: lid_bh,
        snapshot_gen: lid_gen,
        physical_root: lid_pr,
        next_id: lid_nid,
    } = lidx_id;
    assert_eq!(
        (lid_uuid, lid_sr, lid_bh, lid_gen, lid_pr, lid_nid),
        (
            root.db_uuid,
            root.state_root,
            root.block_hash,
            root.generation,
            root.physical_root,
            root.next_id,
        )
    );
    let cle = CompactLeafEntry {
        key_mid32: 1,
        page_id: 2,
    };
    let CompactLeafEntry { key_mid32, page_id } = cle;
    assert_eq!((key_mid32, page_id), (1, 2));
    let mos = MultiOwnerSpan {
        acct: [0u8; 32],
        start: 0,
        len: 0,
    };
    let MultiOwnerSpan { acct, start, len } = mos;
    assert_eq!((acct.len(), start, len), (32, 0, 0));
    let dls = DeltaLeafSpan {
        first_key: DbKey::flat_account(AccountHash(H256::ZERO)),
        last_key: DbKey::flat_account(AccountHash(H256::ZERO)),
        page_ref: PageRef::new(2, 1),
    };
    let DeltaLeafSpan {
        first_key,
        last_key,
        page_ref: dls_ref,
    } = dls;
    assert_eq!((first_key, last_key, dls_ref), (DbKey::flat_account(AccountHash(H256::ZERO)), DbKey::flat_account(AccountHash(H256::ZERO)), PageRef::new(2, 1)));

    // 4. FlatAccountRow, FlatStorageRow, AccountState, AuditReport:
    let acct_state = AccountState::default();
    let AccountState {
        nonce,
        balance,
        storage_root,
        code_hash,
    } = acct_state;
    assert_eq!(
        (nonce, balance, storage_root, code_hash),
        (0, U256::ZERO, EMPTY_TRIE_HASH, EMPTY_KECCAK_HASH)
    );
    let far = FlatAccountRow {
        storage_generation: 1,
        account: acct_state,
    };
    let FlatAccountRow {
        storage_generation: far_gen,
        account: far_acct,
    } = far;
    assert_eq!((far_gen, far_acct), (1, acct_state));
    let fsr = FlatStorageRow {
        storage_generation: 1,
        value: U256::from_u64(1),
    };
    let FlatStorageRow {
        storage_generation: fsr_gen,
        value: fsr_val,
    } = fsr;
    assert_eq!((fsr_gen, fsr_val), (1, U256::from_u64(1)));
    let audit = AuditReport {
        next_id: 3,
        live_tree_pages: 1,
        free_list_meta_pages: 0,
        free_or_quarantined_pages: 0,
        tree_height: 0,
        total_entries: 0,
    };
    let AuditReport {
        next_id: a_nid,
        live_tree_pages,
        free_list_meta_pages,
        free_or_quarantined_pages,
        tree_height,
        total_entries,
    } = audit;
    assert_eq!(
        live_tree_pages + free_list_meta_pages + free_or_quarantined_pages,
        a_nid - 2
    );
    assert_eq!((tree_height, total_entries), (0, 0));

    // 5. HotBucketEntry & HotStateBucketEntry:
    let hbe = HotBucketEntry {
        slots: Arc::from(Vec::new()),
        auth: None,
    };
    let HotBucketEntry { slots, auth } = hbe;
    assert!(slots.is_empty() && auth.is_none());
    let hsbe = HotStateBucketEntry {
        accounts: Arc::from(Vec::new()),
        auth: None,
    };
    let HotStateBucketEntry {
        accounts,
        auth: state_auth,
    } = hsbe;
    assert!(accounts.is_empty() && state_auth.is_none());

    // 6. V2SessionTelemetry exhaustive destructuring:
    let tel = V2SessionTelemetry::default();
    let V2SessionTelemetry {
        b_ready,
        b_total,
        b_partial_hits,
        stor_ready,
        stor_total,
        stor_nibble_hits,
        stor_d2_hits,
        stor_d3_splits,
        spec_dropped,
        spec_promoted,
        spec_superseded,
        cvar_us,
        parent_us,
        v4_wave_us,
        v4_prep_us,
        v4_wave_keys,
        coloc_us,
        coloc_keys,
        stor_merkle_us,
        stor_pref_us,
        state_merkle_us,
        publish_us,
        warm_pref_skip,
        hot_hits,
        hot_fast_hits,
        hot_misses,
        hot_used_bytes,
    } = tel;
    assert_eq!(
        b_ready
            + b_total
            + b_partial_hits
            + stor_ready
            + stor_total
            + stor_nibble_hits
            + stor_d2_hits
            + stor_d3_splits
            + v4_wave_keys
            + coloc_keys
            + hot_used_bytes,
        0
    );
    assert_eq!(
        spec_dropped
            + spec_promoted
            + spec_superseded
            + cvar_us
            + parent_us
            + v4_wave_us
            + v4_prep_us
            + coloc_us
            + stor_merkle_us
            + stor_pref_us
            + state_merkle_us
            + publish_us
            + hot_hits
            + hot_fast_hits
            + hot_misses,
        0
    );
    assert!(!warm_pref_skip);
}

#[test]
fn compile_time_format_versions_constants_and_private_fingerprints_lock() {
    // Supported format versions & superblock boundaries:
    assert_eq!(FORMAT_MAJOR, 1);
    assert_eq!(FORMAT_MAJOR_V2, 2);
    assert_eq!(FORMAT_MAJOR_V3, 3);
    assert_eq!(FORMAT_MAJOR_V4, 4);
    assert_eq!(FORMAT_MAJOR_V5, 5);
    assert_eq!(FORMAT_MAJOR_V6, 6);
    assert_eq!(MAX_FORMAT_MAJOR, 6);
    assert_eq!(FORMAT_MINOR, 0);
    assert_eq!(
        SUPPORTED_FORMAT_MAJORS,
        &[1, 2, 3, 4, 5, 6],
        "DRIFT DETECTED: SUPPORTED_FORMAT_MAJORS changed! Update TLA+ specs, VOPR --format all, and Format crash tests."
    );

    // Verify RootPage::encode_with_major / decode_with_major strictly matches SUPPORTED_FORMAT_MAJORS!
    for major in 0..=16u16 {
        let is_dual = major >= FORMAT_MAJOR_V4;
        let root = RootPage {
            generation: 0,
            db_uuid: [0xAB; 16],
            genesis_hash: keccak256(b"drift-guard-genesis"),
            block_number: 0,
            block_hash: keccak256(b"drift-guard-genesis"),
            state_root: EMPTY_TRIE_HASH,
            physical_root: PageRef::new(2, 0),
            free_list_head: PageRef::NULL,
            next_id: if is_dual { 4 } else { 3 },
            merkle_root: if is_dual {
                PageRef::new(3, 0)
            } else {
                PageRef::NULL
            },
        };
        let encoded = root.encode_with_major(major);
        if SUPPORTED_FORMAT_MAJORS.contains(&major) {
            let page = encoded.unwrap_or_else(|e| panic!("supported major {major} failed: {e}"));
            let (decoded, dec_major) = RootPage::decode_with_major(&page, 0).unwrap();
            assert_eq!(dec_major, major);
            assert_eq!(decoded, root);
        } else {
            assert!(
                encoded.is_err(),
                "DRIFT DETECTED: unsupported format major {major} was accepted by RootPage::encode_with_major!"
            );
        }
    }

    // Core on-disk / allocator / cache / sidecar protocol constants:
    assert_eq!(PAGE_SIZE, 4096);
    assert_eq!(PAGE_SHIFT, 12);
    assert_eq!(MAX_ROOT_SLOTS, 2);
    assert_eq!(FIRST_ORDINARY_PAGE_ID, 2);
    assert_eq!(MIN_EPOCH_QUARANTINE_DISTANCE, 1);
    assert_eq!(ROOT_MAGIC, b"ETHRXDB\0");
    assert_eq!(PAGE_MAGIC, b"EDP1");
    assert_eq!(ROOT_HEADER_LEN, 192);
    assert_eq!(ROOT_HEADER_LEN_V4, 208);
    assert_eq!(ORDINARY_HEADER_LEN, 64);
    assert_eq!(DIR_SLOT_BYTES, 6);
    assert_eq!(BRANCH_V3_SLOT_BYTES, 4);
    assert_eq!(DATA_V5_SLOT_BYTES, 4);
    assert_eq!(PAGE_REF_48_BYTES, 12);
    assert_eq!(FANOUT_CHILDREN, 256);
    assert_eq!(EXTENT_BYTES, 24);
    assert_eq!(MAX_EXTENTS_PER_PAGE, 168);
    assert_eq!(LIDX_MAGIC_V1, b"EDBLIDX1");
    assert_eq!(LIDX_VERSION_V1, 1);
    assert_eq!(MAX_RETIRED_LEAVES, 2_000_000);
    assert_eq!(MAX_DELTA_LEAF_SPANS, 250_000);
    assert_eq!(MIN_AUTH_BUCKET_SLOTS, 4);
    assert_eq!(MAX_AUTH_BUCKET_SLOTS, 64);
    assert_eq!(RIBBON_SHARDS_256, 256);
    assert_eq!(RIBBON_SHARDS_4096, 4096);
    assert_eq!(RIBBON_SHARDS_16384, 16384);

    // Deterministic compile-time protocol fingerprints on encapsulated private-field structs:
    assert_eq!(
        EpochAllocator::soundness_layout_fingerprint(),
        fnv1a_64(&[2, 1, 168, 4096]),
        "DRIFT DETECTED: EpochAllocator protocol constants changed! Update DoubleRootAndEpochAlloc.tla & tests/alloc_soundness.rs."
    );
    assert_eq!(
        RetiredLeafSet::soundness_layout_fingerprint(),
        fnv1a_64(&[1, 160, 32, 4, 65_537, 1, 2_000_000, 128, 13, (1u64 << 13) - 1]),
        "DRIFT DETECTED: .lidx / RetiredLeafSet protocol constants changed! Update LeafDirAndHotBucketCoherence.tla & tests/leaf_dir.rs."
    );
    assert_eq!(
        HotStorageBucketCache::soundness_layout_fingerprint(),
        fnv1a_64(&[64, 4, 64, 65, 1u64 << 63, u64::MAX]),
        "DRIFT DETECTED: HotStorageBucketCache seqlock/layout constants changed! Update LeafDirAndHotBucketCoherence.tla."
    );
    assert_eq!(
        HotStateBucketCache::soundness_layout_fingerprint(),
        fnv1a_64(&[
            64,
            4,
            64,
            std::mem::size_of::<(CompactPath, AccountState)>() as u64,
            1u64 << 63,
            u64::MAX,
        ]),
        "DRIFT DETECTED: HotStateBucketCache seqlock/layout constants changed! Update LeafDirAndHotBucketCoherence.tla."
    );
    assert_eq!(
        StorageSlotFilter::soundness_layout_fingerprint(),
        fnv1a_64(&[80, 96, 8, 256, 4096, 16384]),
        "DRIFT DETECTED: StorageSlotFilter (.sflt) header/Ribbon constants changed! Update StorageFilterAndWipeCoherence.tla & verify backwards compatibility."
    );
    assert_eq!(
        CodeSlab::soundness_layout_fingerprint(),
        fnv1a_64(&[1, 3, 64, 40, 32, 44, 48, 16 * 1024 * 1024, 16]),
        "DRIFT DETECTED: CodeSlab (.code/.cidx) format constants changed! Update CodeSlabCrashRecovery.tla."
    );
    assert_eq!(
        DeltaLeafOverlay::soundness_layout_fingerprint(),
        fnv1a_64(&[256, 250_000, std::mem::size_of::<DeltaLeafSpan>() as u64]),
        "DRIFT DETECTED: M58 DeltaLeafOverlay layout/cap changed! Update LeafDirAndHotBucketCoherence.tla & tests/leaf_dir.rs."
    );
}

// ============================================================================
// PILLAR 2: BIDIRECTIONAL TLA+ SPEC <-> CODE <-> RUST BFS <-> REFINEMENT LOCK
// ============================================================================

struct SpecRegistryEntry {
    module: &'static str,
    bfs_test_fn: &'static str,
    refinement_test_fn: &'static str,
    invariants: &'static [&'static str],
    properties: &'static [&'static str],
    next_actions: &'static [&'static str],
}

const TLA_SPEC_REGISTRY: &[SpecRegistryEntry] = &[
    SpecRegistryEntry {
        module: "AsyncCheckpointAndReorg",
        bfs_test_fn: "fn tla_exhaustive_bfs_async_checkpoint_and_reorg()",
        refinement_test_fn: "fn refinement_trace_async_checkpoint_and_reorg_matches_tla_spec()",
        invariants: &[
            "RollbackFloorSafety",
            "InFlightBoundedByFloor",
            "CleanShutdownNoStrandedWork",
        ],
        properties: &[],
        next_actions: &[
            "CommitBlock",
            "Rollback",
            "ExplicitSeal",
            "ActorStartFlush",
            "ActorCompleteFlush",
            "ActorTransientFailure",
            "ToggleOffline",
            "RequestShutdown",
            "ActorStop",
        ],
    },
    SpecRegistryEntry {
        module: "BlockJournalCrashAndReorg",
        bfs_test_fn: "fn tla_exhaustive_bfs_block_journal_crash_and_reorg()",
        refinement_test_fn: "fn refinement_trace_block_journal_crash_and_reorg_matches_tla_spec()",
        invariants: &[
            "PreconfirmedBlocksNeverLost",
            "DurableJournalOverlapExact",
            "VisibleStateMatchesAckChain",
            "PruneNeverDropsUncheckpointedBlocks",
            "MidFileBitRotFailsClosed",
            "RingNeverOverwritesLiveEntries",
        ],
        properties: &[],
        next_actions: &[
            "BeginCommitL2",
            "FinishCommitL2",
            "AbortCommitL2CleanWriteFault",
            "AbortCommitL2SyncFault",
            "BeginRollbackL2",
            "FinishRollbackL2",
            "AbortRollbackL2SyncFault",
            "AsyncCheckpoint",
            "StagePruneSuperblock",
            "SyncPruneSuperblock",
            "FailPruneSuperblockSync",
            "GrowRing",
            "FailGrowPostRenameDirSync",
            "InjectMidFileBitRot",
            "PowerCut",
            "Attach",
            "ReplayOne",
            "RollbackUnreplayed",
            "OperatorRestore",
        ],
    },
    SpecRegistryEntry {
        module: "CodeSlabCrashRecovery",
        bfs_test_fn: "fn tla_exhaustive_bfs_code_slab_crash_recovery()",
        refinement_test_fn: "fn refinement_trace_code_slab_crash_recovery_matches_tla_spec()",
        invariants: &[
            "SyncedCodesNeverLost",
            "CidxBindingSoundness",
            "RecoveryPrefixLinearizable",
            "CleanSkipOnlyWhenSyncedAndClean",
            "TaintedNeverPublishesCidx",
            "LostPagesStayClosed",
            "RefusalIsExplained",
        ],
        properties: &["OpenNeverBelowWatermark"],
        next_actions: &[
            "AppendCode",
            "FailedAppendRollback",
            "FailedAppendTaint",
            "SyncAndSaveClean",
            "SyncData",
            "SyncDataFails",
            "WriteAndSyncTmpCidx",
            "AtomicRenameCidx",
            "IndexSaveFails",
            "DamageCidx",
            "PowerCut",
            "ProcessRestart",
            "ProcessRestartAfterTaint",
            "Recover",
            "RecoverSyncFails",
            "RefuseOpen",
            "AcknowledgeRecovery",
        ],
    },
    SpecRegistryEntry {
        module: "CompactionAndTailTruncate",
        bfs_test_fn: "fn tla_exhaustive_bfs_compaction_and_tail_truncate()",
        refinement_test_fn: "fn refinement_trace_compaction_and_tail_truncate()",
        invariants: &[
            "TruncateNeverClipsValidRoot",
            "TruncateNeverClipsLiveReader",
            "CompactionPreservesCardinality",
        ],
        properties: &[],
        next_actions: &[
            "ReaderBegin",
            "ReaderEnd",
            "CompactRelocate",
            "AdvanceCleanRoot",
            "TruncateTail",
            "PowerCut",
            "Recover",
        ],
    },
    SpecRegistryEntry {
        module: "DoubleRootAndEpochAlloc",
        bfs_test_fn: "fn tla_exhaustive_bfs_double_root_and_epoch_allocator()",
        refinement_test_fn: "fn refinement_trace_double_root_and_epoch_alloc()",
        invariants: &[
            "AtLeastOneValidRoot",
            "CrashRecoverability",
            "ReaderPinSafety",
            "NoPrematurePageReuse",
            "ZeroPageLeaks",
        ],
        properties: &[],
        next_actions: &[
            "ReaderBegin",
            "ReaderEnd",
            "PromoteQuarantine",
            "StartCheckpointWriteOrdinary",
            "SyncBarrier1",
            "WriteAlternateRoot",
            "SyncBarrier2",
            "PowerCut",
            "Recover",
        ],
    },
    SpecRegistryEntry {
        module: "FormatV4DualTreeCommit",
        bfs_test_fn: "fn tla_exhaustive_bfs_format_v4_dual_tree_commit()",
        refinement_test_fn: "fn refinement_trace_format_v4_dual_tree_commit()",
        invariants: &[
            "AtLeastOneValidRoot",
            "DualTreeDisjointness",
            "DualTreeCrashRecoverable",
            "ReaderPinSafety",
            "DualTreeZeroLeaks",
        ],
        properties: &[],
        next_actions: &[
            "AcquireReader",
            "ReleaseReader",
            "BeginDualTreeCommit",
            "Barrier1Sync",
            "WriteAltRoot",
            "Barrier2Sync",
            "Crash",
            "Reboot",
        ],
    },
    SpecRegistryEntry {
        module: "LeafDirAndHotBucketCoherence",
        bfs_test_fn: "fn tla_exhaustive_bfs_leaf_dir_and_hot_bucket_coherence()",
        refinement_test_fn: "fn refinement_trace_leaf_dir_and_hot_bucket_coherence_matches_tla_spec()",
        invariants: &[
            "LiveLeafInteriorTheorem",
            "NoStaleHotBucketCacheAuth",
            "LidxIdentityBindingSoundness",
            "CompactionDetachesLidxSafely",
        ],
        properties: &["AlwaysEventuallyQuiescent"],
        next_actions: &[
            "ReaderBegin",
            "ReaderEnd",
            "OverlayWrite",
            "OverlayWipeAndRecreate",
            "RollbackOverlay",
            "CachePopulate",
            "RebuildAndAttachLidx",
            "SaveLidxSidecar",
            "CkptBegin",
            "CkptAdvanceCache",
            "CkptPublishDisk",
            "CompactAndTruncate",
            "PowerCut",
            "Recover",
        ],
    },
    SpecRegistryEntry {
        module: "StorageFilterAndWipeCoherence",
        bfs_test_fn: "fn tla_exhaustive_bfs_storage_filter_and_wipe_coherence()",
        refinement_test_fn: "fn refinement_trace_storage_filter_and_wipe_coherence_matches_tla_spec()",
        invariants: &[
            "ZeroFalseNegatives",
            "WipeGenerationMonotonicity",
            "RowCacheSeqlockSoundness",
        ],
        properties: &[],
        next_actions: &[
            "CommitWrite",
            "CommitWipeAndRecreate",
            "RollbackOverlay",
            "CachePopulate",
            "CkptStep1UpdateFilter",
            "CkptStep2BeginSeqlock",
            "CkptStep3Publish",
        ],
    },
];

/// Strip TLA+ nested `(* ... *)` block comments and `\* ...` line comments.
fn strip_tla_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && bytes[i] == b'\\' && bytes[i + 1] == b'*' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            if i < n {
                out.push('\n');
                i += 1;
            }
            continue;
        }
        if i + 1 < n && bytes[i] == b'(' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if i + 1 < n && bytes[i] == b'(' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b')' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn parse_cfg_clauses(cfg_text: &str) -> (BTreeSet<String>, BTreeSet<String>) {
    let stripped = strip_tla_comments(cfg_text);
    let mut invariants = BTreeSet::new();
    let mut properties = BTreeSet::new();
    let mut mode: Option<&str> = None;

    const CFG_KEYWORDS: &[&str] = &[
        "SPECIFICATION",
        "CONSTANTS",
        "CONSTANT",
        "INIT",
        "NEXT",
        "SYMMETRY",
        "CONSTRAINT",
        "CONSTRAINTS",
        "ACTION_CONSTRAINT",
        "ACTION_CONSTRAINTS",
        "VIEW",
        "CHECK_DEADLOCK",
        "ALIAS",
        "POSTCONDITION",
    ];

    for raw_line in stripped.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let first = tokens[0];
        if first == "INVARIANT" || first == "INVARIANTS" {
            mode = Some("INV");
            for &tok in &tokens[1..] {
                invariants.insert(tok.to_string());
            }
            if first == "INVARIANT" && tokens.len() > 1 {
                mode = None;
            }
        } else if first == "PROPERTY" || first == "PROPERTIES" {
            mode = Some("PROP");
            for &tok in &tokens[1..] {
                properties.insert(tok.to_string());
            }
            if first == "PROPERTY" && tokens.len() > 1 {
                mode = None;
            }
        } else if CFG_KEYWORDS.contains(&first) {
            mode = None;
        } else if mode == Some("INV") {
            for &tok in &tokens {
                invariants.insert(tok.to_string());
            }
        } else if mode == Some("PROP") {
            for &tok in &tokens {
                properties.insert(tok.to_string());
            }
        }
    }
    (invariants, properties)
}

fn is_tla_top_level_def(line: &str) -> bool {
    // Non-indented `<Ident> ==` or `<Ident>(...) ==` (ignoring `Next ==`).
    if line.starts_with(' ') || line.starts_with('\t') {
        return false;
    }
    let trimmed = line.trim();
    if trimmed.starts_with("====") {
        return true;
    }
    let Some((lhs, _)) = trimmed.split_once("==") else {
        return false;
    };
    let lhs = lhs.trim();
    if lhs.is_empty() {
        return false;
    }
    let ident = lhs.split('(').next().unwrap_or("").trim();
    !ident.is_empty()
        && ident.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_tla_next_actions(tla_text: &str) -> BTreeSet<String> {
    let stripped = strip_tla_comments(tla_text);
    let mut next_body = String::new();
    let mut in_next = false;
    for line in stripped.lines() {
        let trimmed = line.trim();
        if !in_next {
            if let Some(rest) = trimmed.strip_prefix("Next ==") {
                in_next = true;
                next_body.push_str(rest);
                next_body.push('\n');
            }
            continue;
        }
        // Do NOT stop on blank or comment-only lines — only stop on the next top-level operator
        // definition or module end `====`!
        if !trimmed.is_empty() && is_tla_top_level_def(line) {
            break;
        }
        next_body.push_str(line);
        next_body.push('\n');
    }

    let mut actions = BTreeSet::new();
    for segment in next_body.split("\\/") {
        let mut s = segment.trim();
        if s.is_empty() {
            continue;
        }
        loop {
            let trimmed = s.trim();
            if let Some(inner) = trimmed.strip_prefix('(') {
                s = inner;
                continue;
            }
            if let Some(after_colon) = trimmed.split_once(':').map(|(_, rhs)| rhs)
                && trimmed.starts_with("\\E ")
            {
                s = after_colon;
                continue;
            }
            s = trimmed;
            break;
        }
        let ident: String = s
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !ident.is_empty()
            && ident
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase())
            && ident != "TRUE"
            && ident != "FALSE"
            && ident != "BOOLEAN"
        {
            actions.insert(ident);
        }
    }
    actions
}

#[test]
fn tla_parser_handles_comments_blank_lines_and_multi_token_clauses() {
    let cfg = r#"
SPECIFICATION Spec
(*
INVARIANT CommentedOutInv
*)
INVARIANTS InvA InvB
    InvC \* inline comment
PROPERTIES PropOne PropTwo
"#;
    let (invs, props) = parse_cfg_clauses(cfg);
    assert_eq!(
        invs,
        ["InvA", "InvB", "InvC"].into_iter().map(String::from).collect()
    );
    assert_eq!(
        props,
        ["PropOne", "PropTwo"].into_iter().map(String::from).collect()
    );

    let tla = r#"
Next ==
    \/ ActionOne
    (* block comment inside Next *)

    \/ (\E x \in S : ActionTwo(x) \/ ActionThree(x))

Spec == Init /\ [][Next]_vars
"#;
    let acts = parse_tla_next_actions(tla);
    assert_eq!(
        acts,
        ["ActionOne", "ActionTwo", "ActionThree"]
            .into_iter()
            .map(String::from)
            .collect()
    );
}

#[test]
fn bidirectional_tla_spec_code_bfs_and_refinement_registry_lock() {
    let root = workspace_root();
    let specs_dir = root.join("specs");
    let bfs_raw = std::fs::read_to_string(root.join("tests/tla_model_check.rs"))
        .expect("read tests/tla_model_check.rs");
    let refine_raw = std::fs::read_to_string(root.join("tests/tla_refinement_trace.rs"))
        .expect("read tests/tla_refinement_trace.rs");
    let bfs_code = compact_rust_tokens(&sanitize_rust_code(&bfs_raw));
    let refine_code = compact_rust_tokens(&sanitize_rust_code(&refine_raw));
    let readme_src =
        std::fs::read_to_string(specs_dir.join("README.md")).expect("read specs/README.md");

    let mut discovered_tla = BTreeSet::new();
    let mut discovered_cfg = BTreeSet::new();
    for entry in std::fs::read_dir(&specs_dir).expect("read specs/") {
        let path = entry.unwrap().path();
        if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        {
            if ext == "tla" {
                discovered_tla.insert(stem.to_string());
            } else if ext == "cfg" {
                discovered_cfg.insert(stem.to_string());
            }
        }
    }

    assert_eq!(
        discovered_tla, discovered_cfg,
        "DRIFT DETECTED: every specs/*.tla must have a 1-to-1 matching specs/*.cfg!"
    );

    let registry_map: BTreeMap<&str, &SpecRegistryEntry> = TLA_SPEC_REGISTRY
        .iter()
        .map(|entry| (entry.module, entry))
        .collect();
    let registered_modules: BTreeSet<String> =
        registry_map.keys().map(|m| (*m).to_string()).collect();

    assert_eq!(
        discovered_tla, registered_modules,
        "DRIFT DETECTED: specs/*.tla set diverged from TLA_SPEC_REGISTRY in tests/soundness_drift_guard.rs!\n\
         Whenever you add/rename/remove a TLA+ spec, register its BFS verifier in tests/tla_model_check.rs, \
         its live refinement trace in tests/tla_refinement_trace.rs, and update TLA_SPEC_REGISTRY."
    );

    for (module, reg) in &registry_map {
        let tla_path = specs_dir.join(format!("{module}.tla"));
        let cfg_path = specs_dir.join(format!("{module}.cfg"));
        let tla_src = std::fs::read_to_string(&tla_path).unwrap();
        let cfg_src = std::fs::read_to_string(&cfg_path).unwrap();

        // 1. Module coupling across active (non-commented, non-ignored!) #[test] functions in BFS
        //    model checker & refinement trace suite, plus specs/README.md:
        assert!(
            tla_src.contains(&format!("MODULE {module}")),
            "{tla_path:?} missing `MODULE {module}` header"
        );
        let bfs_active_sig = format!("#[test] {}", reg.bfs_test_fn);
        assert!(
            bfs_raw.contains(&format!("specs/{module}.tla"))
                && bfs_code.contains(&compact_rust_tokens(&bfs_active_sig)),
            "DRIFT DETECTED: specs/{module}.tla missing active non-ignored `#[test] {}` in tests/tla_model_check.rs!",
            reg.bfs_test_fn
        );
        let refine_active_sig = format!("#[test] {}", reg.refinement_test_fn);
        assert!(
            refine_raw.contains(&format!("specs/{module}.tla"))
                && refine_code.contains(&compact_rust_tokens(&refine_active_sig)),
            "DRIFT DETECTED: specs/{module}.tla missing active non-ignored `#[test] {}` in tests/tla_refinement_trace.rs!",
            reg.refinement_test_fn
        );
        assert!(
            readme_src.contains(&format!("{module}.tla")),
            "DRIFT DETECTED: specs/{module}.tla is not documented in specs/README.md!"
        );

        // 2. Exact bidirectional INVARIANT & PROPERTY lock:
        let (cfg_invs, cfg_props) = parse_cfg_clauses(&cfg_src);
        let reg_invs: BTreeSet<String> = reg.invariants.iter().map(|s| (*s).to_string()).collect();
        let reg_props: BTreeSet<String> = reg.properties.iter().map(|s| (*s).to_string()).collect();

        assert_eq!(
            cfg_invs, reg_invs,
            "DRIFT DETECTED: INVARIANT set in specs/{module}.cfg diverged from TLA_SPEC_REGISTRY!\n\
             Sync tests/tla_model_check.rs, tests/tla_refinement_trace.rs, and tests/soundness_drift_guard.rs."
        );
        assert_eq!(
            cfg_props, reg_props,
            "DRIFT DETECTED: PROPERTY set in specs/{module}.cfg diverged from TLA_SPEC_REGISTRY!"
        );

        for inv in &cfg_invs {
            assert!(
                tla_src.contains(&format!("{inv} ==")),
                "DRIFT DETECTED: INVARIANT `{inv}` in specs/{module}.cfg is not defined in specs/{module}.tla!"
            );
            assert!(
                bfs_raw.contains(inv),
                "DRIFT DETECTED: INVARIANT `{inv}` from specs/{module}.cfg is not verified in tests/tla_model_check.rs!"
            );
            assert!(
                readme_src.contains(inv),
                "DRIFT DETECTED: INVARIANT `{inv}` from specs/{module}.cfg is not documented in specs/README.md!"
            );
        }
        for prop in &cfg_props {
            assert!(
                tla_src.contains(&format!("{prop} ==")),
                "DRIFT DETECTED: PROPERTY `{prop}` in specs/{module}.cfg is not defined in specs/{module}.tla!"
            );
            assert!(
                bfs_raw.contains(prop) && readme_src.contains(prop),
                "DRIFT DETECTED: PROPERTY `{prop}` from specs/{module}.cfg must be verified in tests/tla_model_check.rs and documented in specs/README.md!"
            );
        }

        // 3. Exact bidirectional `Next` action lock across .tla, drift guard, and refinement trace:
        let parsed_actions = parse_tla_next_actions(&tla_src);
        let reg_actions: BTreeSet<String> =
            reg.next_actions.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(
            parsed_actions, reg_actions,
            "DRIFT DETECTED: `Next` actions in specs/{module}.tla diverged from TLA_SPEC_REGISTRY!\n\
             Update both tests/tla_refinement_trace.rs (TLA_NEXT_ACTION_REGISTRY) and tests/soundness_drift_guard.rs."
        );
        for action in &parsed_actions {
            let has_def = tla_src.contains(&format!("\n{action} =="))
                || tla_src.contains(&format!("\n{action}("));
            assert!(
                has_def,
                "DRIFT DETECTED: Next action `{action}` in specs/{module}.tla has no operator definition!"
            );
            assert!(
                refine_raw.contains(&format!("\"{action}\"")),
                "DRIFT DETECTED: Next action `{action}` from specs/{module}.tla is missing from TLA_NEXT_ACTION_REGISTRY in tests/tla_refinement_trace.rs!"
            );
        }
    }
}

// ============================================================================
// PILLAR 3B: CRITICAL-PROTOCOL SOURCE-ANCHOR & ORDERING GUARDS (ZERO HOT-PATH COST)
// ============================================================================

/// Strip Rust `//` and nested `/* ... */` comments while replacing string/char literal bodies
/// with spaces so comment edits or string-literal changes never cause false matches or break
/// brace balancing!
fn sanitize_rust_code(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        // Line comment: `// ... \n`
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            if i < n {
                out.push('\n');
                i += 1;
            }
            continue;
        }
        // Nested block comment: `/* ... */`
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        // Raw string literal: `r#"..."#` / `br#"..."#` / `cr#"..."#`
        if (bytes[i] == b'r' && i + 1 < n && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#'))
            || ((bytes[i] == b'b' || bytes[i] == b'c')
                && i + 2 < n
                && bytes[i + 1] == b'r'
                && (bytes[i + 2] == b'"' || bytes[i + 2] == b'#'))
        {
            let prev_is_ident = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !prev_is_ident {
                let mut j = i + if bytes[i] == b'b' || bytes[i] == b'c' { 2 } else { 1 };
                let mut hashes = 0usize;
                while j < n && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < n && bytes[j] == b'"' {
                    j += 1;
                    out.push('"');
                    while j < n {
                        if bytes[j] == b'"' {
                            let mut h = 0usize;
                            while h < hashes && j + 1 + h < n && bytes[j + 1 + h] == b'#' {
                                h += 1;
                            }
                            if h == hashes {
                                j += 1 + hashes;
                                break;
                            }
                        }
                        if bytes[j] == b'\n' {
                            out.push('\n');
                        }
                        j += 1;
                    }
                    out.push('"');
                    i = j;
                    continue;
                }
            }
        }
        // Standard string literal: `"..."`
        if bytes[i] == b'"' {
            out.push('"');
            i += 1;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            out.push('"');
            continue;
        }
        // Char literal (`'x'` or `'\x'`), careful NOT to consume `'lifetime`!
        if bytes[i] == b'\'' {
            if i + 2 < n && bytes[i + 1] == b'\\' {
                if let Some(rel_end) = bytes[i + 2..n.min(i + 12)].iter().position(|&b| b == b'\'')
                {
                    out.push_str("' '");
                    i += 2 + rel_end + 1;
                    continue;
                }
            } else if i + 2 < n && bytes[i + 2] == b'\'' {
                out.push_str("' '");
                i += 3;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Normalize whitespace so `rustfmt` line-breaks (e.g., `ws.file\n    .sync_all()`) NEVER cause
/// false-positive churn on protocol anchors!
fn compact_rust_tokens(src: &str) -> String {
    let mut collapsed = String::with_capacity(src.len());
    let mut prev_ws = false;
    for ch in src.chars() {
        if ch.is_whitespace() {
            if !prev_ws && !collapsed.is_empty() {
                collapsed.push(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push(ch);
            prev_ws = false;
        }
    }
    // Remove spaces immediately around `.`, `(`, `)`, `[`, `]`, `::` so multi-line chains collapse
    // into canonical single-line expressions.
    let mut out = String::with_capacity(collapsed.len());
    let chars: Vec<char> = collapsed.chars().collect();
    let n = chars.len();
    for i in 0..n {
        if chars[i] == ' ' {
            let prev = if i > 0 { Some(chars[i - 1]) } else { None };
            let next = if i + 1 < n { Some(chars[i + 1]) } else { None };
            let tight_left = matches!(prev, Some('.' | '(' | '[' | ':' | '#'));
            let tight_right = matches!(next, Some('.' | '(' | ')' | '[' | ']' | ':' | ';' | ','));
            if tight_left || tight_right {
                continue;
            }
        }
        out.push(chars[i]);
    }
    out
}

/// Extract the exact brace-balanced `{ ... }` body of a uniquely-named Rust function from
/// comment-stripped, token-compacted source. Skips balanced `(...)` parameter lists before
/// locating the body `{` so const generics in signatures never fool extraction!
fn extract_fn_body(sanitized_src: &str, fn_sig_marker: &str, file_label: &str) -> String {
    let compacted_src = compact_rust_tokens(sanitized_src);
    let compacted_marker = compact_rust_tokens(fn_sig_marker);
    let matches: Vec<usize> = compacted_src
        .match_indices(&compacted_marker)
        .map(|(idx, _)| idx)
        .collect();
    assert_eq!(
        matches.len(),
        1,
        "PROTOCOL ANCHOR DRIFT in {file_label}: expected exactly 1 occurrence of `{fn_sig_marker}`, found {}!\n\
         If you renamed or refactored this critical protocol function, update tests/soundness_drift_guard.rs \
         AND re-verify the corresponding TLA+ specification.",
        matches.len()
    );
    let sig_start = matches[0];
    let rest = &compacted_src[sig_start..];
    // For `fn ...(...)`, advance past the balanced `(...)` parameter list first so any `{` inside
    // const-generic bounds in parameters is skipped cleanly.
    let search_from = if compacted_marker.contains("fn ") {
        if let Some(paren_open) = rest.find('(') {
            let mut p_depth = 0usize;
            let mut after_params = paren_open;
            for (rel_i, ch) in rest[paren_open..].char_indices() {
                match ch {
                    '(' => p_depth += 1,
                    ')' => {
                        p_depth -= 1;
                        if p_depth == 0 {
                            after_params = paren_open + rel_i + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            after_params
        } else {
            0
        }
    } else {
        0
    };
    let open_rel = rest[search_from..]
        .find('{')
        .map(|o| search_from + o)
        .unwrap_or_else(|| panic!("no opening brace for `{fn_sig_marker}` in {file_label}"));
    let body_start = sig_start + open_rel;
    let mut depth = 0usize;
    for (rel_idx, ch) in compacted_src[body_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return compacted_src[body_start..=body_start + rel_idx].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced braces while extracting `{fn_sig_marker}` in {file_label}");
}

/// Extract the `impl <TypeName> { ... }` block body so methods shared by two types (e.g.,
/// `HotStorageBucketCache::advance_epoch` vs `HotStateBucketCache::advance_epoch`) are scoped
/// unambiguously!
fn extract_impl_block(sanitized_src: &str, impl_header: &str, file_label: &str) -> String {
    extract_fn_body(sanitized_src, impl_header, file_label)
}

fn find_anchor(body: &str, needle: &str, protocol: &str, spec_hint: &str) -> usize {
    let norm_needle = compact_rust_tokens(needle);
    body.find(&norm_needle).unwrap_or_else(|| {
        panic!(
            "PROTOCOL ANCHOR MISSING in {protocol}: could not find `{needle}`!\n\
             Required by {spec_hint}.\n\
             If this protocol changed intentionally, update the formal TLA+ spec, live refinement \
             trace (tests/tla_refinement_trace.rs), and tests/soundness_drift_guard.rs."
        )
    })
}

fn find_nth_anchor(body: &str, needle: &str, nth: usize, protocol: &str, spec_hint: &str) -> usize {
    let norm_needle = compact_rust_tokens(needle);
    body.match_indices(&norm_needle)
        .nth(nth)
        .map(|(i, _)| i)
        .unwrap_or_else(|| {
            panic!(
                "PROTOCOL ANCHOR MISSING in {protocol}: expected occurrence #{nth} of `{needle}`!\n\
                 Required by {spec_hint}."
            )
        })
}

fn assert_ordered(
    body: &str,
    first: &str,
    second: &str,
    protocol: &str,
    spec_hint: &str,
) {
    let p1 = find_anchor(body, first, protocol, spec_hint);
    let p2 = find_anchor(body, second, protocol, spec_hint);
    assert!(
        p1 < p2,
        "PROTOCOL ORDERING VIOLATION in {protocol}: `{first}` MUST execute BEFORE `{second}`!\n\
         Required by {spec_hint}.\n\
         Reordering these steps breaks formal crash/MVCC/cache soundness!"
    );
}

#[test]
fn protocol_anchor_checkpoint_two_barrier_and_cache_ordering() {
    let db_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/db.rs")).expect("read src/db.rs"),
    );
    let body = extract_fn_body(&db_src, "fn run_durable_checkpoint_locked(", "src/db.rs");
    let proto = "Database::run_durable_checkpoint_locked";
    let spec = "DoubleRootAndEpochAlloc.tla, FormatV4DualTreeCommit.tla, StorageFilterAndWipeCoherence.tla, LeafDirAndHotBucketCoherence.tla";

    // 1. Allocator quarantine floor & free-list finalization BEFORE media writes:
    assert_ordered(&body, "compute_safe_floor(", "finalize_checkpoint(", proto, spec);
    assert_ordered(&body, "finalize_checkpoint(", "ensure_len(", proto, spec);

    // 2. Strict 2-Barrier Double-Root Commit Protocol:
    //    WriteOrdinary(&writes) -> SyncBarrier1 -> EncodeRoot -> WriteAlternateRoot -> SyncBarrier2
    let write_ordinary = find_anchor(&body, "self.store.write_pages(&writes)", proto, spec);
    let sync_barrier_1 = find_nth_anchor(&body, "self.store.sync_data()", 0, proto, spec);
    let encode_root = find_anchor(&body, "root_page.encode_with_major(", proto, spec);
    let write_alt_root = find_anchor(&body, "id: root_slot", proto, spec);
    let sync_barrier_2 = find_nth_anchor(&body, "self.store.sync_data()", 1, proto, spec);
    assert!(
        write_ordinary < sync_barrier_1
            && sync_barrier_1 < encode_root
            && encode_root < write_alt_root
            && write_alt_root < sync_barrier_2,
        "PROTOCOL ORDERING VIOLATION in {proto}: 2-barrier double-root sequence broken!\n\
         Expected: write_pages(&writes) < sync_data() [B1] < encode_with_major < write(root_slot) < sync_data() [B2].\n\
         Required by {spec}."
    );
    // Barrier 2 failure MUST fail-closed by tainting checkpoint state on BOTH the alternate-root
    // `write_pages` error branch AND the Barrier-2 `sync_data` error branch!
    let taint_root_write = find_nth_anchor(&body, "ckpt.tainted = true", 0, proto, spec);
    let taint_barrier2_sync = find_nth_anchor(&body, "ckpt.tainted = true", 1, proto, spec);
    assert!(
        write_alt_root < taint_root_write
            && taint_root_write < sync_barrier_2
            && sync_barrier_2 < taint_barrier2_sync,
        "ckpt.tainted = true must guard BOTH alternate-root write AND Barrier 2 sync_data error paths in {proto}!"
    );

    // 3. Exact `StorageFilterAndWipeCoherence.tla` + `LeafDirAndHotBucketCoherence.tla` order:
    //    Barrier 2 < CkptStep1UpdateFilter < CkptStep2BeginSeqlock < HotBucketAdvance < CkptStep3Publish!
    let publish = find_anchor(&body, "self.ring.rebase_after_checkpoint(", proto, spec);
    let filter_adv = find_anchor(&body, "filter.insert_batch_and_advance(", proto, spec);
    let row_adv = find_anchor(&body, "advance_generation_with_wipes(", proto, spec);
    let hot_stor_adv = find_anchor(&body, "self.hot_subtree_cache.advance_epoch(", proto, spec);
    let hot_state_adv = find_anchor(&body, "self.hot_state_cache.advance_epoch(", proto, spec);
    assert!(
        sync_barrier_2 < filter_adv
            && filter_adv < row_adv
            && row_adv < publish
            && sync_barrier_2 < hot_stor_adv
            && hot_stor_adv < publish
            && sync_barrier_2 < hot_state_adv
            && hot_state_adv < publish,
        "PROTOCOL ORDERING VIOLATION in {proto}: expected Barrier 2 < filter.insert_batch_and_advance < row_cache.advance_generation_with_wipes & hot_*_cache.advance_epoch < ring.rebase_after_checkpoint!\n\
         Required by {spec}."
    );

    // 4. Strict lock ordering: `lock_pub` BEFORE `lock_coord` BEFORE `ring.rebase_after_checkpoint`!
    assert_ordered(&body, "self.lock_pub(", "self.lock_coord(", proto, spec);
    assert_ordered(
        &body,
        "self.lock_coord(",
        "self.ring.rebase_after_checkpoint(",
        proto,
        spec,
    );

    // 5. Safe tail truncation bound computed BEFORE calling `truncate_len`:
    assert_ordered(
        &body,
        "compute_safe_truncate_pages(",
        "self.store.truncate_len(",
        proto,
        "CompactionAndTailTruncate.tla",
    );
}

#[test]
fn protocol_anchor_compaction_lidx_detach_and_tail_truncate() {
    let db_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/db.rs")).expect("read src/db.rs"),
    );
    let ring_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/ring.rs")).expect("read src/ring.rs"),
    );

    let body = extract_fn_body(&db_src, "fn compact_underfilled_locked(", "src/db.rs");
    let proto = "Database::compact_underfilled_locked";
    let spec = "CompactionAndTailTruncate.tla + LeafDirAndHotBucketCoherence.tla";

    // 1. 2-Barrier CoW compaction commit:
    let write_ordinary = find_anchor(&body, "self.store.write_pages(&writes)", proto, spec);
    let sync_barrier_1 = find_nth_anchor(&body, "self.store.sync_data()", 0, proto, spec);
    let write_alt_root = find_anchor(&body, "id: root_slot", proto, spec);
    let sync_barrier_2 = find_nth_anchor(&body, "self.store.sync_data()", 1, proto, spec);
    assert!(
        write_ordinary < sync_barrier_1
            && sync_barrier_1 < write_alt_root
            && write_alt_root < sync_barrier_2,
        "PROTOCOL ORDERING VIOLATION in {proto}: 2-barrier compaction commit order broken! Required by {spec}."
    );

    // 2. Cache/filter advances BEFORE publishing new_disk (filter BEFORE row_cache seqlock!), AND
    //    publish (which detaches `.lidx`!) STRICTLY BEFORE physical `truncate_len`!
    let publish = find_anchor(&body, "self.ring.replace_disk_version(", proto, spec);
    let truncate = find_anchor(&body, "self.store.truncate_len(", proto, spec);
    let filter_adv = find_anchor(&body, "filter.insert_batch_and_advance(", proto, spec);
    let row_adv = find_anchor(&body, "self.row_cache.advance_generation(", proto, spec);
    let hot_stor_adv = find_anchor(&body, "self.hot_subtree_cache.advance_epoch(", proto, spec);
    let hot_state_adv = find_anchor(&body, "self.hot_state_cache.clear_and_advance_epoch(", proto, spec);
    assert!(
        sync_barrier_2 < filter_adv
            && filter_adv < row_adv
            && row_adv < publish
            && sync_barrier_2 < hot_stor_adv
            && hot_stor_adv < publish
            && sync_barrier_2 < hot_state_adv
            && hot_state_adv < publish,
        "PROTOCOL ORDERING VIOLATION in {proto}: expected Barrier 2 < filter < row_cache & hot_*_cache < replace_disk_version! Required by {spec}."
    );
    assert_ordered(&body, "compute_safe_truncate_pages(", "self.store.truncate_len(", proto, spec);
    assert!(
        publish < truncate,
        "PROTOCOL ORDERING VIOLATION in {proto}: `ring.replace_disk_version` (which detaches `.lidx`!) MUST execute BEFORE `store.truncate_len`!\n\
         Required by {spec}."
    );

    // 3. `ReorgRing::replace_disk_version` MUST atomically detach `.lidx` (`lidx: None`)!
    let replace_body = extract_fn_body(&ring_src, "fn replace_disk_version(", "src/ring.rs");
    assert_ordered(
        &replace_body,
        "lidx: None",
        "self.published.store(",
        "ReorgRing::replace_disk_version",
        "LeafDirAndHotBucketCoherence.tla (CompactionDetachesLidxSafely)",
    );
}

#[test]
fn protocol_anchor_hot_bucket_and_row_cache_seqlock_ordering() {
    let hot_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/hot_subtree_cache.rs"))
            .expect("read src/hot_subtree_cache.rs"),
    );
    let row_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/row_cache.rs"))
            .expect("read src/row_cache.rs"),
    );

    // 1. HotStorageBucketCache::advance_epoch:
    //    odd seqlock store -> epoch_gate.write() -> prev_epoch_dirty update -> even seqlock store (Release)!
    let stor_impl = extract_impl_block(&hot_src, "impl HotStorageBucketCache {", "src/hot_subtree_cache.rs");
    let stor_adv = extract_fn_body(&stor_impl, "fn advance_epoch<", "HotStorageBucketCache");
    let spec_lidx = "LeafDirAndHotBucketCoherence.tla (NoStaleHotBucketCacheAuth)";
    assert_ordered(
        &stor_adv,
        "self.gen_seq.store(old_seq + 1, Ordering::Release)",
        "self.gen_seq.store(new_disk_gen * 2, Ordering::Release)",
        "HotStorageBucketCache::advance_epoch",
        spec_lidx,
    );
    let odd_pos = find_anchor(
        &stor_adv,
        "self.gen_seq.store(old_seq + 1, Ordering::Release)",
        "HotStorageBucketCache::advance_epoch",
        spec_lidx,
    );
    let even_pos = find_anchor(
        &stor_adv,
        "self.gen_seq.store(new_disk_gen * 2, Ordering::Release)",
        "HotStorageBucketCache::advance_epoch",
        spec_lidx,
    );
    let gate_pos = stor_adv[odd_pos..even_pos]
        .find("self.epoch_gate.write()")
        .expect("HotStorageBucketCache::advance_epoch must acquire epoch_gate.write() between odd and even seqlock!");
    let prev_dirty_pos = stor_adv[odd_pos..even_pos]
        .find("self.prev_epoch_dirty.write()")
        .expect("HotStorageBucketCache::advance_epoch must update prev_epoch_dirty between odd and even seqlock!");
    assert!(
        gate_pos < prev_dirty_pos,
        "HotStorageBucketCache::advance_epoch must fence in-flight inserts via epoch_gate.write() before mutating prev_epoch_dirty!"
    );

    // 2. HotStateBucketCache::advance_epoch:
    let state_impl = extract_impl_block(&hot_src, "impl HotStateBucketCache {", "src/hot_subtree_cache.rs");
    let state_adv = extract_fn_body(&state_impl, "fn advance_epoch<", "HotStateBucketCache");
    let s_odd = find_anchor(
        &state_adv,
        "self.gen_seq.store(old_seq + 1, Ordering::Release)",
        "HotStateBucketCache::advance_epoch",
        spec_lidx,
    );
    let s_even = find_anchor(
        &state_adv,
        "self.gen_seq.store(new_disk_gen * 2, Ordering::Release)",
        "HotStateBucketCache::advance_epoch",
        spec_lidx,
    );
    assert!(s_odd < s_even);
    let s_gate = state_adv[s_odd..s_even]
        .find("self.epoch_gate.write()")
        .expect("HotStateBucketCache::advance_epoch must acquire epoch_gate.write() between odd and even seqlock!");
    let s_dirty = state_adv[s_odd..s_even]
        .find("self.prev_epoch_dirty.write()")
        .expect("HotStateBucketCache::advance_epoch must update prev_epoch_dirty between odd and even seqlock!");
    assert!(s_gate < s_dirty);

    // 3. HotRowCache::advance_generation_with_wipes:
    let row_adv = extract_fn_body(
        &row_src,
        "pub fn advance_generation_with_wipes(",
        "src/row_cache.rs",
    );
    let spec_row = "StorageFilterAndWipeCoherence.tla (RowCacheSeqlockSoundness)";
    let r_odd = find_anchor(
        &row_adv,
        "self.gen_state.store(odd, Ordering::Release)",
        "HotRowCache::advance_generation_with_wipes",
        spec_row,
    );
    let r_wipe = find_anchor(
        &row_adv,
        "invalidate_matching(",
        "HotRowCache::advance_generation_with_wipes",
        spec_row,
    );
    let r_even = find_anchor(
        &row_adv,
        "new_gen.wrapping_mul(2), Ordering::Release",
        "HotRowCache::advance_generation_with_wipes",
        spec_row,
    );
    assert!(
        r_odd < r_wipe && r_wipe < r_even,
        "PROTOCOL ORDERING VIOLATION in HotRowCache::advance_generation_with_wipes: odd seqlock < wipe invalidation < even seqlock broken! Required by {spec_row}."
    );
}

#[test]
fn protocol_anchor_storage_filter_release_and_sidecar_identity_binding() {
    let sflt_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/storage_filter.rs"))
            .expect("read src/storage_filter.rs"),
    );
    let db_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/db.rs")).expect("read src/db.rs"),
    );

    // 1. StorageSlotFilter::insert_batch_and_advance:
    //    bloom_set bits -> live_inserts Release -> fence(Release) -> disk_generation Release store!
    let adv_body = extract_fn_body(
        &sflt_src,
        "pub fn insert_batch_and_advance(",
        "src/storage_filter.rs",
    );
    let spec = "StorageFilterAndWipeCoherence.tla (ZeroFalseNegatives)";
    assert_ordered(
        &adv_body,
        "Self::bloom_set(",
        "fence(Ordering::Release)",
        "StorageSlotFilter::insert_batch_and_advance",
        spec,
    );
    assert_ordered(
        &adv_body,
        "fence(Ordering::Release)",
        "self.disk_generation.store(new_gen, Ordering::Release)",
        "StorageSlotFilter::insert_batch_and_advance",
        spec,
    );

    // 2. Database::load_storage_filter MUST bind (db_uuid, generation, physical_root, state_root)!
    let load_sflt = extract_fn_body(&db_src, "pub fn load_storage_filter(", "src/db.rs");
    for field in [
        "ckpt.db_uuid",
        "disk.generation",
        "disk.physical_root",
        "disk.block.state_root",
    ] {
        find_anchor(
            &load_sflt,
            field,
            "Database::load_storage_filter",
            "StorageFilterAndWipeCoherence.tla (.sflt sidecar identity binding)",
        );
    }

    // 3. Database::load_leaf_directory MUST bind full 6-tuple LeafDirIdentity!
    let load_lidx = extract_fn_body(&db_src, "pub fn load_leaf_directory(", "src/db.rs");
    for field in [
        "db_uuid:",
        "state_root:",
        "block_hash:",
        "snapshot_gen:",
        "physical_root:",
        "next_id:",
        "LeafDirectory::load_from_path(",
    ] {
        find_anchor(
            &load_lidx,
            field,
            "Database::load_leaf_directory",
            "LeafDirAndHotBucketCoherence.tla (LidxIdentityBindingSoundness)",
        );
    }
}

#[test]
fn protocol_anchor_allocator_floor_and_code_slab_atomic_recovery() {
    let db_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/db.rs")).expect("read src/db.rs"),
    );
    let code_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/code_slab.rs"))
            .expect("read src/code_slab.rs"),
    );

    // 1. CheckpointState::compute_safe_floor & compute_safe_truncate_pages MUST account for
    //    BOTH valid root slots AND live MVCC reader snapshots!
    let floor_body = extract_fn_body(&db_src, "fn compute_safe_floor(", "src/db.rs");
    find_anchor(
        &floor_body,
        "self.valid_slot_gens",
        "CheckpointState::compute_safe_floor",
        "DoubleRootAndEpochAlloc.tla (NoPrematurePageReuse)",
    );
    find_anchor(
        &floor_body,
        "self.live_versions",
        "CheckpointState::compute_safe_floor",
        "DoubleRootAndEpochAlloc.tla (ReaderPinSafety)",
    );

    let trunc_body = extract_fn_body(&db_src, "fn compute_safe_truncate_pages(", "src/db.rs");
    find_anchor(
        &trunc_body,
        "self.valid_slot_next_ids",
        "CheckpointState::compute_safe_truncate_pages",
        "CompactionAndTailTruncate.tla (TruncateNeverClipsValidRoot)",
    );
    find_anchor(
        &trunc_body,
        "self.live_versions",
        "CheckpointState::compute_safe_truncate_pages",
        "CompactionAndTailTruncate.tla (TruncateNeverClipsLiveReader)",
    );

    // 2. CodeSlab::sync_and_save_index MUST sync data BEFORE writing `.cidx`, and
    //    `save_index_file_sharded` MUST sync `.cidx.tmp` BEFORE atomic `rename` BEFORE `sync_parent_dir`!
    let sync_body = extract_fn_body(&code_src, "pub fn sync_and_save_index(", "src/code_slab.rs");
    let spec_code = "CodeSlabCrashRecovery.tla (SyncedCodesNeverLost + CidxBindingSoundness + \
                     CleanSkipOnlyWhenSyncedAndClean + TaintedNeverPublishesCidx + \
                     LostPagesStayClosed)";
    let sync_proto = "CodeSlab::sync_and_save_index";
    // The clean path has a data sync of its own, so the dirty path is checked from its marker on.
    let dirty_marker = "ws.dirty_since_index_save = true;";
    let dirty_at = find_anchor(&sync_body, dirty_marker, sync_proto, spec_code);
    let (clean_path, dirty_path) = sync_body.split_at(dirty_at);
    assert_ordered(
        clean_path,
        "ws.ensure_untainted()?",
        "!ws.dirty_since_index_save && self.index_is_current(&ws)?",
        sync_proto,
        spec_code,
    );
    let data_sync = "self.run_step(&mut ws, WriteState::sync_data).map_err(os_error)?";
    for (path, publish) in [
        (clean_path, "ws.data_synced_since_open = true;"),
        (dirty_path, "save_index_file_sharded("),
    ] {
        assert_ordered(path, data_sync, publish, sync_proto, spec_code);
    }
    assert_ordered(
        dirty_path,
        "self.run_step(&mut ws, WriteState::trim_to_write_offset)?",
        data_sync,
        sync_proto,
        spec_code,
    );
    assert_ordered(
        dirty_path,
        "save_index_file_sharded(",
        "ws.dirty_since_index_save = false;",
        sync_proto,
        spec_code,
    );
    assert!(
        !clean_path.contains(&compact_rust_tokens("ws.dirty_since_index_save = false")),
        "{sync_proto} must not clear the dirty flag before saving the index"
    );

    // A cut must be synced before anything is appended over it, and a file in doubt stays closed.
    let trim_body = extract_fn_body(&code_src, "fn trim_to_write_offset(", "src/code_slab.rs");
    let trim_proto = "WriteState::trim_to_write_offset";
    assert_ordered(
        &trim_body,
        "len < self.write_offset",
        "self.data_tainted = true",
        trim_proto,
        spec_code,
    );
    assert_ordered(
        &trim_body,
        "self.file.set_len(self.write_offset)",
        "self.file.sync_all()",
        trim_proto,
        spec_code,
    );
    let failed_cut = find_nth_anchor(
        &trim_body,
        "self.data_tainted = true",
        1,
        trim_proto,
        spec_code,
    );
    assert!(find_anchor(&trim_body, "self.file.sync_all()", trim_proto, spec_code) < failed_cut);
    for writer in ["pub fn put(", "fn put_batch_with(", "pub fn bulk_load<"] {
        let body = extract_fn_body(&code_src, writer, "src/code_slab.rs");
        find_anchor(&body, "ws.ensure_untainted()?", writer, spec_code);
    }
    // Whatever leaves the file in doubt goes on record, and the next open looks for it.
    for (function, before, after) in [
        (
            "fn sync_data(",
            "self.file.sync_all()",
            "self.data_tainted = true",
        ),
        ("fn run_step<", "step(ws)", "self.mark_tainted(ws)"),
        (
            "fn mark_tainted(",
            "ws.data_tainted = true",
            "taint::mark(&self.data_path)",
        ),
        (
            "pub fn scrub_all(",
            "actual_len < expected_len",
            "self.mark_tainted(&mut ws)",
        ),
        // A scrub reads the locked file, whatever is at its path by now.
        (
            "pub fn scrub_all(",
            "self.read_file.metadata()",
            "file: &self.read_file",
        ),
        // Every name of a data file leads to the same `.cidx`.
        (
            "fn open_or_create_with(",
            "let data_path = taint::resolve(path)?",
            "let index_path = Self::index_path_for(&data_path)",
        ),
        (
            "pub fn open_read_only(",
            "let data_path = taint::resolve(path)?",
            "let index_path = Self::index_path_for(&data_path)",
        ),
        // A corrupt tail is searched for later records only without a watermark below it.
        (
            "fn scan_and_recover_data_file_sharded(",
            "min_committed_end.is_some_and(|committed| offset >= committed)",
            "if let Some(corrupt_rec_len) = corrupt_stop && !past_watermark",
        ),
        (
            "fn scan_and_recover_data_file_sharded(",
            "if let Some(corrupt_rec_len) = corrupt_stop && !past_watermark",
            "check_subsequent_records(",
        ),
        (
            "fn open_or_create_with(",
            "lock_exclusive(&file)",
            "taint::ensure_unmarked(&data_path)?",
        ),
        (
            "fn open_or_create_with(",
            "taint::ensure_unmarked(&data_path)?",
            "scan_and_recover_data_file_sharded(",
        ),
        (
            "pub fn open_read_only(",
            "taint::ensure_unmarked(&data_path)?",
            "scan_and_recover_data_file_sharded(",
        ),
        // A clean sync keeps only the `.cidx` this slab saved or loaded.
        (
            "fn validate_cidx_binding(",
            "m.is_file()",
            "CidxIdentity::new(u32::from_le_bytes(trailer), &meta) == *expected",
        ),
    ] {
        let body = extract_fn_body(&code_src, function, "src/code_slab.rs");
        assert_ordered(&body, before, after, function, spec_code);
    }

    // Bytecode is durable before a checkpoint of the store persists state that refers to it.
    let adapter_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/ethrex_adapter.rs"))
            .expect("read src/ethrex_adapter.rs"),
    );
    for (function, before, after) in [
        (
            "pub fn checkpoint_through(",
            "self.flush_code_slab()?;",
            "self.db.checkpoint_through(block_hash)",
        ),
        (
            "pub fn shutdown(",
            "let code_res = self.flush_code_slab();",
            "let db_res = self.db.shutdown();",
        ),
        (
            "pub fn shutdown(",
            "let db_res = self.db.shutdown();",
            "db_res.and(code_res)",
        ),
    ] {
        let body = extract_fn_body(&adapter_src, function, "src/ethrex_adapter.rs");
        assert_ordered(&body, before, after, function, spec_code);
    }

    // A bulk load is synced, then indexed under the locks of all its shards.
    let load_body = extract_fn_body(&code_src, "pub fn bulk_load<", "src/code_slab.rs");
    let load_steps = [
        "self.run_step(rollback.ws, WriteState::sync_data).map_err(os_error)?",
        "self.index_write_guards(touched_mask)",
        "shard.extend(new)",
        "drop(guards)",
    ];
    for pair in load_steps.windows(2) {
        assert_ordered(
            &load_body,
            pair[0],
            pair[1],
            "CodeSlab::bulk_load",
            spec_code,
        );
    }

    let save_idx_body = extract_fn_body(
        &code_src,
        "fn save_index_file_sharded(",
        "src/code_slab.rs",
    );
    assert_ordered(
        &save_idx_body,
        "tmp_file",
        "sync_all()",
        "code_slab::save_index_file_sharded",
        spec_code,
    );
    assert_ordered(
        &save_idx_body,
        "sync_all()",
        "std::fs::rename(",
        "code_slab::save_index_file_sharded",
        spec_code,
    );
    assert_ordered(
        &save_idx_body,
        "std::fs::rename(",
        "sync_parent_dir(",
        "code_slab::save_index_file_sharded",
        spec_code,
    );
}

#[test]
fn protocol_anchor_proofs_require_anchors_for_the_state_root() {
    let read = |path: &str| {
        sanitize_rust_code(
            &std::fs::read_to_string(workspace_root().join(path))
                .unwrap_or_else(|e| panic!("read {path}: {e}")),
        )
    };
    let db_src = read("src/db.rs");
    let proofs_src = read("src/db/proofs.rs");
    let hint = "a proof must verify against the state root of its snapshot";

    let upper = extract_fn_body(&db_src, "fn upper_state_trie_v2(", "src/db.rs");
    let proto = "ReadSnapshot::upper_state_trie_v2";
    let steps = [
        "self.format_major < FORMAT_MAJOR_V2",
        "PageError::UnsupportedVersion",
        "self.upper_proofs.get(key, at_tip)",
        "let level3 = self.state_level3_anchors_v2()?",
        "UpperStateTrie::new(level3)?",
        "upper.root_hash() != self.state_root()",
        "DiffError::StateRootMismatch",
        "self.upper_proofs.insert(key, at_tip, upper)",
    ];
    for pair in steps.windows(2) {
        assert_ordered(&upper, pair[0], pair[1], proto, hint);
    }
    // Both ways to build a proof go through it.
    let single = extract_fn_body(&db_src, "pub fn get_proof_v2(", "src/db.rs");
    find_anchor(
        &single,
        "self.upper_state_trie_v2()?",
        "ReadSnapshot::get_proof_v2",
        hint,
    );
    let account = extract_fn_body(&db_src, "fn prove_v2(", "src/db.rs");
    assert_ordered(
        &account,
        "let stored = acct_row.map(|r| r.account.encode_rlp_stack(&mut rlp))",
        "account_proof.check(self.state_root(), &path, stored)",
        "ReadSnapshot::prove_v2",
        hint,
    );
    let storage = extract_fn_body(&db_src, "fn checked_storage_proof(", "src/db.rs");
    assert_ordered(
        &storage,
        "proof.check(",
        "Ok(StorageProofV2",
        "checked_storage_proof",
        hint,
    );
    for builder in ["fn storage_proofs_v2(", "fn split_storage_proofs_v2("] {
        let body = extract_fn_body(&db_src, builder, "src/db.rs");
        find_anchor(&body, "checked_storage_proof(", builder, hint);
    }
    // Private branches have no key, so they never share a cached trie.
    let cache_src = read("src/db/upper_cache.rs");
    let key = extract_fn_body(&cache_src, "fn upper_trie_key(", "src/db/upper_cache.rs");
    assert_ordered(
        &key,
        "if self.overlay_end > 0 && incarnation == 0",
        "return None",
        "ReadSnapshot::upper_trie_key",
        hint,
    );
    let prepared = extract_fn_body(&proofs_src, "fn new(", "src/db/proofs.rs");
    find_anchor(
        &prepared,
        "snapshot.upper_state_trie_v2()?",
        "PreparedProofsV2::new",
        hint,
    );
}

#[test]
fn protocol_runtime_barrier2_fault_taints_writer_fail_closed() {
    use ethrexdb::{DbError, InjectedFault};

    let acct = AccountHash(keccak256(b"taint-acct"));
    let make_update = |parent: BlockId, num: u64| FlatBlockUpdate {
        parent,
        block_number: num,
        block_hash: keccak256(&format!("taint-blk-{num}").into_bytes()),
        accounts: vec![(
            acct,
            Some(AccountState {
                nonce: num,
                balance: U256::from_u64(100 * num),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        storage: Vec::new(),
        wiped_storages: Vec::new(),
    };
    let cfg = Config {
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };

    // Case A: Fault on alternate-root `write_pages` (2nd write_pages in checkpoint: 1st is ordinary pages, 2nd is root slot)!
    {
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let genesis = BlockId {
            number: 0,
            hash: keccak256(b"taint-gen-a"),
            state_root: EMPTY_TRIE_HASH,
        };
        let db = Database::create_v6(store.clone(), cfg, genesis).unwrap();
        let r1 = db.commit_flat_v2(make_update(genesis, 1)).unwrap();
        store.push_write_fault(None); // ordinary pages write succeeds
        store.push_write_fault(Some(InjectedFault::IoError(
            "injected alt root write fault".into(),
        ))); // alternate root write fails!
        assert!(db.checkpoint_through(r1.visible.block.hash).is_err());

        // Subsequent checkpoint MUST fail closed with `DbError::WriterTainted`!
        let err = db.checkpoint_through(r1.visible.block.hash).unwrap_err();
        assert!(
            matches!(err, DbError::WriterTainted),
            "alternate-root write failure MUST taint writer fail-closed, got {err:?}"
        );
    }

    // Case B: Fault on Barrier-2 `sync_data` (2nd sync_data in checkpoint: 1st is Barrier 1, 2nd is Barrier 2)!
    {
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let genesis = BlockId {
            number: 0,
            hash: keccak256(b"taint-gen-b"),
            state_root: EMPTY_TRIE_HASH,
        };
        let db = Database::create_v6(store.clone(), cfg, genesis).unwrap();
        let r1 = db.commit_flat_v2(make_update(genesis, 1)).unwrap();
        store.push_sync_fault(None); // Barrier 1 sync succeeds
        store.push_sync_fault(Some(InjectedFault::IoError(
            "injected barrier 2 sync fault".into(),
        ))); // Barrier 2 sync fails!
        assert!(db.checkpoint_through(r1.visible.block.hash).is_err());

        // Subsequent checkpoint MUST fail closed with `DbError::WriterTainted`!
        let err = db.checkpoint_through(r1.visible.block.hash).unwrap_err();
        assert!(
            matches!(err, DbError::WriterTainted),
            "Barrier-2 sync_data failure MUST taint writer fail-closed, got {err:?}"
        );
    }
}

#[test]
fn protocol_runtime_epoch_allocator_quarantine_boundary() {
    let mut alloc = EpochAllocator::new(2);
    let p_a = alloc.alloc_one(0);
    let p_b = alloc.alloc_one(0);
    assert_eq!((p_a, p_b), (2, 3));

    // Retire page `p_a` at death_generation = 5 while safe_floor = 3.
    let (_fl_pages, _fl_head) = alloc.finalize_checkpoint(&[p_a], 5, 3).unwrap();

    // At safe_floor = 4 (< death_generation 5): `p_a` MUST remain quarantined!
    assert_eq!(alloc.lowest_eligible_free_id(4), None);
    let p_new = alloc.alloc_one(4);
    assert_ne!(
        p_new, p_a,
        "NoPrematurePageReuse violated: page retired at gen 5 was reused at safe_floor 4!"
    );

    // At safe_floor = 5 (== death_generation 5): `p_a` becomes eligible and IS reused!
    assert_eq!(alloc.lowest_eligible_free_id(5), Some(p_a));
    assert_eq!(alloc.alloc_one(5), p_a);
}

#[test]
fn sflt_v2_state_root_binding_and_legacy_backwards_compat() {
    let dir = tempdir().unwrap();
    let sflt_path = dir.path().join("compat_test.sflt");
    let legacy_path = dir.path().join("legacy_zero_tag.sflt");

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"sflt-compat-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(
        store,
        Config {
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Config::default()
        },
        genesis,
    )
    .unwrap();

    let contract = AccountHash(keccak256(b"sflt-compat-acct"));
    let slot = SlotHash(keccak256(b"sflt-compat-slot"));
    let rec = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"sflt-compat-blk-1"),
            accounts: vec![(
                contract,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(42),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(contract, vec![(slot, Some(U256::from_u64(999)))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(rec.visible.block.hash).unwrap();
    db.build_storage_filter_ribbon(32 * 1024, 7).unwrap();
    assert!(db.save_storage_filter(&sflt_path).unwrap());

    // 1. Freshly saved v2 sidecar reloads cleanly with exact state_root:
    assert!(db.load_storage_filter(&sflt_path).unwrap().is_some());

    // 2. Same `(db_uuid, gen, physical_root)` with a DIFFERENT `state_root` MUST fail closed!
    let raw = std::fs::read(&sflt_path).unwrap();
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&raw[8..24]);
    let disk_gen = u64::from_le_bytes(raw[24..32].try_into().unwrap());
    let root_ref = PageRef::new(
        u64::from_le_bytes(raw[32..40].try_into().unwrap()),
        u64::from_le_bytes(raw[40..48].try_into().unwrap()),
    );
    let wrong_sr = keccak256(b"wrong-state-root");
    assert_ne!(wrong_sr, db.durable_head().block.state_root);
    assert!(
        StorageSlotFilter::load_from_file_bound(
            &sflt_path,
            uuid,
            disk_gen,
            root_ref,
            Some(wrong_sr),
        )
        .unwrap()
        .is_none()
    );

    // 3. Legacy v2 sidecar (`header[88..92] == 0`, like pre-existing mainnet `.sflt` files) MUST load!
    let mut legacy = raw;
    legacy[88..92].copy_from_slice(&0u32.to_le_bytes());
    let mut crc = crc32c::crc32c(&legacy[0..92]);
    crc = crc32c::crc32c_append(crc, &legacy[96..]);
    legacy[92..96].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(&legacy_path, &legacy).unwrap();
    assert!(
        db.load_storage_filter(&legacy_path).unwrap().is_some(),
        "legacy EDBSFLT2 sidecar with zero reserved tag MUST remain 100% backwards-compatible!"
    );

    db.shutdown().unwrap();
}

#[test]
fn protocol_anchor_m58_delta_leaf_overlay_and_lidx_policy_lock_ordering() {
    let leaf_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/leaf_dir.rs"))
            .expect("read src/leaf_dir.rs"),
    );
    let db_src = sanitize_rust_code(
        &std::fs::read_to_string(workspace_root().join("src/db.rs")).expect("read src/db.rs"),
    );

    // 1. PublishedLeafDir::lookup_live_key MUST enforce base <= dir.snapshot_gen() separately
    //    from delta <= bound_disk_gen AND exclude retired base leaves!
    let lookup_body = extract_fn_body(&leaf_src, "pub fn lookup_live_key(", "src/leaf_dir.rs");
    assert_ordered(
        &lookup_body,
        "pref.birth_generation <= self.dir.snapshot_gen()",
        "!self.retired.contains(pref.id as u32)",
        "PublishedLeafDir::lookup_live_key",
        "LeafDirAndHotBucketCoherence.tla (M58 base birth_gen vs retired check)",
    );
    assert_ordered(
        &lookup_body,
        "self.delta",
        "pref.birth_generation <= self.bound_disk_gen",
        "PublishedLeafDir::lookup_live_key",
        "LeafDirAndHotBucketCoherence.tla (M58 DeltaLeafOverlay bound_disk_gen bound)",
    );

    // 2. Cache `.lidx` upper_pin_cap right-sizing MUST record desire under pub_lock via
    //    `set_lidx_desired(...)` and apply shard eviction AFTER releasing pub_lock via
    //    `apply_lidx_policy()` (preventing pub_lock -> cache shard lock-order inversion!).
    for fn_sig in [
        "fn run_durable_checkpoint_locked(",
        "fn compact_underfilled_locked(",
    ] {
        let body = extract_fn_body(&db_src, fn_sig, "src/db.rs");
        assert_ordered(
            &body,
            "self.cache.set_lidx_desired(",
            "self.cache.apply_lidx_policy()",
            fn_sig,
            "M58-C3 lock-order invariant (set_lidx_desired under pub_lock, apply_lidx_policy after unlock)",
        );
    }
}

#[test]
fn protocol_anchor_block_journal_lock_taint_and_prune_ordering() {
    let root = workspace_root();
    let bj_src = sanitize_rust_code(
        &std::fs::read_to_string(root.join("src/block_journal.rs")).unwrap(),
    );
    let adapter_src = sanitize_rust_code(
        &std::fs::read_to_string(root.join("src/ethrex_adapter.rs")).unwrap(),
    );
    let spec = "BlockJournalCrashAndReorg.tla (PreconfirmedBlocksNeverLost + PruneNeverDropsUncheckpointedBlocks + MidFileBitRotFailsClosed)";

    // 1. open_writable_inner MUST acquire exclusive flock and verify inode BEFORE deleting `.tmp`,
    //    checking lineage, re-dirtying active ring pages, and syncing superblocks.
    let open_body = extract_fn_body(
        &bj_src,
        "fn open_writable_inner(",
        "src/block_journal.rs",
    );
    assert_ordered(
        &open_body,
        "lock_exclusive(&old_file)",
        "verify_locked_inode_matches_path(&old_file, path)",
        "BlockJournal::open_writable_inner",
        spec,
    );
    assert_ordered(
        &open_body,
        "verify_locked_inode_matches_path(&old_file, path)",
        "remove_file(&tmp_path)",
        "BlockJournal::open_writable_inner",
        spec,
    );
    assert_ordered(
        &open_body,
        "remove_file(&tmp_path)",
        "check_lineage(base_number, base_hash, &entries, block)",
        "BlockJournal::open_writable_inner",
        spec,
    );
    assert_ordered(
        &open_body,
        "check_lineage(base_number, base_hash, &entries, block)",
        "redirty_circular_arc(",
        "BlockJournal::open_writable_inner",
        spec,
    );
    assert_ordered(
        &open_body,
        "redirty_circular_arc(",
        "write_superblock_slot(&old_file",
        "BlockJournal::open_writable_inner",
        spec,
    );

    // 2. write_fresh_ring_file MUST use symlink-safe create_new(true) + O_NOFOLLOW + lock `.tmp`
    //    BEFORE `sync_all()` BEFORE `rename()` BEFORE `sync_parent_dir()`.
    let fresh_body = extract_fn_body(
        &bj_src,
        "fn write_fresh_ring_file(",
        "src/block_journal.rs",
    );
    assert_ordered(
        &fresh_body,
        ".create_new(true)",
        "lock_exclusive(&tmp_file)",
        "block_journal::write_fresh_ring_file",
        spec,
    );
    assert_ordered(
        &fresh_body,
        "lock_exclusive(&tmp_file)",
        "tmp_file.sync_all()",
        "block_journal::write_fresh_ring_file",
        spec,
    );
    assert_ordered(
        &fresh_body,
        "tmp_file.sync_all()",
        "std::fs::rename(",
        "block_journal::write_fresh_ring_file",
        spec,
    );
    assert_ordered(
        &fresh_body,
        "std::fs::rename(",
        "sync_parent_dir(",
        "block_journal::write_fresh_ring_file",
        spec,
    );

    // 2b. prune_through MUST verify lineage BEFORE flipping the alternating superblock + sync_data().
    let prune_body = extract_fn_body(&bj_src, "pub fn prune_through(", "src/block_journal.rs");
    assert_ordered(
        &prune_body,
        "verify_lineage_inner(&st, durable)",
        "write_superblock_slot(&st.file",
        "BlockJournal::prune_through",
        spec,
    );
    assert_ordered(
        &prune_body,
        "write_superblock_slot(&st.file",
        "st.file.sync_data()",
        "BlockJournal::prune_through",
        spec,
    );

    // 3. Per-record CRC32C and 64-bit Keccak header MAC MUST be keyed with `identity.db_uuid`.
    let crc_body = extract_fn_body(&bj_src, "fn record_crc32c(", "src/block_journal.rs");
    find_anchor(&crc_body, "identity.db_uuid", "block_journal::record_crc32c", spec);
    let mac_body = extract_fn_body(&bj_src, "fn record_header_mac(", "src/block_journal.rs");
    find_anchor(
        &mac_body,
        "identity.db_uuid",
        "block_journal::record_header_mac",
        spec,
    );
    find_anchor(
        &mac_body,
        "identity.genesis_hash",
        "block_journal::record_header_mac",
        spec,
    );

    // 4. commit_l2_block_inner & finish_l2_block_session_inner MUST pre-validate journal continuity
    //    AND parent state_root lineage BEFORE mutating Database and append AFTER.
    let commit_body = extract_fn_body(
        &adapter_src,
        "fn commit_l2_block_inner(",
        "src/ethrex_adapter.rs",
    );
    assert_ordered(
        &commit_body,
        "journal.validate_next_block(",
        "journal.verify_lineage(parent)",
        "EthrexStateStore::commit_l2_block_inner",
        spec,
    );
    assert_ordered(
        &commit_body,
        "journal.verify_lineage(parent)",
        "self.db.commit_flat_v2(",
        "EthrexStateStore::commit_l2_block_inner",
        spec,
    );
    assert_ordered(
        &commit_body,
        "self.db.commit_flat_v2(",
        "journal.append_block(",
        "EthrexStateStore::commit_l2_block_inner",
        spec,
    );

    let session_body = extract_fn_body(
        &adapter_src,
        "fn finish_l2_block_session_inner(",
        "src/ethrex_adapter.rs",
    );
    assert_ordered(
        &session_body,
        "journal.validate_next_block(",
        "journal.verify_lineage(parent)",
        "EthrexStateStore::finish_l2_block_session_inner",
        spec,
    );
    assert_ordered(
        &session_body,
        "journal.verify_lineage(parent)",
        "session.finish(",
        "EthrexStateStore::finish_l2_block_session_inner",
        spec,
    );
    assert_ordered(
        &session_body,
        "session.finish(",
        "journal.append_block(",
        "EthrexStateStore::finish_l2_block_session_inner",
        spec,
    );

    // 4b. append_block_inner & record_rollback MUST guard ring space BEFORE writing and taint fail-closed on sync_data() failure.
    let append_body = extract_fn_body(&bj_src, "fn append_block_inner(", "src/block_journal.rs");
    assert_ordered(
        &append_body,
        "self.ensure_ring_space(&mut st, rec_len)?",
        "write_aligned_record_at(&st.file",
        "BlockJournal::append_block_inner",
        spec,
    );
    assert_ordered(
        &append_body,
        "write_aligned_record_at(&st.file",
        "st.file.sync_data()",
        "BlockJournal::append_block_inner",
        spec,
    );
    let append_sync_tail = &append_body[find_anchor(
        &append_body,
        "st.file.sync_data()",
        "BlockJournal::append_block_inner",
        spec,
    )..];
    find_anchor(
        append_sync_tail,
        "self.tainted.store(true, Ordering::Release)",
        "BlockJournal::append_block_inner (post-sync_data taint)",
        spec,
    );
    let rec_rb_body = extract_fn_body(&bj_src, "pub fn record_rollback(", "src/block_journal.rs");
    let rb_sync_tail = &rec_rb_body[find_anchor(
        &rec_rb_body,
        "st.file.sync_data()",
        "BlockJournal::record_rollback",
        spec,
    )..];
    find_anchor(
        rb_sync_tail,
        "self.tainted.store(true, Ordering::Release)",
        "BlockJournal::record_rollback (post-sync_data taint)",
        spec,
    );

    // 5. rollback_l2 and rollback_l2_to_block MUST pre-validate journal rollback target AND
    //    durably persist `journal.record_rollback` BEFORE mutating `Database` overlays so a
    //    journal I/O fault can never leave DB rolled back while old blocks stay alive in the journal.
    let rb_depth_body = extract_fn_body(&adapter_src, "pub fn rollback_l2(", "src/ethrex_adapter.rs");
    assert_ordered(
        &rb_depth_body,
        "ReplayIncomplete",
        "journal.validate_rollback_target(",
        "EthrexStateStore::rollback_l2",
        spec,
    );
    assert_ordered(
        &rb_depth_body,
        "journal.validate_rollback_target(",
        "journal.record_rollback(",
        "EthrexStateStore::rollback_l2",
        spec,
    );
    assert_ordered(
        &rb_depth_body,
        "journal.record_rollback(",
        "self.db.rollback(depth)",
        "EthrexStateStore::rollback_l2",
        spec,
    );

    let rb_body = extract_fn_body(
        &adapter_src,
        "pub fn rollback_l2_to_block(",
        "src/ethrex_adapter.rs",
    );
    assert_ordered(
        &rb_body,
        "journal.validate_rollback_target(",
        "journal.record_rollback(",
        "EthrexStateStore::rollback_l2_to_block",
        spec,
    );
    assert_ordered(
        &rb_body,
        "journal.record_rollback(",
        "self.db.rollback_to_block(",
        "EthrexStateStore::rollback_l2_to_block",
        spec,
    );

    // 6. attach_block_journal MUST reject checkpoint_lag == 0 and verify lineage BEFORE rewriting/publishing handle.
    let attach_body = extract_fn_body(
        &adapter_src,
        "pub fn attach_block_journal(",
        "src/ethrex_adapter.rs",
    );
    assert_ordered(
        &attach_body,
        "UnsafeCheckpointLag",
        "BlockJournal::open_or_create_at_base_verified(",
        "EthrexStateStore::attach_block_journal",
        spec,
    );
    assert_ordered(
        &attach_body,
        "BlockJournal::open_or_create_at_base_verified(",
        "self.block_journal.store(Some(journal))",
        "EthrexStateStore::attach_block_journal",
        spec,
    );

    // 7. prune_block_journal (dual-RootPage safe) and checkpoint_through MUST serialize under `l2_op_lock`.
    let prune_adapter_body = extract_fn_body(
        &adapter_src,
        "pub fn prune_block_journal(",
        "src/ethrex_adapter.rs",
    );
    assert_ordered(
        &prune_adapter_body,
        "self.l2_op_lock.lock()",
        "journal.verify_lineage(durable)",
        "EthrexStateStore::prune_block_journal",
        spec,
    );
    assert_ordered(
        &prune_adapter_body,
        "journal.verify_lineage(durable)",
        "journal.prune_through(fallback)",
        "EthrexStateStore::prune_block_journal",
        spec,
    );
    let ckpt_adapter_body = extract_fn_body(
        &adapter_src,
        "pub fn checkpoint_through(",
        "src/ethrex_adapter.rs",
    );
    assert_ordered(
        &ckpt_adapter_body,
        "self.l2_op_lock.lock()",
        "self.db.seal_if_present(",
        "EthrexStateStore::checkpoint_through",
        spec,
    );
}
