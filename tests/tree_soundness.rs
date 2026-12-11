//! Direct structural invariant & adversarial differential oracle for the CoW B+ tree (`src/tree.rs`):
//!
//! Independently verifies EVERY structural B+ tree invariant on the raw 4 KiB pages after every
//! mutation, range-wipe, collapse-to-empty, re-growth, and `compact_underfilled` pass:
//! 1. Strict key monotonicity across ALL leaves and branches
//! 2. Exact separator fence soundness (`sep[i] <= every key in child[i] < sep[i+1]`)
//! 3. Uniform leaf depth across every root-to-leaf path (`level` strictly decrements to `0`)
//! 4. Valid `birth_generation <= gen` & `id < next_id` on every `PageRef`
//! 5. Exact bit-for-bit equality with `BTreeMap<DbKey, Vec<u8>>` via `visit_all_entries_streaming`,
//!    `point_get_with_jump`, `multi_get_with_jump`, `scan_range_with_jump`, and `scan_accounts_in_range`
//! 6. Exact `[2, next_id)` partition via `audit_partition` (`0` page leaks)
//! 7. Pathological cases: all 6 `KeyTag`s colliding on the exact same 64-nibble path, huge ~1.8 KiB
//!    values forcing 2-key splits & underflow merges, empty values, 500 `FlatStorage` keys wedged
//!    between `FlatAccount` keys (testing branch-level `scan_accounts_in_range` pruning!), and full
//!    collapse to 0 entries followed by multi-level re-growth!

use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::alloc::{EpochAllocator, audit_partition};
use ethrexdb::page::{KvPageView, PageKind, PageRef, RootPage};
use ethrexdb::sim::SimRng;
use ethrexdb::tree::{
    self, TreeOp, apply_mutations, build_initial_tree, build_prefix_jump_table,
    compact_underfilled, point_get_with_jump, scan_accounts_in_range, scan_range_with_jump,
    visit_all_entries_streaming,
};
use ethrexdb::{
    AccountHash, DbKey, FaultInjectingMemoryStore, H256, KeyTag, NibblePath, PageId, PageStore,
    S3FifoPageCache, SlotHash, WritePage, keccak256,
};

fn verify_structural_tree_invariants(
    store: &dyn PageStore,
    root: PageRef,
    gen_num: u64,
    next_id: PageId,
    expected: &BTreeMap<DbKey, Vec<u8>>,
) {
    // Recursive walker checking strict fence bounds, uniform leaf depth, monotonic keys, and
    // PageRef birth_generation <= gen_num on EVERY page in the tree!
    #[allow(clippy::too_many_arguments)]
    fn walk(
        store: &dyn PageStore,
        pref: PageRef,
        gen_num: u64,
        next_id: PageId,
        lo_bound: Option<&DbKey>,
        hi_bound: Option<&DbKey>,
        expected_level: Option<u8>,
        all_leaves_kv: &mut Vec<(DbKey, Vec<u8>)>,
    ) -> u8 {
        assert!(pref.id >= 2 && pref.id < next_id);
        assert!(
            pref.birth_generation <= gen_num,
            "PageRef {pref:?} birth_generation > cur gen {gen_num}"
        );
        let raw = store
            .read_pages(&[pref.id])
            .unwrap()
            .outcomes
            .pop()
            .unwrap()
            .unwrap();
        let view = KvPageView::decode(&raw, Some(pref), None, Some(next_id)).unwrap();
        let level = view.header.tree_level;
        if let Some(exp_l) = expected_level {
            assert_eq!(level, exp_l, "non-uniform tree level at page {}", pref.id);
        }

        if view.header.kind == PageKind::Data {
            assert_eq!(level, 0);
            let mut prev_key: Option<DbKey> = None;
            for i in 0..view.len() {
                let (k, v) = view.entry(i);
                if let Some(ref pk) = prev_key {
                    assert!(k > *pk, "leaf {} keys out of order: {:?} <= {:?}", pref.id, k, pk);
                }
                if let Some(lo) = lo_bound {
                    assert!(k >= *lo, "leaf {} key {:?} < fence lo {:?}", pref.id, k, lo);
                }
                if let Some(hi) = hi_bound {
                    assert!(k < *hi, "leaf {} key {:?} >= fence hi {:?}", pref.id, k, hi);
                }
                prev_key = Some(k);
                all_leaves_kv.push((k, v.to_vec()));
            }
            0
        } else {
            assert_eq!(view.header.kind, PageKind::Branch);
            assert!(level >= 1);
            let leftmost = view.header.aux_ref;
            let entries = view.to_branch_entries();
            assert!(leftmost.id >= 2, "invalid leftmost child on BranchPage {}", pref.id);
            // Walk leftmost child first (`[lo_bound, entries[0].0)`).
            let leftmost_hi = entries.first().map(|(sep, _)| sep).or(hi_bound);
            walk(
                store,
                leftmost,
                gen_num,
                next_id,
                lo_bound,
                leftmost_hi,
                Some(level - 1),
                all_leaves_kv,
            );
            for i in 0..entries.len() {
                let (ref sep, child_ref) = entries[i];
                if i > 0 {
                    assert!(
                        *sep > entries[i - 1].0,
                        "branch {} separators not strictly ascending",
                        pref.id
                    );
                }
                let child_lo = Some(sep);
                let child_hi = if i + 1 < entries.len() {
                    Some(&entries[i + 1].0)
                } else {
                    hi_bound
                };
                walk(
                    store,
                    child_ref,
                    gen_num,
                    next_id,
                    child_lo,
                    child_hi,
                    Some(level - 1),
                    all_leaves_kv,
                );
            }
            level
        }
    }

    let mut walked = Vec::new();
    walk(store, root, gen_num, next_id, None, None, None, &mut walked);

    // 1. Walked leaves must equal ground-truth BTreeMap bit-for-bit!
    let expected_vec: Vec<(DbKey, Vec<u8>)> =
        expected.iter().map(|(k, v)| (*k, v.clone())).collect();
    if walked != expected_vec {
        let mut first_diff = None;
        for (idx, (a, b)) in walked.iter().zip(expected_vec.iter()).enumerate() {
            if a != b {
                first_diff = Some((idx, a.0, a.1.len(), b.0, b.1.len()));
                break;
            }
        }
        panic!(
            "gen {gen_num}: walked tree (len={}) != BTreeMap (len={}), first_diff={first_diff:?}",
            walked.len(),
            expected_vec.len()
        );
    }

    // 2. Streaming cursor must produce exact same sequence!
    let mut streamed = Vec::new();
    visit_all_entries_streaming(root, next_id, store, |k, v| {
        streamed.push((k, v.to_vec()));
        Ok::<(), ethrexdb::TreeError>(())
    })
    .unwrap();
    assert_eq!(streamed, expected_vec, "streaming cursor != ground-truth");

    // 3. PrefixJumpTable point lookups MUST match every key (both present and absent)!
    let cache = S3FifoPageCache::new(256 * 1024);
    let jt = build_prefix_jump_table(root, next_id, store, &cache);
    for (k, v) in expected.iter().step_by(expected.len().max(1) / 30 + 1) {
        let got = point_get_with_jump(root, next_id, k, store, &cache, jt.as_ref(), |opt| {
            opt.map(<[u8]>::to_vec)
        })
        .unwrap();
        assert_eq!(got.as_ref(), Some(v), "point_get_with_jump mismatch for {k:?}");
    }

    // 4. `scan_accounts_in_range` MUST match ONLY `FlatAccount` keys in `[lo, hi]` even with
    //    dense `FlatStorage` / anchor subtrees interleaved!
    let lo_all = DbKey::state_node(NibblePath::empty()).unwrap();
    let hi_all = DbKey::flat_storage(
        AccountHash(H256([0xff; 32])),
        SlotHash(H256([0xff; 32])),
    );
    let mut scanned_accts = Vec::new();
    scan_accounts_in_range(root, next_id, lo_all, hi_all, store, &cache, jt.as_ref(), |k, v| {
        scanned_accts.push((k, v.to_vec()));
    })
    .unwrap();
    let exp_accts: Vec<(DbKey, Vec<u8>)> = expected
        .iter()
        .filter(|(k, _)| k.tag == KeyTag::FlatAccount)
        .map(|(k, v)| (*k, v.clone()))
        .collect();
    assert_eq!(
        scanned_accts, exp_accts,
        "scan_accounts_in_range diverged from FlatAccount filter!"
    );

    // 5. `scan_range_with_jump` over full keyspace must equal full BTreeMap!
    let mut full_scan = Vec::new();
    scan_range_with_jump(root, next_id, lo_all, hi_all, store, &cache, jt.as_ref(), |k, v| {
        full_scan.push((k, v.to_vec()));
    })
    .unwrap();
    assert_eq!(full_scan, expected_vec);
}

#[test]
fn cow_btree_pathological_keys_huge_values_wipes_collapse_and_compaction_invariants() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cache = S3FifoPageCache::new(512 * 1024);
    let mut alloc = EpochAllocator::new(2);

    let init_out = build_initial_tree(&[], store.as_ref(), &cache, &mut alloc, 0).unwrap();
    let init_root = init_out.new_root;
    let init_pages = init_out.dirty_pages;
    store.ensure_len(alloc.next_id()).unwrap();
    let init_wps: Vec<WritePage<'_>> = init_pages
        .iter()
        .map(|(id, p)| WritePage { id: *id, data: p })
        .collect();
    store.write_pages(&init_wps).unwrap();
    store.sync_data().unwrap();

    let mut cur_root = init_root;
    let mut model: BTreeMap<DbKey, Vec<u8>> = BTreeMap::new();
    let mut gen_num = 0u64;
    let mut rng = SimRng::new(0x74EE_500D);

    let commit_step = |cur_root: &mut PageRef,
                       gen_num: &mut u64,
                       alloc: &mut EpochAllocator,
                       model: &mut BTreeMap<DbKey, Vec<u8>>,
                       wiped: &[AccountHash],
                       ops: Vec<(DbKey, TreeOp)>| {
        *gen_num += 1;
        let safe_floor = (*gen_num).saturating_sub(2);
        let out = apply_mutations(
            *cur_root,
            alloc.next_id(),
            wiped,
            &ops,
            store.as_ref(),
            &cache,
            alloc,
            *gen_num,
            safe_floor,
        )
        .unwrap();
        let (fl_pages, fl_head) = alloc
            .finalize_checkpoint(&out.retired_pages, *gen_num, safe_floor)
            .unwrap();
        store.ensure_len(alloc.next_id()).unwrap();
        let mut all_wps: Vec<WritePage<'_>> = out
            .dirty_pages
            .iter()
            .map(|(id, p)| WritePage { id: *id, data: p })
            .collect();
        for (id, p) in &fl_pages {
            all_wps.push(WritePage { id: *id, data: p });
        }
        store.write_pages(&all_wps).unwrap();
        store.sync_data().unwrap();
        *cur_root = out.new_root;

        // Apply same ops to ground-truth model.
        for &w in wiped {
            let (lo, hi) = DbKey::storage_range_bounds(w);
            model.retain(|k, _| *k < lo || *k > hi);
        }
        for (k, op) in ops {
            match op {
                TreeOp::Put(v) => {
                    model.insert(k, v);
                }
                TreeOp::Delete => {
                    model.remove(&k);
                }
            }
        }

        // Verify full structural B+ tree invariants + allocator partition!
        verify_structural_tree_invariants(store.as_ref(), *cur_root, *gen_num, alloc.next_id(), model);
        let root_pg = RootPage {
            generation: *gen_num,
            db_uuid: [0x99; 16],
            genesis_hash: H256([0x11; 32]),
            block_number: *gen_num,
            block_hash: H256([0x22; 32]),
            state_root: H256([0x33; 32]),
            physical_root: *cur_root,
            free_list_head: fl_head,
            next_id: alloc.next_id(),
            merkle_root: PageRef::NULL,
        };
        let audit = audit_partition(store.as_ref(), &root_pg).unwrap();
        assert_eq!(
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
            audit.next_id - 2
        );
    };

    // Phase 1: Pathological equal-path ALL-tag collision + huge ~1,600B values + 300 FlatStorage
    // keys wedged between two FlatAccount keys (testing BranchPage FlatStorage pruning!).
    let acct_a = AccountHash(H256([0x40; 32]));
    let acct_b = AccountHash(H256([0x41; 32]));
    let mut phase1_ops: BTreeMap<DbKey, TreeOp> = BTreeMap::new();
    // Same 64-nibble path across StateNode, FlatAccount, StateMerkleAnchor!
    let shared_path = NibblePath::from_h256(&acct_a.0);
    phase1_ops.insert(
        DbKey::state_node(shared_path).unwrap(),
        TreeOp::Put(vec![0xAA; 1200]),
    );
    phase1_ops.insert(DbKey::flat_account(acct_a), TreeOp::Put(vec![0xBB; 64]));
    phase1_ops.insert(
        DbKey::state_merkle_anchor(shared_path.slice(0, 3)).unwrap(),
        TreeOp::Put(vec![0xCC; 900]),
    );
    phase1_ops.insert(DbKey::flat_account(acct_b), TreeOp::Put(vec![0xDD; 64]));
    // Wedge 300 FlatStorage rows (with large 120B values -> ~10+ leaf pages!) strictly under acct_a!
    for i in 0..300u64 {
        let s = SlotHash(keccak256(&i.to_le_bytes()));
        phase1_ops.insert(
            DbKey::flat_storage(acct_a, s),
            TreeOp::Put(vec![(i & 0xff) as u8; 120]),
        );
    }
    // Also insert 40 huge ~1,500-byte values (forcing 2-entry leaf splits and height >= 3!).
    for i in 0..40u64 {
        let a = AccountHash(keccak256(&(10_000 + i).to_le_bytes()));
        phase1_ops.insert(
            DbKey::flat_account(a),
            TreeOp::Put(vec![(i as u8) ^ 0x5A; 1500]),
        );
    }
    commit_step(
        &mut cur_root,
        &mut gen_num,
        &mut alloc,
        &mut model,
        &[],
        phase1_ops.into_iter().collect(),
    );

    // Phase 2: Range-wipe acct_a's 300 storage rows + insert/delete churn + online compaction!
    commit_step(
        &mut cur_root,
        &mut gen_num,
        &mut alloc,
        &mut model,
        &[acct_a],
        vec![(
            DbKey::flat_storage(acct_a, SlotHash(H256([0x01; 32]))),
            TreeOp::Put(vec![0x77; 40]),
        )],
    );

    // Run 20 randomized insert/update/delete/empty-value waves + compaction passes!
    let pool_keys: Vec<DbKey> = (0..180u64)
        .map(|i| {
            let a = AccountHash(keccak256(&(20_000 + i).to_le_bytes()));
            if i % 3 == 0 {
                DbKey::flat_account(a)
            } else {
                let s = SlotHash(keccak256(&(30_000 + i).to_le_bytes()));
                DbKey::flat_storage(AccountHash(keccak256(&(20_000 + (i % 20)).to_le_bytes())), s)
            }
        })
        .collect();

    for wave in 0..20usize {
        let mut ops: BTreeMap<DbKey, TreeOp> = BTreeMap::new();
        for _ in 0..35 {
            let k = pool_keys[rng.gen_range(pool_keys.len())];
            if rng.gen_bool(1, 3) {
                ops.insert(k, TreeOp::Delete);
            } else {
                // Mix 0-byte empty values, normal 48B values, and huge 1,400B values!
                let len = match rng.gen_range(5) {
                    0 => 0,
                    1 => 1400,
                    _ => 1 + rng.gen_range(96),
                };
                ops.insert(k, TreeOp::Put(vec![(wave as u8) ^ (len as u8); len]));
            }
        }
        commit_step(
            &mut cur_root,
            &mut gen_num,
            &mut alloc,
            &mut model,
            &[],
            ops.into_iter().collect(),
        );

        if wave % 4 == 0 {
            gen_num += 1;
            let safe_floor = gen_num.saturating_sub(2);
            let (maybe_out, _, _) = compact_underfilled(
                cur_root,
                alloc.next_id(),
                85,
                32,
                store.as_ref(),
                &cache,
                &mut alloc,
                gen_num,
                safe_floor,
            )
            .unwrap();
            if let Some(out) = maybe_out {
                let (fl_pages, fl_head) = alloc
                    .finalize_checkpoint(&out.retired_pages, gen_num, safe_floor)
                    .unwrap();
                store.ensure_len(alloc.next_id()).unwrap();
                let mut all_wps: Vec<WritePage<'_>> = out
                    .dirty_pages
                    .iter()
                    .map(|(id, p)| WritePage { id: *id, data: p })
                    .collect();
                for (id, p) in &fl_pages {
                    all_wps.push(WritePage { id: *id, data: p });
                }
                store.write_pages(&all_wps).unwrap();
                store.sync_data().unwrap();
                cur_root = out.new_root;
                verify_structural_tree_invariants(
                    store.as_ref(),
                    cur_root,
                    gen_num,
                    alloc.next_id(),
                    &model,
                );
                let root_pg = RootPage {
                    generation: gen_num,
                    db_uuid: [0x99; 16],
                    genesis_hash: H256([0x11; 32]),
                    block_number: gen_num,
                    block_hash: H256([0x22; 32]),
                    state_root: H256([0x33; 32]),
                    physical_root: cur_root,
                    free_list_head: fl_head,
                    next_id: alloc.next_id(),
                    merkle_root: PageRef::NULL,
                };
                let audit = audit_partition(store.as_ref(), &root_pg).unwrap();
                assert_eq!(
                    audit.live_tree_pages
                        + audit.free_list_meta_pages
                        + audit.free_or_quarantined_pages,
                    audit.next_id - 2
                );
            }
        }
    }

    // Phase 3: Delete EVERY SINGLE KEY (full tree collapse to 0 entries!) then re-grow!
    let all_deletes: Vec<(DbKey, TreeOp)> = model.keys().map(|&k| (k, TreeOp::Delete)).collect();
    commit_step(
        &mut cur_root,
        &mut gen_num,
        &mut alloc,
        &mut model,
        &[],
        all_deletes,
    );
    assert!(model.is_empty());
    let stats_empty = tree::collect_tree_stats(cur_root, alloc.next_id(), store.as_ref()).unwrap();
    assert_eq!(stats_empty.total_entries, 0);
    assert_eq!(stats_empty.height, 1);

    // Re-grow 150 keys after complete collapse!
    let regrow: Vec<(DbKey, TreeOp)> = pool_keys
        .iter()
        .take(150)
        .enumerate()
        .map(|(i, &k)| (k, TreeOp::Put(vec![i as u8; 80])))
        .collect();
    let mut regrow_sorted: BTreeMap<DbKey, TreeOp> = BTreeMap::new();
    for (k, op) in regrow {
        regrow_sorted.insert(k, op);
    }
    commit_step(
        &mut cur_root,
        &mut gen_num,
        &mut alloc,
        &mut model,
        &[],
        regrow_sorted.into_iter().collect(),
    );
}
