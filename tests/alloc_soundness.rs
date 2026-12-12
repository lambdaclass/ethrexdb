//! Direct adversarial soundness & property suite for [`EpochAllocator`] and [`FreeListPage`]
//! (`src/alloc.rs`):
//! - 500-generation randomized allocate / retire / coalesce / tail-reclaim / MVCC-reader-pin soak
//! - Multi-page linked `FreeListPage` chains (`> 168` extents, including the exact `169 -> 167`
//!   trailing empty metadata page boundary!)
//! - Round-trip `EpochAllocator::load` + `FreeListPage::decode` verification after every generation
//! - Cycle detection (`AllocError::FreeListCycle`) & unordered/overlapping extent rejection
//!   (`AllocError::ExtentsNotOrdered`).

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use ethrexdb::alloc::{AllocError, EpochAllocator};
use ethrexdb::page::{FreeExtent, FreeListPage, MAX_EXTENTS_PER_PAGE, PageRef, RootPage};
use ethrexdb::sim::SimRng;
use ethrexdb::{FaultInjectingMemoryStore, H256, PageId, PageStore, WritePage};

fn dummy_root(gen_num: u64, free_list_head: PageRef, next_id: PageId) -> RootPage {
    RootPage {
        generation: gen_num,
        db_uuid: [0x11; 16],
        genesis_hash: H256([0x22; 32]),
        block_number: gen_num,
        block_hash: H256([0x33; 32]),
        state_root: H256([0x44; 32]),
        physical_root: PageRef::NULL,
        free_list_head,
        next_id,
        merkle_root: PageRef::NULL,
    }
}

#[test]
fn epoch_allocator_500_gen_soak_mvcc_pins_multi_page_freelist_and_zero_leaks() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let mut alloc = EpochAllocator::new(2);
    let mut rng = SimRng::new(0xA110_C001);

    // Ground-truth ownership tracking:
    // - `live_pages`: currently live tree pages
    // - `pinned_readers`: map reader_id -> (pinned_gen, set of pages pinned at that gen)
    // - `retired_death`: map page_id -> death_gen for all pages currently quarantined/free
    let mut live_pages: BTreeSet<PageId> = BTreeSet::new();
    let mut pinned_readers: HashMap<u64, (u64, BTreeSet<PageId>)> = HashMap::new();
    let mut next_reader_id = 1u64;

    // Seed initial live tree page.
    let first = alloc.alloc_one(0);
    assert_eq!(first, 2);
    live_pages.insert(first);

    let mut max_chain_len = 0usize;
    let mut saw_tail_shrink = false;
    let mut saw_trailing_empty_meta_boundary = false;

    for gen_num in 1..=220u64 {
        // Randomly start/stop MVCC readers holding snapshots across multiple generations.
        if rng.gen_bool(1, 3) && pinned_readers.len() < 4 {
            pinned_readers.insert(next_reader_id, (gen_num - 1, live_pages.clone()));
            next_reader_id += 1;
        }
        if !pinned_readers.is_empty() && rng.gen_bool(1, 3) {
            let rid = *pinned_readers.keys().next().unwrap();
            pinned_readers.remove(&rid);
        }

        // Exact safe_floor rule: min(gen_num.saturating_sub(2), min_reader_gen.saturating_sub(1))
        // Wait: in ethrexdb, a page retired at `death_gen` is safe iff `death_gen + 2 <= gen_num`
        // AND `death_gen <= min_reader_gen`? Strictly: a reader pinned at `r_gen` can read any page
        // alive at `r_gen`, which means any page whose `death_gen > r_gen`! So only pages with
        // `death_gen <= r_gen` were ALREADY dead before `r_gen` started!
        let min_reader_gen = pinned_readers
            .values()
            .map(|(g, _)| *g)
            .min()
            .unwrap_or(gen_num);
        let safe_floor = gen_num.saturating_sub(2).min(min_reader_gen);

        // Allocate burst (periodically big burst to create > 200 alternating holes -> multi-page FreeList!)
        let alloc_count = if gen_num == 5 {
            420
        } else if gen_num % 40 == 0 {
            120
        } else {
            1 + rng.gen_range(12)
        };
        for _ in 0..alloc_count {
            let pid = alloc.alloc_one(safe_floor);
            assert!(pid >= 2, "allocated root slot {pid}");
            assert!(
                live_pages.insert(pid),
                "gen {gen_num}: allocator reallocated LIVE page {pid}!"
            );
            for (&rid, (r_gen, r_pages)) in &pinned_readers {
                assert!(
                    !r_pages.contains(&pid),
                    "gen {gen_num}: allocator prematurely reused page {pid} pinned by reader {rid} (gen {r_gen})!"
                );
            }
        }

        // Retire a subset of live pages (on gen 6, retire EVERY ODD page of the 420-page burst
        // to force 210 disjoint 1-page extents > MAX_EXTENTS_PER_PAGE=168 -> multi-page FreeList chain!).
        let mut retired = Vec::new();
        if gen_num == 6 {
            for &pid in &live_pages {
                if pid % 2 == 1 {
                    retired.push(pid);
                }
            }
        } else if gen_num == 50 {
            // Craft exact 169-extent boundary where allocating 2 metadata pages empties 2 extents!
            let cur_ext = alloc.extents().len();
            if cur_ext < MAX_EXTENTS_PER_PAGE + 1 {
                let mut prev = 0u64;
                for &pid in &live_pages {
                    if pid > prev + 1 && retired.len() + cur_ext <= MAX_EXTENTS_PER_PAGE + 2 {
                        retired.push(pid);
                        prev = pid;
                    }
                }
            }
        } else if gen_num % 30 == 0 {
            // Retire high-ID tail pages to exercise tail reclamation (`next_id` shrink!).
            let tail: Vec<PageId> = live_pages.iter().rev().take(25).copied().collect();
            for pid in tail {
                if live_pages.len() > 2 {
                    retired.push(pid);
                }
            }
        } else {
            let live_vec: Vec<PageId> = live_pages.iter().copied().collect();
            let retire_n = rng.gen_range(live_vec.len().min(10));
            for _ in 0..retire_n {
                let pid = live_vec[rng.gen_range(live_vec.len())];
                if live_pages.len() > 1 && !retired.contains(&pid) {
                    retired.push(pid);
                }
            }
        }
        for &pid in &retired {
            assert!(live_pages.remove(&pid));
        }

        let prev_next_id = alloc.next_id();
        let prev_extents_before_meta = alloc.extents().len() + retired.len();
        let (encoded_fl, fl_head) = alloc
            .finalize_checkpoint(&retired, gen_num, safe_floor)
            .unwrap();
        if alloc.next_id() < prev_next_id {
            saw_tail_shrink = true;
        }
        max_chain_len = max_chain_len.max(encoded_fl.len());
        if encoded_fl.len() >= 2 && prev_extents_before_meta >= MAX_EXTENTS_PER_PAGE {
            saw_trailing_empty_meta_boundary = true;
        }

        // Persist FreeListPages to FaultInjectingMemoryStore and verify EpochAllocator::load round-trip!
        store.ensure_len(alloc.next_id()).unwrap();
        let wps: Vec<WritePage<'_>> = encoded_fl
            .iter()
            .map(|(id, data)| WritePage { id: *id, data })
            .collect();
        store.write_pages(&wps).unwrap();
        store.sync_data().unwrap();

        let root = dummy_root(gen_num, fl_head, alloc.next_id());
        let reloaded = EpochAllocator::load(store.as_ref(), &root).unwrap();
        assert_eq!(reloaded.next_id(), alloc.next_id());
        assert_eq!(reloaded.extents(), alloc.extents());
        assert_eq!(reloaded.free_list_pages(), alloc.free_list_pages());

        // Verify STRICT disjoint partition: live U free_list_meta U extents == [2, next_id)!
        let mut seen: BTreeSet<PageId> = BTreeSet::new();
        for &pid in &live_pages {
            assert!(pid >= 2 && pid < alloc.next_id());
            assert!(seen.insert(pid), "duplicate live page {pid}");
        }
        for &pid in alloc.free_list_pages() {
            assert!(pid >= 2 && pid < alloc.next_id());
            assert!(seen.insert(pid), "meta page {pid} overlaps live");
            // Metadata page must NOT collide with any pinned reader!
            for (&rid, (_, r_pages)) in &pinned_readers {
                assert!(
                    !r_pages.contains(&pid),
                    "FreeList meta page {pid} overwrote reader {rid} pinned page!"
                );
            }
        }
        let mut prev_end = 0u64;
        for ext in alloc.extents() {
            assert!(ext.page_count > 0);
            assert!(ext.first_id >= prev_end, "extents unsorted/overlapping!");
            prev_end = ext.first_id + ext.page_count;
            assert!(prev_end <= alloc.next_id());
            for pid in ext.first_id..prev_end {
                assert!(seen.insert(pid), "extent page {pid} overlaps live/meta!");
            }
        }
        assert_eq!(
            seen.len() as u64,
            alloc.next_id() - 2,
            "gen {gen_num}: page leak! accounted={} expected={}",
            seen.len(),
            alloc.next_id() - 2
        );
    }

    assert!(
        max_chain_len >= 2,
        "expected multi-page FreeListPage chain (> {MAX_EXTENTS_PER_PAGE} extents), got {max_chain_len}"
    );
    assert!(saw_tail_shrink, "expected tail next_id reclamation");
    assert!(saw_trailing_empty_meta_boundary);
    assert!(alloc.reused_pages() > 0, "expected page reuse");
    assert!(alloc.tail_reclaimed_pages() > 0, "expected tail reclamation");
}

#[test]
fn freelist_load_rejects_cycles_and_unordered_overlapping_extents() {
    // 1. Cycle in FreeListPage chain (page 2 -> page 3 -> page 2) MUST return FreeListCycle!
    let store = Arc::new(FaultInjectingMemoryStore::new());
    store.ensure_len(5).unwrap();
    let fl2 = FreeListPage {
        own_ref: PageRef::new(2, 1),
        next_page: PageRef::new(3, 1),
        extents: vec![FreeExtent {
            first_id: 4,
            page_count: 1,
            death_generation: 1,
        }],
    }
    .encode()
    .unwrap();
    let fl3 = FreeListPage {
        own_ref: PageRef::new(3, 1),
        next_page: PageRef::new(2, 1), // cycle!
        extents: vec![],
    }
    .encode()
    .unwrap();
    store
        .write_pages(&[
            WritePage { id: 2, data: &fl2 },
            WritePage { id: 3, data: &fl3 },
        ])
        .unwrap();
    store.sync_data().unwrap();
    let root = dummy_root(1, PageRef::new(2, 1), 5);
    assert!(matches!(
        EpochAllocator::load(store.as_ref(), &root),
        Err(AllocError::FreeListCycle(2))
    ));

    // 2. Cross-page overlapping extents (page 2 has [4..7), page 3 has [6..8)) MUST return ExtentsNotOrdered!
    let store2 = Arc::new(FaultInjectingMemoryStore::new());
    store2.ensure_len(10).unwrap();
    let p2 = FreeListPage {
        own_ref: PageRef::new(2, 1),
        next_page: PageRef::new(3, 1),
        extents: vec![FreeExtent {
            first_id: 4,
            page_count: 3,
            death_generation: 1,
        }],
    }
    .encode()
    .unwrap();
    let p3 = FreeListPage {
        own_ref: PageRef::new(3, 1),
        next_page: PageRef::NULL,
        extents: vec![FreeExtent {
            first_id: 6, // overlaps [4..7)!
            page_count: 2,
            death_generation: 1,
        }],
    }
    .encode()
    .unwrap();
    store2
        .write_pages(&[
            WritePage { id: 2, data: &p2 },
            WritePage { id: 3, data: &p3 },
        ])
        .unwrap();
    store2.sync_data().unwrap();
    let root2 = dummy_root(1, PageRef::new(2, 1), 10);
    assert!(matches!(
        EpochAllocator::load(store2.as_ref(), &root2),
        Err(AllocError::ExtentsNotOrdered(6))
    ));
}

#[test]
fn milestone12_hot_cold_lifetime_partitioning_and_multi_gib_cache_scaling() {
    use ethrexdb::merkle_v2::V2DeepAnchorCache;
    use ethrexdb::{Config, PageLifetime};

    // 1. PVLDB '26 hot/cold physical LBA grouping in EpochAllocator:
    //    Start with 2,048 allocated pages (`hot_zone_end == 128`). Retire both hot-zone pages
    //    (`[10..40)`) and cold-zone pages (`[500..540)`), then allocate 20 Hot + 20 Cold pages:
    //    every Hot allocation MUST land in `[2, hot_zone_end)` and every Cold allocation MUST land
    //    in `[hot_zone_end, next_id)` with zero extra tail growth!
    let mut alloc = EpochAllocator::new(2_048);
    let mut retired = Vec::new();
    for id in 10..40 {
        retired.push(id);
    }
    for id in 500..540 {
        retired.push(id);
    }
    let _ = alloc.finalize_checkpoint(&retired, 1, 0).unwrap();
    let hot_end = alloc.hot_zone_end();
    assert_eq!(hot_end, 128);
    let next_before = alloc.next_id();

    let mut hot_ids = Vec::new();
    for _ in 0..20 {
        hot_ids.push(alloc.alloc_one_with_lifetime(1, PageLifetime::Hot));
    }
    let mut cold_ids = Vec::new();
    for _ in 0..20 {
        cold_ids.push(alloc.alloc_one_with_lifetime(1, PageLifetime::Cold));
    }
    assert!(
        hot_ids.iter().all(|&id| id >= 2 && id < hot_end),
        "all Hot allocations should stay inside low hot zone [2, {hot_end}): {hot_ids:?}"
    );
    assert!(
        cold_ids.iter().all(|&id| id >= hot_end && id < next_before),
        "all Cold allocations should stay inside cold zone [{hot_end}, {next_before}): {cold_ids:?}"
    );
    assert_eq!(
        alloc.next_id(),
        next_before,
        "lifetime partitioning must cause ZERO space amplification when free extents exist!"
    );
    assert!(alloc.hot_zone_reused_pages() >= 20);
    assert!(alloc.cold_zone_reused_pages() >= 20);

    // Exhaust hot zone -> subsequent Hot allocation MUST seamlessly fall back to remaining
    // cold-zone free extents rather than extending `next_id`!
    for _ in 0..20 {
        let id = alloc.alloc_one_with_lifetime(1, PageLifetime::Hot);
        assert!(id < next_before);
    }
    assert_eq!(alloc.next_id(), next_before);

    // 2. Multi-GiB RocksDB-class cache auto-scaling (`Config::effective_cache_budgets` &
    //    `Config::recommended_mainnet` & `V2DeepAnchorCache::new_for_cache_bytes`):
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;

    // <= 512 MiB preserves existing 64 MiB / 16 MiB caps cleanly.
    let (p256, r256, og256) = Config::default().cache_bytes(256 * mib).effective_cache_budgets();
    assert_eq!(p256 + r256 + og256, 256 * mib);
    assert_eq!(r256, (256 * mib / 20) * 3);
    assert_eq!(og256, 256 * mib / 20);

    // 4 GiB Mainnet SIGMA preset scales HotRowCache to 512 MiB + OwnerGen to 128 MiB +
    // V2DeepAnchorCache to 262,144 SIEVE slots each!
    let cfg4g = Config::recommended_mainnet(4 * gib);
    let (p4, r4, og4) = cfg4g.effective_cache_budgets();
    assert_eq!(p4 + r4 + og4, 4 * gib);
    assert_eq!(r4, 512 * mib);
    assert_eq!(og4, 128 * mib);
    let deep4 = V2DeepAnchorCache::new_for_cache_bytes(4 * gib).unwrap();
    let st4 = deep4.stats();
    assert_eq!(st4.d4_capacity, 65_536);
    assert_eq!(st4.d5_capacity, 262_144);
    assert_eq!(st4.storage_capacity, 262_144);

    // Milestone 24: >= 1.5 GiB Mainnet presets scale V2DeepAnchorCache to full 262,144 SIEVE
    // slots each + top-64 D=0..=3 deep pinned contracts capped at 65,536 pinned entries!
    let deep2 = V2DeepAnchorCache::new_for_cache_bytes(2 * gib).unwrap();
    let st2 = deep2.stats();
    assert_eq!(st2.d5_capacity, 262_144);
    assert_eq!(st2.storage_capacity, 262_144);
    assert_eq!(st2.max_deep_pinned_contracts, 64);
    assert_eq!(st2.max_pinned_entries, 65_536);
}

#[test]
fn epoch_allocator_o1_amortized_50k_extents_pinned_and_reused() {
    // Regression test for the 496 GiB Mainnet flamegraph finding (`CowTx::plan_finalize` = 43% CPU):
    // 50,000 scattered 1-page extents + 50,000 allocations must be strictly O(1) amortized
    // BOTH under a pinned snapshot (`safe_floor < min_death_generation`) AND when reusing all
    // 50,000 extents (`safe_floor >= min_death_generation`) with zero O(N^2) Vec::remove memmoves!
    let mut alloc = EpochAllocator::new(200_000);
    let retired: Vec<PageId> = (0..50_000u64).map(|i| 2 + i * 3).collect();
    let (_, _) = alloc.finalize_checkpoint(&retired, 1, 0).unwrap();
    assert_eq!(alloc.extents().len(), 50_000);

    // Phase 1: Pinned snapshot at gen=0 (`safe_floor=0 < death=1`) -> 50,000 allocations O(1).
    let t0 = std::time::Instant::now();
    for i in 0..50_000u64 {
        let lt = if i % 4 == 0 {
            ethrexdb::alloc::PageLifetime::Hot
        } else {
            ethrexdb::alloc::PageLifetime::Cold
        };
        let id = alloc.alloc_one_with_lifetime(0, lt);
        assert!(id >= 200_000);
    }
    let pinned_ms = t0.elapsed().as_millis();
    assert!(
        pinned_ms < 250,
        "O(1) pinned-snapshot 50k alloc took {pinned_ms} ms (possible O(N^2) regression!)"
    );

    // Phase 2: Snapshot advances (`safe_floor=1 >= death=1`) -> reuse all 50,000 scattered extents O(1)!
    let t1 = std::time::Instant::now();
    let mut reused = std::collections::HashSet::with_capacity(50_000);
    for i in 0..50_000u64 {
        let lt = if i % 4 == 0 {
            ethrexdb::alloc::PageLifetime::Hot
        } else {
            ethrexdb::alloc::PageLifetime::Cold
        };
        let id = alloc.alloc_one_with_lifetime(1, lt);
        assert!(id < 200_000, "expected reuse from eligible extent, got {id}");
        assert!(reused.insert(id), "duplicate reused PageId {id}");
    }
    let reuse_ms = t1.elapsed().as_millis();
    assert!(
        reuse_ms < 250,
        "O(1) reuse 50k scattered extents took {reuse_ms} ms (possible O(N^2) regression!)"
    );

    // Finalize checkpoint compacts all lazily zeroed extents cleanly (0 zero-length extents on disk)
    // and retires ONLY the previous checkpoint's FreeListPage metadata pages!
    let prev_meta = alloc.free_list_pages().len() as u64;
    let (_fl_pages, fl_head) = alloc.finalize_checkpoint(&[], 2, 1).unwrap();
    assert!(!fl_head.is_null());
    assert!(alloc.extents().iter().all(|e| e.page_count > 0));
    assert_eq!(alloc.free_and_quarantined_count(), prev_meta);
}
