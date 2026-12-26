# Merkle and checkpoint verification

The Rust checks live in the standalone soundness crate. Only the optional `soundness-test-hooks` feature adds the test controls to EthrexDB. Production page layout, cache policy, and the 88% default leaf fill are unchanged.

## Reproduce

Run from the repository root. The replay uses Java 21 and the same TLC v1.8.0 jar as CI. Set `JAVA_BIN` and `TLA2TOOLS_JAR` if the tools are outside the default locations. The separate proof job uses Lean 4.32.1 with no packages. Set `LEAN_BIN` to point at that binary if needed.

```sh
cargo test --release --locked --manifest-path soundness/Cargo.toml \
  --test merkle_plans --test checkpoint_power -- --nocapture
./soundness/tla_refinement/replay.sh
./soundness/proofs/check.sh
```

The first two commands are included in `./soundness/verify.sh`. The Lean job runs independently in CI so the Rust build and local simulation suite remain usable without Lean.

## Differential Merkle execution

[The test](tests/merkle_plans.rs) applies the same final writes to the same pinned parent using four plans. They keep the contract whole, limit splitting to depth two, allow the ordinary adaptive split, or reuse a speculative session with late changes. The first two controls operate on one commit. The speculative case waits on the shard's result and condition variable. A timeout fails the test. The fixture verifies split and reuse counts to catch an unexpected fallback.

Five prefixes give 32 combinations of altered values. Each prefix gets 31, 32, 33 or 64 writes, for 128 write sets and 512 commits. After each commit the test compares the state and storage roots, account and selected present and absent slots against a map using the standalone Yellow Paper trie and RLP encoder. The production proof verifier checks the proof paths. Each case rolls back and checks both the old reader and a fresh view. A separate case covers a wipe, a speculative-only deletion, a missing prediction and a branch collapsing to one leaf before checkpoint and reopen.

The [dependency-driven scheduler](../docs/merkle-skew.md#dependency-driven-state-hashing) also runs against the independent trie with the switch off, on and on with a stale prediction. The test checks exact completion counts, proofs, a shared bucket, a bucket with a split contract, and another with a resolved edit. A second update against the uncheckpointed parent covers a wipe, a slot deletion and an account tombstone before checkpoint and recovery.

The two encoders share the Keccak library. Proof verification is not independent. These cases exercise the depth-three path even if replay traffic never triggers it.

## Write preconditions and crash histories

[CheckedStore](tests/checkpoint_power.rs) wraps real synchronous v6 checkpoints on the fault-injecting memory store. It records the pages read by the allocator audit of the active root, checks the count against live tree and free-list metadata pages, and rejects writes to them. Publication must target the other slot after a successful first sync. Before forwarding the root write it checks generation, database identity, target block, file bounds and a complete partition audit using stable media alone. The second sync must precede truncation, which must respect both roots. Recovery may re-dirty identical root bytes. Negative tests exercise invalid write sequences and failures at both barriers.

The crash test enumerates two operations from grow, collapse, wipe and change, with a pending update, rollback or checkpoint between them. The 48 histories exercise 64 checkpoints. Reopen checks follow recorded length, write and sync events and post-truncation media. The test samples ordinary pending sectors deterministically. It tries every prefix length of the 208-byte root header at one publication and selected lengths at the others. It checks the exact expected block, trie root, slot contents and allocator partition. Selected recovered images also have to accept a new durable commit.

[The Lean proof](proofs/Checkpoint.lean) establishes preservation of an active root under an arbitrary finite sequence of writes outside its required pages. Given stable candidate dependencies and a protected active slot, publication can recover the old or new complete image. After successful publication, truncating beyond both roots' bounds preserves both. The checker requires the three entry theorems to report no axioms.

The proof assumes the declared dependency sets are complete, a successful sync persists the relevant bytes, and a torn header cannot decode as a different newer root. It does not verify CRC collision resistance, the Rust allocator, the OS, or actual device behavior. The runtime tests connect the contract to concrete operations on bounded examples. They do not prove Rust refinement. Concurrent compaction, arbitrary corruption and all possible sector subsets lie outside this experiment.

## Live trace validation

[The Rust test](tests/m58_refinement_trace.rs) exports its main execution after the initial leaf directory build to match M58's starting state. The post-barrier crash on a separate cloned device remains a separate Rust witness. The export assigns fork numbers to distinct full block identities at each height, preserving equality through rollback and promotion.

[The replay](tla_refinement/LiveTrace.tla) requires a path through the original M58 initial predicate and transition relation. Each step must also satisfy its named action and the next observation. The observation contains disk generation, durable identity, the overlay parent and child identities, rollback floor, in-flight prefix length, directory attachment and generations, reader count and crash state. TLC searches for unobserved bucket values and page assignments. The script requires a complete witness for all 25 observations, then checks that changing the checkpoint length, recovery action or promoted fork removes every complete witness. A TLC invocation error fails the run even for a negative case.

This is a finite trace conformance check. It does not establish general liveness or correctness for every interleaving. The existing exhaustive model runs remain separate.

## History checks

[The v6 histories](tests/support/histories.rs) add a single-writer linearizability check around four commits and four conditional rollbacks. Each history includes two concurrent readers, reads before and after the change, and an earlier pinned view. With a single change there must be an instant inside its interval after every old read began and before every new read ended. Three inconsistent histories test the checker. This covers snapshot acquisition for one transition at a time.

The progress test generates 12 seeded workloads and replays each under three configurations. Each run injects nine pre-publication failures followed by three fault-free commits. The test requires the first checkpoint retry after each repair to succeed without restarting the writer. It compares the complete sequence of observed head identities, selected slots and durable receipts across configurations, then verifies recovery and further progress. The 120-second watchdog limits the whole test. The [roadmap](ROADMAP.md#database-testing-priorities) tracks broader coverage.

## Kani Rust MIR proofs (S7)

Code-level bounded model checking via [Kani](https://model-checking.github.io/kani/) (`kani-verifier 0.68.0`, CBMC `6.11.0`, CaDiCaL SAT solver) directly verifies compiled Rust MIR across EthrexDB's bit-level framing, parsing, binary-search, and allocator modules under `#[cfg(kani)]` (zero runtime overhead, zero new dependencies, zero `unsafe`).

```sh
./scripts/verify_kani.sh                  # All 43 harnesses (enforces >= 43 PASS, 0 FAIL)
./scripts/verify_kani.sh --planted-check  # Negative check: kills 2 planted overflow bugs
```

### Verified harness coverage (43 harnesses)

- **RootPage, 4 KiB page framing, CRC32C & validators ([`src/page.rs`](../src/page.rs), 11 harnesses):**
  - `kani_crc32c_sw_single_bit_flip`: exact GF(2) Castagnoli CRC32C (`crc32c_sw`, cross-checked against hardware `crc32c::crc32c` on 8 sample lengths `0..=4096 B` by unit test `kani_crc32c_sw_matches_hardware_crc32c_bit_for_bit`) detects every single-bit flip across all $2^{64}$ 8-byte messages and all 64 bit positions.
  - `kani_pageref_encode_decode_roundtrip` and `kani_free_extent_end_id_no_silent_overflow`: proves 16-byte `PageRef` and 12-byte 48-bit `PageRef` encode/decode have zero silent wraparound across all $2^{128}$ pairs, and `FreeExtent::end_id()` matches exact `u128` arithmetic.
  - `kani_is_all_zero_fast_exact_equivalence` and `kani_fast_cmp_equal_len_bytes_and_packed_nibbles_equivalence`: proves word-chunked `is_all_zero_fast` (lengths `{0, 7, 8, 15, 32, 40, 41}` covering all 32B/8B/tail regimes), `fast_cmp_equal_len_bytes` (lengths `{0..=8, 16, 21}` covering all remainder classes `0..=7` plus multi-chunk loops), and `cmp_packed_nibbles` (odd & even lengths `0..=10` nibbles) match naive byte/nibble references.
  - `kani_root_page_roundtrip_all_formats` and `kani_root_page_decode_malformed_never_panics`: proves `RootPage` v1–v6 structural field round-trip (with constant checksum stub) and panic/OOB-freedom across arbitrary 208-byte headers + tail padding byte.
  - `kani_ordinary_header_and_kv_view_malformed_never_panics` (`<= 4` entries, bytes `0..256` symbolic with remaining bytes zeroed), `kani_validate_legacy_kv_malformed_never_panics` (exact 2-cell legacy `Data`/`Branch` pages, bytes `0..160` and `PAGE_SIZE-96..PAGE_SIZE` symbolic with intervening bytes zeroed), `kani_validate_branch_v3_malformed_never_panics` (`<= 2`-cell compact `BranchV3` pages, bytes `0..160` and `PAGE_SIZE-96..PAGE_SIZE` symbolic with intervening bytes zeroed), and `kani_varint_u64_roundtrip_and_v5_value_bounds` (all $2^{64}$ LEB128 varints + malformed `0..=12 B` varint/v5 values).
- **`.lidx` leaf directory search, framing & retirement ([`src/leaf_dir.rs`](../src/leaf_dir.rs), 5 harnesses):** `kani_partition_point_mid32_linear_equivalence` (`len <= 8` linear scan), `kani_partition_point_mid32_gallop_equivalence` (20-entry interpolation + upward/downward exponential gallop reaching both the `<= 8` linear tail and the `hi - lo > 8` `partition_point` binary-search refinement, verified via `kani::cover!`; the `len >= 512` 2-level coarse-bin interpolation branch lies above this bounded size), `kani_fast_cmp_32_exact_equivalence`, `kani_lidx_header_and_file_len_bounds`, and `kani_retired_leaf_set_bit_indexing_and_guards`.
- **`CodeSlab` framing & Castagnoli CRC32C ([`src/code_slab.rs`](../src/code_slab.rs), 4 harnesses):** `kani_code_slab_data_header_roundtrip_and_bitflip` (32-bit Castagnoli CRC32C bit-flip rejection across all 512 bits of the 64-byte header), `kani_code_slab_data_header_malformed_never_panics` (nondeterministic CRC stub), `kani_code_slab_record_header_bounds`, and `kani_code_slab_index_header_and_entry_bounds`.
- **`CodeSlab` writer state ([`src/code_slab.rs`](../src/code_slab.rs), 3 harnesses):** `kani_code_slab_append_keeps_the_writer_consistent` and `kani_code_slab_save_keeps_the_writer_consistent` run the production `append`, `trim_to_write_offset` and `roll_back_append` over a file whose every operation may fail. From any consistent state, one step leaves a writer that is tainted, or whose file ends at `write_offset` and which counts as clean only when every record is synced and covered by the last saved index. By induction no sequence of appends and saves lets a dirty or tainted writer skip a save. `kani_code_slab_taint_refuses_every_write` covers the entry check. The second harness runs the production `sync_data` too, but restates the dirty flag and the order of the steps, since `sync_and_save_index` itself needs real files; the drift guard locks that order in the source.
- **Prepared proofs ([`src/merkle_v2.rs`](../src/merkle_v2.rs), [`src/db.rs`](../src/db.rs), 2 harnesses):** `kani_upper_branch_index_in_range_and_injective` (all 273 upper branch nodes) and `kani_dedup_slots_scatter_preserves_every_request` (every pattern of repeats in `0..=6` slots, on the pairwise path used up to 16 slots).
- **Overlay accounting ([`src/ring.rs`](../src/ring.rs), 2 harnesses):** `kani_overlay_byte_sums_never_wrap` (four overlays and one more of any size, against exact `u128` sums and any budget, `usize::MAX` included) and `kani_ring_window_keeps_floor_within_tip` (any three appends, rollbacks and checkpoints from any window).
- **RLP, `SlimAccount`, `NodeValue`, & HP compact codecs ([`src/codec.rs`](../src/codec.rs), 9 harnesses):** `kani_rlp_u64_roundtrip` (all $2^{64}$ `u64`s), `kani_rlp_u256_stack_roundtrip` (all $2^{256}$ `U256`s), `kani_account_state_encode_rlp_stack_framing` (4 RLP length regimes + symbolic 64-byte hashes), `kani_rlp_decode_primitives_malformed_never_panics` (`0..=10 B` malformed inputs across all 6 RLP primitive decoders), `kani_account_state_slim_v6_flags_and_decode_invariants` (including explicit `EMPTY_TRIE_HASH` & `EMPTY_KECCAK_HASH` rejection), `kani_account_state_slim_malformed_never_panics`, `kani_node_value_decode_rlp_fast_malformed_never_panics`, `kani_hp_compact_roundtrip` (`0..=3` nibbles), and `kani_hp_compact_malformed_never_panics` (`0..=6 B`).
- **Epoch allocator & key encodings ([`src/alloc.rs`](../src/alloc.rs), [`src/key.rs`](../src/key.rs), 3 harnesses):** `kani_epoch_allocator_quarantine_and_page_conservation` (2 bounded free extents), `kani_compact_anchor_prefix_bijection`, and `kani_nibble_path_packed_and_slice_equivalence`.
- **L2 `BlockJournal` superblock & ring R2 geometry ([`src/block_journal.rs`](../src/block_journal.rs), 4 harnesses):** `kani_block_journal_aligned_record_len_and_4k_align_no_overflow`, `kani_block_journal_superblock_roundtrip`, `kani_block_journal_superblock_malformed_never_panics`, and `kani_block_journal_ring_r2_guard_and_wrap_geometry`.

### Real bugs caught during S7 verification

1. **`src/page.rs` (`KvPageView::compute_v5_layout` subtract underflow):** Kani immediately discovered `attempt to subtract with overflow` on `(64 - prefix_len).div_ceil(2)` when `kind == DataV5`, `owner_count in 1..=254`, and `prefix_nibbles > 64`. Fixed fail-closed with `if owner_count > 0 && prefix_len > 60 { return Err(PageError::InvalidPrefixLen(header.prefix_nibbles)); }`, regression-tested by `from_verified_cached_rejects_v5_owner_dict_with_prefix_gt_60_without_underflow`, and verified as planted kill `S7-A`.
2. **`src/codec.rs` (`rlp_split_item` / `rlp_decode_list` 8-byte `usize::MAX` length overflow):** 8-byte RLP length headers (`[0xbf, 0xff; 8]` and `[0xff, 0xff; 8]`) decoded `usize::MAX` from `read_be_len` and overflowed `1 + len_of_len + len` (panicking in debug / wrapping silently to `8 <= input.len()` in release!). Fixed with `checked_add`, `size_of::<usize>()`-safe shift guard in `read_be_len`, zero-allocation `rlp_decode_list_fixed::<4>`, regression-tested by `rlp_rejects_u64_max_length_headers_without_overflow_or_wraparound`, and verified as planted kill `S7-B`.

### Honest proof boundaries and compositional stubbing

- `crc32c::crc32c*` contains x86 inline assembly (`__cpuid_count` / SSE4.2 intrinsics) which CBMC cannot symbolically execute directly. `kani_code_slab_data_header_roundtrip_and_bitflip` (`64 B` header) stubs `crc32c` with exact pure-Rust GF(2) Castagnoli `crc32c_sw` (cross-checked against hardware `crc32c` across 8 sample lengths `0..=4096 B`), while `kani_code_slab_data_header_malformed_never_panics` uses a non-deterministic stub (`kani::any()`) to explore both CRC-fail and post-CRC structural paths. 4 KiB `RootPage` proofs use a non-deterministic stub for malformed decode and a constant stub for structural field round-trip (CRC bit-flip detection is checked separately on `crc32c_sw` and `kani_code_slab_data_header_roundtrip_and_bitflip`).
- `validate_legacy_kv` (2 cells) and `validate_branch_v3` (`<= 2` cells) use compositional over-approximation stubs for `cmp_packed_nibbles` and `fast_cmp_equal_len_bytes` that assert the exact slice-length preconditions at the call site and return an unconstrained `Ordering`; the callees themselves are proven exact and panic-free on bounded lengths in `kani_fast_cmp_equal_len_bytes_and_packed_nibbles_equivalence`.
- `--ignore-global-asm` is passed solely because `pulp` (used in `keccak_simd.rs`, unreachable from all 39 harnesses) emits a global assembly symbol. The `len >= 512` `.lidx` coarse-bin interpolation branch, AVX-512 `keccak256_batch` MIR equivalence, and `S3FifoPageCache` slab concurrency remain outside S7 Phase 1 and are tracked for S7/S9 follow-ups.
