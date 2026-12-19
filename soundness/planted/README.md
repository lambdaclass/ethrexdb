# Planted-Bug Mutation Gates (`soundness/planted/`)

A soundness suite that passes on a healthy codebase is necessary, **not sufficient**: every oracle must also prove it **actively kills** its target bug class and never silently passes.

`soundness/planted/run_planted_kills.sh` executes two independent planted-bug mutation layers with **100% kill rate**, enforced executed-test counts, a clean TLC baseline run before mutants, isolated per-run `-metadir` directories (NO `-cleanup`), and **zero modification to tracked repository files**:

## Planted-Bug Kill Matrix

| # | Target Oracle (Real Implementation) | Planted Mutation | Expected Outcome | Status |
|---|---|---|---|---|
| 1A | Shared `drift_guard_core::check_checkpoint_two_barrier_and_taint` | Remove Barrier-1 `sync_data()` inside `run_durable_checkpoint_locked` | Returns `Err` | KILLED |
| 1B | Shared `drift_guard_core::check_checkpoint_two_barrier_and_taint` | Remove `ckpt.tainted = true` fail-closed guard | Returns `Err` | KILLED |
| 1C | Shared `drift_guard_core::check_tla_spec_parity` | Drop `M58BaseDeltaLookupRefinement` from `.cfg` OR replace invariant body with `TRUE` | Returns `Err` | KILLED |
| 1D | Shared `drift_guard_core::check_tla_spec_parity` | Inject unregistered `UnregisteredEvilAction` into `.tla` `Next` | Returns `Err` | KILLED |
| 1E | Shared `drift_guard_core::check_reorg_parent_linkage_and_rollback_floor` & `check_m58_delta_prune_and_lookup` | Bypass `if head != update.parent` OR bypass `!retired_set.contains(&s.page_ref.id)` in `DeltaLeafOverlay::advance` | Returns `Err` | KILLED |
| 1F | Shared `drift_guard_core::find_unsafe_keyword_tokens` | Inject compact `unsafe{ ... }` without space | Detects line `[1]` while ignoring comments/strings | KILLED |
| 1G | Shared `drift_guard_core::check_active_unignored_test` | Add `#[ignore]`, `#[cfg(any())]`, or `#[cfg_attr(all(), ignore)]` to a required test | Returns `Err` | KILLED |
| 1H | Shared `drift_guard_core::check_rebase_lidx_identity_guard` | Bypass `Arc::ptr_eq(cur_pld, exp_pld)` stale-`.lidx` publication guard in `ReorgRing::rebase_after_checkpoint` | Returns `Err` | KILLED |
| 1I | Shared `drift_guard_core::check_tla_fair_spec` & `check_tla_exact_def` | Add extra `WF_vars`, inject `SF_vars`, add circular `[]<>(...)`, smuggle fairness into `Spec`, switch `.cfg` to `Spec`, OR weaken any invariant/property (incl. `/\ TRUE` or dropped conjunct) | Returns `Err` | KILLED |
| 1J | Shared `drift_guard_core::check_internal_uncounted_reads` | Revert `EthrexStateStore::apply_account_updates` or `Database::begin_v2_block_session` from `begin_read_inner(..., false)` to externally counted `begin_read(...)` | Returns `Err` | KILLED |
| 1K | Shared `drift_guard_core::check_m58_trace_projector_anchors` | Remove `soundness_runtime_counters()`, `ring_snapshot_info()`, or `published_lidx()` from `project_real_db_state` | Returns `Err` | KILLED |
| 2A | `Database::verify_inline_merkle_v2` | Corrupt `RootPage.state_root` with **forged valid CRC32C** | Returns `Err(DbError::Diff(DiffError::StateRootMismatch { .. }))` | KILLED |
| 2B | `Database::verify_inline_merkle_v2` | Mutate decoded `DataV5` balance (`0x1122...7788 -> 0x1122...7789`) with **forged valid CRC32C** (verified valid decode!) | Returns `Err(DbError::Diff(DiffError::StateRootMismatch { .. }))` | KILLED |
| 2C | `verify_mpt_proof` | Verify baseline inclusion equals exact `RLP(0xCAFE_BABE)`, then flip 1 bit in proof node | Returns `Err(ProofError::HashMismatch \| MalformedRlp)` | KILLED |
| 3A–3C | `Database::commit_flat_v2` & `Database::rollback` | Equal-height fork without rollback, rollback past floor, forged `parent_hash` | Fail closed with `ParentMismatch` / `BeyondRollbackFloor` | KILLED |
| 3D–3K | Strict executable `m58_trace::check_next_step` | `AsyncCkptStart` with `floor=0` or partial capture (`1` of `2`), `AsyncCkptComplete` without `Start`, `ReorgRollback` past floor, `ReaderEnd` detaching `.lidx`, `CommitBlock` changing `active_readers`, `RebuildLidx` changing `durable`, `Recover` changing `physical_root` | Returns `Err` | KILLED |
| 3L–3U | Strict executable `m58_trace::check_next_step`, `check_invariants`, & `check_post_barrier2_powercut` | NULL / reserved (`0`/`1`) / OOB (`>= next_id`) / future-gen / stale-gen / same-ID or cross-tree CoW-violating `physical_root` or `merkle_root`, dropped mandatory v6 `merkle_root`, lost physical update on changed `state_root`, no-op checkpoint mutating `.lidx` counts, unexplained `.lidx` detachment, non-canonical detached metadata, mismatched precomputed `bound_root`, `u64::MAX - 1` `CompactDetachLidx` overflow, OR pre-recycling joint occupancy / bitmap-range overflows (incl. quarantined base Merkle root) | Returns `Err` | KILLED |
| 4A–4B | Exhaustive `codeslab_oracle::verify_reachable_codeslab_completeness` | Overlay-only missing contract code (ZERO candidate hints!) & durable missing code | Returns `Err(CodeCompletenessViolation::MissingCode { .. })` | KILLED |
| 4C | Exhaustive `codeslab_oracle` + `CodeSlab::scrub_all` (isolated fixture) | Single-bit silent disk corruption in `ethrexdb.code` | Returns `Err(CodeCompletenessViolation::ScrubError("...CRC32C..."))` | KILLED |
| 6A | Shared `drift_guard_core::check_code_slab_durability` | Remove the data sync from the dirty or the clean path of `CodeSlab::sync_and_save_index`, or make it do nothing | Returns `Err` for either path on its own | KILLED |
| 6B | Shared `drift_guard_core::check_code_slab_durability` | Clear `dirty_since_index_save` before `save_index_file_sharded`, never set it, or accept any existing `.cidx` on the clean path | Returns `Err` | KILLED |
| 6C | Shared `drift_guard_core::check_code_slab_durability` | Drop a `data_tainted = true` latch, its lock-free copy, or a taint check from any append, load, sync, trim, rollback or scrub | Returns `Err` | KILLED |
| 6D | Shared `drift_guard_core::check_code_slab_durability` | Skip the sync after a cut or a bulk load, disarm the bulk-load rollback before the flush, or append without a trim | Returns `Err` | KILLED |
| 6E | Shared `drift_guard_core::check_proof_anchor_guards` | Drop the format or state-root check, bypass it in `get_proof_v2` or `PreparedProofsV2::new`, or decode an anchor without validating it | Returns `Err` | KILLED |
| 6F | `upper_branch_index`, compiled from `src/merkle_v2.rs` | Shift or halve an index so two upper branch nodes share a cache slot | Exhaustive check over all 273 nodes fails | KILLED |
| 6G | `dedup_slots`, compiled from `src/db.rs` | Return a wrong position, miss or invent a repeat, or drop a slot, on both the pairwise and the hash map path | Exhaustive small-domain check fails | KILLED |
| 6H | Shared `drift_guard_core::check_code_slab_durability` | Index a bulk load one shard at a time, or lock only one of its shards | Returns `Err`; `tests/loom_concurrency.rs` also runs the shard-by-shard model and requires a reader to see half a load | KILLED |
| 6I | `check_code_slab_durability`, and `validate_cidx_binding` compiled from `src/code_slab.rs` | Skip the identity comparison, the inode, the checksum, the file type, the data length or the record count of `.cidx`, or keep the identity of an older save | Returns `Err`; the compiled function accepts a foreign, copied, linked or truncated `.cidx` | KILLED |
| 6J | Shared `drift_guard_core::check_code_slab_durability` | Forget a writeback failure once its slab is closed, ignore the marker or the in-memory record on open, acknowledge it under an open slab, lose a marker without counting it, or make opening depend on `fadvise` | Returns `Err` | KILLED |
| 6K | Shared `drift_guard_core::check_proof_anchor_guards` | Return a proof unchecked, skip the comparison of values, roots, node hashes or trailing nodes, or pair the nodes of a batch with hashes of others | Returns `Err` | KILLED |
| 6L | Shared `drift_guard_core::check_code_slab_durability` | Search a corrupt tail past a valid `.cidx` for later records, skip that search without one or ignore what it finds, keep `.cidx` next to a symlink instead of the data file, or scrub the file at the path instead of the locked one | Returns `Err` | KILLED |
| 6M | Shared `drift_guard_core::check_code_slab_store_flush` | Checkpoint through `EthrexStateStore` before the slab is flushed or after that failed, hide the failure on shutdown, or leave the database running | Returns `Err` | KILLED |
| 6N | Shared `drift_guard_core::check_upper_proof_cache` | Leave the incarnation or the overlay count out of the key of a cached upper state trie, give private branches a key, look tries up by root only, drop the bound, take over levels of another root or block, or keep the tip after a rollback, a commit without anchors or a checkpoint | Returns `Err` | KILLED |
| 6O | Shared `drift_guard_core::check_proof_row_order`, and `strictly_ascending` and `comes_after` compiled from `src/merkle_v2.rs` and `src/db.rs` | Build `ProofLeaves` without checking that its keys strictly ascend or hash them first, drop the check across pages from the storage or the account scan, skip its error, or let a key repeat or go back | Returns `Err`; the exhaustive small-domain check of the compiled functions fails | KILLED |
| 7A | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Drop the prefix length bound of `visit_accounts_prefix` | Returns `Err` | KILLED |
| 7B | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Drop the empty storage root check of `visit_storage_prefix` | Returns `Err` | KILLED |
| 7C | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Keep the rows from before a wipe in `visit_storage_prefix` | Returns `Err` | KILLED |
| 7D | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Drop the format check of `state_level3_anchors_v6` | Returns `Err` | KILLED |
| 7E | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Return a hashed single leaf without its value from `state_anchor_at_prefix_routed_v6` | Returns `Err` | KILLED |
| 7F | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Read past the captured end of the slab in `CodeSlab::visit_all` | Returns `Err` | KILLED |
| 7G | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Skip the CRC32C check of `CodeSlab::visit_all` | Returns `Err` | KILLED |
| 7H | Shared `drift_guard_core::check_archive_primitives_protocol_anchors` | Skip the Keccak check of `CodeSlab::visit_all` | Returns `Err` | KILLED |
| 5A | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Mutate `ReorgRollback` to allow rolling back past `rollbackFloor` | TLC exits non-zero (`Invariant ParentChainLinkageAndFloorSafety is violated`) | KILLED |
| 5B | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Mutate `AsyncCkptComplete` to skip pruning retired PIDs from `delta` | TLC exits non-zero (`Invariant M58BaseDeltaLookupRefinement \| M58DeltaDisjointAndBounded is violated`) | KILLED |
| 5C | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Mutate `AsyncCkptComplete` to write wrong value `2 - lastVal(1)` to physical page | TLC exits non-zero (`Invariant M58BaseDeltaLookupRefinement is violated`) | KILLED |
| 5D | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Reverse checkpoint fold order in `lastVal(b)` (`j >= i` oldest-wins instead of newest-wins) | TLC exits non-zero (`Invariant M58BaseDeltaLookupRefinement is violated`, proving `logicalDurable' = ring[k].logicalAfter` is non-circular!) | KILLED |
| 5E | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Reverse live overlay read precedence in `OverlayLookupVal` (`j >= i` oldest-wins instead of newest-wins) | TLC exits non-zero (`Invariant M58BaseDeltaLookupRefinement is violated`, proving `HeadLogical` is non-circular!) | KILLED |
| 5F | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Promote opposite fork's hash on full-ring checkpoint (`k = Len(ring)`) | TLC exits non-zero (`Action property DurablePromotionExact is violated`) | KILLED |
| 5G | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Flip retained sealed block's fork during `ReorgRollback(d)` when rolling back to `rollbackFloor > 0` | TLC exits non-zero (`Action property SealedPrefixImmutable is violated`) | KILLED |
| 5H | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Zero `rollbackFloor'` during `AsyncCkptComplete` instead of `rollbackFloor - k` | TLC exits non-zero (`Action property DurablePromotionExact is violated`) | KILLED |
| 5I | Real Java TLC (`M58BaseDeltaReorg.tla`, after clean baseline PASS) | Flip newly sealed block's fork during `ExplicitSeal(s)` at ring tip (`s = Len(ring)`) | TLC exits non-zero (`Action property SealedPrefixImmutable is violated`) | KILLED |
| 5J–5N | Real Java TLC (`BlockJournalCrashAndReorg.tla`, after clean baseline PASS) | Checkpoint un-journaled tip (`5J`), stage superblock prune past `dbDurable` (`5K`), `Attach` ignoring mid-ring bit-rot (`5L`), `ReplayOne` corrupting fork (`5M`), drop `RingHasSpace` guard allowing circular wrap to collide with live slots (`5N`) | TLC exits non-zero (`PreconfirmedBlocksNeverLost` / `PruneNeverDropsUncheckpointedBlocks` / `VisibleStateMatchesAckChain` / `RingNeverOverwritesLiveEntries`) | KILLED |
| 8A–8L | Shared `drift_guard_core::check_block_journal_protocol_anchors` + `BlockJournal` runtime | Bypass `verify_lineage`, `UnsafeCheckpointLag`, `check_lineage`, `tmp_file.sync_all`, `ensure_ring_space`, post-`sync_data` taint, `l2_op_lock`, or weaken TLA+ invariants/actions | Returns `Err` | KILLED |

## Running

```bash
./soundness/planted/run_planted_kills.sh             # Full Rust + Java TLC kills
./soundness/planted/run_planted_kills.sh --rust-only # Enforced-count Rust planted suite (run in Rust CI job!)
./soundness/planted/run_planted_kills.sh --tlc-only  # Clean TLC baselines + 5A–5N (run in TLC CI job!)
```
