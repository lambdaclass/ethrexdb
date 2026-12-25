# `ethrexdb` Formal TLA+ Specifications

Inspired by `lambdaclass/spawned` and FoundationDB/TigerBeetle formal verification workflows, these **8 formal TLA+ specifications** model every critical crash-safety, concurrency, and coherence protocol in `ethrexdb`:

1. **[`DoubleRootAndEpochAlloc.tla`](DoubleRootAndEpochAlloc.tla)** (`DoubleRootAndEpochAlloc.cfg`)
   - Models the 4-step double-buffered `RootPage` commit (`WriteOrdinary -> SyncBarrier1 -> WriteAlternateRoot -> SyncBarrier2`), sudden power loss at any step with arbitrary unsynced writes and torn root headers, MVCC reader snapshot pins, and `EpochAllocator` quarantine/reuse.
   - Verifies invariants: `AtLeastOneValidRoot`, `CrashRecoverability`, `ReaderPinSafety`, `NoPrematurePageReuse`, `ZeroPageLeaks`.

2. **[`AsyncCheckpointAndReorg.tla`](AsyncCheckpointAndReorg.tla)** (`AsyncCheckpointAndReorg.cfg`)
   - Models the Tokio-free `spawned-concurrency` `CheckpointActor`, `ReorgRing` (`tip` / `rollback_floor`), concurrent `commit` & `rollback`, transient storage offline failures + retries, and clean `shutdown`.
   - Verifies invariants: `RollbackFloorSafety`, `InFlightBoundedByFloor`, `CleanShutdownNoStrandedWork`.

3. **[`CompactionAndTailTruncate.tla`](CompactionAndTailTruncate.tla)** (`CompactionAndTailTruncate.cfg`)
   - Models online sibling compaction, high-`PageId` tail relocation, and crash-safe physical file `truncate_len` under concurrent MVCC reader snapshot pins and sudden power cuts.
   - Verifies invariants: `TruncateNeverClipsValidRoot`, `TruncateNeverClipsLiveReader`, `CompactionPreservesCardinality`.

4. **[`FormatV4DualTreeCommit.tla`](FormatV4DualTreeCommit.tla)** (`FormatV4DualTreeCommit.cfg`)
   - Models Format v4's dual-tree atomic CoW `RootPage` (`physical_root` + `merkle_root`) sharing one `EpochAllocator` across 2-barrier double-root flips, MVCC reader pins, power cuts, and torn root recovery.
   - Verifies safety invariants: `AtLeastOneValidRoot`, `DualTreeDisjointness`, `DualTreeCrashRecoverable`, `ReaderPinSafety`, `DualTreeZeroLeaks`, plus **temporal liveness** (`AlwaysEventuallyIdle` via reverse-BFS reachability).

5. **[`StorageFilterAndWipeCoherence.tla`](StorageFilterAndWipeCoherence.tla)** (`StorageFilterAndWipeCoherence.cfg`)
   - Models `.sflt` (`StorageSlotFilter`) monotonic release-before-publish updates, `HotRowCache` even/odd seqlock invalidation, and `SELFDESTRUCT` / recreate `storage_generation` monotonicity across commits, rollbacks, and async checkpoints.
   - Verifies safety invariants: `ZeroFalseNegatives`, `WipeGenerationMonotonicity`, `RowCacheSeqlockSoundness`, plus **temporal liveness** (`AlwaysEventuallyIdle`).

6. **[`CodeSlabCrashRecovery.tla`](CodeSlabCrashRecovery.tla)** (`CodeSlabCrashRecovery.cfg`)
   - Models the optional `ethrexdb.code` (`CodeSlab`) append-only data file and atomic `.cidx.tmp -> .cidx` sidecar index under arbitrary torn-tail power cuts, `.cidx` corruption/loss, failed appends and their synced rollback, failed data syncs that taint the writer, failed index saves, and files of builds that saved `.cidx` before syncing the data. It tells the page cache from the disk: a power cut empties the cache, while a process restart after a failed sync leaves lost records readable, so opening is refused until the failure is acknowledged. Opening is also refused while `.cidx` covers more records than the data file holds.
   - Verifies safety invariants: `SyncedCodesNeverLost`, `CidxBindingSoundness`, `RecoveryPrefixLinearizable`, `CleanSkipOnlyWhenSyncedAndClean`, `TaintedNeverPublishesCidx`, `LostPagesStayClosed`, `RefusalIsExplained`, the action property `OpenNeverBelowWatermark`, plus **temporal liveness** (`AlwaysEventuallyRecovered`).

7. **[`LeafDirAndHotBucketCoherence.tla`](LeafDirAndHotBucketCoherence.tla)** (`LeafDirAndHotBucketCoherence.cfg`)
   - Models 1-hop `.lidx` `LeafDirectory` + MVCC 2-level CoW `RetiredLeafSet` bitmap (`MAX_RETIRED_LEAVES` auto-detach, compaction detach, and `LeafDirIdentity` sidecar crash recovery) together with `Hot{Storage,State}BucketCache` epoch-seqlock + `PrevEpochDirtyBuckets` invalidation under `SELFDESTRUCT`+recreate wipes, live overlay wipes, reorg rollbacks, concurrent MVCC snapshots, async checkpoints, and sudden power cuts.
   - Verifies safety invariants: `LiveLeafInteriorTheorem`, `NoStaleHotBucketCacheAuth`, `LidxIdentityBindingSoundness`, `CompactionDetachesLidxSafely`, plus **temporal liveness** (`AlwaysEventuallyQuiescent`).

8. **[`BlockJournalCrashAndReorg.tla`](BlockJournalCrashAndReorg.tla)** (`BlockJournalCrashAndReorg.cfg`)
   - Models the optional 4 KiB-aligned pre-zeroed L2 Recycled WAL Ring Journal (`ethrexdb.dat.journal`, `src/block_journal.rs`) with non-atomic two-step L2 commits (`BeginCommitL2 -> FinishCommitL2 / AbortCommitL2CleanWriteFault / AbortCommitL2SyncFault`), rollbacks (`BeginRollbackL2 -> FinishRollbackL2 / AbortRollbackL2SyncFault`), asynchronous batched CoW checkpoints bounded by `checkpoint_lag >= 1` (`Database::durable_head`), circular ring wrap-around with strict 1-page guard-slot non-overwrite (`RingHasSpace` / `GrowRing` / `FailGrowPostRenameDirSync`), dual 4 KiB alternating superblocks with O(1) `prune_through` (`StagePruneSuperblock -> SyncPruneSuperblock / FailPruneSuperblockSync`), unsynced OS page-cache crash outcomes (`PowerCut(persistPending, injectTear)` separating `ambiguousCommit` from `ackChain` and modeling torn superblock fallback), two-phase recovery (`Attach` + step-by-step `ReplayOne` + `RollbackUnreplayed`), torn tails, and indexed fail-closed mid-ring bit-rot detection.
   - Verifies safety invariants in TLC and Rust BFS: `PreconfirmedBlocksNeverLost`, `DurableJournalOverlapExact`, `VisibleStateMatchesAckChain`, `PruneNeverDropsUncheckpointedBlocks`, `MidFileBitRotFailsClosed`, `RingNeverOverwritesLiveEntries` (plus reachability of a recovered state checked by Rust BFS; TLC checks safety only here).

> All **8 specifications** are synchronized with production Rust via four automated gates on every push/PR (`.github/workflows/formal-verify.yml` & `./scripts/verify_tla.sh`):
> 1. **Un-Bypassable Model–Implementation Drift Guard** ([`tests/soundness_drift_guard.rs`](../tests/soundness_drift_guard.rs)) locking exhaustive enum/struct protocol surfaces (zero `_ =>` wildcards), bidirectional `.tla`/`.cfg`/`Next`/BFS/refinement registries, and critical-section protocol ordering anchors with zero hot-path runtime cost.
> 2. **Exhaustive Rust BFS Safety + Temporal-Liveness Model Checkers** ([`tests/tla_model_check.rs`](../tests/tla_model_check.rs)) verifying **100% of reachable states** on every `cargo test --release`.
> 3. **8 Dedicated Live Production Refinement-Trace Validators** ([`tests/tla_refinement_trace.rs`](../tests/tla_refinement_trace.rs)) projecting real running `Database` / `CheckpointActor` / `StorageSlotFilter` / `CodeSlab` / `LeafDirectory` / `Hot{Storage,State}BucketCache` / `BlockJournal` disk & memory state onto all 8 TLA+ specs after every operation and crash.
> 4. **Real Java TLA+ TLC (`tla2tools.jar`)** running in CI across every `specs/*.tla` + `specs/*.cfg`.

## Running TLC Model Checking

Install TLA+ tools (`tla2tools.jar`) and Java 17+, then run:

```bash
for spec in \
  DoubleRootAndEpochAlloc \
  AsyncCheckpointAndReorg \
  CompactionAndTailTruncate \
  FormatV4DualTreeCommit \
  StorageFilterAndWipeCoherence \
  CodeSlabCrashRecovery \
  LeafDirAndHotBucketCoherence \
  BlockJournalCrashAndReorg; do
  java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC \
    -workers auto -config "specs/${spec}.cfg" "specs/${spec}.tla"
done
```
