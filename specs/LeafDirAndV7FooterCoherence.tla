-------------------- MODULE LeafDirAndV7FooterCoherence --------------------
(*
 * Formal TLA+ specification of `ethrexdb` Format v7 (`DataV7`) embedded sparse
 * `BucketAuthRecord` footers, `Hot{Storage,State}BucketCache` epoch-seqlock
 * invalidation, and 1-hop `.lidx` `LeafDirectory` + MVCC 2-level CoW
 * `RetiredLeafSet` bitmap coherence.
 *
 * Models concurrent:
 *   - Bounded reusable physical `PagePool` (`Pids`) with MVCC reader-pin safety
 *     (pages ARE recycled & overwritten once unreferenced by active tree & readers!)
 *   - Canonical durable leaf rows `(rowGen, val)` SEPARATE from optional embedded
 *     `DataV7` `BucketAuthRecord` footers `(hasFooter, footerGen, footerVal, spansTwoLeaves)`
 *   - 1-hop `.lidx` `LeafDirectory` + monotonic `RetiredLeafSet` using the exact
 *     `pid <= maxPageId` cutoff + `MaxRetired` auto-detach cap + split build vs
 *     atomic sidecar save (`LeafDirIdentity`)
 *   - `Hot{Storage,State}BucketCache` 3-phase interleavable epoch-seqlock
 *     (`Idle -> SeqlockOdd -> CacheAdvanced -> Idle`) matching production's
 *     cache-advance-before-descriptor-publish order + `PrevEpochDirtyBuckets`
 *   - Live overlays with writes, `SELFDESTRUCT`+recreate wipes, and reorg rollbacks
 *   - Online compaction / tail relocation (detaching `.lidx` immediately!)
 *   - Concurrent MVCC readers pinning `PageId` references (NOT copied contents)
 *     across 0, 1, and >= 2 epochs
 *   - Sudden power-loss crashes (`PowerCut`) and crash recovery (`Recover`) with
 *     optional torn/stale `.lidx` sidecars
 *
 * Safety invariants & temporal liveness verified across 100% of reachable states:
 *   1. LiveLeafInteriorTheorem       -- Never serves a retired, recycled, or
 *                                       wrong-generation leaf from `.lidx`;
 *                                       pinned readers' physical pages are never
 *                                       overwritten; boundary/gap or retired
 *                                       lookups fall back to authoritative B+ tree.
 *   2. NoStaleFooterOrCacheAuth      -- Non-tautological check: every accepted
 *                                       `DataV7` footer matches canonical row
 *                                       state and is single-page contained; every
 *                                       accepted `HotBucketCache` hit (including
 *                                       during the `CacheAdvanced` window before
 *                                       descriptor publish!) matches the requesting
 *                                       snapshot's exact canonical value.
 *   3. LidxIdentityBindingSoundness  -- Attached `.lidx` is strictly bound to
 *                                       `diskGen`, respects `MaxRetired`, and
 *                                       marks every replaced base leaf retired.
 *   4. CompactionDetachesLidxSafely  -- Compaction immediately detaches `.lidx`;
 *                                       all durable leaves satisfy `birthGen <= diskGen`;
 *                                       crash leaves `.lidx` detached until verified.
 *   5. AlwaysEventuallyQuiescent     -- Temporal liveness (verified by TLC under
 *                                       weak fairness of checkpoint & recovery):
 *                                       `[]<>(~crashed /\ ckptPhase = "Idle" /\ cacheSeqlock = 2 * diskGen)`.
 *)

EXTENDS Integers, FiniteSets

CONSTANTS
    Buckets,        \* e.g. {1, 2}
    Pids,           \* Bounded reusable physical page pool, e.g. {1, 2, 3, 4}
    MaxGen,         \* e.g. 2 (covers 0-behind, 1-behind prevEpochDirty, >=2-behind bypass, and page reuse!)
    MaxRetired,     \* e.g. 1 (mirrors MAX_RETIRED_LEAVES auto-detach threshold)
    Readers         \* e.g. {"r1"}

VARIABLES
    diskGen,            \* Published durable checkpoint/compaction generation (0..MaxGen)
    diskOwnerGen,       \* Published durable owner storage_generation (strictly bumps on wipe)
    diskPage,           \* [Pids -> physical page record: canonical row + separate DataV7 footer]
    livePid,            \* [Buckets -> Pids] authoritative durable physical_root leaf pointers
    lidxAttached,       \* Whether PublishedLeafDir is currently attached
    lidxSnapGen,        \* LeafDirectory::snapshot_gen
    lidxBoundRoot,      \* PublishedLeafDir::bound_physical_root
    lidxMaxPid,         \* LeafDirectory::max_page_id cutoff (mirrors src/leaf_dir.rs:212)
    lidxDir,            \* [Buckets -> [pid, birthGen]] built at lidxSnapGen
    retired,            \* Monotonic RetiredLeafSet bitmap (SUBSET Pids)
    sidecarValid,       \* Whether on-disk `.lidx` sidecar passes CRC32C
    sidecarSnapGen,     \* LeafDirIdentity.snapshot_gen persisted in sidecar
    sidecarRoot,        \* LeafDirIdentity.physical_root persisted in sidecar
    sidecarDir,         \* [Buckets -> [pid, birthGen]] persisted in sidecar (distinct from volatile lidxDir!)
    ovWiped,            \* TRUE iff live overlay wiped owner storage
    ovOwnerGen,         \* Bumped owner storage_generation in live overlay (0 = unchanged)
    ovDirty,            \* SUBSET Buckets mutated in live overlay
    ovVals,             \* [Buckets -> 0..2] (0 = delete, 1 = single-page with v7 footer, 2 = 2-leaf span without footer)
    cacheSeqlock,       \* Even 2*G = quiescent at G; odd 2*G+1 = advancing; 2*(G+1) during CacheAdvanced
    cacheEntry,         \* [Buckets -> [present, ownerGen, val]]
    prevEpochValidFor,  \* PrevEpochDirtyBuckets::valid_for_disk_gen (-1 = bypass)
    prevEpochWiped,     \* Whether owner was wiped in (cacheGen - 1) -> cacheGen
    prevEpochDirty,     \* SUBSET Buckets mutated in (cacheGen - 1) -> cacheGen
    ckptPhase,          \* "Idle" | "SeqlockOdd" | "CacheAdvanced"
    readerState,        \* [Readers -> pinned MVCC snapshot referencing Pids, NOT copied contents!]
    crashed             \* TRUE after PowerCut until Recover

vars == <<diskGen, diskOwnerGen, diskPage, livePid,
          lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
          sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
          ovWiped, ovOwnerGen, ovDirty, ovVals,
          cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
          ckptPhase, readerState, crashed>>

EmptyCache == [b \in Buckets |-> [present |-> FALSE, ownerGen |-> 0, val |-> 0]]

InitPages == [p \in Pids |->
    [birthGen |-> 0,
     rowGen |-> 1,
     val |-> IF p \in Buckets THEN 1 ELSE 0,
     hasFooter |-> (p \in Buckets),
     footerGen |-> IF p \in Buckets THEN 1 ELSE 0,
     footerVal |-> IF p \in Buckets THEN 1 ELSE 0,
     spansTwoLeaves |-> FALSE]]

InitLivePid == [b \in Buckets |-> b]

InitDir == [b \in Buckets |-> [pid |-> b, birthGen |-> 0]]

IdleReader ==
    [active |-> FALSE,
     snapGen |-> 0,
     snapOwnerGen |-> 1,
     snapPid |-> InitLivePid,
     snapLidxAttached |-> FALSE,
     snapLidxSnapGen |-> 0,
     snapLidxBoundRoot |-> 0,
     snapLidxDir |-> InitDir,
     snapRetired |-> {}]

Init ==
    /\ diskGen = 0
    /\ diskOwnerGen = 1
    /\ diskPage = InitPages
    /\ livePid = InitLivePid
    /\ lidxAttached = TRUE
    /\ lidxSnapGen = 0
    /\ lidxBoundRoot = 0
    /\ lidxMaxPid = 2
    /\ lidxDir = InitDir
    /\ retired = {}
    /\ sidecarValid = TRUE
    /\ sidecarSnapGen = 0
    /\ sidecarRoot = 0
    /\ sidecarDir = InitDir
    /\ ovWiped = FALSE
    /\ ovOwnerGen = 0
    /\ ovDirty = {}
    /\ ovVals = [b \in Buckets |-> 0]
    /\ cacheSeqlock = 0
    /\ cacheEntry = EmptyCache
    /\ prevEpochValidFor = -1
    /\ prevEpochWiped = FALSE
    /\ prevEpochDirty = {}
    /\ ckptPhase = "Idle"
    /\ readerState = [r \in Readers |-> IdleReader]
    /\ crashed = FALSE

\* Canonical durable logical value of physical page `p` under `ownerGen`
\* (computed STRICTLY from canonical row `(rowGen, val)`, independent of `DataV7` footer!).
CanonicalVal(p, ownerGen) ==
    IF diskPage[p].rowGen = ownerGen THEN diskPage[p].val ELSE 0

\* Set of physical PageIds currently referenced by active tree or ANY pinned MVCC reader.
PinnedPids ==
    { livePid[b] : b \in Buckets }
    \cup UNION { IF readerState[r].active THEN { readerState[r].snapPid[b] : b \in Buckets } ELSE {} : r \in Readers }

\* Free physical PageIds eligible for immediate CoW allocation / recycling!
FreePids == Pids \ PinnedPids

MaxPidOfLive ==
    CHOOSE m \in Pids :
        (\E b \in Buckets : livePid[b] = m) /\ (\A b \in Buckets : livePid[b] <= m)

\* Pick deterministic lowest free PageId(s) for mutated buckets from the reusable `Pids` pool.
MinFree(S) == CHOOSE p \in S : \A q \in S : p <= q

\* Reader begins an MVCC ReadSnapshot pinning PageId references (NOT copying page contents!).
ReaderBegin(r) ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ ~readerState[r].active
    /\ readerState' = [readerState EXCEPT ![r] =
        [active |-> TRUE,
         snapGen |-> diskGen,
         snapOwnerGen |-> diskOwnerGen,
         snapPid |-> livePid,
         snapLidxAttached |-> lidxAttached,
         snapLidxSnapGen |-> lidxSnapGen,
         snapLidxBoundRoot |-> lidxBoundRoot,
         snapLidxDir |-> lidxDir,
         snapRetired |-> retired]]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, crashed>>

\* Reader releases its MVCC ReadSnapshot pin (making its old CoW pages eligible for recycling!).
ReaderEnd(r) ==
    /\ ~crashed
    /\ readerState[r].active
    /\ readerState' = [readerState EXCEPT ![r] = IdleReader]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, crashed>>

\* Commit a bucket mutation into the live overlay:
\*   v = 0 (delete), v = 1 (single-page bucket with DataV7 footer), v = 2 (2-leaf spanning bucket without footer).
OverlayWrite(b, v) ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ diskGen < MaxGen
    /\ b \notin ovDirty
    /\ ovDirty' = ovDirty \cup {b}
    /\ ovVals' = [ovVals EXCEPT ![b] = v]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, readerState, crashed>>

\* Commit SELFDESTRUCT + recreate into the live overlay (strictly bumps storage_generation).
OverlayWipeAndRecreate(b, v) ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ diskGen < MaxGen
    /\ ~ovWiped
    /\ ovWiped' = TRUE
    /\ ovOwnerGen' = diskOwnerGen + 1
    /\ ovDirty' = {b}
    /\ ovVals' = [x \in Buckets |-> IF x = b THEN v ELSE 0]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, readerState, crashed>>

\* Reorg rollback pops live overlay; durable DataV7 footers, `.lidx`, and HotBucketCache remain sound.
RollbackOverlay ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ (ovWiped \/ ovDirty # {})
    /\ ovWiped' = FALSE
    /\ ovOwnerGen' = 0
    /\ ovDirty' = {}
    /\ ovVals' = [b \in Buckets |-> 0]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, readerState, crashed>>

\* Populate Hot{Storage,State}BucketCache for durable bucket `b` while seqlock is even (2 * diskGen).
\* (Holding `epoch_gate.read()` and verifying `gen_seq == 2 * diskGen` prevents insertion during
\*  `SeqlockOdd` or `CacheAdvanced`!)
CachePopulate(b) ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ cacheSeqlock = 2 * diskGen
    /\ (~cacheEntry[b].present \/ cacheEntry[b].ownerGen # diskOwnerGen)
    /\ cacheEntry' = [cacheEntry EXCEPT ![b] =
        [present |-> TRUE,
         ownerGen |-> diskOwnerGen,
         val |-> CanonicalVal(livePid[b], diskOwnerGen)]]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheSeqlock, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, readerState, crashed>>

\* Rebuild and attach a fresh in-memory `.lidx` at current durable `diskGen` (does NOT touch disk sidecar!).
RebuildAndAttachLidx ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ ~lidxAttached
    /\ lidxAttached' = TRUE
    /\ lidxSnapGen' = diskGen
    /\ lidxBoundRoot' = diskGen
    /\ lidxMaxPid' = MaxPidOfLive
    /\ lidxDir' = [b \in Buckets |-> [pid |-> livePid[b], birthGen |-> diskPage[livePid[b]].birthGen]]
    /\ retired' = {}
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, readerState, crashed>>

\* Atomically save the currently attached base `.lidx` to the on-disk `.lidx` sidecar!
SaveLidxSidecar ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ lidxAttached
    /\ retired = {}
    /\ (~sidecarValid \/ sidecarSnapGen # lidxSnapGen \/ sidecarRoot # lidxBoundRoot)
    /\ sidecarValid' = TRUE
    /\ sidecarSnapGen' = lidxSnapGen
    /\ sidecarRoot' = lidxBoundRoot
    /\ sidecarDir' = lidxDir
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, readerState, crashed>>

\* Async Checkpoint Step 1: Enter odd seqlock (2 * diskGen + 1) to fence out concurrent cache inserts.
\* Guarded by `Cardinality(ovDirty) <= Cardinality(FreePids)` so reusable pool has room for CoW writes!
CkptBegin ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ diskGen < MaxGen
    /\ (ovWiped \/ ovDirty # {})
    /\ Cardinality(ovDirty) <= Cardinality(FreePids)
    /\ cacheSeqlock' = 2 * diskGen + 1
    /\ ckptPhase' = "SeqlockOdd"
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   readerState, crashed>>

\* Async Checkpoint Step 2 (CRITICAL PRODUCTION ORDER — matches `src/db.rs:3016`):
\* Advance HotBucketCache (evict dirty/wiped entries, record `PrevEpochDirtyBuckets`, flip seqlock
\* to even `2 * (diskGen + 1)`) BEFORE publishing the new durable `diskGen` descriptor!
CkptAdvanceCache ==
    /\ ~crashed
    /\ ckptPhase = "SeqlockOdd"
    /\ prevEpochValidFor' = diskGen
    /\ prevEpochWiped' = ovWiped
    /\ prevEpochDirty' = ovDirty
    /\ cacheEntry' = [b \in Buckets |->
         IF ovWiped \/ (b \in ovDirty)
         THEN [present |-> FALSE, ownerGen |-> 0, val |-> 0]
         ELSE cacheEntry[b]]
    /\ cacheSeqlock' = 2 * (diskGen + 1)
    /\ ckptPhase' = "CacheAdvanced"
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   lidxAttached, lidxSnapGen, lidxBoundRoot, lidxMaxPid, lidxDir, retired,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   readerState, crashed>>

\* Async Checkpoint Step 3:
\*   - Recycle free physical PageId(s) from `FreePids` for mutated buckets (overwriting old unpinned
\*     pages with higher `birthGen = diskGen + 1`!)
\*   - Emit `DataV7` footer ONLY when `ovVals[b] # 2` (single-page contained!)
\*   - Advance `RetiredLeafSet` using the exact `oldPid <= lidxMaxPid` cutoff (detaching if `> MaxRetired`)
\*   - Publish new `diskGen`, `diskOwnerGen`, `livePid`, and return to `Idle`.
CkptPublishDisk ==
    /\ ~crashed
    /\ ckptPhase = "CacheAdvanced"
    /\ LET newGen == diskGen + 1
           newOwner == IF ovWiped THEN ovOwnerGen ELSE diskOwnerGen
           p1 == IF 1 \in ovDirty THEN MinFree(FreePids) ELSE livePid[1]
           remFree == IF 1 \in ovDirty THEN FreePids \ {p1} ELSE FreePids
           p2 == IF 2 \in ovDirty THEN MinFree(remFree) ELSE livePid[2]
           newLivePid == [b \in Buckets |-> IF b = 1 THEN p1 ELSE p2]
           newDiskPage == [p \in Pids |->
               IF (1 \in ovDirty /\ p = p1)
               THEN LET spans1 == (ovVals[1] = 2)
                    IN [birthGen |-> newGen,
                        rowGen |-> newOwner,
                        val |-> ovVals[1],
                        hasFooter |-> ~spans1,
                        footerGen |-> IF ~spans1 THEN newOwner ELSE 0,
                        footerVal |-> IF ~spans1 THEN ovVals[1] ELSE 0,
                        spansTwoLeaves |-> spans1]
               ELSE IF (2 \in ovDirty /\ p = p2)
               THEN LET spans2 == (ovVals[2] = 2)
                    IN [birthGen |-> newGen,
                        rowGen |-> newOwner,
                        val |-> ovVals[2],
                        hasFooter |-> ~spans2,
                        footerGen |-> IF ~spans2 THEN newOwner ELSE 0,
                        footerVal |-> IF ~spans2 THEN ovVals[2] ELSE 0,
                        spansTwoLeaves |-> spans2]
               ELSE diskPage[p]]
           newlyRetired == { livePid[b] : b \in ovDirty }
           eligibleRetired == { p \in newlyRetired : p <= lidxMaxPid }
           nextRetired == retired \cup eligibleRetired
           keepLidx == lidxAttached /\ (Cardinality(nextRetired) <= MaxRetired)
       IN /\ diskGen' = newGen
          /\ diskOwnerGen' = newOwner
          /\ diskPage' = newDiskPage
          /\ livePid' = newLivePid
          /\ lidxAttached' = keepLidx
          /\ lidxSnapGen' = IF keepLidx THEN lidxSnapGen ELSE 0
          /\ lidxBoundRoot' = IF keepLidx THEN newGen ELSE 0
          /\ lidxMaxPid' = IF keepLidx THEN lidxMaxPid ELSE 0
          /\ lidxDir' = IF keepLidx THEN lidxDir ELSE InitDir
          /\ retired' = IF keepLidx THEN nextRetired ELSE {}
          /\ ovWiped' = FALSE
          /\ ovOwnerGen' = 0
          /\ ovDirty' = {}
          /\ ovVals' = [b \in Buckets |-> 0]
          /\ ckptPhase' = "Idle"
    /\ UNCHANGED <<sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   readerState, crashed>>

\* Online compaction / tail relocation: relocates live leaves into recycled PageIds (preserving
\* logical rows & footers), advances `diskGen`, clears/advances cache cleanly, and IMMEDIATELY
\* detaches `.lidx`!
CompactAndTruncate ==
    /\ ~crashed
    /\ ckptPhase = "Idle"
    /\ diskGen < MaxGen
    /\ ~ovWiped
    /\ ovDirty = {}
    /\ Cardinality(Buckets) <= Cardinality(FreePids)
    /\ LET newGen == diskGen + 1
           p1 == MinFree(FreePids)
           p2 == MinFree(FreePids \ {p1})
           newLivePid == [b \in Buckets |-> IF b = 1 THEN p1 ELSE p2]
           newDiskPage == [p \in Pids |->
               IF p = p1
               THEN [diskPage[livePid[1]] EXCEPT !.birthGen = newGen]
               ELSE IF p = p2
               THEN [diskPage[livePid[2]] EXCEPT !.birthGen = newGen]
               ELSE diskPage[p]]
       IN /\ diskGen' = newGen
          /\ diskPage' = newDiskPage
          /\ livePid' = newLivePid
          /\ lidxAttached' = FALSE
          /\ lidxSnapGen' = 0
          /\ lidxBoundRoot' = 0
          /\ lidxMaxPid' = 0
          /\ lidxDir' = InitDir
          /\ retired' = {}
          /\ prevEpochValidFor' = diskGen
          /\ prevEpochWiped' = FALSE
          /\ prevEpochDirty' = {}
          /\ cacheSeqlock' = 2 * newGen
    /\ UNCHANGED <<diskOwnerGen,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheEntry, ckptPhase, readerState, crashed>>

\* Sudden power loss: drops volatile readers, overlays, HotBucketCache, and in-memory `.lidx`.
\* On-disk `.lidx` sidecar may survive or be torn/corrupted (`corruptSidecar`).
PowerCut(corruptSidecar) ==
    /\ ~crashed
    /\ (corruptSidecar => sidecarValid)
    /\ crashed' = TRUE
    /\ lidxAttached' = FALSE
    /\ lidxSnapGen' = 0
    /\ lidxBoundRoot' = 0
    /\ lidxMaxPid' = 0
    /\ lidxDir' = InitDir
    /\ retired' = {}
    /\ sidecarValid' = IF corruptSidecar THEN FALSE ELSE sidecarValid
    /\ sidecarSnapGen' = IF corruptSidecar THEN 0 ELSE sidecarSnapGen
    /\ sidecarRoot' = IF corruptSidecar THEN 0 ELSE sidecarRoot
    /\ sidecarDir' = IF corruptSidecar THEN InitDir ELSE sidecarDir
    /\ ovWiped' = FALSE
    /\ ovOwnerGen' = 0
    /\ ovDirty' = {}
    /\ ovVals' = [b \in Buckets |-> 0]
    /\ cacheSeqlock' = 2 * diskGen
    /\ cacheEntry' = EmptyCache
    /\ prevEpochValidFor' = -1
    /\ prevEpochWiped' = FALSE
    /\ prevEpochDirty' = {}
    /\ ckptPhase' = "Idle"
    /\ readerState' = [r \in Readers |-> IdleReader]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid>>

\* Crash recovery: reopens durable RootPage; re-attaches persisted `.lidx` sidecar (`sidecarDir`)
\* ONLY if CRC-valid AND its `LeafDirIdentity` (`sidecarSnapGen`, `sidecarRoot`) matches `diskGen`!
Recover ==
    /\ crashed
    /\ LET canAttach ==
            /\ sidecarValid
            /\ sidecarSnapGen = diskGen
            /\ sidecarRoot = diskGen
       IN /\ lidxAttached' = canAttach
          /\ lidxSnapGen' = IF canAttach THEN sidecarSnapGen ELSE lidxSnapGen
          /\ lidxBoundRoot' = IF canAttach THEN diskGen ELSE lidxBoundRoot
          /\ lidxMaxPid' = IF canAttach THEN MaxPidOfLive ELSE lidxMaxPid
          /\ lidxDir' = IF canAttach THEN sidecarDir ELSE lidxDir
          /\ retired' = {}
          /\ crashed' = FALSE
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskPage, livePid,
                   sidecarValid, sidecarSnapGen, sidecarRoot, sidecarDir,
                   ovWiped, ovOwnerGen, ovDirty, ovVals,
                   cacheSeqlock, cacheEntry, prevEpochValidFor, prevEpochWiped, prevEpochDirty,
                   ckptPhase, readerState>>

Next ==
    \/ \E r \in Readers : ReaderBegin(r) \/ ReaderEnd(r)
    \/ \E b \in Buckets, v \in 0..2 : OverlayWrite(b, v)
    \/ \E b \in Buckets, v \in 0..1 : OverlayWipeAndRecreate(b, v)
    \/ RollbackOverlay
    \/ \E b \in Buckets : CachePopulate(b)
    \/ RebuildAndAttachLidx
    \/ SaveLidxSidecar
    \/ CkptBegin
    \/ CkptAdvanceCache
    \/ CkptPublishDisk
    \/ CompactAndTruncate
    \/ \E corrupt \in BOOLEAN : PowerCut(corrupt)
    \/ Recover

Spec == Init /\ [][Next]_vars

\* Fair specification ensuring in-flight checkpoint phases & crash recovery eventually complete.
FairSpec ==
    Spec
    /\ WF_vars(CkptAdvanceCache)
    /\ WF_vars(CkptPublishDisk)
    /\ WF_vars(Recover)

\* ======================= SAFETY INVARIANTS =======================

\* Exact Live-Leaf Interior Theorem decision function mirroring `src/tree.rs` & `src/leaf_dir.rs`:
\*   - Returns `"Fallback"` if `.lidx` is detached, bound to a different root, candidate leaf is
\*     retired in `RetiredLeafSet`, OR the lookup key is not strictly interior to the leaf.
\*   - Otherwise resolves directly from `diskPage[dir[b].pid]` ONLY if `birthGen` matches AND
\*     `birthGen <= lidxSnapGen` (exact production bound!) AND `dir[b].pid = snapPid[b]`.
LidxLookupOutcome(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids, b, isInterior) ==
    IF ~attached \/ boundRoot # snapGen \/ (dir[b].pid \in retSet) \/ ~isInterior
    THEN "Fallback"
    ELSE IF pids[b] = dir[b].pid
            /\ diskPage[dir[b].pid].birthGen = dir[b].birthGen
            /\ dir[b].birthGen <= lSnapGen
         THEN "ExactLiveLeaf"
         ELSE "UNSOUND_STALE_OR_RECYCLED_LEAF"

SnapshotLidxSafe(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids) ==
    /\ (attached => boundRoot = snapGen)
    /\ \A b \in Buckets :
         /\ diskPage[pids[b]].birthGen <= snapGen
         /\ LidxLookupOutcome(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids, b, FALSE) = "Fallback"
         /\ LidxLookupOutcome(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids, b, TRUE) \in {"Fallback", "ExactLiveLeaf"}

\* 1. LiveLeafInteriorTheorem:
\*    Neither the current head nor ANY pinned MVCC reader snapshot EVER resolves a retired,
\*    recycled, or wrong-generation leaf via `.lidx`; pinned reader pages are never overwritten
\*    with a future `birthGen`; retired/detached/boundary lookups fall back to authoritative B+ tree.
LiveLeafInteriorTheorem ==
    /\ SnapshotLidxSafe(lidxAttached, lidxSnapGen, lidxBoundRoot, lidxDir, retired, diskGen, livePid)
    /\ \A r \in Readers :
         readerState[r].active =>
           SnapshotLidxSafe(
             readerState[r].snapLidxAttached,
             readerState[r].snapLidxSnapGen,
             readerState[r].snapLidxBoundRoot,
             readerState[r].snapLidxDir,
             readerState[r].snapRetired,
             readerState[r].snapGen,
             readerState[r].snapPid)

\* Helper: whether a cache lookup at `(snapGen, snapOwnerGen, b)` is ACCEPTED by the epoch-seqlock
\* + `PrevEpochDirtyBuckets` protocol (mirrors `HotStorageBucketCache::get_entry`!):
\*   - Odd `cacheSeqlock` -> REJECTED (returns FALSE).
\*   - Even `cacheSeqlock = 2 * cacheGen`:
\*       * `snapGen = cacheGen` -> ACCEPTED if entry present with matching `snapOwnerGen`
\*       * `snapGen + 1 = cacheGen` -> ACCEPTED only if `prevEpochValidFor = snapGen /\ ~prevEpochWiped /\ b \notin prevEpochDirty`
\*       * `snapGen + 1 < cacheGen` (>= 2 epochs behind!) -> BYPASSED (returns FALSE).
CacheHitAccepted(snapGen, snapOwnerGen, b) ==
    /\ (cacheSeqlock % 2 = 0)
    /\ cacheEntry[b].present
    /\ cacheEntry[b].ownerGen = snapOwnerGen
    /\ LET cacheGen == cacheSeqlock \div 2
       IN \/ (snapGen = cacheGen)
          \/ (snapGen + 1 = cacheGen
              /\ prevEpochValidFor = snapGen
              /\ ~prevEpochWiped
              /\ b \notin prevEpochDirty)

\* 2. NoStaleFooterOrCacheAuth (NON-TAUTOLOGICAL!):
\*    - Every accepted `DataV7` embedded footer on a live leaf (matching `diskOwnerGen`) MUST be
\*      single-page contained (`~spansTwoLeaves`) AND its `footerVal` MUST equal the independent
\*      `CanonicalVal(livePid[b], diskOwnerGen)`!
\*    - Overlay wipes strictly separate `ovOwnerGen > diskOwnerGen >= footerGen` so durable footers
\*      are NEVER trusted for a wiped owner.
\*    - Every accepted `HotBucketCache` hit — for the head (including during the `CacheAdvanced`
\*      window BEFORE `diskGen` flips!) AND for every pinned MVCC reader — MUST equal that
\*      snapshot's exact `CanonicalVal`!
NoStaleFooterOrCacheAuth ==
    /\ \A b \in Buckets :
         LET pg == diskPage[livePid[b]]
         IN /\ pg.rowGen <= diskOwnerGen
            /\ (pg.hasFooter => ~pg.spansTwoLeaves)
            /\ ((pg.hasFooter /\ pg.footerGen = diskOwnerGen) =>
                  pg.footerVal = CanonicalVal(livePid[b], diskOwnerGen))
            /\ (ovWiped => pg.footerGen < ovOwnerGen)
    /\ \A b \in Buckets :
         CacheHitAccepted(diskGen, diskOwnerGen, b) =>
           cacheEntry[b].val = CanonicalVal(livePid[b], diskOwnerGen)
    /\ \A r \in Readers :
         readerState[r].active =>
           \A b \in Buckets :
             CacheHitAccepted(readerState[r].snapGen, readerState[r].snapOwnerGen, b) =>
               cacheEntry[b].val = CanonicalVal(readerState[r].snapPid[b], readerState[r].snapOwnerGen)

\* 3. LidxIdentityBindingSoundness:
\*    Whenever `.lidx` is attached, its `boundRoot` equals `diskGen`, `lidxSnapGen <= diskGen`,
\*    `Cardinality(retired) <= MaxRetired`, and every base leaf replaced since `lidxSnapGen`
\*    (or whose physical page was recycled to a new `birthGen`) is recorded in `retired`.
LidxIdentityBindingSoundness ==
    lidxAttached =>
      /\ lidxBoundRoot = diskGen
      /\ lidxSnapGen <= diskGen
      /\ Cardinality(retired) <= MaxRetired
      /\ \A b \in Buckets :
           (lidxDir[b].pid # livePid[b] \/ diskPage[lidxDir[b].pid].birthGen # lidxDir[b].birthGen) =>
             (lidxDir[b].pid \in retired)

\* 4. CompactionDetachesLidxSafely:
\*    Every durable leaf has `birthGen <= diskGen`; if `.lidx` is attached while any leaf has
\*    `birthGen > lidxSnapGen`, its original `.lidx` entry MUST be in `retired` (compaction
\*    relocates all leaves and detaches `.lidx` immediately); crash always leaves `.lidx` detached.
CompactionDetachesLidxSafely ==
    /\ \A b \in Buckets : diskPage[livePid[b]].birthGen <= diskGen
    /\ (lidxAttached =>
          \A b \in Buckets :
            (diskPage[livePid[b]].birthGen > lidxSnapGen) => (lidxDir[b].pid \in retired))
    /\ (crashed => ~lidxAttached)

\* ======================= TEMPORAL LIVENESS =======================

\* 5. AlwaysEventuallyQuiescent (verified directly by TLC under `FairSpec`):
\*    From EVERY reachable state (including mid-checkpoint `SeqlockOdd`, `CacheAdvanced`, or
\*    `crashed`), the system always eventually reaches a recovered, quiescent even-seqlock state.
AlwaysEventuallyQuiescent ==
    []<>(~crashed /\ ckptPhase = "Idle" /\ cacheSeqlock = 2 * diskGen)

=============================================================================
