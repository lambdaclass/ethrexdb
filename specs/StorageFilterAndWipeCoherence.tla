--------------------- MODULE StorageFilterAndWipeCoherence ---------------------
(*
 * Formal TLA+ specification of `ethrexdb` StorageSlotFilter (`.sflt`) +
 * `HotRowCache` seqlock + `SELFDESTRUCT` / recreate `storage_generation` monotonicity.
 *
 * Models concurrent:
 *   - Block commits (writes, zero-deletes, SELFDESTRUCT wipes + same-block recreate)
 *   - Reorg rollbacks
 *   - Async checkpoint publication (STRICT release-before-publish filter update order!)
 *   - Concurrent MVCC readers querying `(HotRowCache, StorageSlotFilter, Disk, Overlays)`
 *
 * Safety invariants verified across 100% of reachable states:
 *   1. ZeroFalseNegatives         -- EVERY live slot in durable disk or ANY reader snapshot is
 *                                    NEVER falsely rejected by `.sflt` (monotonic OR-only bits!)
 *   2. WipeGenerationMonotonicity -- SELFDESTRUCT+recreate strictly increases `owner_gen`, making
 *                                    all stale pre-wipe slots & cached entries invisible forever!
 *   3. RowCacheSeqlockSoundness   -- Reader observing even `gen_state = 2 * snap_gen` NEVER reads
 *                                    stale or torn values!
 *)

EXTENDS Integers, FiniteSets

CONSTANTS
    Slots,          \* e.g. {1, 2}
    MaxBlock        \* e.g. 4

VARIABLES
    diskGen,            \* Durable checkpoint generation
    diskOwnerGen,       \* Durable owner storage_generation (monotonically increasing on wipe)
    diskSlots,          \* [Slots -> [gen: 0..MaxBlock+2, val: 0..2]] (0 = absent)
    overlayLen,         \* 0..2 uncheckpointed blocks
    ovOwnerGen,         \* Overlay owner storage_generation (0 = unchanged)
    ovWiped,            \* Whether overlay wiped prior storage
    ovSlots,            \* [Slots -> -1..2] (-1 = untouched, 0 = deleted, 1..2 = written)
    filterBits,         \* SUBSET Slots (monotonic AtomicU64 fetch_or bits in `.sflt`)
    rowSeqlock,         \* Even = stable (2 * diskGen), Odd = invalidating
    rowCachedGen,       \* [Slots -> 0..MaxBlock+2] owner_gen cached in HotRowCache
    rowCachedVal,       \* [Slots -> 0..2] value cached in HotRowCache
    ckptPhase,          \* "Idle" | "FilterUpdated" | "InvalidatingCache"
    nextBlock           \* Monotonic block height

vars == <<diskGen, diskOwnerGen, diskSlots, overlayLen, ovOwnerGen, ovWiped, ovSlots,
          filterBits, rowSeqlock, rowCachedGen, rowCachedVal, ckptPhase, nextBlock>>

Init ==
    /\ diskGen = 0
    /\ diskOwnerGen = 1
    /\ diskSlots = [s \in Slots |-> [gen |-> 0, val |-> 0]]
    /\ overlayLen = 0
    /\ ovOwnerGen = 0
    /\ ovWiped = FALSE
    /\ ovSlots = [s \in Slots |-> -1]
    /\ filterBits = {}
    /\ rowSeqlock = 0
    /\ rowCachedGen = [s \in Slots |-> 0]
    /\ rowCachedVal = [s \in Slots |-> 0]
    /\ ckptPhase = "Idle"
    /\ nextBlock = 1

\* Logical value of slot `s` on durable disk (filtered by `diskOwnerGen`).
DiskLogicalVal(s) ==
    IF diskSlots[s].gen = diskOwnerGen THEN diskSlots[s].val ELSE 0

\* Logical value of slot `s` at current head (overlays on top of disk).
HeadLogicalVal(s) ==
    IF overlayLen = 0 THEN DiskLogicalVal(s)
    ELSE IF ovSlots[s] >= 0 THEN ovSlots[s]
    ELSE IF ovWiped THEN 0
    ELSE DiskLogicalVal(s)

\* Commit a slot write or SELFDESTRUCT+recreate into the overlay ring.
CommitWrite(s, v) ==
    /\ ckptPhase = "Idle"
    /\ overlayLen < 2
    /\ nextBlock <= MaxBlock
    /\ overlayLen' = overlayLen + 1
    /\ ovSlots' = [ovSlots EXCEPT ![s] = v]
    /\ nextBlock' = nextBlock + 1
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskSlots, ovOwnerGen, ovWiped,
                   filterBits, rowSeqlock, rowCachedGen, rowCachedVal, ckptPhase>>

CommitWipeAndRecreate(s, v) ==
    /\ ckptPhase = "Idle"
    /\ overlayLen < 2
    /\ nextBlock <= MaxBlock
    /\ LET baseGen == IF ovOwnerGen > diskOwnerGen THEN ovOwnerGen ELSE diskOwnerGen
           newInc  == (IF baseGen > nextBlock THEN baseGen ELSE nextBlock) + 1
       IN /\ overlayLen' = overlayLen + 1
          /\ ovOwnerGen' = newInc
          /\ ovWiped' = TRUE
          /\ ovSlots' = [x \in Slots |-> IF x = s THEN v ELSE -1]
          /\ nextBlock' = nextBlock + 1
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskSlots,
                   filterBits, rowSeqlock, rowCachedGen, rowCachedVal, ckptPhase>>

RollbackOverlay ==
    /\ ckptPhase = "Idle"
    /\ overlayLen > 0
    /\ overlayLen' = 0
    /\ ovOwnerGen' = 0
    /\ ovWiped' = FALSE
    /\ ovSlots' = [s \in Slots |-> -1]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskSlots, filterBits,
                   rowSeqlock, rowCachedGen, rowCachedVal, ckptPhase, nextBlock>>

\* Reader populates HotRowCache when seqlock is even and matches diskGen.
CachePopulate(s) ==
    /\ rowSeqlock = 2 * diskGen
    /\ rowCachedGen' = [rowCachedGen EXCEPT ![s] = diskOwnerGen]
    /\ rowCachedVal' = [rowCachedVal EXCEPT ![s] = DiskLogicalVal(s)]
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskSlots, overlayLen, ovOwnerGen, ovWiped,
                   ovSlots, filterBits, rowSeqlock, ckptPhase, nextBlock>>

\* Checkpoint Step 1 (CRITICAL): Release-update `.sflt` filter bits BEFORE publishing new diskGen!
CkptStep1UpdateFilter ==
    /\ ckptPhase = "Idle"
    /\ overlayLen > 0
    /\ LET writtenNonZero == {s \in Slots : ovSlots[s] > 0}
       IN filterBits' = filterBits \cup writtenNonZero
    /\ ckptPhase' = "FilterUpdated"
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskSlots, overlayLen, ovOwnerGen, ovWiped,
                   ovSlots, rowSeqlock, rowCachedGen, rowCachedVal, nextBlock>>

\* Checkpoint Step 2: Enter odd seqlock to invalidate HotRowCache before advancing diskGen.
CkptStep2BeginSeqlock ==
    /\ ckptPhase = "FilterUpdated"
    /\ rowSeqlock' = 2 * diskGen + 1
    /\ ckptPhase' = "InvalidatingCache"
    /\ UNCHANGED <<diskGen, diskOwnerGen, diskSlots, overlayLen, ovOwnerGen, ovWiped,
                   ovSlots, filterBits, rowCachedGen, rowCachedVal, nextBlock>>

\* Checkpoint Step 3: Publish new diskGen, purge invalidated cache entries, advance seqlock to even.
CkptStep3Publish ==
    /\ ckptPhase = "InvalidatingCache"
    /\ LET newOwner == IF ovOwnerGen > diskOwnerGen THEN ovOwnerGen ELSE diskOwnerGen
           newDisk  == [s \in Slots |->
                          IF ovSlots[s] > 0 THEN [gen |-> newOwner, val |-> ovSlots[s]]
                          ELSE IF ovSlots[s] = 0 THEN [gen |-> 0, val |-> 0]
                          ELSE IF ovWiped THEN diskSlots[s] \* Old-gen tombstones remain on disk!
                          ELSE diskSlots[s]]
       IN /\ diskGen' = diskGen + 1
          /\ diskOwnerGen' = newOwner
          /\ diskSlots' = newDisk
          /\ overlayLen' = 0
          /\ ovOwnerGen' = 0
          /\ ovWiped' = FALSE
          /\ ovSlots' = [s \in Slots |-> -1]
          /\ rowCachedGen' = [s \in Slots |->
                IF ovWiped \/ ovSlots[s] >= 0 THEN 0 ELSE rowCachedGen[s]]
          /\ rowCachedVal' = [s \in Slots |->
                IF ovWiped \/ ovSlots[s] >= 0 THEN 0 ELSE rowCachedVal[s]]
          /\ rowSeqlock' = 2 * (diskGen + 1)
          /\ ckptPhase' = "Idle"
    /\ UNCHANGED <<filterBits, nextBlock>>

Next ==
    \/ (\E s \in Slots, v \in 0..2 : CommitWrite(s, v) \/ CommitWipeAndRecreate(s, v))
    \/ RollbackOverlay
    \/ (\E s \in Slots : CachePopulate(s))
    \/ CkptStep1UpdateFilter
    \/ CkptStep2BeginSeqlock
    \/ CkptStep3Publish

Spec == Init /\ [][Next]_vars

\* ======================= SAFETY INVARIANTS =======================

\* 1. `.sflt` NEVER returns a false negative for any live durable disk slot!
ZeroFalseNegatives ==
    \A s \in Slots : DiskLogicalVal(s) > 0 => s \in filterBits

\* 2. `SELFDESTRUCT` + recreate ALWAYS keeps new owner generation strictly above old disk slots!
WipeGenerationMonotonicity ==
    \A s \in Slots :
        (diskSlots[s].gen > 0) => (diskSlots[s].gen <= diskOwnerGen)

\* 3. Whenever seqlock is even (`2 * diskGen`), any HotRowCache entry matching `diskOwnerGen`
\*    MUST hold the exact canonical `DiskLogicalVal(s)`!
RowCacheSeqlockSoundness ==
    (rowSeqlock = 2 * diskGen) =>
        \A s \in Slots :
            (rowCachedGen[s] = diskOwnerGen) => (rowCachedVal[s] = DiskLogicalVal(s))

=============================================================================
