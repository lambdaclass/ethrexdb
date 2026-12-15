------------------------ MODULE M58BaseDeltaReorg ------------------------
(*
 * Formal TLA+ specification of `ethrexdb` Milestone 58 (Base `.lidx` +
 * `DeltaLeafOverlay` two-source 1-hop lookup) combined with `ReorgRing`
 * `(parent_number, parent_hash)` live reorg rollback coherence, 2-phase
 * interleavable async checkpoint rebase (`AsyncCkptStart` / `AsyncCkptComplete`),
 * concurrent MVCC readers with pinned overlay snapshots, online compaction,
 * and sudden power-loss crash recovery.
 *
 * Independent Logical Oracle (non-circular):
 *   - Every `CommitBlock(b, v, f)` increments an independent per-prefix logical
 *     state map `logicalAfter == [prevLogical EXCEPT ![b] = v]` stored on the
 *     ring entry.
 *   - `AsyncCkptComplete` promotes `logicalDurable' = ring[k].logicalAfter`
 *     independently of physical page folding (`lastVal`), and `ReaderBegin`
 *     snapshots `snapLogicalHead = HeadLogical` independently of `FoldedOverlayVal`.
 *   - Reversing either checkpoint write order OR overlay lookup precedence is
 *     immediately caught by `M58BaseDeltaLookupRefinement` (verified by TLC
 *     mutants 5C, 5D, 5E!).
 *
 * Production-faithful `.lidx` concurrency:
 *   - `RebuildLidx` is serialized with checkpoints (`ckptInFlight = 0`, matching
 *     `Database::build_leaf_directory` acquiring `lock_ckpt()` in `src/db.rs`).
 *   - `DetachLidx` may run concurrently while `ckptInFlight > 0` (matching
 *     `Database::clear_leaf_directory` via `pub_lock`), invalidating any
 *     in-flight precomputed `.lidx` identity cleanly at `AsyncCkptComplete`.
 *
 * Abstraction boundary (explicit):
 *   - Scoped to **automatic-checkpoint mode** (`auto_checkpoint = true`, the
 *     production default), where `AsyncCkptStart` always captures the full
 *     sealed prefix `1..rollbackFloor`. Manual partial `checkpoint_through(target)`
 *     under `auto_checkpoint = false` is outside this spec's scope and verified
 *     in `tests/async_ckpt.rs`.
 *   - Models 1 physical leaf per key bucket (`Buckets`) for exhaustive TLC +
 *     Rust BFS + Tarjan fair-SCC verification across M58 Base+Delta generation
 *     bounds, capacity saturation (`MaxDeltaSpans`), retirement caps
 *     (`MaxRetired`), and concurrent rebase races.
 *   - Multi-span split/merge interior-key geometry and alternate-root
 *     allocator quarantine are verified in `LeafDirAndHotBucketCoherence.tla`,
 *     `DoubleRootAndEpochAlloc.tla`, `tests/leaf_dir.rs`, and `soundness/tests/`.
 *)

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    Buckets,        \* e.g. {1, 2}
    Pids,           \* Bounded reusable physical page pool, e.g. {1, 2, 3, 4}
    MaxGen,         \* e.g. 2 (covers base gen 0 -> delta gen 1 -> saturation/recycle gen 2)
    RingCap,        \* Max uncheckpointed ring window, e.g. 2
    CheckpointLag,  \* Auto-seal lag: 2 (depth-2 rollback) or 1 (auto-seal config)
    MaxRetired,     \* e.g. 2 (keeps .lidx attached across 2 bucket retirements to hit saturation!)
    MaxDeltaSpans,  \* e.g. 1 (forces real attached-mode delta saturation & B+ tree fallback!)
    Forks,          \* Competing forks, e.g. {1, 2} (equal-height 1-block & multi-block reorgs)
    Readers         \* e.g. {"r1"}

VARIABLES
    diskGen,            \* Durable checkpoint/compaction generation (0..MaxGen)
    durableNum,         \* Durable block height on disk
    durableHash,        \* Durable block identity [num, fork]
    logicalDurable,     \* INDEPENDENT logical reference state [Buckets -> 0..2]
    diskPage,           \* [Pids -> [birthGen, val]] physical durable page contents
    livePid,            \* [Buckets -> Pids] authoritative durable physical_root leaves
    ring,               \* Sequence of CommitOverlays (each carries independent `logicalAfter`)
    rollbackFloor,      \* Sealed prefix length (0..Len(ring), cannot be rolled back)
    ckptInFlight,       \* Number of sealed overlays currently in flight in CheckpointActor
    ckptSnapLidxGen,    \* Expected lidxSnapGen captured at AsyncCkptStart (-1 = detached)
    lidxAttached,       \* Whether PublishedLeafDir (base + retired + delta) is attached
    lidxSnapGen,        \* Immutable Base LeafDirectory::snapshot_gen
    lidxBoundGen,       \* PublishedLeafDir::bound_disk_gen (independent of lidxSnapGen!)
    lidxMaxPid,         \* LeafDirectory::max_page_id cutoff
    baseDir,            \* [Buckets -> [pid, birthGen]] built at lidxSnapGen
    retired,            \* Monotonic RetiredLeafSet bitmap (SUBSET Pids)
    delta,              \* [Buckets -> [present, pid, birthGen]] M58 DeltaLeafOverlay
    readerState,        \* [Readers -> pinned MVCC ReadSnapshot referencing Pids + folded overlay]
    crashed             \* TRUE after PowerCut until Recover

vars == <<diskGen, durableNum, durableHash, logicalDurable,
          diskPage, livePid,
          ring, rollbackFloor, ckptInFlight, ckptSnapLidxGen,
          lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
          baseDir, retired, delta,
          readerState, crashed>>

GenesisHash == [num |-> 0, fork |-> 0]
EmptyDeltaEntry == [present |-> FALSE, pid |-> 1, birthGen |-> 0]
EmptyDelta == [b \in Buckets |-> EmptyDeltaEntry]

InitLogical == [b \in Buckets |-> 1]

InitPages == [p \in Pids |->
    [birthGen |-> 0,
     val |-> IF p \in Buckets THEN 1 ELSE 0]]

InitLivePid == [b \in Buckets |-> b]
InitBaseDir == [b \in Buckets |-> [pid |-> b, birthGen |-> 0]]

\* Independent step-by-step logical head state (NOT computed by OverlayVal!).
HeadLogical == IF Len(ring) = 0 THEN logicalDurable ELSE ring[Len(ring)].logicalAfter

\* Modeled overlay-first lookup over ring sequence (verified against independent `HeadLogical`!).
OverlayHas(ovSeq, b) == \E i \in 1..Len(ovSeq) : ovSeq[i].bucket = b

OverlayLookupVal(ovSeq, b) ==
    LET lastIdx == CHOOSE i \in 1..Len(ovSeq) :
                     ovSeq[i].bucket = b /\
                     \A j \in 1..Len(ovSeq) : (ovSeq[j].bucket = b => j <= i)
    IN ovSeq[lastIdx].val

FoldedOverlayVal(baseVals, ovPresent, ovVal, b) ==
    IF ovPresent[b] THEN ovVal[b] ELSE baseVals[b]

EmptyOvPresent == [b \in Buckets |-> FALSE]
EmptyOvVal == [b \in Buckets |-> 0]

IdleReader ==
    [active |-> FALSE,
     snapGen |-> 0,
     snapPid |-> InitLivePid,
     snapOvPresent |-> EmptyOvPresent,
     snapOvVal |-> EmptyOvVal,
     snapLogicalDurable |-> InitLogical,
     snapLogicalHead |-> InitLogical,
     snapLidxAttached |-> FALSE,
     snapLidxSnapGen |-> 0,
     snapLidxBoundGen |-> 0,
     snapBaseDir |-> InitBaseDir,
     snapRetired |-> {},
     snapDelta |-> EmptyDelta]

Init ==
    /\ diskGen = 0
    /\ durableNum = 0
    /\ durableHash = GenesisHash
    /\ logicalDurable = InitLogical
    /\ diskPage = InitPages
    /\ livePid = InitLivePid
    /\ ring = <<>>
    /\ rollbackFloor = 0
    /\ ckptInFlight = 0
    /\ ckptSnapLidxGen = -1
    /\ lidxAttached = TRUE
    /\ lidxSnapGen = 0
    /\ lidxBoundGen = 0
    /\ lidxMaxPid = 2
    /\ baseDir = InitBaseDir
    /\ retired = {}
    /\ delta = EmptyDelta
    /\ readerState = [r \in Readers |-> IdleReader]
    /\ crashed = FALSE

HeadNum == IF Len(ring) = 0 THEN durableNum ELSE ring[Len(ring)].num
HeadHash == IF Len(ring) = 0 THEN durableHash ELSE ring[Len(ring)].hash

PinnedPids ==
    { livePid[b] : b \in Buckets }
    \cup UNION { IF readerState[r].active
                 THEN { readerState[r].snapPid[b] : b \in Buckets }
                 ELSE {} : r \in Readers }

FreePids == Pids \ PinnedPids
MinFree(S) == CHOOSE p \in S : \A q \in S : p <= q

MaxPidOfLive ==
    CHOOSE m \in Pids :
        (\E b \in Buckets : livePid[b] = m) /\ (\A b \in Buckets : livePid[b] <= m)

DeltaActiveBuckets(d) == { b \in Buckets : d[b].present }

\* Reader begins an MVCC ReadSnapshot pinning durable PageIds + modeled overlay fold + independent `HeadLogical`.
ReaderBegin(r) ==
    /\ ~crashed
    /\ ~readerState[r].active
    /\ LET ovPres == [b \in Buckets |-> OverlayHas(ring, b)]
           ovVals == [b \in Buckets |-> IF OverlayHas(ring, b) THEN OverlayLookupVal(ring, b) ELSE 0]
       IN readerState' = [readerState EXCEPT ![r] =
            [active |-> TRUE,
             snapGen |-> diskGen,
             snapPid |-> livePid,
             snapOvPresent |-> ovPres,
             snapOvVal |-> ovVals,
             snapLogicalDurable |-> logicalDurable,
             snapLogicalHead |-> HeadLogical,
             snapLidxAttached |-> lidxAttached,
             snapLidxSnapGen |-> lidxSnapGen,
             snapLidxBoundGen |-> lidxBoundGen,
             snapBaseDir |-> baseDir,
             snapRetired |-> retired,
             snapDelta |-> delta]]
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, rollbackFloor, ckptInFlight, ckptSnapLidxGen,
                   lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
                   baseDir, retired, delta, crashed>>

ReaderEnd(r) ==
    /\ ~crashed
    /\ readerState[r].active
    /\ readerState' = [readerState EXCEPT ![r] = IdleReader]
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, rollbackFloor, ckptInFlight, ckptSnapLidxGen,
                   lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
                   baseDir, retired, delta, crashed>>

\* Commit a new block linked strictly to `(HeadNum, HeadHash)`, advancing independent `logicalAfter`
\* step-by-step (`[HeadLogical EXCEPT ![b] = v]`) and auto-sealing beyond `CheckpointLag`.
CommitBlock(b, v, f) ==
    /\ ~crashed
    /\ diskGen < MaxGen
    /\ Len(ring) < RingCap
    /\ LET pNum == HeadNum
           pHash == HeadHash
           nextNum == pNum + 1
           nextHash == [num |-> nextNum, fork |-> f]
           nextLogicalAfter == [HeadLogical EXCEPT ![b] = v]
           entry == [num |-> nextNum,
                     hash |-> nextHash,
                     parentNum |-> pNum,
                     parentHash |-> pHash,
                     bucket |-> b,
                     val |-> v,
                     logicalAfter |-> nextLogicalAfter]
           nextRing == Append(ring, entry)
           newTip == Len(nextRing)
           newFloor == IF newTip > CheckpointLag
                       THEN IF rollbackFloor > newTip - CheckpointLag
                            THEN rollbackFloor
                            ELSE newTip - CheckpointLag
                       ELSE rollbackFloor
       IN /\ (newFloor > rollbackFloor /\ ckptInFlight > 0 => diskGen + 1 < MaxGen)
          /\ entry.parentNum = HeadNum
          /\ entry.parentHash = HeadHash
          /\ ring' = nextRing
          /\ rollbackFloor' = newFloor
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ckptInFlight, ckptSnapLidxGen,
                   lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
                   baseDir, retired, delta, readerState, crashed>>

\* O(1) Reorg Rollback of `d \in 1..(Len(ring) - rollbackFloor)` unsealed overlays.
ReorgRollback(d) ==
    /\ ~crashed
    /\ Len(ring) > rollbackFloor
    /\ d \in 1..(Len(ring) - rollbackFloor)
    /\ ring' = SubSeq(ring, 1, Len(ring) - d)
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   rollbackFloor, ckptInFlight, ckptSnapLidxGen,
                   lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
                   baseDir, retired, delta, readerState, crashed>>

\* Explicit checkpoint seal (`checkpoint_through` / `seal_only_through`).
ExplicitSeal(s) ==
    /\ ~crashed
    /\ diskGen < MaxGen
    /\ (ckptInFlight > 0 => diskGen + 1 < MaxGen)
    /\ Len(ring) > rollbackFloor
    /\ s \in (rollbackFloor + 1)..Len(ring)
    /\ rollbackFloor' = s
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, ckptInFlight, ckptSnapLidxGen,
                   lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
                   baseDir, retired, delta, readerState, crashed>>

\* Phase 1 of Async Checkpoint: CheckpointActor snapshots sealed prefix `1..rollbackFloor` and `.lidx`.
AsyncCkptStart ==
    /\ ~crashed
    /\ diskGen < MaxGen
    /\ ckptInFlight = 0
    /\ rollbackFloor > 0
    /\ ckptInFlight' = rollbackFloor
    /\ ckptSnapLidxGen' = IF lidxAttached THEN lidxSnapGen ELSE -1
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, rollbackFloor,
                   lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
                   baseDir, retired, delta, readerState, crashed>>

\* Phase 2 of Async Checkpoint (`ReorgRing::rebase_after_checkpoint`):
\*   - Independent oracle `logicalDurable'` takes `ring[k].logicalAfter` directly!
\*   - Physical disk pages fold `ring[1..k]` via `lastVal(b)` (independently checked against `logicalDurable'`).
\*   - Advances M58 `(retired, delta, lidxBoundGen)` ONLY if `.lidx` was not concurrently detached
\*     (`lidxAttached /\ lidxSnapGen = ckptSnapLidxGen`) and `Cardinality(nextRetired) <= MaxRetired`.
AsyncCkptComplete ==
    /\ ~crashed
    /\ diskGen < MaxGen
    /\ ckptInFlight > 0
    /\ LET k == ckptInFlight
           dirtyBuckets == { ring[i].bucket : i \in 1..k }
       IN /\ Cardinality(dirtyBuckets) <= Cardinality(FreePids)
          /\ LET newGen == diskGen + 1
                 lastVal(b) ==
                     LET idx == CHOOSE i \in 1..k :
                                  ring[i].bucket = b /\
                                  \A j \in 1..k : (ring[j].bucket = b => j <= i)
                     IN ring[idx].val
                 p1 == IF 1 \in dirtyBuckets THEN MinFree(FreePids) ELSE livePid[1]
                 remFree == IF 1 \in dirtyBuckets THEN FreePids \ {p1} ELSE FreePids
                 p2 == IF 2 \in dirtyBuckets THEN MinFree(remFree) ELSE livePid[2]
                 newLivePid == [b \in Buckets |-> IF b = 1 THEN p1 ELSE p2]
                 newDiskPage == [p \in Pids |->
                     IF (1 \in dirtyBuckets /\ p = p1)
                     THEN [birthGen |-> newGen, val |-> lastVal(1)]
                     ELSE IF (2 \in dirtyBuckets /\ p = p2)
                     THEN [birthGen |-> newGen, val |-> lastVal(2)]
                     ELSE diskPage[p]]
                 newlyRetired == { livePid[b] : b \in dirtyBuckets }
                 eligibleBaseRetired == { p \in newlyRetired : p <= lidxMaxPid }
                 nextRetired == retired \cup eligibleBaseRetired
                 lidxStillMatches == lidxAttached /\ (lidxSnapGen = ckptSnapLidxGen)
                 keepLidx == lidxStillMatches /\ (Cardinality(nextRetired) <= MaxRetired)
                 prunedDelta == [b \in Buckets |->
                     IF delta[b].present /\ delta[b].pid \notin newlyRetired
                     THEN delta[b]
                     ELSE EmptyDeltaEntry]
                 prunedCnt == Cardinality(DeltaActiveBuckets(prunedDelta))
                 budget == IF MaxDeltaSpans >= prunedCnt THEN MaxDeltaSpans - prunedCnt ELSE 0
                 addB1 == (1 \in dirtyBuckets) /\ (budget >= 1)
                 remAfterB1 == IF addB1 THEN budget - 1 ELSE budget
                 addB2 == (2 \in dirtyBuckets) /\ (remAfterB1 >= 1)
                 nextDelta == [b \in Buckets |->
                     IF b = 1 /\ addB1
                     THEN [present |-> TRUE, pid |-> p1, birthGen |-> newGen]
                     ELSE IF b = 2 /\ addB2
                     THEN [present |-> TRUE, pid |-> p2, birthGen |-> newGen]
                     ELSE prunedDelta[b]]
             IN /\ diskGen' = newGen
                /\ durableNum' = ring[k].num
                /\ durableHash' = ring[k].hash
                /\ logicalDurable' = ring[k].logicalAfter
                /\ diskPage' = newDiskPage
                /\ livePid' = newLivePid
                /\ ring' = SubSeq(ring, k + 1, Len(ring))
                /\ rollbackFloor' = rollbackFloor - k
                /\ ckptInFlight' = 0
                /\ ckptSnapLidxGen' = -1
                /\ lidxAttached' = keepLidx
                /\ lidxSnapGen' = IF keepLidx THEN lidxSnapGen ELSE 0
                /\ lidxBoundGen' = IF keepLidx THEN newGen ELSE 0
                /\ lidxMaxPid' = IF keepLidx THEN lidxMaxPid ELSE 0
                /\ baseDir' = IF keepLidx THEN baseDir ELSE InitBaseDir
                /\ retired' = IF keepLidx THEN nextRetired ELSE {}
                /\ delta' = IF keepLidx THEN nextDelta ELSE EmptyDelta
    /\ UNCHANGED <<readerState, crashed>>

\* Rebuild or refresh base `.lidx` at current durable `diskGen` (serialized with checkpoints via
\* `lock_ckpt`, matching `Database::build_leaf_directory` in `src/db.rs` — allowed both when
\* detached AND when already attached to atomically refresh an older `lidxSnapGen < diskGen`!).
RebuildLidx ==
    /\ ~crashed
    /\ ckptInFlight = 0
    /\ IF lidxAttached THEN lidxSnapGen < diskGen ELSE TRUE
    /\ lidxAttached' = TRUE
    /\ lidxSnapGen' = diskGen
    /\ lidxBoundGen' = diskGen
    /\ lidxMaxPid' = MaxPidOfLive
    /\ baseDir' = [b \in Buckets |-> [pid |-> livePid[b], birthGen |-> diskPage[livePid[b]].birthGen]]
    /\ retired' = {}
    /\ delta' = EmptyDelta
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, rollbackFloor, ckptInFlight, ckptSnapLidxGen,
                   readerState, crashed>>

\* Concurrent `.lidx` detach (`Database::clear_leaf_directory` via `pub_lock`, allowed even while
\* `ckptInFlight > 0` so `AsyncCkptComplete` exercises stale precomputed `.lidx` rejection!).
DetachLidx ==
    /\ ~crashed
    /\ lidxAttached
    /\ lidxAttached' = FALSE
    /\ lidxSnapGen' = 0
    /\ lidxBoundGen' = 0
    /\ lidxMaxPid' = 0
    /\ baseDir' = InitBaseDir
    /\ retired' = {}
    /\ delta' = EmptyDelta
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, rollbackFloor, ckptInFlight, ckptSnapLidxGen,
                   readerState, crashed>>

\* Online compaction: relocates live leaves to recycled PIDs, advances `diskGen`, detaches `.lidx`.
\* Permitted even with a sealed backlog (`rollbackFloor > 0`, matching `compact_underfilled_pages` +
\* `ReorgRing::replace_disk_version` in `src/db.rs`/`src/ring.rs`) provided generation budget remains
\* to subsequently flush the sealed prefix (`rollbackFloor > 0 => diskGen + 1 < MaxGen`).
CompactDetachLidx ==
    /\ ~crashed
    /\ diskGen < MaxGen
    /\ (rollbackFloor > 0 => diskGen + 1 < MaxGen)
    /\ ckptInFlight = 0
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
          /\ lidxBoundGen' = 0
          /\ lidxMaxPid' = 0
          /\ baseDir' = InitBaseDir
          /\ retired' = {}
          /\ delta' = EmptyDelta
    /\ UNCHANGED <<durableNum, durableHash, logicalDurable,
                   ring, rollbackFloor, ckptInFlight, ckptSnapLidxGen,
                   readerState, crashed>>

\* Sudden power loss: drops volatile ring overlays, in-flight checkpoint, readers, and `.lidx`.
PowerCut ==
    /\ ~crashed
    /\ crashed' = TRUE
    /\ ring' = <<>>
    /\ rollbackFloor' = 0
    /\ ckptInFlight' = 0
    /\ ckptSnapLidxGen' = -1
    /\ lidxAttached' = FALSE
    /\ lidxSnapGen' = 0
    /\ lidxBoundGen' = 0
    /\ lidxMaxPid' = 0
    /\ baseDir' = InitBaseDir
    /\ retired' = {}
    /\ delta' = EmptyDelta
    /\ readerState' = [r \in Readers |-> IdleReader]
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid>>

\* Crash recovery: reopens durable `(durableNum, durableHash)` with `.lidx` safely detached.
Recover ==
    /\ crashed
    /\ crashed' = FALSE
    /\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, rollbackFloor, ckptInFlight, ckptSnapLidxGen,
                   lidxAttached, lidxSnapGen, lidxBoundGen, lidxMaxPid,
                   baseDir, retired, delta, readerState>>

Next ==
    \/ \E r \in Readers : ReaderBegin(r) \/ ReaderEnd(r)
    \/ \E b \in Buckets, v \in {0, 2}, f \in Forks : CommitBlock(b, v, f)
    \/ \E d \in 1..RingCap : ReorgRollback(d)
    \/ \E s \in 1..RingCap : ExplicitSeal(s)
    \/ AsyncCkptStart
    \/ AsyncCkptComplete
    \/ RebuildLidx
    \/ DetachLidx
    \/ CompactDetachLidx
    \/ PowerCut
    \/ Recover

Spec == Init /\ [][Next]_vars

FairSpec ==
    Spec
    /\ \A r \in Readers : WF_vars(ReaderEnd(r))
    /\ WF_vars(Recover)
    /\ WF_vars(AsyncCkptStart)
    /\ WF_vars(AsyncCkptComplete)

\* ======================= SAFETY INVARIANTS =======================

ParentChainLinkageAndFloorSafety ==
    /\ ckptInFlight <= rollbackFloor
    /\ rollbackFloor <= Len(ring)
    /\ Len(ring) <= RingCap
    /\ (Len(ring) > 0 =>
          /\ ring[1].parentNum = durableNum
          /\ ring[1].parentHash = durableHash
          /\ ring[1].num = durableNum + 1)
    /\ \A i \in 1..Len(ring) :
          /\ ring[i].num = ring[i].parentNum + 1
          /\ ring[i].hash.num = ring[i].num
          /\ (i > 1 =>
                /\ ring[i].parentNum = ring[i - 1].num
                /\ ring[i].parentHash = ring[i - 1].hash)

M58LookupOutcome(attached, bSnapGen, bBoundGen, bDir, retSet, dOv, snapGen, pids, expDurableVal, b) ==
    IF ~attached \/ bBoundGen # snapGen
    THEN "Fallback"
    ELSE IF bDir[b].birthGen <= bSnapGen /\ bDir[b].pid \notin retSet
         THEN IF pids[b] = bDir[b].pid
                 /\ diskPage[bDir[b].pid].birthGen = bDir[b].birthGen
                 /\ diskPage[bDir[b].pid].val = expDurableVal[b]
              THEN "ExactBaseHit"
              ELSE "UNSOUND_STALE_OR_RECYCLED_LEAF"
         ELSE IF dOv[b].present /\ dOv[b].birthGen <= bBoundGen
              THEN IF pids[b] = dOv[b].pid
                      /\ diskPage[dOv[b].pid].birthGen = dOv[b].birthGen
                      /\ diskPage[dOv[b].pid].val = expDurableVal[b]
                   THEN "ExactDeltaHit"
                   ELSE "UNSOUND_STALE_OR_RECYCLED_LEAF"
              ELSE "Fallback"

SnapshotM58Safe(attached, bSnapGen, bBoundGen, bDir, retSet, dOv, snapGen, pids, ovPres, ovVals, expDurable, expHead) ==
    /\ (attached => bBoundGen = snapGen /\ bSnapGen <= bBoundGen)
    /\ LET physVals == [b \in Buckets |-> diskPage[pids[b]].val]
       IN \A b \in Buckets :
            /\ diskPage[pids[b]].birthGen <= snapGen
            \* Non-circular physical durable vs independent `logicalDurable` check:
            /\ physVals[b] = expDurable[b]
            \* Non-circular overlay-first lookup vs independent `logicalAfter` (`HeadLogical`):
            /\ FoldedOverlayVal(physVals, ovPres, ovVals, b) = expHead[b]
            \* Accelerated M58 Base+Delta lookup matches authoritative tree + independent oracle:
            /\ M58LookupOutcome(attached, bSnapGen, bBoundGen, bDir, retSet, dOv, snapGen, pids, expDurable, b)
                 \in {"Fallback", "ExactBaseHit", "ExactDeltaHit"}

M58BaseDeltaLookupRefinement ==
    /\ LET headOvPres == [b \in Buckets |-> OverlayHas(ring, b)]
           headOvVals == [b \in Buckets |-> IF OverlayHas(ring, b) THEN OverlayLookupVal(ring, b) ELSE 0]
       IN SnapshotM58Safe(
            lidxAttached, lidxSnapGen, lidxBoundGen, baseDir, retired, delta,
            diskGen, livePid, headOvPres, headOvVals, logicalDurable, HeadLogical)
    /\ \A r \in Readers :
         readerState[r].active =>
           SnapshotM58Safe(
             readerState[r].snapLidxAttached,
             readerState[r].snapLidxSnapGen,
             readerState[r].snapLidxBoundGen,
             readerState[r].snapBaseDir,
             readerState[r].snapRetired,
             readerState[r].snapDelta,
             readerState[r].snapGen,
             readerState[r].snapPid,
             readerState[r].snapOvPresent,
             readerState[r].snapOvVal,
             readerState[r].snapLogicalDurable,
             readerState[r].snapLogicalHead)

M58DeltaDisjointAndBounded ==
    lidxAttached =>
      /\ lidxBoundGen = diskGen
      /\ lidxSnapGen <= lidxBoundGen
      /\ Cardinality(retired) <= MaxRetired
      /\ Cardinality(DeltaActiveBuckets(delta)) <= MaxDeltaSpans
      /\ \A b \in Buckets :
           (baseDir[b].pid # livePid[b] \/ diskPage[baseDir[b].pid].birthGen # baseDir[b].birthGen) =>
             (baseDir[b].pid \in retired)
      /\ \A b \in Buckets :
           delta[b].present =>
             /\ delta[b].pid = livePid[b]
             /\ diskPage[delta[b].pid].birthGen = delta[b].birthGen
             /\ delta[b].birthGen > lidxSnapGen
             /\ delta[b].birthGen <= lidxBoundGen
             /\ (baseDir[b].pid \in retired)

ReaderPinAndCrashDurability ==
    /\ \A b \in Buckets : diskPage[livePid[b]].birthGen <= diskGen
    /\ \A r \in Readers :
         readerState[r].active =>
           \A b \in Buckets : diskPage[readerState[r].snapPid[b]].birthGen <= readerState[r].snapGen
    /\ (crashed => ~lidxAttached /\ Len(ring) = 0 /\ rollbackFloor = 0 /\ ckptInFlight = 0)

\* ======================= TEMPORAL & ACTION PROPERTIES =======================

DurableHeightMonotonic ==
    [][durableNum' >= durableNum]_vars

DurablePromotionExact ==
    [][ /\ (durableNum' = durableNum =>
              /\ durableHash' = durableHash
              /\ logicalDurable' = logicalDurable)
        /\ (durableNum' # durableNum =>
              /\ ckptInFlight > 0
              /\ ckptInFlight <= Len(ring)
              /\ durableNum' = ring[ckptInFlight].num
              /\ durableHash' = ring[ckptInFlight].hash
              /\ logicalDurable' = ring[ckptInFlight].logicalAfter
              /\ ring' = SubSeq(ring, ckptInFlight + 1, Len(ring))
              /\ rollbackFloor' = rollbackFloor - ckptInFlight
              /\ ckptInFlight' = 0) ]_vars

SealedPrefixImmutable ==
    [][ (durableNum' = durableNum /\ ~crashed') =>
          /\ rollbackFloor' >= rollbackFloor
          /\ (ckptInFlight > 0 => ckptInFlight' = ckptInFlight)
          /\ Len(ring') >= rollbackFloor
          /\ \A i \in 1..(IF Len(ring) <= Len(ring') THEN Len(ring) ELSE Len(ring')) :
                ring'[i] = ring[i] ]_vars

AlwaysEventuallyRecoveredAndDrained ==
    []<>(~crashed /\ ckptInFlight = 0 /\ rollbackFloor = 0)

=============================================================================
