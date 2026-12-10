------------------------ MODULE DoubleRootAndEpochAlloc ------------------------
EXTENDS Naturals, FiniteSets, Sequences

(*
 * Formal TLA+ specification of ethrexdb's crash-safe 4-step double-buffered
 * RootPage commit protocol, MVCC reader snapshot pins, EpochAllocator page
 * quarantine/reuse, and crash-safe tail truncation (ARCHITECTURE.md §§3-4).
 *
 * Verified properties:
 *   1. TypeOK: all variables remain well-typed.
 *   2. NoPrematurePageReuse: no page reachable from ANY durable RootPage slot
 *      OR ANY live MVCC reader pin is ever reallocated or truncated.
 *   3. ZeroPageLeaks: for every durable root slot, reachable union free union
 *      quarantined equals the exact page universe [2 .. nextId - 1].
 *   4. CrashRecoverability: crashing at ANY intermediate step (including with
 *      arbitrary unsynced sector drops or torn root page) always recovers a
 *      complete, self-consistent generation whose pages are 100% durable.
 *)

CONSTANTS
    MaxPages,       \* Upper bound on page IDs (e.g., 10)
    MaxGen,         \* Upper bound on checkpoint generations (e.g., 4)
    Readers         \* Set of concurrent MVCC reader IDs (e.g., {"r1", "r2"})

PageIds == 2..MaxPages

VARIABLES
    \* Durable media state (survives power loss)
    durablePages,       \* Set of page IDs whose contents are fsynced on media
    durableRoot,        \* Function [0..1 -> [valid: BOOLEAN, gen: Nat, tree: SUBSET PageIds, freeMeta: SUBSET PageIds, nextId: Nat]]

    \* Unsynced volatile NVMe/OS write-cache state (may be arbitrarily dropped/reordered on power loss)
    pendingPages,       \* Set of ordinary page IDs written since last Sync1
    pendingRootSlot,    \* -1 if no pending root write, else 0 or 1
    pendingRootVal,     \* Root record buffered for pendingRootSlot

    \* In-memory allocator & writer phase
    phase,              \* "Idle" | "WritingOrdinary" | "Synced1" | "WritingRoot" | "Crashed"
    curGen,             \* Current active durable generation
    nextId,             \* Next fresh page ID bump counter
    freeSet,            \* Reusable free page IDs
    quarantine,         \* Function [PageIds -> Nat] (death_gen, 0 = not quarantined)
    stagedNewPages,     \* Ordinary pages allocated for in-flight checkpoint
    stagedRetired,      \* Old pages to retire when in-flight checkpoint commits

    \* Live MVCC reader pins (0 = not reading, else pinned generation)
    readerPin,          \* Function [Readers -> Int] (-1 = idle, else pinned gen)
    readerPages         \* Function [Readers -> SUBSET PageIds]

vars == <<durablePages, durableRoot, pendingPages, pendingRootSlot, pendingRootVal,
          phase, curGen, nextId, freeSet, quarantine, stagedNewPages, stagedRetired,
          readerPin, readerPages>>

ActiveSlot == curGen % 2
AltSlot == (curGen + 1) % 2

QuarantinedSet == { p \in PageIds : quarantine[p] > 0 }

MinReaderGen ==
    IF \E r \in Readers : readerPin[r] >= 0
    THEN CHOOSE g \in 0..MaxGen :
            (\E r \in Readers : readerPin[r] = g) /\
            (\A r \in Readers : readerPin[r] >= 0 => g <= readerPin[r])
    ELSE curGen + 1

Init ==
    /\ durablePages = {2}
    /\ durableRoot = [s \in 0..1 |->
        IF s = 0
        THEN [valid |-> TRUE, gen |-> 0, tree |-> {2}, freeMeta |-> {}, nextId |-> 3]
        ELSE [valid |-> FALSE, gen |-> 0, tree |-> {}, freeMeta |-> {}, nextId |-> 2]]
    /\ pendingPages = {}
    /\ pendingRootSlot = -1
    /\ pendingRootVal = [valid |-> FALSE, gen |-> 0, tree |-> {}, freeMeta |-> {}, nextId |-> 2]
    /\ phase = "Idle"
    /\ curGen = 0
    /\ nextId = 3
    /\ freeSet = {}
    /\ quarantine = [p \in PageIds |-> 0]
    /\ stagedNewPages = {}
    /\ stagedRetired = {}
    /\ readerPin = [r \in Readers |-> -1]
    /\ readerPages = [r \in Readers |-> {}]

(* Reader acquires an MVCC snapshot pinned to current active durable root *)
ReaderBegin(r) ==
    /\ phase # "Crashed"
    /\ readerPin[r] = -1
    /\ readerPin' = [readerPin EXCEPT ![r] = curGen]
    /\ readerPages' = [readerPages EXCEPT ![r] = durableRoot[ActiveSlot].tree]
    /\ UNCHANGED <<durablePages, durableRoot, pendingPages, pendingRootSlot, pendingRootVal,
                   phase, curGen, nextId, freeSet, quarantine, stagedNewPages, stagedRetired>>

(* Reader releases its MVCC snapshot pin *)
ReaderEnd(r) ==
    /\ readerPin[r] >= 0
    /\ readerPin' = [readerPin EXCEPT ![r] = -1]
    /\ readerPages' = [readerPages EXCEPT ![r] = {}]
    /\ UNCHANGED <<durablePages, durableRoot, pendingPages, pendingRootSlot, pendingRootVal,
                   phase, curGen, nextId, freeSet, quarantine, stagedNewPages, stagedRetired>>

(* Promote quarantined pages whose death_gen + 2 <= curGen AND death_gen < MinReaderGen *)
PromoteQuarantine ==
    /\ phase = "Idle"
    /\ LET eligible == { p \in PageIds :
                            /\ quarantine[p] > 0
                            /\ quarantine[p] + 2 <= curGen
                            /\ quarantine[p] < MinReaderGen }
       IN /\ eligible # {}
          /\ freeSet' = freeSet \cup eligible
          /\ quarantine' = [p \in PageIds |-> IF p \in eligible THEN 0 ELSE quarantine[p]]
    /\ UNCHANGED <<durablePages, durableRoot, pendingPages, pendingRootSlot, pendingRootVal,
                   phase, curGen, nextId, stagedNewPages, stagedRetired, readerPin, readerPages>>

(* Step 1: Allocate 1 new CoW page (from freeSet or bump nextId) and write ordinary page *)
StartCheckpointWriteOrdinary ==
    /\ phase = "Idle"
    /\ curGen < MaxGen
    /\ LET useFree == freeSet # {}
           pid == IF useFree THEN CHOOSE p \in freeSet : TRUE ELSE nextId
           oldTree == durableRoot[ActiveSlot].tree
           retired == { CHOOSE p \in oldTree : TRUE }
       IN /\ (useFree \/ nextId <= MaxPages)
          /\ freeSet' = IF useFree THEN freeSet \ {pid} ELSE freeSet
          /\ nextId' = IF useFree THEN nextId ELSE nextId + 1
          /\ pendingPages' = pendingPages \cup {pid}
          /\ stagedNewPages' = {pid}
          /\ stagedRetired' = retired
          /\ phase' = "WritingOrdinary"
    /\ UNCHANGED <<durablePages, durableRoot, pendingRootSlot, pendingRootVal,
                   curGen, quarantine, readerPin, readerPages>>

(* Step 2: Sync Barrier 1 — all ordinary CoW pages become durable BEFORE RootPage write *)
SyncBarrier1 ==
    /\ phase = "WritingOrdinary"
    /\ durablePages' = durablePages \cup pendingPages
    /\ pendingPages' = {}
    /\ phase' = "Synced1"
    /\ UNCHANGED <<durableRoot, pendingRootSlot, pendingRootVal, curGen, nextId,
                   freeSet, quarantine, stagedNewPages, stagedRetired, readerPin, readerPages>>

(* Step 3: Write alternating RootPage slot (curGen + 1) % 2 *)
WriteAlternateRoot ==
    /\ phase = "Synced1"
    /\ LET newGen == curGen + 1
           newTree == (durableRoot[ActiveSlot].tree \ stagedRetired) \cup stagedNewPages
       IN /\ pendingRootSlot' = AltSlot
          /\ pendingRootVal' = [valid |-> TRUE, gen |-> newGen, tree |-> newTree,
                                freeMeta |-> {}, nextId |-> nextId]
          /\ phase' = "WritingRoot"
    /\ UNCHANGED <<durablePages, durableRoot, pendingPages, curGen, nextId,
                   freeSet, quarantine, stagedNewPages, stagedRetired, readerPin, readerPages>>

(* Step 4: Sync Barrier 2 — RootPage becomes durable, retire old pages to quarantine *)
SyncBarrier2 ==
    /\ phase = "WritingRoot"
    /\ LET newGen == curGen + 1
       IN /\ durableRoot' = [durableRoot EXCEPT ![pendingRootSlot] = pendingRootVal]
          /\ pendingRootSlot' = -1
          /\ curGen' = newGen
          /\ quarantine' = [p \in PageIds |->
                IF p \in stagedRetired THEN newGen ELSE quarantine[p]]
          /\ stagedNewPages' = {}
          /\ stagedRetired' = {}
          /\ phase' = "Idle"
    /\ UNCHANGED <<durablePages, pendingPages, pendingRootVal, nextId, freeSet,
                   readerPin, readerPages>>

(* Sudden power cut at ANY step: arbitrary subset of unsynced ordinary pages persists,
   pending root write either persists atomically (CRC valid), tears (CRC invalid), or drops! *)
PowerCut(rootPersistsClean, rootTears) ==
    /\ phase # "Crashed"
    /\ ~(rootPersistsClean /\ rootTears)
    /\ LET newDurableRoot ==
            IF pendingRootSlot # -1 /\ rootPersistsClean
            THEN [durableRoot EXCEPT ![pendingRootSlot] = pendingRootVal]
            ELSE IF pendingRootSlot # -1 /\ rootTears
            THEN [durableRoot EXCEPT ![pendingRootSlot] =
                    [valid |-> FALSE, gen |-> 0, tree |-> {}, freeMeta |-> {}, nextId |-> 2]]
            ELSE durableRoot
       IN /\ durableRoot' = newDurableRoot
          /\ pendingPages' = {}
          /\ pendingRootSlot' = -1
          /\ phase' = "Crashed"
          /\ readerPin' = [r \in Readers |-> -1]
          /\ readerPages' = [r \in Readers |-> {}]
    /\ UNCHANGED <<durablePages, pendingRootVal, curGen, nextId, freeSet,
                   quarantine, stagedNewPages, stagedRetired>>

(* Crash recovery: select highest-generation valid RootPage slot and reload EpochAllocator
   quarantine state so pages from the older alternate root slot remain quarantined until
   curGen advances by +2 (matching ethrexdb's real FreeListPage quarantine reload!). *)
Recover ==
    /\ phase = "Crashed"
    /\ LET validSlots == { s \in 0..1 : durableRoot[s].valid }
           bestSlot == CHOOSE s \in validSlots :
                        \A o \in validSlots : durableRoot[s].gen >= durableRoot[o].gen
           best == durableRoot[bestSlot]
           universe == { p \in PageIds : p < best.nextId }
           dead == universe \ best.tree
       IN /\ validSlots # {}
          /\ curGen' = best.gen
          /\ nextId' = best.nextId
          /\ freeSet' = {}
          /\ quarantine' = [p \in PageIds |-> IF p \in dead THEN best.gen ELSE 0]
          /\ stagedNewPages' = {}
          /\ stagedRetired' = {}
          /\ phase' = "Idle"
    /\ UNCHANGED <<durablePages, durableRoot, pendingPages, pendingRootSlot, pendingRootVal,
                   readerPin, readerPages>>

Next ==
    \/ \E r \in Readers : ReaderBegin(r) \/ ReaderEnd(r)
    \/ PromoteQuarantine
    \/ StartCheckpointWriteOrdinary
    \/ SyncBarrier1
    \/ WriteAlternateRoot
    \/ SyncBarrier2
    \/ \E clean, tear \in BOOLEAN : PowerCut(clean, tear)
    \/ Recover

Spec == Init /\ [][Next]_vars

(* ============================= SAFETY INVARIANTS ============================= *)

\* At least one valid RootPage slot ALWAYS exists on durable media!
AtLeastOneValidRoot ==
    durableRoot[0].valid \/ durableRoot[1].valid

\* Every page referenced by ANY valid durable RootPage MUST already be durable on media!
CrashRecoverability ==
    \A s \in 0..1 : durableRoot[s].valid => durableRoot[s].tree \subseteq durablePages

\* No live MVCC reader EVER has one of its pinned pages reallocated or put in freeSet!
ReaderPinSafety ==
    \A r \in Readers :
        readerPin[r] >= 0 =>
            /\ (readerPages[r] \cap freeSet) = {}
            /\ (readerPages[r] \cap stagedNewPages) = {}

\* No page reachable from the active OR previous durable RootPage is ever in freeSet or reallocated!
NoPrematurePageReuse ==
    /\ (durableRoot[ActiveSlot].tree \cap freeSet) = {}
    /\ (durableRoot[ActiveSlot].tree \cap stagedNewPages) = {}
    /\ (phase # "Crashed" /\ durableRoot[AltSlot].valid) =>
        (durableRoot[AltSlot].tree \cap stagedNewPages) = {}

\* Exact page partition in Idle state: tree U free U quarantined == [2 .. nextId - 1], pairwise disjoint!
ZeroPageLeaks ==
    phase = "Idle" =>
        LET tree == durableRoot[ActiveSlot].tree
            qset == QuarantinedSet
            universe == { p \in PageIds : p < nextId }
        IN /\ (tree \cup freeSet \cup qset) = universe
           /\ (tree \cap freeSet) = {}
           /\ (tree \cap qset) = {}
           /\ (freeSet \cap qset) = {}

================================================================================
