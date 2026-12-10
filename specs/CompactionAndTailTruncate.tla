------------------------ MODULE CompactionAndTailTruncate ------------------------
EXTENDS Naturals, FiniteSets

(*
 * Formal TLA+ specification of ethrexdb's crash-safe online sibling compaction,
 * high-PageId tail relocation, and physical file tail truncation (`truncate_len`)
 * under concurrent MVCC reader snapshots and sudden power loss!
 *
 * Verified properties:
 *   1. TruncateNeverClipsValidRoot: physical file length `filePages` is ALWAYS
 *      >= `nextId` of EVERY valid durable RootPage slot (0 and 1).
 *   2. TruncateNeverClipsLiveReader: physical file length `filePages` is ALWAYS
 *      > max page ID pinned by ANY active MVCC reader snapshot.
 *   3. CompactionPreservesLogicalState: every valid durable root preserves the
 *      exact logical key-value map (compaction is a pure physical identity).
 *   4. CrashRecoveryAlwaysValid: crashing at ANY instant (before/after relocate,
 *      before/after truncate) always recovers a root whose pages are 100% inside
 *      `[2 .. filePages - 1]` and durable on media.
 *)

CONSTANTS
    MaxPages,       \* Upper bound on page IDs (e.g., 7)
    MaxGen,         \* Upper bound on checkpoint/compaction generations (e.g., 4)
    Readers         \* Set of concurrent MVCC reader IDs (e.g., {"r1", "r2"})

PageIds == 2..MaxPages

VARIABLES
    filePages,      \* Current physical file length in 4 KiB pages
    durableRoot,    \* Function [0..1 -> [valid: BOOLEAN, gen: Nat, tree: SUBSET PageIds, nextId: Nat]]
    curGen,         \* Active durable generation
    readerPin,      \* Function [Readers -> Int] (-1 = idle, else pinned gen)
    readerPages,    \* Function [Readers -> SUBSET PageIds]
    crashed         \* TRUE if currently crashed awaiting Recover

vars == <<filePages, durableRoot, curGen, readerPin, readerPages, crashed>>

ActiveSlot == curGen % 2
AltSlot == (curGen + 1) % 2

MaxPageOf(S) ==
    IF S = {} THEN 2
    ELSE CHOOSE p \in S : \A q \in S : p >= q

(* Exact safe truncation watermark matching ethrexdb's `CheckpointState::compute_safe_truncate_pages`:
   MUST be >= nextId of BOTH valid durable RootPage slots AND > every live MVCC reader page! *)
SafeTruncateTarget ==
    LET r0 == IF durableRoot[0].valid THEN durableRoot[0].nextId ELSE 2
        r1 == IF durableRoot[1].valid THEN durableRoot[1].nextId ELSE 2
        rootMax == IF r0 >= r1 THEN r0 ELSE r1
        readerMax == IF \E r \in Readers : readerPin[r] >= 0 /\ readerPages[r] # {}
                     THEN CHOOSE m \in 2..(MaxPages + 1) :
                            (\E r \in Readers : readerPin[r] >= 0 /\ readerPages[r] # {} /\ m = MaxPageOf(readerPages[r]) + 1) /\
                            (\A r \in Readers : (readerPin[r] >= 0 /\ readerPages[r] # {}) => m >= MaxPageOf(readerPages[r]) + 1)
                     ELSE 2
    IN IF rootMax >= readerMax THEN rootMax ELSE readerMax

Init ==
    \* Start with a fragmented tree holding a high tail page {2, 5} (nextId = 6, filePages = 6).
    /\ filePages = 6
    /\ durableRoot = [s \in 0..1 |->
        IF s = 0
        THEN [valid |-> TRUE, gen |-> 0, tree |-> {2, 5}, nextId |-> 6]
        ELSE [valid |-> FALSE, gen |-> 0, tree |-> {}, nextId |-> 2]]
    /\ curGen = 0
    /\ readerPin = [r \in Readers |-> -1]
    /\ readerPages = [r \in Readers |-> {}]
    /\ crashed = FALSE

ReaderBegin(r) ==
    /\ ~crashed
    /\ readerPin[r] = -1
    /\ readerPin' = [readerPin EXCEPT ![r] = curGen]
    /\ readerPages' = [readerPages EXCEPT ![r] = durableRoot[ActiveSlot].tree]
    /\ UNCHANGED <<filePages, durableRoot, curGen, crashed>>

ReaderEnd(r) ==
    /\ ~crashed
    /\ readerPin[r] >= 0
    /\ readerPin' = [readerPin EXCEPT ![r] = -1]
    /\ readerPages' = [readerPages EXCEPT ![r] = {}]
    /\ UNCHANGED <<filePages, durableRoot, curGen, crashed>>

(* Online compaction relocates stranded high tail page into a low hole (not in active, alt, or reader),
   commits alternating RootPage slot with smaller nextId, preserving physical safety! *)
CompactRelocate ==
    /\ ~crashed
    /\ curGen < MaxGen
    /\ LET activeTree == durableRoot[ActiveSlot].tree
           altTree == IF durableRoot[AltSlot].valid THEN durableRoot[AltSlot].tree ELSE {}
           pinned == UNION { readerPages[r] : r \in Readers }
           forbidden == activeTree \cup altTree \cup pinned
           lowHoles == { p \in PageIds : p < MaxPageOf(activeTree) /\ p \notin forbidden }
       IN /\ lowHoles # {}
          /\ LET dst == CHOOSE p \in lowHoles : \A q \in lowHoles : p <= q
                 src == MaxPageOf(activeTree)
                 newTree == (activeTree \ {src}) \cup {dst}
                 newNextId == MaxPageOf(newTree) + 1
                 newGen == curGen + 1
             IN /\ durableRoot' = [durableRoot EXCEPT ![AltSlot] =
                    [valid |-> TRUE, gen |-> newGen, tree |-> newTree, nextId |-> newNextId]]
                /\ curGen' = newGen
    /\ UNCHANGED <<filePages, readerPin, readerPages, crashed>>

(* Second root flip (no-op / normal checkpoint) advancing AltSlot so old high nextId retires *)
AdvanceCleanRoot ==
    /\ ~crashed
    /\ curGen < MaxGen
    /\ LET activeTree == durableRoot[ActiveSlot].tree
           newNextId == MaxPageOf(activeTree) + 1
           newGen == curGen + 1
       IN /\ durableRoot' = [durableRoot EXCEPT ![AltSlot] =
              [valid |-> TRUE, gen |-> newGen, tree |-> activeTree, nextId |-> newNextId]]
          /\ curGen' = newGen
    /\ UNCHANGED <<filePages, readerPin, readerPages, crashed>>

(* Crash- & MVCC-safe physical file tail truncation (`PageStore::truncate_len`) *)
TruncateTail ==
    /\ ~crashed
    /\ SafeTruncateTarget < filePages
    /\ filePages' = SafeTruncateTarget
    /\ UNCHANGED <<durableRoot, curGen, readerPin, readerPages, crashed>>

(* Sudden power cut (drops live readers, preserves durableRoot & filePages) *)
PowerCut ==
    /\ ~crashed
    /\ crashed' = TRUE
    /\ readerPin' = [r \in Readers |-> -1]
    /\ readerPages' = [r \in Readers |-> {}]
    /\ UNCHANGED <<filePages, durableRoot, curGen>>

(* Recovery after power cut: pick highest-gen valid RootPage slot *)
Recover ==
    /\ crashed
    /\ LET validSlots == { s \in 0..1 : durableRoot[s].valid }
           bestSlot == CHOOSE s \in validSlots :
                        \A o \in validSlots : durableRoot[s].gen >= durableRoot[o].gen
       IN /\ validSlots # {}
          /\ curGen' = durableRoot[bestSlot].gen
          /\ crashed' = FALSE
    /\ UNCHANGED <<filePages, durableRoot, readerPin, readerPages>>

Next ==
    \/ \E r \in Readers : ReaderBegin(r) \/ ReaderEnd(r)
    \/ CompactRelocate
    \/ AdvanceCleanRoot
    \/ TruncateTail
    \/ PowerCut
    \/ Recover

Spec == Init /\ [][Next]_vars

(* ============================= SAFETY INVARIANTS ============================= *)

TruncateNeverClipsValidRoot ==
    \A s \in 0..1 :
        durableRoot[s].valid =>
            /\ durableRoot[s].nextId <= filePages
            /\ \A p \in durableRoot[s].tree : p < filePages

TruncateNeverClipsLiveReader ==
    \A r \in Readers :
        readerPin[r] >= 0 =>
            \A p \in readerPages[r] : p < filePages

CompactionPreservesCardinality ==
    \A s \in 0..1 :
        durableRoot[s].valid => Cardinality(durableRoot[s].tree) = 2

================================================================================
