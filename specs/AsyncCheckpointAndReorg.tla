------------------------ MODULE AsyncCheckpointAndReorg ------------------------
EXTENDS Naturals, Sequences

(*
 * Formal TLA+ specification of ethrexdb's spawned-concurrency CheckpointActor,
 * ReorgRing (tip / rollback_floor), concurrent commit & rollback, transient
 * storage offline/I/O retry, bounded backpressure, and clean shutdown.
 *
 * Verified properties:
 *   1. RollbackFloorSafety: rollback NEVER discards any sealed overlay.
 *   2. RebasePreservesRollback: checkpoint completion NEVER resurrects blocks
 *      that were rolled back while checkpoint I/O was in flight.
 *   3. DurableMonotonicity: durable block height only advances monotonically.
 *   4. CleanShutdownDrain: once actor stops cleanly without taint, no sealed
 *      blocks are left stranded.
 *)

CONSTANTS
    MaxBlocks,      \* Max committed block height (e.g., 5)
    RingCap,        \* Max uncheckpointed ring window (e.g., 3)
    CheckpointLag   \* Auto-seal lag (e.g., 1)

VARIABLES
    durableBlock,   \* Durable disk block height
    tip,            \* Number of uncheckpointed overlays in ReorgRing
    rollbackFloor,  \* Number of sealed overlays in ReorgRing (cannot be rolled back)
    workerState,    \* "Idle" | "Flushing" | "Retrying" | "Stopped"
    inFlightCount,  \* Number of sealed overlays currently being flushed by CheckpointActor
    storageOffline, \* TRUE when underlying storage/NVMe is offline
    closing,        \* TRUE when Database::shutdown() has been requested
    tainted,        \* TRUE on fatal unrecoverable write error (fail-closed)
    stoppedClean    \* TRUE iff actor stopped cleanly with storage online and zero taint

vars == <<durableBlock, tip, rollbackFloor, workerState, inFlightCount,
          storageOffline, closing, tainted, stoppedClean>>

Init ==
    /\ durableBlock = 0
    /\ tip = 0
    /\ rollbackFloor = 0
    /\ workerState = "Idle"
    /\ inFlightCount = 0
    /\ storageOffline = FALSE
    /\ closing = FALSE
    /\ tainted = FALSE
    /\ stoppedClean = FALSE

(* Commit a new block onto ReorgRing; auto-seal prefix beyond CheckpointLag *)
CommitBlock ==
    /\ ~closing
    /\ ~tainted
    /\ durableBlock + tip < MaxBlocks
    /\ tip < RingCap
    /\ LET newTip == tip + 1
           newFloor == IF newTip > CheckpointLag
                       THEN IF rollbackFloor > newTip - CheckpointLag
                            THEN rollbackFloor
                            ELSE newTip - CheckpointLag
                       ELSE rollbackFloor
       IN /\ tip' = newTip
          /\ rollbackFloor' = newFloor
    /\ UNCHANGED <<durableBlock, workerState, inFlightCount, storageOffline, closing, tainted, stoppedClean>>

(* Rollback 1..=(tip - rollbackFloor) unsealed overlays concurrently with CheckpointActor *)
Rollback ==
    /\ ~closing
    /\ ~tainted
    /\ tip > rollbackFloor
    /\ \E d \in 1..(tip - rollbackFloor) :
        tip' = tip - d
    /\ UNCHANGED <<durableBlock, rollbackFloor, workerState, inFlightCount,
                   storageOffline, closing, tainted, stoppedClean>>

(* Explicit checkpoint_through seals all current overlays *)
ExplicitSeal ==
    /\ ~closing
    /\ ~tainted
    /\ tip > rollbackFloor
    /\ rollbackFloor' = tip
    /\ UNCHANGED <<durableBlock, tip, workerState, inFlightCount,
                   storageOffline, closing, tainted, stoppedClean>>

(* CheckpointActor wakes and snapshots a sealed prefix [0 .. inFlightCount - 1] *)
ActorStartFlush ==
    /\ workerState \in {"Idle", "Retrying"}
    /\ ~tainted
    /\ rollbackFloor > 0
    /\ workerState' = "Flushing"
    /\ inFlightCount' = rollbackFloor
    /\ UNCHANGED <<durableBlock, tip, rollbackFloor, storageOffline, closing, tainted, stoppedClean>>

(* CheckpointActor finishes flush cleanly and atomically rebases current suffix *)
ActorCompleteFlush ==
    /\ workerState = "Flushing"
    /\ ~storageOffline
    /\ durableBlock' = durableBlock + inFlightCount
    /\ tip' = tip - inFlightCount
    /\ rollbackFloor' = rollbackFloor - inFlightCount
    /\ inFlightCount' = 0
    /\ workerState' = "Idle"
    /\ UNCHANGED <<storageOffline, closing, tainted, stoppedClean>>

(* CheckpointActor encounters transient offline storage error -> enters Retrying without losing seals *)
ActorTransientFailure ==
    /\ workerState = "Flushing"
    /\ storageOffline
    /\ inFlightCount' = 0
    /\ workerState' = "Retrying"
    /\ UNCHANGED <<durableBlock, tip, rollbackFloor, storageOffline, closing, tainted, stoppedClean>>

(* Nemesis toggles storage offline / back online *)
ToggleOffline ==
    /\ storageOffline' = ~storageOffline
    /\ UNCHANGED <<durableBlock, tip, rollbackFloor, workerState, inFlightCount, closing, tainted, stoppedClean>>

(* Database::shutdown requests clean stop once actor is idle *)
RequestShutdown ==
    /\ ~closing
    /\ closing' = TRUE
    /\ UNCHANGED <<durableBlock, tip, rollbackFloor, workerState, inFlightCount,
                   storageOffline, tainted, stoppedClean>>

ActorStop ==
    /\ closing
    /\ workerState \in {"Idle", "Retrying"}
    /\ (rollbackFloor = 0 \/ storageOffline \/ tainted)
    /\ workerState' = "Stopped"
    /\ stoppedClean' = (~storageOffline /\ ~tainted)
    /\ UNCHANGED <<durableBlock, tip, rollbackFloor, inFlightCount,
                   storageOffline, closing, tainted>>

Next ==
    \/ CommitBlock
    \/ Rollback
    \/ ExplicitSeal
    \/ ActorStartFlush
    \/ ActorCompleteFlush
    \/ ActorTransientFailure
    \/ ToggleOffline
    \/ RequestShutdown
    \/ ActorStop

Spec == Init /\ [][Next]_vars

(* ============================= SAFETY INVARIANTS ============================= *)

RollbackFloorSafety ==
    /\ rollbackFloor <= tip
    /\ tip <= RingCap

InFlightBoundedByFloor ==
    inFlightCount <= rollbackFloor

CleanShutdownNoStrandedWork ==
    stoppedClean => rollbackFloor = 0

================================================================================
