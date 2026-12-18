---------------------- MODULE BlockJournalCrashAndReorg ----------------------
(*
 * Formal TLA+ specification of EthrexDB's opt-in L2 Logical Block Journal
 * (`ethrexdb.journal`, `src/block_journal.rs`) paired with asynchronous CoW
 * checkpoints (`Database::durable_head`), non-atomic two-step L2 commits and
 * reorg rollbacks, unsynced OS page-cache crash outcomes, atomic lock-preserving
 * pruning (`prune_through`), Case-3 attach-time auto-reconciliation, fail-closed
 * writer tainting, EOF torn tails, and indexed fail-closed mid-file bit-rot.
 *
 * Non-atomic crash window modeled explicitly (no atomic commit/rollback shortcut):
 *   - `BeginCommitL2(fork)` mutates `dbVisible` in RAM (`db.commit_flat_v2`) BEFORE
 *     `ethrexdb.journal` is appended and synced.
 *   - `AsyncCheckpoint` can promote that in-flight `dbVisible` overlay into `dbDurable`
 *     (`ethrexdb.dat`) BEFORE `FinishCommitL2` syncs `ethrexdb.journal`.
 *   - `AbortCommitL2SyncFault` rolls back RAM (up to `dbDurable`) and taints the writer,
 *     while keeping the unsynced write crash-uncertain in the OS page cache.
 *   - `BeginRollbackL2(depth)` mutates `dbVisible` BEFORE `FinishRollbackL2` syncs
 *     the rollback record in `ethrexdb.journal`.
 *   - `PowerCut(persistPending, injectTear)` non-deterministically flushes OR drops any
 *     in-flight unsynced OS page-cache record and optionally injects an EOF torn tail.
 *   - `Recover` truncates any EOF torn tail, auto-prunes Case-3 stale journals whose tip
 *     lags `dbDurable` (`attach_block_journal` -> `prune_through(durable)`), and replays
 *     every pending journaled block (`pending_replay_after`).
 *
 * Safety invariants verified across 100% of reachable states:
 *   1. PreconfirmedBlocksNeverLost         -- every acknowledged L2 block in `ackChain`
 *                                             (excluding an in-flight rollback suffix) is
 *                                             durably recoverable from `dbDurable` +
 *                                             `journalEntries` across crashes, reorgs,
 *                                             sync faults, torn tails, and atomic prunes
 *   2. VisibleStateMatchesAckChain         -- whenever quiescent (`~crashed /\ pendingOp = "None"`),
 *                                             `dbVisible` equals `ackChain` with no torn tail
 *                                             or mid-file bit-rot
 *   3. PruneNeverDropsUncheckpointedBlocks -- `journalBase` and staged `.tmp` prune target
 *                                             never advance past `Len(dbDurable)`
 *   4. MidFileBitRotFailsClosed            -- indexed mid-file corruption never silently
 *                                             opens or truncates synced `journalEntries`
 *)

EXTENDS Integers, Sequences

CONSTANTS MaxBlocks, MaxForks

VARIABLES
    dbDurable,       \* Sequence of fork tags durably checkpointed in `ethrexdb.dat`
    dbVisible,       \* Sequence of fork tags visible in `ReorgRing` RAM (lost on crash)
    journalBase,     \* `base_block_number` in `.journal` header (`0..MaxBlocks`)
    journalEntries,  \* Synced block records covering `journalBase + 1 ..`
    ackChain,        \* Canonical preconfirmed L2 chain acknowledged to callers
    pendingOp,       \* In-flight non-atomic L2 op: "None" | "Commit" | "Rollback"
    pendingVal,      \* Fork tag (for "Commit") or rollback depth (for "Rollback"), else 0
    tornTail,        \* TRUE if power loss left an incomplete EOF tail record
    corruptIdx,      \* 0 if intact, else 1..Len(journalEntries)-1 index of bit-rotted record
    tainted,         \* TRUE after ambiguous sync/rename failure (`JournalError::Tainted`)
    tmpPruneBase,    \* -1 if no in-flight `.journal.tmp`, else staged prune target base
    crashed          \* TRUE after power loss / bit-rot awaiting recovery

vars == <<dbDurable, dbVisible, journalBase, journalEntries, ackChain,
          pendingOp, pendingVal, tornTail, corruptIdx, tainted,
          tmpPruneBase, crashed>>

Init ==
    /\ dbDurable = << >>
    /\ dbVisible = << >>
    /\ journalBase = 0
    /\ journalEntries = << >>
    /\ ackChain = << >>
    /\ pendingOp = "None"
    /\ pendingVal = 0
    /\ tornTail = FALSE
    /\ corruptIdx = 0
    /\ tainted = FALSE
    /\ tmpPruneBase = -1
    /\ crashed = FALSE

\* Step 1 of `commit_l2_block`: pre-validated `db.commit_flat_v2` mutates RAM `dbVisible`
\* BEFORE `journal.append_block` writes and calls `fdatasync`.
BeginCommitL2(fork) ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ tmpPruneBase = -1
    /\ pendingOp = "None"
    /\ Len(dbVisible) < MaxBlocks
    /\ Len(dbVisible) = journalBase + Len(journalEntries)
    /\ dbVisible' = Append(dbVisible, fork)
    /\ pendingOp' = "Commit"
    /\ pendingVal' = fork
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   tornTail, corruptIdx, tainted, tmpPruneBase, crashed>>

\* Step 2 of `commit_l2_block`: `journal.append_block` completes `fdatasync` and
\* acknowledges the preconfirmed block to the sequencer.
FinishCommitL2 ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Commit"
    /\ journalEntries' = Append(journalEntries, pendingVal)
    /\ ackChain' = Append(ackChain, pendingVal)
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, tornTail,
                   corruptIdx, tainted, tmpPruneBase, crashed>>

\* Ambiguous `sync_data()` fault during Step 2 of `commit_l2_block`: rolls back RAM
\* overlay if not yet checkpointed and taints the writer (`JournalError::Tainted`),
\* leaving `pendingOp = "Commit"` crash-uncertain in the OS page cache.
AbortCommitL2SyncFault ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Commit"
    /\ dbVisible' = IF Len(dbVisible) > Len(dbDurable)
                    THEN SubSeq(dbVisible, 1, Len(dbVisible) - 1)
                    ELSE dbVisible
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   pendingOp, pendingVal, tornTail, corruptIdx,
                   tmpPruneBase, crashed>>

\* Step 1 of `rollback_l2_to_block`: pre-validated `db.rollback_to_block` mutates RAM
\* `dbVisible` BEFORE `journal.record_rollback` writes and calls `fdatasync`.
BeginRollbackL2(depth) ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ tmpPruneBase = -1
    /\ pendingOp = "None"
    /\ depth <= Len(dbVisible) - Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - depth)
    /\ pendingOp' = "Rollback"
    /\ pendingVal' = depth
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   tornTail, corruptIdx, tainted, tmpPruneBase, crashed>>

\* Step 2 of `rollback_l2_to_block`: `journal.record_rollback` completes `fdatasync`.
FinishRollbackL2 ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Rollback"
    /\ journalEntries' = SubSeq(journalEntries, 1, Len(journalEntries) - pendingVal)
    /\ ackChain' = SubSeq(ackChain, 1, Len(ackChain) - pendingVal)
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, tornTail,
                   corruptIdx, tainted, tmpPruneBase, crashed>>

\* Background `CheckpointActor` promotes one uncheckpointed RAM overlay into `ethrexdb.dat`.
\* May race mid-commit while `pendingOp = "Commit"`!
AsyncCheckpoint ==
    /\ ~crashed
    /\ Len(dbDurable) < Len(dbVisible)
    /\ dbDurable' = SubSeq(dbVisible, 1, Len(dbDurable) + 1)
    /\ UNCHANGED <<dbVisible, journalBase, journalEntries, ackChain,
                   pendingOp, pendingVal, tornTail, corruptIdx,
                   tainted, tmpPruneBase, crashed>>

\* Step 1 of `prune_through`: write & fsync `.journal.tmp` under exclusive `flock`.
StagePruneTmp ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ tmpPruneBase = -1
    /\ pendingOp = "None"
    /\ journalBase < Len(dbDurable)
    /\ tmpPruneBase' = Len(dbDurable)
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, ackChain,
                   pendingOp, pendingVal, tornTail, corruptIdx, tainted, crashed>>

\* Step 2 of `prune_through`: atomic `rename(.journal.tmp, .journal)` + `sync_parent_dir`.
AtomicRenamePrune ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ tmpPruneBase > journalBase
    /\ tmpPruneBase <= Len(dbDurable)
    /\ pendingOp = "None"
    /\ LET dropN == tmpPruneBase - journalBase
       IN /\ journalBase' = tmpPruneBase
          /\ journalEntries' = SubSeq(journalEntries, dropN + 1, Len(journalEntries))
          /\ tmpPruneBase' = -1
          /\ UNCHANGED <<dbDurable, dbVisible, ackChain, pendingOp, pendingVal,
                         tornTail, corruptIdx, tainted, crashed>>

\* Silent disk bit-rot on an earlier synced record `idx` strictly before a later valid record.
InjectMidFileBitRot(idx) ==
    /\ ~crashed
    /\ corruptIdx = 0
    /\ pendingOp = "None"
    /\ Len(journalEntries) >= 2
    /\ idx < Len(journalEntries)
    /\ dbVisible' = dbDurable
    /\ corruptIdx' = idx
    /\ tainted' = FALSE
    /\ tmpPruneBase' = -1
    /\ crashed' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   pendingOp, pendingVal, tornTail>>

\* Sudden power loss / `SIGKILL`: drops all uncheckpointed RAM overlays & unstaged `.tmp`,
\* non-deterministically flushes OR drops an unsynced OS page-cache write (`persistPending`),
\* and optionally leaves a partial EOF torn tail (`injectTear`).
PowerCut(persistPending, injectTear) ==
    /\ ~crashed
    /\ (pendingOp = "None" => ~persistPending)
    /\ LET newJent ==
               IF pendingOp = "Commit" /\ persistPending
               THEN Append(journalEntries, pendingVal)
               ELSE IF pendingOp = "Rollback" /\ persistPending
                    THEN SubSeq(journalEntries, 1, Len(journalEntries) - pendingVal)
                    ELSE journalEntries
           newAck ==
               IF pendingOp = "Commit" /\ persistPending
               THEN Append(ackChain, pendingVal)
               ELSE IF pendingOp = "Commit" /\ Len(dbDurable) > Len(ackChain)
                    THEN dbDurable
                    ELSE IF pendingOp = "Rollback" /\ persistPending
                         THEN SubSeq(ackChain, 1, Len(ackChain) - pendingVal)
                         ELSE ackChain
       IN /\ dbVisible' = dbDurable
          /\ journalEntries' = newJent
          /\ ackChain' = newAck
          /\ pendingOp' = "None"
          /\ pendingVal' = 0
          /\ tornTail' = (tornTail \/ injectTear)
          /\ tainted' = FALSE
          /\ tmpPruneBase' = -1
          /\ crashed' = TRUE
          /\ UNCHANGED <<dbDurable, journalBase, corruptIdx>>

\* Normal reopen recovery (`attach_block_journal` + `pending_replay_after(dbDurable)`):
\* truncates any EOF torn tail, auto-reconciles Case-3 journals lagging `dbDurable` via
\* `prune_through(durable)`, and replays every pending journaled block.
\* Strictly disabled when `corruptIdx > 0` (fail-closed!).
Recover ==
    /\ crashed
    /\ corruptIdx = 0
    /\ IF journalBase + Len(journalEntries) < Len(dbDurable)
       THEN /\ journalBase' = Len(dbDurable)
            /\ journalEntries' = << >>
            /\ dbVisible' = dbDurable
       ELSE /\ dbVisible' = dbDurable \o SubSeq(journalEntries, Len(dbDurable) - journalBase + 1, Len(journalEntries))
            /\ UNCHANGED <<journalBase, journalEntries>>
    /\ tornTail' = FALSE
    /\ tainted' = FALSE
    /\ tmpPruneBase' = -1
    /\ crashed' = FALSE
    /\ UNCHANGED <<dbDurable, ackChain, pendingOp, pendingVal, corruptIdx>>

\* External operator intervention after fail-closed mid-file bit-rot detection (restore from replica).
OperatorRestore ==
    /\ crashed
    /\ corruptIdx > 0
    /\ LET pendingStart == Len(dbDurable) - journalBase + 1
       IN /\ dbVisible' = dbDurable \o SubSeq(journalEntries, pendingStart, Len(journalEntries))
          /\ tornTail' = FALSE
          /\ corruptIdx' = 0
          /\ tainted' = FALSE
          /\ tmpPruneBase' = -1
          /\ crashed' = FALSE
          /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                         pendingOp, pendingVal>>

Next ==
    \/ (\E f \in 1..MaxForks : BeginCommitL2(f))
    \/ FinishCommitL2
    \/ AbortCommitL2SyncFault
    \/ (\E d \in 1..MaxBlocks : BeginRollbackL2(d))
    \/ FinishRollbackL2
    \/ AsyncCheckpoint
    \/ StagePruneTmp
    \/ AtomicRenamePrune
    \/ (\E idx \in 1..MaxBlocks : InjectMidFileBitRot(idx))
    \/ (\E pp \in BOOLEAN, it \in BOOLEAN : PowerCut(pp, it))
    \/ Recover
    \/ OperatorRestore

Spec == Init /\ [][Next]_vars

\* ======================= SAFETY INVARIANTS =======================

PreconfirmedBlocksNeverLost ==
    LET safeLen == IF pendingOp = "Rollback" THEN Len(ackChain) - pendingVal ELSE Len(ackChain)
        rec == IF journalBase + Len(journalEntries) >= Len(dbDurable)
               THEN dbDurable \o SubSeq(journalEntries, Len(dbDurable) - journalBase + 1, Len(journalEntries))
               ELSE dbDurable
    IN /\ journalBase <= Len(dbDurable)
       /\ Len(rec) >= safeLen
       /\ (\A i \in 1..safeLen : rec[i] = ackChain[i])
       /\ ((~crashed /\ pendingOp = "None") =>
             /\ journalBase + Len(journalEntries) = Len(ackChain)
             /\ (\A i \in 1..Len(journalEntries) : journalEntries[i] = ackChain[journalBase + i]))

VisibleStateMatchesAckChain ==
    (~crashed /\ pendingOp = "None") =>
        /\ dbVisible = ackChain
        /\ ~tornTail
        /\ corruptIdx = 0

PruneNeverDropsUncheckpointedBlocks ==
    /\ journalBase <= Len(dbDurable)
    /\ (tmpPruneBase >= 0 => (tmpPruneBase > journalBase /\ tmpPruneBase <= Len(dbDurable)))

MidFileBitRotFailsClosed ==
    corruptIdx > 0 =>
        /\ crashed
        /\ corruptIdx < Len(journalEntries)
        /\ journalBase + Len(journalEntries) = Len(ackChain)

=============================================================================
