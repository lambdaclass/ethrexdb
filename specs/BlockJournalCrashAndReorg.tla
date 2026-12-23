---------------------- MODULE BlockJournalCrashAndReorg ----------------------
(*
 * Formal TLA+ specification of EthrexDB's opt-in L2 Logical Block Journal
 * (`ethrexdb.journal`, `src/block_journal.rs`) paired with asynchronous CoW
 * checkpoints (`Database::durable_head`), non-atomic two-step L2 commits and
 * reorg rollbacks, unsynced OS page-cache crash outcomes (including explicit
 * separation of `ambiguousCommit` from confirmed `ackChain`), clean write
 * rollback faults, rollback sync faults, atomic lock-preserving pruning
 * (`prune_through`) with post-rename dir-sync faults, two-phase recovery
 * (`Attach` + step-by-step `ReplayOne` + `RollbackUnreplayed`), fail-closed
 * writer tainting, EOF torn tails, and indexed fail-closed mid-file bit-rot.
 *
 * Non-atomic crash window modeled explicitly (no atomic commit/rollback/recover shortcuts):
 *   - `BeginCommitL2(fork)` mutates `dbVisible` in RAM (`db.commit_flat_v2`) BEFORE
 *     `ethrexdb.journal` is appended and synced.
 *   - `AsyncCheckpoint` can promote older overlays (`checkpoint_lag >= 1`), but NEVER
 *     promotes the in-flight un-journaled tip into `dbDurable` (`ethrexdb.dat`) BEFORE
 *     `FinishCommitL2` syncs `ethrexdb.journal` (enforced by `UnsafeCheckpointLag` and
 *     `l2_op_lock` sealing in `EthrexStateStore::checkpoint_through`).
 *   - `AbortCommitL2CleanWriteFault` models a failed `writev` cleaned via `set_len + sync_all`
 *     and RAM rollback without tainting the writer.
 *   - `AbortCommitL2SyncFault` rolls back RAM and taints the writer (`JournalError::Tainted`),
 *     while keeping the unsynced write crash-uncertain in the OS page cache.
 *   - `BeginRollbackL2(depth)` mutates `dbVisible` BEFORE `FinishRollbackL2` syncs
 *     the rollback record; `AbortRollbackL2SyncFault` taints the writer while keeping
 *     the rollback marker crash-uncertain in the OS page cache.
 *   - `StagePruneTmp` -> `AtomicRenamePrune` / `FailPostRenameDirSync` models atomic
 *     `.journal.tmp` compaction and post-rename `sync_parent_dir` failure tainting.
 *   - `PowerCut(persistPending, injectTear)` non-deterministically flushes OR drops any
 *     in-flight unsynced OS page-cache record (tracking an unsynced persisted commit in
 *     `ambiguousCommit` rather than silently mutating `ackChain`) and optionally injects
 *     an EOF torn tail.
 *   - `Attach` strips any EOF torn tail (disabled when `corruptIdx > 0`) leaving
 *     `dbVisible = dbDurable`; `ReplayOne` replays pending blocks one at a time (allowing
 *     crashes and checkpoints mid-replay); `RollbackUnreplayed` models `rollback_l2_to_block`
 *     explicitly truncating unreplayed journal entries before replay completes.
 *
 * Safety invariants verified across 100% of reachable states:
 *   1. PreconfirmedBlocksNeverLost         -- every acknowledged L2 block in `ackChain`
 *                                             (excluding an in-flight rollback suffix) is
 *                                             durably recoverable from `dbDurable` +
 *                                             `journalEntries`, and at most one in-flight
 *                                             `ambiguousCommit` can exist beyond `ackChain`
 *   2. DurableJournalOverlapExact          -- in EVERY state (including crashed/mid-op),
 *                                             `journalEntries` matches `dbDurable` across
 *                                             their full overlap `journalBase+1..Len(dbDurable)`
 *   3. VisibleStateMatchesAckChain         -- whenever quiescent (`~crashed /\ pendingOp = "None"`),
 *                                             `dbVisible` is an exact prefix of `ackChain` (and
 *                                             equals `ackChain` once replay finishes) with no
 *                                             torn tail or mid-file bit-rot
 *   4. PruneNeverDropsUncheckpointedBlocks -- `journalBase` and staged `.tmp` prune target
 *                                             never advance past `Len(dbDurable)`
 *   5. MidFileBitRotFailsClosed            -- indexed mid-file corruption never silently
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
    ambiguousCommit, \* 0 if none, else fork tag of an in-flight commit persisted across PowerCut
    pendingOp,       \* In-flight non-atomic L2 op: "None" | "Commit" | "Rollback"
    pendingVal,      \* Fork tag (for "Commit") or rollback depth (for "Rollback"), else 0
    tornTail,        \* TRUE if power loss left an incomplete EOF tail record
    corruptIdx,      \* 0 if intact, else 1..Len(journalEntries)-1 index of bit-rotted record
    tainted,         \* TRUE after ambiguous sync/rename failure (`JournalError::Tainted`)
    tmpPruneBase,    \* -1 if no in-flight `.journal.tmp`, else staged prune target base
    crashed          \* TRUE after power loss / bit-rot awaiting recovery

vars == <<dbDurable, dbVisible, journalBase, journalEntries, ackChain,
          ambiguousCommit, pendingOp, pendingVal, tornTail, corruptIdx,
          tainted, tmpPruneBase, crashed>>

Init ==
    /\ dbDurable = << >>
    /\ dbVisible = << >>
    /\ journalBase = 0
    /\ journalEntries = << >>
    /\ ackChain = << >>
    /\ ambiguousCommit = 0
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
    /\ ambiguousCommit = 0
    /\ Len(dbVisible) < MaxBlocks
    /\ Len(dbVisible) = journalBase + Len(journalEntries)
    /\ dbVisible' = Append(dbVisible, fork)
    /\ pendingOp' = "Commit"
    /\ pendingVal' = fork
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   tmpPruneBase, crashed>>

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
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, ambiguousCommit,
                   tornTail, corruptIdx, tainted, tmpPruneBase, crashed>>

\* Clean partial-write fault in `append_block`: `set_len + sync_all + seek` truncates the
\* partial write cleanly and `commit_l2_block` rolls back RAM without tainting the writer.
AbortCommitL2CleanWriteFault ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Commit"
    /\ Len(dbVisible) > Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - 1)
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   tmpPruneBase, crashed>>

\* Ambiguous `sync_data()` fault during Step 2 of `commit_l2_block`: rolls back RAM
\* overlay (always uncheckpointed thanks to `checkpoint_lag >= 1`) and taints the writer
\* (`JournalError::Tainted`), leaving `pendingOp = "Commit"` crash-uncertain in OS page cache.
AbortCommitL2SyncFault ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Commit"
    /\ Len(dbVisible) > Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - 1)
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   ambiguousCommit, pendingOp, pendingVal, tornTail,
                   corruptIdx, tmpPruneBase, crashed>>

\* Step 1 of `rollback_l2` / `rollback_l2_to_block`: pre-validated `db.rollback` mutates RAM
\* `dbVisible` BEFORE `journal.record_rollback` writes and calls `fdatasync`.
\* Strictly requires complete replay (`Len(dbVisible) = journalBase + Len(journalEntries)`).
BeginRollbackL2(depth) ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ tmpPruneBase = -1
    /\ pendingOp = "None"
    /\ ambiguousCommit = 0
    /\ Len(dbVisible) = journalBase + Len(journalEntries)
    /\ depth <= Len(dbVisible) - Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - depth)
    /\ pendingOp' = "Rollback"
    /\ pendingVal' = depth
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   tmpPruneBase, crashed>>

\* Step 2 of `rollback_l2` / `rollback_l2_to_block`: `journal.record_rollback` completes `fdatasync`.
FinishRollbackL2 ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Rollback"
    /\ journalEntries' = SubSeq(journalEntries, 1, Len(journalEntries) - pendingVal)
    /\ ackChain' = SubSeq(ackChain, 1, Len(ackChain) - pendingVal)
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, ambiguousCommit,
                   tornTail, corruptIdx, tainted, tmpPruneBase, crashed>>

\* Ambiguous `sync_data()` fault during Step 2 of `rollback_l2*`: taints the writer while
\* leaving the rollback marker crash-uncertain in the OS page cache.
AbortRollbackL2SyncFault ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Rollback"
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries,
                   ackChain, ambiguousCommit, pendingOp, pendingVal,
                   tornTail, corruptIdx, tmpPruneBase, crashed>>

\* Background `CheckpointActor` promotes one uncheckpointed RAM overlay into `ethrexdb.dat`.
\* Enforces `checkpoint_lag >= 1` (`UnsafeCheckpointLag`) and `l2_op_lock`-serialized sealing:
\* never promotes an in-flight un-journaled tip block while `pendingOp = "Commit" /\ ~tainted`.
AsyncCheckpoint ==
    /\ ~crashed
    /\ Len(dbDurable) < Len(dbVisible)
    /\ ((pendingOp = "Commit" /\ ~tainted) => Len(dbDurable) + 1 < Len(dbVisible))
    /\ dbDurable' = SubSeq(dbVisible, 1, Len(dbDurable) + 1)
    /\ UNCHANGED <<dbVisible, journalBase, journalEntries, ackChain,
                   ambiguousCommit, pendingOp, pendingVal, tornTail,
                   corruptIdx, tainted, tmpPruneBase, crashed>>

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
                   ambiguousCommit, pendingOp, pendingVal, tornTail,
                   corruptIdx, tainted, crashed>>

\* Step 2a of `prune_through`: atomic `rename(.journal.tmp, .journal)` + `sync_parent_dir`.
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
          /\ UNCHANGED <<dbDurable, dbVisible, ackChain, ambiguousCommit,
                         pendingOp, pendingVal, tornTail, corruptIdx,
                         tainted, crashed>>

\* Step 2b of `prune_through`: `rename` succeeded but `sync_parent_dir` failed (`CompactionError::PostRename`),
\* leaving the handle swapped to the compacted inode and the writer tainted fail-closed.
FailPostRenameDirSync ==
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
          /\ tainted' = TRUE
          /\ UNCHANGED <<dbDurable, dbVisible, ackChain, ambiguousCommit,
                         pendingOp, pendingVal, tornTail, corruptIdx, crashed>>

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
                   ambiguousCommit, pendingOp, pendingVal, tornTail>>

\* Sudden power loss / `SIGKILL`: drops all uncheckpointed RAM overlays & unstaged `.tmp`,
\* non-deterministically flushes OR drops an unsynced OS page-cache write (`persistPending`),
\* records a persisted unconfirmed commit in `ambiguousCommit` (never silently rewriting
\* `ackChain`), and optionally leaves a partial EOF torn tail (`injectTear`).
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
               IF pendingOp = "Rollback" /\ persistPending
               THEN SubSeq(ackChain, 1, Len(ackChain) - pendingVal)
               ELSE ackChain
           newAmb ==
               IF pendingOp = "Commit" /\ persistPending
               THEN pendingVal
               ELSE ambiguousCommit
       IN /\ dbVisible' = dbDurable
          /\ journalEntries' = newJent
          /\ ackChain' = newAck
          /\ ambiguousCommit' = newAmb
          /\ pendingOp' = "None"
          /\ pendingVal' = 0
          /\ tornTail' = (tornTail \/ injectTear)
          /\ tainted' = FALSE
          /\ tmpPruneBase' = -1
          /\ crashed' = TRUE
          /\ UNCHANGED <<dbDurable, journalBase, corruptIdx>>

\* Phase 1 of reopen recovery (`attach_existing_block_journal`): verifies lineage, atomically
\* rewrites the verified prefix (discarding any EOF torn tail), and leaves `dbVisible = dbDurable`
\* ready for step-by-step replay or explicit `RollbackUnreplayed`. Disabled when `corruptIdx > 0`!
Attach ==
    /\ crashed
    /\ corruptIdx = 0
    /\ tornTail' = FALSE
    /\ tainted' = FALSE
    /\ tmpPruneBase' = -1
    /\ crashed' = FALSE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries,
                   ackChain, ambiguousCommit, pendingOp, pendingVal, corruptIdx>>

\* Phase 2a of recovery (`apply_account_updates_v2` replay step): applies one pending journaled
\* block to `dbVisible`. When replaying a persisted `ambiguousCommit`, adopts it into `ackChain`.
ReplayOne ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ tmpPruneBase = -1
    /\ pendingOp = "None"
    /\ Len(dbVisible) < journalBase + Len(journalEntries)
    /\ LET nextIdx == Len(dbVisible) - journalBase + 1
           nextBlk == journalEntries[nextIdx]
           adoptingAmb == (Len(dbVisible) = Len(ackChain) /\ ambiguousCommit > 0)
       IN /\ dbVisible' = Append(dbVisible, nextBlk)
          /\ ackChain' = IF adoptingAmb THEN Append(ackChain, nextBlk) ELSE ackChain
          /\ ambiguousCommit' = IF adoptingAmb THEN 0 ELSE ambiguousCommit
          /\ UNCHANGED <<dbDurable, journalBase, journalEntries, pendingOp,
                         pendingVal, tornTail, corruptIdx, tainted,
                         tmpPruneBase, crashed>>

\* Phase 2b of recovery (`rollback_l2_to_block(dbVisible)`): explicitly truncates unreplayed
\* journal entries beyond `dbVisible` (synced `Rollback` marker), discarding any `ambiguousCommit`.
RollbackUnreplayed ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ tmpPruneBase = -1
    /\ pendingOp = "None"
    /\ Len(dbVisible) < journalBase + Len(journalEntries)
    /\ journalEntries' = SubSeq(journalEntries, 1, Len(dbVisible) - journalBase)
    /\ ackChain' = SubSeq(ackChain, 1, Len(dbVisible))
    /\ ambiguousCommit' = 0
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, pendingOp, pendingVal,
                   tornTail, corruptIdx, tainted, tmpPruneBase, crashed>>

\* External operator intervention after fail-closed mid-file bit-rot detection (restore from replica).
OperatorRestore ==
    /\ crashed
    /\ corruptIdx > 0
    /\ tornTail' = FALSE
    /\ corruptIdx' = 0
    /\ tainted' = FALSE
    /\ tmpPruneBase' = -1
    /\ crashed' = FALSE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries,
                   ackChain, ambiguousCommit, pendingOp, pendingVal>>

Next ==
    \/ (\E f \in 1..MaxForks : BeginCommitL2(f))
    \/ FinishCommitL2
    \/ AbortCommitL2CleanWriteFault
    \/ AbortCommitL2SyncFault
    \/ (\E d \in 1..MaxBlocks : BeginRollbackL2(d))
    \/ FinishRollbackL2
    \/ AbortRollbackL2SyncFault
    \/ AsyncCheckpoint
    \/ StagePruneTmp
    \/ AtomicRenamePrune
    \/ FailPostRenameDirSync
    \/ (\E idx \in 1..MaxBlocks : InjectMidFileBitRot(idx))
    \/ (\E pp \in BOOLEAN, it \in BOOLEAN : PowerCut(pp, it))
    \/ Attach
    \/ ReplayOne
    \/ RollbackUnreplayed
    \/ OperatorRestore

Spec == Init /\ [][Next]_vars

\* ======================= SAFETY INVARIANTS =======================

PreconfirmedBlocksNeverLost ==
    LET safeLen == IF pendingOp = "Rollback" THEN Len(ackChain) - pendingVal ELSE Len(ackChain)
        rec == dbDurable \o SubSeq(journalEntries, Len(dbDurable) - journalBase + 1, Len(journalEntries))
    IN /\ journalBase <= Len(dbDurable)
       /\ Len(dbDurable) <= journalBase + Len(journalEntries)
       /\ Len(rec) >= safeLen
       /\ (\A i \in 1..safeLen : rec[i] = ackChain[i])
       /\ (ambiguousCommit > 0 =>
             /\ Len(rec) = Len(ackChain) + 1
             /\ rec[Len(rec)] = ambiguousCommit)
       /\ ((~crashed /\ pendingOp = "None" /\ ambiguousCommit = 0) =>
             /\ journalBase + Len(journalEntries) = Len(ackChain)
             /\ (\A i \in 1..Len(journalEntries) : journalEntries[i] = ackChain[journalBase + i]))

DurableJournalOverlapExact ==
    /\ journalBase <= Len(dbDurable)
    /\ Len(dbDurable) <= journalBase + Len(journalEntries)
    /\ (\A i \in 1..(Len(dbDurable) - journalBase) : journalEntries[i] = dbDurable[journalBase + i])

VisibleStateMatchesAckChain ==
    (~crashed /\ pendingOp = "None") =>
        /\ ~tornTail
        /\ corruptIdx = 0
        /\ Len(dbVisible) <= Len(ackChain)
        /\ (\A i \in 1..Len(dbVisible) : dbVisible[i] = ackChain[i])
        /\ ((Len(dbVisible) = journalBase + Len(journalEntries)) =>
              /\ dbVisible = ackChain
              /\ ambiguousCommit = 0)

PruneNeverDropsUncheckpointedBlocks ==
    /\ journalBase <= Len(dbDurable)
    /\ (tmpPruneBase >= 0 => (tmpPruneBase > journalBase /\ tmpPruneBase <= Len(dbDurable)))

MidFileBitRotFailsClosed ==
    corruptIdx > 0 =>
        /\ crashed
        /\ corruptIdx < Len(journalEntries)
        /\ journalBase + Len(journalEntries) = Len(ackChain) + (IF ambiguousCommit > 0 THEN 1 ELSE 0)

=============================================================================
