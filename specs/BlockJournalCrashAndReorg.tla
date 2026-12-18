---------------------- MODULE BlockJournalCrashAndReorg ----------------------
(*
 * Formal TLA+ specification of EthrexDB's opt-in L2 Logical Block Journal
 * (`ethrexdb.journal`, `src/block_journal.rs`) paired with asynchronous CoW
 * checkpoints (`Database::durable_head`), reorg rollbacks, atomic lock-preserving
 * pruning (`prune_through`), fail-closed writer tainting, EOF torn tails, and
 * fail-closed mid-file bit-rot detection.
 *
 * Safety invariants verified across 100% of reachable states:
 *   1. PreconfirmedBlocksNeverLost         -- every acknowledged L2 block in `ackChain`
 *                                             is durably recoverable from `dbDurable` +
 *                                             `journalEntries` across crashes, reorgs,
 *                                             sync faults, torn tails, and atomic prunes
 *   2. VisibleStateMatchesAckChain         -- whenever running (`~crashed`), `dbVisible`
 *                                             equals `ackChain` with no torn tail or bit-rot
 *   3. PruneNeverDropsUncheckpointedBlocks -- `journalBase` and staged `.tmp` prune target
 *                                             never advance past `Len(dbDurable)`
 *   4. MidFileBitRotFailsClosed            -- mid-file corruption never silently opens or
 *                                             truncates synced `journalEntries`
 *)

EXTENDS Integers, Sequences

CONSTANTS MaxBlocks, MaxForks

VARIABLES
    dbDurable,       \* Sequence of fork tags durably checkpointed in `ethrexdb.dat`
    dbVisible,       \* Sequence of fork tags visible in `ReorgRing` RAM (lost on crash)
    journalBase,     \* `base_block_number` in `.journal` header (`0..MaxBlocks`)
    journalEntries,  \* Synced block records covering `journalBase + 1 .. Len(ackChain)`
    ackChain,        \* Canonical preconfirmed L2 chain acknowledged to callers
    tornTail,        \* TRUE if power loss left an incomplete EOF tail record
    midFileCorrupt,  \* TRUE if silent bit-rot corrupted a record strictly before valid records
    tainted,         \* TRUE after ambiguous sync/rename failure (`JournalError::Tainted`)
    tmpPruneBase,    \* -1 if no in-flight `.journal.tmp`, else staged prune target base
    crashed          \* TRUE after power loss / bit-rot awaiting recovery

vars == <<dbDurable, dbVisible, journalBase, journalEntries, ackChain,
          tornTail, midFileCorrupt, tainted, tmpPruneBase, crashed>>

Init ==
    /\ dbDurable = << >>
    /\ dbVisible = << >>
    /\ journalBase = 0
    /\ journalEntries = << >>
    /\ ackChain = << >>
    /\ tornTail = FALSE
    /\ midFileCorrupt = FALSE
    /\ tainted = FALSE
    /\ tmpPruneBase = -1
    /\ crashed = FALSE

\* Pre-validated L2 commit (`validate_next_block -> commit_flat_v2 -> append_block(fdatasync)`).
CommitL2Block(fork) ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ ~midFileCorrupt
    /\ tmpPruneBase = -1
    /\ Len(dbVisible) < MaxBlocks
    /\ Len(dbVisible) = journalBase + Len(journalEntries)
    /\ dbVisible' = Append(dbVisible, fork)
    /\ journalEntries' = Append(journalEntries, fork)
    /\ ackChain' = Append(ackChain, fork)
    /\ UNCHANGED <<dbDurable, journalBase, tornTail, midFileCorrupt,
                   tainted, tmpPruneBase, crashed>>

\* Ambiguous `sync_data()` fault during L2 commit: rolls back overlay fail-closed and taints writer.
CommitL2SyncFault ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ ~midFileCorrupt
    /\ tmpPruneBase = -1
    /\ Len(dbVisible) < MaxBlocks
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, ackChain,
                   tornTail, midFileCorrupt, tmpPruneBase, crashed>>

\* Pre-validated L2 reorg rollback (`validate_rollback_target -> db.rollback -> record_rollback`).
RollbackL2(depth) ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ ~midFileCorrupt
    /\ tmpPruneBase = -1
    /\ depth <= Len(dbVisible) - Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - depth)
    /\ journalEntries' = SubSeq(journalEntries, 1, Len(journalEntries) - depth)
    /\ ackChain' = SubSeq(ackChain, 1, Len(ackChain) - depth)
    /\ UNCHANGED <<dbDurable, journalBase, tornTail, midFileCorrupt,
                   tainted, tmpPruneBase, crashed>>

\* Background `CheckpointActor` promotes one uncheckpointed overlay into `ethrexdb.dat`.
AsyncCheckpoint ==
    /\ ~crashed
    /\ Len(dbDurable) < Len(dbVisible)
    /\ dbDurable' = SubSeq(dbVisible, 1, Len(dbDurable) + 1)
    /\ UNCHANGED <<dbVisible, journalBase, journalEntries, ackChain,
                   tornTail, midFileCorrupt, tainted, tmpPruneBase, crashed>>

\* Step 1 of `prune_through`: write & fsync `.journal.tmp` under exclusive `flock`.
StagePruneTmp ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ ~midFileCorrupt
    /\ tmpPruneBase = -1
    /\ journalBase < Len(dbDurable)
    /\ tmpPruneBase' = Len(dbDurable)
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, ackChain,
                   tornTail, midFileCorrupt, tainted, crashed>>

\* Step 2 of `prune_through`: atomic `rename(.journal.tmp, .journal)` + `sync_parent_dir`.
AtomicRenamePrune ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ ~midFileCorrupt
    /\ tmpPruneBase > journalBase
    /\ tmpPruneBase <= Len(dbDurable)
    /\ LET dropN == tmpPruneBase - journalBase
       IN /\ journalBase' = tmpPruneBase
          /\ journalEntries' = SubSeq(journalEntries, dropN + 1, Len(journalEntries))
          /\ tmpPruneBase' = -1
          /\ UNCHANGED <<dbDurable, dbVisible, ackChain, tornTail,
                         midFileCorrupt, tainted, crashed>>

\* Silent disk bit-rot on an earlier synced record while a subsequent valid record exists.
InjectMidFileBitRot ==
    /\ ~crashed
    /\ ~midFileCorrupt
    /\ Len(journalEntries) >= 2
    /\ dbVisible' = dbDurable
    /\ midFileCorrupt' = TRUE
    /\ tainted' = FALSE
    /\ tmpPruneBase' = -1
    /\ crashed' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain, tornTail>>

\* Sudden power loss / `SIGKILL`: drops all uncheckpointed RAM overlays & unstaged `.tmp`,
\* optionally leaving a partial EOF torn tail in `.journal`.
PowerCut(injectTear) ==
    /\ ~crashed
    /\ dbVisible' = dbDurable
    /\ tornTail' = (tornTail \/ injectTear)
    /\ tainted' = FALSE
    /\ tmpPruneBase' = -1
    /\ crashed' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain, midFileCorrupt>>

\* Normal reopen recovery (`open_or_create` + `pending_replay_after(dbDurable)`):
\* cleanly truncates any EOF torn tail and replays every pending journaled block.
\* Strictly disabled when `midFileCorrupt = TRUE` (fail-closed!).
Recover ==
    /\ crashed
    /\ ~midFileCorrupt
    /\ LET pendingStart == Len(dbDurable) - journalBase + 1
       IN /\ dbVisible' = dbDurable \o SubSeq(journalEntries, pendingStart, Len(journalEntries))
          /\ tornTail' = FALSE
          /\ tainted' = FALSE
          /\ tmpPruneBase' = -1
          /\ crashed' = FALSE
          /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain, midFileCorrupt>>

\* External operator intervention after fail-closed mid-file bit-rot detection (restore from replica).
OperatorRestore ==
    /\ crashed
    /\ midFileCorrupt
    /\ LET pendingStart == Len(dbDurable) - journalBase + 1
       IN /\ dbVisible' = dbDurable \o SubSeq(journalEntries, pendingStart, Len(journalEntries))
          /\ tornTail' = FALSE
          /\ midFileCorrupt' = FALSE
          /\ tainted' = FALSE
          /\ tmpPruneBase' = -1
          /\ crashed' = FALSE
          /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain>>

Next ==
    \/ (\E f \in 1..MaxForks : CommitL2Block(f))
    \/ CommitL2SyncFault
    \/ (\E d \in 1..MaxBlocks : RollbackL2(d))
    \/ AsyncCheckpoint
    \/ StagePruneTmp
    \/ AtomicRenamePrune
    \/ InjectMidFileBitRot
    \/ (\E it \in BOOLEAN : PowerCut(it))
    \/ Recover
    \/ OperatorRestore

Spec == Init /\ [][Next]_vars

\* ======================= SAFETY INVARIANTS =======================

PreconfirmedBlocksNeverLost ==
    /\ Len(dbDurable) <= Len(ackChain)
    /\ (\A i \in 1..Len(dbDurable) : dbDurable[i] = ackChain[i])
    /\ journalBase <= Len(dbDurable)
    /\ journalBase + Len(journalEntries) = Len(ackChain)
    /\ (\A i \in 1..Len(journalEntries) : journalEntries[i] = ackChain[journalBase + i])

VisibleStateMatchesAckChain ==
    ~crashed =>
        /\ dbVisible = ackChain
        /\ ~tornTail
        /\ ~midFileCorrupt

PruneNeverDropsUncheckpointedBlocks ==
    /\ journalBase <= Len(dbDurable)
    /\ (tmpPruneBase >= 0 => (tmpPruneBase > journalBase /\ tmpPruneBase <= Len(dbDurable)))

MidFileBitRotFailsClosed ==
    midFileCorrupt => (crashed /\ journalBase + Len(journalEntries) = Len(ackChain))

=============================================================================
