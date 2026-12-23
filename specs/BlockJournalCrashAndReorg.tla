---------------------- MODULE BlockJournalCrashAndReorg ----------------------
(*
 * Formal TLA+ specification of EthrexDB's opt-in 4 KiB-aligned pre-zeroed L2
 * Recycled WAL Ring Journal (`ethrexdb.dat.journal`, `src/block_journal.rs`)
 * paired with asynchronous batched CoW checkpoints (`Database::durable_head`),
 * non-atomic two-step L2 commits and reorg rollbacks, dual 4 KiB alternating
 * superblocks with O(1) `prune_through`, circular ring wrap-around with strict
 * 1-page guard-slot non-overwrite, atomic `.tmp` ring growth fallback with
 * post-rename dir-sync faults, unsynced OS page-cache crash outcomes (including
 * explicit separation of `ambiguousCommit` from confirmed `ackChain`), clean
 * write-scrub rollback faults, rollback/superblock sync faults, two-phase
 * recovery (`Attach` + step-by-step `ReplayOne` + `RollbackUnreplayed`),
 * fail-closed writer tainting, EOF torn tails, and indexed fail-closed mid-ring
 * bit-rot.
 *
 * Non-atomic crash window & circular ring modeled explicitly:
 *   - `BeginCommitL2(fork)` mutates `dbVisible` in RAM (`db.commit_flat_v2`) BEFORE
 *     `ethrexdb.dat.journal` is written and synced.
 *   - `AsyncCheckpoint` can promote older overlays (`checkpoint_lag >= 1`), but NEVER
 *     promotes the in-flight un-journaled tip into `dbDurable` (`ethrexdb.dat`) BEFORE
 *     `FinishCommitL2` syncs `ethrexdb.dat.journal` (enforced by `UnsafeCheckpointLag`
 *     and `l2_op_lock` sealing in `EthrexStateStore::checkpoint_through`).
 *   - `FinishCommitL2` / `FinishRollbackL2` require `RingHasSpace` (strictly leaving
 *     `>= 1` free 4 KiB guard slot before `headSlot`), advancing `writeSlot` circularly
 *     modulo `RingSlots` and setting `ringWrapped = TRUE` on epoch wrap (`cur_epoch =
 *     head_epoch + 1`). When `~RingHasSpace`, `GrowRing` / `FailGrowPostRenameDirSync`
 *     pack active entries atomically into a fresh pre-zeroed ring via `.tmp` + `rename`.
 *   - `AbortCommitL2CleanWriteFault` models a failed `pwrite` scrubbed back to zeros via
 *     `ZERO_PAGE + sync_all` and RAM rollback without tainting the writer.
 *   - `AbortCommitL2SyncFault` rolls back RAM and taints the writer (`JournalError::Tainted`),
 *     while keeping the unsynced write crash-uncertain in the OS page cache.
 *   - `BeginRollbackL2(depth)` mutates `dbVisible` BEFORE `FinishRollbackL2` syncs
 *     the 4 KiB rollback record; `AbortRollbackL2SyncFault` taints the writer while keeping
 *     the rollback marker crash-uncertain in the OS page cache.
 *   - `StagePruneSuperblock` -> `SyncPruneSuperblock` / `FailPruneSuperblockSync` models
 *     O(1) alternating 4 KiB superblock flip (`prune_through`): on `PowerCut`, an unsynced
 *     superblock either lands (`journalBase' = pendingSbBase`) or tears and falls back
 *     cleanly to the untouched alternate superblock slot (`journalBase` preserved).
 *   - `PowerCut(persistPending, injectTear)` non-deterministically flushes OR drops any
 *     in-flight unsynced OS page-cache record or alternating superblock write and
 *     optionally injects a torn tail at `writeSlot`.
 *   - `Attach` strips any torn tail (disabled when `corruptIdx > 0`) leaving
 *     `dbVisible = dbDurable`; `ReplayOne` replays pending blocks one at a time;
 *     `RollbackUnreplayed` models `rollback_l2_to_block` explicitly truncating
 *     unreplayed journal entries before replay completes.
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
 *                                             torn tail or mid-ring bit-rot
 *   4. PruneNeverDropsUncheckpointedBlocks -- `journalBase` and staged alternating superblock
 *                                             target `pendingSbBase` never advance past `Len(dbDurable)`
 *   5. MidFileBitRotFailsClosed            -- indexed mid-ring corruption never silently
 *                                             opens or truncates synced `journalEntries`
 *   6. RingNeverOverwritesLiveEntries      -- circular ring pointers strictly maintain the
 *                                             1-page guard invariant (`R1`/`R2`), every live
 *                                             entry resides inside `[headSlot .. writeSlot)`,
 *                                             and no two live entries ever alias the same slot
 *)

EXTENDS Integers, Sequences

CONSTANTS MaxBlocks, MaxForks, RingSlots

VARIABLES
    dbDurable,       \* Sequence of fork tags durably checkpointed in `ethrexdb.dat`
    dbVisible,       \* Sequence of fork tags visible in `ReorgRing` RAM (lost on crash)
    journalBase,     \* `base_block_number` in active superblock (`0..MaxBlocks`)
    journalEntries,  \* Synced block records covering `journalBase + 1 ..`
    entrySlots,      \* Parallel sequence of 4 KiB ring slot indices `0..(RingSlots - 1)`
    headSlot,        \* 4 KiB slot index of `head_offset` in active superblock
    writeSlot,       \* Next 4 KiB slot index to write (`0..(RingSlots - 1)`)
    ringWrapped,     \* TRUE iff `cur_epoch = head_epoch + 1` (wrapped past `RingSlots`)
    ackChain,        \* Canonical preconfirmed L2 chain acknowledged to callers
    ambiguousCommit, \* 0 if none, else fork tag of an in-flight commit persisted across PowerCut
    pendingOp,       \* In-flight non-atomic L2 op: "None" | "Commit" | "Rollback"
    pendingVal,      \* Fork tag (for "Commit") or rollback depth (for "Rollback"), else 0
    tornTail,        \* TRUE if power loss left an incomplete torn tail page at `writeSlot`
    corruptIdx,      \* 0 if intact, else 1..Len(journalEntries)-1 index of bit-rotted record
    tainted,         \* TRUE after ambiguous sync/rename failure (`JournalError::Tainted`)
    pendingSbBase,   \* -1 if no in-flight alternating superblock flip, else staged prune base
    crashed          \* TRUE after power loss / bit-rot awaiting recovery

vars == <<dbDurable, dbVisible, journalBase, journalEntries, entrySlots,
          headSlot, writeSlot, ringWrapped, ackChain, ambiguousCommit,
          pendingOp, pendingVal, tornTail, corruptIdx, tainted,
          pendingSbBase, crashed>>

NextSlot(s) == (s + 1) % RingSlots

\* Strict guard-page ring capacity check matching `BlockJournal::ensure_ring_space`:
\* always keeps >= 1 free 4 KiB guard slot before `headSlot` whenever non-empty.
RingHasSpace ==
    IF ~ringWrapped
    THEN IF writeSlot + 1 < RingSlots THEN TRUE ELSE (headSlot > 0)
    ELSE (writeSlot + 1 < headSlot)

\* O(1) superblock head advancement matching `BlockJournal::prune_through`.
ApplyPruneBase(newBase) ==
    LET dropN == newBase - journalBase
        newJent == SubSeq(journalEntries, dropN + 1, Len(journalEntries))
        newSlots == SubSeq(entrySlots, dropN + 1, Len(entrySlots))
        newHead == IF Len(newSlots) > 0 THEN newSlots[1] ELSE writeSlot
        newWrapped == IF Len(newSlots) = 0
                      THEN FALSE
                      ELSE IF ringWrapped /\ newHead < headSlot
                           THEN FALSE
                           ELSE ringWrapped
    IN [jent |-> newJent, slots |-> newSlots, head |-> newHead, wrapped |-> newWrapped]

Init ==
    /\ dbDurable = << >>
    /\ dbVisible = << >>
    /\ journalBase = 0
    /\ journalEntries = << >>
    /\ entrySlots = << >>
    /\ headSlot = 0
    /\ writeSlot = 0
    /\ ringWrapped = FALSE
    /\ ackChain = << >>
    /\ ambiguousCommit = 0
    /\ pendingOp = "None"
    /\ pendingVal = 0
    /\ tornTail = FALSE
    /\ corruptIdx = 0
    /\ tainted = FALSE
    /\ pendingSbBase = -1
    /\ crashed = FALSE

\* Step 1 of `commit_l2_block`: pre-validated `db.commit_flat_v2` mutates RAM `dbVisible`
\* BEFORE `journal.append_block` writes and calls `fdatasync`.
BeginCommitL2(fork) ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase = -1
    /\ pendingOp = "None"
    /\ ambiguousCommit = 0
    /\ Len(dbVisible) < MaxBlocks
    /\ Len(dbVisible) = journalBase + Len(journalEntries)
    /\ dbVisible' = Append(dbVisible, fork)
    /\ pendingOp' = "Commit"
    /\ pendingVal' = fork
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   pendingSbBase, crashed>>

\* Step 2 of `commit_l2_block`: `journal.append_block` writes 4 KiB-aligned record at
\* `writeSlot` (requiring `RingHasSpace`), completes `fdatasync`, and acknowledges the block.
FinishCommitL2 ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Commit"
    /\ RingHasSpace
    /\ journalEntries' = Append(journalEntries, pendingVal)
    /\ entrySlots' = Append(entrySlots, writeSlot)
    /\ writeSlot' = NextSlot(writeSlot)
    /\ ringWrapped' = (ringWrapped \/ (writeSlot + 1 = RingSlots))
    /\ ackChain' = Append(ackChain, pendingVal)
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, headSlot,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   pendingSbBase, crashed>>

\* Clean partial-write fault in `append_block`: `ZERO_PAGE + sync_all` scrubs the partial
\* page cleanly and `commit_l2_block` rolls back RAM without tainting the writer.
AbortCommitL2CleanWriteFault ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Commit"
    /\ Len(dbVisible) > Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - 1)
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   pendingSbBase, crashed>>

\* Ambiguous `sync_data()` fault during Step 2 of `commit_l2_block`: rolls back RAM
\* overlay (always uncheckpointed thanks to `checkpoint_lag >= 1`) and taints the writer
\* (`JournalError::Tainted`), leaving `pendingOp = "Commit"` crash-uncertain in OS page cache.
AbortCommitL2SyncFault ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Commit"
    /\ RingHasSpace
    /\ Len(dbVisible) > Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - 1)
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain,
                   ambiguousCommit, pendingOp, pendingVal, tornTail,
                   corruptIdx, pendingSbBase, crashed>>

\* Step 1 of `rollback_l2` / `rollback_l2_to_block`: pre-validated `db.rollback` mutates RAM
\* `dbVisible` BEFORE `journal.record_rollback` writes and calls `fdatasync`.
BeginRollbackL2(depth) ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase = -1
    /\ pendingOp = "None"
    /\ ambiguousCommit = 0
    /\ Len(dbVisible) = journalBase + Len(journalEntries)
    /\ depth <= Len(dbVisible) - Len(dbDurable)
    /\ dbVisible' = SubSeq(dbVisible, 1, Len(dbVisible) - depth)
    /\ pendingOp' = "Rollback"
    /\ pendingVal' = depth
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   pendingSbBase, crashed>>

\* Step 2 of `rollback_l2` / `rollback_l2_to_block`: `journal.record_rollback` writes a
\* synced 4 KiB rollback marker at `writeSlot` (requiring `RingHasSpace`).
FinishRollbackL2 ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Rollback"
    /\ RingHasSpace
    /\ journalEntries' = SubSeq(journalEntries, 1, Len(journalEntries) - pendingVal)
    /\ entrySlots' = SubSeq(entrySlots, 1, Len(entrySlots) - pendingVal)
    /\ writeSlot' = NextSlot(writeSlot)
    /\ ringWrapped' = (ringWrapped \/ (writeSlot + 1 = RingSlots))
    /\ ackChain' = SubSeq(ackChain, 1, Len(ackChain) - pendingVal)
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, headSlot,
                   ambiguousCommit, tornTail, corruptIdx, tainted,
                   pendingSbBase, crashed>>

\* Ambiguous `sync_data()` fault during Step 2 of `rollback_l2*`: taints the writer while
\* leaving the rollback marker crash-uncertain in the OS page cache.
AbortRollbackL2SyncFault ==
    /\ ~crashed
    /\ ~tainted
    /\ pendingOp = "Rollback"
    /\ RingHasSpace
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain, ambiguousCommit,
                   pendingOp, pendingVal, tornTail, corruptIdx, pendingSbBase, crashed>>

\* Background `CheckpointActor` promotes one uncheckpointed RAM overlay into `ethrexdb.dat`.
\* Enforces `checkpoint_lag >= 1` (`UnsafeCheckpointLag`) and `l2_op_lock`-serialized sealing:
\* never promotes an in-flight un-journaled tip block while `pendingOp = "Commit" /\ ~tainted`.
AsyncCheckpoint ==
    /\ ~crashed
    /\ Len(dbDurable) < Len(dbVisible)
    /\ ((pendingOp = "Commit" /\ ~tainted) => Len(dbDurable) + 1 < Len(dbVisible))
    /\ dbDurable' = SubSeq(dbVisible, 1, Len(dbDurable) + 1)
    /\ UNCHANGED <<dbVisible, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain,
                   ambiguousCommit, pendingOp, pendingVal, tornTail,
                   corruptIdx, tainted, pendingSbBase, crashed>>

\* Step 1 of O(1) `prune_through`: write the alternating 4 KiB superblock slot targeting
\* `Len(dbDurable)` BEFORE `sync_data()` completes.
StagePruneSuperblock ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase = -1
    /\ pendingOp = "None"
    /\ journalBase < Len(dbDurable)
    /\ pendingSbBase' = Len(dbDurable)
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain, ambiguousCommit,
                   pendingOp, pendingVal, tornTail, corruptIdx, tainted, crashed>>

\* Step 2a of O(1) `prune_through`: alternating 4 KiB superblock `sync_data()` completes,
\* advancing `journalBase` and `headSlot` in O(1) without rewriting payloads.
SyncPruneSuperblock ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase > journalBase
    /\ pendingSbBase <= Len(dbDurable)
    /\ pendingOp = "None"
    /\ LET res == ApplyPruneBase(pendingSbBase)
       IN /\ journalBase' = pendingSbBase
          /\ journalEntries' = res.jent
          /\ entrySlots' = res.slots
          /\ headSlot' = res.head
          /\ ringWrapped' = res.wrapped
          /\ pendingSbBase' = -1
          /\ UNCHANGED <<dbDurable, dbVisible, writeSlot, ackChain, ambiguousCommit,
                         pendingOp, pendingVal, tornTail, corruptIdx, tainted, crashed>>

\* Step 2b of O(1) `prune_through`: `sync_data()` fails on the alternating superblock slot,
\* tainting the writer fail-closed while leaving `pendingSbBase` crash-uncertain on disk
\* (reopen either sees the new superblock or falls back to the untouched alternate slot).
FailPruneSuperblockSync ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase > journalBase
    /\ pendingSbBase <= Len(dbDurable)
    /\ pendingOp = "None"
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain, ambiguousCommit,
                   pendingOp, pendingVal, tornTail, corruptIdx, pendingSbBase, crashed>>

\* Atomic `.tmp` ring growth (`grow_ring_locked`) when `~RingHasSpace`: packs active
\* `journalEntries` contiguously at slots `0 .. Len(journalEntries) - 1`, freeing space.
GrowRing ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase = -1
    /\ ~RingHasSpace
    /\ headSlot' = 0
    /\ writeSlot' = Len(journalEntries)
    /\ ringWrapped' = FALSE
    /\ entrySlots' = [i \in 1..Len(journalEntries) |-> i - 1]
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, ackChain,
                   ambiguousCommit, pendingOp, pendingVal, tornTail, corruptIdx,
                   tainted, pendingSbBase, crashed>>

\* Atomic ring growth where `rename` succeeded but `sync_parent_dir` failed
\* (`GrowthError::PostRename`), leaving the grown ring active and the writer tainted.
\* Because growth failed BEFORE writing the incoming commit/rollback record, any in-flight
\* commit rolls back RAM `dbVisible` and clears `pendingOp` (nothing new is in page cache).
FailGrowPostRenameDirSync ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase = -1
    /\ ~RingHasSpace
    /\ (pendingOp = "Commit" => Len(dbVisible) > Len(dbDurable))
    /\ dbVisible' = IF pendingOp = "Commit"
                    THEN SubSeq(dbVisible, 1, Len(dbVisible) - 1)
                    ELSE dbVisible
    /\ pendingOp' = "None"
    /\ pendingVal' = 0
    /\ headSlot' = 0
    /\ writeSlot' = Len(journalEntries)
    /\ ringWrapped' = FALSE
    /\ entrySlots' = [i \in 1..Len(journalEntries) |-> i - 1]
    /\ tainted' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, ackChain,
                   ambiguousCommit, tornTail, corruptIdx, pendingSbBase, crashed>>

\* Silent disk bit-rot on an earlier synced record `idx` strictly before a later valid record.
InjectMidFileBitRot(idx) ==
    /\ ~crashed
    /\ corruptIdx = 0
    /\ pendingOp = "None"
    /\ pendingSbBase = -1
    /\ Len(journalEntries) >= 2
    /\ idx < Len(journalEntries)
    /\ dbVisible' = dbDurable
    /\ corruptIdx' = idx
    /\ tainted' = FALSE
    /\ crashed' = TRUE
    /\ UNCHANGED <<dbDurable, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain, ambiguousCommit,
                   pendingOp, pendingVal, tornTail, pendingSbBase>>

\* Sudden power loss / `SIGKILL`: drops all uncheckpointed RAM overlays, non-deterministically
\* flushes OR drops any unsynced OS page-cache record (`pendingOp`) or alternating superblock
\* (`pendingSbBase`: falling back to the intact alternate slot when `~persistPending`),
\* tracks a persisted unconfirmed commit in `ambiguousCommit`, and optionally injects a torn
\* tail page at `writeSlot`.
PowerCut(persistPending, injectTear) ==
    /\ ~crashed
    /\ ((pendingOp = "None" /\ pendingSbBase = -1) => ~persistPending)
    /\ ((pendingOp # "None" /\ ~RingHasSpace) => ~persistPending)
    /\ LET pruneLands == (pendingSbBase >= 0 /\ persistPending)
           pruneRes == IF pruneLands
                       THEN ApplyPruneBase(pendingSbBase)
                       ELSE [jent |-> journalEntries, slots |-> entrySlots,
                             head |-> headSlot, wrapped |-> ringWrapped]
           newBase == IF pruneLands THEN pendingSbBase ELSE journalBase
           newJent ==
               IF pendingOp = "Commit" /\ persistPending
               THEN Append(journalEntries, pendingVal)
               ELSE IF pendingOp = "Rollback" /\ persistPending
                    THEN SubSeq(journalEntries, 1, Len(journalEntries) - pendingVal)
                    ELSE pruneRes.jent
           newSlots ==
               IF pendingOp = "Commit" /\ persistPending
               THEN Append(entrySlots, writeSlot)
               ELSE IF pendingOp = "Rollback" /\ persistPending
                    THEN SubSeq(entrySlots, 1, Len(entrySlots) - pendingVal)
                    ELSE pruneRes.slots
           newHead == IF pruneLands THEN pruneRes.head ELSE headSlot
           newWrite ==
               IF pendingOp # "None" /\ persistPending
               THEN NextSlot(writeSlot)
               ELSE writeSlot
           newWrapped ==
               IF pruneLands
               THEN pruneRes.wrapped
               ELSE IF pendingOp # "None" /\ persistPending
                    THEN (ringWrapped \/ (writeSlot + 1 = RingSlots))
                    ELSE ringWrapped
           newAck ==
               IF pendingOp = "Rollback" /\ persistPending
               THEN SubSeq(ackChain, 1, Len(ackChain) - pendingVal)
               ELSE ackChain
           newAmb ==
               IF pendingOp = "Commit" /\ persistPending
               THEN pendingVal
               ELSE ambiguousCommit
       IN /\ dbVisible' = dbDurable
          /\ journalBase' = newBase
          /\ journalEntries' = newJent
          /\ entrySlots' = newSlots
          /\ headSlot' = newHead
          /\ writeSlot' = newWrite
          /\ ringWrapped' = newWrapped
          /\ ackChain' = newAck
          /\ ambiguousCommit' = newAmb
          /\ pendingOp' = "None"
          /\ pendingVal' = 0
          /\ tornTail' = (tornTail \/ injectTear)
          /\ tainted' = FALSE
          /\ pendingSbBase' = -1
          /\ crashed' = TRUE
          /\ UNCHANGED <<dbDurable, corruptIdx>>

\* Phase 1 of reopen recovery (`attach_existing_block_journal`): validates dual superblocks,
\* re-dirties active arc, zeros any torn tail page at `writeSlot`, advances alternating
\* superblock + `sync_all`, leaving `dbVisible = dbDurable`. Disabled when `corruptIdx > 0`!
Attach ==
    /\ crashed
    /\ corruptIdx = 0
    /\ tornTail' = FALSE
    /\ tainted' = FALSE
    /\ pendingSbBase' = -1
    /\ crashed' = FALSE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain, ambiguousCommit,
                   pendingOp, pendingVal, corruptIdx>>

\* Phase 2a of recovery (`apply_account_updates_v2` replay step): applies one pending journaled
\* block to `dbVisible`. When replaying a persisted `ambiguousCommit`, adopts it into `ackChain`.
ReplayOne ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase = -1
    /\ pendingOp = "None"
    /\ Len(dbVisible) < journalBase + Len(journalEntries)
    /\ LET nextIdx == Len(dbVisible) - journalBase + 1
           nextBlk == journalEntries[nextIdx]
           adoptingAmb == (Len(dbVisible) = Len(ackChain) /\ ambiguousCommit > 0)
       IN /\ dbVisible' = Append(dbVisible, nextBlk)
          /\ ackChain' = IF adoptingAmb THEN Append(ackChain, nextBlk) ELSE ackChain
          /\ ambiguousCommit' = IF adoptingAmb THEN 0 ELSE ambiguousCommit
          /\ UNCHANGED <<dbDurable, journalBase, journalEntries, entrySlots,
                         headSlot, writeSlot, ringWrapped, pendingOp,
                         pendingVal, tornTail, corruptIdx, tainted,
                         pendingSbBase, crashed>>

\* Phase 2b of recovery (`rollback_l2_to_block(dbVisible)`): explicitly truncates unreplayed
\* journal entries beyond `dbVisible` via a synced 4 KiB rollback marker at `writeSlot`.
RollbackUnreplayed ==
    /\ ~crashed
    /\ ~tainted
    /\ ~tornTail
    /\ corruptIdx = 0
    /\ pendingSbBase = -1
    /\ pendingOp = "None"
    /\ RingHasSpace
    /\ Len(dbVisible) < journalBase + Len(journalEntries)
    /\ journalEntries' = SubSeq(journalEntries, 1, Len(dbVisible) - journalBase)
    /\ entrySlots' = SubSeq(entrySlots, 1, Len(dbVisible) - journalBase)
    /\ writeSlot' = NextSlot(writeSlot)
    /\ ringWrapped' = (ringWrapped \/ (writeSlot + 1 = RingSlots))
    /\ ackChain' = SubSeq(ackChain, 1, Len(dbVisible))
    /\ ambiguousCommit' = 0
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, headSlot, pendingOp,
                   pendingVal, tornTail, corruptIdx, tainted, pendingSbBase, crashed>>

\* External operator intervention after fail-closed mid-ring bit-rot detection (restore from replica).
OperatorRestore ==
    /\ crashed
    /\ corruptIdx > 0
    /\ tornTail' = FALSE
    /\ corruptIdx' = 0
    /\ tainted' = FALSE
    /\ pendingSbBase' = -1
    /\ crashed' = FALSE
    /\ UNCHANGED <<dbDurable, dbVisible, journalBase, journalEntries, entrySlots,
                   headSlot, writeSlot, ringWrapped, ackChain, ambiguousCommit,
                   pendingOp, pendingVal>>

Next ==
    \/ (\E f \in 1..MaxForks : BeginCommitL2(f))
    \/ FinishCommitL2
    \/ AbortCommitL2CleanWriteFault
    \/ AbortCommitL2SyncFault
    \/ (\E d \in 1..MaxBlocks : BeginRollbackL2(d))
    \/ FinishRollbackL2
    \/ AbortRollbackL2SyncFault
    \/ AsyncCheckpoint
    \/ StagePruneSuperblock
    \/ SyncPruneSuperblock
    \/ FailPruneSuperblockSync
    \/ GrowRing
    \/ FailGrowPostRenameDirSync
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
    /\ (pendingSbBase >= 0 => (pendingSbBase > journalBase /\ pendingSbBase <= Len(dbDurable)))

MidFileBitRotFailsClosed ==
    corruptIdx > 0 =>
        /\ crashed
        /\ corruptIdx < Len(journalEntries)
        /\ journalBase + Len(journalEntries) = Len(ackChain) + (IF ambiguousCommit > 0 THEN 1 ELSE 0)

RingNeverOverwritesLiveEntries ==
    /\ headSlot \in 0..(RingSlots - 1)
    /\ writeSlot \in 0..(RingSlots - 1)
    /\ (~ringWrapped => headSlot <= writeSlot)
    /\ (ringWrapped => writeSlot < headSlot)
    /\ Len(entrySlots) = Len(journalEntries)
    /\ (\A i \in 1..Len(entrySlots) :
          /\ entrySlots[i] \in 0..(RingSlots - 1)
          /\ IF ~ringWrapped
             THEN entrySlots[i] >= headSlot /\ entrySlots[i] < writeSlot
             ELSE (entrySlots[i] >= headSlot \/ entrySlots[i] < writeSlot))
    /\ (\A i, j \in 1..Len(entrySlots) :
          i < j => entrySlots[i] # entrySlots[j])

=============================================================================
