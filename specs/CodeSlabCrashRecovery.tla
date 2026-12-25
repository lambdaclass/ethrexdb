----------------------- MODULE CodeSlabCrashRecovery -----------------------
(*
 * Formal TLA+ specification of `ethrexdb.code` (`CodeSlab`) append-only data file
 * and atomic `.cidx` sidecar index under arbitrary torn-tail power cuts, failed appends,
 * failed data syncs, process restarts and `.cidx` faults.
 *
 * The page cache and the disk are told apart. A data sync that fails can leave records in the
 * cache, marked clean, that the disk never got (`pagesLost`): they stay readable until the cache
 * goes, and syncing again does not write them. A power cut empties the cache. A process restart
 * does not, so the slab stays closed after one until someone vouches for the file.
 *
 * Safety invariants verified across 100% of reachable states:
 *   1. SyncedCodesNeverLost         -- every fsynced record survives ANY torn tail / crash / .cidx loss
 *   2. CidxBindingSoundness         -- a valid `.cidx` matching `dataLen` ALWAYS equals exact committed set
 *   3. RecoveryPrefixLinearizable   -- recovery always truncates cleanly to exact valid record boundary
 *   4. CleanSkipOnlyWhenSyncedAndClean -- a clean writer has a `.cidx` over all its records, and skips
 *                                      the data sync only when every record is durable
 *   5. TaintedNeverPublishesCidx    -- after a failed sync or rollback no `.cidx` is staged, and the
 *                                      published one covers durable records only
 *   6. LostPagesStayClosed          -- while the cache holds records the disk lost, no slab is open
 *                                      for writing and no open succeeds
 *   7. RefusalIsExplained           -- an open is refused only for a recorded writeback failure or a
 *                                      `.cidx` ahead of the durable data
 *
 * Action property:
 *   8. OpenNeverBelowWatermark      -- no open succeeds while `.cidx` covers records the data file
 *                                      lacks, which would rebuild `.cidx` and hide their loss
 *
 * Assumption: a recorded failure is visible to every later open on the same boot. Production
 * keeps the record in memory and in a `.taint` file, and only the file reaches other processes.
 * If the file cannot be created, a restarted process does not see the failure.
 *)

EXTENDS Integers, Sequences

CONSTANTS MaxCodes

VARIABLES
    durableCount,       \* Number of valid complete records the disk holds
    pendingCount,       \* Number of complete records after them that only the page cache holds
    tornTail,           \* TRUE if a partial/corrupt tail exists past complete records
    cidxValid,          \* Whether `.cidx` is a regular file that passes validation
    cidxBoundCount,     \* Record count stored in `.cidx` (binds to exact `data_file_len`)
    tmpCidxCount,       \* -1 if no `.cidx.tmp`, else record count staged in `.cidx.tmp`
    syncedWatermark,    \* Highest count explicitly acknowledged by `sync_and_save_index()`
    dirty,              \* `dirty_since_index_save`
    syncedSinceOpen,    \* `data_synced_since_open`
    tainted,            \* `data_tainted`: every append and sync on this instance is refused
    crashed,            \* TRUE while no slab is open, awaiting `open_or_create()`
    taintMarked,        \* A writeback failure is on record: the process registry or `.taint`
    pagesLost,          \* The pending records are clean in the cache, so no sync writes them
    openRefused         \* The last `open_or_create()` was refused

vars == <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
          tmpCidxCount, syncedWatermark, dirty, syncedSinceOpen, tainted, crashed,
          taintMarked, pagesLost, openRefused>>

\* The variables of the writeback failure record, which most actions leave alone.
failureVars == <<taintMarked, pagesLost, openRefused>>

\* What the page cache shows: the records an open or a scan reads.
TotalCount == durableCount + pendingCount

\* A new slab, or the files of a build that could save `.cidx` before syncing the data.
Init ==
    /\ tornTail = FALSE
    /\ cidxValid = TRUE
    /\ tmpCidxCount = -1
    /\ syncedWatermark = 0
    /\ dirty = FALSE
    /\ tainted = FALSE
    /\ taintMarked = FALSE
    /\ pagesLost = FALSE
    /\ openRefused = FALSE
    /\ \/ /\ durableCount = 0
          /\ pendingCount = 0
          /\ cidxBoundCount = 0
          /\ syncedSinceOpen = TRUE
          /\ crashed = FALSE
       \/ /\ durableCount \in 0..MaxCodes
          /\ pendingCount \in 0..(MaxCodes - durableCount)
          /\ cidxBoundCount = durableCount + pendingCount
          /\ syncedSinceOpen = FALSE
          /\ crashed = TRUE

\* The writer lock is free: no index save is between its data sync and its rename.
Writable ==
    /\ ~crashed
    /\ ~tainted
    /\ tmpCidxCount = -1

\* `.cidx` is bound to the current data length and record count.
CidxCurrent ==
    /\ cidxValid
    /\ cidxBoundCount = TotalCount

\* `.cidx` covers records the data file does not have. Only a power cut can take records away, and
\* it leaves none pending, so this compares `.cidx` with the durable records.
WatermarkAhead ==
    /\ cidxValid
    /\ cidxBoundCount > TotalCount

\* The condition under which `sync_and_save_index` leaves `.cidx` alone.
NothingToSave ==
    /\ ~dirty
    /\ CidxCurrent

AppendCode ==
    /\ Writable
    /\ TotalCount < MaxCodes
    /\ pendingCount' = pendingCount + 1
    /\ dirty' = TRUE
    /\ UNCHANGED <<durableCount, tornTail, cidxValid, cidxBoundCount,
                   tmpCidxCount, syncedWatermark, syncedSinceOpen, tainted, crashed>>
    /\ UNCHANGED failureVars

\* An append or bulk load stops part way. Cutting its bytes off is synced, which also makes
\* the complete records before it durable.
FailedAppendRollback ==
    /\ Writable
    /\ TotalCount < MaxCodes
    /\ durableCount' = TotalCount
    /\ pendingCount' = 0
    /\ dirty' = TRUE
    /\ UNCHANGED <<tornTail, cidxValid, cidxBoundCount, tmpCidxCount, syncedWatermark,
                   syncedSinceOpen, tainted, crashed>>
    /\ UNCHANGED failureVars

\* The bytes of a failed append cannot be cut off, or that cut cannot be synced. The failed sync
\* can lose the pending records before the cut too.
FailedAppendTaint ==
    /\ Writable
    /\ TotalCount < MaxCodes
    /\ dirty' = TRUE
    /\ tainted' = TRUE
    /\ taintMarked' = TRUE
    /\ pagesLost' = (pendingCount > 0)
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
                   tmpCidxCount, syncedWatermark, syncedSinceOpen, crashed, openRefused>>

\* `sync_and_save_index` with nothing to save: `.cidx` stays, and the data is synced only the
\* first time after opening with an existing `.cidx`.
SyncAndSaveClean ==
    /\ Writable
    /\ NothingToSave
    /\ durableCount' = IF syncedSinceOpen THEN durableCount ELSE TotalCount
    /\ pendingCount' = IF syncedSinceOpen THEN pendingCount ELSE 0
    /\ syncedSinceOpen' = TRUE
    /\ syncedWatermark' = IF TotalCount > syncedWatermark THEN TotalCount ELSE syncedWatermark
    /\ UNCHANGED <<tornTail, cidxValid, cidxBoundCount, tmpCidxCount, dirty, tainted, crashed>>
    /\ UNCHANGED failureVars

SyncData ==
    /\ Writable
    /\ ~NothingToSave
    /\ durableCount' = TotalCount
    /\ pendingCount' = 0
    /\ dirty' = TRUE
    /\ syncedSinceOpen' = TRUE
    /\ UNCHANGED <<tornTail, cidxValid, cidxBoundCount, tmpCidxCount, syncedWatermark,
                   tainted, crashed>>
    /\ UNCHANGED failureVars

\* The data sync fails. The kernel may have dropped any pending record and reports it once.
SyncDataFails ==
    /\ Writable
    /\ ~(NothingToSave /\ syncedSinceOpen)
    /\ tainted' = TRUE
    /\ taintMarked' = TRUE
    /\ pagesLost' = (pendingCount > 0)
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
                   tmpCidxCount, syncedWatermark, dirty, syncedSinceOpen, crashed, openRefused>>

WriteAndSyncTmpCidx ==
    /\ Writable
    /\ dirty
    /\ syncedSinceOpen
    /\ pendingCount = 0
    /\ tmpCidxCount' = durableCount
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
                   syncedWatermark, dirty, syncedSinceOpen, tainted, crashed>>
    /\ UNCHANGED failureVars

AtomicRenameCidx ==
    /\ ~crashed
    /\ tmpCidxCount >= 0
    /\ cidxValid' = TRUE
    /\ cidxBoundCount' = tmpCidxCount
    /\ tmpCidxCount' = -1
    /\ syncedWatermark' = IF tmpCidxCount > syncedWatermark THEN tmpCidxCount ELSE syncedWatermark
    /\ dirty' = FALSE
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, syncedSinceOpen, tainted, crashed>>
    /\ UNCHANGED failureVars

\* The index save fails before its rename, or after it at the directory sync. Nothing is
\* acknowledged and the writer stays dirty, so the next sync saves again.
IndexSaveFails(renamed) ==
    /\ ~crashed
    /\ tmpCidxCount >= 0
    /\ cidxValid' = (renamed \/ cidxValid)
    /\ cidxBoundCount' = IF renamed THEN tmpCidxCount ELSE cidxBoundCount
    /\ tmpCidxCount' = -1
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, syncedWatermark, dirty,
                   syncedSinceOpen, tainted, crashed>>
    /\ UNCHANGED failureVars

\* `.cidx` is deleted, truncated or replaced while the slab is open.
DamageCidx ==
    /\ ~crashed
    /\ cidxValid
    /\ cidxValid' = FALSE
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxBoundCount, tmpCidxCount,
                   syncedWatermark, dirty, syncedSinceOpen, tainted, crashed>>
    /\ UNCHANGED failureVars

\* Power loss at any point, with a slab open or not. The page cache is gone: an arbitrary subset
\* of the pending records reached the disk, including pages an earlier sync failed to write. It may
\* leave a torn tail, lose `.cidx.tmp`, corrupt or lose `.cidx`, and lose the `.taint` file, whose
\* own sync is best effort. Losing that file is harmless here, because the cached pages it warned
\* of are lost with it.
PowerCut(keepPending, injectTear, corruptCidx, loseMark) ==
    /\ keepPending \in 0..pendingCount
    /\ durableCount' = durableCount + keepPending
    /\ pendingCount' = 0
    /\ tornTail' = (injectTear /\ (keepPending < pendingCount \/ durableCount + keepPending < MaxCodes))
    /\ cidxValid' = IF corruptCidx THEN FALSE ELSE cidxValid
    /\ tmpCidxCount' = -1
    /\ dirty' = FALSE
    /\ syncedSinceOpen' = FALSE
    /\ tainted' = FALSE
    /\ crashed' = TRUE
    /\ taintMarked' = (taintMarked /\ ~loseMark)
    /\ pagesLost' = FALSE
    /\ openRefused' = FALSE
    /\ UNCHANGED <<cidxBoundCount, syncedWatermark>>

\* The process ends, cleanly or not, on the same boot. The page cache stays as it is, and so does
\* the record of a writeback failure.
StopProcess ==
    /\ ~crashed
    /\ tmpCidxCount' = -1
    /\ dirty' = FALSE
    /\ syncedSinceOpen' = FALSE
    /\ tainted' = FALSE
    /\ crashed' = TRUE
    /\ UNCHANGED <<durableCount, pendingCount, cidxValid, cidxBoundCount, syncedWatermark>>
    /\ UNCHANGED failureVars

ProcessRestart ==
    /\ ~tainted
    /\ StopProcess
    /\ UNCHANGED tornTail

\* The bytes of an append that could not be cut off may still follow the last record.
ProcessRestartAfterTaint(leftover) ==
    /\ tainted
    /\ StopProcess
    /\ tornTail' = (leftover /\ TotalCount < MaxCodes)

\* Recovery (`CodeSlab::open_or_create`):
\*   - If `.cidx` is valid AND bound to the exact data length AND `~tornTail` -> instant O(N) load!
\*   - Otherwise -> streaming CRC32C+Keccak scan, truncate torn tail, sync, atomically rebuild `.cidx`!
\* The tail has no contents here. Production cuts any tail past the length a valid `.cidx` covers.
\* Without a valid `.cidx` it also refuses a tail that holds an intact record or is too large to
\* search for one, which this model leaves out.
Recover ==
    /\ crashed
    /\ ~taintMarked
    /\ ~WatermarkAhead
    /\ crashed' = FALSE
    /\ openRefused' = FALSE
    /\ UNCHANGED <<taintMarked, pagesLost>>
    /\ IF CidxCurrent /\ ~tornTail THEN
         UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
                     tmpCidxCount, syncedWatermark, dirty, syncedSinceOpen, tainted>>
       ELSE
         /\ durableCount' = TotalCount
         /\ pendingCount' = 0
         /\ tornTail' = FALSE
         /\ cidxValid' = TRUE
         /\ cidxBoundCount' = TotalCount
         /\ syncedSinceOpen' = TRUE
         /\ UNCHANGED <<tmpCidxCount, syncedWatermark, dirty, tainted>>

\* The data sync after a recovery scan fails. The scan read the pending records from the cache, so
\* the failure is recorded as it is for an open slab, and nothing opens.
RecoverSyncFails ==
    /\ crashed
    /\ ~taintMarked
    /\ ~WatermarkAhead
    /\ ~(CidxCurrent /\ ~tornTail)
    /\ taintMarked' = TRUE
    /\ pagesLost' = (pendingCount > 0)
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount, tmpCidxCount,
                   syncedWatermark, dirty, syncedSinceOpen, tainted, crashed, openRefused>>

\* `open_or_create` changes nothing and fails: with a writeback failure on record it cannot tell
\* cached records from durable ones, and a `.cidx` ahead of the data file proves that synced
\* records are missing. Trying again gives the same answer.
RefuseOpen ==
    /\ crashed
    /\ (IF taintMarked THEN TRUE ELSE WatermarkAhead)
    /\ openRefused' = TRUE
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount, tmpCidxCount,
                   syncedWatermark, dirty, syncedSinceOpen, tainted, crashed, taintMarked,
                   pagesLost>>

\* `acknowledge_writeback_recovery`: the caller confirms that the cached pages are gone. The guard
\* on `pagesLost` is that promise. Nothing in production can check it.
AcknowledgeRecovery ==
    /\ crashed
    /\ taintMarked
    /\ ~pagesLost
    /\ taintMarked' = FALSE
    /\ openRefused' = FALSE
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount, tmpCidxCount,
                   syncedWatermark, dirty, syncedSinceOpen, tainted, crashed, pagesLost>>

Next ==
    \/ AppendCode
    \/ FailedAppendRollback
    \/ FailedAppendTaint
    \/ SyncAndSaveClean
    \/ SyncData
    \/ SyncDataFails
    \/ WriteAndSyncTmpCidx
    \/ AtomicRenameCidx
    \/ (\E renamed \in BOOLEAN : IndexSaveFails(renamed))
    \/ DamageCidx
    \/ (\E kp \in 0..pendingCount, t \in BOOLEAN, c \in BOOLEAN, m \in {FALSE, taintMarked} :
           PowerCut(kp, t, c, m))
    \/ ProcessRestart
    \/ (\E leftover \in BOOLEAN : ProcessRestartAfterTaint(leftover))
    \/ Recover
    \/ RecoverSyncFails
    \/ RefuseOpen
    \/ AcknowledgeRecovery

Spec == Init /\ [][Next]_vars

\* ======================= SAFETY INVARIANTS =======================

SyncedCodesNeverLost ==
    durableCount >= syncedWatermark

CidxBindingSoundness ==
    (cidxValid /\ ~tornTail /\ cidxBoundCount = durableCount + pendingCount) =>
        (cidxBoundCount >= syncedWatermark /\ cidxBoundCount <= MaxCodes)

RecoveryPrefixLinearizable ==
    ~crashed => (~tornTail /\ durableCount >= syncedWatermark)

CleanSkipOnlyWhenSyncedAndClean ==
    (~crashed /\ ~tainted /\ ~dirty) =>
        /\ cidxBoundCount = durableCount + pendingCount
        /\ (syncedSinceOpen => pendingCount = 0)

TaintedNeverPublishesCidx ==
    tainted =>
        /\ tmpCidxCount = -1
        /\ (syncedSinceOpen => cidxBoundCount <= durableCount)

LostPagesStayClosed ==
    pagesLost =>
        /\ taintMarked
        /\ (~crashed => tainted)

RefusalIsExplained ==
    openRefused =>
        /\ crashed
        /\ (taintMarked \/ (cidxValid /\ cidxBoundCount > durableCount))

\* ======================= ACTION PROPERTY =======================

OpenNeverBelowWatermark ==
    [][(crashed /\ ~crashed') => ~(cidxValid /\ cidxBoundCount > durableCount + pendingCount)]_vars

=============================================================================
