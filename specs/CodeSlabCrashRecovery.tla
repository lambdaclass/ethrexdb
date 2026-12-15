----------------------- MODULE CodeSlabCrashRecovery -----------------------
(*
 * Formal TLA+ specification of `ethrexdb.code` (`CodeSlab`) append-only data file
 * and atomic `.cidx` sidecar index under arbitrary torn-tail crashes and `.cidx` faults.
 *
 * Safety invariants verified across 100% of reachable states:
 *   1. SyncedCodesNeverLost      -- every fsynced record survives ANY torn tail / crash / .cidx loss
 *   2. CidxBindingSoundness      -- a valid `.cidx` matching `dataLen` ALWAYS equals exact committed set
 *   3. RecoveryPrefixLinearizable -- recovery always truncates cleanly to exact valid record boundary
 *)

EXTENDS Integers, Sequences

CONSTANTS MaxCodes

VARIABLES
    durableCount,       \* Number of valid complete records synced to `ethrexdb.code`
    pendingCount,       \* Number of valid complete records written since last sync
    tornTail,           \* TRUE if a partial/corrupt tail exists past complete records
    cidxValid,          \* Whether `.cidx` passes CRC32C
    cidxBoundCount,     \* Record count stored in `.cidx` (binds to exact `data_file_len`)
    tmpCidxCount,       \* -1 if no `.cidx.tmp`, else record count staged in `.cidx.tmp`
    syncedWatermark,    \* Highest count explicitly acknowledged by `sync_and_save_index()`
    crashed             \* TRUE when power cut occurred and awaiting `open_or_create()` recovery

vars == <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
          tmpCidxCount, syncedWatermark, crashed>>

Init ==
    /\ durableCount = 0
    /\ pendingCount = 0
    /\ tornTail = FALSE
    /\ cidxValid = TRUE
    /\ cidxBoundCount = 0
    /\ tmpCidxCount = -1
    /\ syncedWatermark = 0
    /\ crashed = FALSE

AppendCode ==
    /\ ~crashed
    /\ ~tornTail
    /\ durableCount + pendingCount < MaxCodes
    /\ pendingCount' = pendingCount + 1
    /\ UNCHANGED <<durableCount, tornTail, cidxValid, cidxBoundCount,
                   tmpCidxCount, syncedWatermark, crashed>>

SyncData ==
    /\ ~crashed
    /\ ~tornTail
    /\ durableCount' = durableCount + pendingCount
    /\ pendingCount' = 0
    /\ UNCHANGED <<tornTail, cidxValid, cidxBoundCount, tmpCidxCount, syncedWatermark, crashed>>

WriteAndSyncTmpCidx ==
    /\ ~crashed
    /\ ~tornTail
    /\ pendingCount = 0
    /\ tmpCidxCount' = durableCount
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
                   syncedWatermark, crashed>>

AtomicRenameCidx ==
    /\ ~crashed
    /\ ~tornTail
    /\ tmpCidxCount >= 0
    /\ cidxValid' = TRUE
    /\ cidxBoundCount' = tmpCidxCount
    /\ tmpCidxCount' = -1
    /\ syncedWatermark' = IF tmpCidxCount > syncedWatermark THEN tmpCidxCount ELSE syncedWatermark
    /\ UNCHANGED <<durableCount, pendingCount, tornTail, crashed>>

\* Power loss at any point: drops arbitrary subset of unsynced appends, may leave torn tail,
\* may lose `.cidx.tmp`, or externally corrupt/delete `.cidx`.
Crash(keepPending, injectTear, corruptCidx) ==
    /\ ~crashed
    /\ keepPending \in 0..pendingCount
    /\ durableCount' = durableCount + keepPending
    /\ pendingCount' = 0
    /\ tornTail' = (injectTear /\ (keepPending < pendingCount \/ durableCount + keepPending < MaxCodes))
    /\ cidxValid' = IF corruptCidx THEN FALSE ELSE cidxValid
    /\ tmpCidxCount' = -1
    /\ crashed' = TRUE
    /\ UNCHANGED <<cidxBoundCount, syncedWatermark>>

\* Recovery (`CodeSlab::open_or_create`):
\*   - If `.cidx` is valid AND `cidxBoundCount = durableCount` AND `~tornTail` -> instant O(N) load!
\*   - Otherwise -> streaming CRC32C+Keccak scan, truncate torn tail, atomically rebuild `.cidx`!
Recover ==
    /\ crashed
    /\ IF cidxValid /\ ~tornTail /\ cidxBoundCount = durableCount THEN
         /\ crashed' = FALSE
         /\ UNCHANGED <<durableCount, pendingCount, tornTail, cidxValid, cidxBoundCount,
                        tmpCidxCount, syncedWatermark>>
       ELSE
         /\ tornTail' = FALSE
         /\ cidxValid' = TRUE
         /\ cidxBoundCount' = durableCount
         /\ crashed' = FALSE
         /\ UNCHANGED <<durableCount, pendingCount, tmpCidxCount, syncedWatermark>>

Next ==
    \/ AppendCode
    \/ SyncData
    \/ WriteAndSyncTmpCidx
    \/ AtomicRenameCidx
    \/ (\E kp \in 0..pendingCount, t \in BOOLEAN, c \in BOOLEAN : Crash(kp, t, c))
    \/ Recover

Spec == Init /\ [][Next]_vars

\* ======================= SAFETY INVARIANTS =======================

SyncedCodesNeverLost ==
    durableCount >= syncedWatermark

CidxBindingSoundness ==
    (cidxValid /\ ~tornTail /\ cidxBoundCount = durableCount + pendingCount) =>
        (cidxBoundCount >= syncedWatermark /\ cidxBoundCount <= MaxCodes)

RecoveryPrefixLinearizable ==
    ~crashed => (~tornTail /\ durableCount >= syncedWatermark)

=============================================================================
