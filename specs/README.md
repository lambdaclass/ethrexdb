# `ethrexdb` Formal TLA+ Specifications

Inspired by `lambdaclass/spawned` and FoundationDB/TigerBeetle formal verification workflows, these specifications formally model `ethrexdb`'s two highest-risk state machines:

1. **[`DoubleRootAndEpochAlloc.tla`](DoubleRootAndEpochAlloc.tla)** (`DoubleRootAndEpochAlloc.cfg`)
   - Models the 4-step double-buffered `RootPage` commit (`WriteOrdinary -> SyncBarrier1 -> WriteAlternateRoot -> SyncBarrier2`), sudden power loss at any step with arbitrary unsynced writes and torn root headers, MVCC reader snapshot pins, and `EpochAllocator` quarantine/reuse.
   - Verifies invariants: `AtLeastOneValidRoot`, `CrashRecoverability`, `ReaderPinSafety`, `NoPrematurePageReuse`, `ZeroPageLeaks`.

2. **[`AsyncCheckpointAndReorg.tla`](AsyncCheckpointAndReorg.tla)** (`AsyncCheckpointAndReorg.cfg`)
   - Models the Tokio-free `spawned-concurrency` `CheckpointActor`, `ReorgRing` (`tip` / `rollback_floor`), concurrent `commit` & `rollback`, transient storage offline failures + retries, and clean `shutdown`.
   - Verifies invariants: `RollbackFloorSafety`, `InFlightBoundedByFloor`, `CleanShutdownNoStrandedWork`.

## Running TLC Model Checking

Install TLA+ tools (`tla2tools.jar`) and Java 17+, then run:

```bash
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC \
  -workers auto -config specs/DoubleRootAndEpochAlloc.cfg specs/DoubleRootAndEpochAlloc.tla

java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC \
  -workers auto -config specs/AsyncCheckpointAndReorg.cfg specs/AsyncCheckpointAndReorg.tla
```
