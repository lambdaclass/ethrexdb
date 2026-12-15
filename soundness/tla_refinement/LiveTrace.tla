---------------------------- MODULE LiveTrace ----------------------------
EXTENDS M58BaseDeltaReorg, LiveData, TLC
VARIABLE cursor
CONSTANT Mutation

\* Equality here preserves the observed fork identity across rollback and
\* checkpoint promotion. Let TLC search over unobserved buckets and values.
Projection ==
    <<diskGen, durableHash,
      [i \in 1..Len(ring) |-> <<ring[i].parentHash, ring[i].hash>>],
      rollbackFloor, ckptInFlight, lidxAttached, lidxSnapGen, lidxBoundGen,
      Cardinality({r \in Readers : readerState[r].active}), crashed>>

\* Negative controls keep the same model, perturbing one observed field only.
Samples ==
    CASE Mutation = 0 -> Observed
      [] Mutation = 1 -> [Observed EXCEPT ![5][2][5] = 0]
      [] Mutation = 2 -> [Observed EXCEPT ![25][1] = "PowerCut"]
      [] Mutation = 3 -> [Observed EXCEPT ![18][2][2].fork = 1]

NamedStep(name) ==
    CASE name = "CommitBlock" -> \E b \in Buckets, v \in {0,2}, f \in Forks : CommitBlock(b,v,f)
      [] name = "ExplicitSeal" -> \E s \in 1..RingCap : ExplicitSeal(s)
      [] name = "ReorgRollback" -> \E d \in 1..RingCap : ReorgRollback(d)
      [] name = "ReaderBegin" -> \E r \in Readers : ReaderBegin(r)
      [] name = "ReaderEnd" -> \E r \in Readers : ReaderEnd(r)
      [] name = "AsyncCkptStart" -> AsyncCkptStart
      [] name = "AsyncCkptComplete" -> AsyncCkptComplete
      [] name = "RebuildLidx" -> RebuildLidx
      [] name = "DetachLidx" -> DetachLidx
      [] name = "CompactDetachLidx" -> CompactDetachLidx
      [] name = "PowerCut" -> PowerCut
      [] name = "Recover" -> Recover

TraceInit ==
    /\ Init
    /\ cursor = 1
    /\ Samples[1][1] = "Init"
    /\ Projection = Samples[1][2]

TraceNext ==
    /\ cursor < Len(Samples)
    /\ cursor' = cursor + 1
    /\ NamedStep(Samples[cursor+1][1])
    /\ Projection' = Samples[cursor+1][2]
    /\ Next

\* A search with no matching successor terminates normally too. The runner
\* therefore requires a positive witness from the last observation.
Witness == IF cursor = Len(Samples) THEN PrintT("LIVE_TRACE_ACCEPTED") ELSE TRUE
=============================================================================
