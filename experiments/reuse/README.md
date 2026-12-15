# Shadow evaluation against LEVM

This standalone research binary uses a sibling checkout of `lambdaclass/ethrex` at `../ethrex` relative to the EthrexDB repository root. It was tested against Ethrex `edb5c7a555226e2645708b21ea9592b19df0f4d3` with LEVM's default features disabled. Run from the EthrexDB root.

```sh
cargo run --manifest-path experiments/reuse/Cargo.toml
```

The binary executes one fixed Prague contract in ordinary LEVM on 162 distinct private v6 branches. The contract reverts when slot 0 is zero. Otherwise it reads the slot addressed by slot 1 and independently reads slot 2. It hashes each word 16 times, then returns their XOR. Branches represent preceding writes that change the guard, redirect a lookup, alias an earlier slot, delete a value or leave one input unchanged.

Each case compares four schedules with the same LEVM result.

| Schedule | What changes |
|---|---|
| Serial | Recompute both expressions in contract order. |
| Overlap | Evaluate the independent expression while the indirect read chain runs on another thread. |
| Reuse | Recheck the guard, pointer and current inputs. Reuse a prior pure hash chain only on exact 256-bit input equality. |
| Both | Combine overlap and reuse. Recalculate access gas in contract order even when the workers finish out of order. |

The overlap experiment takes one idea from [Weaver](https://arxiv.org/abs/2611.06462). The reuse experiment takes one idea from [Forerunner](https://www.microsoft.com/en-us/research/publication/forerunner-constraint-based-speculative-transaction-execution-for-ethereum/). The expression graph, code, gas calculation, empty calldata and fork are fixed. LEVM reads the same private storage via its database trait. The harness checks success or explicit revert, return data and gas, and requires empty logs and zero refunds. No speculative result reaches a canonical commit.

The local run passed 648 comparisons. There were 54 reverts. Among 108 successes, 56 reused neither expression, 44 reused one and 8 reused both. The grid deliberately exercises all three outcomes. The binary starts a thread per overlapping call and makes no throughput claim. General symbolic interpretation, transaction effects, receipts, block roots and Mainnet hit rates remain Ethrex integration work.
