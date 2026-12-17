# Prepare a commit during post-execution validation

The optional [Ethrex adapter](./ethrex-0e0580fa.patch) targets Ethrex `0e0580fa`. Point its storage crate at the matching EthrexDB candidate first. The patch changes the session adapter only. A client that calls the original `session.finish(update)` still runs both stages in sequence.

1. After the final batch, call `session.prepare_finish(update)`. It consumes the session and the complete write set. Do this while the execution thread validates receipts, requests and the block header. The returned `PreparedV2Commit` starts draining the four shards, indexes the writes and resolves cached parent rows without publishing state. Existing non-wiped owners with a known generation can also populate their storage rows here.
2. Retain the prepared result until validation completes. On cancellation, a failed fence or an invalid block, drop it. Dropping a prepared commit cancels its remaining work and releases the snapshot. Callers never need to manufacture a replacement update.
3. Only after the existing commit gate succeeds, call `prepared.finish()`. It collects replies within the original shared deadline, checks the parent and incarnation, and publishes through the normal commit path. A changed physical root or overlay boundary invalidates prepared row maps. Large or backpressured updates skip eager indexing.

The parent state root alone does not identify the accounts the final block touches. Preparation therefore consumes the final write set. Execution-time submissions remain speculative. A late write can reuse a speculative branch without loading a missing parent anchor only if every prior child group matches exactly and new writes affect disjoint groups. Generation mismatches, tombstones and changed or removed writes require the authoritative path.

The existing M28 diagnostic reports the time between preparation and finalization as `gate_us`. The `cvar_us` timer includes both stages of indexing and reply collection, excluding the caller's gate interval. Use client block time to evaluate a win. Moving work earlier can change the reported drain even when the total is unchanged.

The inline hash experiment batches up to eight independent v6 owners. It limits the deferred payload to 64 owners with at most 20 live slots each. Larger workloads retain parallel root calculation. Authenticated cache results, splits, wipes and deletes still use the same overlay transitions. No extra worker threads, persistent files or environment variables are required.
