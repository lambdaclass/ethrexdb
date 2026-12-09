The checkout is pinned to `d0477e22b4b9b377b77c7379d6d278e57f961822` and is read-only. GitHub returned 404 for `lambdaclass/ethrexdb` with the available access, so the complete `ARCHITECTURE.md` is below. The LOC figures are implementation budgets. The latency and I/O figures are benchmark targets, with acceptance criteria specified below.

# ethrexdb v0.1 architecture

**Build one mixed, path-ordered CoW tree, publish recent blocks through immutable overlays, and make a checkpoint the unit of durability.** A block has two independently observable states: visible to readers and durable after power loss. The API exposes both. The Ethereum state root authenticates consensus state. A separate physical root locates the pages that store it.

The MVP budget is **4,195 Rust LOC**, including the three I/O backends, benchmark binary, and tests. Its first performance question is whether 64–256 unrelated reads can finish in two to four dependent NVMe submission rounds on a realistically sized database. Batching gives one submission per cold tree level under the conditions in §4. Tree height, cache residency, and queue capacity determine the actual count.

## 1. Ownership, dataflow, and ethrex compatibility

```text
 ethrex execution / merkleizer                 ethrex RPC / newPayload
 validated header + AccountUpdatesList         begin_read(block | root)
                   |                                      |
                   v                                      v
       normalize against pinned parent           immutable ReadSnapshot
       verify changed MPT references            (disk base + overlay slice)
                   |                                      |
                   +----------> ReorgRing <----------------+
                               CommitOverlay[K]            |
                               sealed prefix               | unresolved keys
                                     |                     v
                              checkpoint writer      S3FifoPageCache
                                     |                     |
                                     v                     v
                              CoW nibble-ordered BranchPage / DataPage
                              flat accounts, slots, MPT paths together
                                                |
                                             PageStore
                                +---------------+---------------+
                                |               |               |
                         IoUringDirectStore  PosixFileStore  FaultInjecting
                         Linux / O_DIRECT    pread/pwrite    MemoryStore

 RocksDB retains headers, bodies, receipts, transaction indexes, and bytecode.
```

One process owns the page file under an exclusive OS file lock. One writer serializes durable checkpoints. Any number of in-process snapshots can read immutable versions. A snapshot owns the file handle and its version for its entire lifetime, including outstanding reads.

Four details of the pinned checkout govern the design.

| ethrex behavior | ethrexdb contract |
|---|---|
| `AccountState` contains nonce, balance, storage root, and code hash. `AccountStateSlimCodec` is an RLP list that represents either default hash with an empty string. | The disk flags restore precisely those defaults. At the `TrieDB` boundary, a flat account leaf returns **full canonical `AccountState` RLP**. Disk bytes and consensus bytes have separate encoders. [Account codecs](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/common/types/account.rs#L899) |
| The current flat account key is 64 nibbles followed by `16`. The storage key adds `17` between the terminated address and slot paths. | Strip and validate the markers at import. The flat key material occupies 32 or 64 bytes before page prefix compression. [Layer key builders](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/storage/layering.rs#L1633) |
| `removed` deletes the account. `removed_storage` resets its storage trie while allowing subsequent writes. A zero slot removes its leaf. ethrex preserves update order for repeated addresses. | Apply the final account state and a distinct wipe barrier. Same-block writes after the last wipe survive. `storage_at` returns `Option<U256>`. An absent slot returns `None`. [Update application](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/storage/store.rs#L6830) · [Pinned wipe lookup](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/storage/layering.rs#L904) |
| A trie commit can emit both `(node_path, node_rlp)` and `(terminated_full_path, leaf_value)`. Empty removal bytes and the single byte `0x80` have different meanings. `TrieDB::multi_get` preserves input order and per-key errors. | Distinguish node rows, flat rows, deletes, and the empty-root marker. Preserve duplicates, missing results, and individual errors through batching. [Node emission](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/common/trie/node.rs#L552) · [Empty root and removals](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/common/trie/trie.rs#L800) · [TrieDB](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/common/trie/db.rs#L28) |

`StateView::account_states_batch` accepts raw addresses. The existing storage batch accepts `(account_hash, storage_root, raw_slot)`. The adapter hashes the 20-byte address or 32-byte raw slot exactly once. Core APIs use distinct `AccountHash` and `SlotHash` types. A known-storage-root optimization accepts an owner handle issued by the **same snapshot**. [Storage batch contract](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/storage/store.rs#L8328)

## 2. Disk format v1

### File and root pages

The file is a sequence of 4,096-byte pages. `offset = checked_mul(page_id, 4096)`. Pages 0 and 1 are root slots. Ordinary page IDs begin at 2. Structural integers are unsigned little-endian. Hashes are raw 32-byte strings. Ethereum integer magnitudes use big-endian. All ranges below are half-open.

`PageRef` is 16 bytes: `id:u64`, then `birth_generation:u64`. Null is `(0,0)`. An ordinary reference must match both fields in the referenced page. Each page has a CRC32C over all 4,096 bytes with its checksum field zeroed. Writers zero padding, unused space, and reserved fields. The CRC32C check vector for ASCII `123456789` is `0xe3069283`.

| RootPage bytes | Field |
|---|---|
| `0..8` | Magic `ETHRXDB\0` |
| `8..10`, `10..12` | Format major `1`, minor `0` |
| `12`, `13`, `14..16` | Kind `0`, page shift `12`, header length `192` |
| `16..20`, `20..24` | CRC32C, required-feature mask `0` |
| `24..32` | Checkpoint generation `g`. Root slot must equal `g % 2` |
| `32..48`, `48..80` | Database UUID, chain genesis block hash |
| `80..88`, `88..120` | Checkpoint block number, block hash |
| `120..152` | Ethereum state root for that block |
| `152..168` | Physical state-tree `PageRef`, always present |
| `168..184` | First `FreeListPage` reference, nullable |
| `184..192` | `next_id`, exclusive logical high-water mark |
| `192..4096` | Reserved zero |

`create` builds the supplied genesis state, verifies its Ethereum root, and installs generation 0 in slot 0. Slot 1 starts zeroed. An empty synthetic genesis is valid for tests. A file with two invalid roots fails `open`. Creation uses an exclusive new file or a same-directory temporary file installed after initialization, with directory synchronization before success. Opening an existing file never initializes it as empty.

### Ordinary page header

| Bytes | BranchPage, DataPage, FreeListPage |
|---|---|
| `0..4` | Magic `EDP1` |
| `4`, `5`, `6`, `7` | Kind (`1` data, `2` branch, `3` free list), layout version `1`, tree level, prefix length in nibbles |
| `8..12`, `12..14` | CRC32C, entry count `n` |
| `14..16`, `16..18` | End of directory `lo`, start of packed cells `hi` |
| `18..24` | Reserved zero |
| `24..32`, `32..40` | Own page ID, birth generation |
| `40..56` | Auxiliary `PageRef`: null for data, leftmost child for branch, next page for free list |
| `56..64` | Reserved zero |

Data pages are level 0. Branch children have exactly `parent.level - 1`. Free-list pages use level and prefix length zero.

**Data and branch directory.** Starting at byte 64, store the longest common nibble prefix of the page’s directory keys. Pack the first nibble high and zero the unused low nibble for odd lengths. Each following directory slot is exactly six bytes, in key order:

```text
cell_offset:u16 | cell_bytes:u16 | suffix_nibbles:u8 | key_tag:u8
```

`lo = 64 + ceil(prefix_nibbles/2) + 6*n`. Each cell contains `packed_suffix || value`. Pack cells down from 4096 in directory order. `hi` is the lowest occupied cell offset, or 4096 if empty. The gap `[lo,hi)` is zero. An odd page prefix and its suffix are independently packed. Concatenate them as nibbles when comparing. On decode, validate bounds, cell lengths, non-overlap, padding, ordering, types, and reference bounds before accessing values.

**FreeListPage.** Starting at byte 64, store up to **168** fixed 24-byte extents, each `(first_id:u64, page_count:u64, death_generation:u64)`. `lo = 64 + 24*n`, `hi = 4096`. Extents across the chain are ordered by ID, disjoint, positive-length, and below `next_id`. Coalesce adjacent extents with equal death generation. A reference in the page header links to the next metadata page. Validate chain termination, cycles, and arithmetic on open.

### Keys and inline values

Compare keys by `(nibble_path, tag)`. Use ordinary lexicographic nibble order, with a path before its descendants and the tag breaking exact-path ties. For `A = keccak256(address20)` and `S = keccak256(raw_slot32)`:

| Tag | Logical key | Inline value |
|---|---|---|
| `0` state MPT node | `p`, `0..64` nibbles | `NodeValue` |
| `1` flat account | `A`, 64 nibbles | `storage_generation:u64 || SlimAccount` |
| `2` storage MPT node | `A || q`, `q` of `0..64` nibbles | `storage_generation:u64 || NodeValue` |
| `3` flat storage | `A || S`, 128 nibbles | `storage_generation:u64 || minimal_nonzero_U256_BE` |

For example, the state node at exactly `A`, the flat account at `A`, and that account’s storage root node all have identical packed paths. Their directory tags distinguish them. A storage subtree occupies a contiguous path range. A wipe touching that range removes only tags 2 and 3 for its owner.

`SlimAccount` starts with `flags:u8, nonce_len:u8, balance_len:u8`. Append the minimal nonce magnitude (`0..8` bytes), balance magnitude (`0..32`), storage root if bit 0 is set, and code hash if bit 1 is set. Zero integers have length zero. Clear bits restore `EMPTY_TRIE_HASH` and `EMPTY_KECCAK_HASH`, respectively. Reject unknown bits, leading zeroes, explicit default hashes, and trailing bytes. An all-default account has slim bytes `00 00 00`. Account existence is conveyed by the row, so a present default account remains distinguishable from absence.

`NodeValue` is `kind:u8 || child_bitmap:u16 || keccak256(rlp):[u8;32] || canonical_rlp`. Kinds `0,1,2,3` mean empty root, branch, extension, leaf. Only a branch uses the bitmap. Bit `i` indicates a nonempty child at nibble `i`. Canonical branch RLP supplies the actual ordered child references, including embedded children shorter than 32 bytes. A full branch in these fixed-length secure tries uses at most `3 + 16*33 + 1 = 532` RLP bytes. All node values fit inline. Preserve the root marker `0x80` at the empty state root. For a live account with an empty storage trie, synthesize that marker on a raw storage-root-node lookup. A missing owner has no storage namespace. [ethrex child reference encoding](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/common/trie/node_hash.rs#L55)

An account, nearby state leaves, and short MPT prefixes can share one DataPage. Within a contract, the same holds for nearby slot hashes and storage nodes. Reading that page fetches every resident sibling and its node data. Large contracts span pages, and a high-level MPT node can have descendants in many leaves. Measure co-location using the fraction of node-and-flat lookup pairs resolved from the same page.

### Storage incarnation and wipe rule

`storage_generation` is an account-incarnation token. On creation or wipe, assign `block_number + 1` with checked arithmetic. Genesis uses `1`. An ordinary update inherits the parent token. Normalize repeated operations within a block to the final incarnation and discard everything staged before the last wipe. Equal heights on competing forks are safe because the snapshot selects one immutable ancestry. Any logical result cache must include snapshot identity.

A slot or storage node is visible only if the owner exists and the row’s token equals the owner’s token. A wipe or deletion stops fallback to earlier overlays and disk for that owner. Search same-layer post-wipe writes **before** testing that layer’s barrier. At checkpoint, erase the old owner’s storage rows, then insert the surviving rows. This makes old storage reclaimable even if the contract is never touched again. The MVP pays for the range walk when checkpointing a large wipe.

## 3. Mutation, tree splits, and Merkle input

The physical tree is a CoW B+ tree ordered by packed nibble paths. A branch stores a leftmost child in its header and one `(lower_fence, right_child_ref)` entry per subsequent child. The value in each branch cell is exactly one `PageRef`. Descend through the last fence `<= key`, otherwise through the leftmost child. An empty directory has prefix length zero. Physical separators can use any path and tag in the ordering domain.

1. **Apply a block.** Group normalized operations by key. Traverse the parent root with sorted operations. Copy a touched page into writer-owned scratch on first mutation. Reuse that scratch copy for all subsequent changes in the checkpoint. Delete missing keys as a no-op. Repack after edits and measure actual encoded bytes.
2. **Split a data page.** For a single overflowing insertion or replacement, evaluate boundaries between adjacent entries. Recompute each side’s prefix, directory, and payload. Among feasible nonempty pairs, minimize the larger encoded size, breaking ties at the smaller index. Use the shortest prefix of the first right key with tag `0` that is greater than the last left key. If none qualifies, use the complete first right key and its tag. This also splits pages containing identical paths with different tags. Apply bulk edits incrementally or partition them repeatedly until every output fits.
3. **Split a branch.** For children `c0..cm` and fences `f1..fm`, promote `fj`. Left retains `c0..c(j-1)` and fences before `fj`. Right starts with `cj` in its header and retains fences after `fj`. Select a feasible byte-balanced pivot with at least two children on each side. Insert the promoted fence in the parent. Splitting the root creates one new level.
4. **Delete and merge.** Remove the cell. Below one-third occupancy, try an adjacent sibling under the same parent, preferring the right. Merge if the combined encoded page fits. A branch merge reinserts the intervening parent fence. Otherwise redistribute using the split rule and replace the parent fence. Propagate parent overflow or underflow. Drop empty children and collapse a one-child root. An empty physical tree uses one level-0 page. Range deletion uses a parent-stack cursor over the old snapshot, so rewriting pages cannot invalidate the scan.
5. **Finish CoW.** Assign new references to surviving dirty pages and substitute them bottom-up through the parent copies. Unchanged subtrees retain their references. Retire each replaced committed page once. Writer-private pages discarded during rebalancing return to the same transaction’s scratch pool. Only the final physical root enters the RootPage.

**Merkle input contract.** v0.1 accepts a validated header, parent identity, changed state/storage node bytes, flat changes, and `wiped_storages`. The existing ethrex merkleizer supplies the Ethereum root. The importer checks the post-state root row against the header and changed storage roots against the resulting account leaves. It handles `[]` as a deletion and root-path `[0x80]` as the empty trie. Identical duplicate rows coalesce. Conflicting final values require an ordered producer to resolve them before submission. [ethrex result structure](https://github.com/lambdaclass/ethrex/blob/d0477e22/crates/storage/store.rs#L2701)

A changed-node stream alone can leave obsolete internal paths after a branch collapses. Build the normalized delta by comparing parent and child MPTs in each changed scope. Walk nodes by absolute path, skipping a subtree only when both its path and authenticated reference match. Decode embedded children from their parent. Resolve a changed hashed child from supplied bytes or a parent-snapshot row at that path matching the expected hash. Fail on unresolved or mismatched references. Emit deletes for old-only paths and puts for new or changed paths. Reconcile leaves by their **full secure key** so moving a leaf to a shorter node path preserves its flat value. Cross-check supplied flat mutations against this result. For a wiped storage scope, use an empty old trie plus the owner barrier. Process explicit wipes even when the Ethereum root repeats.

This lets the MVP serve exact-path lookups and proofs without accumulating unreachable node rows. It also keeps physical splits independent of Ethereum branch shape.

## 4. Batched reads, direct I/O, and memory

A `ReadSnapshot` first resolves overlay hits, tombstones, and wipe barriers. For remaining disk keys, retain each original result position. Schedule owner-account lookups and storage rows **in the same physical traversal**. Their routing keys are known before either read completes. Join the answers by owner and incarnation afterward.

```text
frontier = { snapshot.physical_root => unresolved queries }

while frontier has work:
    deduplicate PageRefs and probe the cache
    issue read_pages(all misses at this level)
    validate each returned page against the requested reference
    on branches: group query positions by child for the next frontier
    on leaves:   decode results and scatter to every original position
```

A failure reading one page applies to all positions depending on that page. Independent positions retain their results. An absent leaf produces `Ok(None)`. A referenced page missing from the file produces an error.

**The two-to-four-round target.** For height `H` including leaves, with the top `T` levels resident, a successful lookup batch needs at most `H−T` dependent read rounds when the frontier fits one submission. For illustration, 32 rows per leaf and fanout 128 give about 67 million rows at four levels and 8.59 billion at five. A five-level tree with its root resident can serve a cold-leaf batch in four rounds. A fully cold five-level tree can require five. These are capacity examples. The benchmark measures achieved occupancy and height. Reserve upper pages inside the cache budget and report exactly which levels are resident.

### PageStore contract

```rust
pub trait PageStore: Send + Sync {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError>;
    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError>;
    fn sync_data(&self) -> Result<(), IoError>;
    fn ensure_len(&self, pages: u64) -> Result<(), IoError>;
    fn len_bytes(&self) -> Result<u64, IoError>;
}
```

`ReadBatch` owns bounded buffers and one indexed outcome per input ID. `WritePage` carries a page ID and a reference to exactly 4,096 bytes. Successful return from `write_pages` means every write completed. `sync_data` establishes durability for all preceding completed writes. Open/create and the exclusive file lock belong to the backend factory.

- **`IoUringDirectStore`.** Open with `O_DIRECT`, query the filesystem’s direct-I/O alignment, and verify that address, length, and offset requirements permit 4 KiB operations. Use a fixed pool of `#[repr(align(4096))]` page buffers with stable allocations. Give a worker exclusive ring ownership. For `n` distinct misses, fill `n` independent `READ` SQEs, set unique `user_data`, publish the SQ once, then `submit_and_wait(n)`. The normal path uses one `io_uring_enter` to submit and wait for the entire batch. No per-page wait or linked-read chain. Use SQ, CQ, and pool capacity of at least 512 for the 256-slot benchmark with distinct owners. Partition larger frontiers. Handle partial submission, interruption, short I/O, and out-of-order CQEs explicitly. Drain or cancel and reap outstanding operations before releasing any buffer, including on error or caller cancellation. Count extra enters. Direct mode must report unsupported configurations explicitly. [Linux submission semantics](https://man7.org/linux/man-pages/man2/io_uring_enter.2.html) · [Direct-I/O alignment](https://man7.org/linux/man-pages/man2/open.2.html) · [Rust ring API](https://docs.rs/io-uring/latest/io_uring/struct.IoUring.html)
- **`PosixFileStore`.** Use positional `FileExt` reads and writes, retrying interruptions and advancing over partial transfers. Unexpected EOF is an error. The MVP baseline loops through each batch synchronously. Linux uses `fdatasync`. On macOS use a full device flush for the durability contract. Buffered POSIX runs include the OS page cache in their measurements. [Linux sync semantics](https://man7.org/linux/man-pages/man2/fsync.2.html) · [Apple flush semantics](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/fsync.2.html)
- **`FaultInjectingMemoryStore`.** Keep stable media, pending writes, and pending file growth separately. Live reads observe completed writes. A successful sync makes the preceding writes and required length durable. A simulated crash may persist any subset of unsynced sectors, in any permitted order, then drops the rest and all process state. Support replay by seed and exact event schedule.

### Fixed-budget cache

`S3FifoPageCache` uses preallocated shard storage. Charge frames, lookup tables, queue indices, ghost keys, pinned upper pages, and alignment against `cache_bytes` at construction. Take the largest frame count fitting the budget. Disable caching if even one frame plus metadata cannot fit. Use `(file instance, page_id, birth_generation)` as the cache identity. Admit only verified committed pages.

Use a small FIFO targeting 10% of resident frames, a main FIFO for the remainder, a bounded key-only ghost FIFO, and saturating two-bit hit counters. A ghost hit enters main. On small-queue eviction, promote a page with at least two hits, otherwise remember its key. On main eviction, decrement and requeue a page with hits until a zero-count victim is available. Copy requested values or routing decisions out under a short shard guard. No caller retains an uncharged evicted frame. A full shard can bypass insertion. [S3-FIFO policy](https://s3fifo.com/)

For the first 32 GiB SIGMA run, start with **4 GiB cache**, **512 MiB overlay budget**, and one 512-page direct-I/O pool per configured worker. Each pool’s page payload is 2 MiB. Set and report separate bounds for dirty scratch, allocator metadata, batch scratch, and outstanding snapshots. A long-lived snapshot can retain overlays and disk pages. Under pressure, return writer backpressure or a capacity error while preserving the snapshot. On 16-thread UTILITY, benchmark worker count independently of reader count.

## 5. Reorg ring, durability, and reclamation

### Publication and rollback

`Published` contains `Arc<DiskVersion>`, an immutable array of `Arc<CommitOverlay>`, an active tip index, and a rollback floor. A delta contains block identity, per-key puts/deletes, and per-owner wipe barriers. Overlays hold no parent ownership chain. `ArcSwap<Published>` publishes the complete descriptor. `begin_read` acquires one owned descriptor, selects its block, and never consults a newer head. Snapshot acquisition and overlay reads take no writer lock. Cache misses can wait for I/O. [ArcSwap read guarantees](https://docs.rs/arc-swap/latest/arc_swap/docs/performance/index.html)

- `commit_block` validates parent hash, number, and parent Ethereum root. It publishes a complete overlay and returns `Visible`. A retry of the same tip block and identical commitment is idempotent. A conflicting parent gets `ParentMismatch`.
- Default `K=64`. Once a new child pushes the oldest overlay outside the window, seal that prefix and advance the rollback floor. A checkpoint worker captures the sealed prefix. Bound the pending sealed backlog and apply admission backpressure when full. Run disk I/O outside the publication lock.
- `rollback(depth)` bounds-checks then publishes a descriptor sharing the same array with a smaller tip index. This is **O(1) in rollback depth**, with no key undo, disk access, or synchronous destruction of discarded deltas. The next append builds a directory from the active prefix. Reclaim large discarded arrays off the publication path.
- On checkpoint completion, rebase the **current** active suffix onto the new `DiskVersion` under the publication lock. A rollback during I/O must never be undone by publishing a previously captured tip.
- `begin_read(BlockHash)` selects an exact retained canonical block. `begin_read(StateRoot)` selects the newest active occurrence. Empty blocks can share a root and still have distinct identities. Existing readers of a rolled-back block continue reading it. A request below the floor returns `BeyondRetention` or `StateUnavailable`.
- `checkpoint_through(block)` explicitly seals through that block and returns a `Durable` receipt after the second barrier. It advances the rollback floor. After restart, the caller replays later blocks from RocksDB using the checkpoint block hash. A caller promising durable acceptance must wait for that receipt or have a durable replay source.

### Commit protocol

To advance from durable generation `g` to `g+1`:

1. Capture the base, sealed delta, and eligible allocator state. Reserve pages, grow the file as needed, and build all replacement tree and free-list pages.
2. Write all new ordinary pages. Check every completion. Call `sync_data` and wait for success.
3. Encode the complete new RootPage. Write it to page `(g+1) % 2`. Check completion.
4. Call `sync_data` again. After success, publish the durable version and acknowledge the checkpoint. On an ambiguous root write or barrier failure, stop durable writes, drain I/O, and reopen to determine the winning generation before retrying.

Recovery validates both slots independently, including CRC, parity, version, database identity, reference bounds, and logical file length. Select the highest valid supported generation. Reject unknown required features. Verify the selected root tree page and allocator chain before enabling allocation. Validate descendants on access. A valid root pointing into corrupt durable data is a corruption error. An exclusive offline audit checks the full graph.

**Crash argument.** Until step 3, the last acknowledged root and its reachable pages remain intact. Once any part of the new root can persist, every page it references has passed the first barrier. A torn root fails validation under the checksum fault model, leaving the previous slot. A complete new root selects the new checkpoint, even if the caller missed the acknowledgement. After step 4, recovery must select the new generation. This requires a filesystem and device that honor successful flushes and isolate writes to their addressed sectors. CRC32C detects accidental damage probabilistically. The protocol assumes neither 4 KiB atomic writes nor a WAL. Initial file installation additionally synchronizes the containing directory. [File and directory durability](https://man7.org/linux/man-pages/man2/fsync.2.html)

### Epoch allocator

`death = d` means generation `d` is the **first** committed tree that cannot reach the retired page. Protect both valid recovery slots. Before publishing each `DiskVersion`, the writer records a weak reference to it. Readers, published descriptors, and in-flight I/O hold strong references. Only the writer creates disk versions. Once an old version has no strong owners, a new reader cannot acquire it.

```text
safe_floor = min(generations of valid disk slots,
                 generations of still-owned DiskVersions)

reuse an extent only when death <= safe_floor
```

This includes old readers no longer represented in the ring. It also protects the fallback root when no readers exist. Example: a page retired in generation 11 is still protected while slot 10 is valid. After the slots contain 11 and 12, it becomes eligible unless a reader still owns generation 10 or earlier.

The MVP rewrites the extent list at checkpoint. Debit data allocations from the start of eligible extents, then extend `next_id` as necessary. Add retired tree pages **and every page of the previous free-list chain** with death `g+1`. Coalesce. If this yields `E` extents, reserve `ceil(E/168)` metadata pages from eligible extent starts or the tail. Debiting starts can only preserve or reduce the extent count. Encode the result in the reserved chain, permitting empty trailing metadata pages. This avoids recursive allocation of allocator metadata.

Within `[2,next_id)`, each page belongs exactly once to the current tree, the current free-list chain, or a recorded free/quarantined extent. A quarantined extent may still be live in an older version. An aborted checkpoint’s tail lies outside the selected high-water mark and can be reused. Releasing the final pin allows reuse in subsequent allocating checkpoints. File size can remain at its high-water mark. A full allocator audit checks this partition and bounds after recovery.

## 6. Rust API and implementation budget

```rust
pub enum At {
    Head,
    BlockHash(H256),
    StateRoot(H256),
}

pub struct BlockId {
    pub number: u64,
    pub hash: H256,
    pub state_root: H256,
}

pub struct StateDiff {
    pub parent: BlockId,
    pub block: BlockId,
    pub state_updates: Vec<PathUpdate>,
    pub storage_updates: Vec<(AccountHash, Vec<PathUpdate>)>,
    pub wiped_storages: Vec<AccountHash>,
}

impl Database {
    pub fn begin_read(&self, at: At) -> Result<ReadSnapshot>;
    pub fn commit_block(&self, diff: StateDiff) -> Result<Visible>;
    pub fn checkpoint_through(&self, block: H256) -> Result<Durable>;
    pub fn rollback(&self, depth: usize) -> Result<BlockId>;
    pub fn state_root(&self) -> H256;
    pub fn durable_head(&self) -> Durable;
}

impl ReadSnapshot {
    pub fn state_root(&self) -> H256;
    pub fn account(&self, a: AccountHash) -> Result<Option<AccountState>>;
    pub fn storage(&self, a: AccountHash, s: SlotHash) -> Result<Option<U256>>;
    pub fn trie_node(&self, k: &NodeKey) -> Result<Option<Bytes>>;
    pub fn multi_get_accounts(&self, a: &[AccountHash]) -> Batch<AccountState>;
    pub fn multi_get_storage(&self, k: &[(AccountHash, SlotHash)]) -> Batch<U256>;
    pub fn multi_get_trie_nodes(&self, k: &[NodeKey]) -> Batch<Bytes>;
}

pub type Batch<T> = Vec<Result<Option<T>>>;
```

`NodeKey` contains `State | Storage(AccountHash)` plus an unterminated packed path. `PathUpdate` distinguishes `Node(path)` from `Flat(hash)` and carries put/delete explicitly after translation. A snapshot-bound `TrieDB` adapter handles terminated leaf queries, canonical RLP conversion, and ordered per-key errors. Its write-capable counterpart stages `put_batch` in a block builder. Only the database checkpoint API flips a superblock. Advertise `flatkeyvalue_computed` for complete snapshot scopes. A future partial snap-sync import needs an explicit completeness frontier.

**Cargo.toml.** Use edition 2024, `arc-swap = "1"`, `bytes = "1"`, `crc32c = "0.6"`, `thiserror = "2"`, `uuid = { version = "1", features = ["v4"] }`, and `rustix = { version = "1", features = ["fs"] }`. Put `io-uring = "0.7"` in Linux target dependencies. Pin `ethrex-common`, `ethrex-trie`, `ethrex-rlp`, and `ethrex-crypto` to the inspected Git revision and check in `Cargo.lock`. Use `proptest = "1"` and `tempfile = "3"` as dev dependencies. The bench CLI can compute percentiles from sorted samples.

| File | Contract | LOC |
|---|---|---:|
| `src/lib.rs` | Public API types, configuration, errors, receipts | 105 |
| `src/key.rs` | Hash newtypes, packed paths, ordering, shortest fences | 170 |
| `src/codec.rs` | Slim account, slots, node summaries, ethrex RLP conversion | 190 |
| `src/page.rs` | Root and ordinary page encoders, checked views, CRC | 360 |
| `src/tree.rs` | Mixed tree, cursor, CoW edits, split/merge, batched traversal | 525 |
| `src/alloc.rs` | Extents, epoch eligibility, metadata reservation, ownership audit | 275 |
| `src/io/mod.rs` | `PageStore`, aligned page type, batch outcomes | 90 |
| `src/io/posix.rs` | Positional file I/O, file locking, sync, initialization | 100 |
| `src/io/uring.rs` | Direct open, pool, SQ/CQ submission, drain and shutdown | 250 |
| `src/io/fault.rs` | Stable/pending media, sector persistence, replayable failure schedule | 150 |
| `src/cache.rs` | Fixed arenas, S3-FIFO queues, budget and counters | 195 |
| `src/ring.rs` | Immutable deltas, barriers, retained views, rollback, rebasing | 285 |
| `src/diff.rs` | ethrex path translation, authenticated changed-path walk, normalization | 260 |
| `src/db.rs` | Create/open, snapshot reads, checkpoint protocol and publication | 330 |
| `src/bin/ethrexdb-bench.rs` | Dataset builder, workload runner, metrics, JSON output | 225 |
| `tests/format.rs` | Golden bytes, malformed pages, codec compatibility | 110 |
| `tests/model.rs` | Differential state, MPT roots/proofs, wipes, forks, snapshots | 245 |
| `tests/crash.rs` | Crash boundaries, sector tears, allocator recovery | 215 |
| `tests/io.rs` | Batch order, queue behavior, short I/O, direct Linux integration | 115 |
| **Total** | **3,510 source and bench + 685 tests** | **4,195** |

Set `#![deny(unsafe_code)]` at the crate root and `#![forbid(unsafe_code)]` in core modules. Permit narrowly scoped, documented `unsafe` only in `io/uring.rs` for kernel-visible pointer lifetimes and SQ operations. The aligned page type itself needs no unsafe Rust.

## 7. Verification and benchmark gates

| Gate | Required evidence |
|---|---|
| Binary compatibility | Golden 4 KiB images for every page kind. Round-trip prefix lengths `0,1,63,64,65,127,128`, equal paths with different tags, all slim flag combinations, default versus literal zero hash, and maximum balances. Mutate offsets, CRC, birth generation, fences, cycles, and extent lengths. Decode must return a typed error. |
| Tree and Ethereum differential | Seeded random mutations against a `BTreeMap` model per retained block. Independent ethrex tries rebuild storage roots and the state root from model leaves. Compare every point and batch read, raw reachable node RLP, and selected inclusion/exclusion proofs. Force leaf moves, split cascades, merge cascades, and root collapse. |
| Wipes and forks | Start with slots `x,y`. Wipe and rewrite only `x`. Verify new `x`, absent `y`, absent obsolete storage-node paths, and the old snapshot’s original values. Repeat through checkpoint, deletion, same-block recreate, zero/reinsert, two wipes in one block, equal-root blocks, rollback, and competing children at the same height. |
| MVCC and reuse | Hold a reader across two root flips, overwrite the ring, roll back during checkpoint I/O, and force a tiny allocator to recycle IDs. Schedule a reader acquisition across publication. Verify old bytes, cache birth tags, fallback root readability, and eventual reuse after release. |
| Power loss | Crash after each write completion, during each sync, after sync 1, during every root sector, and after sync 2 before acknowledgement. Exhaustively enumerate sector masks for a small root-write case and use seeded reorder/drop schedules for larger files. Reopen with empty process caches. Compare block hash, Ethereum root, all rows, and allocator partition against the old and new models. After acknowledged sync 2, require the new model. Inject short writes, `ENOSPC`, `EIO`, and failed syncs. |
| I/O backend | Use distinct pages with identifiable contents, duplicate requests, missing keys, reversed completions, partial submissions, interrupted waits, and mixed success/error results. Trace a successful cold 256-page batch on Linux and require 256 independent read SQEs in one submission enter when capacity permits. Run the same logical suite on POSIX and fault memory. |

**Benchmark matrix.** Run `cargo run --release --bin ethrexdb-bench --` with `--backend posix|uring-direct`, `--workload multiget|random-write|block-commit`, `--seed`, `--cache-bytes`, `--queue-depth`, `--readers`, and `--json`. Use an identical populated image and workload stream for both file backends. Restore the same baseline before write runs.

| Workload | Configuration and result |
|---|---|
| `MultiGet-64`, `MultiGet-256` | Measure account, slot, and node batches separately. Include uniformly distributed distinct leaf pages, one hot contract, common prefixes, misses, duplicates, and mixed owners. Run with cold upper levels and with explicitly warmed upper levels. Report dependent rounds and physical pages per batch alongside latency. |
| `RandomWrite` | Seeded uniform and skewed updates at controlled tree occupancy. Count logical bytes, distinct dirty pages, splits, merges, allocator metadata bytes, and physical write amplification. |
| `BlockCommit` | Use 500, 1,000, and 2,000 mutated slots per block with account changes, node updates, slot deletes, and a separate large-wipe case. Measure overlay publication, durable checkpoint including both barriers, and sustained throughput after the ring has filled. Add runs with 1 and 16 readers and with one long-lived snapshot. |
| Trace replay | For claims about 15–30M or 45M+ gas blocks, replay labeled real block diffs. Synthetic slot counts characterize storage load. Gas-to-slot correspondence comes from the trace. |

Report p50/p95/p99 per operation, blocks/s, keys/s, total sample count, overlay hits, cache hits/misses, submitted and completed page bytes, queue depth, SQEs per enter, actual enters, device read/write bytes, sync latency, peak RSS, tree height, fill, and checkpoint lag. Measure device bytes from an isolated NVMe device’s counter deltas and report other device traffic if present. Buffered POSIX reads can hit the OS cache. Record cold-cache methodology, filesystem, kernel, device, cache cap, worker count, and dataset-to-RAM ratio. [Linux device counters](https://docs.kernel.org/admin-guide/iostats.html)

**Acceptance for the performance claim:** On each target host, publish the distribution of dependent rounds for both batch sizes. A two-to-four-round claim requires the measured dataset, resident levels, queue capacity, and cold-leaf conditions alongside the result. The single-enter trace establishes cross-page submission. End-to-end p99 and device bytes establish whether it improved the workload.

## 8. Production path

| v0.1 choice | Phase 2 evolution |
|---|---|
| ethrex computes the Ethereum root. ethrexdb verifies and stores changed reachable nodes and flat values. | Recompute changed MPT branches directly from page-local summaries. Keep canonical RLP and logical keys compatible. |
| Wipes become visible immediately through barriers. Checkpointing physically walks the old owner range. | Detach owner ranges and reclaim subtrees incrementally with a durable pending-work cursor. Preserve token checks on reads. |
| An extent chain is rewritten per checkpoint. | Add a CoW extent index when measured allocator write amplification warrants it. Introduce its root through a required feature bit. |
| One durable writer, one active canonical suffix, replay after restart, and bounded reorg depth. | Integrate ethrex fork choice, durable payload replay, deep-reorg recovery, and operational snapshot policy. Coordinate RocksDB and ethrexdb via durable block-hash anchors and an idempotent recovery protocol before enabling production writes. |
| Complete-state fixtures and a standalone API. | Add ordered bulk snap-sync loading, verified import checkpoints, and live `Store` / `StateView` / `TrieDB` wiring. Keep the existing RocksDB path available for differential replay during rollout. |

The first milestone is a format-v1 image that all three backends can reopen and read identically after splits, wipes, rollbacks, and simulated power loss. The next is a Linux trace demonstrating a genuine cross-page submission and a benchmark report giving its cost on SIGMA and UTILITY. Mainnet readiness depends on those results and the two-store recovery contract.