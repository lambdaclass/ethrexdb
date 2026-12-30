//! What lets a finished shard of a [`V6ShardedBulkSession`] be the only copy of its rows.
//!
//! A shard is written once and never changed: building it again uses other pages. So after
//! [`V6ShardedBulkSession::sync`], a record of where its pages are ([`V6ShardedBulkSession::shard_record`])
//! is all that a later process needs to go on with it ([`V6ShardedBulkSession::reopen`]), and its slots
//! can be read ([`V6ShardedBulkSession::shard_reader`]) while the session goes on.
//!
//! The owner of the session keeps the records. This is the order of steps that is safe at every point:
//! build the shard, `sync`, store its record durably, and only then delete what it was built from. If the
//! record replaces an older one, the pages of that one are used again only after
//! [`V6ShardedBulkSession::release_superseded`].

use super::*;

const RECORD_MAGIC: &[u8; 8] = b"EXV6SHD1";
const RECORD_HASH_LEN: usize = 32;
/// Leaf pages read at once while a reader goes through a shard in order.
const MAX_READ_AHEAD: usize = 64;

/// Pages that no shard uses.
#[derive(Default)]
pub(super) struct UnusedPages {
    /// Of failed builds, and of replaced shards once nothing needs them any more.
    pub(super) reusable: Vec<FreeExtent>,
    /// Replaced shards, by index. A record of them may still be stored.
    superseded: Vec<(usize, Arc<CompletedV6Shard>)>,
    /// Replaced shards of which no record is left, but maybe a reader.
    released: Vec<Arc<CompletedV6Shard>>,
}

impl UnusedPages {
    pub(super) fn supersede(&mut self, shard_idx: usize, shard: Arc<CompletedV6Shard>) {
        self.superseded.push((shard_idx, shard));
    }

    /// Only the owner of the last reference frees the pages, so none has a reader.
    pub(super) fn collect_released(&mut self) {
        let reusable = &mut self.reusable;
        let before = reusable.len();
        self.released.retain_mut(|shard| match Arc::get_mut(shard) {
            Some(shard) => {
                reusable.append(&mut shard.allocated_extents);
                false
            }
            None => true,
        });
        // Builds need several pages in a row, so neighbors have to become one again.
        if reusable.len() > before {
            reusable.sort_unstable_by_key(|extent| extent.first_id);
            reusable.dedup_by(|next, extent| {
                let adjacent = extent.end_id() == Some(next.first_id);
                if adjacent {
                    extent.page_count += next.page_count;
                }
                adjacent
            });
        }
    }

    /// Everything, for the free list of the finished database. Fails if something still reads a replaced
    /// shard, as the database would write to its pages.
    pub(super) fn into_extents(self) -> Result<Vec<FreeExtent>> {
        let mut extents = self.reusable;
        let replaced = self.superseded.into_iter().map(|(_, shard)| shard);
        for shard in replaced.chain(self.released) {
            extents.append(&mut without_readers(shard)?.allocated_extents);
        }
        Ok(extents)
    }
}

/// A finished database changes its pages, so nothing may read the shards any more.
pub(super) fn without_readers(shard: Arc<CompletedV6Shard>) -> Result<CompletedV6Shard> {
    Arc::try_unwrap(shard).map_err(|_| {
        DbError::Bulk(BulkError::InvalidShardLayout(
            "a shard of the session is still being read".to_string(),
        ))
    })
}

/// Whether `err` shows that a file or a record is damaged, and not only that it could not be read now.
pub fn is_damage(err: &DbError) -> bool {
    let io = |err: &IoError| matches!(err, IoError::UnexpectedEof { .. });
    match err {
        DbError::Io(err)
        | DbError::Tree(TreeError::Io(err))
        | DbError::Bulk(BulkError::Io(err)) => io(err),
        DbError::Page(_)
        | DbError::Codec(_)
        | DbError::Diff(_)
        | DbError::Alloc(_)
        | DbError::Tree(_)
        | DbError::Bulk(_) => true,
        _ => false,
    }
}

/// The pages that no shard of `records` uses: runs in between, and the number of pages before the rest.
pub fn unused_pages_of_records(records: &[Vec<u8>]) -> Result<(Vec<(PageId, u64)>, PageId)> {
    let shards = records
        .iter()
        .map(|record| Ok(Some(Arc::new(decode_record(record)?.2))))
        .collect::<Result<Vec<_>>>()?;
    let (unused, end) = unused_pages(&shards)?;
    let unused = unused.iter().map(|run| (run.first_id, run.page_count));
    Ok((unused.collect(), end))
}

fn malformed(what: &str) -> DbError {
    DbError::Bulk(BulkError::InvalidShardLayout(format!("shard record: {what}")))
}

fn encode_record(shard_idx: usize, density: AnchorDensity, shard: &CompletedV6Shard) -> Result<Vec<u8>> {
    let out = &shard.output;
    let mut buf = Vec::with_capacity(16 * 1024);
    buf.extend_from_slice(RECORD_MAGIC);
    buf.extend_from_slice(&(shard_idx as u32).to_le_bytes());
    buf.push(match density {
        AnchorDensity::Dense => 0,
        AnchorDensity::Sparse => 1,
    });
    buf.extend_from_slice(&[out.bucket_lo, out.bucket_hi]);
    for subtrees in [&out.flat_subtrees, &out.merkle_subtrees] {
        buf.extend_from_slice(&(subtrees.len() as u32).to_le_bytes());
        for (bucket, root, level) in subtrees {
            buf.extend_from_slice(&[*bucket, *level]);
            buf.extend_from_slice(&root.id.to_le_bytes());
            buf.extend_from_slice(&root.birth_generation.to_le_bytes());
        }
    }
    buf.extend_from_slice(out.flat_anchor_digest.as_bytes());
    buf.extend_from_slice(out.merkle_anchor_digest.as_bytes());
    for count in [
        out.flat_anchor_count,
        out.merkle_anchor_count,
        out.entries,
        out.leaf_pages,
        out.branch_pages,
        out.leaf_used_bytes,
        out.branch_used_bytes,
        out.logical_bytes,
    ] {
        buf.extend_from_slice(&count.to_le_bytes());
    }
    buf.extend_from_slice(&(shard.verified_l3.len() as u32).to_le_bytes());
    for summary in &shard.verified_l3 {
        if summary.has_hashed_single_leaf() {
            return Err(malformed("a summary without its value"));
        }
        let summary = summary.encode();
        buf.extend_from_slice(&(summary.len() as u32).to_le_bytes());
        buf.extend_from_slice(&summary);
    }
    buf.extend_from_slice(&(shard.allocated_extents.len() as u32).to_le_bytes());
    for extent in &shard.allocated_extents {
        buf.extend_from_slice(&extent.first_id.to_le_bytes());
        buf.extend_from_slice(&extent.page_count.to_le_bytes());
    }
    let hash = crate::keccak256(&buf);
    buf.extend_from_slice(hash.as_bytes());
    Ok(buf)
}

struct RecordReader<'a>(&'a [u8]);

impl<'a> RecordReader<'a> {
    fn bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len).ok_or_else(|| malformed("too short"))?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.bytes(N)?);
        Ok(out)
    }

    fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_le_bytes)
    }

    /// A number of entries that take at least `size` bytes each, so nothing absurd is allocated.
    fn count(&mut self, size: usize) -> Result<usize> {
        let count = u32::from_le_bytes(self.array()?) as usize;
        if count > self.0.len() / size {
            return Err(malformed("too short"));
        }
        Ok(count)
    }

    fn subtrees(&mut self) -> Result<Vec<(u8, PageRef, u8)>> {
        (0..self.count(18)?)
            .map(|_| {
                let [bucket, level] = self.array()?;
                let (id, birth_generation) = (self.u64()?, self.u64()?);
                Ok((bucket, PageRef { id, birth_generation }, level))
            })
            .collect()
    }
}

fn decode_record(record: &[u8]) -> Result<(usize, AnchorDensity, CompletedV6Shard)> {
    let (body, hash) = record
        .len()
        .checked_sub(RECORD_HASH_LEN)
        .and_then(|len| record.split_at_checked(len))
        .ok_or_else(|| malformed("too short"))?;
    if crate::keccak256(body).as_bytes() != hash {
        return Err(malformed("wrong checksum"));
    }
    let mut r = RecordReader(body);
    if &r.array::<8>()? != RECORD_MAGIC {
        return Err(malformed("another version"));
    }
    let shard_idx = u32::from_le_bytes(r.array()?) as usize;
    let [density, bucket_lo, bucket_hi] = r.array()?;
    let density = match density {
        0 => AnchorDensity::Dense,
        1 => AnchorDensity::Sparse,
        _ => return Err(malformed("unknown anchor density")),
    };
    let (flat_subtrees, merkle_subtrees) = (r.subtrees()?, r.subtrees()?);
    let (flat_anchor_digest, merkle_anchor_digest) = (H256(r.array()?), H256(r.array()?));
    let output = BulkShardOutputV6 {
        bucket_lo,
        bucket_hi,
        flat_subtrees,
        merkle_subtrees,
        flat_anchor_digest,
        merkle_anchor_digest,
        flat_anchor_count: r.u64()?,
        merkle_anchor_count: r.u64()?,
        entries: r.u64()?,
        leaf_pages: r.u64()?,
        branch_pages: r.u64()?,
        leaf_used_bytes: r.u64()?,
        branch_used_bytes: r.u64()?,
        logical_bytes: r.u64()?,
    };
    let verified_l3 = (0..r.count(5)?)
        .map(|_| {
            let len = r.count(1)?;
            Ok(SubtreeSummary::decode_for_format(r.bytes(len)?, true)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let allocated_extents = (0..r.count(16)?)
        .map(|_| {
            Ok(FreeExtent {
                first_id: r.u64()?,
                page_count: r.u64()?,
                death_generation: 0,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if !r.0.is_empty() {
        return Err(malformed("too long"));
    }
    let shard = CompletedV6Shard {
        output,
        verified_l3,
        allocated_extents,
    };
    Ok((shard_idx, density, shard))
}

/// The pages of `2..end` that no shard uses. Fails if two shards use the same page.
fn unused_pages(shards: &[Option<Arc<CompletedV6Shard>>]) -> Result<(Vec<FreeExtent>, PageId)> {
    let mut used: Vec<(PageId, PageId)> = Vec::new();
    for extent in shards.iter().flatten().flat_map(|s| &s.allocated_extents) {
        let end = extent.end_id().ok_or_else(|| malformed("page out of range"))?;
        if extent.first_id < 2 {
            return Err(malformed("page out of range"));
        }
        if extent.page_count > 0 {
            used.push((extent.first_id, end));
        }
    }
    used.sort_unstable();
    let mut unused = Vec::new();
    let mut next = 2;
    for (first, end) in used {
        if first < next {
            return Err(DbError::Alloc(AllocError::DuplicateOwnership(first)));
        }
        if first > next {
            unused.push(FreeExtent {
                first_id: next,
                page_count: first - next,
                death_generation: 0,
            });
        }
        next = end;
    }
    Ok((unused, next))
}

impl V6ShardedBulkSession {
    /// Goes on with a session whose process has ended, from the records of its finished shards.
    ///
    /// `store` is its file. Each shard is verified again like after its build, so an error means that the
    /// file or a record is damaged, or that they do not belong together. All other pages are free.
    pub fn reopen(
        store: Arc<dyn PageStore>,
        config: Config,
        bulk_config: BulkConfig,
        shard_ranges: &[(u8, u8)],
        anchor_mem_budget: usize,
        bucket_acct_mem_budget: usize,
        records: &[Vec<u8>],
    ) -> Result<Self> {
        let lease = StoreLease::try_acquire(store.instance_id())?;
        let mut session = Self::with_lease(
            store,
            lease,
            config,
            bulk_config,
            shard_ranges,
            anchor_mem_budget,
            bucket_acct_mem_budget,
        )?;
        let mut shards: Vec<Option<Arc<CompletedV6Shard>>> = vec![None; shard_ranges.len()];
        for record in records {
            let (idx, density, shard) = decode_record(record)?;
            // Rows of the two kinds cannot be told apart later, but a state root needs to know.
            if density != bulk_config.anchor_density {
                return Err(malformed("another anchor density"));
            }
            let range = (shard.output.bucket_lo, shard.output.bucket_hi);
            let buckets = usize::from(range.1.saturating_sub(range.0)) + 1;
            if shard_ranges.get(idx) != Some(&range) || shard.verified_l3.len() != buckets << 4 {
                return Err(malformed("another shard layout"));
            }
            if shards[idx].replace(Arc::new(shard)).is_some() {
                return Err(malformed("two for one shard"));
            }
        }
        let (unused, next_id) = unused_pages(&shards)?;
        if session.store.len_bytes()? < next_id * PAGE_SIZE as u64 && next_id > 2 {
            return Err(malformed("the file is too short"));
        }
        let present: Vec<&CompletedV6Shard> = shards.iter().flatten().map(Arc::as_ref).collect();
        let next = AtomicU64::new(0);
        let store = session.store.as_ref();
        let verify = || -> Result<()> {
            loop {
                let idx = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some(shard) = present.get(idx) else {
                    return Ok(());
                };
                let verified = verify_v6_shard_on_disk(
                    store,
                    &shard.output,
                    &shard.verified_l3,
                    &shard.allocated_extents,
                    next_id,
                    shard.output.bucket_lo,
                    shard.output.bucket_hi,
                );
                if verified.is_err() {
                    next.store(present.len() as u64, Ordering::Relaxed);
                    return verified;
                }
            }
        };
        std::thread::scope(|scope| {
            let workers = session.worker_slots.max.min(present.len());
            let workers: Vec<_> = (0..workers).map(|_| scope.spawn(verify)).collect();
            workers.into_iter().try_for_each(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|_| Err(malformed("the verification panicked")))
            })
        })?;
        // Whatever follows was written by builds that did not end.
        session.store.truncate_len(next_id)?;
        session.shared_next_id = AtomicU64::new(next_id);
        session.shards = Mutex::new(shards);
        session.unused.get_mut().unwrap_or_else(|e| e.into_inner()).reusable = unused;
        Ok(session)
    }

    /// Makes the pages of all shards built so far durable.
    ///
    /// The system reports a failed write only once, to whoever syncs next, and that may have been for
    /// the pages of another shard. So after a failure no later call succeeds.
    pub fn sync(&self) -> Result<()> {
        let mut failed = self.sync_failed.lock().unwrap_or_else(|e| e.into_inner());
        if !*failed {
            *failed = true;
            self.store.sync_data()?;
            *failed = false;
            return Ok(());
        }
        Err(DbError::Io(IoError::Injected(
            "an earlier sync of the bulk session failed".to_string(),
        )))
    }

    fn completed(&self, shard_idx: usize) -> Option<Arc<CompletedV6Shard>> {
        let shards = self.shards.lock().unwrap_or_else(|e| e.into_inner());
        shards.get(shard_idx).cloned().flatten()
    }

    /// What [`Self::reopen`] needs of a finished shard. It counts only from the next [`Self::sync`] on.
    pub fn shard_record(&self, shard_idx: usize) -> Result<Option<Vec<u8>>> {
        self.completed(shard_idx)
            .map(|shard| {
                encode_record(shard_idx, self.worker_bulk_config.anchor_density, &shard)
            })
            .transpose()
    }

    /// Lets new builds use the pages of earlier versions of a shard, once their readers are gone.
    /// No record of these versions may be left.
    pub fn release_superseded(&self, shard_idx: usize) {
        let mut unused = self.unused.lock().unwrap_or_else(|e| e.into_inner());
        let (released, superseded) = std::mem::take(&mut unused.superseded)
            .into_iter()
            .partition(|(idx, _)| *idx == shard_idx);
        unused.superseded = superseded;
        let released: Vec<(usize, Arc<CompletedV6Shard>)> = released;
        unused.released.extend(released.into_iter().map(|(_, shard)| shard));
        unused.collect_released();
    }

    /// Reads the slots of a finished shard. A later build of the shard does not change what it reads.
    /// [`Self::finish`] fails while there is a reader.
    pub fn shard_reader(&self, shard_idx: usize) -> Option<BuiltShardReader> {
        Some(BuiltShardReader {
            store: Arc::clone(&self.store),
            _lease: Arc::clone(&self.lease),
            shard: self.completed(shard_idx)?,
            next_id_bound: self.shared_next_id.load(Ordering::Acquire),
        })
    }
}

/// One version of a finished shard, see [`V6ShardedBulkSession::shard_reader`].
#[derive(Clone)]
pub struct BuiltShardReader {
    store: Arc<dyn PageStore>,
    /// Nobody else may open the store to write to it.
    _lease: Arc<StoreLease>,
    shard: Arc<CompletedV6Shard>,
    next_id_bound: PageId,
}

impl BuiltShardReader {
    /// Rows of the shard: accounts, slots and anchors.
    pub fn entries(&self) -> u64 {
        self.shard.output.entries
    }

    /// All slots from `(account, slot)` on, in the order of the keys.
    pub fn slots_from(&self, account: AccountHash, slot: SlotHash) -> BuiltShardSlots {
        self.rows_from(DbKey::flat_storage(account, slot), |key, value| {
            if key.tag != KeyTag::FlatStorage {
                return Ok(None);
            }
            let (Some(account), Some(slot)) = (key.path.prefix_h256(), key.path.suffix_h256())
            else {
                return Err(DbError::Page(PageError::InvalidPrefixLen(key.path.len() as u8)));
            };
            let row = FlatStorageRow::decode(value)?;
            Ok(Some((AccountHash(account), SlotHash(slot), row.value)))
        })
    }

    /// All accounts of the shard, in the order of their hashes, with the storage roots that belong to its
    /// slots.
    pub fn accounts(&self) -> BuiltShardAccounts {
        let start = DbKey::flat_account(AccountHash(H256([0; 32])));
        self.rows_from(start, |key, value| {
            if key.tag != KeyTag::FlatAccount {
                return Ok(None);
            }
            let Some(account) = key.path.prefix_h256() else {
                return Err(DbError::Page(PageError::InvalidPrefixLen(key.path.len() as u8)));
            };
            let (row, _) = FlatAccountRow::decode_for_format(value, true)?;
            Ok(Some((AccountHash(account), row.account)))
        })
    }

    fn rows_from<T>(&self, start: DbKey, decode: DecodeRow<T>) -> BuiltShardRows<T> {
        let bucket = start.path.packed_bytes()[0];
        let subtrees = self.shard.output.flat_subtrees.iter();
        let roots: Vec<(PageRef, u8)> = subtrees
            .clone()
            .filter(|(b, ..)| *b >= bucket)
            .map(|&(_, root, level)| (root, level))
            .collect();
        BuiltShardRows {
            reader: self.clone(),
            decode,
            // Only the first subtree can have smaller keys.
            start: Some(start),
            pending: vec![(roots, 0)],
            rows: Vec::new().into_iter(),
            read_ahead: 1,
            failed: false,
        }
    }
}

/// `None` for rows of another kind.
type DecodeRow<T> = fn(&DbKey, &[u8]) -> Result<Option<T>>;
/// See [`BuiltShardReader::slots_from`].
pub type BuiltShardSlots = BuiltShardRows<(AccountHash, SlotHash, U256)>;
/// See [`BuiltShardReader::accounts`].
pub type BuiltShardAccounts = BuiltShardRows<(AccountHash, AccountState)>;

/// The rows of one kind in a finished shard. Ends after the first error.
pub struct BuiltShardRows<T> {
    decode: DecodeRow<T>,
    reader: BuiltShardReader,
    /// Until the first leaf is reached.
    start: Option<DbKey>,
    /// From the root down: the children of a branch page, and how many of them are done.
    pending: Vec<(Vec<(PageRef, u8)>, usize)>,
    rows: std::vec::IntoIter<T>,
    read_ahead: usize,
    failed: bool,
}

impl<T> BuiltShardRows<T> {
    fn read(&self, refs: &[PageRef]) -> Result<Vec<Arc<AlignedPage>>> {
        let ids: Vec<PageId> = refs.iter().map(|r| r.id).collect();
        let outcomes = self.reader.store.read_pages(&ids)?.outcomes;
        if outcomes.len() != ids.len() {
            return Err(DbError::Io(IoError::UnexpectedEof {
                page_id: ids.first().copied().unwrap_or_default(),
                got: outcomes.len(),
            }));
        }
        Ok(outcomes.into_iter().collect::<std::result::Result<_, _>>()?)
    }

    /// Reads the next leaves into `rows`. `false` if there are none.
    fn advance(&mut self) -> Result<bool> {
        while let Some((children, done)) = self.pending.last_mut() {
            let Some(&(page, level)) = children.get(*done) else {
                self.pending.pop();
                continue;
            };
            if level > 0 {
                *done += 1;
                let children = self.read_branch(page, level)?;
                self.pending.push(children);
                continue;
            }
            let leaves: Vec<PageRef> = children[*done..]
                .iter()
                .take_while(|(_, level)| *level == 0)
                .take(self.read_ahead)
                .map(|(page, _)| *page)
                .collect();
            *done += leaves.len();
            self.read_ahead = (self.read_ahead * 2).min(MAX_READ_AHEAD);
            self.read_leaves(&leaves)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// The children of a branch page, and how many of them end before the start.
    fn read_branch(&self, page_ref: PageRef, level: u8) -> Result<(Vec<(PageRef, u8)>, usize)> {
        let page = self.read(&[page_ref])?.remove(0);
        let view = KvPageView::decode(&page, Some(page_ref), None, Some(self.reader.next_id_bound))?;
        if !view.is_branch() || view.header.tree_level != level {
            return Err(DbError::Tree(TreeError::LevelMismatch {
                expected: level,
                actual: view.header.tree_level,
            }));
        }
        let mut children = Vec::with_capacity(view.len() + 1);
        children.push((view.header.aux_ref, level - 1));
        children.extend((0..view.len()).map(|i| (view.child_ref_at(i), level - 1)));
        // The key at `i` is the lowest one of child `i + 1`.
        let done = self.start.map_or(0, |start| {
            let (mut low, mut high) = (0, view.len());
            while low < high {
                let mid = low + (high - low) / 2;
                if view.key_at(mid) <= start {
                    low = mid + 1;
                } else {
                    high = mid;
                }
            }
            low
        });
        Ok((children, done))
    }

    fn read_leaves(&mut self, leaves: &[PageRef]) -> Result<()> {
        let mut rows = Vec::with_capacity(leaves.len() * 64);
        for (page, page_ref) in self.read(leaves)?.iter().zip(leaves) {
            let view =
                KvPageView::decode(page, Some(*page_ref), None, Some(self.reader.next_id_bound))?;
            if !view.is_data() {
                return Err(DbError::Tree(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: view.header.kind,
                })));
            }
            for i in 0..view.len() {
                let key = view.key_at(i);
                if self.start.is_none_or(|start| key >= start) {
                    rows.extend(view.with_value_at(i, |value| (self.decode)(&key, value))?);
                }
            }
        }
        self.start = None;
        self.rows = rows.into_iter();
        Ok(())
    }
}

impl<T> Iterator for BuiltShardRows<T> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(row) = self.rows.next() {
                return Some(Ok(row));
            }
            if self.failed {
                return None;
            }
            match self.advance() {
                Ok(true) => {}
                Ok(false) => return None,
                Err(err) => {
                    self.failed = true;
                    return Some(Err(err));
                }
            }
        }
    }
}
