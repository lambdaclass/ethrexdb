#![deny(unsafe_code)]

//! `ethrexdb` v0.1 — Ethereum-native 4 KiB CoW + Linux `io_uring` `O_DIRECT` live-state database.

pub mod alloc;
pub mod cache;
pub mod codec;
pub mod db;
pub mod diff;
pub mod io;
pub mod key;
pub mod page;
pub mod ring;
pub mod tree;

pub use alloc::{AllocError, AuditReport};
pub use cache::{CacheStats, S3FifoPageCache};
pub use codec::{AccountState, CodecError, NodeKind, NodeValue};
pub use db::{At, Batch, Config, Database, DbError, Durable, ReadSnapshot, Result, Visible};
pub use diff::{DiffError, NodeKey, PathUpdate, StateDiff, TranslatedEthrexKey, translate_ethrex_key};
pub use io::fault::{FaultInjectingMemoryStore, InjectedFault};
pub use io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
pub use io::uring::{DEFAULT_URING_QUEUE_DEPTH, IoUringDirectStore};
pub use io::{IoError, IoStatsSnapshot, PageStore, ReadBatch, WritePage};
pub use key::{
    AccountHash, DbKey, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, KeyError, KeyTag, NibblePath,
    SlotHash, U256, hash_address, hash_slot, keccak256,
};
pub use page::{AlignedPage, FreeExtent, PAGE_SIZE, PageError, PageId, PageKind, PageRef, RootPage};
pub use ring::{BlockId, RingError};
pub use tree::{MutationMetrics, TraversalStats, TreeError, TreeStats};
