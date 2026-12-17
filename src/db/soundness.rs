//! Test-only controls scoped to a single commit or actor session.
use super::*;
use std::sync::mpsc::{self, SyncSender};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StorageLimit {
    Whole,
    DepthTwo,
}

impl Database {
    /// Keep each contract on the whole-storage path for differential testing.
    #[doc(hidden)]
    pub fn soundness_commit_whole(&self, update: FlatBlockUpdate) -> Result<V2CommitReceipt> {
        let mut index = PreIndexedBlockUpdate::build(&update);
        index.storage_limit = Some(StorageLimit::Whole);
        self.commit_flat_v2_inner(update, None, Some(index))
    }

    /// Require some D=2 work and prevent subdivision into D=3 tasks.
    #[doc(hidden)]
    pub fn soundness_commit_d2(&self, update: FlatBlockUpdate) -> Result<V2CommitReceipt> {
        let mut index = PreIndexedBlockUpdate::build(&update);
        index.storage_limit = Some(StorageLimit::DepthTwo);
        self.commit_flat_v2_inner(update, None, Some(index))
    }
}

struct ObserveStorage {
    session_id: u64,
    reply: SyncSender<StorageObserver>,
}

struct StorageObserver {
    results: Arc<Mutex<SpeculativeWorkerResults>>,
    done_lock: Arc<Mutex<()>>,
    completed: Arc<Condvar>,
}

impl ActorMessage for ObserveStorage {
    type Result = ();
}

impl ActorHandler<ObserveStorage> for V2SessionActor {
    fn handle(&mut self, msg: ObserveStorage, _: PendingReply<'_, ()>, _: &ActorContext<Self>) {
        // FIFO dispatch places this observation after the submitted ingress.
        // The caller waits outside the actor so the shard can keep draining.
        if let Some(sess) = self.active_for(msg.session_id) {
            let _ = msg.reply.send(StorageObserver {
                results: Arc::clone(&sess.worker_results),
                done_lock: Arc::clone(&sess.done_lock),
                completed: Arc::clone(&sess.spec_cvar),
            });
        }
    }
}

impl V2BlockCommitSession<'_> {
    /// Wait for publication of the first speculative result for this owner.
    /// Intended for a single submission per owner. A timeout fails the test.
    #[doc(hidden)]
    pub fn soundness_wait_for_storage(&self, owner: AccountHash) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let (reply, rx) = mpsc::sync_channel(1);
        assert!(
            self.shards[v2_account_shard(owner)]
                .send(ObserveStorage {
                    session_id: self.session_id,
                    reply
                })
                .is_ok()
        );
        let observer = rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("speculative session did not acknowledge ingress");
        let mut done = observer.done_lock.lock().unwrap();
        loop {
            if observer.results.lock().unwrap().results.contains_key(&owner) {
                return;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let (guard, timeout) = observer.completed.wait_timeout(done, rem).unwrap();
            done = guard;
            if timeout.timed_out() {
                break;
            }
        }
        assert!(
            observer.results.lock().unwrap().results.contains_key(&owner),
            "missing speculative storage for {owner:?}"
        );
    }
}
