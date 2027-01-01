//! A database can be closed inside an async task, however much that task has done before.
use ethrexdb::{BlockId, Config, Database, H256, PosixFileStore};
use std::{
    sync::{Arc, mpsc},
    time::Duration,
};

/// A task may only do so many operations on Tokio's channels before it has to yield. A close waits
/// for a thread through such a channel, and used to spin forever if nothing was left for it.
#[test]
fn a_database_is_closed_in_a_task_without_budget() {
    let (done, wait) = mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        runtime.unwrap().block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let genesis = BlockId {
                number: 0,
                hash: H256([1; 32]),
                state_root: H256([2; 32]),
            };
            while tokio::task::coop::has_budget_remaining() {
                tokio::task::coop::consume_budget().await;
            }
            // Often enough that the thread does not always end before the wait begins.
            for index in 0..200 {
                let path = dir.path().join(index.to_string());
                let store = Arc::new(PosixFileStore::create_new(&path).unwrap());
                drop(Database::create(store, Config::default(), genesis, None).unwrap());
                std::fs::remove_file(path).unwrap();
            }
        });
        done.send(()).unwrap();
    });
    wait.recv_timeout(Duration::from_secs(60))
        .expect("closing does not hang");
}
