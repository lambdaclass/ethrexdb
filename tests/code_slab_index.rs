#![forbid(unsafe_code)]

//! `.cidx` persistence, recovery past its watermark, the state a slab is left in when an append,
//! load or sync fails, and what `EthrexStateStore` does with that state.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use ethrexdb::io::IoError;
use ethrexdb::{
    AccountHash, AccountState, BlockId, CodeSlab, Config, Database, DbError, EMPTY_TRIE_HASH,
    EthrexStateStore, FlatBlockUpdate, H256, PosixFileStore, U256, keccak256,
};
use tempfile::tempdir;

fn code(i: u32) -> (H256, Vec<u8>) {
    let mut bytes = vec![0x60u8; 300 + i as usize];
    bytes[..4].copy_from_slice(&i.to_le_bytes());
    (keccak256(&bytes), bytes)
}

fn saves(slab: &CodeSlab) -> u64 {
    slab.index_saves()
}

/// A record as the data file format defines it: hash, length, CRC32C of all the rest, bytecode.
fn encoded(bytes: &[u8]) -> Vec<u8> {
    let mut record = keccak256(bytes).0.to_vec();
    record.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    let crc = crc32c::crc32c_append(crc32c::crc32c(&record), bytes);
    record.extend_from_slice(&crc.to_le_bytes());
    record.extend_from_slice(bytes);
    record
}

fn shorten(path: &Path, bytes: u64) {
    let file = OpenOptions::new().write(true).open(path).unwrap();
    let len = file.metadata().unwrap().len();
    file.set_len(len - bytes).unwrap();
}

fn error_of<T>(result: Result<T, DbError>) -> String {
    result.map(|_| ()).unwrap_err().to_string()
}

#[test]
fn clean_sync_keeps_index_and_appends_mark_it_dirty() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let idx = CodeSlab::index_path_for(&path);
    let codes: Vec<(H256, Vec<u8>)> = (0..12).map(code).collect();

    {
        let slab = CodeSlab::open_or_create(&path, 64 * 1024).unwrap();
        assert_eq!(saves(&slab), 1, "creation writes the first index");

        // Nothing appended since creation.
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), 1);

        assert!(slab.put(codes[0].0, &codes[0].1).unwrap());
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), 2);
        let persisted = std::fs::read(&idx).unwrap();

        slab.sync_and_save_index().unwrap();
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), 2);
        assert_eq!(std::fs::read(&idx).unwrap(), persisted);

        // Deduplicated writes append nothing.
        assert!(!slab.put(codes[0].0, &codes[0].1).unwrap());
        let dup = [(codes[0].0, codes[0].1.as_slice())];
        assert_eq!(slab.put_batch(&dup).unwrap(), 0);
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), 2);

        let batch: Vec<(H256, &[u8])> = codes[1..8]
            .iter()
            .map(|(h, b)| (*h, b.as_slice()))
            .collect();
        assert_eq!(slab.put_batch(&batch).unwrap(), 7);
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), 3);
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), 3);

        // A missing index is rewritten even when clean.
        std::fs::remove_file(&idx).unwrap();
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), 4);
        assert!(idx.exists());

        // Appended but never synced: the reopen below must still find it.
        assert!(slab.put(codes[8].0, &codes[8].1).unwrap());
    }

    let slab = CodeSlab::open_or_create(&path, 64 * 1024).unwrap();
    let stats = slab.stats();
    // The unsynced append made the data file longer than the index records.
    assert!(stats.recovered_from_scan);
    assert_eq!(stats.num_codes, 9);
    assert_eq!(saves(&slab), 1, "recovery rewrites the index once");
    for (h, bytes) in &codes[..9] {
        assert_eq!(slab.get(*h).unwrap().unwrap().as_ref(), bytes.as_slice());
    }
    slab.sync_and_save_index().unwrap();
    assert_eq!(saves(&slab), 1, "a recovered slab opens clean");
    drop(slab);

    let slab = CodeSlab::open_or_create(&path, 64 * 1024).unwrap();
    assert!(!slab.stats().recovered_from_scan);
    assert_eq!(saves(&slab), 0, "a matching index loads without rewriting");
    assert_eq!(slab.stats().num_codes, 9);
}

#[test]
fn torn_tail_recovery_opens_clean() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let (h, bytes) = code(1);
    {
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        slab.put(h, &bytes).unwrap();
        slab.sync_and_save_index().unwrap();
    }
    let mut f = OpenOptions::new().append(true).open(&path).unwrap();
    f.write_all(&[0xAB; 23]).unwrap();
    f.sync_all().unwrap();
    drop(f);

    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    assert_eq!(slab.stats().truncated_tail_bytes, 23);
    assert_eq!(saves(&slab), 1);
    slab.sync_and_save_index().unwrap();
    assert_eq!(saves(&slab), 1);
    assert_eq!(slab.get(h).unwrap().unwrap().as_ref(), bytes.as_slice());
}

#[test]
fn bulk_load_saves_once_and_a_failed_load_stays_dirty() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let good: Vec<(H256, Vec<u8>)> = (0..5).map(code).collect();
    slab.bulk_load(good.iter().map(|(h, b)| Ok::<_, DbError>((*h, b.clone()))))
        .unwrap();
    assert_eq!(saves(&slab), 2);
    slab.sync_and_save_index().unwrap();
    assert_eq!(saves(&slab), 2);

    // The third item carries a wrong hash, after two records were already staged.
    let (h5, b5) = code(5);
    let (h6, b6) = code(6);
    let (_, b7) = code(7);
    let items = vec![(h5, b5), (h6, b6), (H256([7; 32]), b7)];
    assert!(
        slab.bulk_load(items.into_iter().map(Ok::<_, DbError>))
            .is_err()
    );
    slab.sync_and_save_index().unwrap();
    assert_eq!(
        saves(&slab),
        3,
        "a failed bulk load must not leave the slab clean"
    );

    // The failed load is rolled back whole: the next append lands where its records were.
    assert!(!slab.contains(h5) && !slab.contains(h6));
    let (h8, b8) = code(8);
    assert!(slab.put(h8, &b8).unwrap());
    slab.sync_and_save_index().unwrap();
    assert_eq!(slab.scrub_all().unwrap().records_verified, 6);
    drop(slab);

    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let stats = slab.stats();
    assert!(!stats.recovered_from_scan);
    assert_eq!(stats.num_codes, 6);
    for (h, bytes) in good.iter().chain([(h8, b8)].iter()) {
        assert_eq!(slab.get(*h).unwrap().unwrap().as_ref(), bytes.as_slice());
    }
    assert!(slab.get(h5).unwrap().is_none());
    assert_eq!(slab.scrub_all().unwrap().records_verified, 6);
}

#[test]
fn sync_trims_bytes_left_past_the_last_record() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let codes: Vec<(H256, Vec<u8>)> = (0..2).map(code).collect();
    {
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(slab.put(codes[0].0, &codes[0].1).unwrap());
        // What an append that failed part way through its record leaves behind.
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&[0xCD; 57]).unwrap();
        drop(f);

        slab.sync_and_save_index().unwrap();
        assert_eq!(slab.scrub_all().unwrap().records_verified, 1);
        assert!(slab.put(codes[1].0, &codes[1].1).unwrap());
        slab.sync_and_save_index().unwrap();
        assert_eq!(slab.scrub_all().unwrap().records_verified, 2);
    }

    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let stats = slab.stats();
    assert!(!stats.recovered_from_scan);
    assert_eq!(stats.truncated_tail_bytes, 0);
    assert_eq!(stats.num_codes, 2);
    for (h, bytes) in &codes {
        assert_eq!(slab.get(*h).unwrap().unwrap().as_ref(), bytes.as_slice());
    }
    slab.scrub_all().unwrap();
}

#[test]
fn sync_refuses_a_data_file_shorter_than_its_records() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let (h, bytes) = code(1);
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    assert!(slab.put(h, &bytes).unwrap());
    let full_len = std::fs::metadata(&path).unwrap().len();
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(full_len - 10)
        .unwrap();

    // Extending the file would put zeros under an indexed record.
    assert!(slab.sync_and_save_index().is_err());
    assert_eq!(std::fs::metadata(&path).unwrap().len(), full_len - 10);
}

#[test]
fn a_bulk_load_that_panics_publishes_nothing() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let len_before = std::fs::metadata(&path).unwrap().len();
    // Together the two records overflow the loader's 1 MiB write buffer: the first reaches the
    // file before the panic and the second is flushed when the buffer drops during the unwind.
    let written: Vec<(H256, Vec<u8>)> = (0..2u32)
        .map(|i| {
            let mut bytes = vec![0x60u8; 700 * 1024];
            bytes[..4].copy_from_slice(&i.to_le_bytes());
            (keccak256(&bytes), bytes)
        })
        .collect();
    let items = written
        .clone()
        .into_iter()
        .map(Ok::<_, DbError>)
        .chain(std::iter::from_fn(|| panic!("code source failed")));
    let load = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| slab.bulk_load(items)));
    assert!(load.is_err());
    for (h, _) in &written {
        assert!(!slab.contains(*h));
    }

    // The file is back to its length before the load, so the slab checks out as it is.
    assert_eq!(std::fs::metadata(&path).unwrap().len(), len_before);
    assert_eq!(slab.scrub_all().unwrap().records_verified, 0);
    drop(slab);

    // The index saved at creation still matches the file, so nothing is scanned back in.
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let stats = slab.stats();
    assert!(!stats.recovered_from_scan);
    assert_eq!(stats.truncated_tail_bytes, 0);
    assert_eq!(stats.num_codes, 0);
    for (h, _) in &written {
        assert!(slab.get(*h).unwrap().is_none());
    }
    assert_eq!(slab.scrub_all().unwrap().records_verified, 0);

    // A load cuts whatever a failed append left past the records it writes.
    OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(&[0xCD; 4096])
        .unwrap();
    let (h2, b2) = code(2);
    slab.bulk_load([Ok::<_, DbError>((h2, b2.clone()))])
        .unwrap();
    assert_eq!(slab.scrub_all().unwrap().records_verified, 1);
    assert_eq!(slab.get(h2).unwrap().unwrap().as_ref(), b2.as_slice());
}

type NamedLoad = (&'static str, Box<dyn Fn(&CodeSlab)>);

/// Loads that stop part way, by error and by panic, after writing past the loader's buffer.
fn failed_loads() -> Vec<NamedLoad> {
    fn big(i: u32) -> (H256, Vec<u8>) {
        let mut bytes = vec![0x5Bu8; 700 * 1024];
        bytes[..4].copy_from_slice(&i.to_le_bytes());
        (keccak256(&bytes), bytes)
    }
    vec![
        (
            "error",
            Box::new(|slab: &CodeSlab| {
                let items = (0..3)
                    .map(|i| Ok(big(i)))
                    .chain([Err(DbError::StateUnavailable)]);
                assert!(matches!(
                    slab.bulk_load(items),
                    Err(DbError::StateUnavailable)
                ));
            }),
        ),
        (
            "panic",
            Box::new(|slab: &CodeSlab| {
                let items = (0..3)
                    .map(|i| Ok::<_, DbError>(big(i)))
                    .chain(std::iter::from_fn(|| panic!("code source failed")));
                let load = std::panic::AssertUnwindSafe(|| slab.bulk_load(items));
                assert!(std::panic::catch_unwind(load).is_err());
            }),
        ),
    ]
}

#[test]
fn a_slab_keeps_working_after_a_failed_bulk_load() {
    for (kind, fail_load) in failed_loads() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        let (h1, b1) = code(1);
        slab.put(h1, &b1).unwrap();
        slab.sync_and_save_index().unwrap();
        let before = slab.stats();
        fail_load(&slab);
        assert_eq!(slab.stats(), before, "{kind}: the load leaves no trace");

        // The same instance accepts an append much shorter than what was cut off.
        let (h2, b2) = code(2);
        assert!(slab.put(h2, &b2).unwrap(), "{kind}");
        let unsynced = std::fs::read(&path).unwrap();
        slab.sync_and_save_index().unwrap();
        assert_eq!(slab.scrub_all().unwrap().records_verified, 2, "{kind}");
        fail_load(&slab);
        let (h3, b3) = code(3);
        slab.bulk_load([Ok::<_, DbError>((h3, b3))]).unwrap();
        assert_eq!(slab.scrub_all().unwrap().records_verified, 3, "{kind}");
        drop(slab);
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(!slab.stats().recovered_from_scan, "{kind}");
        assert_eq!(slab.stats().num_codes, 3, "{kind}");
        drop(slab);

        // Reopening right after the short append, before any index save, scans the file.
        std::fs::write(&path, &unsynced).unwrap();
        std::fs::remove_file(CodeSlab::index_path_for(&path)).unwrap();
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        let stats = slab.stats();
        assert!(stats.recovered_from_scan, "{kind}");
        assert_eq!((stats.num_codes, stats.truncated_tail_bytes), (2, 0));
        assert_eq!(slab.scrub_all().unwrap().records_verified, 2, "{kind}");
    }
}

#[test]
fn readers_are_served_while_a_bulk_load_runs() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let slab = Arc::new(CodeSlab::open_or_create(&path, 0).unwrap());
    let old: Vec<(H256, Vec<u8>)> = (0..32).map(code).collect();
    slab.bulk_load(old.iter().cloned().map(Ok::<_, DbError>))
        .unwrap();
    let new: Vec<(H256, Vec<u8>)> = (100..132).map(code).collect();

    // Everything below runs off this thread, so a deadlock fails the test instead of hanging it.
    let (done, finished) = mpsc::channel();
    let runner = {
        let (slab, old, new) = (slab.clone(), old.clone(), new.clone());
        std::thread::spawn(move || {
            let source = new.iter().enumerate().map(|(i, (h, bytes))| {
                // The source reads the slab it is loading into.
                let (old_hash, old_bytes) = &old[i];
                assert_eq!(slab.get(*old_hash)?.unwrap().as_ref(), old_bytes.as_slice());
                assert_eq!(slab.get_len(*old_hash), Some(old_bytes.len() as u32));
                let batch: Vec<H256> = old.iter().map(|(h, _)| *h).collect();
                assert!(slab.get_batch(&batch).iter().all(|r| r.is_ok()));
                // Nothing of the load is visible yet, not even what is already written.
                assert!(new.iter().all(|(h, _)| !slab.contains(*h)));

                // Another reader gets through while this load is in progress.
                std::thread::scope(|s| {
                    s.spawn(|| {
                        for (h, bytes) in &old {
                            let got = slab.get(*h).unwrap().unwrap();
                            assert_eq!(got.as_ref(), bytes.as_slice());
                        }
                        assert!(new.iter().all(|(h, _)| slab.get(*h).unwrap().is_none()));
                        // Bytecode already stored is answered without the writer lock.
                        assert!(!slab.put(*old_hash, old_bytes).unwrap());
                    });
                });
                Ok::<_, DbError>((*h, bytes.clone()))
            });
            slab.bulk_load(source).unwrap();
            done.send(()).unwrap();
        })
    };
    match finished.recv_timeout(Duration::from_secs(60)) {
        Ok(()) => runner.join().unwrap(),
        Err(mpsc::RecvTimeoutError::Disconnected) => runner.join().unwrap(),
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("bulk load blocked its readers"),
    }
    for (h, bytes) in old.iter().chain(&new) {
        assert_eq!(slab.get(*h).unwrap().unwrap().as_ref(), bytes.as_slice());
    }
    let stats = slab.stats();
    assert_eq!((stats.puts, stats.dedup_skips), (64, 32));
    slab.scrub_all().unwrap();
}

#[test]
fn a_clean_sync_rebuilds_a_damaged_index() {
    type Damage = (&'static str, Box<dyn Fn()>);
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let idx = CodeSlab::index_path_for(&path);
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let (h1, b1) = code(1);
    slab.put(h1, &b1).unwrap();
    slab.sync_and_save_index().unwrap();
    let older = std::fs::read(&idx).unwrap();
    let (h2, b2) = code(2);
    slab.put(h2, &b2).unwrap();
    slab.sync_and_save_index().unwrap();
    let good = std::fs::read(&idx).unwrap();
    let flipped = |at: usize| {
        let mut bytes = good.clone();
        bytes[at] ^= 1;
        bytes
    };

    let write = |bytes: Vec<u8>| -> Box<dyn Fn()> {
        let idx = idx.clone();
        Box::new(move || std::fs::write(&idx, &bytes).unwrap())
    };
    let damage: Vec<Damage> = vec![
        ("empty file", write(vec![])),
        ("cut inside the header", write(good[..20].to_vec())),
        ("cut by one byte", write(good[..good.len() - 1].to_vec())),
        ("one byte longer", write([&good[..], &[0]].concat())),
        ("magic", write(flipped(0))),
        ("version", write(flipped(8))),
        ("data length", write(flipped(16))),
        ("entry count", write(flipped(24))),
        // Intact, but saved before the last append.
        ("older index", write(older)),
    ];
    let entries = |bytes: &[u8]| {
        // Entry order follows the hash maps, so compare the entries as a set.
        let mut e: Vec<Vec<u8>> = bytes[32..bytes.len() - 4]
            .chunks(44)
            .map(<[u8]>::to_vec)
            .collect();
        e.sort();
        (bytes[..32].to_vec(), e)
    };
    for (what, apply) in damage {
        std::fs::remove_file(&idx).unwrap();
        apply();
        let saves_before = saves(&slab);
        slab.sync_and_save_index()
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(saves(&slab), saves_before + 1, "{what}");
        assert_eq!(
            entries(&std::fs::read(&idx).unwrap()),
            entries(&good),
            "{what}"
        );
        slab.sync_and_save_index().unwrap();
        assert_eq!(saves(&slab), saves_before + 1, "{what}: rebuilt once");
    }

    // A slab never puts a directory there, so one is left alone, empty or not, and the sync
    // fails without leaving a temporary file. The data file is not in doubt: the sync works again
    // once the directory is gone.
    let refused = |result: Result<(), DbError>| match result {
        Err(DbError::Io(IoError::Os(e))) => {
            assert_eq!(e.kind(), std::io::ErrorKind::IsADirectory)
        }
        other => panic!("a directory at the index path was accepted: {other:?}"),
    };
    let mut tmp = idx.clone().into_os_string();
    tmp.push(".tmp");
    for keep in [false, true] {
        std::fs::remove_file(&idx).unwrap();
        std::fs::create_dir(&idx).unwrap();
        if keep {
            std::fs::write(idx.join("keep"), b"x").unwrap();
        }
        refused(slab.sync_and_save_index());
        refused(
            slab.bulk_load([Ok::<_, DbError>((h1, b1.clone()))])
                .map(|_| ()),
        );
        assert_eq!(idx.join("keep").exists(), keep);
        assert!(idx.is_dir() && !std::path::Path::new(&tmp).exists());
        std::fs::remove_dir_all(&idx).unwrap();
        slab.sync_and_save_index().unwrap();
    }
    drop(slab);
    // Opening refuses it too.
    let saved = std::fs::read(&idx).unwrap();
    std::fs::remove_file(&idx).unwrap();
    std::fs::create_dir(&idx).unwrap();
    refused(CodeSlab::open_or_create(&path, 0).map(|_| ()));
    refused(CodeSlab::open_read_only(&path, 0).map(|_| ()));
    std::fs::remove_dir(&idx).unwrap();
    std::fs::write(&idx, saved).unwrap();
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    assert!(!slab.stats().recovered_from_scan);
    assert_eq!(slab.stats().num_codes, 2);
}

#[test]
fn a_shortened_data_file_stops_every_later_write() {
    type Write = (&'static str, fn(&CodeSlab) -> Result<(), DbError>);
    let checks: [Write; 5] = [
        ("scrub", |slab| slab.scrub_all().map(|_| ())),
        ("sync", |slab| slab.sync_and_save_index()),
        ("put", |slab| {
            let (h, bytes) = code(8);
            slab.put(h, &bytes).map(|_| ())
        }),
        ("put_batch", |slab| {
            let (h, bytes) = code(9);
            slab.put_batch(&[(h, bytes.as_slice())]).map(|_| ())
        }),
        ("bulk_load", |slab| {
            slab.bulk_load([Ok::<_, DbError>(code(10))]).map(|_| ())
        }),
    ];
    let writes = &checks[1..];
    // Whichever call notices first, on a clean slab, the writes after it are refused.
    for (first, notice) in checks {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        let (h, bytes) = code(1);
        slab.put(h, &bytes).unwrap();
        slab.sync_and_save_index().unwrap();
        let full = std::fs::read(&path).unwrap();
        let index = std::fs::read(slab.index_path()).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(full.len() as u64 - 10)
            .unwrap();
        assert!(
            matches!(notice(&slab), Err(DbError::Io(_))),
            "{first} reports the short file"
        );
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            full.len() as u64 - 10,
            "{first} must not extend the file"
        );
        // Nor may any call after it.
        for (next, write) in writes {
            assert!(
                matches!(write(&slab), Err(DbError::WriterTainted)),
                "{next} after {first}"
            );
        }
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            full.len() as u64 - 10
        );

        // Restoring the file does not restore trust in it for this instance.
        std::fs::write(&path, &full).unwrap();
        for (next, write) in writes {
            assert!(
                matches!(write(&slab), Err(DbError::WriterTainted)),
                "{next} after {first}"
            );
        }
        assert_eq!(std::fs::read(&path).unwrap(), full);
        assert_eq!(std::fs::read(slab.index_path()).unwrap(), index);
        drop(slab);

        // Nor for the next one, until someone vouches for the file.
        for opened in [
            CodeSlab::open_or_create(&path, 0),
            CodeSlab::open_read_only(&path, 0),
        ] {
            assert!(matches!(opened, Err(DbError::WriterTainted)), "{first}");
        }
        CodeSlab::acknowledge_writeback_recovery(&path).unwrap();
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        for (_, write) in writes {
            write(&slab).unwrap();
        }
        assert_eq!(slab.scrub_all().unwrap().records_verified, 4);
    }
}

#[test]
fn a_repeated_record_passes_recovery_and_scrub() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let idx = CodeSlab::index_path_for(&path);
    let codes: Vec<(H256, Vec<u8>)> = (0..3).map(code).collect();
    {
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        for (h, bytes) in &codes[..2] {
            slab.put(*h, bytes).unwrap();
        }
    }
    // Append a byte-identical copy of the first record.
    let mut file = std::fs::read(&path).unwrap();
    let first = file[64..64 + 40 + codes[0].1.len()].to_vec();
    let copy_at = file.len();
    file.extend_from_slice(&first);
    std::fs::write(&path, &file).unwrap();
    std::fs::remove_file(&idx).unwrap();

    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let stats = slab.stats();
    assert!(stats.recovered_from_scan);
    assert_eq!((stats.num_codes, stats.truncated_tail_bytes), (2, 0));
    let report = slab.scrub_all().unwrap();
    assert_eq!(report.records_verified, 2);
    assert_eq!(report.bytes_verified, file.len() as u64);

    // Appending after the copy and reloading through the index changes nothing.
    slab.put(codes[2].0, &codes[2].1).unwrap();
    slab.sync_and_save_index().unwrap();
    drop(slab);
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    assert!(!slab.stats().recovered_from_scan);
    assert_eq!(slab.scrub_all().unwrap().records_verified, 3);
    for (h, bytes) in &codes {
        assert_eq!(slab.get(*h).unwrap().unwrap().as_ref(), bytes.as_slice());
    }
    drop(slab);

    // The copy is still checked.
    let mut damaged = std::fs::read(&path).unwrap();
    damaged[copy_at + 50] ^= 1;
    std::fs::write(&path, &damaged).unwrap();
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    assert!(slab.scrub_all().is_err());
}

#[test]
fn a_read_only_scrub_of_a_short_file_records_nothing() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let (h, bytes) = code(1);
    {
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        slab.put(h, &bytes).unwrap();
        slab.sync_and_save_index().unwrap();
    }
    let full = std::fs::read(&path).unwrap();
    let slab = CodeSlab::open_read_only(&path, 0).unwrap();
    std::fs::write(&path, &full[..full.len() - 1]).unwrap();
    assert!(slab.scrub_all().is_err());
    drop(slab);
    // A read-only slab writes nothing, not even the record of a failure.
    assert!(!CodeSlab::taint_path_for(&path).exists());
    std::fs::write(&path, &full).unwrap();
    assert!(CodeSlab::open_or_create(&path, 0).unwrap().contains(h));
}

/// Bytecodes of the same lengths for every `fill`, with different contents.
fn same_shape(fill: u8) -> Vec<(H256, Vec<u8>)> {
    (0..6u8)
        .map(|i| {
            let mut bytes = vec![fill; 100 + i as usize];
            bytes[0] = i;
            (keccak256(&bytes), bytes)
        })
        .collect()
}

#[test]
fn a_clean_sync_replaces_the_index_of_another_slab() {
    type Swap = (&'static str, fn(&std::path::Path, &std::path::Path));
    let swaps: [Swap; 3] = [
        ("renamed into place", |foreign, idx| {
            std::fs::rename(foreign, idx).unwrap();
        }),
        // Carries this slab's own checksum over other entries, so only the inode tells.
        (
            "renamed into place under the same checksum",
            |foreign, idx| {
                let mut bytes = std::fs::read(foreign).unwrap();
                let own = std::fs::read(idx).unwrap();
                let trailer = bytes.len() - 4;
                bytes[trailer..].copy_from_slice(&own[trailer..]);
                std::fs::write(foreign, bytes).unwrap();
                std::fs::rename(foreign, idx).unwrap();
            },
        ),
        // Keeps the inode, so only the checksum tells the two files apart.
        ("written in place", |foreign, idx| {
            std::fs::write(idx, std::fs::read(foreign).unwrap()).unwrap();
        }),
    ];
    let entries = |idx: &std::path::Path| {
        let bytes = std::fs::read(idx).unwrap();
        let mut entries: Vec<Vec<u8>> = bytes[32..bytes.len() - 4]
            .chunks(44)
            .map(<[u8]>::to_vec)
            .collect();
        entries.sort();
        (bytes[..32].to_vec(), entries)
    };
    for (how, swap) in swaps {
        for reopened in [false, true] {
            let context = format!("{how}, reopened={reopened}");
            let dir = tempdir().unwrap();
            let build = |name: &str, fill: u8| {
                let path = dir.path().join(name);
                let slab = CodeSlab::open_or_create(&path, 0).unwrap();
                for (h, bytes) in same_shape(fill) {
                    slab.put(h, &bytes).unwrap();
                }
                slab.sync_and_save_index().unwrap();
                (path, slab)
            };
            let (path, mut slab) = build("ethrexdb.code", 0x60);
            let (other_path, other) = build("other.code", 0x5B);
            drop(other);
            if reopened {
                // The identity then comes from the index that was loaded, not from a save.
                drop(slab);
                slab = CodeSlab::open_or_create(&path, 0).unwrap();
                assert!(!slab.stats().recovered_from_scan);
            }
            let idx = CodeSlab::index_path_for(&path);
            let foreign = CodeSlab::index_path_for(&other_path);
            let own = entries(&idx);
            assert_eq!(entries(&foreign).0, own.0, "same length and record count");
            assert_ne!(entries(&foreign).1, own.1);

            slab.sync_and_save_index().unwrap();
            let saves_before = saves(&slab);
            swap(&foreign, &idx);
            assert_ne!(entries(&idx), own, "{context}");
            slab.sync_and_save_index().unwrap();
            assert_eq!(saves(&slab), saves_before + 1, "{context}");
            assert_eq!(entries(&idx), own, "{context}");
            slab.sync_and_save_index().unwrap();
            assert_eq!(saves(&slab), saves_before + 1, "{context}: rewritten once");
            drop(slab);

            let slab = CodeSlab::open_or_create(&path, 0).unwrap();
            assert!(!slab.stats().recovered_from_scan, "{context}");
            for (h, bytes) in same_shape(0x60) {
                assert_eq!(slab.get(h).unwrap().unwrap().as_ref(), bytes.as_slice());
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn a_clean_sync_replaces_a_symlink_to_its_own_index() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let idx = CodeSlab::index_path_for(&path);
    let moved = dir.path().join("elsewhere.cidx");
    std::fs::rename(&idx, &moved).unwrap();
    std::os::unix::fs::symlink(&moved, &idx).unwrap();
    slab.sync_and_save_index().unwrap();
    assert_eq!(saves(&slab), 2);
    assert!(std::fs::symlink_metadata(&idx).unwrap().is_file());
}

/// Readers race loads that fill all 16 index shards. Each reader watches one record in the first
/// shard and one in the last: once it finds either, the other must be there.
#[test]
fn a_bulk_load_becomes_visible_in_all_shards_at_once() {
    const LOADS: usize = 6;
    // Enough records per shard that indexing them takes far longer than two lookups.
    const RECORDS: u32 = 6_000;
    let dir = tempdir().unwrap();
    let slab = CodeSlab::open_or_create(&dir.path().join("ethrexdb.code"), 0).unwrap();
    let loads: Vec<Vec<(H256, [u8; 8])>> = (0..LOADS as u32)
        .map(|load| {
            (0..RECORDS)
                .map(|i| u64::from(load * RECORDS + i).to_le_bytes())
                .map(|bytes| (keccak256(&bytes), bytes))
                .collect()
        })
        .collect();
    let in_shard = |load: &[(H256, [u8; 8])], shard: u8| {
        let mut hashes = load.iter().map(|(h, _)| *h);
        hashes.find(|h| h.0[0] & 0xf == shard).unwrap()
    };
    let ends: Vec<[H256; 2]> = loads
        .iter()
        .map(|load| [in_shard(load, 0), in_shard(load, 15)])
        .collect();
    let waiting = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    std::thread::scope(|s| {
        // Shards could be filled in either direction, so watch from both ends.
        let readers = [false, true].map(|reversed| {
            let (slab, ends, waiting, stopped) = (&slab, &ends, &waiting, &stopped);
            s.spawn(move || {
                for (load, &[first, last]) in ends.iter().enumerate() {
                    let (watched, other) = if reversed {
                        (last, first)
                    } else {
                        (first, last)
                    };
                    assert!(!slab.contains(watched), "load {load} has not started");
                    waiting.fetch_add(1, Ordering::Release);
                    let started = Instant::now();
                    while !slab.contains(watched) {
                        if stopped.load(Ordering::Relaxed) {
                            return;
                        }
                        assert!(
                            started.elapsed() < Duration::from_secs(60),
                            "load {load} never appeared"
                        );
                    }
                    assert!(slab.contains(other), "load {load} is visible in part");
                }
            })
        });
        for (i, load) in loads.iter().enumerate() {
            // Both readers are already looking for this load when it starts.
            while waiting.load(Ordering::Acquire) < 2 * (i + 1) {
                if readers.iter().any(|reader| reader.is_finished()) {
                    // It failed. Let the other one go too, and leaving the scope reports it.
                    stopped.store(true, Ordering::Relaxed);
                    return;
                }
                std::thread::yield_now();
            }
            slab.bulk_load(load.iter().map(|(h, b)| Ok::<_, DbError>((*h, b))))
                .unwrap();
        }
    });
    assert_eq!(slab.stats().num_codes, LOADS as u64 * u64::from(RECORDS));
}

/// Opens `tail` after one synced record, with the `.cidx` that covers that record and without it.
/// With it the tail is cut off, and none of `absent` is found. Without it the file is refused
/// with `refusal` and left as it was.
fn assert_tail_is_cut_only_past_a_watermark(
    context: &str,
    tail: &[u8],
    absent: &[H256],
    refusal: &str,
) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let idx = CodeSlab::index_path_for(&path);
    let (h, bytes) = code(1);
    {
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        slab.put(h, &bytes).unwrap();
        slab.sync_and_save_index().unwrap();
    }
    let synced = std::fs::read(&path).unwrap();
    let index = std::fs::read(&idx).unwrap();
    let crashed = [synced.as_slice(), tail].concat();
    std::fs::write(&path, &crashed).unwrap();

    std::fs::remove_file(&idx).unwrap();
    for opened in [
        CodeSlab::open_or_create(&path, 0),
        CodeSlab::open_read_only(&path, 0),
    ] {
        let error = error_of(opened);
        assert!(error.contains(refusal), "{context}: {error}");
    }
    assert!(std::fs::read(&path).unwrap() == crashed, "{context}");
    assert!(!idx.exists(), "{context}");

    std::fs::write(&idx, &index).unwrap();
    let check = |slab: &CodeSlab| {
        let stats = slab.stats();
        assert!(stats.recovered_from_scan, "{context}");
        assert_eq!(stats.truncated_tail_bytes, tail.len() as u64, "{context}");
        assert_eq!(stats.num_codes, 1, "{context}");
        assert_eq!(slab.get(h).unwrap().as_deref(), Some(bytes.as_slice()));
        assert!(!absent.iter().any(|h| slab.contains(*h)), "{context}");
    };
    // A read-only open leaves the tail in the file.
    check(&CodeSlab::open_read_only(&path, 0).unwrap_or_else(|e| panic!("{context}: {e}")));
    assert!(std::fs::read(&path).unwrap() == crashed, "{context}");
    let slab = CodeSlab::open_or_create(&path, 0).unwrap_or_else(|e| panic!("{context}: {e}"));
    check(&slab);
    assert!(std::fs::read(&path).unwrap() == synced, "{context}");
    assert!(std::fs::read(&idx).unwrap() == index, "{context}");
    slab.scrub_all().unwrap();
}

/// Anyone can deploy a contract whose bytecode holds an intact record. A crash that tears the
/// append of that contract must not keep the slab closed, nor index the embedded record.
#[test]
fn a_record_embedded_in_torn_bytecode_does_not_block_recovery() {
    let tiny = [0x60u8, 0x00];
    let contract = [vec![0x5B; 100], encoded(&tiny), vec![0x5B; 5_000]].concat();
    let record = encoded(&contract);
    let (later, later_bytes) = code(2);

    let torn = record[..record.len() - 4_096].to_vec();
    let mut unwritten_page = record.clone();
    unwritten_page[4_500..].fill(0);
    // Pages reach the disk in any order, so a later record can be whole behind a torn one.
    let out_of_order = [unwritten_page.clone(), encoded(&later_bytes)].concat();
    for (context, tail) in [
        ("torn", torn),
        ("unwritten page", unwritten_page),
        ("later record whole", out_of_order),
    ] {
        assert_tail_is_cut_only_past_a_watermark(
            context,
            &tail,
            &[keccak256(&tiny), keccak256(&contract), later],
            "followed by intact committed records",
        );
    }
}

/// Zeros that were never written still hash to all-zero bytecode, so a torn append can lose only
/// its checksum. Without a watermark the same bytes can be bit-rot in a synced record.
#[test]
fn a_torn_record_that_only_lost_its_checksum_does_not_block_recovery() {
    let zeros = [0u8; 5_000];
    let mut tail = encoded(&zeros);
    tail[36..].fill(0);
    assert_tail_is_cut_only_past_a_watermark(
        "checksum",
        &tail,
        &[keccak256(&zeros)],
        "corrupt CodeSlab CRC32C on Keccak-verified record",
    );
}

/// An interrupted `bulk_load` can leave more behind than the search for later records covers.
#[test]
fn a_large_torn_tail_does_not_block_recovery() {
    let codes: Vec<Vec<u8>> = (0..4u8).map(|i| vec![i; 700 * 1024]).collect();
    let mut tail: Vec<u8> = codes.iter().flat_map(|bytes| encoded(bytes)).collect();
    assert!(tail.len() > 2 * 1024 * 1024 + 40);
    // The length of the first record is lost, and with it the place of the next one.
    tail[..4_096].fill(0);
    let hashes: Vec<H256> = codes.iter().map(|bytes| keccak256(bytes)).collect();
    assert_tail_is_cut_only_past_a_watermark(
        "bulk load",
        &tail,
        &hashes,
        "remaining tail too large to prove safe tail truncation",
    );
}

#[cfg(unix)]
#[test]
fn every_name_of_a_data_file_shares_one_index() {
    let dir = tempdir().unwrap();
    let (real_dir, link_dir) = (dir.path().join("real"), dir.path().join("link"));
    std::fs::create_dir(&real_dir).unwrap();
    std::fs::create_dir(&link_dir).unwrap();
    let real = real_dir.join("ethrexdb.code");
    let alias = link_dir.join("alias.code");
    std::os::unix::fs::symlink(&real, &alias).unwrap();
    let idx = CodeSlab::index_path_for(&real);

    // The first open creates the file through the link. Each name then continues where the other
    // one stopped, from the saved index.
    let codes: Vec<(H256, Vec<u8>)> = (0..4).map(code).collect();
    let mut ends = Vec::new();
    for (i, (h, bytes)) in codes.iter().enumerate() {
        let path = if i % 2 == 0 { &alias } else { &real };
        let slab = CodeSlab::open_or_create(path, 0).unwrap();
        assert!(!slab.stats().recovered_from_scan, "code {i}");
        assert_eq!(slab.stats().num_codes, i as u64);
        slab.put(*h, bytes).unwrap();
        slab.sync_and_save_index().unwrap();
        ends.push(slab.stats().data_bytes);
        assert_eq!(slab.index_path(), idx.canonicalize().unwrap());
    }
    let names = |dir: &Path| {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&real_dir), ["ethrexdb.code", "ethrexdb.code.cidx"]);
    assert_eq!(names(&link_dir), ["alias.code"]);

    // Cut at a record boundary, only the watermark shows that synced records are missing.
    let full = std::fs::read(&real).unwrap();
    for len in [0, ends[1], ends[2]] {
        std::fs::write(&real, &full[..len as usize]).unwrap();
        for path in [&real, &alias] {
            for opened in [
                CodeSlab::open_or_create(path, 0),
                CodeSlab::open_read_only(path, 0),
            ] {
                let error = error_of(opened);
                assert!(
                    error.contains("below committed index watermark"),
                    "{path:?} at {len}: {error}"
                );
            }
        }
        assert_eq!(std::fs::metadata(&real).unwrap().len(), len);
    }
    std::fs::write(&real, &full).unwrap();
    for path in [&real, &alias] {
        let slab = CodeSlab::open_read_only(path, 0).unwrap();
        assert!(!slab.stats().recovered_from_scan);
        assert_eq!(slab.stats().num_codes, 4);
    }
}

#[cfg(unix)]
#[test]
fn a_scrub_reads_the_file_the_slab_holds_not_the_one_at_its_path() {
    for replacement in ["shorter", "same length", "none"] {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        let moved = dir.path().join("moved.code");
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        for i in 0..2 {
            let (h, bytes) = code(i);
            slab.put(h, &bytes).unwrap();
        }
        slab.sync_and_save_index().unwrap();
        let live = std::fs::read(&path).unwrap();
        std::fs::rename(&path, &moved).unwrap();
        match replacement {
            "shorter" => std::fs::write(&path, &live[..live.len() - 1]).unwrap(),
            "same length" => std::fs::write(&path, vec![0xAB; live.len()]).unwrap(),
            _ => {}
        }

        // The slab's own file is intact, so nothing is reported and the slab stays usable.
        let report = slab
            .scrub_all()
            .unwrap_or_else(|e| panic!("{replacement}: {e}"));
        assert_eq!(report.records_verified, 2, "{replacement}");
        assert_eq!(report.data_file_len, live.len() as u64, "{replacement}");
        let (h, bytes) = code(2);
        slab.put(h, &bytes)
            .unwrap_or_else(|e| panic!("{replacement}: {e}"));
        assert_eq!(slab.scrub_all().unwrap().records_verified, 3);

        // Damage to the slab's own file is found, also with an intact copy at its path.
        let intact = std::fs::read(&moved).unwrap();
        std::fs::write(&path, &intact).unwrap();
        let mut damaged = intact.clone();
        damaged[64 + 40 + 10] ^= 1;
        std::fs::write(&moved, &damaged).unwrap();
        let error = error_of(slab.scrub_all());
        assert!(
            error.contains("scrub CRC32C mismatch at offset 64"),
            "{error}"
        );
        std::fs::write(&moved, &intact).unwrap();
        slab.scrub_all().unwrap();
        shorten(&moved, 1);
        assert!(error_of(slab.scrub_all()).contains("file length mismatch"));
        let (h, bytes) = code(3);
        assert!(matches!(slab.put(h, &bytes), Err(DbError::WriterTainted)));
    }
}

/// A store with automatic checkpoints off and an empty bytecode sidecar at the returned path.
fn store_in(dir: &Path) -> (EthrexStateStore, PathBuf, BlockId) {
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"code-slab-store-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let config = Config::default()
        .auto_checkpoint(false)
        .async_checkpoint(false)
        .cache_bytes(1024 * 1024);
    let file = Arc::new(PosixFileStore::create_new(dir.join("ethrexdb.dat")).unwrap());
    let db = Database::create_v6(file, config, genesis).unwrap();
    let store = EthrexStateStore::new(Arc::new(db));
    let path = dir.join("ethrexdb.code");
    store.attach_code_slab(&path, 0).unwrap();
    (store, path, genesis)
}

/// Store bytecode `i` and commit a block with an account that refers to it.
fn commit_contract(store: &EthrexStateStore, parent: BlockId, i: u32) -> BlockId {
    let (code_hash, bytes) = code(i);
    assert!(store.put_code(code_hash, &bytes).unwrap());
    let account = AccountState {
        nonce: 1,
        balance: U256::ZERO,
        storage_root: EMPTY_TRIE_HASH,
        code_hash,
    };
    store
        .database()
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: parent.number + 1,
            block_hash: keccak256(&(parent.number + 1).to_le_bytes()),
            accounts: vec![(AccountHash(code_hash), Some(account))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap()
        .visible
        .block
}

#[test]
fn a_store_checkpoint_flushes_the_code_slab_first() {
    let dir = tempdir().unwrap();
    let (store, path, genesis) = store_in(dir.path());
    let slab = store.code_slab().unwrap();
    let idx = CodeSlab::index_path_for(&path);
    let watermark = || u64::from_le_bytes(std::fs::read(&idx).unwrap()[16..24].try_into().unwrap());

    let b1 = commit_contract(&store, genesis, 1);
    assert_eq!((saves(&slab), watermark()), (1, 64));
    assert_eq!(store.checkpoint_through(b1.hash).unwrap().block, b1);
    assert_eq!((saves(&slab), watermark()), (2, slab.stats().data_bytes));

    // The slab is flushed even if the database then refuses the checkpoint.
    let b2 = commit_contract(&store, b1, 2);
    assert!(store.checkpoint_through(keccak256(b"unknown")).is_err());
    assert_eq!((saves(&slab), watermark()), (3, slab.stats().data_bytes));
    assert_eq!(store.database().durable_head().block, b1);
    // Nothing new to flush.
    assert_eq!(store.checkpoint_through(b2.hash).unwrap().block, b2);
    assert_eq!(saves(&slab), 3);

    // Bytecode that cannot be made durable holds back the state that refers to it.
    let b3 = commit_contract(&store, b2, 3);
    let covered = watermark();
    shorten(&path, 1);
    assert!(matches!(
        store.checkpoint_through(b3.hash),
        Err(DbError::Io(_))
    ));
    for _ in 0..2 {
        assert_eq!(store.database().durable_head().block, b2);
        assert_eq!(watermark(), covered);
        assert!(matches!(
            store.checkpoint_through(b3.hash),
            Err(DbError::WriterTainted)
        ));
    }
    // Only the slab held it back.
    let durable = store.database().checkpoint_through(b3.hash).unwrap();
    assert_eq!(durable.block, b3);
}

#[test]
fn a_store_shutdown_reports_a_code_slab_it_cannot_flush() {
    for tainted_before in [false, true] {
        let dir = tempdir().unwrap();
        let (store, path, genesis) = store_in(dir.path());
        commit_contract(&store, genesis, 1);
        shorten(&path, 1);
        if tainted_before {
            assert!(store.flush_code_slab().is_err());
        }
        let result = store.shutdown();
        if tainted_before {
            assert!(matches!(result, Err(DbError::WriterTainted)), "{result:?}");
        } else {
            assert!(matches!(result, Err(DbError::Io(_))), "{result:?}");
        }
        // The database was shut down all the same.
        assert!(matches!(
            store.database().checkpoint_through(genesis.hash),
            Err(DbError::Shutdown)
        ));
        store.database().shutdown().unwrap();
    }

    let dir = tempdir().unwrap();
    let (store, path, genesis) = store_in(dir.path());
    commit_contract(&store, genesis, 1);
    store.shutdown().unwrap();
    drop(store);
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    assert!(!slab.stats().recovered_from_scan && slab.contains(code(1).0));
}
