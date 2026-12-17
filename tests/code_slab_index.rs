#![forbid(unsafe_code)]

//! `.cidx` persistence: syncing with nothing new appended must not rewrite the index.

use std::fs::OpenOptions;
use std::io::Write;

use ethrexdb::{CodeSlab, DbError, H256, keccak256};
use tempfile::tempdir;

fn code(i: u32) -> (H256, Vec<u8>) {
    let mut bytes = vec![0x60u8; 300 + i as usize];
    bytes[..4].copy_from_slice(&i.to_le_bytes());
    (keccak256(&bytes), bytes)
}

fn saves(slab: &CodeSlab) -> u64 {
    slab.stats().index_saves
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
