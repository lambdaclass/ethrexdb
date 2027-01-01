//! `CodeSlab::build_index` against the recovery scan, and on files that are not in order.
use ethrexdb::{CodeSlab, H256, keccak256};
use std::{fs, path::Path};

type Open = fn(&Path, usize) -> ethrexdb::db::Result<CodeSlab>;
const KINDS: [(&str, Open); 2] = [
    ("raw", CodeSlab::open_or_create),
    ("compressed", CodeSlab::open_or_create_compressed),
];

fn code(i: u32) -> Vec<u8> {
    // Repetitive, so that some of them are stored compressed, and of very different lengths.
    let len = [0, 1, 23, 200, 5_000, 24_576][i as usize % 6];
    (0..len)
        .map(|at| (at / 7 * (i + 1)) as u8)
        .chain(i.to_le_bytes())
        .collect()
}

/// A complete data file without its index.
fn make(path: &Path, open: Open, count: u32) -> Vec<u8> {
    let slab = open(path, 0).unwrap();
    let codes: Vec<_> = (0..count).map(code).collect();
    let items: Vec<_> = codes
        .iter()
        .map(|code| (keccak256(code), &code[..]))
        .collect();
    slab.put_batch(&items).unwrap();
    slab.sync_and_save_index().unwrap();
    drop(slab);
    fs::remove_file(CodeSlab::index_path_for(path)).unwrap();
    fs::read(path).unwrap()
}

/// Header and sorted entries of a `.cidx`. Their order in the file means nothing, and the checksum depends on it.
fn entries(path: &Path) -> (Vec<u8>, Vec<Vec<u8>>) {
    let index = fs::read(CodeSlab::index_path_for(path)).unwrap();
    let count = u64::from_le_bytes(index[24..32].try_into().unwrap()) as usize;
    let body = &index[32..index.len() - 4];
    let mut entries: Vec<_> = body
        .chunks(body.len() / count)
        .map(<[u8]>::to_vec)
        .collect();
    assert_eq!(entries.len(), count);
    entries.sort();
    (index[..32].to_vec(), entries)
}

/// SHALL give the index that the recovery scan gives, also if a bytecode is there twice.
#[test]
fn the_index_is_the_one_of_the_recovery_scan() {
    for (kind, open) in KINDS {
        let dir = tempfile::tempdir().unwrap();
        let (one, two) = (dir.path().join("one.code"), dir.path().join("two.code"));
        // More than one batch of the check.
        let mut file = make(&one, open, 3_000);
        let first = 40 + u32::from_le_bytes(file[96..100].try_into().unwrap()) as usize;
        file.extend_from_within(64..64 + first);
        fs::write(&one, &file).unwrap();
        fs::write(&two, &file).unwrap();

        let report = CodeSlab::build_index(&one).unwrap();
        assert_eq!(report.records_verified, 3_000, "{kind}");
        assert_eq!(report.data_file_len, file.len() as u64);
        let scanned = open(&two, 0).unwrap();
        assert!(scanned.stats().recovered_from_scan);
        drop(scanned);
        assert!(entries(&one) == entries(&two), "{kind}");
        assert!(
            fs::read(&one).unwrap() == file,
            "{kind}: the data file changed"
        );

        for read_only in [true, false] {
            let slab = match read_only {
                true => CodeSlab::open_read_only(&one, 0).unwrap(),
                false => open(&one, 0).unwrap(),
            };
            assert!(!slab.stats().recovered_from_scan, "{kind}");
            for i in 0..3_000 {
                let code = code(i);
                let found = slab.get(keccak256(&code)).unwrap().unwrap();
                assert!(found[..] == code[..], "{kind} {i}");
            }
            assert!(slab.get(H256([7; 32])).unwrap().is_none());
            slab.scrub_all().unwrap();
        }
    }
}

/// SHALL refuse a file that is cut off, has something behind its last record or differs in any byte that means
/// something, and leave it as it is, without an index.
#[test]
fn a_file_that_is_not_in_order_gets_no_index() {
    for (kind, open) in KINDS {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.code");
        let file = make(&path, open, 12);
        let refused = |bytes: &[u8], what: String| {
            fs::write(&path, bytes).unwrap();
            assert!(CodeSlab::build_index(&path).is_err(), "{kind}: {what}");
            assert!(!CodeSlab::index_path_for(&path).exists(), "{kind}: {what}");
            assert!(fs::read(&path).unwrap() == bytes, "{kind}: {what}");
        };
        let mut ends = vec![];
        let mut at = 64;
        while at < file.len() {
            ends.push(at);
            at += 40 + u32::from_le_bytes(file[at + 32..at + 36].try_into().unwrap()) as usize;
        }
        for len in (0..file.len()).step_by(97).chain([63, file.len() - 1]) {
            // A whole number of records is a complete file.
            if !ends.contains(&len) {
                refused(&file[..len], format!("{len} bytes"));
            }
        }
        for more in [1, 39, 40, 41, 4_096] {
            refused(
                &[&file[..], &vec![0; more]].concat(),
                format!("{more} more zeros"),
            );
        }
        for at in (0..file.len())
            .step_by(61)
            .chain(ends.iter().flat_map(|end| *end..end + 40))
        {
            // The unused part of the header is covered by its checksum as well.
            let mut bad = file.clone();
            bad[at] ^= 1 << (at % 8);
            refused(&bad, format!("byte {at}"));
        }
        fs::write(&path, &file).unwrap();
        CodeSlab::build_index(&path).unwrap();
    }
}

/// SHALL not work beside someone who has the file open, and not hide that records are missing.
#[test]
fn an_index_that_knows_more_or_an_open_file_stops_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.code");
    let file = make(&path, CodeSlab::open_or_create, 12);
    for open in [CodeSlab::open_or_create as Open, CodeSlab::open_read_only] {
        let slab = open(&path, 0).unwrap();
        assert!(CodeSlab::build_index(&path).is_err());
        drop(slab);
    }
    let index = fs::read(CodeSlab::index_path_for(&path)).unwrap();
    let last = 40 + code(11).len();
    fs::write(&path, &file[..file.len() - last]).unwrap();
    assert!(CodeSlab::build_index(&path).is_err());
    assert!(fs::read(CodeSlab::index_path_for(&path)).unwrap() == index);

    fs::write(&path, &file).unwrap();
    fs::write(CodeSlab::taint_path_for(&path), b"").unwrap();
    assert!(CodeSlab::build_index(&path).is_err());
    assert!(CodeSlab::build_index(&dir.path().join("none.code")).is_err());
}
