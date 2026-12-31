//! Compressed `ethrexdb.code` files: same answers as plain ones, less space, same recovery.

use std::path::Path;

use ethrexdb::code_slab::CodeSlab;
use ethrexdb::db::DbError;
use ethrexdb::key::{H256, keccak256};

/// Contracts that share code as real ones do, one that does not compress, and tiny ones.
fn codes() -> Vec<(H256, Vec<u8>)> {
    let block = |seed: u32, n: u32| -> Vec<u8> {
        (0..n).flat_map(|i| keccak256(&[seed.to_le_bytes(), i.to_le_bytes()].concat()).0).collect()
    };
    let shared = block(0, 60);
    let mut codes: Vec<Vec<u8>> = (1..400u32)
        .map(|i| [&[0x60, 0x80, 0x60, 0x40, 0x52], &shared[..], &shared, &block(i, 2)].concat())
        .collect();
    codes.push(block(7777, 768));
    codes.extend((0..50u8).map(|i| vec![0x60, i]));
    codes.into_iter().map(|code| (keccak256(&code), code)).collect()
}

fn check(slab: &CodeSlab, codes: &[(H256, Vec<u8>)]) {
    let hashes: Vec<H256> = codes.iter().map(|(h, _)| *h).collect();
    for ((h, code), batched) in codes.iter().zip(slab.get_batch(&hashes)) {
        assert_eq!(slab.get_len(*h), Some(code.len() as u32));
        assert_eq!(slab.get(*h).unwrap().unwrap(), code[..]);
        assert_eq!(batched.unwrap().unwrap(), code[..]);
    }
}

fn fill(path: &Path, codes: &[(H256, Vec<u8>)], compressed: bool) -> u64 {
    let slab = if compressed {
        CodeSlab::open_or_create_compressed(path, 0)
    } else {
        CodeSlab::open_or_create(path, 0)
    }
    .unwrap();
    assert_eq!(slab.is_compressed(), compressed);
    let (bulk, rest) = codes.split_at(codes.len() / 2);
    let (batch, single) = rest.split_at(rest.len() / 2);
    let twice = bulk.iter().chain(bulk).map(|(h, c)| Ok::<_, DbError>((*h, c)));
    assert_eq!(slab.bulk_load(twice).unwrap().num_codes, bulk.len() as u64);
    let items: Vec<_> = batch.iter().chain(bulk).map(|(h, c)| (*h, &c[..])).collect();
    assert_eq!(slab.put_batch(&items).unwrap(), batch.len());
    for (h, code) in single {
        assert!(slab.put(*h, code).unwrap());
        assert!(!slab.put(*h, code).unwrap());
    }
    slab.sync_and_save_index().unwrap();
    check(&slab, codes);
    assert_eq!(slab.scrub_all().unwrap().records_verified, codes.len() as u64);
    std::fs::metadata(path).unwrap().len()
}

#[test]
fn compressed_file_answers_like_a_plain_one_and_is_smaller() {
    let dir = tempfile::tempdir().unwrap();
    let codes = codes();
    let plain = fill(&dir.path().join("plain"), &codes, false);
    let small = fill(&dir.path().join("small"), &codes, true);
    assert!(small * 10 < plain * 7, "{small} of {plain}");

    for name in ["plain", "small"] {
        let path = dir.path().join(name);
        // Either call opens either kind, from the index and from a scan, and appends to it.
        for (i, open) in [CodeSlab::open_or_create, CodeSlab::open_or_create_compressed].iter().enumerate() {
            for index in [true, false] {
                if !index {
                    std::fs::remove_file(CodeSlab::index_path_for(&path)).unwrap();
                }
                let slab = open(&path, 1 << 20).unwrap();
                assert_eq!(slab.is_compressed(), name == "small");
                assert_eq!(slab.stats().recovered_from_scan, !index);
                check(&slab, &codes);
                let new = vec![0x61, i as u8, u8::from(index)];
                assert!(slab.put(keccak256(&new), &new).unwrap());
                slab.sync_and_save_index().unwrap();
                assert_eq!(slab.get(keccak256(&new)).unwrap().unwrap(), new[..]);
            }
        }
        let slab = CodeSlab::open_read_only(&path, 0).unwrap();
        check(&slab, &codes);
        slab.scrub_all().unwrap();
    }
}

#[test]
fn a_torn_tail_is_cut_and_damage_before_it_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let codes = codes();
    fill(&path, &codes, true);
    let whole = std::fs::read(&path).unwrap();
    let index = std::fs::read(CodeSlab::index_path_for(&path)).unwrap();

    let extra = [0x60, 0x80, 0x60, 0x40].repeat(500);
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    slab.put(keccak256(&extra), &extra).unwrap();
    drop(slab);
    let longer = std::fs::read(&path).unwrap();
    for cut in whole.len() + 1..longer.len() {
        std::fs::write(&path, &longer[..cut]).unwrap();
        std::fs::write(CodeSlab::index_path_for(&path), &index).unwrap();
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert_eq!(slab.stats().num_codes, codes.len() as u64, "cut at {cut}");
        assert_eq!(slab.get(keccak256(&extra)).unwrap(), None);
    }

    for at in (64..whole.len()).step_by(whole.len() / 40) {
        let mut damaged = whole.clone();
        damaged[at] ^= 0x10;
        std::fs::write(&path, &damaged).unwrap();
        std::fs::write(CodeSlab::index_path_for(&path), &index).unwrap();
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(slab.scrub_all().is_err(), "byte {at}");
        let bad = codes.iter().filter(|(h, _)| slab.get(*h).is_err()).count();
        assert_eq!(bad, 1, "byte {at}");
    }
}

/// An index of the other version must not pass for a watermark: recovery cuts the file past one.
#[test]
fn an_index_of_another_version_does_not_authorize_a_cut() {
    let dir = tempfile::tempdir().unwrap();
    let empty = |name: &str, compressed: bool| {
        let path = dir.path().join(name);
        let slab = if compressed {
            CodeSlab::open_or_create_compressed(&path, 0)
        } else {
            CodeSlab::open_or_create(&path, 0)
        };
        let index = slab.unwrap().index_path().to_owned();
        (path, index)
    };
    for compressed in [true, false] {
        let (path, index) = empty(if compressed { "a" } else { "b" }, compressed);
        let (_, other) = empty(if compressed { "c" } else { "d" }, !compressed);
        let codes = codes();
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        let two: Vec<_> = codes[..2].iter().map(|(h, c)| (*h, &c[..])).collect();
        slab.put_batch(&two).unwrap();
        slab.sync_and_save_index().unwrap();
        drop(slab);
        let mut data = std::fs::read(&path).unwrap();
        data[64 + 40 + 10] ^= 1;
        std::fs::write(&path, &data).unwrap();
        std::fs::copy(&other, &index).unwrap();
        assert!(CodeSlab::open_or_create(&path, 0).is_err());
        assert!(CodeSlab::open_read_only(&path, 0).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), data, "nothing is cut");
    }
}

/// The same file with another version in its header, and a valid checksum.
fn set_version(file: &Path, version: u32) {
    let mut bytes = std::fs::read(file).unwrap();
    bytes[8..12].copy_from_slice(&version.to_le_bytes());
    let end = if file.extension().unwrap() == "cidx" { bytes.len() - 4 } else { 60 };
    let crc = crc32c::crc32c(&bytes[..end]);
    bytes[end..end + 4].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(file, bytes).unwrap();
}

/// As version 2 was, or a later one will be. Also if only one of the two files has it: without the index
/// nothing says that damage at the end of the data file is not a write that a crash interrupted.
#[test]
fn files_of_an_unknown_version_are_refused_and_stay() {
    for compressed in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        fill(&path, &codes(), compressed);
        let index = CodeSlab::index_path_for(&path);
        let (whole, whole_index) = (std::fs::read(&path).unwrap(), std::fs::read(&index).unwrap());
        let all = || -> Vec<(std::path::PathBuf, Vec<u8>)> {
            let files = std::fs::read_dir(dir.path()).unwrap().map(|file| file.unwrap().path());
            let mut files: Vec<_> = files.map(|p| (p.clone(), std::fs::read(p).unwrap())).collect();
            files.sort();
            files
        };
        let refused = |what: &str| {
            let before = all();
            for open in [CodeSlab::open_or_create, CodeSlab::open_or_create_compressed, CodeSlab::open_read_only] {
                let error = open(&path, 0).err().expect(what).to_string();
                assert!(error.contains(what), "{error}");
            }
            assert!(all() == before, "{what}: a file changed");
        };
        for version in [2, 4] {
            set_version(&path, version);
            refused(&format!("unsupported code slab version {version}"));
            set_version(&index, version);
            refused(&format!("unsupported code slab version {version}"));

            let index_only = format!("has the unsupported version {version}");
            let mut damaged = whole.clone();
            *damaged.last_mut().unwrap() ^= 1;
            for data in [&whole[..], &damaged, &whole[..whole.len() - 1], &whole[..64], &[]] {
                std::fs::write(&path, data).unwrap();
                refused(&index_only);
            }
            std::fs::write(&path, &whole).unwrap();
            std::fs::write(&index, &whole_index).unwrap();
        }
        // A damaged index says nothing, whatever its version, and can be made again.
        let mut damaged = whole_index.clone();
        damaged[8] = 2;
        std::fs::write(&index, damaged).unwrap();
        check(&CodeSlab::open_or_create(&path, 0).unwrap(), &codes());
    }
}

#[test]
fn encoded_batches_write_exactly_what_was_announced() {
    let dir = tempfile::tempdir().unwrap();
    let slab = CodeSlab::open_or_create_compressed(&dir.path().join("ethrexdb.code"), 0).unwrap();
    let codes = codes();
    let items: Vec<_> = codes.iter().map(|(h, c)| (*h, &c[..])).collect();
    slab.put(items[0].0, items[0].1).unwrap();
    let before = slab.stats().data_bytes;
    let encoded = slab.encode_missing(&items).unwrap();
    assert!(encoded[0].is_none());
    let announced: usize = encoded.iter().flatten().map(|code| 40 + code.payload_len()).sum();
    assert_eq!(slab.put_encoded(&items, encoded).unwrap(), items.len() - 1);
    assert_eq!(slab.stats().data_bytes, before + announced as u64);
    check(&slab, &codes);

    // Bytecode under a wrong hash is refused before it becomes an encoded one.
    let one = keccak256(&[1]);
    assert!(slab.encode_missing(&[(one, &[2])]).is_err());
    let other = slab.encode_missing(&[(one, &[1])]).unwrap();
    let two = keccak256(&[2]);
    assert!(slab.put_encoded(&[(two, &[2])], other).is_err());
    let encoded = slab.encode_missing(&[(one, &[1])]).unwrap();
    assert!(slab.put_encoded(&[(one, &[2])], encoded).is_err());
    assert!(!slab.contains(one) && !slab.contains(two));

    // Only the first of equal ones is encoded, and nothing for empty bytecode.
    let batch: [(H256, &[u8]); 4] = [(one, &[1]), (keccak256(&[]), &[]), (one, &[1]), (two, &[2])];
    let encoded = slab.encode_missing(&batch).unwrap();
    let some: Vec<bool> = encoded.iter().map(Option::is_some).collect();
    assert_eq!(some, [true, false, false, true]);
    assert_eq!(slab.put_encoded(&batch, encoded).unwrap(), 2);
    slab.scrub_all().unwrap();
}

#[test]
fn a_bulk_load_ends_at_the_first_none() {
    for compressed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        let slab = if compressed {
            CodeSlab::open_or_create_compressed(&path, 0)
        } else {
            CodeSlab::open_or_create(&path, 0)
        }
        .unwrap();
        // `map_while` goes on after its first `None` if asked.
        let codes = [Some(vec![1u8]), None, Some(vec![2u8])];
        let source = codes.iter().map_while(|c| c.as_ref()).map(|c| Ok::<_, DbError>((keccak256(c), c)));
        assert_eq!(slab.bulk_load(source).unwrap().num_codes, 1);
    }
}

/// Codes that fill many of the batches that a scrub hands to its threads.
fn many_batches(path: &Path) -> Vec<(H256, u64)> {
    let codes: Vec<(H256, Vec<u8>)> = (0..4_000u32)
        .map(|i| {
            let code: Vec<u8> =
                (0..750u32).flat_map(|j| keccak256(&[i.to_le_bytes(), j.to_le_bytes()].concat()).0).collect();
            (keccak256(&code), code)
        })
        .collect();
    let slab = CodeSlab::open_or_create(path, 0).unwrap();
    slab.bulk_load(codes.iter().map(|(h, c)| Ok::<_, DbError>((*h, c)))).unwrap();
    slab.sync_and_save_index().unwrap();
    let report = slab.scrub_all().unwrap();
    assert_eq!(report.records_verified, codes.len() as u64);
    assert_eq!(report.bytes_verified, std::fs::metadata(path).unwrap().len());
    // 64 bytes of file header, then 40 bytes of record header before each code.
    let mut offset = 64;
    codes
        .iter()
        .map(|(h, code)| {
            let at = offset;
            offset += 40 + code.len() as u64;
            (*h, at)
        })
        .collect()
}

/// Flips a bit in the code of each record given by its index, below the open slab.
fn damage(path: &Path, records: &[(H256, u64)], which: &[usize]) {
    use std::os::unix::fs::FileExt;
    let file = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    for &i in which {
        let at = records[i].1 + 40 + 11;
        let mut byte = [0];
        file.read_exact_at(&mut byte, at).unwrap();
        file.write_all_at(&[byte[0] ^ 1], at).unwrap();
    }
}

/// A scrub SHALL report the first fault of the file, whichever thread finds one first, and it SHALL end
/// also if every thread finds one.
#[test]
fn a_scrub_of_many_batches_reports_the_first_fault() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ethrexdb.code");
    let records = many_batches(&path);
    let last = records.len() - 1;
    let all: Vec<usize> = (0..records.len()).step_by(20).collect();
    let slab = CodeSlab::open_or_create(&path, 0).unwrap();
    for which in [vec![last], vec![2_000, 2_001, 3_900], vec![170, 350, 520, 700], all] {
        damage(&path, &records, &which);
        for _ in 0..5 {
            let error = slab.scrub_all().unwrap_err().to_string();
            let first = format!("at offset {}:", records[which[0]].1);
            assert!(error.contains(&first), "{which:?}: {error}");
        }
        damage(&path, &records, &which);
        slab.scrub_all().unwrap();
    }
}
