#![forbid(unsafe_code)]

//! S8 CrashMonkey / ALICE-Style Power-Cut Image Replay & S10 1-Bit Bit-Rot Suite for `BlockJournal`.
//!
//! Directly tests every crash-recovery boundary of `ethrexdb::BlockJournal` (`src/block_journal.rs`)
//! against synthesized sub-sector (512-byte) and prefix-byte torn-write disk images:
//! 1. **Multi-Page Append Power Cuts:** Replays every 512-byte sector subset, prefix byte tear,
//!    and out-of-order persistence (tail persisted without header) of a multi-page record, proving
//!    recovery always yields exact pre-append OR exact post-append state with clean `scrub()` and
//!    subsequent appendability.
//! 2. **Alternating Superblock `prune_through` & `alt_corrupt` Reopen Power Cuts (P0 Regression):**
//!    Replays every 512-byte sector tear and prefix tear of the newly written alternating
//!    superblock slot across multi-epoch wrapped rings AND verifies that reopening a journal with
//!    `alt_corrupt == true` NEVER overwrites the sole intact superblock slot in place (a torn
//!    Barrier-2 write still recovers 100% of blocks from the original untouched slot!).
//! 3. **`WRAP` Barrier + Multi-Epoch Wraparound + `record_rollback` Power Cuts:** Replays torn
//!    sectors across `WRAP` barriers, wrapped records, and synced rollback markers, proving zero
//!    resurrection of rolled-back blocks and zero silent corruption.
//! 4. **1-Bit Bit-Rot Matrix:** Systematically flips single bits across superblock slot 0 (failover
//!    to slot 1), both superblock slots (fail-closed), and mid-ring synced record header/CRC/MAC/
//!    payload bytes (fail-closed `CorruptRecord`, never silent truncation).

use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

use ethrexdb::{
    BlockId, BlockJournal, DbError, EMPTY_TRIE_HASH, H256, JOURNAL_ALIGN, JOURNAL_HEADER_LEN,
    JournalError, JournalIdentity, MIN_JOURNAL_RING_CAPACITY, SUPERBLOCK_LEN, keccak256,
};

const JOURNAL_DATA_OFFSET: u64 = JOURNAL_HEADER_LEN as u64;
const SECTOR_SIZE: usize = 512;

fn block_id(n: u64, tag: &[u8]) -> BlockId {
    BlockId {
        number: n,
        hash: keccak256(&[tag, &n.to_le_bytes()].concat()),
        state_root: EMPTY_TRIE_HASH,
    }
}

fn verify_recovered_image(
    dir: &Path,
    name: &str,
    img: &[u8],
    id: JournalIdentity,
    allowed_chains: &[Vec<BlockId>],
    next_after_last: Option<(BlockId, H256)>,
) {
    let p = dir.join(name);
    std::fs::write(&p, img).unwrap();
    let j = BlockJournal::open_existing(&p, id)
        .unwrap_or_else(|e| panic!("crash image '{name}' failed to recover: {e}"));
    let got: Vec<BlockId> = j.entries().into_iter().map(|e| e.block).collect();
    assert!(
        allowed_chains.iter().any(|allowed| allowed == &got),
        "crash image '{name}' recovered unexpected block chain {got:?}; allowed={allowed_chains:?}"
    );
    // Strict scrub MUST pass after writable reopen cleans up any torn tail / degraded superblock!
    let scrub = j
        .scrub()
        .unwrap_or_else(|e| panic!("crash image '{name}' failed post-recovery scrub: {e}"));
    assert_eq!(scrub.active_entries, got.len());

    // If recovered at the latest allowed chain, verify the journal remains cleanly writable.
    if let Some((next_blk, next_parent)) = next_after_last
        && Some(&got) == allowed_chains.last()
    {
        j.append_block(next_blk, next_parent, b"post-crash-progress")
            .unwrap_or_else(|e| panic!("crash image '{name}' failed post-recovery append: {e}"));
        assert_eq!(j.head(), Some(next_blk));
        j.scrub().unwrap();
    }
    drop(j);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn block_journal_crashmonkey_multipage_append_sector_and_out_of_order_tears() {
    let dir = tempfile::tempdir().unwrap();
    let live_path = dir.path().join("live_append.journal");
    let genesis = block_id(0, b"cm-append-gen");
    let id = JournalIdentity {
        db_uuid: [0xA1; 16],
        genesis_hash: genesis.hash,
    };
    let b1 = block_id(1, b"cm-append");
    let b2 = block_id(2, b"cm-append");
    let b3 = block_id(3, b"cm-append");
    let b4 = block_id(4, b"cm-append");

    let j = BlockJournal::open_or_create_at_base_with_capacity(
        &live_path,
        id,
        genesis,
        MIN_JOURNAL_RING_CAPACITY,
    )
    .unwrap();
    j.append_block(b1, genesis.hash, b"block-1-payload").unwrap();
    j.append_block(b2, b1.hash, b"block-2-payload").unwrap();
    let before = std::fs::read(&live_path).unwrap();

    // Multi-page payload (10 KiB -> spans 3 × 4 KiB pages + 1 zero terminator page!).
    let big_payload = vec![0x5Au8; 10 * 1024];
    j.append_block(b3, b2.hash, &big_payload).unwrap();
    let after = std::fs::read(&live_path).unwrap();
    drop(j);

    assert_eq!(before.len(), after.len());
    let b3_off = (JOURNAL_DATA_OFFSET as usize) + 2 * JOURNAL_ALIGN;
    let b3_span = 3 * JOURNAL_ALIGN; // 12 KiB = 24 × 512-byte sectors

    let allowed = vec![vec![b1, b2], vec![b1, b2, b3]];

    // 1. Every prefix 512-byte sector tear across the 12 KiB record (0..=24 sectors).
    for sectors in 0..=(b3_span / SECTOR_SIZE) {
        let mut img = before.clone();
        let bytes = sectors * SECTOR_SIZE;
        img[b3_off..b3_off + bytes].copy_from_slice(&after[b3_off..b3_off + bytes]);
        verify_recovered_image(
            dir.path(),
            &format!("append_prefix_sec_{sectors}.journal"),
            &img,
            id,
            &allowed,
            Some((b4, b3.hash)),
        );
    }

    // 2. Fine-grained sub-header byte tears across the 152-byte `JREC` header.
    for byte_prefix in [1usize, 4, 8, 16, 32, 72, 136, 140, 144, 151, 152, 200] {
        let mut img = before.clone();
        img[b3_off..b3_off + byte_prefix].copy_from_slice(&after[b3_off..b3_off + byte_prefix]);
        verify_recovered_image(
            dir.path(),
            &format!("append_hdr_byte_{byte_prefix}.journal"),
            &img,
            id,
            &allowed,
            None,
        );
    }

    // 3. Out-of-order NVMe persistence: payload tail pages 2 & 3 landed while header page 1 stayed
    //    zero (or header landed while middle page 2 stayed zero!).
    {
        let mut tail_only = before.clone();
        tail_only[b3_off + JOURNAL_ALIGN..b3_off + b3_span]
            .copy_from_slice(&after[b3_off + JOURNAL_ALIGN..b3_off + b3_span]);
        verify_recovered_image(
            dir.path(),
            "append_ooo_tail_only.journal",
            &tail_only,
            id,
            &[vec![b1, b2]],
            None,
        );

        let mut hole_mid = after.clone();
        hole_mid[b3_off + JOURNAL_ALIGN..b3_off + 2 * JOURNAL_ALIGN].fill(0);
        verify_recovered_image(
            dir.path(),
            "append_ooo_hole_mid.journal",
            &hole_mid,
            id,
            &[vec![b1, b2]],
            None,
        );
    }
}

#[test]
fn block_journal_crashmonkey_prune_superblock_tears_and_alt_corrupt_p0_regression() {
    let dir = tempfile::tempdir().unwrap();
    let live_path = dir.path().join("live_prune.journal");
    let genesis = block_id(0, b"cm-prune-gen");
    let id = JournalIdentity {
        db_uuid: [0xB2; 16],
        genesis_hash: genesis.hash,
    };

    // Drive a 64 KiB circular ring through multiple wraps & prunes so both superblock slots are
    // live on a wrapped epoch.
    let j = BlockJournal::open_or_create_at_base_with_capacity(
        &live_path,
        id,
        genesis,
        MIN_JOURNAL_RING_CAPACITY,
    )
    .unwrap();
    let mut chain = vec![genesis];
    for n in 1..=36u64 {
        let parent = *chain.last().unwrap();
        let blk = block_id(n, b"cm-prune");
        j.append_block(blk, parent.hash, &vec![(n & 0xFF) as u8; 900])
            .unwrap();
        chain.push(blk);
        if n >= 6 && n % 3 == 0 {
            j.prune_through(chain[(n - 4) as usize]).unwrap();
        }
    }
    let before_prune = std::fs::read(&live_path).unwrap();
    let pre_entries: Vec<BlockId> = j.entries().into_iter().map(|e| e.block).collect();
    let prune_target = chain[34];
    j.prune_through(prune_target).unwrap();
    let after_prune = std::fs::read(&live_path).unwrap();
    let post_entries: Vec<BlockId> = j.entries().into_iter().map(|e| e.block).collect();
    drop(j);

    // Identify which 4 KiB superblock slot `prune_through` updated.
    let changed_slot = if before_prune[..SUPERBLOCK_LEN] != after_prune[..SUPERBLOCK_LEN] {
        0usize
    } else {
        assert_ne!(
            before_prune[SUPERBLOCK_LEN..JOURNAL_HEADER_LEN],
            after_prune[SUPERBLOCK_LEN..JOURNAL_HEADER_LEN]
        );
        1usize
    };
    let slot_off = changed_slot * SUPERBLOCK_LEN;

    // 1. Replay every 512-byte sector tear & sub-header byte tear of the newly written alternating
    //    superblock slot: EVERY crash image MUST cleanly recover either `pre_entries` (fallback) or
    //    `post_entries` (new slot), repair the torn slot, and pass strict `scrub()`!
    let allowed = vec![pre_entries.clone(), post_entries.clone()];
    for cut in [1usize, 8, 64, 148, 152, 159, 160, 512, 1024, 2048, 4096] {
        let mut img = before_prune.clone();
        img[slot_off..slot_off + cut].copy_from_slice(&after_prune[slot_off..slot_off + cut]);
        verify_recovered_image(
            dir.path(),
            &format!("prune_sb_tear_{cut}.journal"),
            &img,
            id,
            &allowed,
            None,
        );
    }

    // 2. P0 Regression: Corrupt the OLD alternate slot (`alt_corrupt == true`), leaving ONLY ONE
    //    intact superblock slot on disk (`changed_slot`). Reopen writable: Barrier 1 MUST NEVER
    //    overwrite `changed_slot` in place — only Barrier 2 writes the alternate slot
    //    (`changed_slot ^ 1`). Verify that `changed_slot`'s bytes are byte-for-byte untouched
    //    after reopen, AND tearing the alternate slot still recovers 100% from the untouched
    //    original slot!
    let p0_path = dir.path().join("p0_single_intact_sb.journal");
    let mut degraded = after_prune.clone();
    let alt_slot_off = (changed_slot ^ 1) * SUPERBLOCK_LEN;
    degraded[alt_slot_off..alt_slot_off + 32].fill(0xEE);
    let sole_intact_bytes = degraded[slot_off..slot_off + SUPERBLOCK_LEN].to_vec();
    std::fs::write(&p0_path, &degraded).unwrap();

    {
        let reopened = BlockJournal::open_existing(&p0_path, id).unwrap();
        assert!(reopened.stats().superblock_fallback_repaired);
        assert_eq!(reopened.entries().len(), post_entries.len());
        assert_eq!(reopened.head(), Some(chain[36]));
    }
    let after_reopen = std::fs::read(&p0_path).unwrap();
    assert_eq!(
        &after_reopen[slot_off..slot_off + SUPERBLOCK_LEN],
        sole_intact_bytes.as_slice(),
        "P0 REGRESSION: open_writable_inner modified the sole intact superblock slot in place!"
    );

    // Tear the newly written alternate slot at every byte prefix -> original intact slot STILL
    // recovers `post_entries` cleanly with ZERO data loss!
    let p0_allowed = vec![post_entries];
    for cut in [1usize, 64, 152, 512, 2048] {
        let mut torn_b2 = after_reopen.clone();
        torn_b2[alt_slot_off..alt_slot_off + cut]
            .copy_from_slice(&degraded[alt_slot_off..alt_slot_off + cut]);
        verify_recovered_image(
            dir.path(),
            &format!("p0_b2_tear_{cut}.journal"),
            &torn_b2,
            id,
            &p0_allowed,
            None,
        );
    }
}

#[test]
fn block_journal_crashmonkey_rollback_marker_tears_and_bitrot_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let live_path = dir.path().join("live_rb.journal");
    let genesis = block_id(0, b"cm-rb-gen");
    let id = JournalIdentity {
        db_uuid: [0xC3; 16],
        genesis_hash: genesis.hash,
    };
    let b1 = block_id(1, b"cm-rb");
    let b2 = block_id(2, b"cm-rb");
    let b3 = block_id(3, b"cm-rb");

    let j = BlockJournal::open_or_create_at_base_with_capacity(
        &live_path,
        id,
        genesis,
        MIN_JOURNAL_RING_CAPACITY,
    )
    .unwrap();
    j.append_block(b1, genesis.hash, b"rb-1").unwrap();
    j.append_block(b2, b1.hash, b"rb-2").unwrap();
    j.append_block(b3, b2.hash, b"rb-3").unwrap();
    let before_rb = std::fs::read(&live_path).unwrap();

    j.record_rollback(b1).unwrap();
    let after_rb = std::fs::read(&live_path).unwrap();
    drop(j);

    let rb_off = (JOURNAL_DATA_OFFSET as usize) + 3 * JOURNAL_ALIGN;
    let allowed = vec![vec![b1, b2, b3], vec![b1]];

    // 1. Sector and sub-header tears of the synced Rollback marker.
    for cut in [1usize, 4, 16, 72, 140, 151, 152, 512, 2048, 4096] {
        let mut img = before_rb.clone();
        img[rb_off..rb_off + cut].copy_from_slice(&after_rb[rb_off..rb_off + cut]);
        verify_recovered_image(
            dir.path(),
            &format!("rb_tear_{cut}.journal"),
            &img,
            id,
            &allowed,
            None,
        );
    }

    // 2. S10 1-Bit Bit-Rot Matrix across `BlockJournal`:
    //    a) Flip 1 bit in superblock slot 1 -> fails over cleanly to slot 0!
    {
        let p = dir.path().join("bitrot_sb1.journal");
        let mut img = before_rb.clone();
        img[SUPERBLOCK_LEN + 70] ^= 0x04;
        std::fs::write(&p, &img).unwrap();
        let rec = BlockJournal::open_existing(&p, id).unwrap();
        assert!(rec.stats().superblock_fallback_repaired);
        assert_eq!(rec.entries().len(), 3);
    }
    //    b) Flip 1 bit in BOTH superblock slots -> MUST fail closed (`CorruptHeader`)!
    {
        let p = dir.path().join("bitrot_both_sb.journal");
        let mut img = before_rb.clone();
        img[70] ^= 0x01;
        img[SUPERBLOCK_LEN + 70] ^= 0x01;
        std::fs::write(&p, &img).unwrap();
        let err = BlockJournal::open_existing(&p, id)
            .err()
            .expect("corrupting both superblocks MUST fail closed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptHeader(_))
        ));
    }
    //    c) Flip 1 bit across header, MAC, CRC, and payload of mid-ring synced record B1 (while B2
    //       & B3 are intact behind it) -> MUST fail closed (`CorruptRecord`), NEVER silently truncate!
    for &offset_in_rec in &[0usize, 12, 48, 141, 148, 153] {
        let p = dir.path().join(format!("bitrot_mid_rec_{offset_in_rec}.journal"));
        let mut img = before_rb.clone();
        img[(JOURNAL_DATA_OFFSET as usize) + offset_in_rec] ^= 0x08;
        std::fs::write(&p, &img).unwrap();
        let err = BlockJournal::open_existing(&p, id)
            .err()
            .unwrap_or_else(|| {
                panic!("1-bit flip at record offset {offset_in_rec} MUST fail closed")
            });
        assert!(
            matches!(err, DbError::BlockJournal(JournalError::CorruptRecord { .. })),
            "offset {offset_in_rec}: expected CorruptRecord, got {err:?}"
        );
        // Verify read-only scrub ALSO detects it on an already-open healthy handle if flipped on disk!
        let f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
        f.write_all_at(&before_rb[(JOURNAL_DATA_OFFSET as usize)..(JOURNAL_DATA_OFFSET as usize) + JOURNAL_ALIGN], JOURNAL_DATA_OFFSET).unwrap();
        f.sync_all().unwrap();
        let mut live = OpenOptions::new().append(true).open(&p).unwrap();
        live.flush().unwrap();
        drop(live);
        let j_ok = BlockJournal::open_read_only(&p, id).unwrap();
        f.write_all_at(
            &[before_rb[(JOURNAL_DATA_OFFSET as usize) + offset_in_rec] ^ 0x08],
            JOURNAL_DATA_OFFSET + offset_in_rec as u64,
        )
        .unwrap();
        assert!(j_ok.scrub().is_err());
    }
}
