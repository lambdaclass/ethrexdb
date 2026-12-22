#![forbid(unsafe_code)]

//! Milestone S6 — Standalone Consensus MPT & `get_proof_v6` Differential Fuzzer.
//!
//! Independently implements Ethereum Yellow Paper Appendix B/C/D RLP encoding/decoding,
//! Hex-Prefix (`HP`) encoding/decoding, full Patricia-Merkle Trie root computation, and
//! strict canonical cryptographic inclusion/non-inclusion proof verification **with zero shared
//! trie, RLP, or proof code from `ethrexdb`** (only `tiny_keccak::Keccak` for Keccak-256).
//!
//! Scope note:
//! - `YpWorldState` models EthrexDB's database-level `FlatBlockUpdate` semantics verbatim
//!   (explicit empty-account puts are preserved; storage-only writes on absent owners synthesize
//!   a default account; wipe-only updates on absent owners preserve absence; repeated account and
//!   slot entries resolve last-write-wins with independent wipe barriers). Transaction-level
//!   EIP-161 touched-empty pruning belongs in the EVM layer above the database.
//! - This standalone deterministic suite provides a fast, reproducible, CI-enforced S6 consensus
//!   gate (`> 3,500` adversarial mutations and `> 1,200` non-empty-root proof verifications)
//!   complementing long-running continuous fuzzing.
//!
//! Test matrix:
//! 1. 100% standalone Yellow Paper RLP/HP/MPT KATs and canonical proof-verifier positive &
//!    negative rejection tests (zero calls to `ethrexdb`).
//! 2. Inline Merkle v2 (`commit_flat_v2`) + `V2BlockCommitSession` streaming overlap (including
//!    genuine value supersession + telemetry verification), exact `FlatBlockUpdate` edge-case
//!    parity (storage-only on absent owner, repeated account/slot writes, explicit empty account,
//!    wipe-only on absent owner), exact same-key `31B -> 32B -> 31B` inline-RLP boundary
//!    transitions, deterministic `D=1/2/3` account & storage anchor splits/collapses with
//!    `StorageAnchorLoc` assertions (`Inline -> CoLocated -> MerkleTree -> CoLocated -> Inline ->
//!    Unknown`), `>= 2,500` seeded adversarial ops, periodic checkpoints, cold reopens, and
//!    `verify_inline_merkle_v2()`.
//! 3. Multi-depth `StateBranch` forks (`depth 1..=4`, sibling forks, continuation deltas, wipes,
//!    deletions, discarded branches), intermediate & leaf `get_proof_v6()` verification,
//!    parent/canonical isolation verified via `ring_snapshot_info()` + full account & absent-owner
//!    storage checks, plus full depth-4 winning branch chain commit parity.
//! 4. Multi-block reorgs (`rollback`, `rollback_to_block`, `rollback_if_head`), active `.lidx`
//!    (`build_leaf_directory` / `save_leaf_directory` / `load_leaf_directory`) + M58
//!    `DeltaLeafOverlay` partial-checkpoint rebasing (`delta_spans > 0` / `bound_disk_gen`),
//!    `clear_cache()`, cold reopen with verified `.lidx` reattachment, and
//!    `verify_inline_merkle_v2()`.
//! 5. Tracked `get_proof_v6()` inclusion & non-inclusion proof matrix across all 7 persistence
//!    phases (genesis empty, overlay, durable cold, durable+overlays, post-reorg, cold reopen,
//!    `StateBranch`), asserting positive witnesses in EVERY mandatory category: all 3
//!    `StorageAnchorLoc` layouts (`Inline`, `CoLocated`, `MerkleTree`), all 4 exclusion reasons
//!    (`EmptyRoot`, `BranchEmptySlot`, `ExtensionDivergence`, `LeafKeyMismatch`), deleted live
//!    slots under surviving owners, deleted & resurrected accounts, and `>= 1,000` non-empty-root
//!    independently verified proofs. Every proof of tests 2, 3 and 5 must also come out byte for
//!    byte from a fresh `PreparedProofsV2`, singly and in batches with repeated slots, and get the
//!    same answer from the production `verify_mpt_proof`.
//! 6. `PreparedProofsV2` kept across later commits, reorgs that orphan its block, background
//!    checkpoints, compaction and cache clears, still proving its own state to the oracle.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ethrexdb::key::KeyTag;
use ethrexdb::{
    AccountHash, AccountProofV2, AccountState, At, BlockId, BranchLimits, Config, Database,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FlatBlockUpdate, H256, NibblePath, PosixFileStore,
    PreparedProofsV2, ReadSnapshot, SlotHash, StorageAnchorLoc, U256, verify_mpt_proof,
};
use tiny_keccak::{Hasher, Keccak};

// ============================================================================
// Standalone Ethereum Yellow Paper Appendix B/C/D Reference Oracle
// (Zero shared RLP, HP, MPT, or proof-verification code with `ethrexdb`!)
// ============================================================================

/// Keccak-256 of empty RLP byte string `0x80` (Yellow Paper empty trie root).
const YP_EMPTY_TRIE_ROOT: [u8; 32] = [
    0x56, 0xe8, 0x1f, 0x17, 0x1b, 0xcc, 0x55, 0xa6, 0xff, 0x83, 0x45, 0xe6, 0x92, 0xc0, 0xf8, 0x6e,
    0x5b, 0x48, 0xe0, 0x1b, 0x99, 0x6c, 0xad, 0xc0, 0x01, 0x62, 0x2f, 0xb5, 0xe3, 0x63, 0xb4, 0x21,
];

/// Keccak-256 of empty bytecode `b""`.
const YP_EMPTY_CODE_HASH: [u8; 32] = [
    0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
    0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
];

/// Hard RLP nesting depth bound preventing stack overflow on adversarial proof inputs.
const MAX_RLP_DEPTH: usize = 64;

fn yp_keccak256(data: &[u8]) -> [u8; 32] {
    let mut k = Keccak::v256();
    k.update(data);
    let mut out = [0u8; 32];
    k.finalize(&mut out);
    out
}

fn yp_be_minimal_usize(mut n: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    while n > 0 {
        buf.push((n & 0xff) as u8);
        n >>= 8;
    }
    buf.reverse();
    buf
}

fn yp_rlp_encode_bytes(data: &[u8]) -> Vec<u8> {
    if data.len() == 1 && data[0] < 0x80 {
        vec![data[0]]
    } else if data.len() <= 55 {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0x80 + data.len() as u8);
        out.extend_from_slice(data);
        out
    } else {
        let len_be = yp_be_minimal_usize(data.len());
        let mut out = Vec::with_capacity(1 + len_be.len() + data.len());
        out.push(0xb7 + len_be.len() as u8);
        out.extend_from_slice(&len_be);
        out.extend_from_slice(data);
        out
    }
}

fn yp_rlp_encode_list(items_already_encoded: &[Vec<u8>]) -> Vec<u8> {
    let payload_len: usize = items_already_encoded.iter().map(Vec::len).sum();
    let mut out = if payload_len <= 55 {
        let mut v = Vec::with_capacity(1 + payload_len);
        v.push(0xc0 + payload_len as u8);
        v
    } else {
        let len_be = yp_be_minimal_usize(payload_len);
        let mut v = Vec::with_capacity(1 + len_be.len() + payload_len);
        v.push(0xf7 + len_be.len() as u8);
        v.extend_from_slice(&len_be);
        v
    };
    for item in items_already_encoded {
        out.extend_from_slice(item);
    }
    out
}

fn yp_rlp_encode_u64(v: u64) -> Vec<u8> {
    if v == 0 {
        return vec![0x80];
    }
    let be = v.to_be_bytes();
    let first = be.iter().position(|&b| b != 0).unwrap_or(8);
    yp_rlp_encode_bytes(&be[first..])
}

fn yp_rlp_encode_u256_be(be: &[u8; 32]) -> Vec<u8> {
    match be.iter().position(|&b| b != 0) {
        None => vec![0x80],
        Some(first) => yp_rlp_encode_bytes(&be[first..]),
    }
}

/// Strictly canonical Yellow Paper RLP AST item retaining its exact encoded byte length.
#[derive(Clone, Debug, PartialEq, Eq)]
enum YpRlpKind {
    Bytes(Vec<u8>),
    List(Vec<YpRlpItem>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct YpRlpItem {
    kind: YpRlpKind,
    raw_len: usize,
}

fn yp_rlp_decode_prefix(input: &[u8], depth: usize) -> Result<(YpRlpItem, usize), String> {
    if depth > MAX_RLP_DEPTH {
        return Err(format!("RLP nesting depth exceeds {MAX_RLP_DEPTH}"));
    }
    if input.is_empty() {
        return Err("empty RLP input".into());
    }
    let b0 = input[0];
    if b0 < 0x80 {
        Ok((
            YpRlpItem {
                kind: YpRlpKind::Bytes(vec![b0]),
                raw_len: 1,
            },
            1,
        ))
    } else if b0 <= 0xb7 {
        let len = (b0 - 0x80) as usize;
        if input.len() < 1 + len {
            return Err("truncated short RLP string".into());
        }
        let slice = &input[1..1 + len];
        if len == 1 && slice[0] < 0x80 {
            return Err(format!(
                "non-canonical single-byte RLP string 0x{:02x}",
                slice[0]
            ));
        }
        Ok((
            YpRlpItem {
                kind: YpRlpKind::Bytes(slice.to_vec()),
                raw_len: 1 + len,
            },
            1 + len,
        ))
    } else if b0 <= 0xbf {
        let len_of_len = (b0 - 0xb7) as usize;
        if input.len() < 1 + len_of_len {
            return Err("truncated long RLP string length".into());
        }
        let len_bytes = &input[1..1 + len_of_len];
        if len_bytes[0] == 0 {
            return Err("non-canonical leading zero in long RLP string length".into());
        }
        let mut len = 0usize;
        for &b in len_bytes {
            len = len
                .checked_mul(256)
                .and_then(|v| v.checked_add(b as usize))
                .ok_or_else(|| "RLP string length overflow".to_string())?;
        }
        if len <= 55 {
            return Err(format!("non-canonical long RLP string length {len} <= 55"));
        }
        let end = 1usize
            .checked_add(len_of_len)
            .and_then(|v| v.checked_add(len))
            .ok_or_else(|| "RLP string end overflow".to_string())?;
        if input.len() < end {
            return Err("truncated long RLP string payload".into());
        }
        Ok((
            YpRlpItem {
                kind: YpRlpKind::Bytes(input[1 + len_of_len..end].to_vec()),
                raw_len: end,
            },
            end,
        ))
    } else if b0 <= 0xf7 {
        let payload_len = (b0 - 0xc0) as usize;
        let end = 1 + payload_len;
        if input.len() < end {
            return Err("truncated short RLP list".into());
        }
        let items = yp_rlp_decode_list_items(&input[1..end], depth + 1)?;
        Ok((
            YpRlpItem {
                kind: YpRlpKind::List(items),
                raw_len: end,
            },
            end,
        ))
    } else {
        let len_of_len = (b0 - 0xf7) as usize;
        if input.len() < 1 + len_of_len {
            return Err("truncated long RLP list length".into());
        }
        let len_bytes = &input[1..1 + len_of_len];
        if len_bytes[0] == 0 {
            return Err("non-canonical leading zero in long RLP list length".into());
        }
        let mut payload_len = 0usize;
        for &b in len_bytes {
            payload_len = payload_len
                .checked_mul(256)
                .and_then(|v| v.checked_add(b as usize))
                .ok_or_else(|| "RLP list length overflow".to_string())?;
        }
        if payload_len <= 55 {
            return Err(format!(
                "non-canonical long RLP list length {payload_len} <= 55"
            ));
        }
        let start = 1 + len_of_len;
        let end = start
            .checked_add(payload_len)
            .ok_or_else(|| "RLP list end overflow".to_string())?;
        if input.len() < end {
            return Err("truncated long RLP list payload".into());
        }
        let items = yp_rlp_decode_list_items(&input[start..end], depth + 1)?;
        Ok((
            YpRlpItem {
                kind: YpRlpKind::List(items),
                raw_len: end,
            },
            end,
        ))
    }
}

fn yp_rlp_decode_list_items(mut payload: &[u8], depth: usize) -> Result<Vec<YpRlpItem>, String> {
    let mut items = Vec::new();
    while !payload.is_empty() {
        let (item, consumed) = yp_rlp_decode_prefix(payload, depth)?;
        items.push(item);
        payload = &payload[consumed..];
    }
    Ok(items)
}

fn yp_rlp_decode_exact(input: &[u8]) -> Result<YpRlpItem, String> {
    let (item, consumed) = yp_rlp_decode_prefix(input, 0)?;
    if consumed != input.len() {
        return Err(format!(
            "trailing bytes after RLP item: consumed {consumed} of {}",
            input.len()
        ));
    }
    Ok(item)
}

/// Strictly decode a canonical Yellow Paper non-negative big-endian RLP scalar (rejects leading
/// zero bytes such as `0x00` for zero or `0x00 0x01`).
fn yp_rlp_decode_u256_be(input: &[u8]) -> Result<[u8; 32], String> {
    let item = yp_rlp_decode_exact(input)?;
    let YpRlpKind::Bytes(bytes) = item.kind else {
        return Err("RLP scalar must be a byte string".into());
    };
    if bytes.len() > 32 {
        return Err(format!("RLP u256 exceeds 32 bytes ({})", bytes.len()));
    }
    if !bytes.is_empty() && bytes[0] == 0 {
        return Err("non-canonical leading zero in RLP scalar".into());
    }
    let mut out = [0u8; 32];
    out[32 - bytes.len()..].copy_from_slice(&bytes);
    Ok(out)
}

/// Yellow Paper Appendix C Hex-Prefix (`HP`) encoder.
fn yp_hp_encode(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
    let f = if is_leaf { 2u8 } else { 0u8 };
    if !nibbles.len().is_multiple_of(2) {
        let mut out = Vec::with_capacity(1 + nibbles.len() / 2);
        out.push(((f + 1) << 4) | nibbles[0]);
        for pair in nibbles[1..].as_chunks::<2>().0 {
            out.push((pair[0] << 4) | pair[1]);
        }
        out
    } else {
        let mut out = Vec::with_capacity(1 + nibbles.len() / 2);
        out.push(f << 4);
        for pair in nibbles.as_chunks::<2>().0 {
            out.push((pair[0] << 4) | pair[1]);
        }
        out
    }
}

/// Strict Yellow Paper Appendix C Hex-Prefix (`HP`) decoder.
fn yp_hp_decode(bytes: &[u8]) -> Result<(Vec<u8>, bool), String> {
    if bytes.is_empty() {
        return Err("empty HP compact path".into());
    }
    let hi = bytes[0] >> 4;
    let lo = bytes[0] & 0x0f;
    let is_leaf = match hi {
        0 | 1 => false,
        2 | 3 => true,
        _ => return Err(format!("invalid HP flag nibble {hi}")),
    };
    let is_odd = (hi & 1) == 1;
    let mut nibbles = Vec::with_capacity(bytes.len() * 2);
    if is_odd {
        nibbles.push(lo);
    } else if lo != 0 {
        return Err(format!("non-zero even HP padding nibble 0x{lo:x}"));
    }
    for &b in &bytes[1..] {
        nibbles.push(b >> 4);
        nibbles.push(b & 0x0f);
    }
    Ok((nibbles, is_leaf))
}

fn yp_bytes_to_nibbles(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(b >> 4);
        out.push(b & 0x0f);
    }
    out
}

/// Independently compute the exact Yellow Paper encoded RLP byte length of a storage leaf node
/// with `remaining_nibbles` remaining path nibbles and storage value `val_be`.
fn yp_storage_leaf_rlp_len(remaining_nibbles: usize, val_be: &[u8; 32]) -> usize {
    let dummy_nibbles = vec![0x01u8; remaining_nibbles];
    let hp = yp_hp_encode(&dummy_nibbles, true);
    let val_rlp = yp_rlp_encode_u256_be(val_be);
    yp_rlp_encode_list(&[yp_rlp_encode_bytes(&hp), yp_rlp_encode_bytes(&val_rlp)]).len()
}

/// Yellow Paper Appendix D `c(J, i)` recursive MPT node RLP encoder over arbitrary nibble-keyed
/// `(nibbles, value_bytes)` entries (supports arbitrary-length keys for KAT vectors as well as
/// fixed 64-nibble Ethereum hashed keys).
fn yp_mpt_encode_node(entries: &[(Vec<u8>, Vec<u8>)], depth: usize) -> Vec<u8> {
    debug_assert!(!entries.is_empty());
    if entries.len() == 1 {
        let (ref key, ref val) = entries[0];
        let hp = yp_hp_encode(&key[depth..], true);
        return yp_rlp_encode_list(&[yp_rlp_encode_bytes(&hp), yp_rlp_encode_bytes(val)]);
    }

    // Find longest common nibble prefix shared by ALL entries starting at `depth`.
    let first = &entries[0].0;
    let mut shared = first.len() - depth;
    for (k, _) in &entries[1..] {
        let max_cmp = shared.min(k.len() - depth);
        let mut matched = 0usize;
        while matched < max_cmp && k[depth + matched] == first[depth + matched] {
            matched += 1;
        }
        shared = matched;
        if shared == 0 {
            break;
        }
    }

    if shared > 0 {
        let next_depth = depth + shared;
        let child_rlp = yp_mpt_encode_node(entries, next_depth);
        let child_ref = yp_mpt_node_ref(&child_rlp);
        let hp = yp_hp_encode(&first[depth..next_depth], false);
        return yp_rlp_encode_list(&[yp_rlp_encode_bytes(&hp), child_ref]);
    }

    // Branch node: partition into 16 nibble buckets + optional terminal value at slot 16.
    let mut buckets: [Vec<(Vec<u8>, Vec<u8>)>; 16] = std::array::from_fn(|_| Vec::new());
    let mut branch_val: Option<Vec<u8>> = None;
    for (k, v) in entries {
        if k.len() == depth {
            branch_val = Some(v.clone());
        } else {
            buckets[k[depth] as usize].push((k.clone(), v.clone()));
        }
    }
    let mut items: Vec<Vec<u8>> = Vec::with_capacity(17);
    for bucket in &buckets {
        if bucket.is_empty() {
            items.push(vec![0x80]);
        } else {
            let child_rlp = yp_mpt_encode_node(bucket, depth + 1);
            items.push(yp_mpt_node_ref(&child_rlp));
        }
    }
    match branch_val {
        Some(v) => items.push(yp_rlp_encode_bytes(&v)),
        None => items.push(vec![0x80]),
    }
    yp_rlp_encode_list(&items)
}

/// Yellow Paper `n(J, i)` child reference rule: inline if `< 32` bytes, else RLP(Keccak-256).
fn yp_mpt_node_ref(node_rlp: &[u8]) -> Vec<u8> {
    if node_rlp.len() < 32 {
        node_rlp.to_vec()
    } else {
        yp_rlp_encode_bytes(&yp_keccak256(node_rlp))
    }
}

/// Compute canonical Yellow Paper MPT root over arbitrary byte-keyed entries.
fn yp_mpt_root_arbitrary(entries: &BTreeMap<Vec<u8>, Vec<u8>>) -> [u8; 32] {
    if entries.is_empty() {
        return YP_EMPTY_TRIE_ROOT;
    }
    let nib_entries: Vec<(Vec<u8>, Vec<u8>)> = entries
        .iter()
        .map(|(k, v)| (yp_bytes_to_nibbles(k), v.clone()))
        .collect();
    let root_rlp = yp_mpt_encode_node(&nib_entries, 0);
    yp_keccak256(&root_rlp)
}

/// Compute canonical Yellow Paper MPT root over 32-byte hashed Ethereum keys.
fn yp_mpt_root_h256(entries: &BTreeMap<[u8; 32], Vec<u8>>) -> [u8; 32] {
    if entries.is_empty() {
        return YP_EMPTY_TRIE_ROOT;
    }
    let nib_entries: Vec<(Vec<u8>, Vec<u8>)> = entries
        .iter()
        .map(|(k, v)| (yp_bytes_to_nibbles(k), v.clone()))
        .collect();
    let root_rlp = yp_mpt_encode_node(&nib_entries, 0);
    yp_keccak256(&root_rlp)
}

/// Standalone Yellow Paper MPT proof generator for 32-byte keys (used ONLY in pure-oracle
/// self-tests so Test 1 has zero dependency on `ethrexdb`!).
fn yp_build_mpt_proof_h256(
    entries: &BTreeMap<[u8; 32], Vec<u8>>,
    target_key: [u8; 32],
) -> Vec<Vec<u8>> {
    if entries.is_empty() {
        return Vec::new();
    }
    let nib_entries: Vec<(Vec<u8>, Vec<u8>)> = entries
        .iter()
        .map(|(k, v)| (yp_bytes_to_nibbles(k), v.clone()))
        .collect();
    let target_nibbles = yp_bytes_to_nibbles(&target_key);
    let mut proof = Vec::new();
    yp_collect_proof_nodes(&nib_entries, &target_nibbles, 0, true, &mut proof);
    proof
}

fn yp_collect_proof_nodes(
    entries: &[(Vec<u8>, Vec<u8>)],
    target: &[u8],
    depth: usize,
    is_root: bool,
    out: &mut Vec<Vec<u8>>,
) {
    let encoded = yp_mpt_encode_node(entries, depth);
    if is_root || encoded.len() >= 32 {
        out.push(encoded);
    }
    if entries.len() == 1 {
        return;
    }
    let first = &entries[0].0;
    let mut shared = first.len() - depth;
    for (k, _) in &entries[1..] {
        let max_cmp = shared.min(k.len() - depth);
        let mut matched = 0usize;
        while matched < max_cmp && k[depth + matched] == first[depth + matched] {
            matched += 1;
        }
        shared = matched;
        if shared == 0 {
            break;
        }
    }
    if shared > 0 {
        if target[depth..].starts_with(&first[depth..depth + shared]) {
            yp_collect_proof_nodes(entries, target, depth + shared, false, out);
        }
        return;
    }
    let nib = target[depth];
    let child_bucket: Vec<(Vec<u8>, Vec<u8>)> = entries
        .iter()
        .filter(|(k, _)| k[depth] == nib)
        .cloned()
        .collect();
    if !child_bucket.is_empty() {
        yp_collect_proof_nodes(&child_bucket, target, depth + 1, false, out);
    }
}

/// Exact cryptographic exclusion reason observed during canonical MPT proof verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExclusionReason {
    EmptyRoot,
    BranchEmptySlot,
    ExtensionDivergence,
    LeafKeyMismatch,
}

/// Detailed result of standalone Yellow Paper MPT proof verification.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ProofOutcome {
    Included(Vec<u8>),
    Excluded(ExclusionReason),
}

/// Validate COMPLETE Yellow Paper Appendix D canonical node structure for fixed-length 64-nibble
/// hashed-key tries (account trie & storage trie) BEFORE any traversal or early exclusion return.
///
/// Enforces:
/// - Root may be any length; non-root inline lists MUST be `< 32` bytes; non-root hashed proof
///   nodes MUST be `>= 32` bytes (enforced at hash-descent site).
/// - Branch nodes: 17 items, `depth_nibbles < 64`, slot 16 MUST be empty bytes (fixed 64-nibble
///   keys never terminate at a branch), `>= 2` non-empty children among slots `0..16`, and EVERY
///   visible child in `0..16` (even unvisited siblings on early exclusion!) MUST be empty bytes,
///   a 32-byte hash string, or an inline `< 32`-byte RLP list that recursively passes canonical
///   node validation at `depth_nibbles + 1`.
/// - Extension nodes: `!must_be_branch` (extension->extension & extension->leaf forbidden!),
///   non-empty HP path, `depth_nibbles + path.len() < 64`, child MUST be either a 32-byte hash
///   string or an inline `< 32`-byte canonical BRANCH node (`must_be_branch = true`).
/// - Leaf nodes: `!must_be_branch`, `depth_nibbles + path.len() == 64` exact termination, and
///   non-empty byte-string value.
fn yp_validate_canonical_mpt_node(
    item: &YpRlpItem,
    depth_nibbles: usize,
    is_root: bool,
    must_be_branch: bool,
) -> Result<(), String> {
    if !is_root && item.raw_len >= 32 {
        // Note: callers pass `is_root = true` only for root and `is_inline = true` for embedded
        // inline lists; hash-fetched proof nodes are validated via `yp_validate_hashed_node`.
        return Err(format!(
            "non-canonical inline child node >= 32 bytes ({} bytes)",
            item.raw_len
        ));
    }
    yp_validate_canonical_mpt_node_body(item, depth_nibbles, must_be_branch)
}

fn yp_validate_canonical_mpt_node_body(
    item: &YpRlpItem,
    depth_nibbles: usize,
    must_be_branch: bool,
) -> Result<(), String> {
    let YpRlpKind::List(ref items) = item.kind else {
        return Err("MPT node must be an RLP list".into());
    };
    match items.len() {
        2 => {
            if must_be_branch {
                return Err(
                    "non-canonical MPT composition: extension child must be a 17-item branch node"
                        .into(),
                );
            }
            let YpRlpKind::Bytes(ref hp_bytes) = items[0].kind else {
                return Err("leaf/extension path item must be RLP bytes".into());
            };
            let (path_nibbles, is_leaf) = yp_hp_decode(hp_bytes)?;
            if is_leaf {
                if depth_nibbles + path_nibbles.len() != 64 {
                    return Err(format!(
                        "non-canonical leaf nibble length: depth {depth_nibbles} + {} != 64",
                        path_nibbles.len()
                    ));
                }
                let YpRlpKind::Bytes(ref val) = items[1].kind else {
                    return Err("leaf value item must be RLP bytes".into());
                };
                if val.is_empty() {
                    return Err("non-canonical leaf with empty value".into());
                }
                Ok(())
            } else {
                if path_nibbles.is_empty() {
                    return Err("non-canonical extension node with empty path".into());
                }
                if depth_nibbles + path_nibbles.len() >= 64 {
                    return Err(format!(
                        "non-canonical extension reaches depth {} >= 64",
                        depth_nibbles + path_nibbles.len()
                    ));
                }
                match &items[1].kind {
                    YpRlpKind::Bytes(h) if h.len() == 32 => Ok(()),
                    YpRlpKind::Bytes(b) => Err(format!(
                        "non-canonical extension child bytes length {} (expected 32)",
                        b.len()
                    )),
                    YpRlpKind::List(_) => yp_validate_canonical_mpt_node(
                        &items[1],
                        depth_nibbles + path_nibbles.len(),
                        false,
                        true, // inline extension child MUST be a canonical branch!
                    ),
                }
            }
        }
        17 => {
            if depth_nibbles >= 64 {
                return Err(format!(
                    "non-canonical branch node at depth {depth_nibbles} >= 64"
                ));
            }
            match &items[16].kind {
                YpRlpKind::Bytes(v) if v.is_empty() => {}
                _ => {
                    return Err(
                        "non-canonical branch slot 16 must be empty for fixed 64-nibble keys"
                            .into(),
                    );
                }
            }
            let mut non_empty_children = 0usize;
            for (slot, child) in items[..16].iter().enumerate() {
                match &child.kind {
                    YpRlpKind::Bytes(b) if b.is_empty() => {}
                    YpRlpKind::Bytes(b) if b.len() == 32 => {
                        non_empty_children += 1;
                    }
                    YpRlpKind::Bytes(b) => {
                        return Err(format!(
                            "non-canonical branch child[{slot}] bytes length {} (expected 0 or 32)",
                            b.len()
                        ));
                    }
                    YpRlpKind::List(_) => {
                        non_empty_children += 1;
                        yp_validate_canonical_mpt_node(child, depth_nibbles + 1, false, false)?;
                    }
                }
            }
            if non_empty_children < 2 {
                return Err(format!(
                    "non-canonical branch with only {non_empty_children} non-empty child(ren) (must be >= 2)"
                ));
            }
            Ok(())
        }
        n => Err(format!(
            "invalid MPT node list length {n} (expected 2 or 17)"
        )),
    }
}

/// Independently verify a Yellow Paper MPT inclusion or non-inclusion proof against `expected_root`
/// for 32-byte hashed key `key_32`, enforcing complete canonicality of EVERY visible node.
fn yp_verify_mpt_proof_detailed(
    expected_root: [u8; 32],
    key_32: [u8; 32],
    proof_nodes: &[Vec<u8>],
) -> Result<ProofOutcome, String> {
    if expected_root == YP_EMPTY_TRIE_ROOT {
        if proof_nodes.is_empty() {
            return Ok(ProofOutcome::Excluded(ExclusionReason::EmptyRoot));
        }
        return Err(format!(
            "empty trie root must have 0 proof nodes, got {}",
            proof_nodes.len()
        ));
    }
    if proof_nodes.is_empty() {
        return Err("non-empty trie root cannot have empty proof".into());
    }

    let key_nibbles = yp_bytes_to_nibbles(&key_32);
    let mut key_pos = 0usize;
    let mut node_idx = 0usize;
    let mut seen_hashes: BTreeSet<[u8; 32]> = BTreeSet::new();

    // Verify root proof node hash matches `expected_root` (root is ALWAYS hashed even if < 32B).
    let root_hash = yp_keccak256(&proof_nodes[0]);
    if root_hash != expected_root {
        return Err(format!(
            "root proof node hash mismatch: expected {:x?}, got {:x?}",
            expected_root, root_hash
        ));
    }
    seen_hashes.insert(root_hash);

    let mut cur_item = yp_rlp_decode_exact(&proof_nodes[0])?;
    let mut must_be_branch = false;
    let mut cur_is_inline = false;

    loop {
        if cur_is_inline {
            yp_validate_canonical_mpt_node(&cur_item, key_pos, false, must_be_branch)?;
        } else {
            yp_validate_canonical_mpt_node_body(&cur_item, key_pos, must_be_branch)?;
        }

        let YpRlpKind::List(items) = cur_item.kind else {
            unreachable!("validated above as RLP list");
        };
        match items.len() {
            2 => {
                let YpRlpKind::Bytes(ref hp_bytes) = items[0].kind else {
                    unreachable!("validated above");
                };
                let (path_nibbles, is_leaf) = yp_hp_decode(hp_bytes)?;
                let remaining = &key_nibbles[key_pos..];
                if is_leaf {
                    if node_idx + 1 != proof_nodes.len() {
                        return Err(format!(
                            "trailing unused proof nodes after leaf: used {} of {}",
                            node_idx + 1,
                            proof_nodes.len()
                        ));
                    }
                    let YpRlpKind::Bytes(ref val) = items[1].kind else {
                        unreachable!("validated above");
                    };
                    if path_nibbles == remaining {
                        return Ok(ProofOutcome::Included(val.clone()));
                    } else {
                        return Ok(ProofOutcome::Excluded(ExclusionReason::LeafKeyMismatch));
                    }
                } else {
                    if !remaining.starts_with(&path_nibbles) {
                        if node_idx + 1 != proof_nodes.len() {
                            return Err(format!(
                                "trailing unused proof nodes after extension divergence: used {} of {}",
                                node_idx + 1,
                                proof_nodes.len()
                            ));
                        }
                        return Ok(ProofOutcome::Excluded(ExclusionReason::ExtensionDivergence));
                    }
                    key_pos += path_nibbles.len();
                    let (next_item, next_inline) =
                        yp_descend_child(&items[1], proof_nodes, &mut node_idx, &mut seen_hashes)?;
                    cur_item = next_item;
                    cur_is_inline = next_inline;
                    must_be_branch = true;
                }
            }
            17 => {
                let nib = key_nibbles[key_pos] as usize;
                key_pos += 1;
                match &items[nib].kind {
                    YpRlpKind::Bytes(b) if b.is_empty() => {
                        if node_idx + 1 != proof_nodes.len() {
                            return Err(format!(
                                "trailing unused proof nodes after empty branch slot: used {} of {}",
                                node_idx + 1,
                                proof_nodes.len()
                            ));
                        }
                        return Ok(ProofOutcome::Excluded(ExclusionReason::BranchEmptySlot));
                    }
                    _ => {
                        let (next_item, next_inline) = yp_descend_child(
                            &items[nib],
                            proof_nodes,
                            &mut node_idx,
                            &mut seen_hashes,
                        )?;
                        cur_item = next_item;
                        cur_is_inline = next_inline;
                        must_be_branch = false;
                    }
                }
            }
            _ => unreachable!("validated above as 2- or 17-item list"),
        }
    }
}

fn yp_descend_child(
    child_ref: &YpRlpItem,
    proof_nodes: &[Vec<u8>],
    node_idx: &mut usize,
    seen_hashes: &mut BTreeSet<[u8; 32]>,
) -> Result<(YpRlpItem, bool), String> {
    match &child_ref.kind {
        YpRlpKind::Bytes(hash_bytes) => {
            if hash_bytes.len() != 32 {
                return Err(format!(
                    "expected 32-byte child hash reference, got {} bytes",
                    hash_bytes.len()
                ));
            }
            *node_idx += 1;
            if *node_idx >= proof_nodes.len() {
                return Err(format!(
                    "truncated proof: needed node {} but proof has only {}",
                    *node_idx,
                    proof_nodes.len()
                ));
            }
            let next_raw = &proof_nodes[*node_idx];
            if next_raw.len() < 32 {
                return Err(format!(
                    "non-canonical hashed child node < 32 bytes ({} bytes)",
                    next_raw.len()
                ));
            }
            let actual_hash = yp_keccak256(next_raw);
            if actual_hash.as_slice() != hash_bytes.as_slice() {
                return Err(format!(
                    "proof node {} hash mismatch: expected {:x?}, got {:x?}",
                    *node_idx, hash_bytes, actual_hash
                ));
            }
            if !seen_hashes.insert(actual_hash) {
                return Err(format!(
                    "duplicate/cyclic proof node hash {:x?} at index {}",
                    actual_hash, *node_idx
                ));
            }
            Ok((yp_rlp_decode_exact(next_raw)?, false))
        }
        YpRlpKind::List(_) => {
            if child_ref.raw_len >= 32 {
                return Err(format!(
                    "non-canonical inline child node >= 32 bytes ({} bytes)",
                    child_ref.raw_len
                ));
            }
            Ok((child_ref.clone(), true))
        }
    }
}

// ============================================================================
// Standalone Yellow Paper World State Oracle (Database-Level FlatBlockUpdate)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct YpAccount {
    nonce: u64,
    balance_be: [u8; 32],
    code_hash: [u8; 32],
    storage: BTreeMap<[u8; 32], [u8; 32]>,
}

impl Default for YpAccount {
    fn default() -> Self {
        Self {
            nonce: 0,
            balance_be: [0u8; 32],
            code_hash: YP_EMPTY_CODE_HASH,
            storage: BTreeMap::new(),
        }
    }
}

impl YpAccount {
    fn storage_root(&self) -> [u8; 32] {
        if self.storage.is_empty() {
            return YP_EMPTY_TRIE_ROOT;
        }
        let entries: BTreeMap<[u8; 32], Vec<u8>> = self
            .storage
            .iter()
            .map(|(&slot, val_be)| (slot, yp_rlp_encode_u256_be(val_be)))
            .collect();
        yp_mpt_root_h256(&entries)
    }

    fn encode_rlp(&self) -> Vec<u8> {
        let storage_root = self.storage_root();
        yp_rlp_encode_list(&[
            yp_rlp_encode_u64(self.nonce),
            yp_rlp_encode_u256_be(&self.balance_be),
            yp_rlp_encode_bytes(&storage_root),
            yp_rlp_encode_bytes(&self.code_hash),
        ])
    }

    fn to_ethrexdb_state(&self) -> AccountState {
        AccountState {
            nonce: self.nonce,
            balance: U256::from_be_bytes(self.balance_be),
            storage_root: H256(self.storage_root()),
            code_hash: H256(self.code_hash),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct YpWorldState {
    accounts: BTreeMap<[u8; 32], YpAccount>,
}

impl YpWorldState {
    /// Apply a `FlatBlockUpdate` matching EthrexDB's exact database-level semantics:
    /// 1. Final account entry wins per `AccountHash` (`Some(None)` deletes account + storage;
    ///    `Some(Some(st))` sets account header; repeated entries in `update.accounts` resolve by
    ///    last entry, while storage clearing is governed independently by `wiped_storages`!).
    /// 2. `update.storage` chunks with empty slot slices are ignored; non-empty chunks for any
    ///    account not finally deleted are merged in order (last write per `SlotHash` wins, with
    ///    `U256::ZERO` normalized to `None`).
    /// 3. Wipe-only updates (`wiped_storages` with no account entry and no slot writes) targeting
    ///    an absent account preserve absence; storage-only updates with non-empty slot slices
    ///    targeting an absent account synthesize a default account (`AccountState::default()`).
    fn apply_flat_update(&mut self, update: &FlatBlockUpdate) {
        let mut final_accounts: BTreeMap<[u8; 32], Option<AccountState>> = BTreeMap::new();
        for &(acct_hash, state_opt) in &update.accounts {
            final_accounts.insert(acct_hash.0.0, state_opt);
        }

        let wiped_set: BTreeSet<[u8; 32]> = update.wiped_storages.iter().map(|a| a.0.0).collect();

        type MergedSlotMap = BTreeMap<[u8; 32], Option<[u8; 32]>>;
        let mut final_storage: BTreeMap<[u8; 32], MergedSlotMap> = BTreeMap::new();
        for (acct_hash, slots) in &update.storage {
            if slots.is_empty() {
                continue;
            }
            let key = acct_hash.0.0;
            if matches!(final_accounts.get(&key), Some(None)) {
                continue;
            }
            let per_acct = final_storage.entry(key).or_default();
            for &(slot_hash, val_opt) in slots {
                let norm = val_opt.filter(|v| !v.is_zero()).map(|v| v.0);
                per_acct.insert(slot_hash.0.0, norm);
            }
        }

        let mut all_touched: BTreeSet<[u8; 32]> = BTreeSet::new();
        all_touched.extend(final_accounts.keys().copied());
        all_touched.extend(wiped_set.iter().copied());
        all_touched.extend(final_storage.keys().copied());

        for key in all_touched {
            if matches!(final_accounts.get(&key), Some(None)) {
                self.accounts.remove(&key);
                continue;
            }
            let parent_exists = self.accounts.contains_key(&key);
            let is_wiped = wiped_set.contains(&key);
            let slot_writes = final_storage.remove(&key);
            let has_slot_writes = slot_writes.is_some();

            // Wipe-only update on an already-absent owner preserves absence.
            if !parent_exists && !final_accounts.contains_key(&key) && !has_slot_writes {
                continue;
            }

            let entry = self.accounts.entry(key).or_default();
            if let Some(Some(st)) = final_accounts.get(&key) {
                entry.nonce = st.nonce;
                entry.balance_be = st.balance.0;
                entry.code_hash = st.code_hash.0;
            }
            if is_wiped {
                entry.storage.clear();
            }
            if let Some(writes) = slot_writes {
                for (slot_key, val_opt) in writes {
                    match val_opt {
                        Some(v) => {
                            entry.storage.insert(slot_key, v);
                        }
                        None => {
                            entry.storage.remove(&slot_key);
                        }
                    }
                }
            }
        }
    }

    fn state_root(&self) -> H256 {
        let entries: BTreeMap<[u8; 32], Vec<u8>> = self
            .accounts
            .iter()
            .map(|(&k, acct)| (k, acct.encode_rlp()))
            .collect();
        H256(yp_mpt_root_h256(&entries))
    }

    fn storage_root(&self, acct: AccountHash) -> H256 {
        self.accounts
            .get(&acct.0.0)
            .map_or(H256(YP_EMPTY_TRIE_ROOT), |a| H256(a.storage_root()))
    }
}

// ============================================================================
// Deterministic Adversarial PRNG & Workload Generator
// ============================================================================

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_bytes32(&mut self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for chunk in out.as_chunks_mut::<8>().0 {
            chunk.copy_from_slice(&self.next_u64().to_be_bytes());
        }
        out
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn gen_bool(&mut self, num: usize, den: usize) -> bool {
        self.gen_range(den) < num
    }
}

/// Build an adversarial account-hash pool with deliberate shared-nibble prefix clusters
/// (1, 2, 3, and 4 shared nibbles -> forces D=1/2/3/4 splits, extensions, and merges) plus
/// 62-nibble colliding pairs and uniform random hashes.
fn build_adversarial_accounts(rng: &mut SplitMix64) -> Vec<AccountHash> {
    let mut out = Vec::with_capacity(48);
    // 16 accounts sharing nibble 0 = 0xA (with subclusters sharing 0xA3 and 0xA37 and 0xA37F).
    for i in 0u8..16 {
        let mut h = rng.next_bytes32();
        if i < 6 {
            h[0] = 0xA3;
            h[1] = 0x7F;
            h[2] = (i << 4) | (h[2] & 0x0f);
        } else if i < 11 {
            h[0] = 0xA3;
            h[1] = ((i - 4) << 4) | (h[1] & 0x0f);
        } else {
            h[0] = 0xA0 | ((i - 10) & 0x0f);
        }
        out.push(AccountHash(H256(h)));
    }
    // 8 accounts sharing 62-nibble prefix (differing only in last byte!) for ultra-deep extensions.
    let base = rng.next_bytes32();
    for i in 0u8..8 {
        let mut h = base;
        h[31] = (i << 4) | 0x05;
        out.push(AccountHash(H256(h)));
    }
    // 24 uniformly random accounts spanning all 16 root nibbles.
    for nib in 0u8..24 {
        let mut h = rng.next_bytes32();
        h[0] = ((nib & 0x0f) << 4) | (h[0] & 0x0f);
        out.push(AccountHash(H256(h)));
    }
    out
}

/// Build an adversarial storage-slot pool with shared-nibble prefix clusters + 62-nibble pairs
/// (stressing inline `< 32B` vs hashed `>= 32B` RLP leaf boundaries and D=1/2/3 storage splits).
fn build_adversarial_slots(rng: &mut SplitMix64) -> Vec<SlotHash> {
    let mut out = Vec::with_capacity(56);
    // 24 slots sharing nibble 0 = 0x5, with subclusters 0x5C and 0x5C9.
    for i in 0u8..24 {
        let mut h = rng.next_bytes32();
        if i < 8 {
            h[0] = 0x5C;
            h[1] = 0x90 | i;
        } else if i < 16 {
            h[0] = 0x5C;
            h[1] = ((i - 7) << 4) | (h[1] & 0x0f);
        } else {
            h[0] = 0x50 | ((i - 15) & 0x0f);
        }
        out.push(SlotHash(H256(h)));
    }
    // 8 slots sharing 62 nibbles (differing ONLY in last byte!).
    let base = rng.next_bytes32();
    for i in 0u8..8 {
        let mut h = base;
        h[31] = (i << 4) | 0x01;
        out.push(SlotHash(H256(h)));
    }
    // 24 slots spread across all 16 root nibbles.
    for i in 0u8..24 {
        let mut h = rng.next_bytes32();
        h[0] = ((i & 0x0f) << 4) | (h[0] & 0x0f);
        out.push(SlotHash(H256(h)));
    }
    out
}

/// Generate adversarial storage slot values hitting every RLP boundary:
/// `None` (delete), `Some(0)` (zero-normalized delete), `1`, `0x7f`, `0x80`, 27-byte (31B leaf),
/// 28-byte (32B leaf), 31-byte, and full 32-byte `U256::MAX`.
fn gen_adversarial_slot_value(rng: &mut SplitMix64) -> Option<U256> {
    match rng.gen_range(11) {
        0 | 1 => None,
        2 => Some(U256::ZERO),
        3 => Some(U256::from_u64(1)),
        4 => Some(U256::from_u64(0x7f)),
        5 => Some(U256::from_u64(0x80)),
        6 => Some(U256::from_u64(0x100)),
        7 => {
            let mut b = [0u8; 32];
            b[5] = 0x01;
            b[31] = (rng.next_u64() as u8) | 1;
            Some(U256::from_be_bytes(b))
        }
        8 => {
            let mut b = [0u8; 32];
            b[4] = 0x01;
            b[31] = (rng.next_u64() as u8) | 1;
            Some(U256::from_be_bytes(b))
        }
        9 => Some(U256::from_be_bytes([0xff; 32])),
        _ => {
            let mut b = rng.next_bytes32();
            b[31] |= 1;
            Some(U256::from_be_bytes(b))
        }
    }
}

fn gen_adversarial_account(rng: &mut SplitMix64) -> AccountState {
    let nonce = match rng.gen_range(6) {
        0 => 0,
        1 => 1,
        2 => 0x7f,
        3 => 0x80,
        4 => u64::MAX,
        _ => rng.next_u64() & 0xffff,
    };
    let balance = match rng.gen_range(6) {
        0 => U256::ZERO,
        1 => U256::from_u64(1),
        2 => U256::from_u64(0x7f),
        3 => U256::from_u64(0x80),
        4 => U256::from_be_bytes([0xff; 32]),
        _ => U256::from_be_bytes(rng.next_bytes32()),
    };
    let code_hash = if rng.gen_bool(1, 2) {
        EMPTY_KECCAK_HASH
    } else {
        H256(rng.next_bytes32())
    };
    AccountState {
        nonce,
        balance,
        storage_root: EMPTY_TRIE_HASH,
        code_hash,
    }
}

struct FuzzUniverse<'a> {
    accounts: &'a [AccountHash],
    slots: &'a [SlotHash],
}

type StorageDeltaVec = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;

/// Generate one deterministic adversarial `FlatBlockUpdate` returning `(update, exact_op_count)`
/// where `exact_op_count == accounts.len() + wiped_storages.len() + sum(slots.len())`.
fn gen_adversarial_block(
    rng: &mut SplitMix64,
    parent: BlockId,
    block_number: u64,
    salt: u64,
    universe: &FuzzUniverse<'_>,
    oracle: &YpWorldState,
    max_touched_accounts: usize,
) -> (FlatBlockUpdate, usize) {
    let mut accounts_out: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    let mut storage_out: StorageDeltaVec = Vec::new();
    let mut wiped_out: Vec<AccountHash> = Vec::new();

    let count = 1 + rng.gen_range(max_touched_accounts);
    let mut chosen: BTreeSet<usize> = BTreeSet::new();
    for _ in 0..count {
        let idx = rng.gen_range(universe.accounts.len());
        if !chosen.insert(idx) {
            continue;
        }
        let acct = universe.accounts[idx];
        let exists = oracle.accounts.contains_key(&acct.0.0);
        let action = rng.gen_range(10);

        if action == 0 && exists {
            // Full account deletion (`SELFDESTRUCT` / empty prune).
            accounts_out.push((acct, None));
            wiped_out.push(acct);
        } else if action == 1 && exists {
            // Full storage wipe + recreate (same block `SELFDESTRUCT` + `CREATE2` pattern!).
            wiped_out.push(acct);
            accounts_out.push((acct, Some(gen_adversarial_account(rng))));
            let n_new = rng.gen_range(5);
            let mut sm = Vec::with_capacity(n_new);
            for _ in 0..n_new {
                let s = universe.slots[rng.gen_range(universe.slots.len())];
                sm.push((s, gen_adversarial_slot_value(rng)));
            }
            if !sm.is_empty() {
                storage_out.push((acct, sm));
            }
        } else if action == 2 && exists {
            // Storage-only update (account header untouched, storage mutated!).
            let n_slots = 1 + rng.gen_range(6);
            let mut sm = Vec::with_capacity(n_slots);
            for _ in 0..n_slots {
                let s = universe.slots[rng.gen_range(universe.slots.len())];
                sm.push((s, gen_adversarial_slot_value(rng)));
            }
            storage_out.push((acct, sm));
        } else {
            // Create or update account + optional storage mutations (sometimes bursting 12 slots!).
            accounts_out.push((acct, Some(gen_adversarial_account(rng))));
            if rng.gen_bool(3, 4) {
                let n_slots = if rng.gen_bool(1, 5) {
                    8 + rng.gen_range(8)
                } else {
                    1 + rng.gen_range(5)
                };
                let mut sm = Vec::with_capacity(n_slots);
                for _ in 0..n_slots {
                    let s = universe.slots[rng.gen_range(universe.slots.len())];
                    sm.push((s, gen_adversarial_slot_value(rng)));
                }
                storage_out.push((acct, sm));
            }
        }
    }

    let ops = accounts_out.len()
        + wiped_out.len()
        + storage_out.iter().map(|(_, sm)| sm.len()).sum::<usize>();

    let mut hash_seed = Vec::with_capacity(48);
    hash_seed.extend_from_slice(&parent.hash.0);
    hash_seed.extend_from_slice(&block_number.to_be_bytes());
    hash_seed.extend_from_slice(&salt.to_be_bytes());
    let block_hash = H256(yp_keccak256(&hash_seed));

    (
        FlatBlockUpdate {
            parent,
            block_number,
            block_hash,
            accounts: accounts_out,
            storage: storage_out,
            wiped_storages: wiped_out,
        },
        ops,
    )
}

/// Assert 100% bit-for-bit equality between `ReadSnapshot` and `YpWorldState` across:
/// - `state_root()`
/// - every account in `accounts_pool` (existence, nonce, balance, storage_root, code_hash)
/// - every `(account, slot)` in `accounts_pool x slots_pool` (INCLUDING verifying `Ok(None)` for
///   absent owners so no phantom pre-delete/leaked storage can ever hide!)
fn assert_snapshot_matches_oracle(
    snap: &ReadSnapshot,
    oracle: &YpWorldState,
    accounts_pool: &[AccountHash],
    slots_pool: &[SlotHash],
    ctx: &str,
) {
    assert_eq!(
        snap.state_root(),
        oracle.state_root(),
        "[{ctx}] snapshot state_root mismatch vs Yellow Paper oracle"
    );
    for &acct in accounts_pool {
        let got_acct = snap.account(acct).expect("account");
        let exp_acct = oracle
            .accounts
            .get(&acct.0.0)
            .map(YpAccount::to_ethrexdb_state);
        assert_eq!(got_acct, exp_acct, "[{ctx}] account mismatch for {acct:?}");
        if let Some(exp) = oracle.accounts.get(&acct.0.0) {
            for &slot in slots_pool {
                let got_val = snap.storage(acct, slot).expect("storage");
                let exp_val = exp.storage.get(&slot.0.0).copied().map(U256::from_be_bytes);
                assert_eq!(
                    got_val, exp_val,
                    "[{ctx}] storage mismatch for ({acct:?}, {slot:?})"
                );
            }
        } else {
            // Absent owners MUST return `None` for ALL probed storage slots (no zombie storage!).
            for &slot in slots_pool {
                assert_eq!(
                    snap.storage(acct, slot).expect("storage absent owner"),
                    None,
                    "[{ctx}] absent owner {acct:?} leaked storage at {slot:?}"
                );
            }
        }
    }
}

/// Coverage tracker ensuring the proof matrix asserts positive witnesses across EVERY mandatory
/// owner/slot history, storage layout, exclusion reason, and persistence phase.
#[derive(Default, Debug)]
struct ProofCoverage {
    acct_included_existing: usize,
    acct_included_resurrected: usize,
    acct_excluded_deleted: usize,
    acct_excluded_never_existed: usize,
    stor_included_inline: usize,
    stor_included_colocated: usize,
    stor_included_merkletree: usize,
    stor_excluded_deleted_live_slot_surviving_owner: usize,
    stor_excluded_never_existed_nonempty: usize,
    stor_excluded_empty_root: usize,
    excl_empty_root: usize,
    excl_branch_empty_slot: usize,
    excl_extension_divergence: usize,
    excl_leaf_key_mismatch: usize,
    non_empty_root_proofs: usize,
    phases_seen: [usize; 7],
}

impl ProofCoverage {
    fn record_exclusion(&mut self, reason: ExclusionReason) {
        match reason {
            ExclusionReason::EmptyRoot => self.excl_empty_root += 1,
            ExclusionReason::BranchEmptySlot => self.excl_branch_empty_slot += 1,
            ExclusionReason::ExtensionDivergence => self.excl_extension_divergence += 1,
            ExclusionReason::LeafKeyMismatch => self.excl_leaf_key_mismatch += 1,
        }
    }
}

/// Independently verify `snap.get_proof_v6(acct, slots)` against `oracle` using ONLY our
/// standalone Yellow Paper Appendix B/C/D proof verifier, returning the exact account & per-slot
/// `ProofOutcome`s.
fn assert_get_proof_v6_verified_by_oracle(
    snap: &ReadSnapshot,
    oracle: &YpWorldState,
    acct: AccountHash,
    slots: &[SlotHash],
    ctx: &str,
) -> (ProofOutcome, Vec<(SlotHash, ProofOutcome)>) {
    let expected_state_root = oracle.state_root();
    assert_eq!(
        snap.state_root(),
        expected_state_root,
        "[{ctx}] snap.state_root() != oracle.state_root()"
    );
    let proof = snap.get_proof_v6(acct, slots).expect("get_proof_v6");
    let prepared = snap.prepare_proofs_v2().expect("prepare_proofs_v2");
    assert_prepared_matches(&prepared, &proof, slots, ctx);
    assert_proof_verified_by_oracle(&proof, oracle, acct, slots, ctx)
}

/// `prepared` returns `proof` byte for byte for the same request, alone and in a batch, and for
/// the same slots reversed and repeated.
fn assert_prepared_matches(
    prepared: &PreparedProofsV2,
    proof: &AccountProofV2,
    slots: &[SlotHash],
    ctx: &str,
) {
    let acct = proof.account;
    assert_eq!(
        &prepared.prove_account(acct, slots).expect("prove_account"),
        proof,
        "[{ctx}] prove_account differs from get_proof_v6"
    );
    let order: Vec<usize> = (0..slots.len()).rev().chain(0..slots.len()).collect();
    let repeated: Vec<SlotHash> = order.iter().map(|&i| slots[i]).collect();
    let batch = prepared
        .prove_many(&[(acct, &repeated), (acct, &[]), (acct, slots)])
        .expect("prove_many");
    assert_eq!(batch.len(), 3);
    assert_eq!(&batch[2], proof, "[{ctx}] prove_many differs");
    assert!(batch[1].storage_proofs.is_empty());
    for with_repeats in &batch[..2] {
        assert_eq!(with_repeats.account_proof, proof.account_proof, "[{ctx}]");
        assert_eq!(with_repeats.state, proof.state, "[{ctx}]");
    }
    assert_eq!(batch[0].storage_proofs.len(), order.len());
    for (got, &i) in batch[0].storage_proofs.iter().zip(&order) {
        assert_eq!(*got, proof.storage_proofs[i], "[{ctx}] repeated slot {i}");
    }
}

/// The production verifier reaches the same answer as the standalone one.
fn assert_production_verifier_agrees(
    root: H256,
    key: H256,
    proof: &[Vec<u8>],
    outcome: &ProofOutcome,
    ctx: &str,
) {
    let expected = match outcome {
        ProofOutcome::Included(rlp) => Some(rlp.clone()),
        ProofOutcome::Excluded(_) => None,
    };
    assert_eq!(
        verify_mpt_proof(root, &NibblePath::from_h256(&key), proof),
        Ok(expected),
        "[{ctx}] verify_mpt_proof disagrees for {key:?}"
    );
}

/// Verify `proof` of `(acct, slots)` against the state in `oracle`, sharing no trie code with
/// the prover.
fn assert_proof_verified_by_oracle(
    proof: &AccountProofV2,
    oracle: &YpWorldState,
    acct: AccountHash,
    slots: &[SlotHash],
    ctx: &str,
) -> (ProofOutcome, Vec<(SlotHash, ProofOutcome)>) {
    let expected_state_root = oracle.state_root();

    // 1. Independently verify account inclusion / non-inclusion proof against `expected_state_root`.
    let acct_outcome =
        yp_verify_mpt_proof_detailed(expected_state_root.0, acct.0.0, &proof.account_proof)
            .unwrap_or_else(|e| {
                panic!("[{ctx}] account proof verification failed for {acct:?}: {e}")
            });
    assert_production_verifier_agrees(
        expected_state_root,
        acct.0,
        &proof.account_proof,
        &acct_outcome,
        ctx,
    );

    let expected_acct = oracle.accounts.get(&acct.0.0);
    match expected_acct {
        Some(exp) => {
            let got_st = proof.state.unwrap_or_else(|| {
                panic!("[{ctx}] AccountProofV2.state is None for live {acct:?}")
            });
            assert_eq!(
                got_st,
                exp.to_ethrexdb_state(),
                "[{ctx}] AccountProofV2.state mismatch for {acct:?}"
            );
            assert_eq!(
                acct_outcome,
                ProofOutcome::Included(exp.encode_rlp()),
                "[{ctx}] verified account RLP mismatch for {acct:?}"
            );
        }
        None => {
            assert_eq!(
                proof.state, None,
                "[{ctx}] AccountProofV2.state must be None for absent {acct:?}"
            );
            assert!(
                matches!(acct_outcome, ProofOutcome::Excluded(_)),
                "[{ctx}] account proof for absent {acct:?} must prove non-inclusion, got {acct_outcome:?}"
            );
        }
    }

    // 2. Independently verify EVERY requested storage slot inclusion / non-inclusion proof against
    //    the oracle's `storage_root`.
    let expected_storage_root = oracle.storage_root(acct);
    assert_eq!(
        proof.storage_proofs.len(),
        slots.len(),
        "[{ctx}] storage_proofs length mismatch"
    );
    let mut slot_outcomes = Vec::with_capacity(slots.len());
    for (sp, &slot) in proof.storage_proofs.iter().zip(slots.iter()) {
        assert_eq!(
            sp.slot, slot,
            "[{ctx}] storage proof slot ordering mismatch"
        );
        let slot_outcome =
            yp_verify_mpt_proof_detailed(expected_storage_root.0, slot.0.0, &sp.proof)
                .unwrap_or_else(|e| {
                    panic!(
                        "[{ctx}] storage proof verification failed for ({acct:?}, {slot:?}): {e}"
                    )
                });
        assert_production_verifier_agrees(
            expected_storage_root,
            slot.0,
            &sp.proof,
            &slot_outcome,
            ctx,
        );
        let exp_val_be = expected_acct.and_then(|a| a.storage.get(&slot.0.0).copied());
        match exp_val_be {
            Some(v_be) => {
                assert_eq!(
                    sp.value,
                    U256::from_be_bytes(v_be),
                    "[{ctx}] StorageProofV2.value mismatch for ({acct:?}, {slot:?})"
                );
                let exp_rlp = yp_rlp_encode_u256_be(&v_be);
                assert_eq!(
                    slot_outcome,
                    ProofOutcome::Included(exp_rlp),
                    "[{ctx}] verified storage RLP mismatch for live slot ({acct:?}, {slot:?})"
                );
            }
            None => {
                assert_eq!(
                    sp.value,
                    U256::ZERO,
                    "[{ctx}] StorageProofV2.value must be ZERO for absent slot ({acct:?}, {slot:?})"
                );
                assert!(
                    matches!(slot_outcome, ProofOutcome::Excluded(_)),
                    "[{ctx}] storage proof for absent slot ({acct:?}, {slot:?}) must prove non-inclusion, got {slot_outcome:?}"
                );
            }
        }
        slot_outcomes.push((slot, slot_outcome));
    }
    (acct_outcome, slot_outcomes)
}

/// Commit a `FlatBlockUpdate` through `V2BlockCommitSession` streaming overlap, exercising
/// `submit_wave1_hints`, `submit_account_deltas`, `submit_storage_deltas_owned`,
/// `submit_contract_update`, `submit_contract_storage_overlap`, and **deliberate conflicting
/// speculative submissions** that are superseded by the final submission before `finish()`!
fn commit_via_v2_session(
    db: &Database,
    update: FlatBlockUpdate,
    rng: &mut SplitMix64,
) -> ethrexdb::V2CommitReceipt {
    let mut sess = db
        .begin_v2_block_session(update.parent, update.block_number, update.block_hash)
        .expect("begin_v2_block_session");

    // 1. Submit Wave-1 prefetch hints.
    let hint_handle = sess.prefetch_handle();
    let hint_accts: Vec<AccountHash> = update.accounts.iter().map(|(a, _)| *a).collect();
    let hint_slots: Vec<(AccountHash, SlotHash)> = update
        .storage
        .iter()
        .flat_map(|(a, sl)| sl.iter().map(move |(s, _)| (*a, *s)))
        .collect();
    hint_handle.submit_wave1_hints(hint_accts, hint_slots);

    // 2. Build merged final view for session streaming (handling repeated entries accurately).
    let wiped_set: BTreeSet<AccountHash> = update.wiped_storages.iter().copied().collect();
    let mut acct_map: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();
    for &(a, st) in &update.accounts {
        acct_map.insert(a, st);
    }
    let mut storage_map: BTreeMap<AccountHash, Vec<(SlotHash, Option<U256>)>> = BTreeMap::new();
    for (a, sl) in &update.storage {
        if !sl.is_empty() {
            storage_map.entry(*a).or_default().extend_from_slice(sl);
        }
    }

    // Stream account-only deltas.
    let eoa_deltas: Vec<(AccountHash, Option<AccountState>)> = acct_map
        .iter()
        .filter(|(a, _)| !storage_map.contains_key(a) && !wiped_set.contains(a))
        .map(|(&a, &st)| (a, st))
        .collect();
    if !eoa_deltas.is_empty() {
        sess.submit_account_deltas(&eoa_deltas);
    }

    // Stream contract updates with GENUINE conflicting speculative values superseded by the final
    // submission (never identical values!).
    for (&acct, slots) in &storage_map {
        let wiped = wiped_set.contains(&acct);
        if rng.gen_bool(1, 2) {
            let mut bogus_bytes = slots[0].1.unwrap_or(U256::from_u64(1)).0;
            bogus_bytes[31] ^= 0x5A;
            bogus_bytes[0] |= 0x01;
            let bogus_val = Some(U256::from_be_bytes(bogus_bytes));
            sess.submit_storage_deltas_owned(acct, vec![(slots[0].0, bogus_val)], wiped);
        }
        if let Some(&acct_state_opt) = acct_map.get(&acct) {
            sess.submit_contract_update(acct, acct_state_opt, slots, wiped);
        } else {
            sess.submit_contract_storage_overlap(acct, slots, wiped);
        }
    }

    // Also stream wiped-only accounts (e.g. deletes).
    for &acct in &wiped_set {
        if !storage_map.contains_key(&acct)
            && let Some(&acct_state_opt) = acct_map.get(&acct)
        {
            sess.submit_contract_update(acct, acct_state_opt, &[], true);
        }
    }

    sess.finish(update).expect("V2BlockCommitSession::finish")
}

/// Inspect the last branch node in a storage proof to verify whether the target slot's child slot
/// is encoded as an inline RLP list (`true`) or a 32-byte Keccak hash reference (`false`).
fn assert_storage_proof_leaf_is_inline(
    proof_nodes: &[Vec<u8>],
    slot: SlotHash,
    expected_inline: bool,
    expected_leaf_len: usize,
    ctx: &str,
) {
    assert!(
        !proof_nodes.is_empty(),
        "[{ctx}] expected non-empty storage proof"
    );
    let nibs = yp_bytes_to_nibbles(&slot.0.0);
    // Walk down to the 17-item branch at depth 62 (for our 62-nibble shared-prefix fixture).
    let mut depth = 0usize;
    let mut idx = 0usize;
    let mut cur = yp_rlp_decode_exact(&proof_nodes[0]).expect("decode root");
    loop {
        let YpRlpKind::List(items) = cur.kind else {
            panic!("[{ctx}] expected list node");
        };
        match items.len() {
            2 => {
                let YpRlpKind::Bytes(hp) = &items[0].kind else {
                    panic!("[{ctx}] expected hp bytes");
                };
                let (path, is_leaf) = yp_hp_decode(hp).expect("hp");
                assert!(!is_leaf, "[{ctx}] unexpectedly reached leaf before branch");
                depth += path.len();
                if let YpRlpKind::Bytes(_) = &items[1].kind {
                    idx += 1;
                    cur = yp_rlp_decode_exact(&proof_nodes[idx]).expect("decode child");
                } else {
                    cur = items[1].clone();
                }
            }
            17 => {
                let child = &items[nibs[depth] as usize];
                if expected_inline {
                    assert!(
                        matches!(child.kind, YpRlpKind::List(_)),
                        "[{ctx}] expected inline RLP list child at depth {depth}, got {child:?}"
                    );
                    assert_eq!(
                        child.raw_len, expected_leaf_len,
                        "[{ctx}] expected inline child raw_len {expected_leaf_len}"
                    );
                    assert_eq!(
                        idx + 1,
                        proof_nodes.len(),
                        "[{ctx}] inline leaf must NOT emit an extra hashed proof node"
                    );
                } else {
                    assert!(
                        matches!(&child.kind, YpRlpKind::Bytes(b) if b.len() == 32),
                        "[{ctx}] expected 32-byte hash reference at depth {depth}, got {child:?}"
                    );
                    assert_eq!(
                        idx + 2,
                        proof_nodes.len(),
                        "[{ctx}] hashed leaf must emit a separate proof node"
                    );
                    assert_eq!(
                        proof_nodes[idx + 1].len(),
                        expected_leaf_len,
                        "[{ctx}] expected hashed leaf raw_len {expected_leaf_len}"
                    );
                }
                return;
            }
            n => panic!("[{ctx}] unexpected node len {n}"),
        }
    }
}

// ============================================================================
// Test 1: 100% Standalone Yellow Paper KAT & Canonical Proof-Verifier Self-Tests
//         (ZERO calls to `ethrexdb`!)
// ============================================================================

#[test]
fn s6_oracle_yellow_paper_kat_and_proof_verifier_negative_tests() {
    // 1. Canonical empty trie & empty code hashes derived strictly from Keccak-256 (ZERO ethrexdb refs!).
    assert_eq!(yp_keccak256(&[0x80]), YP_EMPTY_TRIE_ROOT);
    assert_eq!(yp_keccak256(&[]), YP_EMPTY_CODE_HASH);
    assert_eq!(yp_mpt_root_arbitrary(&BTreeMap::new()), YP_EMPTY_TRIE_ROOT);

    // 2. Canonical RLP length boundaries: 0, 1 (<0x80 and >=0x80), 55, 56, 255, 256 (bytes & lists).
    assert_eq!(yp_rlp_encode_bytes(&[]), vec![0x80]);
    assert_eq!(yp_rlp_encode_bytes(&[0x00]), vec![0x00]);
    assert_eq!(yp_rlp_encode_bytes(&[0x7f]), vec![0x7f]);
    assert_eq!(yp_rlp_encode_bytes(&[0x80]), vec![0x81, 0x80]);
    let s55 = yp_rlp_encode_bytes(&[0xab; 55]);
    assert_eq!(s55[0], 0x80 + 55);
    assert_eq!(s55.len(), 56);
    assert_eq!(yp_rlp_decode_exact(&s55).unwrap().raw_len, 56);
    let s56 = yp_rlp_encode_bytes(&[0xab; 56]);
    assert_eq!(&s56[..2], &[0xb8, 56]);
    assert_eq!(s56.len(), 58);
    assert_eq!(yp_rlp_decode_exact(&s56).unwrap().raw_len, 58);
    let s255 = yp_rlp_encode_bytes(&[0xcd; 255]);
    assert_eq!(&s255[..2], &[0xb8, 255]);
    assert_eq!(yp_rlp_decode_exact(&s255).unwrap().raw_len, 257);
    let s256 = yp_rlp_encode_bytes(&[0xcd; 256]);
    assert_eq!(&s256[..3], &[0xb9, 0x01, 0x00]);
    assert_eq!(yp_rlp_decode_exact(&s256).unwrap().raw_len, 259);

    let l55 = yp_rlp_encode_list(&vec![vec![0x01]; 55]);
    assert_eq!(l55[0], 0xc0 + 55);
    assert_eq!(yp_rlp_decode_exact(&l55).unwrap().raw_len, 56);
    let l56 = yp_rlp_encode_list(&vec![vec![0x01]; 56]);
    assert_eq!(&l56[..2], &[0xf8, 56]);
    assert_eq!(yp_rlp_decode_exact(&l56).unwrap().raw_len, 58);
    let l255 = yp_rlp_encode_list(&vec![vec![0x01]; 255]);
    assert_eq!(&l255[..2], &[0xf8, 255]);
    assert_eq!(yp_rlp_decode_exact(&l255).unwrap().raw_len, 257);
    let l256 = yp_rlp_encode_list(&vec![vec![0x01]; 256]);
    assert_eq!(&l256[..3], &[0xf9, 0x01, 0x00]);
    assert_eq!(yp_rlp_decode_exact(&l256).unwrap().raw_len, 259);

    // Non-canonical RLP & non-minimal scalar rejections + recursion depth guard.
    assert!(yp_rlp_decode_exact(&[0x81, 0x05]).is_err()); // over-encoded < 0x80 byte
    assert!(yp_rlp_decode_exact(&[0xb8, 0x03, 1, 2, 3]).is_err()); // long len for <=55
    assert!(yp_rlp_decode_exact(&[0xb9, 0x00, 0x38]).is_err()); // leading zero in len
    assert!(yp_rlp_decode_exact(&[0xf8, 0x01, 0x01]).is_err()); // long list len <=55
    assert!(yp_rlp_decode_exact(&[0x80, 0x00]).is_err()); // trailing byte
    assert!(yp_rlp_decode_u256_be(&[0x00]).is_err()); // non-minimal zero scalar
    assert!(yp_rlp_decode_u256_be(&[0x82, 0x00, 0x01]).is_err()); // leading zero scalar
    assert_eq!(yp_rlp_decode_u256_be(&[0x80]).unwrap(), [0u8; 32]);
    // Deeply nested list (> MAX_RLP_DEPTH) rejected cleanly without stack overflow.
    let mut deep = vec![0xc0u8];
    for _ in 0..=MAX_RLP_DEPTH + 4 {
        deep = yp_rlp_encode_list(&[deep]);
    }
    assert!(yp_rlp_decode_exact(&deep).is_err());

    // 3. All 4 Hex-Prefix flags + invalid HP rejection KATs.
    assert_eq!(yp_hp_encode(&[1, 2, 3, 4], false), vec![0x00, 0x12, 0x34]);
    assert_eq!(yp_hp_encode(&[1, 2, 3], false), vec![0x11, 0x23]);
    assert_eq!(yp_hp_encode(&[1, 2, 3, 4], true), vec![0x20, 0x12, 0x34]);
    assert_eq!(yp_hp_encode(&[1, 2, 3], true), vec![0x31, 0x23]);
    assert_eq!(
        yp_hp_decode(&[0x00, 0x12, 0x34]).unwrap(),
        (vec![1, 2, 3, 4], false)
    );
    assert_eq!(yp_hp_decode(&[0x11, 0x23]).unwrap(), (vec![1, 2, 3], false));
    assert_eq!(
        yp_hp_decode(&[0x20, 0x12, 0x34]).unwrap(),
        (vec![1, 2, 3, 4], true)
    );
    assert_eq!(yp_hp_decode(&[0x31, 0x23]).unwrap(), (vec![1, 2, 3], true));
    assert!(yp_hp_decode(&[]).is_err());
    assert!(yp_hp_decode(&[0x01, 0x12]).is_err()); // non-zero even ext pad
    assert!(yp_hp_decode(&[0x2f, 0x12]).is_err()); // non-zero even leaf pad
    assert!(yp_hp_decode(&[0x40, 0x12]).is_err()); // invalid flag nibble >= 4

    // 4. Official Ethereum Yellow Paper / go-ethereum puppy/coin/stallion KAT vector!
    let mut puppy = BTreeMap::new();
    puppy.insert(b"do".to_vec(), b"verb".to_vec());
    puppy.insert(b"dog".to_vec(), b"puppy".to_vec());
    puppy.insert(b"doge".to_vec(), b"coin".to_vec());
    puppy.insert(b"horse".to_vec(), b"stallion".to_vec());
    let expected_puppy_root: [u8; 32] = [
        0x59, 0x91, 0xbb, 0x8c, 0x65, 0x14, 0x14, 0x8a, 0x29, 0xdb, 0x67, 0x6a, 0x14, 0xac, 0x50,
        0x6c, 0xd2, 0xcd, 0x57, 0x75, 0xac, 0xe6, 0x3c, 0x30, 0xa4, 0xfe, 0x45, 0x77, 0x15, 0xe9,
        0xac, 0x84,
    ];
    assert_eq!(yp_mpt_root_arbitrary(&puppy), expected_puppy_root);

    // 5. Non-empty trie whose root RLP is `< 32` bytes MUST still hash the root to Keccak-256!
    let mut tiny = BTreeMap::new();
    tiny.insert(b"a".to_vec(), b"b".to_vec());
    let tiny_leaf_rlp = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&yp_bytes_to_nibbles(b"a"), true)),
        yp_rlp_encode_bytes(b"b"),
    ]);
    assert!(tiny_leaf_rlp.len() < 32);
    assert_eq!(yp_mpt_root_arbitrary(&tiny), yp_keccak256(&tiny_leaf_rlp));

    // 6. Exact 31B inline vs 32B hashed child encoding boundary check on pure oracle!
    let mut v31 = [0u8; 32];
    v31[5] = 0x01;
    let mut v32 = [0u8; 32];
    v32[4] = 0x01;
    assert_eq!(yp_storage_leaf_rlp_len(1, &v31), 31);
    assert_eq!(yp_storage_leaf_rlp_len(1, &v32), 32);
    let leaf31 = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&[0x05], true)),
        yp_rlp_encode_bytes(&yp_rlp_encode_u256_be(&v31)),
    ]);
    let leaf32 = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&[0x05], true)),
        yp_rlp_encode_bytes(&yp_rlp_encode_u256_be(&v32)),
    ]);
    assert_eq!(leaf31.len(), 31);
    assert_eq!(leaf32.len(), 32);
    assert_eq!(yp_mpt_node_ref(&leaf31), leaf31); // raw inline RLP list
    assert_eq!(
        yp_mpt_node_ref(&leaf32),
        yp_rlp_encode_bytes(&yp_keccak256(&leaf32))
    ); // 32B hash

    // 7. 100% standalone proof-verifier positive tests (Inclusion + all 4 ExclusionReasons).
    assert_eq!(
        yp_verify_mpt_proof_detailed(YP_EMPTY_TRIE_ROOT, [0x11; 32], &[]).unwrap(),
        ProofOutcome::Excluded(ExclusionReason::EmptyRoot)
    );
    let mut k1 = [0xAAu8; 32];
    let mut k2 = [0xAAu8; 32];
    k1[31] = 0x10; // shares 62 nibbles (0xAA..AA), diverges at nibble 62 (1 vs 2)
    k2[31] = 0x20;
    let mut entries = BTreeMap::new();
    entries.insert(k1, yp_rlp_encode_u256_be(&v31)); // 31B inline child!
    entries.insert(k2, yp_rlp_encode_u256_be(&v32)); // 32B hashed child!
    let root = yp_mpt_root_h256(&entries);

    // Inclusion (inline child & hashed child).
    let p_k1 = yp_build_mpt_proof_h256(&entries, k1);
    let p_k2 = yp_build_mpt_proof_h256(&entries, k2);
    assert_eq!(
        yp_verify_mpt_proof_detailed(root, k1, &p_k1).unwrap(),
        ProofOutcome::Included(yp_rlp_encode_u256_be(&v31))
    );
    assert_eq!(
        yp_verify_mpt_proof_detailed(root, k2, &p_k2).unwrap(),
        ProofOutcome::Included(yp_rlp_encode_u256_be(&v32))
    );

    // Exclusion 1: ExtensionDivergence (diverges at nibble 0 from 0xAA.. extension).
    let k_ext_miss = [0xBBu8; 32];
    let p_ext_miss = yp_build_mpt_proof_h256(&entries, k_ext_miss);
    assert_eq!(
        yp_verify_mpt_proof_detailed(root, k_ext_miss, &p_ext_miss).unwrap(),
        ProofOutcome::Excluded(ExclusionReason::ExtensionDivergence)
    );

    // Exclusion 2: BranchEmptySlot (matches 62 nibbles, hits empty slot 3 at depth 62).
    let mut k_branch_miss = [0xAAu8; 32];
    k_branch_miss[31] = 0x30;
    let p_branch_miss = yp_build_mpt_proof_h256(&entries, k_branch_miss);
    assert_eq!(
        yp_verify_mpt_proof_detailed(root, k_branch_miss, &p_branch_miss).unwrap(),
        ProofOutcome::Excluded(ExclusionReason::BranchEmptySlot)
    );

    // Exclusion 3: LeafKeyMismatch (matches 63 nibbles -> lands on k2 leaf, last nibble differs).
    let mut k_leaf_miss = k2;
    k_leaf_miss[31] = 0x2F;
    let p_leaf_miss = yp_build_mpt_proof_h256(&entries, k_leaf_miss);
    assert_eq!(
        yp_verify_mpt_proof_detailed(root, k_leaf_miss, &p_leaf_miss).unwrap(),
        ProofOutcome::Excluded(ExclusionReason::LeafKeyMismatch)
    );

    // 8. Standalone proof-verifier negative & structural canonicality rejection tests!
    let mut bad_root = root;
    bad_root[0] ^= 0x01;
    assert!(yp_verify_mpt_proof_detailed(bad_root, k1, &p_k1).is_err()); // wrong root
    let mut flipped = p_k1.clone();
    flipped[0][0] ^= 0x01;
    assert!(yp_verify_mpt_proof_detailed(root, k1, &flipped).is_err()); // bit-flipped node
    assert!(yp_verify_mpt_proof_detailed(root, k1, &[]).is_err()); // empty proof on non-empty root
    assert!(yp_verify_mpt_proof_detailed(YP_EMPTY_TRIE_ROOT, k1, &p_k1).is_err()); // non-empty on empty root
    assert!(yp_verify_mpt_proof_detailed(root, k2, &p_k2[..p_k2.len() - 1]).is_err()); // truncated
    let mut trailing = p_k1.clone();
    trailing.push(vec![0xc0]);
    assert!(yp_verify_mpt_proof_detailed(root, k1, &trailing).is_err()); // trailing node
    let mut duplicate = p_k1.clone();
    duplicate.push(p_k1[0].clone());
    assert!(yp_verify_mpt_proof_detailed(root, k1, &duplicate).is_err()); // duplicate node

    // Structural rejection A: non-canonical 1-child branch (must be collapsed!).
    let mut bad_branch_items = vec![vec![0x80]; 17];
    bad_branch_items[0] = yp_rlp_encode_bytes(&[0x11; 32]);
    let bad_branch = yp_rlp_encode_list(&bad_branch_items);
    let err_a = yp_verify_mpt_proof_detailed(yp_keccak256(&bad_branch), [0x20; 32], &[bad_branch])
        .unwrap_err();
    assert!(
        err_a.contains("non-canonical branch with only 1"),
        "unexpected err_a: {err_a}"
    );

    // Structural rejection B: branch with non-empty slot 16 on fixed 64-nibble key.
    let mut bad_val_branch_items = vec![vec![0x80]; 17];
    bad_val_branch_items[0] = yp_rlp_encode_bytes(&[0x11; 32]);
    bad_val_branch_items[1] = yp_rlp_encode_bytes(&[0x22; 32]);
    bad_val_branch_items[16] = yp_rlp_encode_bytes(b"illegal-terminal");
    let bad_val_branch = yp_rlp_encode_list(&bad_val_branch_items);
    let err_b =
        yp_verify_mpt_proof_detailed(yp_keccak256(&bad_val_branch), [0x30; 32], &[bad_val_branch])
            .unwrap_err();
    assert!(
        err_b.contains("branch slot 16 must be empty"),
        "unexpected err_b: {err_b}"
    );

    // Structural rejection C: extension pointing to a leaf (must point to a 17-item branch!).
    let illegal_leaf = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&[0x01; 62], true)),
        yp_rlp_encode_bytes(&[0x99; 4]),
    ]);
    assert!(illegal_leaf.len() >= 32);
    let ext_to_leaf = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&[0x0a, 0x0a], false)),
        yp_rlp_encode_bytes(&yp_keccak256(&illegal_leaf)),
    ]);
    let err_c = yp_verify_mpt_proof_detailed(
        yp_keccak256(&ext_to_leaf),
        [0xaa; 32],
        &[ext_to_leaf, illegal_leaf],
    )
    .unwrap_err();
    assert!(
        err_c.contains("extension child must be a 17-item branch"),
        "unexpected err_c: {err_c}"
    );

    // Structural rejection D: leaf with wrong nibble length (62 != 64).
    let short_leaf = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&[0x0a; 62], true)),
        yp_rlp_encode_bytes(b"val"),
    ]);
    let err_d = yp_verify_mpt_proof_detailed(yp_keccak256(&short_leaf), [0xaa; 32], &[short_leaf])
        .unwrap_err();
    assert!(
        err_d.contains("non-canonical leaf nibble length"),
        "unexpected err_d: {err_d}"
    );

    // Structural rejection E: oversized inline child (>= 32 bytes embedded directly as list) at
    // EXACT depth 62 (so `leaf32` satisfies the 64-nibble rule: 62 + 1 + 1 == 64 — ONLY the inline
    // size bound `>= 32` is violated!).
    let mut oversize_branch_items = vec![vec![0x80]; 17];
    oversize_branch_items[0] = yp_rlp_encode_bytes(&[0x11; 32]);
    oversize_branch_items[1] = leaf32.clone(); // 32 bytes MUST be hashed, NOT inline!
    let oversize_branch = yp_rlp_encode_list(&oversize_branch_items);
    let ext_to_oversize = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&[0x0a; 62], false)),
        yp_rlp_encode_bytes(&yp_keccak256(&oversize_branch)),
    ]);
    let mut k_miss_depth62 = [0xaa; 32];
    k_miss_depth62[31] = 0x30; // hits empty slot 3 at depth 62 (early exclusion must still validate sibling!)
    let err_e = yp_verify_mpt_proof_detailed(
        yp_keccak256(&ext_to_oversize),
        k_miss_depth62,
        &[ext_to_oversize, oversize_branch],
    )
    .unwrap_err();
    assert!(
        err_e.contains("inline child node >= 32 bytes"),
        "unexpected err_e: {err_e}"
    );

    // Structural rejection F: undersized hashed child (< 32 bytes referenced by hash) at EXACT
    // depth 62 (so `leaf31` satisfies 62 + 1 + 1 == 64 — ONLY the `< 32` hashed rule is violated!).
    let mut under_branch_items = vec![vec![0x80]; 17];
    under_branch_items[0] = yp_rlp_encode_bytes(&[0x11; 32]);
    under_branch_items[1] = yp_rlp_encode_bytes(&yp_keccak256(&leaf31)); // 31B MUST be inline!
    let under_branch = yp_rlp_encode_list(&under_branch_items);
    let ext_to_under = yp_rlp_encode_list(&[
        yp_rlp_encode_bytes(&yp_hp_encode(&[0x0a; 62], false)),
        yp_rlp_encode_bytes(&yp_keccak256(&under_branch)),
    ]);
    let mut k_hit_under = [0xaa; 32];
    k_hit_under[31] = 0x15;
    let err_f = yp_verify_mpt_proof_detailed(
        yp_keccak256(&ext_to_under),
        k_hit_under,
        &[ext_to_under, under_branch, leaf31],
    )
    .unwrap_err();
    assert!(
        err_f.contains("hashed child node < 32 bytes"),
        "unexpected err_f: {err_f}"
    );
}

// ============================================================================
// Test 2: Inline Merkle v2 + V2BlockCommitSession Streaming + FlatBlockUpdate
//         Edge Cases + Exact 31B<->32B Transitions + Deterministic D=1/2/3
//         Anchor Splits/Collapses & StorageAnchorLoc + >= 2,500 Adversarial Ops
// ============================================================================

#[test]
fn s6_diff_fuzz_inline_merkle_v2_sessions_splits_wipes_and_rlp_boundaries() {
    let mut total_ops = 0usize;
    let mut session_blocks = 0usize;
    let mut direct_blocks = 0usize;
    let mut total_spec_work = 0u64;

    // ------------------------------------------------------------------------
    // Part A: Dedicated deterministic fixtures:
    //   1) Exact `FlatBlockUpdate` semantic edge-case parity across direct commit,
    //      `V2BlockCommitSession`, AND `StateBranch`!
    //   2) Exact same-key `31B -> 32B -> 31B` inline-RLP boundary transitions
    //      (both 1-nibble and 2-nibble remaining leaf paths)!
    //   3) Deterministic `D=1 -> D=2 -> D=3` storage & account anchor splits and
    //      full collapse verifying `StorageAnchorLoc` (`Inline -> CoLocated ->
    //      MerkleTree -> CoLocated -> Inline -> Unknown`)!
    // ------------------------------------------------------------------------
    {
        let dir = tempfile::tempdir().unwrap();
        let dat = dir.path().join("s6_deterministic_fixtures.dat");
        let cfg = Config {
            cache_bytes: 16 * 1024 * 1024,
            checkpoint_lag: Some(8),
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Config::default()
        };
        let genesis = BlockId {
            number: 0,
            hash: H256([0xD0; 32]),
            state_root: EMPTY_TRIE_HASH,
        };
        let store = Arc::new(PosixFileStore::create_new(&dat).unwrap());
        let db = Database::create_v6(store, cfg, genesis).unwrap();
        let mut oracle = YpWorldState::default();
        let mut parent = db.head_block();
        let mut rng = SplitMix64::new(0x56_DE7E_0001);
        let mut blk = 0u64;

        // --- Fixture 1: Exact `FlatBlockUpdate` edge-case parity ---
        assert_eq!(H256(YP_EMPTY_TRIE_ROOT), EMPTY_TRIE_HASH);
        assert_eq!(H256(YP_EMPTY_CODE_HASH), EMPTY_KECCAK_HASH);
        let a_stor_only_nonzero = AccountHash(H256(yp_keccak256(b"edge-stor-only-nz")));
        let a_stor_only_zero = AccountHash(H256(yp_keccak256(b"edge-stor-only-zero")));
        let a_wipe_absent = AccountHash(H256(yp_keccak256(b"edge-wipe-absent")));
        let a_empty_explicit = AccountHash(H256(yp_keccak256(b"edge-empty-explicit")));
        let a_repeat_del_put = AccountHash(H256(yp_keccak256(b"edge-repeat-del-put")));
        let a_repeat_put_del = AccountHash(H256(yp_keccak256(b"edge-repeat-put-del")));
        let s_e1 = SlotHash(H256(yp_keccak256(b"edge-slot-1")));
        let s_e2 = SlotHash(H256(yp_keccak256(b"edge-slot-2")));
        let s_keep = SlotHash(H256(yp_keccak256(b"edge-slot-keep-untouched")));

        // Seed `a_repeat_del_put` (with BOTH `s_e1` and untouched `s_keep`) and `a_repeat_put_del`
        // with live storage first!
        blk += 1;
        let seed_edge = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(&blk.to_be_bytes())),
            accounts: vec![
                (
                    a_repeat_del_put,
                    Some(AccountState {
                        nonce: 7,
                        balance: U256::from_u64(700),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ),
                (
                    a_repeat_put_del,
                    Some(AccountState {
                        nonce: 9,
                        balance: U256::from_u64(900),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ),
            ],
            storage: vec![
                (
                    a_repeat_del_put,
                    vec![
                        (s_e1, Some(U256::from_u64(42))),
                        (s_keep, Some(U256::from_u64(777))),
                    ],
                ),
                (a_repeat_put_del, vec![(s_e1, Some(U256::from_u64(99)))]),
            ],
            wiped_storages: Vec::new(),
        };
        oracle.apply_flat_update(&seed_edge);
        parent = db.commit_flat_v2(seed_edge).unwrap().visible.block;
        assert_eq!(parent.state_root, oracle.state_root());
        total_ops += 5;

        // Build adversarial edge-case update testing ALL 5 subtle `FlatBlockUpdate` rules at once!
        blk += 1;
        let edge_update = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(&blk.to_be_bytes())),
            accounts: vec![
                // Explicit empty account put (database preserves it verbatim).
                (a_empty_explicit, Some(AccountState::default())),
                // Repeated account entries: delete followed by put (NO wipe -> untouched `s_keep`
                // MUST be preserved!).
                (a_repeat_del_put, None),
                (
                    a_repeat_del_put,
                    Some(AccountState {
                        nonce: 8,
                        balance: U256::from_u64(800),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ),
                // Repeated account entries: put followed by delete (final delete wins!).
                (
                    a_repeat_put_del,
                    Some(AccountState {
                        nonce: 10,
                        balance: U256::from_u64(1000),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ),
                (a_repeat_put_del, None),
            ],
            storage: vec![
                // Storage-only non-zero write on previously absent owner -> creates default account!
                (a_stor_only_nonzero, vec![(s_e1, Some(U256::from_u64(123)))]),
                // Storage-only zero-slot write on previously absent owner -> creates default account!
                (a_stor_only_zero, vec![(s_e1, None)]),
                // Duplicate slot writes across TWO chunks for same owner (last write wins!).
                (
                    a_repeat_del_put,
                    vec![
                        (s_e2, Some(U256::from_u64(111))),
                        (s_e2, Some(U256::from_u64(222))),
                    ],
                ),
                (
                    a_repeat_del_put,
                    vec![(s_e2, Some(U256::from_u64(333))), (s_e1, Some(U256::ZERO))],
                ),
                // Storage write on finally-deleted account must be ignored!
                (a_repeat_put_del, vec![(s_e2, Some(U256::from_u64(555)))]),
            ],
            // Wipe-only on absent owner must preserve absence!
            wiped_storages: vec![a_wipe_absent],
        };

        let edge_accts = [
            a_stor_only_nonzero,
            a_stor_only_zero,
            a_wipe_absent,
            a_empty_explicit,
            a_repeat_del_put,
            a_repeat_put_del,
        ];
        let edge_slots = [s_e1, s_e2, s_keep];
        let mut edge_oracle = oracle.clone();
        edge_oracle.apply_flat_update(&edge_update);

        // Path 1: Execute `edge_update` on a private `StateBranch`!
        let edge_branch = db
            .begin_branch(At::Head, BranchLimits::default())
            .unwrap()
            .apply(&edge_update)
            .unwrap();
        assert_eq!(edge_branch.state_root(), edge_oracle.state_root());
        assert_snapshot_matches_oracle(
            edge_branch.snapshot(),
            &edge_oracle,
            &edge_accts,
            &edge_slots,
            "edge-case-branch",
        );
        assert_eq!(
            edge_branch
                .snapshot()
                .storage(a_repeat_del_put, s_keep)
                .unwrap(),
            Some(U256::from_u64(777)),
            "branch: untouched prior slot s_keep must survive delete-then-put without wipe"
        );
        drop(edge_branch);

        // Path 2: Execute IDENTICAL `edge_update` via DIRECT `commit_flat_v2`, verify bit-for-bit
        // parity + `s_keep` preservation, then `rollback(1)` back to identical `parent`!
        let direct_rec = db
            .commit_flat_v2(edge_update.clone())
            .expect("edge direct commit_flat_v2");
        assert_eq!(
            direct_rec.visible.block.state_root,
            edge_oracle.state_root()
        );
        {
            let snap = db.begin_read(At::Head).unwrap();
            assert_snapshot_matches_oracle(
                &snap,
                &edge_oracle,
                &edge_accts,
                &edge_slots,
                "edge-case-direct",
            );
            assert_eq!(
                snap.storage(a_repeat_del_put, s_keep).unwrap(),
                Some(U256::from_u64(777)),
                "direct: untouched prior slot s_keep must survive delete-then-put without wipe"
            );
        }
        assert_eq!(db.rollback(1).unwrap(), parent);

        // Path 3: Execute IDENTICAL `edge_update` via `V2BlockCommitSession` (with deliberate
        // conflicting speculative value superseded by final commit)!
        let edge_ops = edge_update.accounts.len()
            + edge_update.wiped_storages.len()
            + edge_update
                .storage
                .iter()
                .map(|(_, s)| s.len())
                .sum::<usize>();
        oracle = edge_oracle;
        parent = commit_via_v2_session(&db, edge_update, &mut rng)
            .visible
            .block;
        assert_eq!(parent.state_root, oracle.state_root());
        {
            let snap = db.begin_read(At::Head).unwrap();
            assert_snapshot_matches_oracle(
                &snap,
                &oracle,
                &edge_accts,
                &edge_slots,
                "edge-case-session",
            );
            assert_eq!(
                snap.storage(a_repeat_del_put, s_keep).unwrap(),
                Some(U256::from_u64(777)),
                "session: untouched prior slot s_keep must survive delete-then-put without wipe"
            );
            assert!(snap.account(a_wipe_absent).unwrap().is_none());
            assert!(snap.account(a_stor_only_nonzero).unwrap().is_some());
            assert!(snap.account(a_stor_only_zero).unwrap().is_some());
            assert!(snap.account(a_empty_explicit).unwrap().is_some());
        }
        total_ops += edge_ops;

        // --- Fixture 2: Exact SAME-KEY `31B -> 32B -> 31B` inline-RLP boundary transition! ---
        let bnd_acct = AccountHash(H256(yp_keccak256(b"boundary-31-32-acct")));
        let mut s_1nib_target = [0xAAu8; 32];
        let mut s_1nib_sib = [0xAAu8; 32];
        s_1nib_target[31] = 0x15; // depth 62 branch -> 1 remaining nibble (0x5)
        s_1nib_sib[31] = 0x25;
        let slot_target = SlotHash(H256(s_1nib_target));
        let slot_sib = SlotHash(H256(s_1nib_sib));

        let mut val_leaf_31b = [0u8; 32];
        val_leaf_31b[5] = 0x01; // 27-byte int -> exact 31-byte storage leaf (INLINE!)
        for b in &mut val_leaf_31b[6..] {
            *b = 0xEE;
        }
        let mut val_leaf_32b = [0u8; 32];
        val_leaf_32b[4] = 0x01; // 28-byte int -> exact 32-byte storage leaf (HASHED!)
        for b in &mut val_leaf_32b[5..] {
            *b = 0xDD;
        }
        assert_eq!(yp_storage_leaf_rlp_len(1, &val_leaf_31b), 31);
        assert_eq!(yp_storage_leaf_rlp_len(1, &val_leaf_32b), 32);

        // Stage 2.1: Write `slot_target = val_leaf_31b` (31B inline!).
        blk += 1;
        let b_31a = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(&blk.to_be_bytes())),
            accounts: vec![(bnd_acct, Some(gen_adversarial_account(&mut rng)))],
            storage: vec![(
                bnd_acct,
                vec![
                    (slot_target, Some(U256::from_be_bytes(val_leaf_31b))),
                    (slot_sib, Some(U256::from_u64(1))),
                ],
            )],
            wiped_storages: Vec::new(),
        };
        oracle.apply_flat_update(&b_31a);
        parent = db.commit_flat_v2(b_31a).unwrap().visible.block;
        assert_eq!(parent.state_root, oracle.state_root());
        {
            let snap = db.begin_read(At::Head).unwrap();
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                bnd_acct,
                &[slot_target, slot_sib],
                "exact-31B-initial",
            );
            let p = snap.get_proof_v6(bnd_acct, &[slot_target]).unwrap();
            assert_storage_proof_leaf_is_inline(
                &p.storage_proofs[0].proof,
                slot_target,
                true,
                31,
                "exact-31B-initial",
            );
        }
        total_ops += 3;

        // Stage 2.2: Transition SAME KEY `slot_target` from `31B -> 32B` (inline -> hashed!).
        blk += 1;
        let b_32 = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(&blk.to_be_bytes())),
            accounts: Vec::new(),
            storage: vec![(
                bnd_acct,
                vec![(slot_target, Some(U256::from_be_bytes(val_leaf_32b)))],
            )],
            wiped_storages: Vec::new(),
        };
        oracle.apply_flat_update(&b_32);
        parent = commit_via_v2_session(&db, b_32, &mut rng).visible.block;
        assert_eq!(parent.state_root, oracle.state_root());
        {
            let snap = db.begin_read(At::Head).unwrap();
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                bnd_acct,
                &[slot_target, slot_sib],
                "exact-31B->32B",
            );
            let p = snap.get_proof_v6(bnd_acct, &[slot_target]).unwrap();
            assert_storage_proof_leaf_is_inline(
                &p.storage_proofs[0].proof,
                slot_target,
                false,
                32,
                "exact-31B->32B",
            );
        }
        total_ops += 1;

        // Stage 2.3: Reverse transition SAME KEY `slot_target` from `32B -> 31B` (hashed -> inline!).
        blk += 1;
        let b_31b = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(&blk.to_be_bytes())),
            accounts: Vec::new(),
            storage: vec![(
                bnd_acct,
                vec![(slot_target, Some(U256::from_be_bytes(val_leaf_31b)))],
            )],
            wiped_storages: Vec::new(),
        };
        oracle.apply_flat_update(&b_31b);
        parent = db.commit_flat_v2(b_31b).unwrap().visible.block;
        assert_eq!(parent.state_root, oracle.state_root());
        {
            let snap = db.begin_read(At::Head).unwrap();
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                bnd_acct,
                &[slot_target, slot_sib],
                "exact-32B->31B",
            );
            let p = snap.get_proof_v6(bnd_acct, &[slot_target]).unwrap();
            assert_storage_proof_leaf_is_inline(
                &p.storage_proofs[0].proof,
                slot_target,
                true,
                31,
                "exact-32B->31B",
            );
        }
        total_ops += 1;

        // --- Fixture 3: Deterministic `D=1/2/3` Storage & Account Anchor Splits & Collapses ---
        // Build slots deliberately exceeding the `> 20` storage split threshold at D=0, D=1 (0xA*),
        // D=2 (0xAB*), AND D=3 (0xABC*)!
        let anchor_acct = AccountHash(H256(yp_keccak256(b"deep-anchor-mega-contract")));
        let mut stage_slots_36: Vec<SlotHash> = Vec::new();
        for i in 0u8..36 {
            let mut h = [0u8; 32];
            h[0] = ((i % 16) << 4) | (i / 16); // <= 3 per D=1 nibble -> CoLocated!
            h[31] = i.wrapping_add(1);
            stage_slots_36.push(SlotHash(H256(h)));
        }
        // Add 24 slots in 0xABCD* (D=4 bottom co-located split!), 24 in 0xABC* (D=3 split > 20!),
        // 24 in 0xAB* (D=2 > 20!), and 24 in 0xA* (D=1 > 20!).
        let mut deep_slots: Vec<SlotHash> = Vec::new();
        for i in 0u8..24 {
            let mut h = [0u8; 32];
            h[0] = 0xAB;
            h[1] = 0xCD;
            h[2] = i;
            h[31] = 0xD4;
            deep_slots.push(SlotHash(H256(h)));
        }
        for i in 0u8..24 {
            let mut h = [0u8; 32];
            h[0] = 0xAB;
            h[1] = 0xC0 | (i % 12); // nib3 in 0..=11 (distinct from 0xD)
            h[2] = i;
            h[31] = 0xD3;
            deep_slots.push(SlotHash(H256(h)));
        }
        for i in 0u8..24 {
            let mut h = [0u8; 32];
            h[0] = 0xAB;
            h[1] = (((i % 11) + 1) << 4) | (i / 11); // nib2 in 1..=11 (distinct from 0xC)
            h[31] = 0xD2;
            deep_slots.push(SlotHash(H256(h)));
        }
        for i in 0u8..24 {
            let mut h = [0u8; 32];
            h[0] = 0xA0 | ((i % 10) + 1); // nib1 in 1..=10 (distinct from 0xB)
            h[1] = i;
            h[31] = 0xD1;
            deep_slots.push(SlotHash(H256(h)));
        }

        // Helper to apply a storage stage, checkpoint, verify `StorageAnchorLoc`, oracle root, and
        // `verify_inline_merkle_v2()`.
        let mut apply_anchor_stage = |oracle: &mut YpWorldState,
                                      updates: Vec<(SlotHash, Option<U256>)>,
                                      add_acct: bool,
                                      expected_loc: StorageAnchorLoc,
                                      label: &str| {
            blk += 1;
            let accts = if add_acct {
                vec![(
                    anchor_acct,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::from_u64(500),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )]
            } else {
                Vec::new()
            };
            let op_n = accts.len() + updates.len();
            let u = FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: H256(yp_keccak256(
                    &[b"anch", blk.to_be_bytes().as_slice()].concat(),
                )),
                accounts: accts,
                storage: vec![(anchor_acct, updates)],
                wiped_storages: Vec::new(),
            };
            oracle.apply_flat_update(&u);
            parent = if blk.is_multiple_of(2) {
                commit_via_v2_session(&db, u, &mut rng).visible.block
            } else {
                db.commit_flat_v2(u).unwrap().visible.block
            };
            assert_eq!(
                parent.state_root,
                oracle.state_root(),
                "[{label}] state_root"
            );
            db.checkpoint_through(parent.hash).unwrap();
            assert_eq!(
                db.verify_inline_merkle_v2().unwrap(),
                oracle.state_root(),
                "[{label}] verify_inline_merkle_v2"
            );
            let snap = db.begin_read(At::Head).unwrap();
            let (_, actual_loc) = snap
                .account_row_with_loc(anchor_acct)
                .unwrap()
                .expect("anchor_acct must exist");
            assert_eq!(
                actual_loc, expected_loc,
                "[{label}] expected StorageAnchorLoc::{expected_loc:?}, got {actual_loc:?}"
            );
            total_ops += op_n;
        };

        // Empty -> Inline (8 slots)
        let s8: Vec<_> = stage_slots_36[..8]
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1))))
            .collect();
        apply_anchor_stage(
            &mut oracle,
            s8,
            true,
            StorageAnchorLoc::Inline,
            "empty->Inline(8)",
        );

        // Inline -> CoLocated (36 slots, <= 3 per D=1 nibble)
        let s36: Vec<_> = stage_slots_36[8..]
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 100))))
            .collect();
        apply_anchor_stage(
            &mut oracle,
            s36,
            false,
            StorageAnchorLoc::CoLocated,
            "Inline->CoLocated(36)",
        );

        // CoLocated -> MerkleTree with D=1, D=2, AND D=3 splits (> 20 slots in 0xABC*!)
        let s_deep: Vec<_> = deep_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1000))))
            .collect();
        apply_anchor_stage(
            &mut oracle,
            s_deep,
            false,
            StorageAnchorLoc::MerkleTree,
            "CoLocated->MerkleTree(D=1/2/3/4, 132 slots)",
        );
        // Inspect BOTH durable `merkle_root` AND co-located `physical_root` via streaming visitors
        // to PROVE storage anchors genuinely split across D=1, D=2, D=3, AND D=4 (bottom co-located)
        // and leave ZERO zombies in EITHER tree after collapse!
        let count_storage_anchors = |db: &Database| -> (usize, usize, usize, usize) {
            let (mut d1, mut d2, mut d3, mut d4) = (0usize, 0usize, 0usize, 0usize);
            let mut tally = |k: ethrexdb::DbKey| {
                if k.tag == KeyTag::StorageMerkleAnchor
                    && k.path.prefix_h256() == Some(anchor_acct.0)
                {
                    match k.path.len().saturating_sub(64) {
                        1 => d1 += 1,
                        2 => d2 += 1,
                        3 => d3 += 1,
                        4 => d4 += 1,
                        _ => {}
                    }
                }
            };
            db.visit_durable_merkle_entries_streaming(|k, _| {
                tally(k);
                Ok(())
            })
            .expect("visit_durable_merkle_entries_streaming");
            db.visit_durable_entries_streaming(|k, _| {
                tally(k);
                Ok(())
            })
            .expect("visit_durable_entries_streaming");
            (d1, d2, d3, d4)
        };
        let (sd1, sd2, sd3, sd4) = count_storage_anchors(&db);
        assert!(
            sd1 > 0 && sd2 > 0 && sd3 > 0 && sd4 > 0,
            "expected durable StorageMerkleAnchor splits at D=1, D=2, D=3, AND D=4; got ({sd1}, {sd2}, {sd3}, {sd4})"
        );
        // Verify get_proof_v6 across D=4 (0xABCD*), D=3 (0xABC*), D=2 (0xAB*), D=1 (0xA*), and base nibbles!
        assert_get_proof_v6_verified_by_oracle(
            &db.begin_read(At::Head).unwrap(),
            &oracle,
            anchor_acct,
            &[
                deep_slots[0],
                deep_slots[24],
                deep_slots[48],
                deep_slots[72],
                stage_slots_36[0],
            ],
            "deep-D4-storage-proof",
        );

        // Collapse MerkleTree -> CoLocated (delete all 96 deep slots + 32 of 36 -> 4 live slots!)
        let mut shrink_to_4: Vec<_> = deep_slots.iter().map(|&s| (s, None)).collect();
        shrink_to_4.extend(stage_slots_36[4..].iter().map(|&s| (s, None)));
        apply_anchor_stage(
            &mut oracle,
            shrink_to_4,
            false,
            StorageAnchorLoc::CoLocated,
            "MerkleTree->CoLocated(4)",
        );
        // ALL D=1/2/3/4 durable storage anchors for `anchor_acct` MUST have collapsed to 0 in BOTH trees!
        assert_eq!(
            count_storage_anchors(&db),
            (0, 0, 0, 0),
            "expected 0 zombie D=1/2/3/4 StorageMerkleAnchor entries after collapsing to CoLocated"
        );

        // Collapse CoLocated -> Inline (4 -> 1 live slot)
        let shrink_to_1: Vec<_> = stage_slots_36[1..4].iter().map(|&s| (s, None)).collect();
        apply_anchor_stage(
            &mut oracle,
            shrink_to_1,
            false,
            StorageAnchorLoc::Inline,
            "CoLocated->Inline(1)",
        );

        // Collapse Inline -> Unknown (1 -> 0 live slots)
        apply_anchor_stage(
            &mut oracle,
            vec![(stage_slots_36[0], None)],
            false,
            StorageAnchorLoc::Unknown,
            "Inline->Unknown(0)",
        );

        // Deterministic ACCOUNT adaptive D=3 -> D=4 split (> 16 accounts in `0x123*`, since
        // `DEFAULT_STATE_ANCHOR_DEPTH == 3`) + upper D=1/D=2 recombination + FULL collapse:
        // `20 accounts -> 2 survivors -> 1 singleton -> 0 empty` verified via streaming anchor
        // inspection AND `get_proof_v6` after every stage!
        let mut deep_accts: Vec<AccountHash> = Vec::with_capacity(60);
        for i in 0u8..20 {
            let mut h = [0u8; 32];
            h[0] = 0x12;
            h[1] = 0x30; // all 20 share 4-nibble prefix `0x1230*` (> 16 -> forces D=4 StateMerkleAnchor!)
            h[2] = (i % 16) << 4 | (i / 16);
            h[31] = 0xA3;
            deep_accts.push(AccountHash(H256(h)));
        }
        for i in 0u8..20 {
            let mut h = [0u8; 32];
            h[0] = 0x12;
            h[1] = (((i % 10) + 4) << 4) | (i / 10);
            h[31] = 0xA2;
            deep_accts.push(AccountHash(H256(h))); // 20 more in 0x12* (D=2 recombination)
        }
        for i in 0u8..20 {
            let mut h = [0u8; 32];
            h[0] = 0x10 | ((i % 10) + 3);
            h[1] = i;
            h[31] = 0xA1;
            deep_accts.push(AccountHash(H256(h))); // 20 more in 0x1* (D=1 recombination)
        }
        let count_0x123_state_anchors = |db: &Database| -> (usize, usize) {
            let (mut d3, mut d4) = (0usize, 0usize);
            let mut tally = |k: ethrexdb::DbKey| {
                if k.tag == KeyTag::StateMerkleAnchor {
                    let nibs = k.path.to_nibbles();
                    if nibs.len() >= 3 && nibs[0] == 1 && nibs[1] == 2 && nibs[2] == 3 {
                        if nibs.len() == 3 {
                            d3 += 1;
                        } else if nibs.len() == 4 {
                            d4 += 1;
                        }
                    }
                }
            };
            db.visit_durable_merkle_entries_streaming(|k, _| {
                tally(k);
                Ok(())
            })
            .expect("visit_durable_merkle_entries_streaming");
            db.visit_durable_entries_streaming(|k, _| {
                tally(k);
                Ok(())
            })
            .expect("visit_durable_entries_streaming");
            (d3, d4)
        };

        // Stage A: Grow to 60 accounts (20 in `0x123*` -> triggers adaptive D=3 -> D=4 split!).
        blk += 1;
        let acct_grow = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(
                &[b"agrow", blk.to_be_bytes().as_slice()].concat(),
            )),
            accounts: deep_accts
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    (
                        a,
                        Some(AccountState {
                            nonce: i as u64 + 1,
                            balance: U256::from_u64((i as u64 + 1) * 10),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        }),
                    )
                })
                .collect(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        };
        oracle.apply_flat_update(&acct_grow);
        parent = commit_via_v2_session(&db, acct_grow, &mut rng)
            .visible
            .block;
        assert_eq!(parent.state_root, oracle.state_root());
        db.checkpoint_through(parent.hash).unwrap();
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), oracle.state_root());
        assert_eq!(
            count_0x123_state_anchors(&db),
            (1, 1),
            "expected adaptive D=3->D=4 StateMerkleAnchor split (1, 1) in 0x1230*"
        );
        assert_get_proof_v6_verified_by_oracle(
            &db.begin_read(At::Head).unwrap(),
            &oracle,
            deep_accts[0],
            &[],
            "acct-0x123-grow-d4",
        );
        total_ops += 60;

        // Stage B: Collapse `deep_accts[2..]` -> 2 survivors in `0x1230*` (`D=4` anchor is retained
        // while 2 children survive inside `0x1230*`, then collapses on Stage C `2 -> 1` singleton!).
        blk += 1;
        let acct_two = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(
                &[b"atwo", blk.to_be_bytes().as_slice()].concat(),
            )),
            accounts: deep_accts[2..].iter().map(|&a| (a, None)).collect(),
            storage: Vec::new(),
            wiped_storages: deep_accts[2..].to_vec(),
        };
        oracle.apply_flat_update(&acct_two);
        parent = db.commit_flat_v2(acct_two).unwrap().visible.block;
        assert_eq!(parent.state_root, oracle.state_root());
        db.checkpoint_through(parent.hash).unwrap();
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), oracle.state_root());
        assert_eq!(
            count_0x123_state_anchors(&db),
            (1, 1),
            "expected D=4 anchor 0x1230 to remain while 2 survivors live under 0x1230*"
        );
        {
            let snap = db.begin_read(At::Head).unwrap();
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                deep_accts[0],
                &[],
                "acct-2surv-0",
            );
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                deep_accts[1],
                &[],
                "acct-2surv-1",
            );
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                deep_accts[2],
                &[],
                "acct-2surv-del",
            );
        }
        total_ops += 58 * 2;

        // Stage C: Collapse 2 survivors -> 1 SINGLETON (`0x1230..`) -> D=4 anchor MUST collapse!
        blk += 1;
        let acct_one = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(
                &[b"aone", blk.to_be_bytes().as_slice()].concat(),
            )),
            accounts: vec![(deep_accts[1], None)],
            storage: Vec::new(),
            wiped_storages: vec![deep_accts[1]],
        };
        oracle.apply_flat_update(&acct_one);
        parent = db.commit_flat_v2(acct_one).unwrap().visible.block;
        assert_eq!(parent.state_root, oracle.state_root());
        db.checkpoint_through(parent.hash).unwrap();
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), oracle.state_root());
        assert_eq!(
            count_0x123_state_anchors(&db),
            (1, 0),
            "expected D=4 anchor 0x1230 to collapse completely when shrinking 2 -> 1 singleton!"
        );
        {
            let snap = db.begin_read(At::Head).unwrap();
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                deep_accts[0],
                &[],
                "acct-singleton-live",
            );
            assert_get_proof_v6_verified_by_oracle(
                &snap,
                &oracle,
                deep_accts[1],
                &[],
                "acct-singleton-del",
            );
        }
        total_ops += 2;

        // Stage D: Collapse 1 singleton -> 0 EMPTY (`0x123*` bucket completely empty, 0 anchors)!
        blk += 1;
        let acct_zero = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: H256(yp_keccak256(
                &[b"azero", blk.to_be_bytes().as_slice()].concat(),
            )),
            accounts: vec![(deep_accts[0], None)],
            storage: Vec::new(),
            wiped_storages: vec![deep_accts[0]],
        };
        oracle.apply_flat_update(&acct_zero);
        parent = db.commit_flat_v2(acct_zero).unwrap().visible.block;
        assert_eq!(parent.state_root, oracle.state_root());
        db.checkpoint_through(parent.hash).unwrap();
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), oracle.state_root());
        assert_eq!(
            count_0x123_state_anchors(&db),
            (0, 0),
            "expected 0x123* D=3 & D=4 anchors to collapse completely to (0, 0) when empty"
        );
        assert_get_proof_v6_verified_by_oracle(
            &db.begin_read(At::Head).unwrap(),
            &oracle,
            deep_accts[0],
            &[],
            "acct-empty-del",
        );
        total_ops += 2;
        db.shutdown().unwrap();
    }

    // ------------------------------------------------------------------------
    // Part B: 4 seeded multi-block differential fuzz runs alternating direct
    //         commits and `V2BlockCommitSession` streaming overlap (`>= 2,500` ops)
    // ------------------------------------------------------------------------
    for seed in [0x56_0001u64, 0x56_0002u64, 0x56_0003u64, 0x56_0004u64] {
        let mut rng = SplitMix64::new(seed);
        let accounts_pool = build_adversarial_accounts(&mut rng);
        let slots_pool = build_adversarial_slots(&mut rng);
        let universe = FuzzUniverse {
            accounts: &accounts_pool,
            slots: &slots_pool,
        };

        let dir = tempfile::tempdir().unwrap();
        let dat = dir.path().join(format!("s6_session_{seed:x}.dat"));
        let cfg = Config {
            cache_bytes: 16 * 1024 * 1024,
            checkpoint_lag: Some(8),
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Config::default()
        };
        let genesis = BlockId {
            number: 0,
            hash: H256(yp_keccak256(&seed.to_le_bytes())),
            state_root: EMPTY_TRIE_HASH,
        };
        let store = Arc::new(PosixFileStore::create_new(&dat).unwrap());
        let mut db = Database::create_v6(store, cfg, genesis).unwrap();
        let mut oracle = YpWorldState::default();
        let mut parent = db.head_block();

        for blk in 1u64..=36 {
            let (update, ops) =
                gen_adversarial_block(&mut rng, parent, blk, seed, &universe, &oracle, 10);
            total_ops += ops;
            oracle.apply_flat_update(&update);

            let receipt = if blk.is_multiple_of(2) {
                session_blocks += 1;
                let r = commit_via_v2_session(&db, update, &mut rng);
                total_spec_work += (r.session_telemetry.b_ready
                    + r.session_telemetry.stor_ready
                    + r.session_telemetry.stor_nibble_hits)
                    as u64
                    + r.session_telemetry.spec_promoted
                    + r.session_telemetry.spec_superseded;
                r
            } else {
                direct_blocks += 1;
                db.commit_flat_v2(update).expect("commit_flat_v2")
            };
            parent = receipt.visible.block;
            assert_eq!(
                parent.state_root,
                oracle.state_root(),
                "seed={seed:#x} blk={blk}: state_root diverged from Yellow Paper oracle!"
            );

            // Periodic checkpoint + cold cache clear + full `verify_inline_merkle_v2`!
            if blk.is_multiple_of(9) {
                db.checkpoint_through(parent.hash)
                    .expect("checkpoint_through");
                db.clear_cache();
                let verified = db
                    .verify_inline_merkle_v2()
                    .expect("verify_inline_merkle_v2");
                assert_eq!(
                    verified,
                    oracle.state_root(),
                    "seed={seed:#x} blk={blk}: verify_inline_merkle_v2 mismatch!"
                );
                let snap = db.begin_read(At::Head).unwrap();
                assert_snapshot_matches_oracle(
                    &snap,
                    &oracle,
                    &accounts_pool,
                    &slots_pool,
                    &format!("seed={seed:#x} blk={blk} post-ckpt"),
                );
            }

            // Mid-run cold reopen to prove durable on-disk Format v6 state + anchors match oracle!
            if blk == 27 {
                db.checkpoint_through(parent.hash).unwrap();
                db.shutdown().unwrap();
                drop(db);
                let reopen_store = Arc::new(PosixFileStore::open(&dat).unwrap());
                db = Database::open(reopen_store, cfg).unwrap();
                assert_eq!(db.head_block().state_root, oracle.state_root());
                assert_eq!(db.verify_inline_merkle_v2().unwrap(), oracle.state_root());
            }
        }

        // Final full snapshot + verify_inline_merkle_v2 check.
        db.checkpoint_through(parent.hash).unwrap();
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), oracle.state_root());
        let snap = db.begin_read(At::Head).unwrap();
        assert_snapshot_matches_oracle(
            &snap,
            &oracle,
            &accounts_pool,
            &slots_pool,
            &format!("seed={seed:#x} final"),
        );
        db.shutdown().unwrap();
    }

    assert!(
        total_ops >= 2_500,
        "expected >= 2,500 adversarial ops in session/split/wipe test, ran {total_ops}"
    );
    assert!(session_blocks >= 70 && direct_blocks >= 70);
    assert!(
        total_spec_work > 0,
        "expected V2BlockCommitSession to perform/reuse speculative work, got 0"
    );
}

// ============================================================================
// Test 3: Multi-Depth `StateBranch` Forks (Depth 1..=4, Sibling Branches,
//         Continuations, Wipes/Deletes, Discards, Physical Isolation & Depth-4 Commit)
// ============================================================================

#[test]
fn s6_diff_fuzz_multi_depth_state_branches_siblings_and_base_isolation() {
    let mut rng = SplitMix64::new(0x56_B2A4_C401);
    let accounts_pool = build_adversarial_accounts(&mut rng);
    let slots_pool = build_adversarial_slots(&mut rng);
    let universe = FuzzUniverse {
        accounts: &accounts_pool,
        slots: &slots_pool,
    };

    let dir = tempfile::tempdir().unwrap();
    let dat = dir.path().join("s6_branches.dat");
    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        checkpoint_lag: Some(8),
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let genesis = BlockId {
        number: 0,
        hash: H256([0xB1; 32]),
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(&dat).unwrap());
    let db = Database::create_v6(store, cfg, genesis).unwrap();
    let mut base_oracle = YpWorldState::default();
    let mut parent = db.head_block();

    // Populate base DB with both durable checkpointed blocks (1..=6) and uncheckpointed
    // in-memory overlay blocks (7..=10) so branches span BOTH disk + overlays!
    for blk in 1u64..=10 {
        let (update, _) = gen_adversarial_block(
            &mut rng,
            parent,
            blk,
            0xB000 + blk,
            &universe,
            &base_oracle,
            10,
        );
        base_oracle.apply_flat_update(&update);
        parent = db.commit_flat_v2(update).unwrap().visible.block;
        assert_eq!(parent.state_root, base_oracle.state_root());
        if blk == 6 {
            db.checkpoint_through(parent.hash).unwrap();
        }
    }

    let base_head_before = db.head_block();
    let base_root_before = base_oracle.state_root();
    let pre_ring_info = db.begin_read(At::Head).unwrap().ring_snapshot_info();
    assert_eq!(base_head_before.state_root, base_root_before);

    let root_branch = db
        .begin_branch(
            At::Head,
            BranchLimits {
                max_depth: 8,
                max_overlay_bytes: 64 * 1024 * 1024,
            },
        )
        .expect("begin_branch");
    assert_eq!(root_branch.state_root(), base_root_before);

    let mut branch_ops = 0usize;
    let mut branch_nodes_verified = 0usize;
    let mut branch_proofs_verified = 0usize;
    let mut winning_chain: Vec<(FlatBlockUpdate, H256)> = Vec::new();

    // Build 4 independent sibling subtrees of depth 4 (tree 0 strictly advances block heights so
    // the entire depth-4 chain can be committed to canonical DB; trees 1..3 interleave same-height
    // continuation deltas and next-height blocks!).
    for tree_idx in 0u64..4 {
        let mut cur_branch = root_branch.fork();
        let mut cur_oracle = base_oracle.clone();

        for depth in 1usize..=4 {
            let next_height =
                if tree_idx > 0 && depth >= 2 && (tree_idx as usize + depth).is_multiple_of(3) {
                    cur_branch.block().number
                } else {
                    cur_branch.block().number + 1
                };
            let (update, ops) = gen_adversarial_block(
                &mut rng,
                cur_branch.block(),
                next_height,
                0xBA00 + tree_idx * 100 + depth as u64,
                &universe,
                &cur_oracle,
                8,
            );
            branch_ops += ops;

            // Fork a sibling at every depth and discard it after verifying its root + proofs!
            let (sib_update, sib_ops) = gen_adversarial_block(
                &mut rng,
                cur_branch.block(),
                cur_branch.block().number + 1,
                0xBB00 + tree_idx * 100 + depth as u64,
                &universe,
                &cur_oracle,
                6,
            );
            branch_ops += sib_ops;
            let mut sib_oracle = cur_oracle.clone();
            sib_oracle.apply_flat_update(&sib_update);
            let sib_branch = cur_branch.fork().apply(&sib_update).expect("sibling apply");
            assert_eq!(
                sib_branch.state_root(),
                sib_oracle.state_root(),
                "tree={tree_idx} depth={depth} sibling branch root mismatch!"
            );
            branch_nodes_verified += 1;

            let probe_acct = accounts_pool[rng.gen_range(accounts_pool.len())];
            let probe_slots = [
                slots_pool[rng.gen_range(slots_pool.len())],
                slots_pool[rng.gen_range(slots_pool.len())],
            ];
            assert_get_proof_v6_verified_by_oracle(
                sib_branch.snapshot(),
                &sib_oracle,
                probe_acct,
                &probe_slots,
                &format!("branch-sib tree={tree_idx} depth={depth}"),
            );
            branch_proofs_verified += 1;
            drop(sib_branch); // Explicitly discard sibling branch!

            // Advance main branch chain.
            let mut next_oracle = cur_oracle.clone();
            next_oracle.apply_flat_update(&update);
            let next_branch = cur_branch.apply(&update).expect("branch apply");
            if tree_idx == 0 {
                winning_chain.push((update.clone(), next_branch.state_root()));
            }
            assert_eq!(next_branch.depth(), depth);
            assert_eq!(
                next_branch.state_root(),
                next_oracle.state_root(),
                "tree={tree_idx} depth={depth} branch root mismatch!"
            );
            // Verify proofs on EVERY intermediate depth (1..=4), not only depth 4!
            let mid_acct = accounts_pool[rng.gen_range(accounts_pool.len())];
            assert_get_proof_v6_verified_by_oracle(
                next_branch.snapshot(),
                &next_oracle,
                mid_acct,
                &slots_pool[..3],
                &format!("branch-main tree={tree_idx} depth={depth}"),
            );
            branch_proofs_verified += 1;

            // Parent branch MUST remain 100% immutable: probe EVERY account touched by EITHER
            // `update` OR `sib_update` against the full `slots_pool`!
            let mut touched_by_children: BTreeSet<AccountHash> = BTreeSet::new();
            for &(a, _) in update.accounts.iter().chain(sib_update.accounts.iter()) {
                touched_by_children.insert(a);
            }
            for (a, _) in update.storage.iter().chain(sib_update.storage.iter()) {
                touched_by_children.insert(*a);
            }
            for &a in update
                .wiped_storages
                .iter()
                .chain(sib_update.wiped_storages.iter())
            {
                touched_by_children.insert(a);
            }
            let touched_vec: Vec<AccountHash> = touched_by_children.into_iter().collect();
            assert!(
                !touched_vec.is_empty(),
                "child updates must touch at least one account"
            );
            assert_snapshot_matches_oracle(
                cur_branch.snapshot(),
                &cur_oracle,
                &touched_vec,
                &slots_pool,
                &format!("parent-immut tree={tree_idx} depth={depth}"),
            );
            branch_nodes_verified += 1;

            if depth == 4 {
                assert_snapshot_matches_oracle(
                    next_branch.snapshot(),
                    &next_oracle,
                    &accounts_pool,
                    &slots_pool,
                    &format!("branch-leaf tree={tree_idx} depth=4"),
                );
                for &acct in accounts_pool.iter().take(6) {
                    assert_get_proof_v6_verified_by_oracle(
                        next_branch.snapshot(),
                        &next_oracle,
                        acct,
                        &slots_pool[..4],
                        &format!("branch-leaf-proof tree={tree_idx}"),
                    );
                    branch_proofs_verified += 1;
                }
            }

            cur_branch = next_branch;
            cur_oracle = next_oracle;
        }
    }

    // Canonical base DB MUST be 100% untouched physically & logically after all 32 branch nodes!
    assert_eq!(db.head_block(), base_head_before);
    assert_eq!(db.head_block().state_root, base_root_before);
    let base_snap = db.begin_read(At::Head).unwrap();
    assert_eq!(
        base_snap.ring_snapshot_info(),
        pre_ring_info,
        "canonical DB ring_snapshot_info (disk_gen, physical_root, merkle_root, next_id, overlay chain) mutated during branch operations!"
    );
    assert_snapshot_matches_oracle(
        &base_snap,
        &base_oracle,
        &accounts_pool,
        &slots_pool,
        "canonical-base-after-branches",
    );
    assert!(
        branch_ops >= 400,
        "expected >= 400 branch ops, ran {branch_ops}"
    );
    assert!(branch_nodes_verified >= 32);
    assert!(branch_proofs_verified >= 56);

    drop(base_snap);
    drop(root_branch);

    // Commit the FULL depth-4 winning branch chain (depths 1 -> 2 -> 3 -> 4) to the canonical DB
    // and assert exact bit-for-bit `state_root` match at every step!
    assert_eq!(winning_chain.len(), 4);
    for (step_idx, (win_update, win_branch_root)) in winning_chain.into_iter().enumerate() {
        let committed = db
            .commit_flat_v2(win_update)
            .expect("commit winning branch delta");
        assert_eq!(
            committed.visible.block.state_root,
            win_branch_root,
            "depth-{} canonical commit state_root diverged from StateBranch!",
            step_idx + 1
        );
    }
    db.shutdown().unwrap();
}

// ============================================================================
// Test 4: Multi-Block Reorgs + Active `.lidx` & M58 `DeltaLeafOverlay`
//         Checkpoints + Cold Reopen with Verified `.lidx` + `verify_inline_merkle_v2`
// ============================================================================

#[test]
fn s6_diff_fuzz_reorgs_checkpoints_lidx_cold_reopen_and_verify_merkle() {
    let mut rng = SplitMix64::new(0x56_2E09_6001);
    let accounts_pool = build_adversarial_accounts(&mut rng);
    let slots_pool = build_adversarial_slots(&mut rng);
    let universe = FuzzUniverse {
        accounts: &accounts_pool,
        slots: &slots_pool,
    };

    let dir = tempfile::tempdir().unwrap();
    let dat = dir.path().join("s6_reorg.dat");
    let lidx_path = dir.path().join("s6_reorg.dat.lidx");
    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        checkpoint_lag: Some(12),
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let genesis = BlockId {
        number: 0,
        hash: H256([0xE0; 32]),
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(&dat).unwrap());
    let mut db = Database::create_v6(store, cfg, genesis).unwrap();

    // Canonical chain history: `history[i] = (block_id, oracle_state_at_block)`.
    let mut history: Vec<(BlockId, YpWorldState)> = vec![(genesis, YpWorldState::default())];
    let mut durable_idx = 0usize;
    let mut total_ops = 0usize;
    let mut reorgs_done = 0usize;
    let mut checkpoints_done = 0usize;
    let mut m58_delta_observed = 0usize;
    let mut cold_reopens_done = 0usize;
    let mut lidx_built = false;
    let mut step = 0u64;

    for round in 0u64..48 {
        // Unconditional scheduled mid-run cold reopen (independent of rollback control flow so
        // it can NEVER be skipped by a rollback `continue`!): refresh `.lidx`, assert
        // `save_leaf_directory == true`, reopen, explicitly `load_leaf_directory` and assert
        // `Some(stats)` + exact generation binding + `.lidx` lookup hits > 0!
        if round == 32 && lidx_built {
            let head_blk = history.last().unwrap().0;
            db.checkpoint_through(head_blk.hash).unwrap();
            durable_idx = history.len() - 1;
            let refreshed = db.build_leaf_directory().unwrap();
            assert!(refreshed.leaf_count > 0);
            assert!(
                db.save_leaf_directory(&lidx_path).unwrap(),
                "refreshed .lidx save must return true"
            );
            db.shutdown().unwrap();
            drop(db);

            let reopen_store = Arc::new(PosixFileStore::open(&dat).unwrap());
            db = Database::open(reopen_store, cfg).unwrap();
            let loaded = db
                .load_leaf_directory(&lidx_path)
                .expect("load_leaf_directory")
                .expect("saved .lidx sidecar must attach cleanly on cold reopen!");
            let snap = db.begin_read(At::Head).unwrap();
            assert_eq!(loaded.snapshot_gen, snap.disk_generation());
            assert_eq!(
                db.leaf_directory_stats().unwrap().snapshot_gen,
                snap.disk_generation()
            );
            let hits_before = db.leaf_directory_stats().unwrap().hits;
            drop(snap);

            db.clear_cache();
            assert_eq!(
                db.head_block().state_root,
                history.last().unwrap().1.state_root()
            );
            assert_eq!(
                db.verify_inline_merkle_v2().unwrap(),
                history.last().unwrap().1.state_root()
            );
            assert_snapshot_matches_oracle(
                &db.begin_read(At::Head).unwrap(),
                &history.last().unwrap().1,
                &accounts_pool,
                &slots_pool,
                "round=32 cold-reopen-with-attached-lidx",
            );
            let hits_after = db.leaf_directory_stats().unwrap().hits;
            assert!(
                hits_after > hits_before,
                "expected reloaded .lidx to actively serve cold reads (hits before={hits_before}, after={hits_after})"
            );
            cold_reopens_done += 1;
        }

        step += 1;
        let (cur_head, cur_oracle) = history.last().unwrap().clone();
        let unsealed = history.len() - 1 - durable_idx;

        if unsealed >= 2 && rng.gen_bool(1, 3) {
            // Execute a multi-block reorg using all three rollback APIs across rounds (including
            // while `.lidx` + M58 `DeltaLeafOverlay` are actively attached!).
            let depth = 1 + rng.gen_range(unsealed.min(4));
            let target_idx = history.len() - 1 - depth;
            let target_block = history[target_idx].0;
            match reorgs_done % 3 {
                0 => {
                    let rolled = db.rollback(depth).expect("rollback(depth)");
                    assert_eq!(rolled, target_block);
                }
                1 => {
                    let rolled = db
                        .rollback_to_block(target_block)
                        .expect("rollback_to_block");
                    assert_eq!(rolled, target_block);
                }
                _ => {
                    for d in 0..depth {
                        let expected_head = history[history.len() - 1 - d].0;
                        assert!(
                            db.rollback_if_head(expected_head)
                                .expect("rollback_if_head")
                        );
                    }
                }
            }
            history.truncate(target_idx + 1);
            reorgs_done += 1;

            let (rolled_head, ref rolled_oracle) = history[target_idx];
            assert_eq!(db.head_block(), rolled_head);
            assert_eq!(db.head_block().state_root, rolled_oracle.state_root());
            db.clear_cache();
            let snap = db.begin_read(At::Head).unwrap();
            assert_snapshot_matches_oracle(
                &snap,
                rolled_oracle,
                &accounts_pool,
                &slots_pool,
                &format!("round={round} post-reorg depth={depth}"),
            );
            continue;
        }

        // Commit a new block (alternating direct commit and V2BlockCommitSession).
        let next_num = cur_head.number + 1;
        let (update, ops) = gen_adversarial_block(
            &mut rng,
            cur_head,
            next_num,
            0x2E00_0000 + step,
            &universe,
            &cur_oracle,
            9,
        );
        total_ops += ops;
        let mut next_oracle = cur_oracle.clone();
        next_oracle.apply_flat_update(&update);

        let receipt = if round.is_multiple_of(3) {
            commit_via_v2_session(&db, update, &mut rng)
        } else {
            db.commit_flat_v2(update).expect("commit_flat_v2")
        };
        assert_eq!(
            receipt.visible.block.state_root,
            next_oracle.state_root(),
            "round={round} blk={next_num}: state_root diverged after reorg history!"
        );
        history.push((receipt.visible.block, next_oracle));

        // Periodically checkpoint a sealed prefix (leaving 1 live overlay above durable tip!).
        let unsealed_now = history.len() - 1 - durable_idx;
        if unsealed_now >= 3 && (round.is_multiple_of(5) || !lidx_built) {
            let seal_target_idx = history.len() - 2; // leave 1 live overlay above durable tip!
            let seal_block = history[seal_target_idx].0;
            db.checkpoint_through(seal_block.hash)
                .expect("checkpoint_through");
            durable_idx = seal_target_idx;
            checkpoints_done += 1;

            if !lidx_built {
                // First checkpoint: build, attach, and save a REAL `.lidx` sidecar!
                let built = db.build_leaf_directory().expect("build_leaf_directory");
                assert!(built.leaf_count > 0, "built .lidx must index >= 1 leaf");
                let saved = db
                    .save_leaf_directory(&lidx_path)
                    .expect("save_leaf_directory");
                assert!(
                    saved,
                    "save_leaf_directory must return Ok(true) after build"
                );
                assert!(lidx_path.exists(), ".lidx sidecar file must exist on disk");
                lidx_built = true;
            } else {
                // Subsequent partial checkpoints WHILE `.lidx` is attached MUST advance M58
                // `PublishedLeafDir` (`bound_disk_gen == disk_generation`, `delta_spans > 0`)!
                let snap = db.begin_read(At::Head).unwrap();
                let pld = snap
                    .published_lidx()
                    .expect(".lidx must stay attached across partial checkpoint");
                assert_eq!(
                    pld.bound_disk_gen(),
                    snap.disk_generation(),
                    "M58 PublishedLeafDir bound_disk_gen must advance to new durable generation"
                );
                let lstats = pld.stats();
                if lstats.delta_spans > 0 {
                    m58_delta_observed += 1;
                }
                let hits_before = lstats.hits;
                // Force cold reads through `.lidx` + M58 `DeltaLeafOverlay` + live overlay!
                drop(snap);
                db.clear_cache();
                assert_snapshot_matches_oracle(
                    &db.begin_read(At::Head).unwrap(),
                    &history.last().unwrap().1,
                    &accounts_pool,
                    &slots_pool,
                    &format!("round={round} m58-lidx-delta-cold"),
                );
                let hits_after = db.leaf_directory_stats().unwrap().hits;
                assert!(
                    hits_after > hits_before,
                    "round={round}: expected attached .lidx + M58 DeltaLeafOverlay to serve cold lookups (hits before={hits_before}, after={hits_after})"
                );
            }

            let verified_durable = db
                .verify_inline_merkle_v2()
                .expect("verify_inline_merkle_v2");
            assert_eq!(
                verified_durable,
                history[durable_idx].1.state_root(),
                "round={round}: durable verify_inline_merkle_v2 mismatch!"
            );
            assert_eq!(
                db.head_block().state_root,
                history.last().unwrap().1.state_root()
            );
        }
    }

    // Final checkpoint + cold verify.
    let final_head = history.last().unwrap().0;
    db.checkpoint_through(final_head.hash).unwrap();
    db.clear_cache();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        history.last().unwrap().1.state_root()
    );
    assert!(
        total_ops >= 500,
        "expected >= 500 reorg ops, ran {total_ops}"
    );
    assert!(reorgs_done >= 4, "expected >= 4 reorgs, ran {reorgs_done}");
    assert!(
        checkpoints_done >= 3,
        "expected >= 3 partial checkpoints, ran {checkpoints_done}"
    );
    assert!(lidx_built, ".lidx must have been built and saved");
    assert!(
        cold_reopens_done >= 1,
        "expected >= 1 unconditional cold reopen with verified .lidx reattachment, ran {cold_reopens_done}"
    );
    assert!(
        m58_delta_observed >= 2,
        "expected M58 DeltaLeafOverlay (delta_spans > 0) across >= 2 checkpoints, observed {m58_delta_observed}"
    );
    db.shutdown().unwrap();
}

// ============================================================================
// Test 5: Tracked `get_proof_v6()` Inclusion & Non-Inclusion Proof Matrix
//         Across All 7 Persistence Phases, All 3 StorageAnchorLoc Layouts,
//         All 4 ExclusionReasons, Deleted Live Slots & Resurrected Accounts
//         (>= 1,000 NON-EMPTY-ROOT Verified Proofs!)
// ============================================================================

#[test]
fn s6_diff_fuzz_get_proof_v6_inclusion_and_exclusion_matrix() {
    let mut rng = SplitMix64::new(0x56_9900_F001);
    let accounts_pool = build_adversarial_accounts(&mut rng);
    let slots_pool = build_adversarial_slots(&mut rng);

    let dir = tempfile::tempdir().unwrap();
    let dat = dir.path().join("s6_proofs.dat");
    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        checkpoint_lag: Some(8),
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let genesis = BlockId {
        number: 0,
        hash: H256([0xF6; 32]),
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(&dat).unwrap());
    let mut db = Database::create_v6(store, cfg, genesis).unwrap();
    let mut oracle = YpWorldState::default();
    let mut parent = db.head_block();
    let mut cov = ProofCoverage::default();

    // Designated contracts in ALL THREE verified `StorageAnchorLoc` layouts:
    // - `inline_acct`: 4 slots (<= 20 -> StorageAnchorLoc::Inline)
    // - `coloc_acct`:  36 slots spread across 16 nibbles (<= 3/nibble -> StorageAnchorLoc::CoLocated)
    // - `merkle_acct`: 96 slots with > 20 in 0xAB* / 0xABC* (-> StorageAnchorLoc::MerkleTree!)
    // - `ext_acct`:    2 slots sharing 60 nibbles (forces ExtensionDivergence + BranchEmptySlot +
    //                  LeafKeyMismatch non-inclusion proofs!)
    // - `eoa_acct`:    empty storage (exercises EmptyRoot storage exclusion!)
    // - `del_resurrect_acct`: live in block 1 -> deleted in block 2 -> resurrected in block 4!
    let inline_acct = accounts_pool[0];
    let coloc_acct = accounts_pool[1];
    let merkle_acct = accounts_pool[2];
    let ext_acct = accounts_pool[3];
    let eoa_acct = accounts_pool[4];
    let del_resurrect_acct = accounts_pool[5];

    let mut coloc_slots: Vec<SlotHash> = Vec::with_capacity(36);
    for i in 0u8..36 {
        let mut h = [0u8; 32];
        h[0] = ((i % 16) << 4) | (i / 16);
        h[31] = 0xC0 + i;
        coloc_slots.push(SlotHash(H256(h)));
    }
    let mut merkle_slots: Vec<SlotHash> = Vec::with_capacity(96);
    for i in 0u8..28 {
        let mut h = [0u8; 32];
        h[0] = 0xAB;
        h[1] = 0xC0 | (i % 16);
        h[2] = i;
        h[31] = 0xD3;
        merkle_slots.push(SlotHash(H256(h)));
    }
    for i in 0u8..28 {
        let mut h = [0u8; 32];
        h[0] = 0xAB;
        h[1] = (((i % 11) + 1) << 4) | (i / 11);
        h[31] = 0xD2;
        merkle_slots.push(SlotHash(H256(h)));
    }
    for i in 0u8..40 {
        let mut h = [0u8; 32];
        h[0] = ((i % 16) << 4) | (i / 16);
        h[30] = i;
        h[31] = 0xD1;
        merkle_slots.push(SlotHash(H256(h)));
    }

    // `ext_acct` has 2 slots sharing 60 nibbles (bytes 0..30 = 0x77):
    // - `ext_s1`: byte 30 = 0x10, byte 31 = 0x01
    // - `ext_s2`: byte 30 = 0x20, byte 31 = 0x02
    // Querying:
    // - `ext_miss_ext` (byte 0 = 0x88) -> GUARANTEED `ExtensionDivergence`!
    // - `ext_miss_branch` (bytes 0..30 = 0x77, byte 30 = 0x30) -> GUARANTEED `BranchEmptySlot`!
    // - `ext_miss_leaf` (bytes 0..30 = 0x77, byte 30 = 0x10, byte 31 = 0xFF) -> GUARANTEED `LeafKeyMismatch`!
    let mut ext_s1 = [0x77u8; 32];
    ext_s1[30] = 0x10;
    ext_s1[31] = 0x01;
    let mut ext_s2 = [0x77u8; 32];
    ext_s2[30] = 0x20;
    ext_s2[31] = 0x02;
    let mut ext_miss_ext = [0x88u8; 32];
    ext_miss_ext[31] = 0x99;
    let mut ext_miss_branch = [0x77u8; 32];
    ext_miss_branch[30] = 0x30;
    let mut ext_miss_leaf = ext_s1;
    ext_miss_leaf[31] = 0xFF;

    let ext_slot_1 = SlotHash(H256(ext_s1));
    let ext_slot_2 = SlotHash(H256(ext_s2));
    let ext_q_ext = SlotHash(H256(ext_miss_ext));
    let ext_q_branch = SlotHash(H256(ext_miss_branch));
    let ext_q_leaf = SlotHash(H256(ext_miss_leaf));

    // Never-existed colliding accounts.
    let mut never_accts: Vec<AccountHash> = Vec::new();
    for (idx, live) in accounts_pool.iter().take(6).enumerate() {
        let mut h = live.0.0;
        h[idx % 4] ^= 0x11;
        h[31] ^= 0xEE;
        never_accts.push(AccountHash(H256(h)));
    }
    let never_slots: Vec<SlotHash> = (0u8..4)
        .map(|i| {
            let mut h = [0xEEu8; 32];
            h[0] = (i << 4) | 0x09;
            h[31] = 0xFE;
            SlotHash(H256(h))
        })
        .collect();

    // Helper: verify one proof call and update every `ProofCoverage` counter accurately.
    let record_query = |cov: &mut ProofCoverage,
                        snap: &ReadSnapshot,
                        cur_oracle: &YpWorldState,
                        acct: AccountHash,
                        slots: &[SlotHash],
                        phase_idx: usize,
                        expected_layout: Option<StorageAnchorLoc>,
                        is_resurrected_acct: bool,
                        is_deleted_acct: bool,
                        deleted_live_slots: &BTreeSet<SlotHash>,
                        tag: &str| {
        if let Some(exp_loc) = expected_layout {
            let (_, actual_loc) = snap
                .account_row_with_loc(acct)
                .unwrap()
                .expect("expected live contract for layout check");
            assert_eq!(
                actual_loc, exp_loc,
                "[{tag}] contract {acct:?} layout mismatch: expected {exp_loc:?}, got {actual_loc:?}"
            );
        }
        let (acct_out, slot_outs) =
            assert_get_proof_v6_verified_by_oracle(snap, cur_oracle, acct, slots, tag);
        cov.phases_seen[phase_idx] += 1;

        match acct_out {
            ProofOutcome::Included(_) => {
                cov.non_empty_root_proofs += 1;
                if is_resurrected_acct {
                    cov.acct_included_resurrected += 1;
                } else {
                    cov.acct_included_existing += 1;
                }
            }
            ProofOutcome::Excluded(reason) => {
                cov.record_exclusion(reason);
                if reason != ExclusionReason::EmptyRoot {
                    cov.non_empty_root_proofs += 1;
                }
                if is_deleted_acct {
                    cov.acct_excluded_deleted += 1;
                } else {
                    cov.acct_excluded_never_existed += 1;
                }
            }
        }

        let acct_loc = if cur_oracle.accounts.contains_key(&acct.0.0) {
            snap.account_row_with_loc(acct).unwrap().map(|(_, l)| l)
        } else {
            None
        };
        let storage_root_empty = cur_oracle.storage_root(acct) == EMPTY_TRIE_HASH;
        for (slot, sout) in slot_outs {
            match sout {
                ProofOutcome::Included(_) => {
                    cov.non_empty_root_proofs += 1;
                    match acct_loc {
                        Some(StorageAnchorLoc::Inline) => cov.stor_included_inline += 1,
                        Some(StorageAnchorLoc::CoLocated) => cov.stor_included_colocated += 1,
                        Some(StorageAnchorLoc::MerkleTree) => cov.stor_included_merkletree += 1,
                        _ => {}
                    }
                }
                ProofOutcome::Excluded(reason) => {
                    cov.record_exclusion(reason);
                    if storage_root_empty {
                        cov.stor_excluded_empty_root += 1;
                    } else {
                        cov.non_empty_root_proofs += 1;
                        if deleted_live_slots.contains(&slot) {
                            cov.stor_excluded_deleted_live_slot_surviving_owner += 1;
                        } else {
                            cov.stor_excluded_never_existed_nonempty += 1;
                        }
                    }
                }
            }
        }
    };

    // --- Phase 0: Genesis empty DB non-inclusion proofs ---
    {
        let snap = db.begin_read(At::Head).unwrap();
        let empty_set = BTreeSet::new();
        for &a in &never_accts[..3] {
            record_query(
                &mut cov,
                &snap,
                &oracle,
                a,
                &never_slots[..2],
                0,
                None,
                false,
                false,
                &empty_set,
                "phase-0-genesis",
            );
        }
    }

    // --- Block 1: Seed Inline (4 slots), CoLocated (36 slots), MerkleTree (96 slots),
    //              Ext (2 slots), EOA (0 slots), DelResurrect (2 slots), + 16 cluster accts ---
    let mut seed_accts = vec![
        (inline_acct, Some(gen_adversarial_account(&mut rng))),
        (coloc_acct, Some(gen_adversarial_account(&mut rng))),
        (merkle_acct, Some(gen_adversarial_account(&mut rng))),
        (ext_acct, Some(gen_adversarial_account(&mut rng))),
        (eoa_acct, Some(gen_adversarial_account(&mut rng))),
        (del_resurrect_acct, Some(gen_adversarial_account(&mut rng))),
    ];
    for &a in &accounts_pool[6..22] {
        seed_accts.push((a, Some(gen_adversarial_account(&mut rng))));
    }
    let block1 = FlatBlockUpdate {
        parent,
        block_number: 1,
        block_hash: H256([0x01; 32]),
        accounts: seed_accts,
        storage: vec![
            (
                inline_acct,
                slots_pool[..4]
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1))))
                    .collect(),
            ),
            (
                coloc_acct,
                coloc_slots
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 100))))
                    .collect(),
            ),
            (
                merkle_acct,
                merkle_slots
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1000))))
                    .collect(),
            ),
            (
                ext_acct,
                vec![
                    (ext_slot_1, Some(U256::from_u64(0x1111))),
                    (ext_slot_2, Some(U256::from_u64(0x2222))),
                ],
            ),
            (
                del_resurrect_acct,
                vec![(slots_pool[10], Some(U256::from_u64(0x9999)))],
            ),
        ],
        wiped_storages: Vec::new(),
    };
    oracle.apply_flat_update(&block1);
    parent = db.commit_flat_v2(block1).unwrap().visible.block;
    assert_eq!(parent.state_root, oracle.state_root());

    // Build reusable query helper across Phases 1..=6.
    let run_phase_queries = |cov: &mut ProofCoverage,
                             snap: &ReadSnapshot,
                             cur_oracle: &YpWorldState,
                             phase_idx: usize,
                             check_layouts: bool,
                             del_acct_is_deleted: bool,
                             del_acct_is_resurrected: bool,
                             deleted_inline: &BTreeSet<SlotHash>,
                             deleted_coloc: &BTreeSet<SlotHash>,
                             deleted_merkle: &BTreeSet<SlotHash>,
                             tag: &str| {
        let empty_set = BTreeSet::new();

        // 1. Inline contract (live + deleted + absent slots)
        let mut q_inline = slots_pool[..4].to_vec();
        q_inline.extend_from_slice(&never_slots[..2]);
        record_query(
            cov,
            snap,
            cur_oracle,
            inline_acct,
            &q_inline,
            phase_idx,
            check_layouts.then_some(StorageAnchorLoc::Inline),
            false,
            false,
            deleted_inline,
            tag,
        );

        // 2. CoLocated contract (36 slots: query 16 live/deleted + 4 absent)
        let mut q_coloc = coloc_slots[..16].to_vec();
        q_coloc.extend_from_slice(&never_slots[..4]);
        record_query(
            cov,
            snap,
            cur_oracle,
            coloc_acct,
            &q_coloc,
            phase_idx,
            check_layouts.then_some(StorageAnchorLoc::CoLocated),
            false,
            false,
            deleted_coloc,
            tag,
        );

        // 3. MerkleTree contract (96 slots across D=1/2/3: query 30 live/deleted + 4 absent)
        let mut q_merkle = Vec::with_capacity(34);
        q_merkle.extend_from_slice(&merkle_slots[..12]); // D=3 (0xABC*)
        q_merkle.extend_from_slice(&merkle_slots[28..38]); // D=2 (0xAB*)
        q_merkle.extend_from_slice(&merkle_slots[56..64]); // D=1/base
        q_merkle.extend_from_slice(&never_slots[..4]);
        record_query(
            cov,
            snap,
            cur_oracle,
            merkle_acct,
            &q_merkle,
            phase_idx,
            check_layouts.then_some(StorageAnchorLoc::MerkleTree),
            false,
            false,
            deleted_merkle,
            tag,
        );

        // 4. Extension/Branch/Leaf exclusion torture contract!
        record_query(
            cov,
            snap,
            cur_oracle,
            ext_acct,
            &[ext_slot_1, ext_slot_2, ext_q_ext, ext_q_branch, ext_q_leaf],
            phase_idx,
            None,
            false,
            false,
            &empty_set,
            tag,
        );

        // 5. EOA (empty storage root)
        record_query(
            cov,
            snap,
            cur_oracle,
            eoa_acct,
            &never_slots[..2],
            phase_idx,
            None,
            false,
            false,
            &empty_set,
            tag,
        );

        // 6. Deleted / Resurrected lifecycle account!
        record_query(
            cov,
            snap,
            cur_oracle,
            del_resurrect_acct,
            &[slots_pool[10], never_slots[0]],
            phase_idx,
            None,
            del_acct_is_resurrected,
            del_acct_is_deleted,
            &empty_set,
            tag,
        );

        // 7. Cluster live accounts & colliding never-existed accounts!
        for &a in &accounts_pool[6..16] {
            record_query(
                cov,
                snap,
                cur_oracle,
                a,
                &[],
                phase_idx,
                None,
                false,
                false,
                &empty_set,
                tag,
            );
        }
        for &a in &never_accts {
            record_query(
                cov,
                snap,
                cur_oracle,
                a,
                &[],
                phase_idx,
                None,
                false,
                false,
                &empty_set,
                tag,
            );
        }
    };

    let empty_del = BTreeSet::new();

    // --- Phase 1: Pure in-memory overlay proofs ---
    run_phase_queries(
        &mut cov,
        &db.begin_read(At::Head).unwrap(),
        &oracle,
        1,
        false, // layout hints finalize at checkpoint; checked strictly in durable phases below
        false,
        false,
        &empty_del,
        &empty_del,
        &empty_del,
        "phase-1-overlay",
    );

    // --- Phase 2: Durable post-checkpoint v6 proofs (cold cache!) — ASSERT ALL 3 LAYOUTS! ---
    db.checkpoint_through(parent.hash).unwrap();
    db.clear_cache();
    {
        let snap = db.begin_read(At::Head).unwrap();
        run_phase_queries(
            &mut cov,
            &snap,
            &oracle,
            2,
            true, // strictly asserts Inline, CoLocated, AND MerkleTree!
            false,
            false,
            &empty_del,
            &empty_del,
            &empty_del,
            "phase-2-durable-cold",
        );
        // Full 96-slot MerkleTree + 36-slot CoLocated durable cold sweep!
        record_query(
            &mut cov,
            &snap,
            &oracle,
            merkle_acct,
            &merkle_slots,
            2,
            Some(StorageAnchorLoc::MerkleTree),
            false,
            false,
            &empty_del,
            "phase-2-durable-cold-merkle-all96",
        );
        record_query(
            &mut cov,
            &snap,
            &oracle,
            coloc_acct,
            &coloc_slots,
            2,
            Some(StorageAnchorLoc::CoLocated),
            false,
            false,
            &empty_del,
            "phase-2-durable-cold-coloc-all36",
        );
    }

    // --- Block 2: Delete live slots under surviving Inline, CoLocated, & MerkleTree owners +
    //              DELETE `del_resurrect_acct`! ---
    let mut del_inline_set = BTreeSet::new();
    del_inline_set.insert(slots_pool[1]);
    let mut del_coloc_set = BTreeSet::new();
    del_coloc_set.insert(coloc_slots[2]);
    del_coloc_set.insert(coloc_slots[5]);
    let mut del_merkle_set = BTreeSet::new();
    del_merkle_set.insert(merkle_slots[3]); // D=3 slot deleted under surviving owner!
    del_merkle_set.insert(merkle_slots[30]); // D=2 slot deleted under surviving owner!

    let block2 = FlatBlockUpdate {
        parent,
        block_number: 2,
        block_hash: H256([0x02; 32]),
        accounts: vec![(del_resurrect_acct, None)],
        storage: vec![
            (inline_acct, vec![(slots_pool[1], None)]),
            (
                coloc_acct,
                vec![(coloc_slots[2], None), (coloc_slots[5], Some(U256::ZERO))],
            ),
            (
                merkle_acct,
                vec![(merkle_slots[3], None), (merkle_slots[30], None)],
            ),
        ],
        wiped_storages: vec![del_resurrect_acct],
    };
    oracle.apply_flat_update(&block2);
    parent = commit_via_v2_session(&db, block2, &mut rng).visible.block;
    assert_eq!(parent.state_root, oracle.state_root());

    // --- Phase 3: Durable + live overlays (deleted live slots + deleted account!) ---
    run_phase_queries(
        &mut cov,
        &db.begin_read(At::Head).unwrap(),
        &oracle,
        3,
        false,
        true,
        false,
        &del_inline_set,
        &del_coloc_set,
        &del_merkle_set,
        "phase-3-durable-plus-overlays",
    );

    // Record block-2 state for reorg target, then commit blocks 3 & 4 (resurrecting `del_resurrect_acct`!).
    let reorg_target_block = parent;
    let reorg_target_oracle = oracle.clone();

    let block3 = FlatBlockUpdate {
        parent,
        block_number: 3,
        block_hash: H256([0x03; 32]),
        accounts: vec![(
            del_resurrect_acct,
            Some(AccountState {
                nonce: 77,
                balance: U256::from_u64(7777),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        storage: vec![
            (
                del_resurrect_acct,
                vec![(slots_pool[10], Some(U256::from_u64(0xAAAA)))],
            ),
            (
                merkle_acct,
                vec![(merkle_slots[0], Some(U256::from_u64(0xBBBB)))],
            ),
        ],
        wiped_storages: Vec::new(),
    };
    oracle.apply_flat_update(&block3);
    parent = db.commit_flat_v2(block3).unwrap().visible.block;
    assert_eq!(parent.state_root, oracle.state_root());

    // Verify resurrected account & live slots BEFORE reorg!
    run_phase_queries(
        &mut cov,
        &db.begin_read(At::Head).unwrap(),
        &oracle,
        3,
        false,
        false,
        true, // `del_resurrect_acct` resurrected!
        &del_inline_set,
        &del_coloc_set,
        &del_merkle_set,
        "phase-3b-resurrected-overlay",
    );

    // --- Phase 4: Reorg back `3 -> 2` and verify proofs post-reorg! ---
    assert_eq!(db.rollback(1).unwrap(), reorg_target_block);
    oracle = reorg_target_oracle;
    parent = reorg_target_block;
    run_phase_queries(
        &mut cov,
        &db.begin_read(At::Head).unwrap(),
        &oracle,
        4,
        false,
        true,
        false,
        &del_inline_set,
        &del_coloc_set,
        &del_merkle_set,
        "phase-4-post-reorg",
    );

    // --- Phase 5: Checkpoint, cold reopen (`Database::open`), and verify ALL 3 layouts + proofs! ---
    db.checkpoint_through(parent.hash).unwrap();
    db.shutdown().unwrap();
    drop(db);
    let reopen_store = Arc::new(PosixFileStore::open(&dat).unwrap());
    db = Database::open(reopen_store, cfg).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), oracle.state_root());
    db.clear_cache();
    run_phase_queries(
        &mut cov,
        &db.begin_read(At::Head).unwrap(),
        &oracle,
        5,
        true, // strictly re-verifies Inline, CoLocated, AND MerkleTree after cold reopen!
        true,
        false,
        &del_inline_set,
        &del_coloc_set,
        &del_merkle_set,
        "phase-5-cold-reopen",
    );

    // --- Phase 6: Private `StateBranch` resurrecting `del_resurrect_acct` + deleting another slot ---
    let base_branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let mut del_inline_br = del_inline_set.clone();
    del_inline_br.insert(slots_pool[2]);
    let br_update = FlatBlockUpdate {
        parent: base_branch.block(),
        block_number: base_branch.block().number + 1,
        block_hash: H256([0xB6; 32]),
        accounts: vec![(
            del_resurrect_acct,
            Some(AccountState {
                nonce: 88,
                balance: U256::from_u64(8888),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        storage: vec![
            (inline_acct, vec![(slots_pool[2], None)]),
            (
                del_resurrect_acct,
                vec![(slots_pool[10], Some(U256::from_u64(0xCCCC)))],
            ),
        ],
        wiped_storages: Vec::new(),
    };
    let mut br_oracle = oracle.clone();
    br_oracle.apply_flat_update(&br_update);
    let child_branch = base_branch.apply(&br_update).unwrap();
    run_phase_queries(
        &mut cov,
        child_branch.snapshot(),
        &br_oracle,
        6,
        false,
        false,
        true,
        &del_inline_br,
        &del_coloc_set,
        &del_merkle_set,
        "phase-6-state-branch",
    );
    assert_eq!(db.head_block().state_root, oracle.state_root());

    // Run one more dense pass over the remaining `merkle_slots` + `coloc_slots` on cold reopen so
    // non-empty-root verified proofs comfortably exceed 1,000!
    {
        let snap = db.begin_read(At::Head).unwrap();
        record_query(
            &mut cov,
            &snap,
            &oracle,
            merkle_acct,
            &merkle_slots,
            5,
            Some(StorageAnchorLoc::MerkleTree),
            false,
            false,
            &del_merkle_set,
            "phase-5-dense-merkle-all96",
        );
        record_query(
            &mut cov,
            &snap,
            &oracle,
            coloc_acct,
            &coloc_slots,
            5,
            Some(StorageAnchorLoc::CoLocated),
            false,
            false,
            &del_coloc_set,
            "phase-5-dense-coloc-all36",
        );
        // Also verify all 96+36 slots on the private `StateBranch`!
        record_query(
            &mut cov,
            child_branch.snapshot(),
            &br_oracle,
            merkle_acct,
            &merkle_slots,
            6,
            None,
            false,
            false,
            &del_merkle_set,
            "phase-6-branch-merkle-all96",
        );
        record_query(
            &mut cov,
            child_branch.snapshot(),
            &br_oracle,
            coloc_acct,
            &coloc_slots,
            6,
            None,
            false,
            false,
            &del_coloc_set,
            "phase-6-branch-coloc-all36",
        );
        // And verify on durable cold cache pass again with fresh mutated overlay!
        let mut extra_branch = child_branch.fork();
        let extra_u = FlatBlockUpdate {
            parent: extra_branch.block(),
            block_number: extra_branch.block().number + 1,
            block_hash: H256([0xB7; 32]),
            accounts: Vec::new(),
            storage: vec![(
                merkle_acct,
                vec![(merkle_slots[5], Some(U256::from_u64(0x5555)))],
            )],
            wiped_storages: Vec::new(),
        };
        let mut extra_oracle = br_oracle.clone();
        extra_oracle.apply_flat_update(&extra_u);
        extra_branch = extra_branch.apply(&extra_u).unwrap();
        record_query(
            &mut cov,
            extra_branch.snapshot(),
            &extra_oracle,
            merkle_acct,
            &merkle_slots,
            6,
            None,
            false,
            false,
            &del_merkle_set,
            "phase-6-branch2-merkle-all96",
        );
    }

    // Assert POSITIVE WITNESSES in EVERY SINGLE MANDATORY COVERAGE CATEGORY!
    assert!(
        cov.acct_included_existing > 0,
        "missing acct_included_existing: {cov:?}"
    );
    assert!(
        cov.acct_included_resurrected > 0,
        "missing acct_included_resurrected: {cov:?}"
    );
    assert!(
        cov.acct_excluded_deleted > 0,
        "missing acct_excluded_deleted: {cov:?}"
    );
    assert!(
        cov.acct_excluded_never_existed > 0,
        "missing acct_excluded_never_existed: {cov:?}"
    );
    assert!(
        cov.stor_included_inline > 0,
        "missing stor_included_inline: {cov:?}"
    );
    assert!(
        cov.stor_included_colocated > 0,
        "missing stor_included_colocated: {cov:?}"
    );
    assert!(
        cov.stor_included_merkletree > 0,
        "missing stor_included_merkletree: {cov:?}"
    );
    assert!(
        cov.stor_excluded_deleted_live_slot_surviving_owner > 0,
        "missing deleted live slot under surviving owner: {cov:?}"
    );
    assert!(
        cov.stor_excluded_never_existed_nonempty > 0,
        "missing never-existed slot on non-empty storage: {cov:?}"
    );
    assert!(
        cov.stor_excluded_empty_root > 0,
        "missing empty-root storage exclusion: {cov:?}"
    );
    assert!(
        cov.excl_empty_root > 0,
        "missing ExclusionReason::EmptyRoot: {cov:?}"
    );
    assert!(
        cov.excl_branch_empty_slot > 0,
        "missing ExclusionReason::BranchEmptySlot: {cov:?}"
    );
    assert!(
        cov.excl_extension_divergence > 0,
        "missing ExclusionReason::ExtensionDivergence: {cov:?}"
    );
    assert!(
        cov.excl_leaf_key_mismatch > 0,
        "missing ExclusionReason::LeafKeyMismatch: {cov:?}"
    );
    for (p_idx, &count) in cov.phases_seen.iter().enumerate() {
        assert!(count > 0, "phase {p_idx} had 0 verified proofs: {cov:?}");
    }
    assert!(
        cov.non_empty_root_proofs >= 1_000,
        "expected >= 1,000 NON-EMPTY-ROOT verified get_proof_v6 proofs, got {} ({cov:?})",
        cov.non_empty_root_proofs
    );

    drop(child_branch);
    drop(base_branch);
    db.shutdown().unwrap();
}

// ============================================================================
// Test 6: `PreparedProofsV2` Kept While The Database Moves On
// ============================================================================

#[test]
fn s6_diff_fuzz_prepared_proofs_outlive_commits_reorgs_checkpoints_and_compaction() {
    /// Proofs prepared at some height and the oracle's copy of that state.
    struct Kept {
        block: BlockId,
        prepared: PreparedProofsV2,
        oracle: YpWorldState,
    }

    let mut rng = SplitMix64::new(0x56_4EE9_7001);
    let accounts_pool = build_adversarial_accounts(&mut rng);
    let slots_pool = build_adversarial_slots(&mut rng);
    let universe = FuzzUniverse {
        accounts: &accounts_pool,
        slots: &slots_pool,
    };
    let dir = tempfile::tempdir().unwrap();
    let store = PosixFileStore::create_new(dir.path().join("s6_prepared.dat")).unwrap();
    let cfg = Config {
        cache_bytes: 4 * 1024 * 1024,
        checkpoint_lag: Some(3),
        auto_checkpoint: true,
        async_checkpoint: true,
        ..Config::default()
    };
    let genesis = BlockId {
        number: 0,
        hash: H256([0x9E; 32]),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(Arc::new(store), cfg, genesis).unwrap();
    let mut history: Vec<(BlockId, YpWorldState)> = vec![(genesis, YpWorldState::default())];
    let mut kept: Vec<Kept> = Vec::new();
    // Accounts that fill neighbouring pages. Many are deleted later, so compaction has work.
    let filler: Vec<AccountHash> = (0..500)
        .map(|_| {
            let mut h = rng.next_bytes32();
            h[0] = 0xC7;
            AccountHash(H256(h))
        })
        .collect();
    let (mut verified, mut orphaned, mut reorgs, mut merges) = (0usize, 0usize, 0usize, 0u64);

    // Live, deleted and never-seen accounts and slots, with repeats.
    let request = |rng: &mut SplitMix64| -> (AccountHash, Vec<SlotHash>) {
        let mut acct = accounts_pool[rng.gen_range(accounts_pool.len())];
        if rng.gen_bool(1, 6) {
            acct.0.0[31] ^= 0x5A;
        }
        let mut slots: Vec<SlotHash> = (0..rng.gen_range(24))
            .map(|_| slots_pool[rng.gen_range(slots_pool.len())])
            .collect();
        for slot in &mut slots {
            if rng.gen_bool(1, 8) {
                slot.0.0[rng.gen_range(32)] ^= 0x21;
            }
        }
        (acct, slots)
    };
    let verify = |kept: &Kept, requests: &[(AccountHash, Vec<SlotHash>)], ctx: &str| {
        assert_eq!(
            kept.prepared.state_root(),
            kept.oracle.state_root(),
            "{ctx}"
        );
        let batch: Vec<(AccountHash, &[SlotHash])> =
            requests.iter().map(|(a, s)| (*a, s.as_slice())).collect();
        let proofs = kept.prepared.prove_many(&batch).expect("prove_many");
        assert_eq!(proofs.len(), requests.len());
        for ((acct, slots), proof) in requests.iter().zip(&proofs) {
            assert_eq!(proof.account, *acct);
            assert_prepared_matches(&kept.prepared, proof, slots, ctx);
            assert_proof_verified_by_oracle(proof, &kept.oracle, *acct, slots, ctx);
        }
        proofs.len()
    };

    for step in 0u64..90 {
        // Roll back unsealed blocks. Proofs prepared on them keep answering for the orphans.
        let unsealed = db.unsealed_overlay_count();
        if unsealed > 0 && rng.gen_bool(1, 4) {
            let depth = 1 + rng.gen_range(unsealed);
            let head = db.rollback(depth).expect("rollback unsealed blocks");
            history.truncate(history.len() - depth);
            assert_eq!(head, history.last().unwrap().0);
            reorgs += 1;
        }
        let (parent, state) = history.last().unwrap().clone();
        let number = parent.number + 1;
        let salt = 0x9E00_0000 + step;
        let (mut update, _) =
            gen_adversarial_block(&mut rng, parent, number, salt, &universe, &state, 12);
        if history.len() == 1 {
            let new = filler.iter().map(|&a| (a, Some(AccountState::default())));
            update.accounts.extend(new);
        } else if step >= 30 && state.accounts.contains_key(&filler[0].0.0) {
            update
                .accounts
                .extend(filler[..200].iter().map(|&a| (a, None)));
        }
        let mut next = state;
        next.apply_flat_update(&update);
        let receipt = db.commit_flat_v2(update).expect("commit_flat_v2");
        let block = receipt.visible.block;
        assert_eq!(block.state_root, next.state_root(), "step {step}");
        history.push((block, next.clone()));

        if step.is_multiple_of(5) {
            let snap = db.begin_read(At::Head).unwrap();
            kept.push(Kept {
                block,
                prepared: snap.prepare_proofs_v2().expect("prepare_proofs_v2"),
                oracle: next,
            });
        }
        if step.is_multiple_of(9) {
            let report = db.compact_underfilled_pages(95, 64).expect("compact");
            merges += report.pages_merged;
        }
        if step.is_multiple_of(13) {
            db.clear_cache();
        }
        // The newest one and one picked at random.
        for i in [kept.len() - 1, rng.gen_range(kept.len())] {
            let requests: Vec<_> = (0..3).map(|_| request(&mut rng)).collect();
            let ctx = format!("step {step}, kept at block {}", kept[i].block.number);
            verified += verify(&kept[i], &requests, &ctx);
        }
    }

    db.checkpoint_through(db.head_block().hash).unwrap();
    let report = db.compact_underfilled_pages(95, 256).expect("compact");
    merges += report.pages_merged;
    db.clear_cache();
    for k in &kept {
        let ctx = format!("final, kept at block {}", k.block.number);
        let requests: Vec<_> = accounts_pool
            .iter()
            .map(|&acct| (acct, slots_pool.clone()))
            .collect();
        verified += verify(k, &requests, &ctx);
        orphaned += usize::from(!history.iter().any(|(block, _)| *block == k.block));
    }
    assert!(verified >= 1_000, "verified {verified} proofs");
    assert!(orphaned >= 2, "{orphaned} kept proofs outlived their block");
    assert!(
        reorgs >= 10 && merges > 0,
        "{reorgs} reorgs, {merges} merges"
    );
    assert!(db.total_checkpoints() >= 10);
    drop(kept);
    db.shutdown().unwrap();
}
