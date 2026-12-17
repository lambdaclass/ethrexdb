use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use ethrexdb::{
    AccountHash, AccountState, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, SlotHash, U256, keccak256,
};
use serde::{Deserialize, Serialize};

/// Deterministic xoshiro256** PRNG (zero external crate variance across versions).
#[derive(Clone, Copy, Debug)]
pub struct SplitRng {
    s: [u64; 4],
}

impl SplitRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut s = [0u64; 4];
        for lane in &mut s {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *lane = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Exact Zipf(s) rejection sampler over the full discrete domain `0..n` (Hörmann & Derflinger,
/// ACM TOMS 1996, exact discrete probabilities for every `k in 1..=n`, zero unreachable tail).
pub struct ExactZipfSampler {
    n: usize,
    q: f64,
    one_minus_q: f64,
    h_x1: f64,
    h_xm: f64,
    s_cap: f64,
}

impl ExactZipfSampler {
    pub fn new(n: usize, q: f64) -> Self {
        assert!(q > 1.0, "ExactZipfSampler requires exponent q > 1.0");
        let n = n.max(1);
        let one_minus_q = 1.0 - q;
        let h_fn = |x: f64| (one_minus_q * x.ln()).exp_m1() / one_minus_q;
        let h_x1 = h_fn(1.5) - 1.0;
        let h_xm = h_fn((n as f64) + 0.5);
        let s_cap = 1.0 - Self::h_inv_raw(h_fn(1.5) - (-q * 2.0_f64.ln()).exp(), one_minus_q);
        Self {
            n,
            q,
            one_minus_q,
            h_x1,
            h_xm,
            s_cap,
        }
    }

    #[inline]
    fn h_raw(x: f64, one_minus_q: f64) -> f64 {
        (one_minus_q * x.ln()).exp_m1() / one_minus_q
    }

    #[inline]
    fn h_inv_raw(x: f64, one_minus_q: f64) -> f64 {
        ((one_minus_q * x).ln_1p() / one_minus_q).exp()
    }

    /// Returns a 0-based rank in `0..self.n` with exact PMF `P(rank = r) ∝ (r + 1)^(-q)`.
    #[inline]
    pub fn sample(&self, rng: &mut SplitRng) -> usize {
        if self.n <= 1 {
            return 0;
        }
        loop {
            let u = self.h_xm + rng.next_f64() * (self.h_x1 - self.h_xm);
            let x = Self::h_inv_raw(u, self.one_minus_q);
            let k = (x + 0.5).floor();
            if k < 1.0 {
                continue;
            }
            let k_usize = k as usize;
            if k_usize > self.n {
                continue;
            }
            if k - x <= self.s_cap {
                return k_usize - 1;
            }
            if u >= Self::h_raw(k + 0.5, self.one_minus_q) - (-self.q * k.ln()).exp() {
                return k_usize - 1;
            }
        }
    }
}

/// Bijective permutation of `0..n` using modular coprime affine scramble so Zipf ranks spread
/// across contracts and slots rather than landing exclusively inside Contract #0.
#[inline]
pub fn permute_ordinal(rank: usize, n: usize, seed: u64) -> usize {
    if n <= 1 {
        return 0;
    }
    // Use a prime stride coprime to `n` (find first odd prime-like multiplier >= 1_000_003).
    let mut step = ((seed as usize) | 1) % n;
    if step == 0 {
        step = 1;
    }
    while gcd(step, n) != 1 {
        step = (step + 2) % n;
        if step == 0 {
            step = 1;
        }
    }
    let offset = (seed.rotate_left(17) as usize) % n;
    ((rank as u128 * step as u128 + offset as u128) % (n as u128)) as usize
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Full-byte cryptographic parity accumulator (Keccak-256 over every byte of every returned value,
/// leaving zero bytes unchecked).
#[derive(Clone, Debug)]
pub struct ParityHasher {
    state: [u8; 32],
    count: u64,
}

impl ParityHasher {
    pub fn new() -> Self {
        Self {
            state: [0u8; 32],
            count: 0,
        }
    }

    #[inline]
    pub fn update(&mut self, val: Option<&[u8]>) {
        self.count = self.count.wrapping_add(1);
        let mut buf = [0u8; 32 + 1 + 104];
        buf[0..32].copy_from_slice(&self.state);
        match val {
            Some(bytes) => {
                debug_assert!(bytes.len() <= 104);
                buf[32] = bytes.len() as u8;
                buf[33..33 + bytes.len()].copy_from_slice(bytes);
                self.state = keccak256(&buf[..33 + bytes.len()]).0;
            }
            None => {
                buf[32] = 0xFF;
                self.state = keccak256(&buf[..33]).0;
            }
        }
    }

    pub fn finish_hex(&self) -> String {
        let mut s = String::with_capacity(66);
        s.push_str("0x");
        for b in self.state {
            use std::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

/// Dataset specification and exact deterministic Ethereum-shaped state layout.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetSpec {
    /// Hex string (`0x...`) to prevent IEEE-754 53-bit precision loss in JavaScript.
    pub seed_hex: String,
    pub num_accounts: usize,
    pub num_slots: usize,
    pub mega_contracts: usize,
    pub mega_slots_each: usize,
    pub medium_contracts: usize,
    pub medium_slots_each: usize,
    pub small_contracts: usize,
    pub small_slots_each: usize,
    pub logical_account_bytes: u64,
    pub logical_storage_bytes: u64,
    pub logical_total_bytes: u64,
    /// 8-byte Keccak-256 prefix over layout parameters and boundary keys.
    pub dataset_keccak256_prefix: String,
}

/// Fixed 104-byte canonical account value used across unauthenticated KV stores
/// (`nonce[8] || balance[32] || storage_root[32] || code_hash[32]`).
pub const ACCOUNT_VAL_LEN: usize = 104;

#[inline]
pub fn encode_account_kv(acct: &AccountState) -> [u8; ACCOUNT_VAL_LEN] {
    let mut out = [0u8; ACCOUNT_VAL_LEN];
    out[0..8].copy_from_slice(&acct.nonce.to_be_bytes());
    out[8..40].copy_from_slice(&acct.balance.0);
    out[40..72].copy_from_slice(&acct.storage_root.0);
    out[72..104].copy_from_slice(&acct.code_hash.0);
    out
}

#[inline]
pub fn decode_account_kv(bytes: &[u8]) -> AccountState {
    assert_eq!(bytes.len(), ACCOUNT_VAL_LEN);
    let nonce = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
    let balance = U256(bytes[8..40].try_into().unwrap());
    let storage_root = H256(bytes[40..72].try_into().unwrap());
    let code_hash = H256(bytes[72..104].try_into().unwrap());
    AccountState {
        nonce,
        balance,
        storage_root,
        code_hash,
    }
}

#[inline]
pub fn account_hash_for_idx(seed: u64, idx: usize) -> AccountHash {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(b"ETHACCT1");
    buf[8..16].copy_from_slice(&seed.to_le_bytes());
    buf[16..24].copy_from_slice(&(idx as u64).to_le_bytes());
    AccountHash(keccak256(&buf))
}

#[inline]
pub fn slot_hash_for_idx(seed: u64, acct_idx: usize, slot_idx: usize) -> SlotHash {
    let mut buf = [0u8; 32];
    buf[0..8].copy_from_slice(b"ETHSLOT1");
    buf[8..16].copy_from_slice(&seed.to_le_bytes());
    buf[16..24].copy_from_slice(&(acct_idx as u64).to_le_bytes());
    buf[24..32].copy_from_slice(&(slot_idx as u64).to_le_bytes());
    SlotHash(keccak256(&buf))
}

#[inline]
pub fn missing_slot_hash(seed: u64, miss_idx: usize) -> SlotHash {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(b"ETHMISS1");
    buf[8..16].copy_from_slice(&seed.to_le_bytes());
    buf[16..24].copy_from_slice(&(miss_idx as u64).to_le_bytes());
    SlotHash(keccak256(&buf))
}

#[inline]
pub fn slot_value_for_idx(seed: u64, acct_idx: usize, slot_idx: usize) -> U256 {
    let mix = (acct_idx as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((slot_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(seed);
    if (mix & 1) == 0 {
        let mut bytes = [0u8; 32];
        let val = (mix | 1) & 0x0000_FFFF_FFFF_FFFF;
        bytes[24..32].copy_from_slice(&val.to_be_bytes());
        U256(bytes)
    } else {
        let mut buf = [0u8; 24];
        buf[0..8].copy_from_slice(&seed.to_le_bytes());
        buf[8..16].copy_from_slice(&(acct_idx as u64).to_le_bytes());
        buf[16..24].copy_from_slice(&(slot_idx as u64).to_le_bytes());
        let mut h = keccak256(&buf).0;
        if h == [0u8; 32] {
            h[31] = 1;
        }
        U256(h)
    }
}

#[inline]
pub fn account_state_for_idx(seed: u64, acct_idx: usize, has_storage: bool) -> AccountState {
    let mut bal = [0u8; 32];
    let eth_wei = ((acct_idx as u64).wrapping_add(1)).wrapping_mul(1_000_000_000_000_000);
    bal[24..32].copy_from_slice(&eth_wei.to_be_bytes());
    let code_hash = if has_storage {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&seed.to_le_bytes());
        buf[8..16].copy_from_slice(&(acct_idx as u64).to_le_bytes());
        keccak256(&buf)
    } else {
        EMPTY_KECCAK_HASH
    };
    AccountState {
        nonce: (acct_idx as u64) % 4096 + 1,
        balance: U256(bal),
        storage_root: EMPTY_TRIE_HASH,
        code_hash,
    }
}

#[inline]
pub fn make_storage_kv_key(acct: AccountHash, slot: SlotHash) -> [u8; 64] {
    let mut key = [0u8; 64];
    key[0..32].copy_from_slice(&acct.0.0);
    key[32..64].copy_from_slice(&slot.0.0);
    key
}

/// Contract-size distribution matching Ethereum Mainnet skew (mega-contracts + medium + small + EOAs).
#[derive(Clone, Debug)]
pub struct ContractLayout {
    pub seed: u64,
    pub num_accounts: usize,
    pub mega_contracts: usize,
    pub mega_slots_each: usize,
    pub medium_contracts: usize,
    pub medium_slots_each: usize,
    pub small_contracts: usize,
    pub small_slots_each: usize,
}

impl ContractLayout {
    pub fn build(seed: u64, num_accounts: usize, target_slots: usize) -> Self {
        assert!(
            num_accounts >= 3 && target_slots >= 3,
            "dataset requires at least 3 accounts and 3 slots"
        );
        let mega_contracts = (num_accounts / 2_000).clamp(1, 100);
        let medium_contracts = (num_accounts / 100).clamp(1, 2_000);
        let small_contracts = (num_accounts / 4)
            .min(num_accounts.saturating_sub(mega_contracts + medium_contracts))
            .max(1);

        let mega_slots_each = ((target_slots / 4) / mega_contracts).max(1);
        let medium_slots_each = ((target_slots / 2) / medium_contracts).max(1);
        let rem = target_slots.saturating_sub(
            mega_contracts * mega_slots_each + medium_contracts * medium_slots_each,
        );
        let small_slots_each = (rem / small_contracts).max(1);

        Self {
            seed,
            num_accounts,
            mega_contracts,
            mega_slots_each,
            medium_contracts,
            medium_slots_each,
            small_contracts,
            small_slots_each,
        }
    }

    pub fn total_slots(&self) -> usize {
        self.mega_contracts * self.mega_slots_each
            + self.medium_contracts * self.medium_slots_each
            + self.small_contracts * self.small_slots_each
    }

    pub fn total_contracts(&self) -> usize {
        self.mega_contracts + self.medium_contracts + self.small_contracts
    }

    #[inline]
    pub fn slots_for_account(&self, acct_idx: usize) -> usize {
        if acct_idx < self.mega_contracts {
            self.mega_slots_each
        } else if acct_idx < self.mega_contracts + self.medium_contracts {
            self.medium_slots_each
        } else if acct_idx < self.total_contracts() {
            self.small_slots_each
        } else {
            0
        }
    }

    #[inline]
    pub fn ordinal_to_slot(&self, ordinal: usize) -> (usize, usize) {
        let mega_total = self.mega_contracts * self.mega_slots_each;
        if ordinal < mega_total {
            return (
                ordinal / self.mega_slots_each,
                ordinal % self.mega_slots_each,
            );
        }
        let med_off = ordinal - mega_total;
        let med_total = self.medium_contracts * self.medium_slots_each;
        if med_off < med_total {
            return (
                self.mega_contracts + med_off / self.medium_slots_each,
                med_off % self.medium_slots_each,
            );
        }
        let small_off = med_off - med_total;
        (
            self.mega_contracts + self.medium_contracts + small_off / self.small_slots_each,
            small_off % self.small_slots_each,
        )
    }

    pub fn sorted_accounts(&self) -> Vec<(AccountHash, usize)> {
        let mut v: Vec<(AccountHash, usize)> = (0..self.num_accounts)
            .map(|i| (account_hash_for_idx(self.seed, i), i))
            .collect();
        v.sort_unstable_by_key(|(h, _)| *h);
        v
    }

    pub fn sorted_slots_for_account(&self, acct_idx: usize) -> Vec<(SlotHash, U256)> {
        let n = self.slots_for_account(acct_idx);
        let mut slots = Vec::with_capacity(n);
        for s in 0..n {
            slots.push((
                slot_hash_for_idx(self.seed, acct_idx, s),
                slot_value_for_idx(self.seed, acct_idx, s),
            ));
        }
        slots.sort_unstable_by_key(|(h, _)| *h);
        slots
    }

    pub fn dataset_spec(&self) -> DatasetSpec {
        let num_slots = self.total_slots();
        let logical_account_bytes = (self.num_accounts as u64) * (32 + ACCOUNT_VAL_LEN as u64);
        let logical_storage_bytes = (num_slots as u64) * (64 + 32);
        let mut fp_buf = Vec::with_capacity(128);
        fp_buf.extend_from_slice(&self.seed.to_le_bytes());
        fp_buf.extend_from_slice(&(self.num_accounts as u64).to_le_bytes());
        fp_buf.extend_from_slice(&(num_slots as u64).to_le_bytes());
        fp_buf.extend_from_slice(&account_hash_for_idx(self.seed, 0).0.0);
        fp_buf.extend_from_slice(
            &account_hash_for_idx(self.seed, self.num_accounts.saturating_sub(1))
                .0
                .0,
        );
        fp_buf.extend_from_slice(&slot_hash_for_idx(self.seed, 0, 0).0.0);
        let h = keccak256(&fp_buf);
        let fp_hex = format!(
            "0x{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            h.0[0], h.0[1], h.0[2], h.0[3], h.0[4], h.0[5], h.0[6], h.0[7]
        );
        DatasetSpec {
            seed_hex: format!("0x{:016x}", self.seed),
            num_accounts: self.num_accounts,
            num_slots,
            mega_contracts: self.mega_contracts,
            mega_slots_each: self.mega_slots_each,
            medium_contracts: self.medium_contracts,
            medium_slots_each: self.medium_slots_each,
            small_contracts: self.small_contracts,
            small_slots_each: self.small_slots_each,
            logical_account_bytes,
            logical_storage_bytes,
            logical_total_bytes: logical_account_bytes + logical_storage_bytes,
            dataset_keccak256_prefix: fp_hex,
        }
    }
}

/// Pre-generated, pre-sorted binary fixture shared identically by EVERY engine during bulk load
/// so zero synthetic Keccak-256 generation or sorting happens inside any engine's timed ingest!
///
/// Format:
/// - `[0..256*16]`: 256 shard index entries `(offset: u64, account_count: u64)` (4,096 bytes)
/// - Followed by 256 contiguous shards in ascending `AccountHash` order; within each shard,
///   every account record is:
///   `acct_hash[32] || acct_kv[104] || slot_count[u32 LE] || slot_count * (slot_hash[32] || val[32])`
pub const FIXTURE_HEADER_BYTES: usize = 256 * 16;

pub fn write_sorted_fixture(layout: &ContractLayout, path: &Path) -> io::Result<()> {
    let sorted_accounts = layout.sorted_accounts();
    let mut f = BufWriter::with_capacity(4 * 1024 * 1024, File::create(path)?);
    let mut shard_index = [(0u64, 0u64); 256];
    // Reserve header
    f.write_all(&[0u8; FIXTURE_HEADER_BYTES])?;
    let mut pos = FIXTURE_HEADER_BYTES as u64;

    let mut cursor = 0usize;
    for (b, slot) in shard_index.iter_mut().enumerate() {
        let start_off = pos;
        let mut acct_count = 0u64;
        while cursor < sorted_accounts.len() && sorted_accounts[cursor].0.0.0[0] as usize == b {
            let (ah, a_idx) = sorted_accounts[cursor];
            cursor += 1;
            acct_count += 1;
            let has_stor = layout.slots_for_account(a_idx) > 0;
            let st = account_state_for_idx(layout.seed, a_idx, has_stor);
            let encoded_acct = encode_account_kv(&st);
            let slots = if has_stor {
                layout.sorted_slots_for_account(a_idx)
            } else {
                Vec::new()
            };
            f.write_all(&ah.0.0)?;
            f.write_all(&encoded_acct)?;
            f.write_all(&(slots.len() as u32).to_le_bytes())?;
            pos += 32 + ACCOUNT_VAL_LEN as u64 + 4;
            for (sh, val) in slots {
                f.write_all(&sh.0.0)?;
                f.write_all(&val.0)?;
                pos += 64;
            }
        }
        *slot = (start_off, acct_count);
    }
    f.flush()?;
    let mut inner = f.into_inner().map_err(|e| e.into_error())?;
    inner.seek(SeekFrom::Start(0))?;
    let mut hdr = [0u8; FIXTURE_HEADER_BYTES];
    for (i, &(off, cnt)) in shard_index.iter().enumerate() {
        hdr[i * 16..i * 16 + 8].copy_from_slice(&off.to_le_bytes());
        hdr[i * 16 + 8..i * 16 + 16].copy_from_slice(&cnt.to_le_bytes());
    }
    inner.write_all(&hdr)?;
    inner.sync_all()?;
    Ok(())
}

pub fn read_fixture_index(path: &Path) -> io::Result<[(u64, u64); 256]> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; FIXTURE_HEADER_BYTES];
    f.read_exact(&mut hdr)?;
    let mut out = [(0u64, 0u64); 256];
    for (i, slot) in out.iter_mut().enumerate() {
        let off = u64::from_le_bytes(hdr[i * 16..i * 16 + 8].try_into().unwrap());
        let cnt = u64::from_le_bytes(hdr[i * 16 + 8..i * 16 + 16].try_into().unwrap());
        *slot = (off, cnt);
    }
    Ok(out)
}

/// Streaming reader over a single shard (`0..256`) or all shards of the pre-sorted fixture.
pub struct FixtureShardReader {
    reader: BufReader<File>,
    remaining_accounts: u64,
}

impl FixtureShardReader {
    pub fn open_shard(path: &Path, offset: u64, account_count: u64) -> io::Result<Self> {
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(offset))?;
        Ok(Self {
            reader: BufReader::with_capacity(256 * 1024, f),
            remaining_accounts: account_count,
        })
    }

    pub fn next_account(
        &mut self,
        slots_buf: &mut Vec<(SlotHash, U256)>,
    ) -> io::Result<Option<(AccountHash, [u8; ACCOUNT_VAL_LEN])>> {
        if self.remaining_accounts == 0 {
            return Ok(None);
        }
        self.remaining_accounts -= 1;
        let mut ah_bytes = [0u8; 32];
        let mut acct_bytes = [0u8; ACCOUNT_VAL_LEN];
        let mut cnt_bytes = [0u8; 4];
        self.reader.read_exact(&mut ah_bytes)?;
        self.reader.read_exact(&mut acct_bytes)?;
        self.reader.read_exact(&mut cnt_bytes)?;
        let n_slots = u32::from_le_bytes(cnt_bytes) as usize;
        slots_buf.clear();
        slots_buf.reserve(n_slots);
        let mut pair = [0u8; 64];
        for _ in 0..n_slots {
            self.reader.read_exact(&mut pair)?;
            let sh = SlotHash(H256(pair[0..32].try_into().unwrap()));
            let val = U256(pair[32..64].try_into().unwrap());
            slots_buf.push((sh, val));
        }
        Ok(Some((AccountHash(H256(ah_bytes)), acct_bytes)))
    }
}

/// Deterministic query vectors shared verbatim across every engine to guarantee apples-to-apples
/// access patterns and exact full-value Keccak-256 checksum parity.
pub struct QuerySuite {
    pub warm_zipf_storage_warmup: Vec<(AccountHash, SlotHash)>,
    pub warm_zipf_storage: Vec<(AccountHash, SlotHash)>,
    pub warm_zipf_accounts_warmup: Vec<AccountHash>,
    pub warm_zipf_accounts: Vec<AccountHash>,
    pub os_uniform_storage: Vec<(AccountHash, SlotHash)>,
    pub cold_uniform_storage: Vec<(AccountHash, SlotHash)>,
    pub cold_batches: Vec<Vec<(AccountHash, SlotHash)>>,
    pub warm_missing_storage: Vec<(AccountHash, SlotHash)>,
    pub cold_missing_storage: Vec<(AccountHash, SlotHash)>,
}

impl QuerySuite {
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        layout: &ContractLayout,
        warm_ops: usize,
        os_ops: usize,
        cold_ops: usize,
        miss_warm_ops: usize,
        miss_cold_ops: usize,
        batch_count: usize,
        batch_size: usize,
    ) -> Self {
        let total_slots = layout.total_slots();
        let total_contracts = layout.total_contracts();
        let mut rng = SplitRng::from_seed(layout.seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let zipf_slots = ExactZipfSampler::new(total_slots, 1.05);
        let zipf_accts = ExactZipfSampler::new(layout.num_accounts, 1.05);

        let warmup_stor_len = warm_ops.min(50_000);
        let mut warm_zipf_storage_warmup = Vec::with_capacity(warmup_stor_len);
        for _ in 0..warmup_stor_len {
            let rank = zipf_slots.sample(&mut rng);
            let ord = permute_ordinal(rank, total_slots, layout.seed ^ 0x1111_2222);
            let (a, s) = layout.ordinal_to_slot(ord);
            warm_zipf_storage_warmup.push((
                account_hash_for_idx(layout.seed, a),
                slot_hash_for_idx(layout.seed, a, s),
            ));
        }

        let mut warm_zipf_storage = Vec::with_capacity(warm_ops);
        for _ in 0..warm_ops {
            let rank = zipf_slots.sample(&mut rng);
            let ord = permute_ordinal(rank, total_slots, layout.seed ^ 0x1111_2222);
            let (a, s) = layout.ordinal_to_slot(ord);
            warm_zipf_storage.push((
                account_hash_for_idx(layout.seed, a),
                slot_hash_for_idx(layout.seed, a, s),
            ));
        }

        let acct_ops = (warm_ops / 4).max(1);
        let warmup_acct_len = acct_ops.min(15_000);
        let mut warm_zipf_accounts_warmup = Vec::with_capacity(warmup_acct_len);
        for _ in 0..warmup_acct_len {
            let rank = zipf_accts.sample(&mut rng);
            let a = permute_ordinal(rank, layout.num_accounts, layout.seed ^ 0x3333_4444);
            warm_zipf_accounts_warmup.push(account_hash_for_idx(layout.seed, a));
        }

        let mut warm_zipf_accounts = Vec::with_capacity(acct_ops);
        for _ in 0..acct_ops {
            let rank = zipf_accts.sample(&mut rng);
            let a = permute_ordinal(rank, layout.num_accounts, layout.seed ^ 0x3333_4444);
            warm_zipf_accounts.push(account_hash_for_idx(layout.seed, a));
        }

        let mut os_uniform_storage = Vec::with_capacity(os_ops);
        for _ in 0..os_ops {
            let ord = rng.next_usize(total_slots);
            let (a, s) = layout.ordinal_to_slot(ord);
            os_uniform_storage.push((
                account_hash_for_idx(layout.seed, a),
                slot_hash_for_idx(layout.seed, a, s),
            ));
        }

        let mut cold_uniform_storage = Vec::with_capacity(cold_ops);
        for _ in 0..cold_ops {
            let ord = rng.next_usize(total_slots);
            let (a, s) = layout.ordinal_to_slot(ord);
            cold_uniform_storage.push((
                account_hash_for_idx(layout.seed, a),
                slot_hash_for_idx(layout.seed, a, s),
            ));
        }

        let mut cold_batches = Vec::with_capacity(batch_count);
        for _ in 0..batch_count {
            let mut batch = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                let ord = rng.next_usize(total_slots);
                let (a, s) = layout.ordinal_to_slot(ord);
                batch.push((
                    account_hash_for_idx(layout.seed, a),
                    slot_hash_for_idx(layout.seed, a, s),
                ));
            }
            cold_batches.push(batch);
        }

        let zipf_contracts = ExactZipfSampler::new(total_contracts, 1.05);
        let mut warm_missing_storage = Vec::with_capacity(miss_warm_ops);
        for i in 0..miss_warm_ops {
            let rank = zipf_contracts.sample(&mut rng);
            let a = permute_ordinal(rank, total_contracts, layout.seed ^ 0x5555_6666);
            warm_missing_storage.push((
                account_hash_for_idx(layout.seed, a),
                missing_slot_hash(layout.seed, i),
            ));
        }

        let mut cold_missing_storage = Vec::with_capacity(miss_cold_ops);
        for i in 0..miss_cold_ops {
            let a = rng.next_usize(total_contracts);
            cold_missing_storage.push((
                account_hash_for_idx(layout.seed, a),
                missing_slot_hash(layout.seed, 10_000_000 + i),
            ));
        }

        Self {
            warm_zipf_storage_warmup,
            warm_zipf_storage,
            warm_zipf_accounts_warmup,
            warm_zipf_accounts,
            os_uniform_storage,
            cold_uniform_storage,
            cold_batches,
            warm_missing_storage,
            cold_missing_storage,
        }
    }
}

pub type ContractStorageUpdates = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;

/// One deterministic Ethereum-shaped block mutation payload (used in A6 sustained durable writes).
#[derive(Clone, Debug)]
pub struct BlockMutation {
    pub block_number: u64,
    pub block_hash: H256,
    pub account_updates: Vec<(AccountHash, AccountState)>,
    pub storage_updates: ContractStorageUpdates,
    pub slot_puts: usize,
    pub slot_deletes: usize,
    /// Exact submitted logical payload bytes:
    /// `accounts * (32 + 104) + slot_puts * (64 + 32) + slot_deletes * 64` (no phantom value bytes on deletes).
    pub logical_bytes: u64,
}

pub fn generate_block_mutations(
    layout: &ContractLayout,
    num_blocks: usize,
    slots_per_block: usize,
    accounts_per_block: usize,
) -> Vec<BlockMutation> {
    let mut rng = SplitRng::from_seed(layout.seed ^ 0x55AA_1234_9876_CDEF);
    let total_contracts = layout.total_contracts();
    let zipf_contracts = ExactZipfSampler::new(total_contracts, 1.05);
    let zipf_accts = ExactZipfSampler::new(layout.num_accounts, 1.05);
    let mut blocks = Vec::with_capacity(num_blocks);

    for b in 0..num_blocks {
        let block_number = (b as u64) + 2;
        let mut hash_in = [0u8; 16];
        hash_in[0..8].copy_from_slice(&layout.seed.to_le_bytes());
        hash_in[8..16].copy_from_slice(&block_number.to_le_bytes());
        let block_hash = keccak256(&hash_in);

        let mut acct_indices = Vec::with_capacity(accounts_per_block);
        for _ in 0..accounts_per_block {
            let rank = zipf_accts.sample(&mut rng);
            acct_indices.push(permute_ordinal(
                rank,
                layout.num_accounts,
                layout.seed ^ 0x7777_8888,
            ));
        }
        acct_indices.sort_unstable();
        acct_indices.dedup();

        let mut account_updates = Vec::with_capacity(acct_indices.len());
        for &a_idx in &acct_indices {
            let mut st =
                account_state_for_idx(layout.seed, a_idx, layout.slots_for_account(a_idx) > 0);
            st.nonce = st.nonce.wrapping_add(block_number);
            account_updates.push((account_hash_for_idx(layout.seed, a_idx), st));
        }

        let mut by_contract: BTreeMap<usize, Vec<(SlotHash, Option<U256>)>> = BTreeMap::new();
        for s_ord in 0..slots_per_block {
            let rank = zipf_contracts.sample(&mut rng);
            let c_idx = permute_ordinal(rank, total_contracts, layout.seed ^ 0x9999_AAAA);
            let existing_n = layout.slots_for_account(c_idx);
            let roll = rng.next_u64() % 10;
            let (slot_h, val_opt) = if roll == 0 && existing_n > 0 {
                let s_idx = rng.next_usize(existing_n);
                (slot_hash_for_idx(layout.seed, c_idx, s_idx), None)
            } else if roll < 7 && existing_n > 0 {
                let s_idx = rng.next_usize(existing_n);
                let mut v = slot_value_for_idx(layout.seed, c_idx, s_idx).0;
                v[24..32].copy_from_slice(
                    &(block_number.wrapping_mul(1000).wrapping_add(s_ord as u64)).to_be_bytes(),
                );
                if v == [0u8; 32] {
                    v[31] = 1;
                }
                (slot_hash_for_idx(layout.seed, c_idx, s_idx), Some(U256(v)))
            } else {
                let fresh_s = existing_n + b * slots_per_block + s_ord;
                let sh = slot_hash_for_idx(layout.seed, c_idx, fresh_s);
                let v = slot_value_for_idx(layout.seed ^ block_number, c_idx, fresh_s);
                (sh, Some(v))
            };
            by_contract
                .entry(c_idx)
                .or_default()
                .push((slot_h, val_opt));
        }

        let mut storage_updates = Vec::with_capacity(by_contract.len());
        let mut slot_puts = 0usize;
        let mut slot_deletes = 0usize;
        for (c_idx, mut list) in by_contract {
            list.sort_by_key(|(s, _)| *s);
            list.dedup_by_key(|(s, _)| *s);
            for &(_, val_opt) in &list {
                if val_opt.is_some() {
                    slot_puts += 1;
                } else {
                    slot_deletes += 1;
                }
            }
            storage_updates.push((account_hash_for_idx(layout.seed, c_idx), list));
        }

        let logical_bytes = (account_updates.len() as u64) * (32 + ACCOUNT_VAL_LEN as u64)
            + (slot_puts as u64) * (64 + 32)
            + (slot_deletes as u64) * 64;

        blocks.push(BlockMutation {
            block_number,
            block_hash,
            account_updates,
            storage_updates,
            slot_puts,
            slot_deletes,
            logical_bytes,
        });
    }
    blocks
}

/// Latency distribution summary for single-operation workloads (microseconds).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OpLatencyStats {
    pub ops: usize,
    pub total_ms: f64,
    pub ops_per_sec: f64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub checksum_keccak256: String,
    pub hits: usize,
    pub misses: usize,
    pub peak_rss_mib: f64,
    pub resident_pct_after_evict: Option<f64>,
}

/// Honest batch-level latency distribution (whole-batch milliseconds + amortized µs/key).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BatchLatencyStats {
    pub batches: usize,
    pub batch_size: usize,
    pub total_keys: usize,
    pub total_ms: f64,
    pub ops_per_sec: f64,
    pub amortized_us_per_key: f64,
    pub mean_batch_ms: f64,
    pub p50_batch_ms: f64,
    pub p95_batch_ms: f64,
    pub p99_batch_ms: f64,
    pub checksum_keccak256: String,
    pub hits: usize,
    pub misses: usize,
    pub peak_rss_mib: f64,
    pub resident_pct_after_evict: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
pub fn summarize_latencies_ns(
    mut samples_ns: Vec<u64>,
    total_ns: u128,
    ops: usize,
    checksum_keccak256: String,
    hits: usize,
    misses: usize,
    peak_rss_mib: f64,
    resident_pct_after_evict: Option<f64>,
) -> OpLatencyStats {
    samples_ns.sort_unstable();
    let pct = |p: f64| -> f64 {
        if samples_ns.is_empty() {
            return 0.0;
        }
        let idx = ((p / 100.0) * ((samples_ns.len() - 1) as f64)).round() as usize;
        samples_ns[idx.min(samples_ns.len() - 1)] as f64 / 1_000.0
    };
    let mean_us = if samples_ns.is_empty() {
        0.0
    } else {
        (samples_ns.iter().map(|&x| x as f64).sum::<f64>() / samples_ns.len() as f64) / 1_000.0
    };
    let total_ms = (total_ns as f64) / 1_000_000.0;
    let ops_per_sec = if total_ns > 0 {
        (ops as f64) * 1_000_000_000.0 / (total_ns as f64)
    } else {
        0.0
    };
    OpLatencyStats {
        ops,
        total_ms: round3(total_ms),
        ops_per_sec: round1(ops_per_sec),
        mean_us: round3(mean_us),
        p50_us: round3(pct(50.0)),
        p95_us: round3(pct(95.0)),
        p99_us: round3(pct(99.0)),
        checksum_keccak256,
        hits,
        misses,
        peak_rss_mib: round2(peak_rss_mib),
        resident_pct_after_evict: resident_pct_after_evict.map(round2),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn summarize_batch_latencies_ns(
    mut batch_samples_ns: Vec<u64>,
    batch_size: usize,
    total_ns: u128,
    total_keys: usize,
    checksum_keccak256: String,
    hits: usize,
    misses: usize,
    peak_rss_mib: f64,
    resident_pct_after_evict: Option<f64>,
) -> BatchLatencyStats {
    batch_samples_ns.sort_unstable();
    let pct_ms = |p: f64| -> f64 {
        if batch_samples_ns.is_empty() {
            return 0.0;
        }
        let idx = ((p / 100.0) * ((batch_samples_ns.len() - 1) as f64)).round() as usize;
        batch_samples_ns[idx.min(batch_samples_ns.len() - 1)] as f64 / 1_000_000.0
    };
    let mean_batch_ms = if batch_samples_ns.is_empty() {
        0.0
    } else {
        (batch_samples_ns.iter().map(|&x| x as f64).sum::<f64>() / batch_samples_ns.len() as f64)
            / 1_000_000.0
    };
    let total_ms = (total_ns as f64) / 1_000_000.0;
    let ops_per_sec = if total_ns > 0 {
        (total_keys as f64) * 1_000_000_000.0 / (total_ns as f64)
    } else {
        0.0
    };
    let amortized_us_per_key = if total_keys > 0 {
        (total_ns as f64) / (total_keys as f64 * 1_000.0)
    } else {
        0.0
    };
    BatchLatencyStats {
        batches: batch_samples_ns.len(),
        batch_size,
        total_keys,
        total_ms: round3(total_ms),
        ops_per_sec: round1(ops_per_sec),
        amortized_us_per_key: round3(amortized_us_per_key),
        mean_batch_ms: round3(mean_batch_ms),
        p50_batch_ms: round3(pct_ms(50.0)),
        p95_batch_ms: round3(pct_ms(95.0)),
        p99_batch_ms: round3(pct_ms(99.0)),
        checksum_keccak256,
        hits,
        misses,
        peak_rss_mib: round2(peak_rss_mib),
        resident_pct_after_evict: resident_pct_after_evict.map(round2),
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
