//! `.bfmi` — Zero-copy `mmap`-backed UTF-8 8-level Byte Wavelet Matrix + Sampled
//! Suffix Array / Inverse Suffix Array sidecar index (Phase 5A, Sub-Issue #10).
//!
//! Binary layout (little-endian, 64-byte cache-line aligned bit-plane blocks):
//! - `0..64`: [`BfmiHeader`] (`magic = b"BFMI\x00\x01\x00\x00"`, `bsrc_text_len`,
//!   `bsrc_fnv1a`, `sa_sample_rate = 32`, `isa_sample_rate = 64`, `num_spans`,
//!   `bwt_len`, `sentinel_row`, `payload_crc64`, `header_crc64`).
//! - `c_table`: `257 * u64` cumulative symbol start offsets in `F`.
//! - `wm_zeros`: `8 * u64` level split points (`z_0..z_7`).
//! - `wm_planes`: 8 bit-planes (MSB `bit 7` down to LSB `bit 0`), each backed by
//!   64-byte (`512`-bit) bit blocks and a cumulative `u64` `popcnt` rank directory.
//! - `sa_sampled_bv` + `sa_samples`: 64-byte rank-indexed bitvector marking rows
//!   where `SA[row] % sa_sample_rate == 0`, bounding every `locate` walk to at
//!   most `sa_sample_rate - 1` LF steps.
//! - `isa_samples`: `ISA[k * isa_sample_rate]` anchors enabling `O(isa_sample_rate)`
//!   inverse suffix lookups and direct `.bfmi` slice reconstruction.
//! - `span_table`: sorted `32B` monotone span records `(span_start, span_end,
//!   prefix_max_end, dense_id, reserved)` for `O(log N_facts)` offset-to-`dense_id`
//!   resolution.

use crate::bpack::BsrcStore;
use crate::fact::fnv1a;
use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

/// 8-byte magic identifier for `.bfmi` v1 files.
pub const BFMI_MAGIC: [u8; 8] = *b"BFMI\x00\x01\x00\x00";
/// Fixed byte size of [`BfmiHeader`].
pub const BFMI_HEADER_LEN: usize = 64;
/// Default Suffix Array sampling stride (`SA[row] % 32 == 0`).
pub const DEFAULT_SA_SAMPLE_RATE: u16 = 32;
/// Default Inverse Suffix Array sampling stride (`pos % 64 == 0`).
pub const DEFAULT_ISA_SAMPLE_RATE: u16 = 64;

const CACHE_LINE_BYTES: usize = 64;
const BITS_PER_BLOCK: usize = CACHE_LINE_BYTES * 8; // 512 bits per 64B cache line
const WORDS_PER_BLOCK: usize = CACHE_LINE_BYTES / 8; // 8 u64 words per 64B block
const SPAN_RECORD_BYTES: usize = 32;

/// Fixed 64-byte little-endian `.bfmi` file header.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BfmiHeader {
    pub magic: [u8; 8],
    pub bsrc_text_len: u64,
    pub bsrc_fnv1a: u64,
    pub sa_sample_rate: u16,
    pub isa_sample_rate: u16,
    pub num_spans: u32,
    pub bwt_len: u64,
    pub sentinel_row: u64,
    pub payload_crc64: u64,
    pub header_crc64: u64,
}

const _: () = assert!(std::mem::size_of::<BfmiHeader>() == BFMI_HEADER_LEN);

impl BfmiHeader {
    pub fn to_le_bytes(&self) -> [u8; BFMI_HEADER_LEN] {
        let mut buf = [0u8; BFMI_HEADER_LEN];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..16].copy_from_slice(&self.bsrc_text_len.to_le_bytes());
        buf[16..24].copy_from_slice(&self.bsrc_fnv1a.to_le_bytes());
        buf[24..26].copy_from_slice(&self.sa_sample_rate.to_le_bytes());
        buf[26..28].copy_from_slice(&self.isa_sample_rate.to_le_bytes());
        buf[28..32].copy_from_slice(&self.num_spans.to_le_bytes());
        buf[32..40].copy_from_slice(&self.bwt_len.to_le_bytes());
        buf[40..48].copy_from_slice(&self.sentinel_row.to_le_bytes());
        buf[48..56].copy_from_slice(&self.payload_crc64.to_le_bytes());
        buf[56..64].copy_from_slice(&self.header_crc64.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8; BFMI_HEADER_LEN]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        Self {
            magic,
            bsrc_text_len: read_u64_le(buf, 8),
            bsrc_fnv1a: read_u64_le(buf, 16),
            sa_sample_rate: read_u16_le(buf, 24),
            isa_sample_rate: read_u16_le(buf, 26),
            num_spans: read_u32_le(buf, 28),
            bwt_len: read_u64_le(buf, 32),
            sentinel_row: read_u64_le(buf, 40),
            payload_crc64: read_u64_le(buf, 48),
            header_crc64: read_u64_le(buf, 56),
        }
    }
}

/// Errors reported when validating `.bfmi` generation bindings against `.bsrc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BfmiError {
    /// `.bfmi` header `bsrc_fnv1a` or `bsrc_text_len` does not match the active `.bsrc`,
    /// signaling the caller to fall back cleanly to token-space Block-Max WAND.
    BsrcGenerationMismatch {
        expected_len: u64,
        actual_len: u64,
        expected_fnv1a: u64,
        actual_fnv1a: u64,
    },
    /// Pattern bytes do not align to valid UTF-8 character boundaries.
    InvalidUtf8Boundary,
}

impl fmt::Display for BfmiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BfmiError::BsrcGenerationMismatch {
                expected_len,
                actual_len,
                expected_fnv1a,
                actual_fnv1a,
            } => write!(
                f,
                ".bfmi/.bsrc generation mismatch (len expected {expected_len} vs {actual_len}, fnv1a expected {expected_fnv1a:#018x} vs {actual_fnv1a:#018x})"
            ),
            BfmiError::InvalidUtf8Boundary => {
                write!(f, "pattern match does not align to UTF-8 char boundaries")
            }
        }
    }
}

impl std::error::Error for BfmiError {}

const fn build_crc64_table() -> [u64; 256] {
    // Standard non-reflected CRC-64/ECMA-182 polynomial (`poly = 0x42F0E1EBA9EA3693`,
    // `init = 0x0000000000000000`, `refin = false`, `refout = false`, `xorout = 0x0000000000000000`).
    const POLY: u64 = 0x42F0_E1EB_A9EA_3693;
    let mut table = [0u64; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u64) << 56;
        let mut bit = 0;
        while bit < 8 {
            if (crc & (1u64 << 63)) != 0 {
                crc = (crc << 1) ^ POLY;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC64_TABLE: [u64; 256] = build_crc64_table();

/// Compute standard non-reflected CRC-64/ECMA-182 over `bytes`
/// (`crc64_ecma(b"123456789") == 0x6C40_DF5F_0B49_7347`).
#[inline]
pub fn crc64_ecma(bytes: &[u8]) -> u64 {
    let mut crc = 0u64;
    for &b in bytes {
        let idx = (((crc >> 56) as u8) ^ b) as usize;
        crc = (crc << 8) ^ CRC64_TABLE[idx];
    }
    crc
}

#[inline]
fn read_u16_le(slice: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([slice[off], slice[off + 1]])
}

#[inline]
fn read_u32_le(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

#[inline]
fn read_u64_le(slice: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        slice[off],
        slice[off + 1],
        slice[off + 2],
        slice[off + 3],
        slice[off + 4],
        slice[off + 5],
        slice[off + 6],
        slice[off + 7],
    ])
}

#[inline]
fn pad_to_64(buf: &mut Vec<u8>) {
    let rem = buf.len() % CACHE_LINE_BYTES;
    if rem != 0 {
        buf.resize(buf.len() + (CACHE_LINE_BYTES - rem), 0);
    }
}

#[inline]
fn align_up_64(off: usize) -> Option<usize> {
    let rem = off % CACHE_LINE_BYTES;
    if rem == 0 {
        Some(off)
    } else {
        off.checked_add(CACHE_LINE_BYTES - rem)
    }
}

/// Pure-Rust $O(N \log N)$ suffix array construction via 2-pass radix prefix-doubling.
///
/// Returns `SA` of length `N + 1` where `SA[0] == N` (the virtual sentinel `$ < 0x00`)
/// and `SA[1..=N]` orders `0..N` lexicographically by `&text[pos..]`.
fn build_suffix_array(text: &[u8]) -> Vec<usize> {
    let n = text.len();
    if n == 0 {
        return vec![0];
    }
    if n == 1 {
        return vec![1, 0];
    }

    // Initial counting sort over single bytes (0..256).
    let mut cnt = vec![0usize; 256.max(n)];
    for &b in text {
        cnt[b as usize] += 1;
    }
    let mut sum = 0usize;
    for c in cnt.iter_mut().take(256) {
        let freq = *c;
        *c = sum;
        sum += freq;
    }
    let mut sa = vec![0usize; n];
    for (i, &b) in text.iter().enumerate() {
        let pos = cnt[b as usize];
        sa[pos] = i;
        cnt[b as usize] = pos + 1;
    }

    // Compress initial byte ranks into 0..=max_rank.
    let mut rank = vec![0usize; n];
    let mut max_rank = 0usize;
    rank[sa[0]] = 0;
    for w in 1..n {
        if text[sa[w]] != text[sa[w - 1]] {
            max_rank += 1;
        }
        rank[sa[w]] = max_rank;
    }

    let mut tmp_sa = vec![0usize; n];
    let mut new_rank = vec![0usize; n];
    let mut k = 1usize;

    while max_rank + 1 < n && k < n {
        // Pass 1: order indices by second key `rank.get(i + k)` (`None` < `Some(_)`).
        let mut p = 0usize;
        for i in (n - k)..n {
            tmp_sa[p] = i;
            p += 1;
        }
        for &idx in &sa {
            if idx >= k {
                tmp_sa[p] = idx - k;
                p += 1;
            }
        }

        // Pass 2: stable counting sort `tmp_sa` by first key `rank[idx]`.
        let num_buckets = max_rank + 1;
        cnt[..num_buckets].fill(0);
        for &idx in &tmp_sa {
            cnt[rank[idx]] += 1;
        }
        let mut acc = 0usize;
        for c in cnt.iter_mut().take(num_buckets) {
            let freq = *c;
            *c = acc;
            acc += freq;
        }
        for &idx in &tmp_sa {
            let r = rank[idx];
            let dst = cnt[r];
            sa[dst] = idx;
            cnt[r] = dst + 1;
        }

        // Recompute compressed ranks for prefix length `2 * k`.
        new_rank[sa[0]] = 0;
        let mut next_max = 0usize;
        for w in 1..n {
            let prev = sa[w - 1];
            let cur = sa[w];
            let prev_k2 = if prev + k < n {
                rank[prev + k] as isize
            } else {
                -1
            };
            let cur_k2 = if cur + k < n {
                rank[cur + k] as isize
            } else {
                -1
            };
            if rank[prev] != rank[cur] || prev_k2 != cur_k2 {
                next_max += 1;
            }
            new_rank[cur] = next_max;
        }
        std::mem::swap(&mut rank, &mut new_rank);
        max_rank = next_max;
        k = k.saturating_mul(2);
    }

    let mut full_sa = Vec::with_capacity(n + 1);
    full_sa.push(n);
    full_sa.extend_from_slice(&sa);
    full_sa
}

/// Serialize a bitvector of `bit_len` bits into:
/// 1) `(num_blocks + 1) * u64` cumulative `popcnt` directory
/// 2) 64-byte alignment padding
/// 3) `num_blocks * 64B` packed little-endian `u64` words.
fn write_rank_bitvec(out: &mut Vec<u8>, words: &[u64], bit_len: usize) {
    let num_blocks = bit_len.div_ceil(BITS_PER_BLOCK);
    debug_assert_eq!(words.len(), num_blocks * WORDS_PER_BLOCK);

    let mut cumulative = 0u64;
    for b in 0..num_blocks {
        out.extend_from_slice(&cumulative.to_le_bytes());
        let base = b * WORDS_PER_BLOCK;
        for w in 0..WORDS_PER_BLOCK {
            cumulative += words[base + w].count_ones() as u64;
        }
    }
    out.extend_from_slice(&cumulative.to_le_bytes());
    pad_to_64(out);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// Zero-copy slice offsets into a serialized rank-indexed bitvector inside `Backing`.
#[derive(Clone, Copy, Debug)]
struct RankBitVecView {
    bit_len: usize,
    rank_dir_off: usize,
    blocks_off: usize,
}

impl RankBitVecView {
    fn parse(buf: &[u8], cursor: &mut usize, bit_len: usize) -> io::Result<Self> {
        let num_blocks = bit_len.div_ceil(BITS_PER_BLOCK);
        let dir_entries = num_blocks
            .checked_add(1)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bfmi rank dir overflow"))?;
        let dir_bytes = dir_entries.checked_mul(8).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "bfmi rank dir size overflow")
        })?;
        let rank_dir_off = *cursor;
        let after_dir = rank_dir_off.checked_add(dir_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "bfmi rank dir end overflow")
        })?;
        let blocks_off = align_up_64(after_dir).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "bfmi block align overflow")
        })?;
        let blocks_bytes = num_blocks.checked_mul(CACHE_LINE_BYTES).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "bfmi block size overflow")
        })?;
        let end_off = blocks_off.checked_add(blocks_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "bfmi block end overflow")
        })?;
        if end_off > buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bfmi bitplane section",
            ));
        }
        // Validate base = 0, block-by-block popcnt consistency, and final total_ones <= bit_len
        // so malformed rank directories can never cause `cur - r1` underflow.
        if read_u64_le(buf, rank_dir_off) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted .bfmi rank directory initial entry must be 0",
            ));
        }
        let mut expected_cum = 0u64;
        for b in 0..num_blocks {
            let block_base = blocks_off + b * CACHE_LINE_BYTES;
            for w in 0..WORDS_PER_BLOCK {
                expected_cum += read_u64_le(buf, block_base + w * 8).count_ones() as u64;
            }
            let next_dir = read_u64_le(buf, rank_dir_off + (b + 1) * 8);
            if next_dir != expected_cum {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bfmi rank directory inconsistent with bitplane blocks",
                ));
            }
        }
        if expected_cum > bit_len as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted .bfmi rank directory count exceeds bit_len",
            ));
        }
        *cursor = end_off;
        Ok(Self {
            bit_len,
            rank_dir_off,
            blocks_off,
        })
    }

    #[inline]
    fn total_ones(&self, buf: &[u8]) -> usize {
        let num_blocks = self.bit_len.div_ceil(BITS_PER_BLOCK);
        read_u64_le(buf, self.rank_dir_off + num_blocks * 8) as usize
    }

    #[inline]
    fn get(&self, buf: &[u8], idx: usize) -> bool {
        debug_assert!(idx < self.bit_len);
        let word_idx = idx >> 6;
        let bit_idx = idx & 63;
        let word = read_u64_le(buf, self.blocks_off + word_idx * 8);
        ((word >> bit_idx) & 1) != 0
    }

    /// Number of 1-bits in `[0, idx)` (`0 <= idx <= self.bit_len`), touching at most
    /// one rank directory entry and one 64-byte bit block.
    #[inline]
    fn rank1(&self, buf: &[u8], idx: usize) -> usize {
        if idx == 0 {
            return 0;
        }
        if idx >= self.bit_len {
            return self.total_ones(buf);
        }
        let block_idx = idx >> 9; // idx / 512
        let rem = idx & 511;
        let word_in_block = rem >> 6;
        let bit_in_word = rem & 63;

        let mut acc = read_u64_le(buf, self.rank_dir_off + block_idx * 8) as usize;
        let block_byte_base = self.blocks_off + block_idx * CACHE_LINE_BYTES;
        for w in 0..word_in_block {
            acc += read_u64_le(buf, block_byte_base + w * 8).count_ones() as usize;
        }
        if bit_in_word > 0 {
            let mask = (1u64 << bit_in_word) - 1;
            let last_word = read_u64_le(buf, block_byte_base + word_in_block * 8);
            acc += (last_word & mask).count_ones() as usize;
        }
        acc
    }

    /// Simultaneously read bit `idx` and compute `rank1(idx)` from the same 64-byte block.
    #[inline]
    fn get_and_rank1(&self, buf: &[u8], idx: usize) -> (bool, usize) {
        debug_assert!(idx < self.bit_len);
        let block_idx = idx >> 9;
        let rem = idx & 511;
        let word_in_block = rem >> 6;
        let bit_in_word = rem & 63;

        let mut acc = read_u64_le(buf, self.rank_dir_off + block_idx * 8) as usize;
        let block_byte_base = self.blocks_off + block_idx * CACHE_LINE_BYTES;
        for w in 0..word_in_block {
            acc += read_u64_le(buf, block_byte_base + w * 8).count_ones() as usize;
        }
        let target_word = read_u64_le(buf, block_byte_base + word_in_block * 8);
        if bit_in_word > 0 {
            let mask = (1u64 << bit_in_word) - 1;
            acc += (target_word & mask).count_ones() as usize;
        }
        let bit = ((target_word >> bit_in_word) & 1) != 0;
        (bit, acc)
    }
}

enum BfmiBacking {
    #[cfg(unix)]
    Mmap {
        ptr: *mut u8,
        len: usize,
    },
    Owned(Vec<u8>),
}

#[cfg(unix)]
unsafe impl Send for BfmiBacking {}
#[cfg(unix)]
unsafe impl Sync for BfmiBacking {}

impl BfmiBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            BfmiBacking::Mmap { ptr, len } => {
                if *len == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len) }
                }
            }
            BfmiBacking::Owned(v) => v.as_slice(),
        }
    }
}

impl Drop for BfmiBacking {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let BfmiBacking::Mmap { ptr, len } = self {
            if *len > 0 {
                extern "C" {
                    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> core::ffi::c_int;
                }
                unsafe {
                    let _ = munmap(*ptr as *mut core::ffi::c_void, *len);
                }
            }
        }
    }
}

fn write_atomic_bfmi(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = std::path::PathBuf::from(format!(
        "{}.tmp.{}.{}",
        path.display(),
        std::process::id(),
        seq
    ));
    let res = (|| -> io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

#[cfg(unix)]
fn mmap_bfmi_readonly(path: &Path) -> io::Result<BfmiBacking> {
    use core::ffi::{c_int, c_void};
    use std::os::unix::io::AsRawFd;
    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;

    let file = File::open(path)?;
    let raw_len = file.metadata()?.len();
    let len = usize::try_from(raw_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            ".bfmi file too large for address space",
        )
    })?;
    if len == 0 || len > isize::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .bfmi file length for mmap",
        ));
    }

    #[cfg(all(
        target_pointer_width = "32",
        any(all(target_os = "linux", not(target_env = "musl")), target_os = "android")
    ))]
    let ptr: *mut u8 = {
        extern "C" {
            fn mmap64(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
        }
        unsafe {
            mmap64(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            ) as *mut u8
        }
    };

    #[cfg(not(all(
        target_pointer_width = "32",
        any(all(target_os = "linux", not(target_env = "musl")), target_os = "android")
    )))]
    let ptr: *mut u8 = {
        extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
        }
        unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            ) as *mut u8
        }
    };

    if ptr == (!0usize as *mut u8) {
        return Err(io::Error::last_os_error());
    }
    Ok(BfmiBacking::Mmap { ptr, len })
}

#[cfg(not(unix))]
fn mmap_bfmi_readonly(path: &Path) -> io::Result<BfmiBacking> {
    Ok(BfmiBacking::Owned(std::fs::read(path)?))
}

/// Zero-copy `.bfmi` UTF-8 8-level Wavelet Matrix + Sampled SA/ISA index.
pub struct BfmiIndex {
    backing: BfmiBacking,
    header: BfmiHeader,
    c_table: [usize; 257],
    wm_zeros: [usize; 8],
    wm_start: [usize; 256],
    wm_planes: [RankBitVecView; 8],
    sa_sampled_bv: RankBitVecView,
    sa_samples_off: usize,
    sa_samples_len: usize,
    isa_samples_off: usize,
    isa_samples_len: usize,
    span_table_off: usize,
}

impl BfmiIndex {
    /// Compile `source_text` and `fact_spans` (indexed by `dense_id`) into `.bfmi` bytes
    /// using default sampling rates (`sa_sample_rate = 32`, `isa_sample_rate = 64`).
    pub fn compile_to_bytes(source_text: &str, fact_spans: &[(usize, usize)]) -> Vec<u8> {
        Self::compile_to_bytes_with_rates(
            source_text,
            fact_spans,
            DEFAULT_SA_SAMPLE_RATE,
            DEFAULT_ISA_SAMPLE_RATE,
        )
    }

    /// Compile `source_text` and `fact_spans` into `.bfmi` bytes with explicit SA/ISA sample rates.
    pub fn compile_to_bytes_with_rates(
        source_text: &str,
        fact_spans: &[(usize, usize)],
        sa_sample_rate: u16,
        isa_sample_rate: u16,
    ) -> Vec<u8> {
        let sa_rate = sa_sample_rate.max(1) as usize;
        let isa_rate = isa_sample_rate.max(1) as usize;
        let text_bytes = source_text.as_bytes();
        let n = text_bytes.len();
        let bwt_len = n + 1;
        let text_fnv1a = fnv1a(text_bytes);

        // 1. Build Suffix Array SA[0..=N] (SA[0] == N).
        let sa = build_suffix_array(text_bytes);
        debug_assert_eq!(sa.len(), bwt_len);
        debug_assert_eq!(sa[0], n);

        // 2. Construct BWT, sentinel row, C-table, and sampled SA/ISA.
        let mut bwt = vec![0u8; bwt_len];
        let mut freq = [0usize; 256];
        for &b in text_bytes {
            freq[b as usize] += 1;
        }

        let mut c_table = [0u64; 257];
        c_table[0] = 1; // Row 0 in F is the virtual sentinel `$` (`SA[0] == N`).
        for b in 0..256 {
            c_table[b + 1] = c_table[b] + freq[b] as u64;
        }

        let num_bv_blocks = bwt_len.div_ceil(BITS_PER_BLOCK);
        let mut sa_bv_words = vec![0u64; num_bv_blocks * WORDS_PER_BLOCK];
        let mut sa_samples = Vec::with_capacity(bwt_len / sa_rate + 2);
        let num_isa_samples = if n == 0 { 0 } else { (n - 1) / isa_rate + 1 };
        let mut isa_samples = vec![0u64; num_isa_samples];

        let mut sentinel_row = 0usize;
        for (row, &pos) in sa.iter().enumerate() {
            if pos == 0 {
                sentinel_row = row;
                bwt[row] = 0; // Dummy 0 byte; disambiguated via `sentinel_row` in `occ()`.
            } else {
                bwt[row] = text_bytes[pos - 1];
            }

            if pos < n && pos % sa_rate == 0 {
                sa_bv_words[row >> 6] |= 1u64 << (row & 63);
                sa_samples.push(pos as u64);
            }
            if pos < n && pos % isa_rate == 0 {
                isa_samples[pos / isa_rate] = row as u64;
            }
        }

        // 3. Build 8-level UTF-8 Byte Wavelet Matrix (MSB bit 7 down to LSB bit 0).
        let mut wm_zeros = [0u64; 8];
        let mut wm_plane_words: Vec<Vec<u64>> = Vec::with_capacity(8);
        let mut cur_syms = bwt;
        let mut next_syms = vec![0u8; bwt_len];

        for (level, wm_zero_slot) in wm_zeros.iter_mut().enumerate() {
            let shift = 7 - level;
            let mut words = vec![0u64; num_bv_blocks * WORDS_PER_BLOCK];
            let mut zero_count = 0usize;
            for &sym in &cur_syms {
                if ((sym >> shift) & 1) == 0 {
                    zero_count += 1;
                }
            }
            *wm_zero_slot = zero_count as u64;

            let mut z_pos = 0usize;
            let mut o_pos = zero_count;
            for (idx, &sym) in cur_syms.iter().enumerate() {
                if ((sym >> shift) & 1) == 0 {
                    next_syms[z_pos] = sym;
                    z_pos += 1;
                } else {
                    words[idx >> 6] |= 1u64 << (idx & 63);
                    next_syms[o_pos] = sym;
                    o_pos += 1;
                }
            }
            wm_plane_words.push(words);
            std::mem::swap(&mut cur_syms, &mut next_syms);
        }

        // 4. Build monotone span boundary table sorted by (span_start, span_end, dense_id).
        let mut valid_spans: Vec<(u64, u64, u32)> = Vec::with_capacity(fact_spans.len());
        for (idx, &(s, e)) in fact_spans.iter().enumerate() {
            if s < e
                && e <= n
                && source_text.is_char_boundary(s)
                && source_text.is_char_boundary(e)
            {
                if let Ok(dense_id) = u32::try_from(idx) {
                    valid_spans.push((s as u64, e as u64, dense_id));
                }
            }
        }
        valid_spans.sort_unstable_by_key(|&(s, e, d)| (s, e, d));

        // 5. Serialize payload sections with 64-byte alignment on bit-planes.
        let mut buf = vec![0u8; BFMI_HEADER_LEN];
        for &c in &c_table {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        for &z in &wm_zeros {
            buf.extend_from_slice(&z.to_le_bytes());
        }
        for words in &wm_plane_words {
            write_rank_bitvec(&mut buf, words, bwt_len);
        }
        write_rank_bitvec(&mut buf, &sa_bv_words, bwt_len);

        for &s in &sa_samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        for &isa_row in &isa_samples {
            buf.extend_from_slice(&isa_row.to_le_bytes());
        }

        let mut running_max_end = 0u64;
        for &(s, e, dense_id) in &valid_spans {
            if e > running_max_end {
                running_max_end = e;
            }
            buf.extend_from_slice(&s.to_le_bytes());
            buf.extend_from_slice(&e.to_le_bytes());
            buf.extend_from_slice(&running_max_end.to_le_bytes());
            buf.extend_from_slice(&dense_id.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }

        let payload_crc64 = crc64_ecma(&buf[BFMI_HEADER_LEN..]);
        let mut header = BfmiHeader {
            magic: BFMI_MAGIC,
            bsrc_text_len: n as u64,
            bsrc_fnv1a: text_fnv1a,
            sa_sample_rate: sa_rate as u16,
            isa_sample_rate: isa_rate as u16,
            num_spans: valid_spans.len() as u32,
            bwt_len: bwt_len as u64,
            sentinel_row: sentinel_row as u64,
            payload_crc64,
            header_crc64: 0,
        };
        let tmp_hdr = header.to_le_bytes();
        header.header_crc64 = crc64_ecma(&tmp_hdr[0..56]);
        buf[0..BFMI_HEADER_LEN].copy_from_slice(&header.to_le_bytes());
        buf
    }

    /// Compile and atomically write a `.bfmi` file to `path`.
    pub fn write_to_path(
        path: &Path,
        source_text: &str,
        fact_spans: &[(usize, usize)],
    ) -> io::Result<usize> {
        let bytes = Self::compile_to_bytes(source_text, fact_spans);
        write_atomic_bfmi(path, &bytes)?;
        Ok(bytes.len())
    }

    /// Open a `.bfmi` file via zero-copy read-only `mmap` (on Unix) and verify CRCs.
    pub fn open(path: &Path) -> io::Result<Self> {
        let backing = mmap_bfmi_readonly(path)?;
        Self::from_backing(backing)
    }

    /// Construct a `BfmiIndex` from an in-memory `.bfmi` byte buffer and verify CRCs.
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        Self::from_backing(BfmiBacking::Owned(bytes))
    }

    fn from_backing(backing: BfmiBacking) -> io::Result<Self> {
        let slice = backing.as_slice();
        if slice.len() < BFMI_HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bfmi header (< 64 bytes)",
            ));
        }
        let hdr_arr: &[u8; BFMI_HEADER_LEN] = slice[0..BFMI_HEADER_LEN].try_into().unwrap();
        let header = BfmiHeader::from_le_bytes(hdr_arr);
        if header.magic != BFMI_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bfmi magic",
            ));
        }
        let expected_hdr_crc = crc64_ecma(&slice[0..56]);
        if header.header_crc64 != expected_hdr_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bfmi header CRC64 mismatch",
            ));
        }
        if header.sa_sample_rate == 0 || header.isa_sample_rate == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bfmi sample rates must be non-zero",
            ));
        }
        let expected_bwt_len = header.bsrc_text_len.checked_add(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, ".bfmi bsrc_text_len overflow")
        })?;
        if header.bwt_len != expected_bwt_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bfmi bwt_len inconsistent with bsrc_text_len",
            ));
        }
        let bwt_len = usize::try_from(header.bwt_len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                ".bfmi bwt_len exceeds platform usize",
            )
        })?;
        let text_len = bwt_len - 1;
        if header.sentinel_row >= header.bwt_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bfmi sentinel_row out of bounds",
            ));
        }

        let actual_payload_crc = crc64_ecma(&slice[BFMI_HEADER_LEN..]);
        if header.payload_crc64 != actual_payload_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bfmi payload CRC64 mismatch",
            ));
        }

        let mut cursor = BFMI_HEADER_LEN;
        let c_table_bytes = 257 * 8;
        let wm_zeros_bytes = 8 * 8;
        let fixed_tables_end = cursor
            .checked_add(c_table_bytes + wm_zeros_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, ".bfmi table overflow"))?;
        if fixed_tables_end > slice.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bfmi C-table / Wavelet Matrix header",
            ));
        }

        let mut c_table = [0usize; 257];
        for (i, slot) in c_table.iter_mut().enumerate() {
            let v = read_u64_le(slice, cursor + i * 8);
            if v > header.bwt_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid .bfmi c_table entry",
                ));
            }
            *slot = v as usize;
        }
        for i in 0..256 {
            if c_table[i] > c_table[i + 1] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-monotone .bfmi c_table",
                ));
            }
        }
        if c_table[256] != bwt_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bfmi c_table[256] != bwt_len",
            ));
        }
        cursor += c_table_bytes;

        let mut wm_zeros = [0usize; 8];
        for (i, slot) in wm_zeros.iter_mut().enumerate() {
            let z = read_u64_le(slice, cursor + i * 8);
            if z > header.bwt_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid .bfmi wm_zeros count",
                ));
            }
            *slot = z as usize;
        }
        cursor += wm_zeros_bytes;

        let mut wm_planes_vec = Vec::with_capacity(8);
        for &wz in &wm_zeros {
            let plane = RankBitVecView::parse(slice, &mut cursor, bwt_len)?;
            let ones = plane.total_ones(slice);
            if wz.checked_add(ones) != Some(bwt_len) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "inconsistent .bfmi wm_zeros vs bitplane total_ones",
                ));
            }
            wm_planes_vec.push(plane);
        }
        let wm_planes: [RankBitVecView; 8] = wm_planes_vec.try_into().unwrap();
        let sa_sampled_bv = RankBitVecView::parse(slice, &mut cursor, bwt_len)?;

        let sa_samples_len = sa_sampled_bv.total_ones(slice);
        let sa_samples_bytes = sa_samples_len
            .checked_mul(8)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "sa_samples overflow"))?;
        let sa_samples_off = cursor;
        cursor = cursor
            .checked_add(sa_samples_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "sa_samples end overflow"))?;

        let isa_rate = header.isa_sample_rate as usize;
        let isa_samples_len = if text_len == 0 {
            0
        } else {
            (text_len - 1) / isa_rate + 1
        };
        let isa_samples_bytes = isa_samples_len
            .checked_mul(8)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "isa_samples overflow"))?;
        let isa_samples_off = cursor;
        cursor = cursor.checked_add(isa_samples_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "isa_samples end overflow")
        })?;

        let span_table_off = cursor;
        let span_bytes = (header.num_spans as usize)
            .checked_mul(SPAN_RECORD_BYTES)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "span_table overflow"))?;
        let expected_end = span_table_off
            .checked_add(span_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "span_table end overflow"))?;
        if expected_end > slice.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bfmi SA/ISA/span section",
            ));
        }

        // Precompute `wm_start[c]` for all 256 byte symbols by propagating `pos = 0` down the 8 bit-planes.
        let mut wm_start = [0usize; 256];
        for (sym, wm_start_slot) in wm_start.iter_mut().enumerate() {
            let mut cur = 0usize;
            for level in 0..8 {
                let bit = (sym >> (7 - level)) & 1;
                let r1 = wm_planes[level].rank1(slice, cur);
                cur = if bit == 0 {
                    cur - r1
                } else {
                    wm_zeros[level] + r1
                };
            }
            *wm_start_slot = cur;
        }

        Ok(Self {
            backing,
            header,
            c_table,
            wm_zeros,
            wm_start,
            wm_planes,
            sa_sampled_bv,
            sa_samples_off,
            sa_samples_len,
            isa_samples_off,
            isa_samples_len,
            span_table_off,
        })
    }

    /// Borrow the 64-byte `.bfmi` header.
    #[inline]
    pub fn header(&self) -> &BfmiHeader {
        &self.header
    }

    /// Length in bytes of the bound `.bsrc` UTF-8 source text.
    #[inline]
    pub fn bsrc_text_len(&self) -> u64 {
        self.header.bsrc_text_len
    }

    /// FNV-1a checksum of the bound `.bsrc` UTF-8 source text.
    #[inline]
    pub fn bsrc_fnv1a(&self) -> u64 {
        self.header.bsrc_fnv1a
    }

    /// Verify that this `.bfmi` index matches `source_text`'s byte length and `fnv1a` generation hash.
    pub fn verify_source_str(&self, source_text: &str) -> Result<(), BfmiError> {
        let actual_len = source_text.len() as u64;
        let actual_fnv1a = fnv1a(source_text.as_bytes());
        if actual_len != self.header.bsrc_text_len || actual_fnv1a != self.header.bsrc_fnv1a {
            return Err(BfmiError::BsrcGenerationMismatch {
                expected_len: self.header.bsrc_text_len,
                actual_len,
                expected_fnv1a: self.header.bsrc_fnv1a,
                actual_fnv1a,
            });
        }
        Ok(())
    }

    /// Verify that this `.bfmi` index matches `bsrc` before running `.bfmi`-backed retrieval.
    pub fn verify_bsrc(&self, bsrc: &BsrcStore) -> Result<(), BfmiError> {
        self.verify_source_str(bsrc.as_str())
    }

    /// Initial half-open BWT interval `(0, bwt_len)` covering the entire corpus.
    #[inline]
    pub fn full_interval(&self) -> (usize, usize) {
        (0, self.header.bwt_len as usize)
    }

    /// Raw Wavelet Matrix rank `rank_sym(BWT_raw[0..idx])`.
    #[inline]
    fn wm_rank(&self, sym: u8, idx: usize) -> usize {
        let slice = self.backing.as_slice();
        let mut cur = idx.min(self.header.bwt_len as usize);
        for level in 0..8 {
            let bit = (sym >> (7 - level)) & 1;
            let r1 = self.wm_planes[level].rank1(slice, cur);
            cur = if bit == 0 {
                cur - r1
            } else {
                self.wm_zeros[level] + r1
            };
        }
        cur.saturating_sub(self.wm_start[sym as usize])
    }

    /// True FM-index occurrence count `Occ(byte, idx)` in `BWT[0..idx)`, discounting the
    /// dummy `0` stored at `sentinel_row`.
    #[inline]
    fn occ(&self, byte: u8, idx: usize) -> usize {
        let raw = self.wm_rank(byte, idx);
        if byte == 0 && idx > self.header.sentinel_row as usize {
            raw.saturating_sub(1)
        } else {
            raw
        }
    }

    /// One $O(1)$ FM-index backward-search step on a half-open BWT interval `[sp, ep)`.
    #[inline]
    pub fn backward_step(&self, sp: usize, ep: usize, byte: u8) -> (usize, usize) {
        let ep = ep.min(self.header.bwt_len as usize);
        if sp >= ep {
            return (0, 0);
        }
        let base = self.c_table[byte as usize];
        let next_sp = base + self.occ(byte, sp);
        let next_ep = base + self.occ(byte, ep);
        if next_sp < next_ep {
            (next_sp, next_ep)
        } else {
            (0, 0)
        }
    }

    /// Exact backward search returning the half-open BWT interval `[sp, ep)` for `pattern`.
    pub fn search_interval(&self, pattern: &[u8]) -> (usize, usize) {
        if pattern.is_empty() || self.header.bsrc_text_len == 0 {
            return (0, 0);
        }
        let (mut sp, mut ep) = self.full_interval();
        for &b in pattern.iter().rev() {
            (sp, ep) = self.backward_step(sp, ep, b);
            if sp >= ep {
                return (0, 0);
            }
        }
        (sp, ep)
    }

    /// Count exact byte occurrences of `pattern` in `.bsrc` in $O(|P|)$ time with zero heap allocations.
    pub fn count(&self, pattern: &[u8]) -> usize {
        let (sp, ep) = self.search_interval(pattern);
        ep.saturating_sub(sp)
    }

    /// Compute `(BWT[row], LF(row))` for `row != sentinel_row` in 8 cache-line-local bit-plane probes.
    #[inline]
    fn bwt_byte_and_lf(&self, row: usize) -> (u8, usize) {
        debug_assert_ne!(row, self.header.sentinel_row as usize);
        let slice = self.backing.as_slice();
        let mut cur = row;
        let mut sym = 0u8;
        for level in 0..8 {
            let (bit, r1) = self.wm_planes[level].get_and_rank1(slice, cur);
            sym = (sym << 1) | u8::from(bit);
            cur = if !bit {
                cur - r1
            } else {
                self.wm_zeros[level] + r1
            };
        }
        let raw_rank = cur.saturating_sub(self.wm_start[sym as usize]);
        let occ = if sym == 0 && row > self.header.sentinel_row as usize {
            raw_rank.saturating_sub(1)
        } else {
            raw_rank
        };
        (sym, self.c_table[sym as usize] + occ)
    }

    /// Resolve `SA[row]` in at most `sa_sample_rate - 1` LF steps.
    #[inline]
    pub fn sa_at_row(&self, row: usize) -> usize {
        let bwt_len = self.header.bwt_len as usize;
        if row == 0 || row >= bwt_len {
            return self.header.bsrc_text_len as usize;
        }
        let slice = self.backing.as_slice();
        let sentinel = self.header.sentinel_row as usize;
        let mut cur = row;
        let mut steps = 0usize;

        while steps <= bwt_len && cur < bwt_len {
            if self.sa_sampled_bv.get(slice, cur) {
                let sample_idx = self.sa_sampled_bv.rank1(slice, cur);
                if sample_idx < self.sa_samples_len {
                    let base_pos =
                        read_u64_le(slice, self.sa_samples_off + sample_idx * 8) as usize;
                    return base_pos.saturating_add(steps);
                }
            }
            if cur == sentinel {
                return steps;
            }
            let (_, next_row) = self.bwt_byte_and_lf(cur);
            cur = next_row;
            steps += 1;
        }
        0
    }

    /// Resolve `ISA[text_pos]` (the BWT row `r` with `SA[r] == text_pos`) in at most
    /// `isa_sample_rate` LF steps using the sampled ISA table.
    pub fn isa(&self, text_pos: usize) -> Option<usize> {
        let n = self.header.bsrc_text_len as usize;
        let bwt_len = self.header.bwt_len as usize;
        if text_pos > n {
            return None;
        }
        if text_pos == n {
            return Some(0);
        }
        let slice = self.backing.as_slice();
        let rate = self.header.isa_sample_rate as usize;
        let next_bucket = (text_pos / rate) + 1;
        let (mut cur_pos, mut cur_row) = if next_bucket < self.isa_samples_len {
            let anchor_pos = next_bucket * rate;
            let anchor_row =
                read_u64_le(slice, self.isa_samples_off + next_bucket * 8) as usize;
            if anchor_row >= bwt_len {
                return None;
            }
            (anchor_pos, anchor_row)
        } else {
            (n, 0usize)
        };
        while cur_pos > text_pos {
            if cur_row >= bwt_len {
                return None;
            }
            if cur_row == self.header.sentinel_row as usize {
                cur_row = 0;
            } else {
                let (_, prev_row) = self.bwt_byte_and_lf(cur_row);
                cur_row = prev_row;
            }
            cur_pos -= 1;
        }
        Some(cur_row)
    }

    /// Reconstruct `&source_text.as_bytes()[start..end]` directly from `.bfmi` via sampled ISA + LF walk.
    pub fn reconstruct_slice(&self, start: usize, end: usize) -> Option<Vec<u8>> {
        let n = self.header.bsrc_text_len as usize;
        let bwt_len = self.header.bwt_len as usize;
        if start > end || end > n {
            return None;
        }
        if start == end {
            return Some(Vec::new());
        }
        let mut row = self.isa(end)?;
        let len = end - start;
        let mut out = vec![0u8; len];
        for i in (0..len).rev() {
            if row >= bwt_len || row == self.header.sentinel_row as usize {
                return None;
            }
            let (byte, prev_row) = self.bwt_byte_and_lf(row);
            out[i] = byte;
            row = prev_row;
        }
        Some(out)
    }

    /// Locate up to `max_hits` byte offsets of `pattern` in `.bsrc`, sorted ascending.
    pub fn locate(&self, pattern: &[u8], max_hits: usize) -> Vec<usize> {
        if pattern.is_empty() || max_hits == 0 {
            return Vec::new();
        }
        let (sp, ep) = self.search_interval(pattern);
        if sp >= ep {
            return Vec::new();
        }
        let take = (ep - sp).min(max_hits);
        let mut offsets = Vec::with_capacity(take);
        for row in sp..(sp + take) {
            offsets.push(self.sa_at_row(row));
        }
        offsets.sort_unstable();
        offsets
    }

    #[inline]
    fn span_entry_at(&self, idx: usize) -> (u64, u64, u64, u32) {
        let slice = self.backing.as_slice();
        let base = self.span_table_off + idx * SPAN_RECORD_BYTES;
        (
            read_u64_le(slice, base),
            read_u64_le(slice, base + 8),
            read_u64_le(slice, base + 16),
            read_u32_le(slice, base + 24),
        )
    }

    /// $O(\log N_{\text{facts}})$ binary search over monotone span boundaries mapping `[pos, pos + pat_len]`
    /// to every enclosing fact `dense_id`.
    fn resolve_pos_to_dense_ids(
        &self,
        pos: usize,
        pat_len: usize,
        out: &mut Vec<u32>,
        mut seen: Option<&mut HashSet<u32>>,
    ) {
        let num_spans = self.header.num_spans as usize;
        if num_spans == 0 {
            return;
        }
        let pos_u64 = pos as u64;
        let end_u64 = pos_u64.saturating_add(pat_len as u64);

        // Upper-bound binary search: first entry with `span_start > pos_u64`.
        let mut lo = 0usize;
        let mut hi = num_spans;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (s, _, _, _) = self.span_entry_at(mid);
            if s <= pos_u64 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        // Walk backward using `prefix_max_end` early-termination (`O(1)` for disjoint monotone spans).
        let mut k = lo;
        while k > 0 {
            k -= 1;
            let (s, e, prefix_max_end, dense_id) = self.span_entry_at(k);
            if prefix_max_end < end_u64 || prefix_max_end <= pos_u64 {
                break;
            }
            if s <= pos_u64 && end_u64 <= e {
                let is_new = match seen.as_deref_mut() {
                    Some(set) => set.insert(dense_id),
                    None => !out.contains(&dense_id),
                };
                if is_new {
                    out.push(dense_id);
                }
            }
        }
    }

    /// Inspect a corpus match `[pos, pos + pat_len)` against the monotone fact span table:
    /// - Appends any `dense_id` whose span completely encloses `[pos, pos + pat_len)` to `enclosed_out`.
    /// - Appends `(rel_start, rel_end)` (`0 <= rel_start < rel_end <= pat_len`, strictly smaller
    ///   than `0..pat_len`) for any fact span that partially overlaps `[pos, pos + pat_len)` to `clipped_out`.
    /// - Returns the total number of overlapping fact spans (enclosed + partial).
    pub(crate) fn inspect_pos_fact_overlaps(
        &self,
        pos: usize,
        pat_len: usize,
        enclosed_out: &mut Vec<u32>,
        clipped_out: &mut Vec<(usize, usize)>,
    ) -> usize {
        let num_spans = self.header.num_spans as usize;
        if num_spans == 0 || pat_len == 0 {
            return 0;
        }
        let pos_u64 = pos as u64;
        let end_u64 = pos_u64.saturating_add(pat_len as u64);

        // Upper-bound binary search: first entry with `span_start >= end_u64`.
        let mut lo = 0usize;
        let mut hi = num_spans;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (s, _, _, _) = self.span_entry_at(mid);
            if s < end_u64 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        let mut overlap_count = 0usize;
        let mut k = lo;
        while k > 0 {
            k -= 1;
            let (s, e, prefix_max_end, dense_id) = self.span_entry_at(k);
            if prefix_max_end <= pos_u64 {
                break;
            }
            if e <= pos_u64 {
                continue;
            }
            overlap_count += 1;
            if s <= pos_u64 && end_u64 <= e {
                if !enclosed_out.contains(&dense_id) {
                    enclosed_out.push(dense_id);
                }
            } else {
                let ov_s = s.max(pos_u64);
                let ov_e = e.min(end_u64);
                if ov_s < ov_e {
                    let sub = ((ov_s - pos_u64) as usize, (ov_e - pos_u64) as usize);
                    if !clipped_out.contains(&sub) {
                        clipped_out.push(sub);
                    }
                }
            }
        }
        overlap_count
    }

    /// Map an already-located half-open BWT interval `[sp, ep)` of a valid UTF-8 pattern of
    /// length `pat_byte_len` directly to distinct `dense_id`s via $O(\log N_{\text{facts}})$
    /// span lookup without re-running backward search, probing at most `max_row_probes` rows.
    pub fn locate_interval_dense_ids(
        &self,
        sp: usize,
        ep: usize,
        pat_byte_len: usize,
        max_row_probes: usize,
    ) -> Vec<u32> {
        let ep = ep.min(self.header.bwt_len as usize);
        if sp >= ep || pat_byte_len == 0 || max_row_probes == 0 || self.header.num_spans == 0 {
            return Vec::new();
        }
        let probes = (ep - sp).min(max_row_probes);
        let mut out = Vec::new();
        let mut seen = (probes > 32).then(HashSet::new);
        for row in sp..(sp + probes) {
            let pos = self.sa_at_row(row);
            self.resolve_pos_to_dense_ids(pos, pat_byte_len, &mut out, seen.as_mut());
        }
        out
    }

    /// Locate up to `max_hits` distinct fact `dense_id`s containing UTF-8 `pattern` via
    /// $O(\log N_{\text{facts}})$ binary search over monotone span boundaries.
    ///
    /// Scans the full matching interval `[sp, ep)` until `max_hits` distinct facts are
    /// collected or `[sp, ep)` is exhausted, so repeated occurrences inside one fact never
    /// starve subsequent facts. For an explicit row-probe cap, use [`Self::locate_interval_dense_ids`].
    pub fn locate_fact_dense_ids(&self, pattern: &str, max_hits: usize) -> Vec<u32> {
        if pattern.is_empty() || max_hits == 0 || self.header.num_spans == 0 {
            return Vec::new();
        }
        let pat_bytes = pattern.as_bytes();
        // UTF-8 self-synchronization check: valid `&str` never begins with a continuation byte.
        if (pat_bytes[0] & 0b1100_0000) == 0b1000_0000 {
            return Vec::new();
        }
        let (sp, ep) = self.search_interval(pat_bytes);
        if sp >= ep {
            return Vec::new();
        }
        let cap = max_hits.min(self.header.num_spans as usize);
        let mut dense_ids = Vec::with_capacity(cap.min(ep - sp));
        let mut seen = (cap > 32).then(|| HashSet::with_capacity(cap));
        for row in sp..ep {
            let pos = self.sa_at_row(row);
            self.resolve_pos_to_dense_ids(pos, pat_bytes.len(), &mut dense_ids, seen.as_mut());
            if dense_ids.len() >= max_hits {
                dense_ids.truncate(max_hits);
                break;
            }
        }
        dense_ids
    }

    /// Verify `.bsrc` generation (`bsrc_fnv1a` and byte length), enforce explicit
    /// `is_char_boundary` checks on `bsrc`, and locate up to `max_hits` distinct matching `dense_id`s.
    ///
    /// Scans `[sp, ep)` until `max_hits` distinct facts are collected or the interval is exhausted.
    /// Returns [`BfmiError::BsrcGenerationMismatch`] when `.bsrc` differs from `.bfmi` so the
    /// caller can safely fall back to token-space Block-Max WAND.
    pub fn locate_fact_dense_ids_in_bsrc(
        &self,
        bsrc: &BsrcStore,
        pattern: &str,
        max_hits: usize,
    ) -> Result<Vec<u32>, BfmiError> {
        let src = bsrc.as_str();
        self.verify_source_str(src)?;
        if pattern.is_empty() || max_hits == 0 || self.header.num_spans == 0 {
            return Ok(Vec::new());
        }
        let pat_bytes = pattern.as_bytes();
        let (sp, ep) = self.search_interval(pat_bytes);
        if sp >= ep {
            return Ok(Vec::new());
        }
        let cap = max_hits.min(self.header.num_spans as usize);
        let mut dense_ids = Vec::with_capacity(cap.min(ep - sp));
        let mut seen = (cap > 32).then(|| HashSet::with_capacity(cap));
        for row in sp..ep {
            let pos = self.sa_at_row(row);
            let end = pos.saturating_add(pat_bytes.len());
            if end > src.len() || !src.is_char_boundary(pos) || !src.is_char_boundary(end) {
                return Err(BfmiError::InvalidUtf8Boundary);
            }
            self.resolve_pos_to_dense_ids(pos, pat_bytes.len(), &mut dense_ids, seen.as_mut());
            if dense_ids.len() >= max_hits {
                dense_ids.truncate(max_hits);
                break;
            }
        }
        Ok(dense_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc64_ecma_matches_standard_ecma_182_check_vector() {
        assert_eq!(crc64_ecma(b""), 0x0000_0000_0000_0000);
        assert_eq!(crc64_ecma(b"123456789"), 0x6C40_DF5F_0B49_7347);
    }

    #[test]
    fn suffix_array_matches_naive_on_repetitive_and_nul_inputs() {
        let cases: &[&[u8]] = &[
            b"",
            b"a",
            b"\0",
            b"\0\0\0",
            b"aaaaaaaaaaaa",
            b"abaababaabaab",
            b"a\0b\0a\0\xff\xfe\0",
            "東京特許許可局局長と京都府知事".as_bytes(),
        ];
        for &text in cases {
            let got = build_suffix_array(text);
            let mut expected: Vec<usize> = (0..=text.len()).collect();
            expected.sort_by_key(|&i| &text[i..]);
            assert_eq!(got, expected, "SA mismatch for {:?}", text);
        }
    }

    #[test]
    fn header_is_64_bytes_and_detects_crc_tampering_and_corrupted_wm_invariants() {
        let src = "Alpha fact. Beta fact.";
        let spans = [(0, 11), (12, 22)];
        let mut bytes = BfmiIndex::compile_to_bytes(src, &spans);
        assert!(bytes.len() > BFMI_HEADER_LEN);
        assert_eq!(&bytes[0..8], &BFMI_MAGIC);

        let idx = BfmiIndex::from_bytes(bytes.clone()).unwrap();
        assert_eq!(idx.bsrc_text_len(), src.len() as u64);
        assert_eq!(idx.bsrc_fnv1a(), fnv1a(src.as_bytes()));
        assert_eq!(idx.header().sa_sample_rate, 32);
        assert_eq!(idx.header().isa_sample_rate, 64);

        // Adversarial out-of-bounds calls on public APIs never panic.
        assert_eq!(idx.sa_at_row(usize::MAX), src.len());
        assert_eq!(idx.backward_step(0, usize::MAX, b'A'), idx.search_interval(b"A"));
        assert_eq!(idx.locate_interval_dense_ids(usize::MAX, usize::MAX, 4, 8), Vec::<u32>::new());

        // Tamper with payload byte -> payload CRC64 must reject.
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        assert!(BfmiIndex::from_bytes(bytes.clone()).is_err());

        // Restore payload, tamper with header byte -> header CRC64 must reject.
        bytes[last] ^= 0x01;
        bytes[10] ^= 0x04;
        assert!(BfmiIndex::from_bytes(bytes.clone()).is_err());

        // Restore header, corrupt wm_zeros[0] AND recompute both CRCs -> structural validator must reject.
        bytes[10] ^= 0x04;
        let wm_zeros_off = BFMI_HEADER_LEN + 257 * 8;
        bytes[wm_zeros_off] ^= 0x01;
        let new_pay_crc = crc64_ecma(&bytes[BFMI_HEADER_LEN..]);
        bytes[48..56].copy_from_slice(&new_pay_crc.to_le_bytes());
        let new_hdr_crc = crc64_ecma(&bytes[0..56]);
        bytes[56..64].copy_from_slice(&new_hdr_crc.to_le_bytes());
        assert!(BfmiIndex::from_bytes(bytes).is_err());
    }
}
