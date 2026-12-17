//! Pure-Rust, zero-external-crate, `no_std + alloc`-compatible Byte-Level BPE
//! vocabulary codec (`.bvocab`) and zero-copy slice reader (`BvocabView<'a>`).
//!
//! Binary `.bvocab` v1 wire format (all integers little-endian):
//! - Header (64 bytes):
//!   - `0..8`:   Magic `BVOC\x00\x01\x00\x00` ([`BVOCAB_MAGIC`])
//!   - `8..12`:  `version: u32` (`1`)
//!   - `12..16`: `flags: u32` (`bits 0..=3` = [`PreTokenizerMode`])
//!   - `16..20`: `delimiter: u32` ([`TokenId`])
//!   - `20..24`: `num_pieces: u32`
//!   - `24..28`: `num_merges: u32`
//!   - `28..30`: `id_len: u16`
//!   - `30..32`: `delim_text_len: u16`
//!   - `32..36`: `dense_rank_limit: u32` (`max_rank + 1` when dense, else `0`)
//!   - `36..40`: `piece_blob_len: u32`
//!   - `40..48`: `reserved: u64` (`0`)
//!   - `48..56`: `header_fnv1a: u64` (FNV-1a over `header[0..48]`)
//!   - `56..64`: `payload_fnv1a: u64` (FNV-1a over `bytes[64..]`)
//! - Payload (`64..`):
//!   1. `id_bytes` (`id_len`) + `delim_text_bytes` (`delim_text_len`) + 4B align pad
//!   2. `first_byte_bounds: [u32; 257]` (`257 * 4 = 1028` bytes)
//!   3. `sorted_offsets: [u32; num_pieces + 1]`
//!   4. `sorted_ranks: [u32; num_pieces]`
//!   5. `piece_blob: [u8; piece_blob_len]` + 4B align pad
//!   6. Decode table:
//!      - `rank_to_sorted_idx: [u32; dense_rank_limit]` if `dense_rank_limit > 0`
//!      - else `sparse_rank_pairs: [(u32, u32); num_pieces]` sorted by `rank`
//!   7. `merge_rules: [(left: u32, right: u32, merged: u32); num_merges]`
//!      ordered by ascending `merged` rank.

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use crate::fact::{fnv1a, TokenBlock, TokenId};
use crate::tokenizer::Tokenizer;

/// 8-byte magic header identifying `.bvocab` v1 binary files.
pub const BVOCAB_MAGIC: [u8; 8] = *b"BVOC\x00\x01\x00\x00";

/// Format version for `.bvocab` v1.
pub const BVOCAB_VERSION: u32 = 1;

const HEADER_SIZE: usize = 64;
const DENSE_RANK_CAP: u32 = 1_048_576;
const STACK_BPE_CAP: usize = 128;
const NO_RANK: u64 = u64::MAX;

/// Canonical 128-bit `(fp_a, fp_b)` rank-table fingerprint of OpenAI's genuine 199,998-entry
/// `o200k_base` ordinary BPE vocabulary (`delimiter = 199_999`, `PreTokenizerMode::O200k`).
const O200K_GENUINE_NUM_PIECES: usize = 199_998;
const O200K_GENUINE_DELIMITER: TokenId = 199_999;
const O200K_RANK_FP_A: u64 = 0x45fb_a2b6_182a_5e74;
const O200K_RANK_FP_B: u64 = 0x9b8d_c1d8_f92f_347d;

/// Pre-tokenization splitting strategy applied before greedy BPE pair merging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PreTokenizerMode {
    /// Exact pure-Rust implementation of OpenAI `o200k_base` Unicode regex splitting.
    O200k = 0,
    /// Pure-Rust implementation of OpenAI `cl100k_base` Unicode regex splitting.
    Cl100k = 1,
    /// No regex pre-splitting: runs greedy BPE directly across the entire byte slice.
    RawBytes = 2,
}

impl PreTokenizerMode {
    fn from_flags(flags: u32) -> Result<Self, BvocabError> {
        match flags {
            0 => Ok(Self::O200k),
            1 => Ok(Self::Cl100k),
            2 => Ok(Self::RawBytes),
            other => Err(BvocabError::UnsupportedFlags(other)),
        }
    }

    fn id_tag(self) -> &'static str {
        match self {
            Self::O200k => "o200k",
            Self::Cl100k => "cl100k",
            Self::RawBytes => "raw",
        }
    }
}

/// Canonical binary BPE merge rule `(left, right) -> merged`, ordered by ascending `merged` rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeRule {
    pub left: TokenId,
    pub right: TokenId,
    pub merged: TokenId,
}

/// Errors returned while constructing, parsing, validating, or fallibly encoding `.bvocab` artifacts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BvocabError {
    EmptyVocabulary,
    EmptyTokenPiece,
    DuplicateTokenPiece,
    DuplicateTokenRank(TokenId),
    DelimiterCollidesWithRank(TokenId),
    IncompleteByteCoverage(u8),
    UnencodableByte(u8),
    InvalidBase64Line(usize),
    InvalidRankLine(usize),
    Truncated,
    InvalidMagic,
    UnsupportedVersion(u32),
    UnsupportedFlags(u32),
    HeaderChecksumMismatch { expected: u64, actual: u64 },
    PayloadChecksumMismatch { expected: u64, actual: u64 },
    InvalidUtf8Metadata,
    MalformedSection(&'static str),
}

impl fmt::Display for BvocabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVocabulary => write!(f, "bvocab vocabulary cannot be empty"),
            Self::EmptyTokenPiece => write!(f, "bvocab token byte piece cannot be empty"),
            Self::DuplicateTokenPiece => write!(f, "duplicate byte piece in bvocab entries"),
            Self::DuplicateTokenRank(r) => write!(f, "duplicate token rank {r} in bvocab entries"),
            Self::DelimiterCollidesWithRank(r) => {
                write!(f, "delimiter token {r} collides with an ordinary BPE rank")
            }
            Self::IncompleteByteCoverage(b) => write!(
                f,
                "bvocab missing required single-byte fallback token for 0x{b:02x}"
            ),
            Self::UnencodableByte(b) => write!(
                f,
                "partial bvocab vocabulary cannot encode unmapped byte 0x{b:02x}"
            ),
            Self::InvalidBase64Line(line) => write!(f, "invalid base64 at line {line}"),
            Self::InvalidRankLine(line) => write!(f, "invalid rank integer at line {line}"),
            Self::Truncated => write!(f, "truncated .bvocab binary image"),
            Self::InvalidMagic => write!(f, "invalid .bvocab magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .bvocab version {v}"),
            Self::UnsupportedFlags(fl) => write!(f, "unsupported .bvocab flags 0x{fl:x}"),
            Self::HeaderChecksumMismatch { expected, actual } => write!(
                f,
                ".bvocab header FNV-1a mismatch (expected 0x{expected:016x}, got 0x{actual:016x})"
            ),
            Self::PayloadChecksumMismatch { expected, actual } => write!(
                f,
                ".bvocab payload FNV-1a mismatch (expected 0x{expected:016x}, got 0x{actual:016x})"
            ),
            Self::InvalidUtf8Metadata => write!(f, "invalid UTF-8 in .bvocab metadata"),
            Self::MalformedSection(msg) => write!(f, "malformed .bvocab section: {msg}"),
        }
    }
}

impl core::error::Error for BvocabError {}

/// Compute a deterministic 128-bit fingerprint over the canonically sorted `(piece_bytes, rank)` table.
pub fn compute_rank_table_fingerprint(
    sorted_offsets: &[u32],
    sorted_ranks: &[TokenId],
    piece_blob: &[u8],
) -> (u64, u64) {
    const FNV_OFFSET_A: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_OFFSET_B: u64 = 0x8422_2325_cbf2_9ce4;
    const FNV_PRIME_A: u64 = 0x0000_0100_0000_01b3;
    const FNV_PRIME_B: u64 = 0x0000_0100_0000_01d9;

    #[inline]
    fn feed(h_a: &mut u64, h_b: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h_a ^= b as u64;
            *h_a = h_a.wrapping_mul(FNV_PRIME_A);
            *h_b = h_b.wrapping_mul(FNV_PRIME_B) ^ (b as u64);
        }
    }

    let mut h_a = FNV_OFFSET_A;
    let mut h_b = FNV_OFFSET_B;
    let n = sorted_ranks.len() as u64;
    feed(&mut h_a, &mut h_b, &n.to_le_bytes());
    for (i, &rank_val) in sorted_ranks.iter().enumerate() {
        let s = sorted_offsets[i] as usize;
        let e = sorted_offsets[i + 1] as usize;
        let piece = &piece_blob[s..e];
        let plen = (piece.len() as u32).to_le_bytes();
        let rank = rank_val.to_le_bytes();
        feed(&mut h_a, &mut h_b, &plen);
        feed(&mut h_a, &mut h_b, piece);
        feed(&mut h_a, &mut h_b, &rank);
    }
    (h_a, h_b)
}

fn verify_full_single_byte_coverage(sorted_entries: &[(Vec<u8>, u32)]) -> Result<(), BvocabError> {
    let mut covered = [false; 256];
    for (piece, _) in sorted_entries {
        if piece.len() == 1 {
            covered[piece[0] as usize] = true;
        }
    }
    for (byte_val, &ok) in covered.iter().enumerate() {
        if !ok {
            return Err(BvocabError::IncompleteByteCoverage(byte_val as u8));
        }
    }
    Ok(())
}

fn validate_and_sort_entries(
    entries: &[(Vec<u8>, u32)],
    delimiter: TokenId,
    require_full_byte_coverage: bool,
) -> Result<Vec<(Vec<u8>, u32)>, BvocabError> {
    if entries.is_empty() {
        return Err(BvocabError::EmptyVocabulary);
    }
    let mut sorted: Vec<(Vec<u8>, u32)> = Vec::with_capacity(entries.len());
    for (piece, rank) in entries {
        if piece.is_empty() {
            return Err(BvocabError::EmptyTokenPiece);
        }
        if *rank == delimiter {
            return Err(BvocabError::DelimiterCollidesWithRank(*rank));
        }
        sorted.push((piece.clone(), *rank));
    }
    sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for w in sorted.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(BvocabError::DuplicateTokenPiece);
        }
    }
    let mut ranks_check: Vec<u32> = sorted.iter().map(|e| e.1).collect();
    ranks_check.sort_unstable();
    for w in ranks_check.windows(2) {
        if w[0] == w[1] {
            return Err(BvocabError::DuplicateTokenRank(w[0]));
        }
    }
    if require_full_byte_coverage {
        verify_full_single_byte_coverage(&sorted)?;
    }
    Ok(sorted)
}

/// Owned pure-Rust, zero-external-crate Byte-Level BPE encoder & decoder.
///
/// Enforces full 256 single-byte fallback coverage (`0x00..=0xFF`) so [`Tokenizer::encode_text`]
/// and [`Tokenizer::encode_fact`] are total and lossless across arbitrary UTF-8 inputs.
#[derive(Clone, Debug)]
pub struct BvocabCodec {
    id_str: String,
    has_custom_id: bool,
    rank_fingerprint: (u64, u64),
    delimiter: TokenId,
    delimiter_text: String,
    pre_tokenizer: PreTokenizerMode,
    first_byte_bounds: [u32; 257],
    sorted_offsets: Vec<u32>,
    sorted_ranks: Vec<TokenId>,
    piece_blob: Vec<u8>,
    /// Flat power-of-two open-addressed FNV-1a hash table mapping `slot -> sorted_idx` (`u32::MAX` = empty).
    hash_slots: Vec<u32>,
    hash_mask: usize,
    /// Dense `rank -> sorted_idx` (`u32::MAX` = unmapped) when `max_rank < DENSE_RANK_CAP`.
    dense_rank_to_sorted: Vec<u32>,
    /// Fallback `(rank, sorted_idx)` sorted by `rank` when `dense_rank_to_sorted` is empty.
    sparse_rank_to_sorted: Vec<(TokenId, u32)>,
    /// Rank-ordered binary merge rules `(left, right) -> merged`.
    merge_rules: Vec<MergeRule>,
}

impl BvocabCodec {
    /// Construct a `BvocabCodec` from `(byte_piece, rank)` entries and a pack `delimiter` token ID.
    ///
    /// Empty pieces or duplicate entries colliding with `delimiter` are deduplicated (first-seen
    /// piece/rank wins), while full 256 single-byte coverage (`0x00..=0xFF`) is strictly required
    /// (panicking if any single-byte fallback token is missing; use [`Self::try_from_rank_entries`]
    /// for non-panicking validation or [`Self::try_from_partial_rank_entries`] for partial vocabs).
    pub fn from_rank_entries(entries: &[(Vec<u8>, u32)], delimiter: TokenId) -> Self {
        match Self::try_from_rank_entries(entries, delimiter) {
            Ok(codec) => codec,
            Err(BvocabError::IncompleteByteCoverage(b)) => panic!(
                "BvocabCodec::from_rank_entries requires all 256 single-byte tokens (missing 0x{b:02x}); \
                 use try_from_rank_entries or try_from_partial_rank_entries"
            ),
            Err(BvocabError::EmptyVocabulary) => panic!(
                "BvocabCodec::from_rank_entries requires a non-empty 256-byte BPE vocabulary"
            ),
            Err(_) => {
                // Sanitize duplicates / empty pieces deterministically (first-seen piece/rank wins).
                let mut cleaned: Vec<(Vec<u8>, u32)> = entries
                    .iter()
                    .filter(|(bytes, rank)| !bytes.is_empty() && *rank != delimiter)
                    .cloned()
                    .collect();
                cleaned.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                cleaned.dedup_by(|a, b| a.1 == b.1);
                cleaned.sort_by(|a, b| a.0.cmp(&b.0));
                cleaned.dedup_by(|a, b| a.0 == b.0);
                if let Err(BvocabError::IncompleteByteCoverage(b)) =
                    verify_full_single_byte_coverage(&cleaned)
                {
                    panic!(
                        "BvocabCodec::from_rank_entries requires all 256 single-byte tokens (missing 0x{b:02x}); \
                         use try_from_rank_entries or try_from_partial_rank_entries"
                    );
                }
                Self::build_validated(
                    cleaned,
                    delimiter,
                    None,
                    "<|endoftext|>".to_string(),
                    PreTokenizerMode::O200k,
                )
            }
        }
    }

    /// Strictly validate (including full `0x00..=0xFF` single-byte coverage) and build a `BvocabCodec`.
    pub fn try_from_rank_entries(
        entries: &[(Vec<u8>, u32)],
        delimiter: TokenId,
    ) -> Result<Self, BvocabError> {
        let sorted = validate_and_sort_entries(entries, delimiter, true)?;
        Ok(Self::build_validated(
            sorted,
            delimiter,
            None,
            "<|endoftext|>".to_string(),
            PreTokenizerMode::O200k,
        ))
    }

    /// Build a [`PartialBvocabCodec`] from a vocabulary that may omit some single-byte fallback
    /// tokens, providing fallible [`PartialBvocabCodec::try_encode_text`] /
    /// [`PartialBvocabCodec::try_encode_bytes`] without implementing infallible [`Tokenizer`].
    pub fn try_from_partial_rank_entries(
        entries: &[(Vec<u8>, u32)],
        delimiter: TokenId,
    ) -> Result<PartialBvocabCodec, BvocabError> {
        PartialBvocabCodec::try_from_rank_entries(entries, delimiter)
    }

    /// Parse a `.tiktoken` text vocabulary (`<base64_piece> <rank>` per line) with zero external crates.
    pub fn from_tiktoken_str(
        id: impl Into<String>,
        contents: &str,
        delimiter: TokenId,
    ) -> Result<Self, BvocabError> {
        let mut entries = Vec::new();
        for (idx, line) in contents.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64 = parts.next().ok_or(BvocabError::InvalidBase64Line(idx + 1))?;
            let rank_s = parts.next().ok_or(BvocabError::InvalidRankLine(idx + 1))?;
            let piece =
                decode_base64_pure(b64).ok_or(BvocabError::InvalidBase64Line(idx + 1))?;
            let rank: u32 = rank_s
                .parse()
                .map_err(|_| BvocabError::InvalidRankLine(idx + 1))?;
            entries.push((piece, rank));
        }
        Ok(Self::try_from_rank_entries(&entries, delimiter)?.with_id(id))
    }

    fn default_id_for_fingerprint(
        num_pieces: usize,
        delimiter: TokenId,
        pre_tokenizer: PreTokenizerMode,
        fp: (u64, u64),
    ) -> String {
        if num_pieces == O200K_GENUINE_NUM_PIECES
            && delimiter == O200K_GENUINE_DELIMITER
            && pre_tokenizer == PreTokenizerMode::O200k
            && fp == (O200K_RANK_FP_A, O200K_RANK_FP_B)
        {
            "o200k_base:1".to_string()
        } else {
            format!(
                "bvocab:1:{}:{}:{:016x}{:016x}",
                pre_tokenizer.id_tag(),
                delimiter,
                fp.0,
                fp.1
            )
        }
    }

    fn build_validated(
        sorted_entries: Vec<(Vec<u8>, u32)>,
        delimiter: TokenId,
        explicit_id: Option<String>,
        delimiter_text: String,
        pre_tokenizer: PreTokenizerMode,
    ) -> Self {
        let num_pieces = sorted_entries.len();
        let total_blob: usize = sorted_entries.iter().map(|(p, _)| p.len()).sum();

        let mut first_byte_bounds = [0u32; 257];
        let mut sorted_offsets = Vec::with_capacity(num_pieces + 1);
        let mut sorted_ranks = Vec::with_capacity(num_pieces);
        let mut piece_blob = Vec::with_capacity(total_blob);

        let mut cur_byte = 0usize;
        let mut max_rank = 0u32;
        for (idx, (piece, rank)) in sorted_entries.iter().enumerate() {
            let b0 = piece[0] as usize;
            while cur_byte <= b0 {
                first_byte_bounds[cur_byte] = idx as u32;
                cur_byte += 1;
            }
            sorted_offsets.push(piece_blob.len() as u32);
            sorted_ranks.push(*rank);
            piece_blob.extend_from_slice(piece);
            if *rank > max_rank {
                max_rank = *rank;
            }
        }
        while cur_byte <= 256 {
            first_byte_bounds[cur_byte] = num_pieces as u32;
            cur_byte += 1;
        }
        sorted_offsets.push(piece_blob.len() as u32);

        let rank_fingerprint =
            compute_rank_table_fingerprint(&sorted_offsets, &sorted_ranks, &piece_blob);
        let (id_str, has_custom_id) = match explicit_id {
            Some(custom) => (custom, true),
            None => (
                Self::default_id_for_fingerprint(
                    num_pieces,
                    delimiter,
                    pre_tokenizer,
                    rank_fingerprint,
                ),
                false,
            ),
        };

        let (hash_slots, hash_mask) =
            Self::build_hash_table(num_pieces, &sorted_offsets, &piece_blob);

        let (dense_rank_to_sorted, sparse_rank_to_sorted) = if max_rank < DENSE_RANK_CAP {
            let mut dense = vec![u32::MAX; (max_rank as usize) + 1];
            for (sorted_idx, &r) in sorted_ranks.iter().enumerate() {
                dense[r as usize] = sorted_idx as u32;
            }
            (dense, Vec::new())
        } else {
            let mut pairs: Vec<(TokenId, u32)> = sorted_ranks
                .iter()
                .enumerate()
                .map(|(idx, &r)| (r, idx as u32))
                .collect();
            pairs.sort_unstable_by_key(|&(r, _)| r);
            (Vec::new(), pairs)
        };

        let mut codec = Self {
            id_str,
            has_custom_id,
            rank_fingerprint,
            delimiter,
            delimiter_text,
            pre_tokenizer,
            first_byte_bounds,
            sorted_offsets,
            sorted_ranks,
            piece_blob,
            hash_slots,
            hash_mask,
            dense_rank_to_sorted,
            sparse_rank_to_sorted,
            merge_rules: Vec::new(),
        };
        codec.merge_rules = codec.derive_merge_rules();
        codec
    }

    fn build_hash_table(
        num_pieces: usize,
        sorted_offsets: &[u32],
        piece_blob: &[u8],
    ) -> (Vec<u32>, usize) {
        let cap = (num_pieces.saturating_mul(2).max(16)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![u32::MAX; cap];
        for idx in 0..num_pieces {
            let start = sorted_offsets[idx] as usize;
            let end = sorted_offsets[idx + 1] as usize;
            let piece = &piece_blob[start..end];
            let mut pos = (fnv1a(piece) as usize) & mask;
            while slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            slots[pos] = idx as u32;
        }
        (slots, mask)
    }

    fn derive_merge_rules(&self) -> Vec<MergeRule> {
        let mut rules = Vec::new();
        let n = self.vocab_size();
        for sorted_idx in 0..n {
            let start = self.sorted_offsets[sorted_idx] as usize;
            let end = self.sorted_offsets[sorted_idx + 1] as usize;
            let piece = &self.piece_blob[start..end];
            if piece.len() < 2 {
                continue;
            }
            let r = self.sorted_ranks[sorted_idx];
            if let Some((left, right)) =
                bpe_decompose_pair(piece, r, |sub| self.lookup_piece(sub))
            {
                rules.push(MergeRule {
                    left,
                    right,
                    merged: r,
                });
            }
        }
        rules.sort_unstable_by_key(|rule| rule.merged);
        rules
    }

    /// Return the deterministic 128-bit `(fp_a, fp_b)` fingerprint of this codec's rank table.
    pub fn rank_table_fingerprint(&self) -> (u64, u64) {
        self.rank_fingerprint
    }

    /// Override and pin the tokenizer identifier string reported by [`Tokenizer::id`].
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id_str = id.into();
        self.has_custom_id = true;
        self
    }

    /// Override the textual representation emitted when decoding the pack delimiter token.
    pub fn with_delimiter_text(mut self, delimiter_text: impl Into<String>) -> Self {
        self.delimiter_text = delimiter_text.into();
        self
    }

    /// Configure the pre-tokenization mode (`O200k` by default), updating the content-bound
    /// default [`Tokenizer::id`] unless an explicit ID was pinned via [`Self::with_id`].
    pub fn with_pre_tokenizer(mut self, mode: PreTokenizerMode) -> Self {
        self.pre_tokenizer = mode;
        if !self.has_custom_id {
            self.id_str = Self::default_id_for_fingerprint(
                self.sorted_ranks.len(),
                self.delimiter,
                self.pre_tokenizer,
                self.rank_fingerprint,
            );
        }
        self
    }

    /// Active pre-tokenization mode.
    pub fn pre_tokenizer_mode(&self) -> PreTokenizerMode {
        self.pre_tokenizer
    }

    /// Number of byte pieces in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.sorted_ranks.len()
    }

    /// Rank-ordered BPE merge rules `(left, right) -> merged`.
    pub fn merge_rules(&self) -> &[MergeRule] {
        &self.merge_rules
    }

    /// O(1) lookup of a raw byte piece's token rank.
    #[inline]
    pub fn lookup_piece(&self, piece: &[u8]) -> Option<TokenId> {
        if piece.is_empty() {
            return None;
        }
        if piece.len() == 1 {
            let b0 = piece[0] as usize;
            let lo = self.first_byte_bounds[b0] as usize;
            let hi = self.first_byte_bounds[b0 + 1] as usize;
            if lo < hi {
                let s = self.sorted_offsets[lo] as usize;
                let e = self.sorted_offsets[lo + 1] as usize;
                if e - s == 1 {
                    return Some(self.sorted_ranks[lo]);
                }
            }
            return None;
        }
        let mut pos = (fnv1a(piece) as usize) & self.hash_mask;
        loop {
            let slot = self.hash_slots[pos];
            if slot == u32::MAX {
                return None;
            }
            let idx = slot as usize;
            let s = self.sorted_offsets[idx] as usize;
            let e = self.sorted_offsets[idx + 1] as usize;
            if &self.piece_blob[s..e] == piece {
                return Some(self.sorted_ranks[idx]);
            }
            pos = (pos + 1) & self.hash_mask;
        }
    }

    /// Return the raw vocabulary bytes for an ordinary token ID (`None` for delimiter or unknown IDs).
    #[inline]
    pub fn token_bytes(&self, token: TokenId) -> Option<&[u8]> {
        let sorted_idx = if !self.dense_rank_to_sorted.is_empty() {
            let idx = *self.dense_rank_to_sorted.get(token as usize)?;
            if idx == u32::MAX {
                return None;
            }
            idx as usize
        } else {
            let pos = self
                .sparse_rank_to_sorted
                .binary_search_by_key(&token, |&(r, _)| r)
                .ok()?;
            self.sparse_rank_to_sorted[pos].1 as usize
        };
        if sorted_idx >= self.sorted_ranks.len() {
            return None;
        }
        let s = self.sorted_offsets[sorted_idx] as usize;
        let e = self.sorted_offsets[sorted_idx + 1] as usize;
        self.piece_blob.get(s..e)
    }

    /// Encode UTF-8 text into BPE token IDs using the configured pre-tokenizer and greedy lowest-rank merges.
    pub fn encode_text(&self, text: &str) -> Vec<TokenId> {
        encode_with_lookup(text, self.pre_tokenizer, |piece| self.lookup_piece(piece))
    }

    /// Encode an arbitrary raw byte slice directly with greedy lowest-rank BPE merges (no regex split).
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        let mut out = Vec::new();
        bpe_encode_piece(bytes, &mut out, |piece| self.lookup_piece(piece));
        out
    }

    /// Decode a slice of token IDs into raw bytes (rendering `delimiter` as `delimiter_text` bytes).
    pub fn decode_bytes(&self, tokens: &[TokenId]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            if t == self.delimiter {
                raw.extend_from_slice(self.delimiter_text.as_bytes());
            } else if let Some(b) = self.token_bytes(t) {
                raw.extend_from_slice(b);
            }
        }
        raw
    }

    /// Decode token IDs back into UTF-8 text (lossy fallback on incomplete UTF-8 byte sequences).
    pub fn decode_tokens(&self, tokens: &[TokenId]) -> String {
        let raw = self.decode_bytes(tokens);
        match String::from_utf8(raw) {
            Ok(s) => s,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        }
    }

    /// Fallibly serialize this vocabulary into `.bvocab` v1 bytes, checking format size limits.
    pub fn try_to_bvocab_bytes(&self) -> Result<Vec<u8>, BvocabError> {
        let num_pieces = self.sorted_ranks.len();
        let num_merges = self.merge_rules.len();
        let id_bytes = self.id_str.as_bytes();
        let delim_bytes = self.delimiter_text.as_bytes();
        if id_bytes.len() > u16::MAX as usize || delim_bytes.len() > u16::MAX as usize {
            return Err(BvocabError::MalformedSection(
                "metadata string exceeds u16::MAX bytes",
            ));
        }
        if num_pieces > u32::MAX as usize
            || num_merges > u32::MAX as usize
            || self.piece_blob.len() > u32::MAX as usize
        {
            return Err(BvocabError::MalformedSection(
                "vocabulary section exceeds u32::MAX limit",
            ));
        }
        let dense_limit = self.dense_rank_to_sorted.len();

        let meta_unpadded = id_bytes.len() + delim_bytes.len();
        let meta_padded = align4(meta_unpadded);
        let blob_padded = align4(self.piece_blob.len());
        let decode_bytes = if dense_limit > 0 {
            dense_limit * 4
        } else {
            num_pieces * 8
        };
        let payload_len = meta_padded
            + 257 * 4
            + (num_pieces + 1) * 4
            + num_pieces * 4
            + blob_padded
            + decode_bytes
            + num_merges * 12;

        let mut out = Vec::with_capacity(HEADER_SIZE + payload_len);
        out.resize(HEADER_SIZE, 0u8);

        // 1. Metadata strings + 4-byte alignment
        out.extend_from_slice(id_bytes);
        out.extend_from_slice(delim_bytes);
        out.resize(HEADER_SIZE + meta_padded, 0u8);

        // 2. first_byte_bounds: [u32; 257]
        for &b in &self.first_byte_bounds {
            out.extend_from_slice(&b.to_le_bytes());
        }

        // 3. sorted_offsets: [u32; num_pieces + 1]
        for &off in &self.sorted_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }

        // 4. sorted_ranks: [u32; num_pieces]
        for &rank in &self.sorted_ranks {
            out.extend_from_slice(&rank.to_le_bytes());
        }

        // 5. piece_blob + 4-byte alignment
        let before_blob = out.len();
        out.extend_from_slice(&self.piece_blob);
        out.resize(before_blob + blob_padded, 0u8);

        // 6. Decode index
        if dense_limit > 0 {
            for &idx in &self.dense_rank_to_sorted {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        } else {
            for &(rank, idx) in &self.sparse_rank_to_sorted {
                out.extend_from_slice(&rank.to_le_bytes());
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }

        // 7. Rank-ordered merge rules
        for rule in &self.merge_rules {
            out.extend_from_slice(&rule.left.to_le_bytes());
            out.extend_from_slice(&rule.right.to_le_bytes());
            out.extend_from_slice(&rule.merged.to_le_bytes());
        }

        debug_assert_eq!(out.len(), HEADER_SIZE + payload_len);
        let payload_crc = fnv1a(&out[HEADER_SIZE..]);

        // Populate 64-byte header
        let flags = self.pre_tokenizer as u32;
        out[0..8].copy_from_slice(&BVOCAB_MAGIC);
        out[8..12].copy_from_slice(&BVOCAB_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&self.delimiter.to_le_bytes());
        out[20..24].copy_from_slice(&(num_pieces as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(num_merges as u32).to_le_bytes());
        out[28..30].copy_from_slice(&(id_bytes.len() as u16).to_le_bytes());
        out[30..32].copy_from_slice(&(delim_bytes.len() as u16).to_le_bytes());
        out[32..36].copy_from_slice(&(dense_limit as u32).to_le_bytes());
        out[36..40].copy_from_slice(&(self.piece_blob.len() as u32).to_le_bytes());
        out[40..48].copy_from_slice(&0u64.to_le_bytes());
        let header_crc = fnv1a(&out[0..48]);
        out[48..56].copy_from_slice(&header_crc.to_le_bytes());
        out[56..64].copy_from_slice(&payload_crc.to_le_bytes());

        Ok(out)
    }

    /// Serialize this vocabulary into the compact `.bvocab` v1 binary format (`BVOC\x00\x01\x00\x00`).
    pub fn to_bvocab_bytes(&self) -> Vec<u8> {
        self.try_to_bvocab_bytes()
            .expect(".bvocab metadata and section sizes fit v1 wire limits")
    }

    /// Deserialize an owned `BvocabCodec` (including O(1) hash lookup table) from `.bvocab` bytes.
    pub fn from_bvocab_bytes(bytes: &[u8]) -> Result<Self, BvocabError> {
        let view = BvocabView::from_bytes(bytes)?;
        view.to_owned_codec()
    }
}

impl Tokenizer for BvocabCodec {
    fn id(&self) -> &str {
        &self.id_str
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        BvocabCodec::encode_text(self, text)
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        self.decode_tokens(tokens)
    }

    fn delimiter(&self) -> TokenId {
        self.delimiter
    }
}

/// Explicit partial-vocabulary BPE codec for callers working with restricted byte subsets
/// (e.g. ASCII-only vocabularies). Deliberately does **not** implement infallible [`Tokenizer`];
/// unmapped bytes are reported explicitly as [`BvocabError::UnencodableByte`].
#[derive(Clone, Debug)]
pub struct PartialBvocabCodec {
    inner: BvocabCodec,
}

impl PartialBvocabCodec {
    /// Validate non-empty, duplicate-free `(byte_piece, rank)` entries without requiring full
    /// 256-byte fallback coverage.
    pub fn try_from_rank_entries(
        entries: &[(Vec<u8>, u32)],
        delimiter: TokenId,
    ) -> Result<Self, BvocabError> {
        let sorted = validate_and_sort_entries(entries, delimiter, false)?;
        Ok(Self {
            inner: BvocabCodec::build_validated(
                sorted,
                delimiter,
                None,
                "<|endoftext|>".to_string(),
                PreTokenizerMode::O200k,
            ),
        })
    }

    /// Configure the pre-tokenization mode (`O200k` by default).
    pub fn with_pre_tokenizer(mut self, mode: PreTokenizerMode) -> Self {
        self.inner = self.inner.with_pre_tokenizer(mode);
        self
    }

    /// Number of byte pieces in this partial vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// Pack delimiter token ID.
    pub fn delimiter(&self) -> TokenId {
        self.inner.delimiter()
    }

    /// Content-bound identifier string for this partial vocabulary.
    pub fn id(&self) -> &str {
        self.inner.id()
    }

    /// Fallibly encode UTF-8 text into BPE token IDs, returning [`BvocabError::UnencodableByte`]
    /// if any unmerged byte lacks a token in this partial vocabulary.
    pub fn try_encode_text(&self, text: &str) -> Result<Vec<TokenId>, BvocabError> {
        try_encode_with_lookup(text, self.inner.pre_tokenizer, |piece| {
            self.inner.lookup_piece(piece)
        })
    }

    /// Fallibly encode raw bytes with greedy lowest-rank BPE merges, returning
    /// [`BvocabError::UnencodableByte`] if any unmerged byte lacks a token.
    pub fn try_encode_bytes(&self, bytes: &[u8]) -> Result<Vec<TokenId>, BvocabError> {
        let mut out = Vec::new();
        try_bpe_encode_piece(bytes, &mut out, |piece| self.inner.lookup_piece(piece))?;
        Ok(out)
    }

    /// Decode token IDs back into raw bytes.
    pub fn decode_bytes(&self, tokens: &[TokenId]) -> Vec<u8> {
        self.inner.decode_bytes(tokens)
    }

    /// Decode token IDs back into UTF-8 text (lossy fallback on incomplete UTF-8 sequences).
    pub fn decode_tokens(&self, tokens: &[TokenId]) -> String {
        self.inner.decode_tokens(tokens)
    }
}

/// Zero-copy `.bvocab` slice view performing BPE encoding and decoding directly over `&'a [u8]`.
#[derive(Clone, Copy, Debug)]
pub struct BvocabView<'a> {
    id_str: &'a str,
    delimiter_text: &'a str,
    delimiter: TokenId,
    pre_tokenizer: PreTokenizerMode,
    num_pieces: usize,
    num_merges: usize,
    dense_rank_limit: usize,
    first_byte_bounds_bytes: &'a [u8],
    sorted_offsets_bytes: &'a [u8],
    sorted_ranks_bytes: &'a [u8],
    piece_blob: &'a [u8],
    decode_index_bytes: &'a [u8],
    merge_rules_bytes: &'a [u8],
}

impl<'a> BvocabView<'a> {
    /// Validate `.bvocab` magic, header/payload FNV-1a checksums, section bounds, full 256-byte
    /// fallback coverage, and bijective decode-table integrity, returning a zero-copy
    /// `BvocabView<'a>` with zero heap allocations.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, BvocabError> {
        if bytes.len() < HEADER_SIZE {
            return Err(BvocabError::Truncated);
        }
        if bytes[0..8] != BVOCAB_MAGIC {
            return Err(BvocabError::InvalidMagic);
        }
        let version = read_u32_le(bytes, 8);
        if version != BVOCAB_VERSION {
            return Err(BvocabError::UnsupportedVersion(version));
        }
        let expected_hdr_crc = read_u64_le(bytes, 48);
        let actual_hdr_crc = fnv1a(&bytes[0..48]);
        if expected_hdr_crc != actual_hdr_crc {
            return Err(BvocabError::HeaderChecksumMismatch {
                expected: expected_hdr_crc,
                actual: actual_hdr_crc,
            });
        }
        let expected_pay_crc = read_u64_le(bytes, 56);
        let actual_pay_crc = fnv1a(&bytes[HEADER_SIZE..]);
        if expected_pay_crc != actual_pay_crc {
            return Err(BvocabError::PayloadChecksumMismatch {
                expected: expected_pay_crc,
                actual: actual_pay_crc,
            });
        }

        let flags = read_u32_le(bytes, 12);
        let pre_tokenizer = PreTokenizerMode::from_flags(flags)?;
        if read_u64_le(bytes, 40) != 0 {
            return Err(BvocabError::MalformedSection("non-zero reserved header field"));
        }
        let delimiter = read_u32_le(bytes, 16);
        let num_pieces = read_u32_le(bytes, 20) as usize;
        let num_merges = read_u32_le(bytes, 24) as usize;
        let id_len = read_u16_le(bytes, 28) as usize;
        let delim_text_len = read_u16_le(bytes, 30) as usize;
        let dense_rank_limit = read_u32_le(bytes, 32) as usize;
        let piece_blob_len = read_u32_le(bytes, 36) as usize;

        if num_pieces == 0 {
            return Err(BvocabError::EmptyVocabulary);
        }

        let meta_padded = align4(id_len.saturating_add(delim_text_len));
        let blob_padded = align4(piece_blob_len);
        let first_bounds_len = 257usize * 4;
        let offsets_len = num_pieces
            .checked_add(1)
            .and_then(|v| v.checked_mul(4))
            .ok_or(BvocabError::MalformedSection("offsets overflow"))?;
        let ranks_len = num_pieces
            .checked_mul(4)
            .ok_or(BvocabError::MalformedSection("ranks overflow"))?;
        let decode_len = if dense_rank_limit > 0 {
            dense_rank_limit
                .checked_mul(4)
                .ok_or(BvocabError::MalformedSection("dense decode overflow"))?
        } else {
            num_pieces
                .checked_mul(8)
                .ok_or(BvocabError::MalformedSection("sparse decode overflow"))?
        };
        let merges_len = num_merges
            .checked_mul(12)
            .ok_or(BvocabError::MalformedSection("merges overflow"))?;

        let expected_total = HEADER_SIZE
            .checked_add(meta_padded)
            .and_then(|v| v.checked_add(first_bounds_len))
            .and_then(|v| v.checked_add(offsets_len))
            .and_then(|v| v.checked_add(ranks_len))
            .and_then(|v| v.checked_add(blob_padded))
            .and_then(|v| v.checked_add(decode_len))
            .and_then(|v| v.checked_add(merges_len))
            .ok_or(BvocabError::MalformedSection("total length overflow"))?;

        if bytes.len() != expected_total {
            return Err(BvocabError::Truncated);
        }

        let mut cur = HEADER_SIZE;
        let id_str = core::str::from_utf8(&bytes[cur..cur + id_len])
            .map_err(|_| BvocabError::InvalidUtf8Metadata)?;
        let delimiter_text =
            core::str::from_utf8(&bytes[cur + id_len..cur + id_len + delim_text_len])
                .map_err(|_| BvocabError::InvalidUtf8Metadata)?;
        cur += meta_padded;

        let first_byte_bounds_bytes = &bytes[cur..cur + first_bounds_len];
        cur += first_bounds_len;

        let sorted_offsets_bytes = &bytes[cur..cur + offsets_len];
        cur += offsets_len;

        let sorted_ranks_bytes = &bytes[cur..cur + ranks_len];
        cur += ranks_len;

        let piece_blob = &bytes[cur..cur + piece_blob_len];
        cur += blob_padded;

        let decode_index_bytes = &bytes[cur..cur + decode_len];
        cur += decode_len;

        let merge_rules_bytes = &bytes[cur..cur + merges_len];

        // 1. Verify structural boundary endpoints
        if read_u32_le(first_byte_bounds_bytes, 0) != 0
            || read_u32_le(first_byte_bounds_bytes, 256 * 4) as usize != num_pieces
        {
            return Err(BvocabError::MalformedSection("first_byte_bounds endpoints"));
        }
        if read_u32_le(sorted_offsets_bytes, 0) != 0
            || read_u32_le(sorted_offsets_bytes, num_pieces * 4) as usize != piece_blob_len
        {
            return Err(BvocabError::MalformedSection("sorted_offsets endpoints"));
        }

        // 2. Verify strictly increasing piece offsets, strict lexicographical piece order,
        //    and delimiter non-collision across all `num_pieces` entries.
        let mut prev_off = 0usize;
        let mut prev_piece: Option<&[u8]> = None;
        for i in 0..num_pieces {
            let next_off = read_u32_le(sorted_offsets_bytes, (i + 1) * 4) as usize;
            if next_off <= prev_off || next_off > piece_blob_len {
                return Err(BvocabError::MalformedSection(
                    "non-increasing or out-of-range piece offsets",
                ));
            }
            let piece = &piece_blob[prev_off..next_off];
            if let Some(pp) = prev_piece {
                if piece <= pp {
                    return Err(BvocabError::MalformedSection(
                        "pieces not strictly sorted lexicographically",
                    ));
                }
            }
            let rank = read_u32_le(sorted_ranks_bytes, i * 4);
            if rank == delimiter {
                return Err(BvocabError::DelimiterCollidesWithRank(delimiter));
            }
            prev_piece = Some(piece);
            prev_off = next_off;
        }

        let view = Self {
            id_str,
            delimiter_text,
            delimiter,
            pre_tokenizer,
            num_pieces,
            num_merges,
            dense_rank_limit,
            first_byte_bounds_bytes,
            sorted_offsets_bytes,
            sorted_ranks_bytes,
            piece_blob,
            decode_index_bytes,
            merge_rules_bytes,
        };

        // 3. Verify monotonic first_byte_bounds, bucket byte-prefix alignment, and full 256
        //    single-byte fallback coverage (`0x00..=0xFF`).
        let mut prev_bound = 0u32;
        for b in 0..=256 {
            let v = read_u32_le(first_byte_bounds_bytes, b * 4);
            if v < prev_bound || (v as usize) > num_pieces {
                return Err(BvocabError::MalformedSection("non-monotonic byte bounds"));
            }
            prev_bound = v;
        }
        for b in 0..256usize {
            let lo = read_u32_le(first_byte_bounds_bytes, b * 4) as usize;
            let hi = read_u32_le(first_byte_bounds_bytes, (b + 1) * 4) as usize;
            if lo < hi {
                let first_piece = view
                    .piece_at_sorted(lo)
                    .ok_or(BvocabError::MalformedSection("bucket start out of bounds"))?;
                let last_piece = view
                    .piece_at_sorted(hi - 1)
                    .ok_or(BvocabError::MalformedSection("bucket end out of bounds"))?;
                if first_piece[0] != b as u8 || last_piece[0] != b as u8 {
                    return Err(BvocabError::MalformedSection(
                        "first_byte_bounds bucket prefix mismatch",
                    ));
                }
            }
            if lo >= hi || view.piece_at_sorted(lo) != Some(&[b as u8]) {
                return Err(BvocabError::IncompleteByteCoverage(b as u8));
            }
        }

        // 4. Verify bijective decode-table integrity (dense or sparse) with zero heap allocations
        //    so `BvocabCodec::token_bytes` and `BvocabView::token_bytes` are identical and panic-free.
        if dense_rank_limit > 0 {
            for t in 0..dense_rank_limit {
                let idx = read_u32_le(decode_index_bytes, t * 4);
                if idx != u32::MAX {
                    let sorted_idx = idx as usize;
                    if sorted_idx >= num_pieces || view.rank_at_sorted(sorted_idx) != (t as u32) {
                        return Err(BvocabError::MalformedSection(
                            "dense decode entry out of bounds or rank mismatch",
                        ));
                    }
                }
            }
            for sorted_idx in 0..num_pieces {
                let r = view.rank_at_sorted(sorted_idx) as usize;
                if r >= dense_rank_limit
                    || read_u32_le(decode_index_bytes, r * 4) != (sorted_idx as u32)
                {
                    return Err(BvocabError::MalformedSection(
                        "dense decode table missing or duplicate rank mapping",
                    ));
                }
            }
        } else {
            let mut prev_rank: Option<u32> = None;
            for i in 0..num_pieces {
                let r = read_u32_le(decode_index_bytes, i * 8);
                let idx = read_u32_le(decode_index_bytes, i * 8 + 4) as usize;
                if let Some(pr) = prev_rank {
                    if r <= pr {
                        return Err(BvocabError::MalformedSection(
                            "sparse decode table not strictly sorted or has duplicate rank",
                        ));
                    }
                }
                if idx >= num_pieces || view.rank_at_sorted(idx) != r {
                    return Err(BvocabError::MalformedSection(
                        "sparse decode entry out of bounds or rank mismatch",
                    ));
                }
                prev_rank = Some(r);
            }
        }

        // 5. Verify merge-rule rank ordering and valid token references
        let mut prev_merged = None;
        for m in 0..num_merges {
            let rule = view
                .merge_rule(m)
                .ok_or(BvocabError::MalformedSection("merge rule out of bounds"))?;
            if let Some(pm) = prev_merged {
                if rule.merged < pm {
                    return Err(BvocabError::MalformedSection(
                        "merge rules not rank-ordered",
                    ));
                }
            }
            if view.token_bytes(rule.left).is_none()
                || view.token_bytes(rule.right).is_none()
                || view.token_bytes(rule.merged).is_none()
            {
                return Err(BvocabError::MalformedSection(
                    "merge rule references unknown token rank",
                ));
            }
            prev_merged = Some(rule.merged);
        }

        Ok(view)
    }

    /// Materialize an owned [`BvocabCodec`] (building the O(1) hash table) from this validated view.
    pub fn to_owned_codec(&self) -> Result<BvocabCodec, BvocabError> {
        let mut first_byte_bounds = [0u32; 257];
        for (b, slot) in first_byte_bounds.iter_mut().enumerate() {
            *slot = read_u32_le(self.first_byte_bounds_bytes, b * 4);
        }
        let mut sorted_offsets = Vec::with_capacity(self.num_pieces + 1);
        for i in 0..=self.num_pieces {
            sorted_offsets.push(read_u32_le(self.sorted_offsets_bytes, i * 4));
        }
        let mut sorted_ranks = Vec::with_capacity(self.num_pieces);
        for i in 0..self.num_pieces {
            sorted_ranks.push(read_u32_le(self.sorted_ranks_bytes, i * 4));
        }
        let piece_blob = self.piece_blob.to_vec();
        let rank_fingerprint =
            compute_rank_table_fingerprint(&sorted_offsets, &sorted_ranks, &piece_blob);
        let auto_id = BvocabCodec::default_id_for_fingerprint(
            self.num_pieces,
            self.delimiter,
            self.pre_tokenizer,
            rank_fingerprint,
        );
        let has_custom_id = self.id_str != auto_id;

        let (hash_slots, hash_mask) =
            BvocabCodec::build_hash_table(self.num_pieces, &sorted_offsets, &piece_blob);

        let (dense_rank_to_sorted, sparse_rank_to_sorted) = if self.dense_rank_limit > 0 {
            let mut dense = Vec::with_capacity(self.dense_rank_limit);
            for i in 0..self.dense_rank_limit {
                dense.push(read_u32_le(self.decode_index_bytes, i * 4));
            }
            (dense, Vec::new())
        } else {
            let mut sparse = Vec::with_capacity(self.num_pieces);
            for i in 0..self.num_pieces {
                let r = read_u32_le(self.decode_index_bytes, i * 8);
                let idx = read_u32_le(self.decode_index_bytes, i * 8 + 4);
                sparse.push((r, idx));
            }
            (Vec::new(), sparse)
        };

        let mut merge_rules = Vec::with_capacity(self.num_merges);
        for i in 0..self.num_merges {
            if let Some(r) = self.merge_rule(i) {
                merge_rules.push(r);
            }
        }

        Ok(BvocabCodec {
            id_str: self.id_str.to_string(),
            has_custom_id,
            rank_fingerprint,
            delimiter: self.delimiter,
            delimiter_text: self.delimiter_text.to_string(),
            pre_tokenizer: self.pre_tokenizer,
            first_byte_bounds,
            sorted_offsets,
            sorted_ranks,
            piece_blob,
            hash_slots,
            hash_mask,
            dense_rank_to_sorted,
            sparse_rank_to_sorted,
            merge_rules,
        })
    }

    /// Number of byte pieces in the viewed `.bvocab` table.
    pub fn num_pieces(&self) -> usize {
        self.num_pieces
    }

    /// Number of rank-ordered merge rules in the viewed `.bvocab` table.
    pub fn num_merges(&self) -> usize {
        self.num_merges
    }

    /// Pre-tokenization mode declared in `.bvocab` flags.
    pub fn pre_tokenizer_mode(&self) -> PreTokenizerMode {
        self.pre_tokenizer
    }

    /// Inspect the `idx`-th rank-ordered BPE merge rule without allocation.
    #[inline]
    pub fn merge_rule(&self, idx: usize) -> Option<MergeRule> {
        if idx >= self.num_merges {
            return None;
        }
        let base = idx * 12;
        Some(MergeRule {
            left: read_u32_le(self.merge_rules_bytes, base),
            right: read_u32_le(self.merge_rules_bytes, base + 4),
            merged: read_u32_le(self.merge_rules_bytes, base + 8),
        })
    }

    #[inline]
    fn piece_at_sorted(&self, sorted_idx: usize) -> Option<&'a [u8]> {
        if sorted_idx >= self.num_pieces {
            return None;
        }
        let s = read_u32_le(self.sorted_offsets_bytes, sorted_idx * 4) as usize;
        let e = read_u32_le(self.sorted_offsets_bytes, (sorted_idx + 1) * 4) as usize;
        self.piece_blob.get(s..e)
    }

    #[inline]
    fn rank_at_sorted(&self, sorted_idx: usize) -> TokenId {
        read_u32_le(self.sorted_ranks_bytes, sorted_idx * 4)
    }

    /// Zero-copy lookup of a byte piece using first-byte bucket bounds + binary search.
    #[inline]
    pub fn lookup_piece(&self, piece: &[u8]) -> Option<TokenId> {
        if piece.is_empty() {
            return None;
        }
        let b0 = piece[0] as usize;
        let mut lo = read_u32_le(self.first_byte_bounds_bytes, b0 * 4) as usize;
        let mut hi = read_u32_le(self.first_byte_bounds_bytes, (b0 + 1) * 4) as usize;
        if lo >= hi || hi > self.num_pieces {
            return None;
        }
        if piece.len() == 1 {
            let first = self.piece_at_sorted(lo)?;
            return if first.len() == 1 {
                Some(self.rank_at_sorted(lo))
            } else {
                None
            };
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cand = self.piece_at_sorted(mid)?;
            match cand.cmp(piece) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(self.rank_at_sorted(mid)),
            }
        }
        None
    }

    /// Zero-copy O(1) (or O(log V) sparse) lookup of raw bytes for an ordinary token ID.
    #[inline]
    pub fn token_bytes(&self, token: TokenId) -> Option<&'a [u8]> {
        let sorted_idx = if self.dense_rank_limit > 0 {
            let t = token as usize;
            if t >= self.dense_rank_limit {
                return None;
            }
            let idx = read_u32_le(self.decode_index_bytes, t * 4);
            if idx == u32::MAX {
                return None;
            }
            idx as usize
        } else {
            let mut lo = 0usize;
            let mut hi = self.num_pieces;
            let mut found = None;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let r = read_u32_le(self.decode_index_bytes, mid * 8);
                match r.cmp(&token) {
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                    Ordering::Equal => {
                        found = Some(read_u32_le(self.decode_index_bytes, mid * 8 + 4) as usize);
                        break;
                    }
                }
            }
            found?
        };
        self.piece_at_sorted(sorted_idx)
    }

    /// Encode UTF-8 text into BPE token IDs directly from the zero-copy `.bvocab` slice.
    pub fn encode_text(&self, text: &str) -> Vec<TokenId> {
        encode_with_lookup(text, self.pre_tokenizer, |piece| self.lookup_piece(piece))
    }

    /// Encode raw bytes directly with greedy lowest-rank BPE merges (no regex split).
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        let mut out = Vec::new();
        bpe_encode_piece(bytes, &mut out, |piece| self.lookup_piece(piece));
        out
    }

    /// Decode token IDs into raw bytes directly from the zero-copy `.bvocab` slice.
    pub fn decode_bytes(&self, tokens: &[TokenId]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            if t == self.delimiter {
                raw.extend_from_slice(self.delimiter_text.as_bytes());
            } else if let Some(b) = self.token_bytes(t) {
                raw.extend_from_slice(b);
            }
        }
        raw
    }

    /// Decode token IDs back into UTF-8 text (with lossy fallback on partial UTF-8 bytes).
    pub fn decode_tokens(&self, tokens: &[TokenId]) -> String {
        let raw = self.decode_bytes(tokens);
        match String::from_utf8(raw) {
            Ok(s) => s,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        }
    }
}

impl<'a> Tokenizer for BvocabView<'a> {
    fn id(&self) -> &str {
        self.id_str
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        BvocabView::encode_text(self, text)
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        self.decode_tokens(tokens)
    }

    fn delimiter(&self) -> TokenId {
        self.delimiter
    }
}

#[inline]
const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Pure-Rust standard Base64 decoder (`no_std + alloc`).
fn decode_base64_pure(input: &str) -> Option<Vec<u8>> {
    let mut vals = Vec::with_capacity(input.len());
    let mut pad = 0usize;
    for b in input.bytes() {
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            b'=' => {
                pad += 1;
                if pad > 2 {
                    return None;
                }
            }
            _ => {
                if pad > 0 {
                    return None;
                }
                let v = match b {
                    b'A'..=b'Z' => b - b'A',
                    b'a'..=b'z' => b - b'a' + 26,
                    b'0'..=b'9' => b - b'0' + 52,
                    b'+' => 62,
                    b'/' => 63,
                    _ => return None,
                };
                vals.push(v);
            }
        }
    }
    if vals.len() % 4 == 1 {
        return None;
    }
    if pad > 0 && (vals.len() + pad) % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(vals.len() * 3 / 4);
    let mut i = 0;
    while i + 1 < vals.len() {
        let a = vals[i];
        let b = vals[i + 1];
        out.push((a << 2) | (b >> 4));
        if i + 2 < vals.len() {
            let c = vals[i + 2];
            out.push((b << 4) | (c >> 2));
            if i + 3 < vals.len() {
                let d = vals[i + 3];
                out.push((c << 6) | d);
            }
        }
        i += 4;
    }
    Some(out)
}

// ============================================================================
// Exact Greedy Lowest-Rank Byte-Pair Merge (matching tiktoken CoreBPE)
// ============================================================================

fn encode_with_lookup<F>(text: &str, mode: PreTokenizerMode, lookup: F) -> Vec<TokenId>
where
    F: Fn(&[u8]) -> Option<TokenId>,
{
    try_encode_with_lookup(text, mode, lookup)
        .expect("complete 256-byte BvocabCodec guarantees every single byte is encodable")
}

fn try_encode_with_lookup<F>(
    text: &str,
    mode: PreTokenizerMode,
    lookup: F,
) -> Result<Vec<TokenId>, BvocabError>
where
    F: Fn(&[u8]) -> Option<TokenId>,
{
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(text.len() / 2 + 1);
    match mode {
        PreTokenizerMode::O200k => {
            let mut pos = 0usize;
            while pos < text.len() {
                let end = next_o200k_piece_end(text, pos);
                let piece = &text.as_bytes()[pos..end];
                if let Some(tok) = lookup(piece) {
                    out.push(tok);
                } else {
                    try_bpe_encode_piece(piece, &mut out, &lookup)?;
                }
                pos = end;
            }
        }
        PreTokenizerMode::Cl100k => {
            let mut pos = 0usize;
            while pos < text.len() {
                let end = next_cl100k_piece_end(text, pos);
                let piece = &text.as_bytes()[pos..end];
                if let Some(tok) = lookup(piece) {
                    out.push(tok);
                } else {
                    try_bpe_encode_piece(piece, &mut out, &lookup)?;
                }
                pos = end;
            }
        }
        PreTokenizerMode::RawBytes => {
            let bytes = text.as_bytes();
            if let Some(tok) = lookup(bytes) {
                out.push(tok);
            } else {
                try_bpe_encode_piece(bytes, &mut out, &lookup)?;
            }
        }
    }
    Ok(out)
}

fn bpe_encode_piece<F>(piece: &[u8], out: &mut Vec<TokenId>, lookup: F)
where
    F: Fn(&[u8]) -> Option<TokenId>,
{
    try_bpe_encode_piece(piece, out, lookup)
        .expect("complete 256-byte BvocabCodec guarantees every single byte is encodable");
}

/// Exact `tiktoken` `_byte_pair_merge` greedy lowest-rank left-biased pair merging.
/// Uses `NO_RANK = u64::MAX` so all 32-bit `TokenId`s (`0..=u32::MAX`) merge without sentinel
/// collision, and returns `Err(BvocabError::UnencodableByte(b))` if an unmerged byte is absent.
fn try_bpe_encode_piece<F>(
    piece: &[u8],
    out: &mut Vec<TokenId>,
    lookup: F,
) -> Result<(), BvocabError>
where
    F: Fn(&[u8]) -> Option<TokenId>,
{
    if piece.is_empty() {
        return Ok(());
    }
    if piece.len() == 1 {
        let id = lookup(piece).ok_or(BvocabError::UnencodableByte(piece[0]))?;
        out.push(id);
        return Ok(());
    }
    let lookup_u64 = |sub: &[u8]| -> u64 { lookup(sub).map_or(NO_RANK, |r| r as u64) };

    if piece.len() <= STACK_BPE_CAP {
        let mut parts = [(0u16, NO_RANK); STACK_BPE_CAP + 2];
        let mut len = piece.len() + 1;
        let mut min_rank = NO_RANK;
        let mut min_idx = usize::MAX;
        for i in 0..(piece.len() - 1) {
            let r = lookup_u64(&piece[i..i + 2]);
            if r < min_rank {
                min_rank = r;
                min_idx = i;
            }
            parts[i] = (i as u16, r);
        }
        parts[piece.len() - 1] = ((piece.len() - 1) as u16, NO_RANK);
        parts[piece.len()] = (piece.len() as u16, NO_RANK);

        while min_rank != NO_RANK {
            let i = min_idx;
            if i > 0 {
                parts[i - 1].1 = if i + 2 < len {
                    let s = parts[i - 1].0 as usize;
                    let e = parts[i + 2].0 as usize;
                    lookup_u64(&piece[s..e])
                } else {
                    NO_RANK
                };
            }
            parts[i].1 = if i + 3 < len {
                let s = parts[i].0 as usize;
                let e = parts[i + 3].0 as usize;
                lookup_u64(&piece[s..e])
            } else {
                NO_RANK
            };
            parts.copy_within((i + 2)..len, i + 1);
            len -= 1;

            min_rank = NO_RANK;
            min_idx = usize::MAX;
            for (j, &(_, r)) in parts[..(len - 1)].iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = j;
                }
            }
        }

        for w in parts[..len].windows(2) {
            let s = w[0].0 as usize;
            let e = w[1].0 as usize;
            let sub = &piece[s..e];
            let id = lookup(sub).ok_or(BvocabError::UnencodableByte(sub[0]))?;
            out.push(id);
        }
        return Ok(());
    }

    // Heap path for long pieces (> 128 bytes)
    let mut parts: Vec<(usize, u64)> = Vec::with_capacity(piece.len() + 1);
    let mut min_rank = NO_RANK;
    let mut min_idx = usize::MAX;
    for i in 0..(piece.len() - 1) {
        let r = lookup_u64(&piece[i..i + 2]);
        if r < min_rank {
            min_rank = r;
            min_idx = i;
        }
        parts.push((i, r));
    }
    parts.push((piece.len() - 1, NO_RANK));
    parts.push((piece.len(), NO_RANK));

    while min_rank != NO_RANK {
        let i = min_idx;
        if i > 0 {
            parts[i - 1].1 = if i + 2 < parts.len() {
                lookup_u64(&piece[parts[i - 1].0..parts[i + 2].0])
            } else {
                NO_RANK
            };
        }
        parts[i].1 = if i + 3 < parts.len() {
            lookup_u64(&piece[parts[i].0..parts[i + 3].0])
        } else {
            NO_RANK
        };
        parts.remove(i + 1);

        min_rank = NO_RANK;
        min_idx = usize::MAX;
        for (j, &(_, r)) in parts[..(parts.len() - 1)].iter().enumerate() {
            if r < min_rank {
                min_rank = r;
                min_idx = j;
            }
        }
    }

    for w in parts.windows(2) {
        let sub = &piece[w[0].0..w[1].0];
        let id = lookup(sub).ok_or(BvocabError::UnencodableByte(sub[0]))?;
        out.push(id);
    }
    Ok(())
}

/// Decompose a multi-byte vocabulary piece of rank `target_rank` into the canonical `(left, right)`
/// token pair formed right before `target_rank` by running BPE restricted to ranks `< target_rank`.
fn bpe_decompose_pair<F>(
    piece: &[u8],
    target_rank: TokenId,
    lookup: F,
) -> Option<(TokenId, TokenId)>
where
    F: Fn(&[u8]) -> Option<TokenId>,
{
    let lookup_below = |sub: &[u8]| -> u64 {
        match lookup(sub) {
            Some(r) if r < target_rank => r as u64,
            _ => NO_RANK,
        }
    };
    if piece.len() == 2 {
        let l = lookup_below(&piece[0..1]);
        let r = lookup_below(&piece[1..2]);
        return if l != NO_RANK && r != NO_RANK {
            Some((l as TokenId, r as TokenId))
        } else {
            None
        };
    }
    if piece.len() <= STACK_BPE_CAP {
        let mut parts = [(0u16, NO_RANK); STACK_BPE_CAP + 2];
        let mut len = piece.len() + 1;
        let mut min_rank = NO_RANK;
        let mut min_idx = usize::MAX;
        for i in 0..(piece.len() - 1) {
            let r = lookup_below(&piece[i..i + 2]);
            if r < min_rank {
                min_rank = r;
                min_idx = i;
            }
            parts[i] = (i as u16, r);
        }
        parts[piece.len() - 1] = ((piece.len() - 1) as u16, NO_RANK);
        parts[piece.len()] = (piece.len() as u16, NO_RANK);

        while min_rank != NO_RANK {
            let i = min_idx;
            if i > 0 {
                parts[i - 1].1 = if i + 2 < len {
                    lookup_below(&piece[(parts[i - 1].0 as usize)..(parts[i + 2].0 as usize)])
                } else {
                    NO_RANK
                };
            }
            parts[i].1 = if i + 3 < len {
                lookup_below(&piece[(parts[i].0 as usize)..(parts[i + 3].0 as usize)])
            } else {
                NO_RANK
            };
            parts.copy_within((i + 2)..len, i + 1);
            len -= 1;

            min_rank = NO_RANK;
            min_idx = usize::MAX;
            for (j, &(_, r)) in parts[..(len - 1)].iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = j;
                }
            }
        }

        if len == 3 {
            let p1 = parts[1].0 as usize;
            let l = lookup_below(&piece[0..p1]);
            let r = lookup_below(&piece[p1..piece.len()]);
            if l != NO_RANK && r != NO_RANK {
                return Some((l as TokenId, r as TokenId));
            }
        }
        return None;
    }

    let mut out = Vec::new();
    if try_bpe_encode_piece(piece, &mut out, |sub| match lookup(sub) {
        Some(r) if r < target_rank => Some(r),
        _ => None,
    })
    .is_ok()
        && out.len() == 2
    {
        Some((out[0], out[1]))
    } else {
        None
    }
}

// ============================================================================
// Pure-Rust `o200k_base` & `cl100k_base` Unicode Pre-Tokenizer
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum UCat {
    Other = 0,
    CrLf = 1,
    Space = 2,
    Number = 3,
    UpperLt = 4,
    Lower = 5,
    OtherLetter = 6,
    Mark = 7,
}

impl UCat {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v & 7 {
            1 => Self::CrLf,
            2 => Self::Space,
            3 => Self::Number,
            4 => Self::UpperLt,
            5 => Self::Lower,
            6 => Self::OtherLetter,
            7 => Self::Mark,
            _ => Self::Other,
        }
    }

    /// `[^\r\n\p{L}\p{N}]`
    #[inline]
    fn is_non_crlf_ln(self) -> bool {
        matches!(self, Self::Other | Self::Space | Self::Mark)
    }

    /// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`
    #[inline]
    fn is_o200k_upper_class(self) -> bool {
        matches!(self, Self::UpperLt | Self::OtherLetter | Self::Mark)
    }

    /// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`
    #[inline]
    fn is_o200k_lower_class(self) -> bool {
        matches!(self, Self::Lower | Self::OtherLetter | Self::Mark)
    }

    /// `\p{L}`
    #[inline]
    fn is_letter(self) -> bool {
        matches!(self, Self::UpperLt | Self::Lower | Self::OtherLetter)
    }

    /// `[^\s\p{L}\p{N}]`
    #[inline]
    fn is_non_sln(self) -> bool {
        matches!(self, Self::Other | Self::Mark)
    }

    /// `\s`
    #[inline]
    fn is_ws(self) -> bool {
        matches!(self, Self::CrLf | Self::Space)
    }
}

const ASCII_CAT: [u8; 128] = {
    let mut table = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        table[i] = match i as u8 {
            b'\r' | b'\n' => 1,
            b'\t' | 0x0b | 0x0c | b' ' => 2,
            b'0'..=b'9' => 3,
            b'A'..=b'Z' => 4,
            b'a'..=b'z' => 5,
            _ => 0,
        };
        i += 1;
    }
    table
};

/// Packed `(start << 24) | (end << 3) | cat` delta overrides aligning `core::char` properties
/// 100% bit-for-bit with Unicode General Categories (`Lu|Lt`, `Ll`, `Lm|Lo`, `M`, `N`, `White_Space`).
const UNICODE_CAT_OVERRIDES: [u64; 417] = [
    0x0000aa000556, 0x0000ba0005d6, 0x0001c5000e2c, 0x0001c8000e44, 0x0001cb000e5c, 0x0001f2000f94,
    0x0002950014ad, 0x0002b00015c6, 0x0002c000160e, 0x0002e0001726, 0x000300001b7f, 0x00037a001bd6,
    0x00048300244f, 0x000558002ac0, 0x00058b002c60, 0x000591002def, 0x0005bf002dff, 0x0005c1002e17,
    0x0005c4002e2f, 0x0005c7002e3f, 0x0005c8002e48, 0x0006100030d7, 0x00064b0032ff, 0x000670003387,
    0x0006d60036e7, 0x0006df003727, 0x0006e7003747, 0x0006ea00376f, 0x00071100388f, 0x000730003a57,
    0x0007a6003d87, 0x0007eb003f9f, 0x0007fd003fef, 0x0008160040cf, 0x00081b00411f, 0x00082500413f,
    0x00082900416f, 0x0008590042df, 0x00088f004478, 0x0008970044ff, 0x0008ca00470f, 0x0008e300481f,
    0x00093a0049e7, 0x00093e004a7f, 0x000951004abf, 0x000962004b1f, 0x000981004c1f, 0x0009bc004de7,
    0x0009be004e27, 0x0009c7004e47, 0x0009cb004e6f, 0x0009d7004ebf, 0x0009e2004f1f, 0x0009fe004ff7,
    0x000a0100501f, 0x000a3c0051e7, 0x000a3e005217, 0x000a47005247, 0x000a4b00526f, 0x000a5100528f,
    0x000a7000538f, 0x000a750053af, 0x000a8100541f, 0x000abc0055e7, 0x000abe00562f, 0x000ac700564f,
    0x000acb00566f, 0x000ae200571f, 0x000afa0057ff, 0x000b0100581f, 0x000b3c0059e7, 0x000b3e005a27,
    0x000b47005a47, 0x000b4b005a6f, 0x000b55005abf, 0x000b62005b1f, 0x000b82005c17, 0x000bbe005e17,
    0x000bc6005e47, 0x000bca005e6f, 0x000bd7005ebf, 0x000c00006027, 0x000c3c0061e7, 0x000c3e006227,
    0x000c46006247, 0x000c4a00626f, 0x000c550062b7, 0x000c5c0062e0, 0x000c6200631f, 0x000c8100641f,
    0x000cbc0065e7, 0x000cbe006627, 0x000cc6006647, 0x000cca00666f, 0x000cd50066b7, 0x000cdc0066e0,
    0x000ce200671f, 0x000cf300679f, 0x000d0000681f, 0x000d3b0069e7, 0x000d3e006a27, 0x000d46006a47,
    0x000d4a006a6f, 0x000d57006abf, 0x000d62006b1f, 0x000d81006c1f, 0x000dca006e57, 0x000dcf006ea7,
    0x000dd6006eb7, 0x000dd8006eff, 0x000df2006f9f, 0x000e3100718f, 0x000e340071d7, 0x000e47007277,
    0x000eb100758f, 0x000eb40075e7, 0x000ec8007677, 0x000f180078cf, 0x000f350079af, 0x000f370079bf,
    0x000f390079cf, 0x000f3e0079ff, 0x000f71007c27, 0x000f86007c3f, 0x000f8d007cbf, 0x000f99007de7,
    0x000fc6007e37, 0x00102b0081f7, 0x0010560082cf, 0x00105e008307, 0x001062008327, 0x00106700836f,
    0x0010710083a7, 0x00108200846f, 0x00108f00847f, 0x00109a0084ef, 0x0010fc0087e6, 0x00135d009aff,
    0x00171200b8af, 0x00173200b9a7, 0x00175200ba9f, 0x00177200bb9f, 0x0017b400be9f, 0x0017dd00beef,
    0x00180b00c06f, 0x00180f00c07f, 0x00188500c437, 0x0018a900c54f, 0x00192000c95f, 0x00193000c9df,
    0x001a1700d0df, 0x001a5500d2f7, 0x001a6000d3e7, 0x001a7f00d3ff, 0x001ab000d677, 0x001b0000d827,
    0x001b3400da27, 0x001b6b00db9f, 0x001b8000dc17, 0x001ba100dd6f, 0x001be600df9f, 0x001c2400e1bf,
    0x001cd000e697, 0x001cd400e747, 0x001ced00e76f, 0x001cf400e7a7, 0x001cf700e7cf, 0x001d2c00eb56,
    0x001d7800ebc6, 0x001d9b00edfe, 0x001dc000efff, 0x001f8800fc7c, 0x001f9800fcfc, 0x001fa800fd7c,
    0x001fbc00fde4, 0x001fcc00fe64, 0x001ffc00ffe4, 0x00207101038e, 0x00207f0103fe, 0x00208f010478,
    0x0020900104e6, 0x00209d0104f8, 0x0020d0010787, 0x0024b6012748, 0x002c7c0163ee, 0x002cef01678f,
    0x002d7f016bff, 0x002de0016fff, 0x00302a01817f, 0x0030990184d7, 0x00a66f053397, 0x00a6740533ef,
    0x00a69c0534ee, 0x00a69e0534ff, 0x00a6f005378f, 0x00a770053b86, 0x00a7ce053e78, 0x00a7d2053e90,
    0x00a7d4053ea0, 0x00a7dd053ee8, 0x00a7e2053f10, 0x00a7f1053f88, 0x00a7f2053fa6, 0x00a7f8053fce,
    0x00a802054017, 0x00a806054037, 0x00a80b05405f, 0x00a82305413f, 0x00a82c054167, 0x00a88005440f,
    0x00a8b405462f, 0x00a8e005478f, 0x00a8ff0547ff, 0x00a92605496f, 0x00a947054a9f, 0x00a980054c1f,
    0x00a9b3054e07, 0x00a9e5054f2f, 0x00aa290551b7, 0x00aa4305521f, 0x00aa4c05526f, 0x00aa7b0553ef,
    0x00aab0055587, 0x00aab20555a7, 0x00aab70555c7, 0x00aabe0555ff, 0x00aac105560f, 0x00aaeb05577f,
    0x00aaf50557b7, 0x00ab5c055afe, 0x00ab69055b4e, 0x00ab6c055b68, 0x00abe3055f57, 0x00abec055f6f,
    0x00fb1e07d8f7, 0x00fe0007f07f, 0x00fe2007f17f, 0x0101fd080fef, 0x0102e0081707, 0x010376081bd7,
    0x010780083c06, 0x010783083c2e, 0x010787083d86, 0x0107b2083dd6, 0x0107bb083df8, 0x010940084ac8,
    0x010a0108501f, 0x010a05085037, 0x010a0c08507f, 0x010a380851d7, 0x010a3f0851ff, 0x010ae5085737,
    0x010d2408693f, 0x010d69086b6f, 0x010eab087567, 0x010ec5087638, 0x010ecb087668, 0x010ed9087770,
    0x010ef3087798, 0x010ef50877a8, 0x010ef70877c0, 0x010efa0877d8, 0x010efc0877ff, 0x010f46087a87,
    0x010f82087c2f, 0x011000088017, 0x011038088237, 0x011070088387, 0x0110730883a7, 0x01107f088417,
    0x0110b00885d7, 0x0110c2088617, 0x011100088817, 0x0111270889a7, 0x011145088a37, 0x011173088b9f,
    0x011180088c17, 0x0111b3088e07, 0x0111c9088e67, 0x0111ce088e7f, 0x01122c0891bf, 0x01123e0891f7,
    0x01124108920f, 0x0112df089757, 0x01130008981f, 0x01133b0899e7, 0x01133e089a27, 0x011347089a47,
    0x01134b089a6f, 0x011357089abf, 0x011362089b1f, 0x011366089b67, 0x011370089ba7, 0x0113b8089e07,
    0x0113c2089e17, 0x0113c5089e2f, 0x0113c7089e57, 0x0113cc089e87, 0x0113d2089e97, 0x0113e1089f17,
    0x01143508a237, 0x01145e08a2f7, 0x0114b008a61f, 0x0115af08adaf, 0x0115b808ae07, 0x0115dc08aeef,
    0x01163008b207, 0x0116ab08b5bf, 0x01171d08b95f, 0x01182c08c1d7, 0x01193008c9af, 0x01193708c9c7,
    0x01193b08c9f7, 0x01194008ca07, 0x01194208ca1f, 0x0119d108cebf, 0x0119da08cf07, 0x0119e408cf27,
    0x011a0108d057, 0x011a3308d1cf, 0x011a3b08d1f7, 0x011a4708d23f, 0x011a5108d2df, 0x011a8a08d4cf,
    0x011b0a08d850, 0x011b6008db38, 0x011c2f08e1b7, 0x011c3808e1ff, 0x011c9208e53f, 0x011ca908e5b7,
    0x011d3108e9b7, 0x011d3a08e9d7, 0x011d3c08e9ef, 0x011d3f08ea2f, 0x011d4708ea3f, 0x011d8a08ec77,
    0x011d9008ec8f, 0x011d9308ecbf, 0x011db008eed8, 0x011de008ef48, 0x011df008ef88, 0x011ef308f7b7,
    0x011f0008f80f, 0x011f0308f81f, 0x011f3408f9d7, 0x011f3e08fa17, 0x011f5a08fad7, 0x01246f092378,
    0x0124750923f8, 0x012550093430, 0x01344009a207, 0x01344709a2af, 0x01611e0b097f, 0x016af00b57a7,
    0x016b300b59b7, 0x016ea00b75c0, 0x016ebb0b7698, 0x016f4f0b7a7f, 0x016f510b7c3f, 0x016f8f0b7c97,
    0x016fe40b7f27, 0x016ff00b7f8f, 0x016ff20b7fb0, 0x0187f80c3ff8, 0x018cd60c66d0, 0x018d090c6900,
    0x018d800c6f90, 0x018e000c8c88, 0x0191a00c8e90, 0x01b1230d8940, 0x01b1680d8b40, 0x01bc9d0de4f7,
    0x01cf000e796f, 0x01cf300e7a37, 0x01d1650e8b4f, 0x01d16d0e8b97, 0x01d17b0e8c17, 0x01d1850e8c5f,
    0x01d1aa0e8d6f, 0x01d2420e9227, 0x01d6a60eb530, 0x01da000ed1b7, 0x01da3b0ed367, 0x01da750ed3af,
    0x01da840ed427, 0x01da9b0ed4ff, 0x01daa10ed57f, 0x01df1f0ef920, 0x01df2b0efc08, 0x01df900efcb0,
    0x01dfcd0efff8, 0x01e0000f0037, 0x01e0080f00c7, 0x01e01b0f010f, 0x01e0230f0127, 0x01e0260f0157,
    0x01e0300f036e, 0x01e08f0f047f, 0x01e1300f09b7, 0x01e2ae0f1577, 0x01e2ec0f177f, 0x01e4ec0f277f,
    0x01e5ee0f2f7f, 0x01e6c00f36f0, 0x01e6e00f37a8, 0x01e6fe0f37f8, 0x01e8d00f46b7, 0x01e9440f4a57,
    0x01f1300f8a48, 0x01f1500f8b48, 0x01f1700f8c48, 0x02b73a15b9f8, 0x02b81e15c0f0, 0x02cea2167568,
    0x0323b019a3c8, 0x03d0001fe1f8, 0x0e0100700f7f,
];

#[inline]
fn classify_char(c: char) -> UCat {
    let cp = c as u32;
    if cp < 128 {
        return UCat::from_u8(ASCII_CAT[cp as usize]);
    }
    let mut lo = 0usize;
    let mut hi = UNICODE_CAT_OVERRIDES.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = UNICODE_CAT_OVERRIDES[mid];
        let start = (entry >> 24) as u32;
        let end = ((entry >> 3) & 0x1f_ffff) as u32;
        if cp < start {
            hi = mid;
        } else if cp > end {
            lo = mid + 1;
        } else {
            return UCat::from_u8(entry as u8);
        }
    }
    if c.is_whitespace() {
        UCat::Space
    } else if c.is_numeric() {
        UCat::Number
    } else if c.is_alphabetic() {
        if c.is_uppercase() {
            UCat::UpperLt
        } else if c.is_lowercase() {
            UCat::Lower
        } else {
            UCat::OtherLetter
        }
    } else {
        UCat::Other
    }
}

#[inline]
fn char_and_cat_at(text: &str, pos: usize) -> Option<(char, usize, UCat)> {
    if pos >= text.len() {
        return None;
    }
    let b0 = text.as_bytes()[pos];
    if b0 < 0x80 {
        return Some((b0 as char, 1, UCat::from_u8(ASCII_CAT[b0 as usize])));
    }
    let c = text[pos..].chars().next()?;
    Some((c, c.len_utf8(), classify_char(c)))
}

/// Optional case-insensitive English contraction `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at `pos`.
#[inline]
fn match_contraction_len(bytes: &[u8], pos: usize) -> usize {
    let rem = &bytes[pos..];
    if rem.len() < 2 || rem[0] != b'\'' {
        return 0;
    }
    if rem.len() >= 3 {
        match (rem[1] | 0x20, rem[2] | 0x20) {
            (b'r', b'e') | (b'v', b'e') | (b'l', b'l') => return 3,
            _ => {}
        }
    }
    match rem[1] | 0x20 {
        b's' | b't' | b'm' | b'd' => 2,
        _ => 0,
    }
}

/// Match `A* B+` (`[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`) starting at `start`
/// with exact Perl leftmost-greedy backtracking semantics.
fn match_o200k_a_star_b_plus(text: &str, start: usize) -> Option<usize> {
    let mut cur = start;
    let mut last_b_in_a: Option<usize> = None;
    while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
        if cat.is_o200k_upper_class() {
            cur += clen;
            if cat.is_o200k_lower_class() {
                last_b_in_a = Some(cur);
            }
        } else {
            break;
        }
    }
    if let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
        if cat == UCat::Lower {
            cur += clen;
            while let Some((_, clen2, cat2)) = char_and_cat_at(text, cur) {
                if cat2.is_o200k_lower_class() {
                    cur += clen2;
                } else {
                    break;
                }
            }
            return Some(cur);
        }
    }
    last_b_in_a
}

/// Match `A+ B*` (`[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`) starting at `start`.
fn match_o200k_a_plus_b_star(text: &str, start: usize) -> Option<usize> {
    let (_, clen0, cat0) = char_and_cat_at(text, start)?;
    if !cat0.is_o200k_upper_class() {
        return None;
    }
    let mut cur = start + clen0;
    while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
        if cat.is_o200k_upper_class() {
            cur += clen;
        } else {
            break;
        }
    }
    while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
        if cat.is_o200k_lower_class() {
            cur += clen;
        } else {
            break;
        }
    }
    Some(cur)
}

/// Advance one exact `o200k_base` regex match from `pos` (`pos < text.len()`).
fn next_o200k_piece_end(text: &str, pos: usize) -> usize {
    let bytes = text.as_bytes();
    let (_, clen0, cat0) = char_and_cat_at(text, pos).expect("pos < text.len()");

    // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if cat0.is_non_crlf_ln() {
        if let Some(end) = match_o200k_a_star_b_plus(text, pos + clen0) {
            return end + match_contraction_len(bytes, end);
        }
    }
    if let Some(end) = match_o200k_a_star_b_plus(text, pos) {
        return end + match_contraction_len(bytes, end);
    }

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if cat0.is_non_crlf_ln() {
        if let Some(end) = match_o200k_a_plus_b_star(text, pos + clen0) {
            return end + match_contraction_len(bytes, end);
        }
    }
    if let Some(end) = match_o200k_a_plus_b_star(text, pos) {
        return end + match_contraction_len(bytes, end);
    }

    // Branch 3: \p{N}{1,3}
    if cat0 == UCat::Number {
        let mut cur = pos + clen0;
        let mut count = 1usize;
        while count < 3 {
            if let Some((_, clen, UCat::Number)) = char_and_cat_at(text, cur) {
                cur += clen;
                count += 1;
            } else {
                break;
            }
        }
        return cur;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let b4_start = if bytes[pos] == b' ' {
        match char_and_cat_at(text, pos + 1) {
            Some((_, _, cat)) if cat.is_non_sln() => Some(pos + 1),
            _ => None,
        }
    } else if cat0.is_non_sln() {
        Some(pos)
    } else {
        None
    };
    if let Some(s) = b4_start {
        let mut cur = s;
        while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
            if cat.is_non_sln() {
                cur += clen;
            } else {
                break;
            }
        }
        while cur < bytes.len() && matches!(bytes[cur], b'\r' | b'\n' | b'/') {
            cur += 1;
        }
        return cur;
    }

    // Branches 5, 6, 7: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
    if cat0.is_ws() {
        let mut cur = pos;
        let mut prev_end = pos;
        let mut ws_count = 0usize;
        let mut last_crlf_end: Option<usize> = None;
        while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
            if cat.is_ws() {
                prev_end = cur;
                cur += clen;
                ws_count += 1;
                if cat == UCat::CrLf {
                    last_crlf_end = Some(cur);
                }
            } else {
                break;
            }
        }
        if let Some(crlf_end) = last_crlf_end {
            return crlf_end;
        }
        if cur == text.len() {
            return cur;
        }
        if ws_count >= 2 {
            return prev_end;
        }
        return cur;
    }

    pos + clen0
}

/// Advance one `cl100k_base` regex match from `pos` (`pos < text.len()`):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn next_cl100k_piece_end(text: &str, pos: usize) -> usize {
    let bytes = text.as_bytes();
    // Branch 1: contraction
    let c_len = match_contraction_len(bytes, pos);
    if c_len > 0 {
        return pos + c_len;
    }

    let (_, clen0, cat0) = char_and_cat_at(text, pos).expect("pos < text.len()");

    // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
    let letter_start = if cat0.is_non_crlf_ln() {
        match char_and_cat_at(text, pos + clen0) {
            Some((_, _, cat1)) if cat1.is_letter() => Some(pos + clen0),
            _ => None,
        }
    } else if cat0.is_letter() {
        Some(pos)
    } else {
        None
    };
    if let Some(s) = letter_start {
        let mut cur = s;
        while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
            if cat.is_letter() {
                cur += clen;
            } else {
                break;
            }
        }
        return cur;
    }

    // Branch 3: \p{N}{1,3}
    if cat0 == UCat::Number {
        let mut cur = pos + clen0;
        let mut count = 1usize;
        while count < 3 {
            if let Some((_, clen, UCat::Number)) = char_and_cat_at(text, cur) {
                cur += clen;
                count += 1;
            } else {
                break;
            }
        }
        return cur;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    let b4_start = if bytes[pos] == b' ' {
        match char_and_cat_at(text, pos + 1) {
            Some((_, _, cat)) if cat.is_non_sln() => Some(pos + 1),
            _ => None,
        }
    } else if cat0.is_non_sln() {
        Some(pos)
    } else {
        None
    };
    if let Some(s) = b4_start {
        let mut cur = s;
        while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
            if cat.is_non_sln() {
                cur += clen;
            } else {
                break;
            }
        }
        while cur < bytes.len() && matches!(bytes[cur], b'\r' | b'\n') {
            cur += 1;
        }
        return cur;
    }

    // Branches 5, 6, 7: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
    if cat0.is_ws() {
        let mut cur = pos;
        let mut prev_end = pos;
        let mut ws_count = 0usize;
        let mut last_crlf_end: Option<usize> = None;
        while let Some((_, clen, cat)) = char_and_cat_at(text, cur) {
            if cat.is_ws() {
                prev_end = cur;
                cur += clen;
                ws_count += 1;
                if cat == UCat::CrLf {
                    last_crlf_end = Some(cur);
                }
            } else {
                break;
            }
        }
        if let Some(crlf_end) = last_crlf_end {
            return crlf_end;
        }
        if cur == text.len() {
            return cur;
        }
        if ws_count >= 2 {
            return prev_end;
        }
        return cur;
    }

    pos + clen0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini_entries() -> Vec<(Vec<u8>, u32)> {
        let mut entries: Vec<(Vec<u8>, u32)> =
            (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
        entries.push((b"ab".to_vec(), 256));
        entries.push((b"bc".to_vec(), 257));
        entries.push((b"abc".to_vec(), 258));
        entries.push((b" d".to_vec(), 259));
        entries.push((b" de".to_vec(), 260));
        entries
    }

    #[test]
    fn bvocab_binary_roundtrip_and_checksum_verification() {
        let entries = mini_entries();
        let codec = BvocabCodec::try_from_rank_entries(&entries, 999).unwrap();
        let bin = codec.to_bvocab_bytes();
        assert_eq!(&bin[0..8], &BVOCAB_MAGIC);

        let view = BvocabView::from_bytes(&bin).unwrap();
        assert_eq!(view.num_pieces(), entries.len());
        assert_eq!(view.num_merges(), 5);
        assert_eq!(
            view.merge_rule(0),
            Some(MergeRule {
                left: b'a' as u32,
                right: b'b' as u32,
                merged: 256
            })
        );
        assert_eq!(
            view.merge_rule(2),
            Some(MergeRule {
                left: 256,
                right: b'c' as u32,
                merged: 258
            })
        );

        let text = "abc de abbc";
        assert_eq!(codec.encode_text(text), view.encode_text(text));
        assert_eq!(view.decode_tokens(&codec.encode_text(text)), text);

        // Single-bit flip in header and payload must be rejected
        let mut bad_hdr = bin.clone();
        bad_hdr[17] ^= 0x01;
        assert!(matches!(
            BvocabView::from_bytes(&bad_hdr),
            Err(BvocabError::HeaderChecksumMismatch { .. })
        ));

        let mut bad_pay = bin;
        let last = bad_pay.len() - 1;
        bad_pay[last] ^= 0x80;
        assert!(matches!(
            BvocabView::from_bytes(&bad_pay),
            Err(BvocabError::PayloadChecksumMismatch { .. })
        ));
    }

    #[test]
    fn bvocab_rejects_partial_byte_coverage_and_supports_fallible_partial_codec() {
        let ascii_only: Vec<(Vec<u8>, u32)> =
            (0u32..=127u32).map(|b| (vec![b as u8], b)).collect();
        assert_eq!(
            BvocabCodec::try_from_rank_entries(&ascii_only, 999).unwrap_err(),
            BvocabError::IncompleteByteCoverage(0x80)
        );

        let partial = BvocabCodec::try_from_partial_rank_entries(&ascii_only, 999).unwrap();
        assert_eq!(partial.try_encode_text("caf").unwrap(), vec![b'c' as u32, b'a' as u32, b'f' as u32]);
        assert_eq!(
            partial.try_encode_text("café").unwrap_err(),
            BvocabError::UnencodableByte(0xC3)
        );
    }

    #[test]
    fn bvocab_u32_max_rank_merges_without_sentinel_collision() {
        let mut entries: Vec<(Vec<u8>, u32)> =
            (0u32..=255u32).map(|b| (vec![b as u8], b + 1)).collect();
        entries.push((b"ab".to_vec(), u32::MAX));
        let codec = BvocabCodec::try_from_rank_entries(&entries, 0)
            .unwrap()
            .with_pre_tokenizer(PreTokenizerMode::RawBytes);
        assert_eq!(codec.encode_text("ab"), vec![u32::MAX]);
        assert_eq!(codec.encode_text("abc"), vec![u32::MAX, (b'c' as u32) + 1]);
        assert_eq!(codec.decode_tokens(&[u32::MAX, (b'c' as u32) + 1]), "abc");
    }
}
