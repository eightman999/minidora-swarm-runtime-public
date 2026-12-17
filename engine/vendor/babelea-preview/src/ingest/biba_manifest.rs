//! BMAN v3 Biba integrity trust-lattice shard manifest, legacy `BMAN v1`/`v2` transparent
//! backward-compatible decoder, non-overwrite conflict fork resolution (`DISPUTED_BY`), and
//! $O(1)$ bitmask shard filtering for Shared-Theta Multi-Shard Block-Max WAND.

use crate::bpack::{
    search_multi_shard_block_max_wand, write_atomic_bytes, Bpack, MultiShardHit,
    MultiShardSearchStats, Tombstone,
};
use crate::entities::extract_entities_with_spans;
use crate::fact::{fnv1a, Entity, FactId, TokenId};
use crate::overlay::{is_safe_manifest_filename, Bmanifest, BmanifestEntry, BmemManifestEntry};
use crate::resolve::find_dates;
use crate::tokenizer::NaiveTokenizer;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;

/// Legacy `BMAN v1` header magic (`8` bytes).
pub const BMAN_V1_MAGIC: [u8; 8] = *b"BMAN\x00\x01\x00\x00";
/// Legacy `BMAN v2` header magic (`8` bytes).
pub const BMAN_V2_MAGIC: [u8; 8] = *b"BMAN\x00\x02\x00\x00";
/// `BMAN v3` Biba trust-lattice header magic (`8` bytes).
pub const BMAN_V3_MAGIC: [u8; 8] = *b"BMAN\x00\x03\x00\x00";

/// Maximum permitted shard records per `.bmanifest` file.
pub const MAX_MANIFEST_SHARDS: usize = 4096;

/// Bitmask bit for [`TrustTier::ColdArchive`] (`1 << 0`).
pub const TRUST_MASK_COLD_ARCHIVE: u8 = 1 << 0;
/// Bitmask bit for [`TrustTier::L0Staging`] (`1 << 1`).
pub const TRUST_MASK_L0_STAGING: u8 = 1 << 1;
/// Bitmask bit for [`TrustTier::L1Corroborated`] (`1 << 2`).
pub const TRUST_MASK_L1_CORROBORATED: u8 = 1 << 2;
/// Bitmask bit for [`TrustTier::L2Verified`] (`1 << 3`).
pub const TRUST_MASK_L2_VERIFIED: u8 = 1 << 3;
/// Bitmask bit for [`TrustTier::L3Axiom`] (`1 << 4`).
pub const TRUST_MASK_L3_AXIOM: u8 = 1 << 4;

/// Default verified retrieval mask (`L1Corroborated | L2Verified | L3Axiom`), excluding unverified
/// staging (`L0Staging`) and `ColdArchive`.
pub const TRUST_MASK_VERIFIED_DEFAULT: u8 =
    TRUST_MASK_L1_CORROBORATED | TRUST_MASK_L2_VERIFIED | TRUST_MASK_L3_AXIOM;

/// Active retrieval mask (`L0Staging..=L3Axiom`), excluding only `ColdArchive`.
pub const TRUST_MASK_ACTIVE_ALL: u8 = TRUST_MASK_L0_STAGING
    | TRUST_MASK_L1_CORROBORATED
    | TRUST_MASK_L2_VERIFIED
    | TRUST_MASK_L3_AXIOM;

/// Full 5-tier diagnostic mask (`ColdArchive..=L3Axiom`).
pub const TRUST_MASK_ALL: u8 = TRUST_MASK_COLD_ARCHIVE | TRUST_MASK_ACTIVE_ALL;

/// Strict 5-level Biba integrity lattice for `.bpack` LSM shards.
///
/// Ordered strictly from lowest integrity (`ColdArchive = 0`) to highest (`L3Axiom = 4`).
/// Legacy `BMAN v1` and `BMAN v2` shard entries default to [`TrustTier::L2Verified`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustTier {
    /// Evicted low-novelty / background archival shard (`0`).
    ColdArchive = 0,
    /// Uncorroborated single-source external staging shard (`1`).
    L0Staging = 1,
    /// Multi-domain independently corroborated external shard (`2`).
    L1Corroborated = 2,
    /// Curated / primary verified shard (`3`; default for legacy `BMAN v1`/`v2`).
    #[default]
    L2Verified = 3,
    /// Immutable constitutional / axiomatic ground-truth shard (`4`).
    L3Axiom = 4,
}

impl TrustTier {
    /// Numeric `u8` discriminant (`0..=4`).
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a wire `u8` into [`TrustTier`], returning `None` for unknown discriminants (`> 4`).
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::ColdArchive),
            1 => Some(Self::L0Staging),
            2 => Some(Self::L1Corroborated),
            3 => Some(Self::L2Verified),
            4 => Some(Self::L3Axiom),
            _ => None,
        }
    }

    /// Single-bit selection mask (`1u8 << (self as u8)`) for $O(1)$ `allowed_trust_mask` filtering.
    #[inline]
    pub const fn bit_mask(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Compute a 2-bit 64-bit Bloom signature for a 32-bit registrable domain hash.
#[inline]
pub const fn domain_bloom64_mask(domain_hash32: u32) -> u64 {
    let mut x = (domain_hash32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let b1 = (x & 63) as u32;
    let b2 = ((x >> 13) & 63) as u32;
    (1u64 << b1) | (1u64 << b2)
}

/// Test whether `origin_domain_bloom` may contain `domain_hash32` in $O(1)$.
#[inline]
pub const fn domain_bloom64_might_contain(origin_domain_bloom: u64, domain_hash32: u32) -> bool {
    let mask = domain_bloom64_mask(domain_hash32);
    (origin_domain_bloom & mask) == mask
}

/// $O(1)$ shard filter checking whether `tier` is enabled in `allowed_trust_mask`.
#[inline]
pub const fn shard_matches_trust_mask(tier: TrustTier, allowed_trust_mask: u8) -> bool {
    (allowed_trust_mask & tier.bit_mask()) != 0
}

/// One `.bpack` shard record inside a `BMAN v3` manifest with Biba trust metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BmanifestV3Entry {
    pub shard_id: u64,
    pub level: u8,
    pub trust_tier: TrustTier,
    pub origin_domain_bloom: u64,
    pub bpack_rel: String,
    pub btomb_rel: String,
}

impl BmanifestV3Entry {
    /// Returns `true` iff this shard's [`TrustTier`] is permitted by `allowed_trust_mask`.
    #[inline]
    pub const fn matches_trust_mask(&self, allowed_trust_mask: u8) -> bool {
        shard_matches_trust_mask(self.trust_tier, allowed_trust_mask)
    }

    /// Upgrade a legacy `BMAN v1`/`v2` [`BmanifestEntry`] using [`TrustTier::L2Verified`].
    pub fn from_legacy(entry: &BmanifestEntry) -> Self {
        Self {
            shard_id: entry.shard_id,
            level: entry.level,
            trust_tier: TrustTier::L2Verified,
            origin_domain_bloom: 0,
            bpack_rel: entry.bpack_rel.clone(),
            btomb_rel: entry.btomb_rel.clone(),
        }
    }

    /// Project down to a legacy [`BmanifestEntry`].
    pub fn to_legacy(&self) -> BmanifestEntry {
        BmanifestEntry {
            shard_id: self.shard_id,
            level: self.level.max(1),
            bpack_rel: self.bpack_rel.clone(),
            btomb_rel: self.btomb_rel.clone(),
        }
    }
}

/// FNV-1a checksum-verified `BMAN v3` multi-shard LSM manifest with transparent `BMAN v1`/`v2`
/// backward-compatible decoding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BmanifestV3 {
    pub generation: u64,
    pub next_shard_id: u64,
    pub entries: Vec<BmanifestV3Entry>,
    pub next_mem_shard_id: u64,
    pub mem_entries: Vec<BmemManifestEntry>,
}

impl From<&Bmanifest> for BmanifestV3 {
    fn from(legacy: &Bmanifest) -> Self {
        Self {
            generation: legacy.generation,
            next_shard_id: legacy.next_shard_id,
            entries: legacy
                .entries
                .iter()
                .map(BmanifestV3Entry::from_legacy)
                .collect(),
            next_mem_shard_id: legacy.next_mem_shard_id,
            mem_entries: legacy.mem_entries.clone(),
        }
    }
}

impl BmanifestV3 {
    /// Project down to a legacy [`Bmanifest`] structure.
    pub fn to_legacy_bmanifest(&self) -> Bmanifest {
        Bmanifest {
            generation: self.generation,
            next_shard_id: self.next_shard_id,
            entries: self.entries.iter().map(BmanifestV3Entry::to_legacy).collect(),
            next_mem_shard_id: self.next_mem_shard_id,
            mem_entries: self.mem_entries.clone(),
        }
    }

    /// Encode this manifest in `BMAN v3` wire format (`BMAN\x00\x03\x00\x00`) with trailing
    /// 64-bit FNV-1a integrity verification.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        if self.entries.is_empty()
            || self.entries.len() > MAX_MANIFEST_SHARDS
            || self.mem_entries.len() > MAX_MANIFEST_SHARDS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid shard count in BMAN v3 .bmanifest",
            ));
        }

        let mut buf = Vec::with_capacity(64 + (self.entries.len() + self.mem_entries.len()) * 72);
        buf.extend_from_slice(&BMAN_V3_MAGIC);
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.extend_from_slice(&self.next_shard_id.to_le_bytes());
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.mem_entries.len() as u32).to_le_bytes());

        for e in &self.entries {
            if !is_safe_manifest_filename(&e.bpack_rel)
                || (!e.btomb_rel.is_empty() && !is_safe_manifest_filename(&e.btomb_rel))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unsafe shard filename in BMAN v3 .bmanifest",
                ));
            }
            buf.extend_from_slice(&e.shard_id.to_le_bytes());
            buf.push(e.level);
            buf.push(e.trust_tier.as_u8());
            buf.extend_from_slice(&e.origin_domain_bloom.to_le_bytes());
            write_str(&mut buf, &e.bpack_rel);
            write_str(&mut buf, &e.btomb_rel);
        }

        buf.extend_from_slice(&self.next_mem_shard_id.to_le_bytes());
        for me in &self.mem_entries {
            if !is_safe_manifest_filename(&me.bmem_rel) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unsafe .bmem filename in BMAN v3 .bmanifest",
                ));
            }
            buf.extend_from_slice(&me.mem_shard_id.to_le_bytes());
            buf.push(me.level);
            write_str(&mut buf, &me.bmem_rel);
        }

        let checksum = fnv1a(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        Ok(buf)
    }

    /// Decode a `BMAN v3`, `BMAN v2`, or `BMAN v1` byte slice with full FNV-1a checksum
    /// verification. Legacy `v1` and `v2` shard entries transparently default to
    /// [`TrustTier::L2Verified`] and `origin_domain_bloom = 0`.
    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let is_v1 = buf.len() >= 40 && buf[..8] == BMAN_V1_MAGIC;
        let is_v2 = buf.len() >= 48 && buf[..8] == BMAN_V2_MAGIC;
        let is_v3 = buf.len() >= 48 && buf[..8] == BMAN_V3_MAGIC;
        if !is_v1 && !is_v2 && !is_v3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bmanifest magic or truncated header",
            ));
        }

        let payload_end = buf.len() - 8;
        let mut crc_bytes = [0u8; 8];
        crc_bytes.copy_from_slice(&buf[payload_end..]);
        let expected_crc = u64::from_le_bytes(crc_bytes);
        if fnv1a(&buf[..payload_end]) != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bmanifest checksum mismatch",
            ));
        }

        let mut pos = 8usize;
        let generation = read_u64(buf, &mut pos).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest generation")
        })?;
        let next_shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bmanifest next_shard_id",
            )
        })?;
        let num_shards = read_u32(buf, &mut pos).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bmanifest num_shards",
            )
        })? as usize;
        let num_mem_or_res = read_u32(buf, &mut pos).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bmanifest header field",
            )
        })? as usize;

        let num_mem_shards = if is_v2 || is_v3 { num_mem_or_res } else { 0 };
        if num_shards == 0 || num_shards > MAX_MANIFEST_SHARDS || num_mem_shards > MAX_MANIFEST_SHARDS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "out-of-range shard count in .bmanifest",
            ));
        }

        let mut entries = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            let shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest shard_id")
            })?;
            let raw_level = read_u8(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest level")
            })?;

            let (level, trust_tier, origin_domain_bloom) = if is_v3 {
                let raw_tier = read_u8(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated .bmanifest trust_tier",
                    )
                })?;
                let tier = TrustTier::from_u8(raw_tier).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unknown trust_tier discriminant in BMAN v3",
                    )
                })?;
                let bloom = read_u64(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated .bmanifest origin_domain_bloom",
                    )
                })?;
                (raw_level, tier, bloom)
            } else {
                (raw_level.max(1), TrustTier::L2Verified, 0u64)
            };

            let bpack_rel = read_str(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest bpack_rel")
            })?;
            let btomb_rel = read_str(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest btomb_rel")
            })?;

            if pos > payload_end {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt .bmanifest entry bounds",
                ));
            }
            if !is_safe_manifest_filename(&bpack_rel)
                || (!btomb_rel.is_empty() && !is_safe_manifest_filename(&btomb_rel))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsafe shard path in .bmanifest",
                ));
            }

            entries.push(BmanifestV3Entry {
                shard_id,
                level,
                trust_tier,
                origin_domain_bloom,
                bpack_rel,
                btomb_rel,
            });
        }

        let mut next_mem_shard_id = 1u64;
        let mut mem_entries = Vec::with_capacity(num_mem_shards);
        if is_v2 || is_v3 {
            next_mem_shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated .bmanifest next_mem_shard_id",
                )
            })?;
            for _ in 0..num_mem_shards {
                let mem_shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated .bmanifest mem_shard_id",
                    )
                })?;
                let level = read_u8(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated .bmanifest mem level",
                    )
                })?;
                let bmem_rel = read_str(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest bmem_rel")
                })?;
                if pos > payload_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupt .bmanifest mem_entry bounds",
                    ));
                }
                if !is_safe_manifest_filename(&bmem_rel) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unsafe .bmem path in .bmanifest",
                    ));
                }
                mem_entries.push(BmemManifestEntry {
                    mem_shard_id,
                    level: level.max(1),
                    bmem_rel,
                });
            }
        }

        if pos != payload_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing bytes in .bmanifest payload",
            ));
        }

        Ok(Self {
            generation,
            next_shard_id,
            entries,
            next_mem_shard_id,
            mem_entries,
        })
    }

    /// Read and decode a `BMAN v1`/`v2`/`v3` manifest from `path`.
    pub fn load_from_path(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::decode(&bytes)
    }

    /// Atomically encode and persist this `BMAN v3` manifest to `path`.
    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        let bytes = self.encode()?;
        write_atomic_bytes(path, &bytes)
    }
}

/// Biba integrity conflict resolution decision when an incoming claim collides on
/// `(subject, predicate)` with an existing claim of differing value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BibaResolution {
    /// Incoming claim has sufficient integrity to supersede (tombstone) the existing claim.
    Supersede,
    /// Biba non-overwrite invariant: preserve the existing claim untouched (zero tombstoning)
    /// and record the incoming claim as a separated `DISPUTED_BY` conflict fork branch.
    DisputedFork,
    /// Incoming claim is archival (`ColdArchive`) and must neither tombstone nor fork active state.
    Retain,
}

/// Evaluate Biba integrity write policy when an incoming claim at `incoming_tier` conflicts in
/// value with an existing claim at `existing_tier`.
///
/// ### Biba Non-Overwrite Invariants
/// 1. **Cold archive isolation**: `incoming_tier == TrustTier::ColdArchive` always yields
///    [`BibaResolution::Retain`].
/// 2. **Strict no-write-up**: Whenever `incoming_tier < existing_tier`, `Supersede` is NEVER
///    returned; active lower tiers (`L0Staging..=L2Verified`) yield [`BibaResolution::DisputedFork`].
/// 3. **Unverified staging safety**: `L0Staging` conflicts against `L0Staging..=L3Axiom` NEVER
///    tombstone existing facts (`DisputedFork`), only superseding `ColdArchive`.
/// 4. **Corroborated/verified updates**: For `incoming_tier >= TrustTier::L1Corroborated`,
///    `incoming_tier >= existing_tier` yields [`BibaResolution::Supersede`].
#[inline]
pub const fn evaluate_biba_write(
    incoming_tier: TrustTier,
    existing_tier: TrustTier,
) -> BibaResolution {
    match incoming_tier {
        TrustTier::ColdArchive => BibaResolution::Retain,
        TrustTier::L0Staging => match existing_tier {
            TrustTier::ColdArchive => BibaResolution::Supersede,
            TrustTier::L0Staging
            | TrustTier::L1Corroborated
            | TrustTier::L2Verified
            | TrustTier::L3Axiom => BibaResolution::DisputedFork,
        },
        TrustTier::L1Corroborated | TrustTier::L2Verified | TrustTier::L3Axiom => {
            if (incoming_tier as u8) >= (existing_tier as u8) {
                BibaResolution::Supersede
            } else {
                BibaResolution::DisputedFork
            }
        }
    }
}

/// Recorded `DISPUTED_BY` fork link preserving an authoritative fact alongside a lower-trust
/// conflicting claim without tombstoning the authoritative fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisputedByFork {
    pub protected_fact_id: FactId,
    pub protected_tier: TrustTier,
    pub challenger_fact_id: FactId,
    pub challenger_tier: TrustTier,
    pub slot_key: (String, String),
}

/// Active fact record tracked inside [`BibaConflictTracker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackedTieredFact {
    pub fact_id: FactId,
    pub tier: TrustTier,
    pub statement: String,
    pub tombstoned: bool,
}

/// Deterministic Biba non-overwrite conflict tracker enforcing `0.0%` false deletion of higher
/// trust tiers (`L2Verified` / `L3Axiom`) under arbitrary `L0Staging` conflicting writes.
#[derive(Clone, Debug, Default)]
pub struct BibaConflictTracker {
    facts: BTreeMap<FactId, TrackedTieredFact>,
    active_by_slot: BTreeMap<(String, String), Vec<FactId>>,
    disputed_forks: Vec<DisputedByFork>,
}

impl BibaConflictTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Derive a normalized `(subject, predicate_without_numbers_or_dates)` slot key for conflict checks.
    pub fn slot_key_for_statement(statement: &str) -> Option<(String, String)> {
        let trimmed = statement.trim();
        if trimmed.is_empty() {
            return None;
        }
        let ent_pairs = extract_entities_with_spans(trimmed, &NaiveTokenizer);
        let entities: Vec<Entity> = ent_pairs.iter().map(|(e, _)| e.clone()).collect();
        let entity_spans: Vec<(usize, usize)> = ent_pairs.into_iter().map(|(_, sp)| sp).collect();
        let dates = find_dates(trimmed, 0);
        let date_spans: Vec<(usize, usize)> = dates.iter().map(|d| (d.start, d.end)).collect();
        let subj = super::subject_key(trimmed, &entities)?.to_lowercase();
        let pred = super::predicate_signature(trimmed, &entity_spans, &date_spans)
            .map(|p| {
                p.split_whitespace()
                    .filter(|tok| !tok.chars().all(|c| c.is_ascii_digit()))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .filter(|p| !p.is_empty())?;
        Some((subj, pred))
    }

    /// Apply a tiered fact write, enforcing [`evaluate_biba_write`] against any existing active
    /// facts on the same `(subject, predicate)` slot whose normalized text differs.
    pub fn apply_write(
        &mut self,
        fact_id: FactId,
        tier: TrustTier,
        statement: &str,
    ) -> BibaResolution {
        if tier == TrustTier::ColdArchive {
            return BibaResolution::Retain;
        }
        let norm_stmt = statement.trim().to_string();
        let Some(slot_key) = Self::slot_key_for_statement(&norm_stmt) else {
            if tier != TrustTier::ColdArchive {
                self.facts.insert(
                    fact_id,
                    TrackedTieredFact {
                        fact_id,
                        tier,
                        statement: norm_stmt,
                        tombstoned: false,
                    },
                );
            }
            return if tier == TrustTier::ColdArchive {
                BibaResolution::Retain
            } else {
                BibaResolution::Supersede
            };
        };

        let existing_ids = self
            .active_by_slot
            .get(&slot_key)
            .cloned()
            .unwrap_or_default();

        if existing_ids.is_empty() {
            if tier == TrustTier::ColdArchive {
                return BibaResolution::Retain;
            }
            self.facts.insert(
                fact_id,
                TrackedTieredFact {
                    fact_id,
                    tier,
                    statement: norm_stmt,
                    tombstoned: false,
                },
            );
            self.active_by_slot.insert(slot_key, vec![fact_id]);
            return BibaResolution::Supersede;
        }

        let mut overall = BibaResolution::Supersede;
        let mut to_tombstone = Vec::new();
        let mut new_forks = Vec::new();

        for &eid in &existing_ids {
            let Some(existing) = self.facts.get(&eid) else {
                continue;
            };
            if existing.tombstoned || existing.statement == norm_stmt {
                continue;
            }
            match evaluate_biba_write(tier, existing.tier) {
                BibaResolution::Supersede => {
                    to_tombstone.push(eid);
                }
                BibaResolution::DisputedFork => {
                    overall = BibaResolution::DisputedFork;
                    new_forks.push(DisputedByFork {
                        protected_fact_id: eid,
                        protected_tier: existing.tier,
                        challenger_fact_id: fact_id,
                        challenger_tier: tier,
                        slot_key: slot_key.clone(),
                    });
                }
                BibaResolution::Retain => {
                    return BibaResolution::Retain;
                }
            }
        }

        for tid in &to_tombstone {
            if let Some(f) = self.facts.get_mut(tid) {
                f.tombstoned = true;
            }
        }

        self.facts.insert(
            fact_id,
            TrackedTieredFact {
                fact_id,
                tier,
                statement: norm_stmt,
                tombstoned: false,
            },
        );

        let slot_vec = self.active_by_slot.entry(slot_key).or_default();
        slot_vec.retain(|id| !to_tombstone.contains(id));
        if !slot_vec.contains(&fact_id) {
            slot_vec.push(fact_id);
        }
        self.disputed_forks.extend(new_forks);
        overall
    }

    /// Inspect a tracked fact by [`FactId`].
    pub fn get(&self, fact_id: FactId) -> Option<&TrackedTieredFact> {
        self.facts.get(&fact_id)
    }

    /// Returns all recorded `DISPUTED_BY` conflict forks.
    pub fn disputed_forks(&self) -> &[DisputedByFork] {
        &self.disputed_forks
    }

    /// Count of live (non-tombstoned) facts at `tier`.
    pub fn live_count_at_tier(&self, tier: TrustTier) -> usize {
        self.facts
            .values()
            .filter(|f| f.tier == tier && !f.tombstoned)
            .count()
    }

    /// Count of tombstoned facts at `tier`.
    pub fn tombstoned_count_at_tier(&self, tier: TrustTier) -> usize {
        self.facts
            .values()
            .filter(|f| f.tier == tier && f.tombstoned)
            .count()
    }
}

/// Filter tiered `.bpack` shards in $O(1)$ per shard using `allowed_trust_mask` and execute
/// Shared-Theta Multi-Shard Block-Max WAND retrieval across matching shards, remapping
/// `MultiShardHit::shard_idx` back to the caller's original `shards` slice index.
pub fn search_trusted_shards_block_max_wand(
    shards: &[(TrustTier, &Bpack, Option<&Tombstone>)],
    allowed_trust_mask: u8,
    query_tokens: &[TokenId],
    facet_filter: Option<u64>,
    top_k: usize,
) -> (Vec<MultiShardHit>, MultiShardSearchStats) {
    if allowed_trust_mask == 0 || shards.is_empty() || query_tokens.is_empty() || top_k == 0 {
        return (Vec::new(), MultiShardSearchStats::default());
    }

    let mut filtered: Vec<(&Bpack, Option<&Tombstone>)> = Vec::with_capacity(shards.len());
    let mut orig_indices: Vec<usize> = Vec::with_capacity(shards.len());
    for (idx, &(tier, pack, tomb)) in shards.iter().enumerate() {
        if shard_matches_trust_mask(tier, allowed_trust_mask) {
            filtered.push((pack, tomb));
            orig_indices.push(idx);
        }
    }

    if filtered.is_empty() {
        return (Vec::new(), MultiShardSearchStats::default());
    }

    let (mut hits, stats) =
        search_multi_shard_block_max_wand(&filtered, query_tokens, facet_filter, top_k);
    for hit in &mut hits {
        hit.shard_idx = orig_indices[hit.shard_idx];
    }
    (hits, stats)
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_u8(buf: &[u8], pos: &mut usize) -> Option<u8> {
    let b = *buf.get(*pos)?;
    *pos += 1;
    Some(b)
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(sl);
    Some(u32::from_le_bytes(arr))
}

fn read_u64(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(sl);
    Some(u64::from_le_bytes(arr))
}

fn read_str(buf: &[u8], pos: &mut usize) -> Option<String> {
    let len = read_u32(buf, pos)? as usize;
    let end = pos.checked_add(len)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    String::from_utf8(sl.to_vec()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trust_tier_strict_biba_order_and_masks() {
        assert!(TrustTier::ColdArchive < TrustTier::L0Staging);
        assert!(TrustTier::L0Staging < TrustTier::L1Corroborated);
        assert!(TrustTier::L1Corroborated < TrustTier::L2Verified);
        assert!(TrustTier::L2Verified < TrustTier::L3Axiom);

        for raw in 0u8..=4 {
            let tier = TrustTier::from_u8(raw).expect("valid tier");
            assert_eq!(tier.as_u8(), raw);
            assert!(shard_matches_trust_mask(tier, tier.bit_mask()));
            assert!(!shard_matches_trust_mask(tier, !tier.bit_mask() & TRUST_MASK_ALL));
        }
        assert_eq!(TrustTier::from_u8(5), None);
    }

    #[test]
    fn bman_v3_roundtrip_and_checksum_guard() {
        let m = BmanifestV3 {
            generation: 7,
            next_shard_id: 42,
            entries: vec![
                BmanifestV3Entry {
                    shard_id: 1,
                    level: 2,
                    trust_tier: TrustTier::L2Verified,
                    origin_domain_bloom: 0,
                    bpack_rel: "kb.s00000001.bpack".to_string(),
                    btomb_rel: "kb.s00000001.btomb".to_string(),
                },
                BmanifestV3Entry {
                    shard_id: 2,
                    level: 1,
                    trust_tier: TrustTier::L0Staging,
                    origin_domain_bloom: domain_bloom64_mask(0xdead_beef),
                    bpack_rel: "kb.s00000002.bpack".to_string(),
                    btomb_rel: String::new(),
                },
            ],
            next_mem_shard_id: 3,
            mem_entries: vec![BmemManifestEntry {
                mem_shard_id: 1,
                level: 2,
                bmem_rel: "kb.m00000001.bmem".to_string(),
            }],
        };

        let mut bytes = m.encode().expect("encode BMAN v3");
        assert_eq!(&bytes[..8], &BMAN_V3_MAGIC);
        let decoded = BmanifestV3::decode(&bytes).expect("decode BMAN v3");
        assert_eq!(decoded, m);
        assert!(domain_bloom64_might_contain(
            decoded.entries[1].origin_domain_bloom,
            0xdead_beef
        ));

        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x01;
        assert!(BmanifestV3::decode(&bytes).is_err());
    }
}
