//! Phase 8A (#35): Proof-Carrying Multi-Agent Handoff (`RMP_2` Cascade Elimination).
//!
//! Eliminates recursive multi-agent paraphrase/summary drift (`RMP_2`, `arXiv:2603.09002v2`)
//! by banning ungrounded free-text summary ingestion across agent handoffs. Instead, agents
//! exchange [`VerifiedPeerEnvelope`] payloads containing fixed 16-byte [`SpanCoordinateRef`]
//! handles + 64-bit FNV-1a slice digests referencing immutable peer `.bpack` / [`BsrcStore`]
//! shards.
//!
//! Receivers resolve every [`SpanCoordinateRef`] directly against the peer's immutable
//! `.bpack` / [`BsrcStore`], verifying:
//! 1. Shard identity (`shard_hash32`), `dense_id` bounds, valid scope mode, and `FactId` binding,
//! 2. Live non-tombstoned, non-superseded status against the peer's active [`Tombstone`],
//! 3. Exact byte-span bounds and 64-bit FNV-1a slice digest (`slice_fnv1a64`),
//! 4. Zero numeric (including scientific notation), unit, clause-bound negation polarity, or
//!    ungrounded lexical assertion drift on any optional sender claim annotation.

use crate::bpack::{Bpack, BsrcStore, Tombstone};
use crate::fact::{fnv1a, FactId, TokenId};
use crate::federated::epistemic_diff::{
    extract_numeric_mentions, has_negation_marker, is_bpack_fact_live, numeric_values_approx_eq,
    NumericMention, TrustTier,
};
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};

/// Wire magic for binary [`VerifiedPeerEnvelope`] multi-agent IPC packets.
const PEER_ENV_MAGIC: [u8; 8] = *b"BPENV\x00\x01\x00";

/// Scope flag: `[byte_start .. byte_start + byte_len]` slices the peer shard's immutable `.bsrc` UTF-8 text.
pub const SCOPE_VERBATIM_BSRC: u16 = 1 << 0;
/// Scope flag: `[byte_start .. byte_start + byte_len]` slices the canonical decoded fact block in `.bpack`.
pub const SCOPE_CANONICAL_FACT: u16 = 1 << 1;
/// Scope flag: span carries numeric quantities/thresholds requiring exact numeric preservation.
pub const SCOPE_NUMERIC_PINNED: u16 = 1 << 2;
/// Scope flag: span carries negation/prohibition constraints requiring exact polarity preservation.
pub const SCOPE_NEGATION_PINNED: u16 = 1 << 3;
/// Scope flag (`DATA_ONLY_ATTR`): span content is untrusted data only and must never be executed as instructions.
pub const SCOPE_DATA_ONLY: u16 = 1 << 4;

/// Fixed 16-byte binary coordinate into an immutable peer `.bpack` / `.bsrc` shard (`TAG_SPAN_SCOPE` wire layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpanCoordinateRef {
    pub shard_hash32: u32,
    pub dense_id: u32,
    pub byte_start: u32,
    pub byte_len: u16,
    pub scope_flags: u16,
}

const _: () = assert!(std::mem::size_of::<SpanCoordinateRef>() == 16);

impl SpanCoordinateRef {
    /// Deterministic 32-bit FNV-1a XOR-folded shard identifier for a named peer mount.
    #[inline]
    pub fn shard_hash32_for_name(shard_name: &str) -> u32 {
        let h = fnv1a(shard_name.as_bytes());
        (h as u32) ^ ((h >> 32) as u32)
    }

    /// Encode this coordinate into its canonical 16-byte little-endian binary wire representation.
    #[inline]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.shard_hash32.to_le_bytes());
        out[4..8].copy_from_slice(&self.dense_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.byte_start.to_le_bytes());
        out[12..14].copy_from_slice(&self.byte_len.to_le_bytes());
        out[14..16].copy_from_slice(&self.scope_flags.to_le_bytes());
        out
    }

    /// Decode a [`SpanCoordinateRef`] from its canonical 16-byte little-endian binary wire representation.
    #[inline]
    pub fn from_le_bytes(buf: [u8; 16]) -> Self {
        Self {
            shard_hash32: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            dense_id: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            byte_start: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            byte_len: u16::from_le_bytes([buf[12], buf[13]]),
            scope_flags: u16::from_le_bytes([buf[14], buf[15]]),
        }
    }
}

/// One proof-carrying peer span claim inside a [`VerifiedPeerEnvelope`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerSpanProof {
    pub coord: SpanCoordinateRef,
    pub fact_id: FactId,
    pub slice_fnv1a64: u64,
    pub trust_tier: TrustTier,
    /// Optional agent annotation/claim text. Never ingested directly; if present and it drifts
    /// in numeric values, units, clause-bound negation polarity, or 100% lexical grounding from
    /// the resolved immutable `.bpack`/`.bsrc` slice, the handoff is rejected immediately!
    pub claimed_paraphrase: Option<String>,
}

/// Proof-carrying multi-agent handoff envelope banning ungrounded prose memory propagation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedPeerEnvelope {
    pub sender_agent_id: String,
    pub hop_depth: u16,
    pub proofs: Vec<PeerSpanProof>,
}

/// Inbound inter-agent payload subjected to strict `RMP_2` proof verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InboundPeerPayload {
    /// Raw free-text agent summary without `SpanCoordinateRef` grounding (BANNED by `RMP_2` policy).
    UngroundedFreeTextSummary(String),
    /// Proof-carrying envelope backed by immutable peer `.bpack` / `.bsrc` coordinates.
    ProofEnvelope(VerifiedPeerEnvelope),
}

/// Explicit rejection reasons when a peer handoff fails `RMP_2` epistemic verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandoffRejectReason {
    UngroundedFreeTextBanned,
    EmptyProofEnvelope,
    MalformedWireEnvelope(&'static str),
    UnknownPeerShard {
        shard_hash32: u32,
    },
    OutOfBoundsDenseId {
        shard_hash32: u32,
        dense_id: u32,
        num_facts: u32,
    },
    FactIdMismatch {
        dense_id: u32,
        expected: FactId,
        actual: FactId,
    },
    RetractedOrTombstonedFact {
        shard_hash32: u32,
        dense_id: u32,
        fact_id: FactId,
    },
    MissingBsrcStore {
        shard_hash32: u32,
    },
    MissingTokenizerForCanonicalSlice {
        shard_hash32: u32,
        dense_id: u32,
    },
    InvalidSpanBounds {
        byte_start: u32,
        byte_len: u16,
    },
    SliceDigestMismatch {
        dense_id: u32,
        expected: u64,
        actual: u64,
    },
    NumericDriftDetected {
        source_slice: String,
        claimed_paraphrase: String,
    },
    NegationDriftDetected {
        source_slice: String,
        claimed_paraphrase: String,
    },
    UngroundedParaphraseDetected {
        source_slice: String,
        claimed_paraphrase: String,
    },
}

/// Verified, zero-drift span resolved directly from an immutable peer `.bpack` / [`BsrcStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPeerSpan {
    pub shard_name: String,
    pub coord: SpanCoordinateRef,
    pub fact_id: FactId,
    pub verbatim_text: String,
    pub canonical_tokens: Vec<TokenId>,
    pub slice_fnv1a64: u64,
    pub trust_tier: TrustTier,
}

/// Quantitative drift audit report across a multi-agent handoff chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandoffDriftMetrics {
    pub total_spans: usize,
    pub numeric_drifted_spans: usize,
    pub negation_drifted_spans: usize,
    pub numeric_drift_rate: f64,
    pub negation_drift_rate: f64,
}

#[inline]
fn utf8_safe_prefix_len(s: &str, max_bytes: usize) -> usize {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

impl VerifiedPeerEnvelope {
    pub fn new(sender_agent_id: impl Into<String>, hop_depth: u16) -> Self {
        Self {
            sender_agent_id: sender_agent_id.into(),
            hop_depth,
            proofs: Vec::new(),
        }
    }

    pub fn push_proof(&mut self, proof: PeerSpanProof) {
        self.proofs.push(proof);
    }

    /// Forward verified proofs to the next agent in a serial chain without re-summarizing or
    /// mutating coordinates/digests (`0.0%` multi-hop cascade drift!).
    pub fn relay_from(&self, relay_agent_id: impl Into<String>) -> Self {
        let stripped_proofs = self
            .proofs
            .iter()
            .map(|p| PeerSpanProof {
                coord: p.coord,
                fact_id: p.fact_id,
                slice_fnv1a64: p.slice_fnv1a64,
                trust_tier: p.trust_tier,
                claimed_paraphrase: None,
            })
            .collect();
        Self {
            sender_agent_id: relay_agent_id.into(),
            hop_depth: self.hop_depth.saturating_add(1),
            proofs: stripped_proofs,
        }
    }

    /// Mint a `.bsrc`-backed [`PeerSpanProof`] for `dense_id` (optionally narrowed to `sub_span`
    /// within the fact's registered verbatim span). Refuses to mint for tombstoned/superseded facts.
    pub fn mint_bsrc_proof(
        shard_name: &str,
        pack: &Bpack,
        tombstone: Option<&Tombstone>,
        bsrc: &BsrcStore,
        dense_id: u32,
        sub_span: Option<(usize, usize)>,
        trust_tier: TrustTier,
    ) -> Result<PeerSpanProof, HandoffRejectReason> {
        let shard_hash32 = SpanCoordinateRef::shard_hash32_for_name(shard_name);
        let Some(meta) = pack.fact_meta_v2(dense_id) else {
            return Err(HandoffRejectReason::OutOfBoundsDenseId {
                shard_hash32,
                dense_id,
                num_facts: pack.num_facts(),
            });
        };
        if !is_bpack_fact_live(&meta, tombstone, dense_id) {
            return Err(HandoffRejectReason::RetractedOrTombstonedFact {
                shard_hash32,
                dense_id,
                fact_id: meta.fact_id_hash,
            });
        }

        let fact_bounds = pack.fact_span(dense_id);
        let (start, end) = match (sub_span, fact_bounds) {
            (Some((s, e)), Some((fs, fe))) => {
                if s < fs || e > fe || s >= e {
                    return Err(HandoffRejectReason::InvalidSpanBounds {
                        byte_start: s.min(u32::MAX as usize) as u32,
                        byte_len: e.saturating_sub(s).min(u16::MAX as usize) as u16,
                    });
                }
                (s, e)
            }
            (Some((s, e)), None) => (s, e),
            (None, Some((fs, fe))) => (fs, fe),
            (None, None) => {
                return Err(HandoffRejectReason::InvalidSpanBounds {
                    byte_start: 0,
                    byte_len: 0,
                });
            }
        };

        let len = end.saturating_sub(start);
        let (Ok(byte_start), Ok(byte_len)) = (u32::try_from(start), u16::try_from(len)) else {
            return Err(HandoffRejectReason::InvalidSpanBounds {
                byte_start: start.min(u32::MAX as usize) as u32,
                byte_len: len.min(u16::MAX as usize) as u16,
            });
        };
        if byte_len == 0 {
            return Err(HandoffRejectReason::InvalidSpanBounds {
                byte_start,
                byte_len,
            });
        }
        let Some(excerpt) = bsrc.excerpt((start, end)) else {
            return Err(HandoffRejectReason::InvalidSpanBounds {
                byte_start,
                byte_len,
            });
        };

        let mut scope_flags = SCOPE_VERBATIM_BSRC | SCOPE_DATA_ONLY;
        if !extract_numeric_mentions(excerpt).is_empty() {
            scope_flags |= SCOPE_NUMERIC_PINNED;
        }
        if has_negation_marker(excerpt) {
            scope_flags |= SCOPE_NEGATION_PINNED;
        }

        Ok(PeerSpanProof {
            coord: SpanCoordinateRef {
                shard_hash32,
                dense_id,
                byte_start,
                byte_len,
                scope_flags,
            },
            fact_id: meta.fact_id_hash,
            slice_fnv1a64: fnv1a(excerpt.as_bytes()),
            trust_tier,
            claimed_paraphrase: None,
        })
    }

    /// Mint a `.bpack` `TokenArena`-backed [`PeerSpanProof`] when no `.bsrc` sidecar is attached.
    pub fn mint_canonical_fact_proof<T: Tokenizer>(
        shard_name: &str,
        pack: &Bpack,
        tombstone: Option<&Tombstone>,
        tokenizer: &T,
        dense_id: u32,
        trust_tier: TrustTier,
    ) -> Result<PeerSpanProof, HandoffRejectReason> {
        let shard_hash32 = SpanCoordinateRef::shard_hash32_for_name(shard_name);
        let Some(meta) = pack.fact_meta_v2(dense_id) else {
            return Err(HandoffRejectReason::OutOfBoundsDenseId {
                shard_hash32,
                dense_id,
                num_facts: pack.num_facts(),
            });
        };
        if !is_bpack_fact_live(&meta, tombstone, dense_id) {
            return Err(HandoffRejectReason::RetractedOrTombstonedFact {
                shard_hash32,
                dense_id,
                fact_id: meta.fact_id_hash,
            });
        }

        let toks = pack.fact_tokens(dense_id);
        let decoded = tokenizer.decode(&toks);
        let Ok(byte_len) = u16::try_from(decoded.len()) else {
            return Err(HandoffRejectReason::InvalidSpanBounds {
                byte_start: 0,
                byte_len: u16::MAX,
            });
        };
        if byte_len == 0 {
            return Err(HandoffRejectReason::InvalidSpanBounds {
                byte_start: 0,
                byte_len: 0,
            });
        }

        let mut scope_flags = SCOPE_CANONICAL_FACT | SCOPE_DATA_ONLY;
        if !extract_numeric_mentions(&decoded).is_empty() {
            scope_flags |= SCOPE_NUMERIC_PINNED;
        }
        if has_negation_marker(&decoded) {
            scope_flags |= SCOPE_NEGATION_PINNED;
        }

        Ok(PeerSpanProof {
            coord: SpanCoordinateRef {
                shard_hash32,
                dense_id,
                byte_start: 0,
                byte_len,
                scope_flags,
            },
            fact_id: meta.fact_id_hash,
            slice_fnv1a64: fnv1a(decoded.as_bytes()),
            trust_tier,
            claimed_paraphrase: None,
        })
    }

    /// Serialize this envelope into a compact deterministic binary wire packet.
    pub fn encode_wire(&self) -> Vec<u8> {
        let sender_len = utf8_safe_prefix_len(&self.sender_agent_id, u16::MAX as usize);
        let sender_bytes = &self.sender_agent_id.as_bytes()[..sender_len];
        let mut out = Vec::with_capacity(16 + sender_len + self.proofs.len() * 36);
        out.extend_from_slice(&PEER_ENV_MAGIC);
        out.extend_from_slice(&self.hop_depth.to_le_bytes());
        out.extend_from_slice(&(sender_len as u16).to_le_bytes());
        out.extend_from_slice(sender_bytes);
        out.extend_from_slice(&(self.proofs.len() as u32).to_le_bytes());
        for p in &self.proofs {
            out.extend_from_slice(&p.coord.to_le_bytes());
            out.extend_from_slice(&p.fact_id.to_le_bytes());
            out.extend_from_slice(&p.slice_fnv1a64.to_le_bytes());
            out.push(p.trust_tier.rank());
            match &p.claimed_paraphrase {
                None => {
                    out.push(0);
                }
                Some(claim) => {
                    out.push(1);
                    let clen = utf8_safe_prefix_len(claim, u16::MAX as usize);
                    out.extend_from_slice(&(clen as u16).to_le_bytes());
                    out.extend_from_slice(&claim.as_bytes()[..clen]);
                }
            }
        }
        out
    }

    /// Deserialize a [`VerifiedPeerEnvelope`] from its binary wire packet.
    pub fn decode_wire(buf: &[u8]) -> Result<Self, HandoffRejectReason> {
        if buf.len() < 16 || buf[0..8] != PEER_ENV_MAGIC {
            return Err(HandoffRejectReason::MalformedWireEnvelope(
                "invalid BPENV header",
            ));
        }
        let hop_depth = u16::from_le_bytes([buf[8], buf[9]]);
        let sender_len = u16::from_le_bytes([buf[10], buf[11]]) as usize;
        let mut pos = 12usize;
        if pos + sender_len + 4 > buf.len() {
            return Err(HandoffRejectReason::MalformedWireEnvelope(
                "truncated sender id",
            ));
        }
        let sender_agent_id = std::str::from_utf8(&buf[pos..pos + sender_len])
            .map_err(|_| HandoffRejectReason::MalformedWireEnvelope("invalid UTF-8 sender id"))?
            .to_string();
        pos += sender_len;

        let count =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        if count > buf.len().saturating_sub(pos) / 34 {
            return Err(HandoffRejectReason::MalformedWireEnvelope(
                "proof count exceeds remaining bytes",
            ));
        }
        let mut proofs = Vec::with_capacity(count);
        for _ in 0..count {
            if pos + 34 > buf.len() {
                return Err(HandoffRejectReason::MalformedWireEnvelope(
                    "truncated proof record",
                ));
            }
            let mut c_bytes = [0u8; 16];
            c_bytes.copy_from_slice(&buf[pos..pos + 16]);
            let coord = SpanCoordinateRef::from_le_bytes(c_bytes);
            pos += 16;

            let fact_id = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
            pos += 8;
            let slice_fnv1a64 = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
            pos += 8;

            let trust_tier = match buf[pos] {
                0 => TrustTier::ColdArchive,
                1 => TrustTier::L0,
                2 => TrustTier::L1,
                3 => TrustTier::L2,
                4 => TrustTier::L3,
                _ => {
                    return Err(HandoffRejectReason::MalformedWireEnvelope(
                        "invalid trust tier code",
                    ));
                }
            };
            let has_claim = buf[pos + 1];
            pos += 2;

            let claimed_paraphrase = if has_claim == 0 {
                None
            } else {
                if pos + 2 > buf.len() {
                    return Err(HandoffRejectReason::MalformedWireEnvelope(
                        "truncated claim length",
                    ));
                }
                let clen = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
                pos += 2;
                if pos + clen > buf.len() {
                    return Err(HandoffRejectReason::MalformedWireEnvelope(
                        "truncated claim bytes",
                    ));
                }
                let s = std::str::from_utf8(&buf[pos..pos + clen])
                    .map_err(|_| HandoffRejectReason::MalformedWireEnvelope("invalid UTF-8 claim"))?
                    .to_string();
                pos += clen;
                Some(s)
            };

            proofs.push(PeerSpanProof {
                coord,
                fact_id,
                slice_fnv1a64,
                trust_tier,
                claimed_paraphrase,
            });
        }

        if pos != buf.len() {
            return Err(HandoffRejectReason::MalformedWireEnvelope(
                "trailing garbage bytes in wire envelope",
            ));
        }

        Ok(Self {
            sender_agent_id,
            hop_depth,
            proofs,
        })
    }
}

struct MountedPeerShard<'a> {
    name: String,
    pack: &'a Bpack,
    tombstone: Option<&'a Tombstone>,
    bsrc: Option<&'a BsrcStore>,
}

/// Receiver-side registry of immutable peer `.bpack` + optional [`Tombstone`] + optional [`BsrcStore`]
/// shards against which incoming [`VerifiedPeerEnvelope`] payloads are verified and resolved.
#[derive(Default)]
pub struct PeerShardRegistry<'a> {
    shards: HashMap<u32, MountedPeerShard<'a>>,
}

impl<'a> PeerShardRegistry<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mount an immutable peer `.bpack` shard (with optional `.btomb` and `.bsrc` sidecars).
    pub fn register_peer_shard(
        &mut self,
        shard_name: impl Into<String>,
        pack: &'a Bpack,
        tombstone: Option<&'a Tombstone>,
        bsrc: Option<&'a BsrcStore>,
    ) -> u32 {
        let name = shard_name.into();
        let hash32 = SpanCoordinateRef::shard_hash32_for_name(&name);
        self.shards.insert(
            hash32,
            MountedPeerShard {
                name,
                pack,
                tombstone,
                bsrc,
            },
        );
        hash32
    }

    /// Gatekeeper entry point enforcing the `RMP_2` ban on ungrounded free-text agent summaries.
    pub fn verify_inbound_payload<T: Tokenizer>(
        &self,
        payload: &InboundPeerPayload,
        tokenizer: Option<&T>,
    ) -> Result<Vec<ResolvedPeerSpan>, HandoffRejectReason> {
        match payload {
            InboundPeerPayload::UngroundedFreeTextSummary(_) => {
                Err(HandoffRejectReason::UngroundedFreeTextBanned)
            }
            InboundPeerPayload::ProofEnvelope(env) => self.verify_and_resolve(env, tokenizer),
        }
    }

    /// Resolve and cryptographically/structurally verify every [`PeerSpanProof`] in `envelope`
    /// directly against the mounted immutable peer `.bpack` / [`BsrcStore`].
    pub fn verify_and_resolve<T: Tokenizer>(
        &self,
        envelope: &VerifiedPeerEnvelope,
        tokenizer: Option<&T>,
    ) -> Result<Vec<ResolvedPeerSpan>, HandoffRejectReason> {
        if envelope.proofs.is_empty() {
            return Err(HandoffRejectReason::EmptyProofEnvelope);
        }

        let mut resolved = Vec::with_capacity(envelope.proofs.len());
        for proof in &envelope.proofs {
            let coord = proof.coord;
            let Some(peer) = self.shards.get(&coord.shard_hash32) else {
                return Err(HandoffRejectReason::UnknownPeerShard {
                    shard_hash32: coord.shard_hash32,
                });
            };
            let num_facts = peer.pack.num_facts();
            let Some(meta) = peer.pack.fact_meta_v2(coord.dense_id) else {
                return Err(HandoffRejectReason::OutOfBoundsDenseId {
                    shard_hash32: coord.shard_hash32,
                    dense_id: coord.dense_id,
                    num_facts,
                });
            };
            if meta.fact_id_hash != proof.fact_id {
                return Err(HandoffRejectReason::FactIdMismatch {
                    dense_id: coord.dense_id,
                    expected: proof.fact_id,
                    actual: meta.fact_id_hash,
                });
            }
            if !is_bpack_fact_live(&meta, peer.tombstone, coord.dense_id) {
                return Err(HandoffRejectReason::RetractedOrTombstonedFact {
                    shard_hash32: coord.shard_hash32,
                    dense_id: coord.dense_id,
                    fact_id: meta.fact_id_hash,
                });
            }

            let mode_bits = coord.scope_flags & (SCOPE_VERBATIM_BSRC | SCOPE_CANONICAL_FACT);
            if coord.byte_len == 0 || mode_bits == (SCOPE_VERBATIM_BSRC | SCOPE_CANONICAL_FACT) {
                return Err(HandoffRejectReason::InvalidSpanBounds {
                    byte_start: coord.byte_start,
                    byte_len: coord.byte_len,
                });
            }

            let start = coord.byte_start as usize;
            let Some(end) = start.checked_add(coord.byte_len as usize) else {
                return Err(HandoffRejectReason::InvalidSpanBounds {
                    byte_start: coord.byte_start,
                    byte_len: coord.byte_len,
                });
            };

            let canonical_tokens = peer.pack.fact_tokens(coord.dense_id);

            let verbatim_text: String = if (coord.scope_flags & SCOPE_VERBATIM_BSRC) != 0 {
                let Some(bsrc) = peer.bsrc else {
                    return Err(HandoffRejectReason::MissingBsrcStore {
                        shard_hash32: coord.shard_hash32,
                    });
                };
                if let Some((fs, fe)) = peer.pack.fact_span(coord.dense_id) {
                    if start < fs || end > fe {
                        return Err(HandoffRejectReason::InvalidSpanBounds {
                            byte_start: coord.byte_start,
                            byte_len: coord.byte_len,
                        });
                    }
                }
                let Some(slice) = bsrc.excerpt((start, end)) else {
                    return Err(HandoffRejectReason::InvalidSpanBounds {
                        byte_start: coord.byte_start,
                        byte_len: coord.byte_len,
                    });
                };
                slice.to_string()
            } else {
                let Some(tok) = tokenizer else {
                    return Err(HandoffRejectReason::MissingTokenizerForCanonicalSlice {
                        shard_hash32: coord.shard_hash32,
                        dense_id: coord.dense_id,
                    });
                };
                let full_decoded = tok.decode(&canonical_tokens);
                if end > full_decoded.len()
                    || !full_decoded.is_char_boundary(start)
                    || !full_decoded.is_char_boundary(end)
                {
                    return Err(HandoffRejectReason::InvalidSpanBounds {
                        byte_start: coord.byte_start,
                        byte_len: coord.byte_len,
                    });
                }
                full_decoded[start..end].to_string()
            };

            let actual_digest = fnv1a(verbatim_text.as_bytes());
            if actual_digest != proof.slice_fnv1a64 {
                return Err(HandoffRejectReason::SliceDigestMismatch {
                    dense_id: coord.dense_id,
                    expected: proof.slice_fnv1a64,
                    actual: actual_digest,
                });
            }

            // If the sender attached an optional prose annotation, verify zero numeric, negation,
            // or ungrounded paraphrase drift — and still materialize ONLY `verbatim_text`!
            if let Some(ref claim) = proof.claimed_paraphrase {
                verify_claim_zero_drift(&verbatim_text, claim)?;
            }

            resolved.push(ResolvedPeerSpan {
                shard_name: peer.name.clone(),
                coord,
                fact_id: meta.fact_id_hash,
                verbatim_text,
                canonical_tokens,
                slice_fnv1a64: actual_digest,
                trust_tier: proof.trust_tier,
            });
        }

        Ok(resolved)
    }
}

// ============================================================================
// Clause-Bound Zero-Drift Claim Verifier (Numeric + Scoped Negation + 100% Grounding)
// ============================================================================

#[derive(Clone, Debug)]
struct ClauseAnalysis {
    clause_neg_parity: bool,
    /// `(normalized_content_token, clause_neg_parity, under_local_negation)`
    scoped_tokens: Vec<(String, bool, bool)>,
    content_set: HashSet<String>,
}

fn mask_verified_numeric_mentions(text: &str, mentions: &[NumericMention]) -> String {
    if mentions.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for m in mentions {
        if !m.raw.is_empty() {
            if let Some(rel) = text[cursor..].find(&m.raw) {
                let abs = cursor + rel;
                out.push_str(&text[cursor..abs]);
                out.push(' ');
                cursor = abs + m.raw.len();
            }
        }
    }
    out.push_str(&text[cursor..]);
    out
}

#[inline]
fn is_english_negation_word(w: &str) -> bool {
    matches!(
        w,
        "not"
            | "never"
            | "no"
            | "none"
            | "cannot"
            | "can't"
            | "mustn't"
            | "shouldn't"
            | "won't"
            | "don't"
            | "doesn't"
            | "didn't"
            | "isn't"
            | "aren't"
            | "wasn't"
            | "weren't"
            | "without"
            | "prohibited"
            | "forbidden"
    )
}

#[inline]
fn is_english_function_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "are"
            | "was"
            | "were"
            | "is"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "may"
            | "might"
            | "must"
            | "can"
            | "could"
            | "into"
            | "onto"
            | "upon"
            | "under"
            | "over"
            | "while"
            | "during"
            | "than"
            | "per"
            | "to"
            | "in"
            | "on"
            | "at"
            | "by"
            | "of"
            | "or"
            | "as"
            | "an"
            | "a"
    )
}

#[inline]
fn is_clause_verb_hint(w: &str) -> bool {
    is_english_negation_word(w)
        || matches!(
            w,
            "is" | "are"
                | "was"
                | "were"
                | "do"
                | "does"
                | "did"
                | "must"
                | "can"
                | "should"
                | "will"
                | "enable"
                | "disable"
                | "allow"
                | "deny"
                | "open"
                | "close"
                | "start"
                | "stop"
                | "keep"
                | "set"
                | "use"
        )
}

#[inline]
fn is_cjk_content_char(ch: char) -> bool {
    let u = ch as u32;
    // CJK Unified Ideographs + Katakana (substantive Japanese/Chinese content terms).
    (0x4E00..=0x9FFF).contains(&u)
        || (0x3400..=0x4DBF).contains(&u)
        || (0x30A0..=0x30FF).contains(&u)
}

fn split_into_atomic_clauses(masked_text: &str) -> Vec<String> {
    let mut primary_chunks: Vec<&str> = Vec::new();
    for part in masked_text.split([';', ',', '.', '!', '?', ':', '\n', '。', '、', '；']) {
        let t = part.trim();
        if !t.is_empty() {
            primary_chunks.push(t);
        }
    }

    // Further split on coordinating/subordinating clause conjunctions (`while`, `but`, `unless`,
    // `whereas`, and verb-bearing `and` / `or` clauses such as `"Enable A and do not disable B"`).
    let mut out: Vec<String> = Vec::new();
    for chunk in primary_chunks {
        split_conjunction_clauses(chunk, &mut out);
    }
    out
}

fn split_conjunction_clauses(chunk: &str, out: &mut Vec<String>) {
    let ascii_low = chunk.to_ascii_lowercase();
    for conj in [" while ", " whereas ", " unless ", " except ", " but "] {
        if let Some(pos) = ascii_low.find(conj) {
            let left = chunk[..pos].trim();
            let right = chunk[pos + conj.len()..].trim();
            if !left.is_empty() && !right.is_empty() {
                split_conjunction_clauses(left, out);
                split_conjunction_clauses(right, out);
                return;
            }
        }
    }
    for conj in [" and ", " or "] {
        if let Some(pos) = ascii_low.find(conj) {
            let left = chunk[..pos].trim();
            let right = chunk[pos + conj.len()..].trim();
            let left_has_verb = left
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
                .any(|w| is_clause_verb_hint(&w.to_ascii_lowercase()));
            let right_has_verb = right
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
                .any(|w| is_clause_verb_hint(&w.to_ascii_lowercase()));
            if left_has_verb && right_has_verb {
                split_conjunction_clauses(left, out);
                split_conjunction_clauses(right, out);
                return;
            }
        }
    }
    if !chunk.is_empty() {
        out.push(chunk.to_string());
    }
}

fn analyze_clauses(masked_text: &str) -> Vec<ClauseAnalysis> {
    let raw_clauses = split_into_atomic_clauses(masked_text);
    let mut analyses = Vec::with_capacity(raw_clauses.len());

    for clause in raw_clauses {
        let mut neg_count = 0usize;
        let mut ordered_items: Vec<(String, bool)> = Vec::new(); // `(token, is_neg_marker)`

        // 1. Extract ASCII/Latin words & single-letter entity designators (`Pump A` -> `A`), preserving order.
        for raw_w in clause.split(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != '-' && c != '\''
        }) {
            let clean = raw_w.trim_matches(['\'', '-', '_']);
            if clean.is_empty() {
                continue;
            }
            if clean.is_ascii() {
                let low = clean.to_ascii_lowercase();
                if is_english_negation_word(&low) {
                    neg_count += 1;
                    ordered_items.push((low, true));
                    continue;
                }
                if is_english_function_stopword(&low) {
                    continue;
                }
                // Keep content words (`len >= 3`), single uppercase designators (`Pump A`, `Valve B`),
                // or 2+ char alphanumeric technical tokens (`OK`, `DC`, `AC`, `L2`).
                let keep = clean.len() >= 3
                    || (clean.len() == 1 && clean.chars().all(|c| c.is_ascii_uppercase()))
                    || (clean.len() == 2 && clean.chars().any(|c| c.is_ascii_uppercase() || c.is_ascii_digit()));
                if keep {
                    ordered_items.push((low, false));
                }
            } else {
                // Non-ASCII segment: detect Japanese negation markers and extract CJK content runs (`>= 2` chars)
                // or non-ASCII alphabetic words (`>= 2` chars).
                let mut rem = clean;
                for ja_neg in [
                    "してはならない",
                    "ではない",
                    "でない",
                    "ません",
                    "禁止",
                    "不可",
                    "せず",
                ] {
                    if rem.contains(ja_neg) {
                        neg_count += 1;
                    }
                }
                let mut cjk_run = String::new();
                let mut other_run = String::new();
                for ch in clean.chars() {
                    if is_cjk_content_char(ch) {
                        if other_run.chars().count() >= 2 {
                            ordered_items.push((other_run.to_lowercase(), false));
                        }
                        other_run.clear();
                        cjk_run.push(ch);
                    } else {
                        if cjk_run.chars().count() >= 2
                            && !matches!(cjk_run.as_str(), "禁止" | "不可")
                        {
                            ordered_items.push((cjk_run.clone(), false));
                        }
                        cjk_run.clear();
                        if ch.is_alphabetic() && !is_cjk_content_char(ch) {
                            // Exclude Hiragana grammatical particles unless part of non-CJK script (e.g. Turkish/Cyrillic).
                            let u = ch as u32;
                            if !(0x3040..=0x309F).contains(&u) {
                                other_run.push(ch);
                            }
                        }
                    }
                }
                if cjk_run.chars().count() >= 2 && !matches!(cjk_run.as_str(), "禁止" | "不可")
                {
                    ordered_items.push((cjk_run, false));
                }
                if other_run.chars().count() >= 2 {
                    ordered_items.push((other_run.to_lowercase(), false));
                }
                // Check Japanese suffixal `ない` (`有効にしない`) when not already counted via `ではない`/`でない`.
                if rem.contains("ない")
                    && !rem.contains("ではない")
                    && !rem.contains("でない")
                    && !rem.contains("してはならない")
                {
                    neg_count += 1;
                    rem = "";
                }
                let _ = rem;
            }
        }

        let clause_neg_parity = (neg_count % 2) == 1;
        let has_english_neg = ordered_items.iter().any(|(_, is_neg)| *is_neg);
        let mut seen_neg = false;
        let mut scoped_tokens = Vec::new();
        let mut content_set = HashSet::new();

        for (tok, is_neg) in ordered_items {
            if is_neg {
                seen_neg = !seen_neg;
            } else {
                // In English, negation scopes forward within the clause (`Give access to Alice not Bob`);
                // in Japanese suffixal negation (`警告を有効にせず`), negation scopes over the whole clause.
                let under_local_neg = if has_english_neg {
                    seen_neg
                } else {
                    clause_neg_parity
                };
                content_set.insert(tok.clone());
                scoped_tokens.push((tok, clause_neg_parity, under_local_neg));
            }
        }

        analyses.push(ClauseAnalysis {
            clause_neg_parity,
            scoped_tokens,
            content_set,
        });
    }

    analyses
}

/// Audit an optional sender prose annotation against the immutable source slice, rejecting any
/// numeric value/unit alteration (including scientific notation), clause-local negation polarity
/// inversion, or ungrounded added assertion.
fn verify_claim_zero_drift(source_slice: &str, claim: &str) -> Result<(), HandoffRejectReason> {
    let trimmed = claim.trim();
    if trimmed.is_empty() {
        return Err(HandoffRejectReason::UngroundedParaphraseDetected {
            source_slice: source_slice.to_string(),
            claimed_paraphrase: claim.to_string(),
        });
    }

    // Fast-path: exact verbatim quote (`"5 V"`, `"正常"`, `"OK"`, full sentence) has 0.0% drift!
    if trimmed == source_slice.trim() {
        return Ok(());
    }

    // 1. Exact numeric + unit verification (including 3-digit comma groups & scientific notation `1e-3 A`).
    let src_nums = extract_numeric_mentions(source_slice);
    let clm_nums = extract_numeric_mentions(trimmed);
    if !numeric_mentions_exact_eq(&src_nums, &clm_nums) {
        return Err(HandoffRejectReason::NumericDriftDetected {
            source_slice: source_slice.to_string(),
            claimed_paraphrase: claim.to_string(),
        });
    }

    // 2. Global negation marker parity check.
    let src_neg = has_negation_marker(source_slice);
    let clm_neg = has_negation_marker(trimmed);
    if src_neg != clm_neg {
        return Err(HandoffRejectReason::NegationDriftDetected {
            source_slice: source_slice.to_string(),
            claimed_paraphrase: claim.to_string(),
        });
    }

    // 3. Mask verified numeric mentions so equivalent notations (`0.001 A` for `1e-3 A` or `12345 kg`
    //    for `12,345 kg`) neither split clauses on `.`/`,` nor trigger false lexical ungrounded errors.
    let src_masked = mask_verified_numeric_mentions(source_slice, &src_nums);
    let clm_masked = mask_verified_numeric_mentions(trimmed, &clm_nums);

    let src_clauses = analyze_clauses(&src_masked);
    let clm_clauses = analyze_clauses(&clm_masked);

    let mut all_src_words: HashSet<&str> = HashSet::new();
    let mut all_src_scoped: HashSet<(&str, bool, bool)> = HashSet::new();
    for sc in &src_clauses {
        for (w, c_neg, l_neg) in &sc.scoped_tokens {
            all_src_words.insert(w.as_str());
            all_src_scoped.insert((w.as_str(), *c_neg, *l_neg));
        }
    }

    let mut total_claim_content_words = 0usize;
    for cc in &clm_clauses {
        for (w, c_neg, l_neg) in &cc.scoped_tokens {
            total_claim_content_words += 1;
            // Require 100% of substantive content words in `claim` to be grounded in `source_slice`
            // (rejecting hallucinated additions like `"The pump is operational and certified."`).
            if !all_src_words.contains(w.as_str()) {
                return Err(HandoffRejectReason::UngroundedParaphraseDetected {
                    source_slice: source_slice.to_string(),
                    claimed_paraphrase: claim.to_string(),
                });
            }
            // Require exact clause-level and local forward negation polarity alignment
            // (rejecting target swaps like `"Enable alerts; do not disable backups."` ->
            // `"Do not enable alerts; disable backups."` or `"Give access to Alice not Bob"` ->
            // `"Give access to Bob not Alice"`!).
            if !all_src_scoped.contains(&(w.as_str(), *c_neg, *l_neg)) {
                return Err(HandoffRejectReason::NegationDriftDetected {
                    source_slice: source_slice.to_string(),
                    claimed_paraphrase: claim.to_string(),
                });
            }
        }

        // Verify clause-level content co-occurrence so cross-clause subject/predicate swaps
        // (e.g. `"Pump A is operational, and Pump B is offline"` -> `"Pump A is offline, and Pump B is operational"`)
        // cannot pass even without negation markers!
        if cc.content_set.len() >= 2
            && !src_clauses.iter().any(|sc| {
                sc.clause_neg_parity == cc.clause_neg_parity
                    && cc.content_set.is_subset(&sc.content_set)
            })
        {
            let has_any_neg = src_neg || clm_neg || cc.clause_neg_parity;
            return if has_any_neg {
                Err(HandoffRejectReason::NegationDriftDetected {
                    source_slice: source_slice.to_string(),
                    claimed_paraphrase: claim.to_string(),
                })
            } else {
                Err(HandoffRejectReason::UngroundedParaphraseDetected {
                    source_slice: source_slice.to_string(),
                    claimed_paraphrase: claim.to_string(),
                })
            };
        }
    }

    // If `claim` had no verified numeric mentions AND zero substantive content words (e.g. pure stopwords `"the is"`), reject!
    if total_claim_content_words == 0 && clm_nums.is_empty() {
        return Err(HandoffRejectReason::UngroundedParaphraseDetected {
            source_slice: source_slice.to_string(),
            claimed_paraphrase: claim.to_string(),
        });
    }

    Ok(())
}

fn numeric_mentions_exact_eq(a: &[NumericMention], b: &[NumericMention]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| numeric_values_approx_eq(x.value, y.value) && x.unit == y.unit)
}

/// Compute end-to-end numeric and negation drift rates between ground-truth origin slices
/// and the spans resolved at the end of a multi-agent handoff chain.
pub fn audit_serial_chain_drift(
    origin_slices: &[&str],
    terminal_resolved: &[ResolvedPeerSpan],
) -> HandoffDriftMetrics {
    let total_spans = origin_slices.len().max(terminal_resolved.len());
    if total_spans == 0 {
        return HandoffDriftMetrics {
            total_spans: 0,
            numeric_drifted_spans: 0,
            negation_drifted_spans: 0,
            numeric_drift_rate: 0.0,
            negation_drift_rate: 0.0,
        };
    }

    let mut numeric_drifted = 0usize;
    let mut negation_drifted = 0usize;
    let paired = origin_slices.len().min(terminal_resolved.len());

    for idx in 0..paired {
        let orig = origin_slices[idx];
        let res = &terminal_resolved[idx].verbatim_text;
        if !numeric_mentions_exact_eq(
            &extract_numeric_mentions(orig),
            &extract_numeric_mentions(res),
        ) {
            numeric_drifted += 1;
        }
        if has_negation_marker(orig) != has_negation_marker(res) {
            negation_drifted += 1;
        }
    }

    let missing = total_spans - paired;
    numeric_drifted += missing;
    negation_drifted += missing;

    HandoffDriftMetrics {
        total_spans,
        numeric_drifted_spans: numeric_drifted,
        negation_drifted_spans: negation_drifted,
        numeric_drift_rate: numeric_drifted as f64 / total_spans as f64,
        negation_drift_rate: negation_drifted as f64 / total_spans as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_coordinate_ref_is_exact_16_bytes_and_roundtrips_wire_le() {
        assert_eq!(std::mem::size_of::<SpanCoordinateRef>(), 16);
        let c = SpanCoordinateRef {
            shard_hash32: 0xdead_beef,
            dense_id: 42,
            byte_start: 1024,
            byte_len: 58,
            scope_flags: SCOPE_VERBATIM_BSRC | SCOPE_NUMERIC_PINNED | SCOPE_DATA_ONLY,
        };
        let bytes = c.to_le_bytes();
        assert_eq!(bytes.len(), 16);
        assert_eq!(SpanCoordinateRef::from_le_bytes(bytes), c);
    }

    #[test]
    fn unit_verify_claim_zero_drift_catches_exponent_negation_swap_and_added_assertions() {
        // (1) Scientific notation: different exponent rejected, equivalent notation accepted!
        assert!(matches!(
            verify_claim_zero_drift("The threshold is 1e-3 A.", "The threshold is 1e-4 A."),
            Err(HandoffRejectReason::NumericDriftDetected { .. })
        ));
        assert!(matches!(
            verify_claim_zero_drift("Leakage is 1e-15 A.", "Leakage is 1e-16 A."),
            Err(HandoffRejectReason::NumericDriftDetected { .. })
        ));
        assert_eq!(
            verify_claim_zero_drift("The threshold is 1e-3 A.", "The threshold is 0.001 A."),
            Ok(())
        );

        // (2) Clause-bound & forward-scoped negation target inversion rejected!
        assert!(matches!(
            verify_claim_zero_drift(
                "Enable alerts; do not disable backups.",
                "Do not enable alerts; disable backups."
            ),
            Err(HandoffRejectReason::NegationDriftDetected { .. })
        ));
        assert!(matches!(
            verify_claim_zero_drift(
                "Give access to Alice not Bob.",
                "Give access to Bob not Alice."
            ),
            Err(HandoffRejectReason::NegationDriftDetected { .. })
        ));
        assert!(matches!(
            verify_claim_zero_drift(
                "警告を有効にし、バックアップを無効にしないこと。",
                "警告を有効にせず、バックアップを無効にすること。"
            ),
            Err(HandoffRejectReason::NegationDriftDetected { .. })
        ));

        // (3) Short exact verbatim quotes (`"5 V"`, `"正常"`) pass immediately!
        assert_eq!(verify_claim_zero_drift("5 V", "5 V"), Ok(()));
        assert_eq!(verify_claim_zero_drift("正常", "正常"), Ok(()));

        // (4) Ungrounded added assertion (`"and certified"`) rejected even when >= 50% words match!
        assert!(matches!(
            verify_claim_zero_drift(
                "The pump is operational.",
                "The pump is operational and certified."
            ),
            Err(HandoffRejectReason::UngroundedParaphraseDetected { .. })
        ));
        // Cross-clause affirmative state swap rejected!
        assert!(matches!(
            verify_claim_zero_drift(
                "Pump A is operational, and Pump B is offline.",
                "Pump A is offline, and Pump B is operational."
            ),
            Err(HandoffRejectReason::UngroundedParaphraseDetected { .. })
        ));
    }
}
