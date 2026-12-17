//! `.widx v1` immutable sidecar binary index format reader, writer, and integrity verifier.
//!
//! Layout (all little-endian, 4 KiB aligned sections):
//! - Header (4096 B): magic "WIDX", version=1, flags, total_file_bytes, created_unix_sec,
//!   rabitq_seed, counts, header_sha256 (of bytes 104..4096), section_table[16] * 32 B
//! - Section 1: SHARD_TABLE
//! - Section 2: EXPERT_OFFSET_DIR + STATIC_TENSOR_DIR
//! - Section 3: ENGRAM_HASH_META
//! - Section 4: RABITQ_EMBED_BLOCK
//! - Section 5: RABITQ_HEAD_BLOCK
//! - Section 6: RABITQ_EXPERT_PROTO_BLOCK
//! - Tail (32 B): full-file SHA-256 over [0..total_file_bytes - 32).

use crate::engram::EngramHashMeta;
use crate::rabitq::RaBitQIvfBlock;
use crate::sha256::{prefix_u64, sha256_bytes, sha256_file_prefix, to_hex};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

pub const WIDX_MAGIC: &[u8; 4] = b"WIDX";
pub const WIDX_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const ALIGN_SIZE: usize = 4096;
pub const MAX_SECTIONS: usize = 16;

pub const SEC_SHARD_TABLE: u32 = 1;
pub const SEC_EXPERT_OFFSET_DIR: u32 = 2;
pub const SEC_ENGRAM_HASH_META: u32 = 3;
pub const SEC_RABITQ_EMBED: u32 = 4;
pub const SEC_RABITQ_HEAD: u32 = 5;
pub const SEC_RABITQ_EXPERT_PROTO: u32 = 6;
pub const SEC_STATIC_TENSOR_DIR: u32 = 7;

#[derive(Debug, Clone, Copy, Default)]
pub struct SectionEntry {
    pub section_id: u32,
    pub flags: u32,
    pub offset: u64,
    pub len: u64,
    pub sha256_prefix: u64,
}

#[derive(Debug, Clone)]
pub struct WidxHeader {
    pub version: u16,
    pub flags: u16,
    pub total_file_bytes: u64,
    pub created_unix_sec: u64,
    pub rabitq_seed: u64,
    pub shard_count: u32,
    pub section_count: u32,
    pub embed_rows: u32,
    pub hidden_dim: u32,
    pub num_moe_layers: u32,
    pub experts_per_layer: u32,
    pub engram_l1_rows: u64,
    pub engram_l14_rows: u64,
    pub header_sha256: [u8; 32],
    pub sections: [SectionEntry; MAX_SECTIONS],
}

#[derive(Debug, Clone)]
pub struct ShardRecord {
    pub shard_id: u16,
    pub media_tier: u8, // 0=optane, 1=nvme, 2=ssd, 3=hdd
    pub file_size: u64,
    pub mtime_ns: u64,
    pub st_data_base: u64,
    pub sha256: [u8; 32],
    pub path: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertOffsetRecord {
    pub shard_id: u16,
    pub layer: u16,
    pub expert_id: u16,
    pub w1_w_off: u64,
    pub w1_w_len: u32,
    pub w1_s_off: u64,
    pub w1_s_len: u32,
    pub w2_w_off: u64,
    pub w2_w_len: u32,
    pub w2_s_off: u64,
    pub w2_s_len: u32,
    pub w3_w_off: u64,
    pub w3_w_len: u32,
    pub w3_s_off: u64,
    pub w3_s_len: u32,
    pub total_packed_bytes: u32,
}

pub const EXPERT_OFFSET_RECORD_BYTES: usize = 88;

#[derive(Debug, Clone)]
pub struct StaticTensorRecord {
    pub shard_id: u16,
    pub dtype_code: u8, // 0=BF16, 1=F32, 2=F8_E4M3, 3=F8_E8M0, 4=I8_FP4
    pub offset: u64,
    pub len: u64,
    pub rows: u64,
    pub cols: u64,
    pub name: String,
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

pub fn serialize_shard_table(shards: &[ShardRecord]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(shards.len() as u32).to_le_bytes());
    for s in shards {
        let pb = s.path.as_bytes();
        out.extend_from_slice(&s.shard_id.to_le_bytes());
        out.push(s.media_tier);
        out.push(0u8);
        out.extend_from_slice(&s.file_size.to_le_bytes());
        out.extend_from_slice(&s.mtime_ns.to_le_bytes());
        out.extend_from_slice(&s.st_data_base.to_le_bytes());
        out.extend_from_slice(&s.sha256);
        out.extend_from_slice(&(pb.len() as u16).to_le_bytes());
        out.extend_from_slice(pb);
    }
    out
}

pub fn deserialize_shard_table(buf: &[u8]) -> Result<Vec<ShardRecord>, String> {
    if buf.len() < 4 {
        return Err("shard table truncated".to_owned());
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 62 > buf.len() {
            return Err("shard entry truncated".to_owned());
        }
        let shard_id = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap());
        let media_tier = buf[pos + 2];
        let file_size = u64::from_le_bytes(buf[pos + 4..pos + 12].try_into().unwrap());
        let mtime_ns = u64::from_le_bytes(buf[pos + 12..pos + 20].try_into().unwrap());
        let st_data_base = u64::from_le_bytes(buf[pos + 20..pos + 28].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&buf[pos + 28..pos + 60]);
        let path_len = u16::from_le_bytes(buf[pos + 60..pos + 62].try_into().unwrap()) as usize;
        pos += 62;
        if pos + path_len > buf.len() {
            return Err("shard path truncated".to_owned());
        }
        let path = std::str::from_utf8(&buf[pos..pos + path_len])
            .map_err(|_| "invalid shard path utf8".to_owned())?
            .to_owned();
        pos += path_len;
        out.push(ShardRecord {
            shard_id,
            media_tier,
            file_size,
            mtime_ns,
            st_data_base,
            sha256,
            path,
        });
    }
    Ok(out)
}

pub fn serialize_expert_dir(entries: &[ExpertOffsetRecord]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + entries.len() * EXPERT_OFFSET_RECORD_BYTES);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e.shard_id.to_le_bytes());
        out.extend_from_slice(&e.layer.to_le_bytes());
        out.extend_from_slice(&e.expert_id.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&e.w1_w_off.to_le_bytes());
        out.extend_from_slice(&e.w1_w_len.to_le_bytes());
        out.extend_from_slice(&e.w1_s_off.to_le_bytes());
        out.extend_from_slice(&e.w1_s_len.to_le_bytes());
        out.extend_from_slice(&e.w2_w_off.to_le_bytes());
        out.extend_from_slice(&e.w2_w_len.to_le_bytes());
        out.extend_from_slice(&e.w2_s_off.to_le_bytes());
        out.extend_from_slice(&e.w2_s_len.to_le_bytes());
        out.extend_from_slice(&e.w3_w_off.to_le_bytes());
        out.extend_from_slice(&e.w3_w_len.to_le_bytes());
        out.extend_from_slice(&e.w3_s_off.to_le_bytes());
        out.extend_from_slice(&e.w3_s_len.to_le_bytes());
        out.extend_from_slice(&e.total_packed_bytes.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // pad to 88 B
    }
    out
}

pub fn deserialize_expert_dir(buf: &[u8]) -> Result<Vec<ExpertOffsetRecord>, String> {
    if buf.len() < 4 {
        return Err("expert dir truncated".to_owned());
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    if 4 + count * EXPERT_OFFSET_RECORD_BYTES > buf.len() {
        return Err("expert dir payload truncated".to_owned());
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = 4 + i * EXPERT_OFFSET_RECORD_BYTES;
        out.push(ExpertOffsetRecord {
            shard_id: u16::from_le_bytes(buf[p..p + 2].try_into().unwrap()),
            layer: u16::from_le_bytes(buf[p + 2..p + 4].try_into().unwrap()),
            expert_id: u16::from_le_bytes(buf[p + 4..p + 6].try_into().unwrap()),
            w1_w_off: u64::from_le_bytes(buf[p + 8..p + 16].try_into().unwrap()),
            w1_w_len: u32::from_le_bytes(buf[p + 16..p + 20].try_into().unwrap()),
            w1_s_off: u64::from_le_bytes(buf[p + 20..p + 28].try_into().unwrap()),
            w1_s_len: u32::from_le_bytes(buf[p + 28..p + 32].try_into().unwrap()),
            w2_w_off: u64::from_le_bytes(buf[p + 32..p + 40].try_into().unwrap()),
            w2_w_len: u32::from_le_bytes(buf[p + 40..p + 44].try_into().unwrap()),
            w2_s_off: u64::from_le_bytes(buf[p + 44..p + 52].try_into().unwrap()),
            w2_s_len: u32::from_le_bytes(buf[p + 52..p + 56].try_into().unwrap()),
            w3_w_off: u64::from_le_bytes(buf[p + 56..p + 64].try_into().unwrap()),
            w3_w_len: u32::from_le_bytes(buf[p + 64..p + 68].try_into().unwrap()),
            w3_s_off: u64::from_le_bytes(buf[p + 68..p + 76].try_into().unwrap()),
            w3_s_len: u32::from_le_bytes(buf[p + 76..p + 80].try_into().unwrap()),
            total_packed_bytes: u32::from_le_bytes(buf[p + 80..p + 84].try_into().unwrap()),
        });
    }
    Ok(out)
}

pub fn serialize_static_dir(entries: &[StaticTensorRecord]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        let nb = e.name.as_bytes();
        out.extend_from_slice(&e.shard_id.to_le_bytes());
        out.push(e.dtype_code);
        out.push(0u8);
        out.extend_from_slice(&e.offset.to_le_bytes());
        out.extend_from_slice(&e.len.to_le_bytes());
        out.extend_from_slice(&e.rows.to_le_bytes());
        out.extend_from_slice(&e.cols.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(nb);
    }
    out
}

pub fn deserialize_static_dir(buf: &[u8]) -> Result<Vec<StaticTensorRecord>, String> {
    if buf.len() < 4 {
        return Err("static dir truncated".to_owned());
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 38 > buf.len() {
            return Err("static record truncated".to_owned());
        }
        let shard_id = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap());
        let dtype_code = buf[pos + 2];
        let offset = u64::from_le_bytes(buf[pos + 4..pos + 12].try_into().unwrap());
        let len = u64::from_le_bytes(buf[pos + 12..pos + 20].try_into().unwrap());
        let rows = u64::from_le_bytes(buf[pos + 20..pos + 28].try_into().unwrap());
        let cols = u64::from_le_bytes(buf[pos + 28..pos + 36].try_into().unwrap());
        let name_len = u16::from_le_bytes(buf[pos + 36..pos + 38].try_into().unwrap()) as usize;
        pos += 38;
        if pos + name_len > buf.len() {
            return Err("static name truncated".to_owned());
        }
        let name = std::str::from_utf8(&buf[pos..pos + name_len])
            .map_err(|_| "invalid static tensor name utf8".to_owned())?
            .to_owned();
        pos += name_len;
        out.push(StaticTensorRecord {
            shard_id,
            dtype_code,
            offset,
            len,
            rows,
            cols,
            name,
        });
    }
    Ok(out)
}

pub struct WidxFile {
    pub header: WidxHeader,
    pub tail_sha256: [u8; 32],
    pub shards: Vec<ShardRecord>,
    pub experts: Vec<ExpertOffsetRecord>,
    pub statics: Vec<StaticTensorRecord>,
    pub engram_meta: Option<EngramHashMeta>,
    pub rabitq_embed: Option<RaBitQIvfBlock>,
    pub rabitq_head: Option<RaBitQIvfBlock>,
    pub rabitq_experts: Option<RaBitQIvfBlock>,
}

pub struct WidxBuilderPayload<'a> {
    pub created_unix_sec: u64,
    pub rabitq_seed: u64,
    pub embed_rows: u32,
    pub hidden_dim: u32,
    pub num_moe_layers: u32,
    pub experts_per_layer: u32,
    pub engram_l1_rows: u64,
    pub engram_l14_rows: u64,
    pub shards: &'a [ShardRecord],
    pub experts: &'a [ExpertOffsetRecord],
    pub statics: &'a [StaticTensorRecord],
    pub engram_meta: Option<&'a EngramHashMeta>,
    pub rabitq_embed: Option<&'a RaBitQIvfBlock>,
    pub rabitq_head: Option<&'a RaBitQIvfBlock>,
    pub rabitq_experts: Option<&'a RaBitQIvfBlock>,
}

impl WidxFile {
    pub fn write_to(path: &Path, p: &WidxBuilderPayload<'_>) -> io::Result<[u8; 32]> {
        let mut raw_sections: Vec<(u32, Vec<u8>)> = Vec::new();
        raw_sections.push((SEC_SHARD_TABLE, serialize_shard_table(p.shards)));
        raw_sections.push((SEC_EXPERT_OFFSET_DIR, serialize_expert_dir(p.experts)));
        raw_sections.push((SEC_STATIC_TENSOR_DIR, serialize_static_dir(p.statics)));
        let mut flags = 0u16;
        if let Some(em) = p.engram_meta {
            flags |= 1 << 3;
            raw_sections.push((SEC_ENGRAM_HASH_META, em.serialize()));
        }
        if let Some(rb) = p.rabitq_embed {
            flags |= 1 << 0;
            raw_sections.push((SEC_RABITQ_EMBED, rb.serialize()));
        }
        if let Some(rb) = p.rabitq_head {
            flags |= 1 << 1;
            raw_sections.push((SEC_RABITQ_HEAD, rb.serialize()));
        }
        if let Some(rb) = p.rabitq_experts {
            flags |= 1 << 2;
            raw_sections.push((SEC_RABITQ_EXPERT_PROTO, rb.serialize()));
        }

        let mut entries = [SectionEntry::default(); MAX_SECTIONS];
        let mut cur_off = HEADER_SIZE as u64;
        for (idx, (sec_id, data)) in raw_sections.iter().enumerate() {
            let digest = sha256_bytes(data);
            entries[idx] = SectionEntry {
                section_id: *sec_id,
                flags: 0,
                offset: cur_off,
                len: data.len() as u64,
                sha256_prefix: prefix_u64(&digest),
            };
            cur_off = align_up((cur_off as usize) + data.len(), ALIGN_SIZE) as u64;
        }
        let total_file_bytes = cur_off + 32;

        let mut hdr = vec![0u8; HEADER_SIZE];
        hdr[0..4].copy_from_slice(WIDX_MAGIC);
        hdr[4..6].copy_from_slice(&WIDX_VERSION.to_le_bytes());
        hdr[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr[8..16].copy_from_slice(&total_file_bytes.to_le_bytes());
        hdr[16..24].copy_from_slice(&p.created_unix_sec.to_le_bytes());
        hdr[24..32].copy_from_slice(&p.rabitq_seed.to_le_bytes());
        hdr[32..36].copy_from_slice(&(p.shards.len() as u32).to_le_bytes());
        hdr[36..40].copy_from_slice(&(raw_sections.len() as u32).to_le_bytes());
        hdr[40..44].copy_from_slice(&p.embed_rows.to_le_bytes());
        hdr[44..48].copy_from_slice(&p.hidden_dim.to_le_bytes());
        hdr[48..52].copy_from_slice(&p.num_moe_layers.to_le_bytes());
        hdr[52..56].copy_from_slice(&p.experts_per_layer.to_le_bytes());
        hdr[56..64].copy_from_slice(&p.engram_l1_rows.to_le_bytes());
        hdr[64..72].copy_from_slice(&p.engram_l14_rows.to_le_bytes());

        for (i, e) in entries.iter().enumerate() {
            let base = 104 + i * 32;
            hdr[base..base + 4].copy_from_slice(&e.section_id.to_le_bytes());
            hdr[base + 4..base + 8].copy_from_slice(&e.flags.to_le_bytes());
            hdr[base + 8..base + 16].copy_from_slice(&e.offset.to_le_bytes());
            hdr[base + 16..base + 24].copy_from_slice(&e.len.to_le_bytes());
            hdr[base + 24..base + 32].copy_from_slice(&e.sha256_prefix.to_le_bytes());
        }
        let hdr_sha = sha256_bytes(&hdr[104..HEADER_SIZE]);
        hdr[72..104].copy_from_slice(&hdr_sha);

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = File::create(path)?;
        let mut full_hash = crate::sha256::Sha256::new();
        f.write_all(&hdr)?;
        full_hash.update(&hdr);

        let zero_pad = vec![0u8; ALIGN_SIZE];
        for (_sec_id, data) in &raw_sections {
            f.write_all(data)?;
            full_hash.update(data);
            let padded = align_up(data.len(), ALIGN_SIZE) - data.len();
            if padded > 0 {
                f.write_all(&zero_pad[..padded])?;
                full_hash.update(&zero_pad[..padded]);
            }
        }
        let tail_sha = full_hash.finalize();
        f.write_all(&tail_sha)?;
        f.flush()?;
        Ok(tail_sha)
    }

    pub fn open_and_verify(path: &Path, verify_tail_sha: bool) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        let file_len = f.metadata().map_err(|e| e.to_string())?.len();
        if file_len < (HEADER_SIZE as u64) + 32 {
            return Err("widx file smaller than header+tail".to_owned());
        }

        let mut hdr = vec![0u8; HEADER_SIZE];
        f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        if &hdr[0..4] != WIDX_MAGIC {
            return Err("invalid WIDX magic".to_owned());
        }
        let version = u16::from_le_bytes(hdr[4..6].try_into().unwrap());
        if version != WIDX_VERSION {
            return Err(format!("unsupported WIDX version {}", version));
        }
        let flags = u16::from_le_bytes(hdr[6..8].try_into().unwrap());
        let total_file_bytes = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if total_file_bytes != file_len {
            return Err(format!(
                "file size mismatch: header={} actual={}",
                total_file_bytes, file_len
            ));
        }
        let mut header_sha256 = [0u8; 32];
        header_sha256.copy_from_slice(&hdr[72..104]);
        let computed_hdr_sha = sha256_bytes(&hdr[104..HEADER_SIZE]);
        if computed_hdr_sha != header_sha256 {
            return Err("header SHA-256 mismatch (corrupted header)".to_owned());
        }

        let mut sections = [SectionEntry::default(); MAX_SECTIONS];
        for i in 0..MAX_SECTIONS {
            let base = 104 + i * 32;
            sections[i] = SectionEntry {
                section_id: u32::from_le_bytes(hdr[base..base + 4].try_into().unwrap()),
                flags: u32::from_le_bytes(hdr[base + 4..base + 8].try_into().unwrap()),
                offset: u64::from_le_bytes(hdr[base + 8..base + 16].try_into().unwrap()),
                len: u64::from_le_bytes(hdr[base + 16..base + 24].try_into().unwrap()),
                sha256_prefix: u64::from_le_bytes(hdr[base + 24..base + 32].try_into().unwrap()),
            };
        }

        let mut tail_sha256 = [0u8; 32];
        f.seek(SeekFrom::Start(file_len - 32)).map_err(|e| e.to_string())?;
        f.read_exact(&mut tail_sha256).map_err(|e| e.to_string())?;

        if verify_tail_sha {
            let actual = sha256_file_prefix(path, Some(file_len - 32))
                .map_err(|e| format!("tail sha256 failed: {}", e))?;
            if actual != tail_sha256 {
                return Err(format!(
                    "tail SHA-256 mismatch: expected {} got {}",
                    to_hex(&tail_sha256),
                    to_hex(&actual)
                ));
            }
        }

        let header = WidxHeader {
            version,
            flags,
            total_file_bytes,
            created_unix_sec: u64::from_le_bytes(hdr[16..24].try_into().unwrap()),
            rabitq_seed: u64::from_le_bytes(hdr[24..32].try_into().unwrap()),
            shard_count: u32::from_le_bytes(hdr[32..36].try_into().unwrap()),
            section_count: u32::from_le_bytes(hdr[36..40].try_into().unwrap()),
            embed_rows: u32::from_le_bytes(hdr[40..44].try_into().unwrap()),
            hidden_dim: u32::from_le_bytes(hdr[44..48].try_into().unwrap()),
            num_moe_layers: u32::from_le_bytes(hdr[48..52].try_into().unwrap()),
            experts_per_layer: u32::from_le_bytes(hdr[52..56].try_into().unwrap()),
            engram_l1_rows: u64::from_le_bytes(hdr[56..64].try_into().unwrap()),
            engram_l14_rows: u64::from_le_bytes(hdr[64..72].try_into().unwrap()),
            header_sha256,
            sections,
        };

        let mut shards = Vec::new();
        let mut experts = Vec::new();
        let mut statics = Vec::new();
        let mut engram_meta = None;
        let mut rabitq_embed = None;
        let mut rabitq_head = None;
        let mut rabitq_experts = None;

        for s in &sections[..(header.section_count as usize).min(MAX_SECTIONS)] {
            if s.section_id == 0 || s.len == 0 {
                continue;
            }
            let end = s
                .offset
                .checked_add(s.len)
                .ok_or_else(|| format!("section {} offset+len overflow", s.section_id))?;
            if end > file_len - 32 {
                return Err(format!("section {} out of bounds", s.section_id));
            }
            let mut buf = vec![0u8; s.len as usize];
            f.seek(SeekFrom::Start(s.offset)).map_err(|e| e.to_string())?;
            f.read_exact(&mut buf).map_err(|e| e.to_string())?;
            let got_prefix = prefix_u64(&sha256_bytes(&buf));
            if got_prefix != s.sha256_prefix {
                return Err(format!("section {} SHA-256 prefix mismatch", s.section_id));
            }
            match s.section_id {
                SEC_SHARD_TABLE => shards = deserialize_shard_table(&buf)?,
                SEC_EXPERT_OFFSET_DIR => experts = deserialize_expert_dir(&buf)?,
                SEC_STATIC_TENSOR_DIR => statics = deserialize_static_dir(&buf)?,
                SEC_ENGRAM_HASH_META => engram_meta = Some(EngramHashMeta::deserialize(&buf)?),
                SEC_RABITQ_EMBED => rabitq_embed = Some(RaBitQIvfBlock::deserialize(&buf)?),
                SEC_RABITQ_HEAD => rabitq_head = Some(RaBitQIvfBlock::deserialize(&buf)?),
                SEC_RABITQ_EXPERT_PROTO => rabitq_experts = Some(RaBitQIvfBlock::deserialize(&buf)?),
                _ => {}
            }
        }

        Ok(Self {
            header,
            tail_sha256,
            shards,
            experts,
            statics,
            engram_meta,
            rabitq_embed,
            rabitq_head,
            rabitq_experts,
        })
    }

    /// Verify every shard's live `(file_size, mtime_ns)` on disk (hard error on drift).
    pub fn verify_shards_stat(&self) -> Result<(), String> {
        for s in &self.shards {
            let meta = std::fs::metadata(&s.path)
                .map_err(|e| format!("shard {} ({}): {}", s.shard_id, s.path, e))?;
            let actual_size = meta.len();
            let actual_mtime_ns =
                (meta.mtime() as u64).wrapping_mul(1_000_000_000).wrapping_add(meta.mtime_nsec() as u64);
            if actual_size != s.file_size {
                return Err(format!(
                    "shard {} size drift: expected {} got {}",
                    s.path, s.file_size, actual_size
                ));
            }
            if s.mtime_ns != 0 && actual_mtime_ns != s.mtime_ns {
                return Err(format!(
                    "shard {} mtime drift: expected {} got {}",
                    s.path, s.mtime_ns, actual_mtime_ns
                ));
            }
        }
        Ok(())
    }

    pub fn find_static(&self, name: &str) -> Option<&StaticTensorRecord> {
        self.statics.iter().find(|r| r.name == name)
    }

    pub fn find_shard(&self, shard_id: u16) -> Option<&ShardRecord> {
        self.shards.iter().find(|s| s.shard_id == shard_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rabitq::{RaBitQEntry, RABITQ_DIM};

    #[test]
    fn test_widx_roundtrip_and_corruption_detection() {
        let tmp = std::env::temp_dir().join("widx_test_roundtrip.widx");
        let shards = vec![ShardRecord {
            shard_id: 2,
            media_tier: 2,
            file_size: 1024,
            mtime_ns: 0,
            st_data_base: 128,
            sha256: [7u8; 32],
            path: "/tmp/fake.safetensors".to_owned(),
        }];
        let experts = vec![ExpertOffsetRecord {
            shard_id: 3,
            layer: 0,
            expert_id: 0,
            w1_w_off: 100,
            w1_w_len: 1000,
            w1_s_off: 1100,
            w1_s_len: 100,
            w2_w_off: 1200,
            w2_w_len: 1000,
            w2_s_off: 2200,
            w2_s_len: 100,
            w3_w_off: 2300,
            w3_w_len: 1000,
            w3_s_off: 3300,
            w3_s_len: 100,
            total_packed_bytes: 3300,
        }];
        let statics = vec![StaticTensorRecord {
            shard_id: 2,
            dtype_code: 0,
            offset: 128,
            len: 20480,
            rows: 2,
            cols: 5120,
            name: "embed.weight".to_owned(),
        }];
        let zero = vec![0.0f32; RABITQ_DIM];
        let mut x = vec![0.0f32; RABITQ_DIM];
        x[0] = 1.0;
        let rb = RaBitQIvfBlock {
            nlist: 1,
            dim: RABITQ_DIM,
            seed: 42,
            centroids: zero.clone(),
            list_offsets: vec![0, 1],
            entries: vec![RaBitQEntry::encode(0, &x, &zero, 42)],
        };
        let payload = WidxBuilderPayload {
            created_unix_sec: 1700000000,
            rabitq_seed: 42,
            embed_rows: 1,
            hidden_dim: RABITQ_DIM as u32,
            num_moe_layers: 8,
            experts_per_layer: 384,
            engram_l1_rows: 384006168,
            engram_l14_rows: 384016682,
            shards: &shards,
            experts: &experts,
            statics: &statics,
            engram_meta: None,
            rabitq_embed: Some(&rb),
            rabitq_head: None,
            rabitq_experts: None,
        };

        WidxFile::write_to(&tmp, &payload).unwrap();
        let loaded = WidxFile::open_and_verify(&tmp, true).unwrap();
        assert_eq!(loaded.shards.len(), 1);
        assert_eq!(loaded.experts.len(), 1);
        assert_eq!(loaded.statics.len(), 1);
        assert!(loaded.rabitq_embed.is_some());

        // Flip 1 bit in payload -> MUST fail SHA-256 verification
        let mut data = std::fs::read(&tmp).unwrap();
        data[HEADER_SIZE + 5] ^= 0x01;
        std::fs::write(&tmp, &data).unwrap();
        assert!(WidxFile::open_and_verify(&tmp, true).is_err());
        let _ = std::fs::remove_file(&tmp);
    }
}
