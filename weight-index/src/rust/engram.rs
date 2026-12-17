//! Deterministic Engram N-gram hashing (DeepSeek-V4.1-Flash L1 & L14), fused 264-byte L1 RAM +
//! L2 Optane/NVMe cache, and elevator-sorted HDD batch pread.

use crate::io_telemetry::{advise_dontneed, advise_random, IoCounter};
use crate::slru::SlruCache;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const ENGRAM_MAX_NGRAM: usize = 4;
pub const ENGRAM_N_HEADS: usize = 8;
pub const ENGRAM_COLS: usize = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_N_HEADS; // 24
pub const ENGRAM_WEIGHT_WIDTH: usize = 256; // 256 B FP8 E4M3
pub const ENGRAM_SCALE_WIDTH: usize = 8; // 8 B FP8 E8M0
pub const ENGRAM_FUSED_ROW_BYTES: usize = ENGRAM_WEIGHT_WIDTH + ENGRAM_SCALE_WIDTH; // 264 B

#[derive(Debug, Clone)]
pub struct EngramLayerMeta {
    pub layer_id: u32,
    pub shard_id: u16,
    pub num_embeddings: u64,
    pub primes: [u64; ENGRAM_COLS],
    pub offsets: [u64; ENGRAM_COLS],
    pub mults: [i64; ENGRAM_MAX_NGRAM],
    pub weight_base_off: u64,
    pub scale_base_off: u64,
}

#[derive(Debug, Clone)]
pub struct EngramHashMeta {
    pub compressed_vocab_size: u32,
    pub pad_compressed_id: u32,
    pub token_map: Vec<u32>, // [129280]
    pub layer1: EngramLayerMeta,
    pub layer14: EngramLayerMeta,
}

impl EngramHashMeta {
    pub fn layer(&self, layer_id: u32) -> Result<&EngramLayerMeta, String> {
        match layer_id {
            1 => Ok(&self.layer1),
            14 => Ok(&self.layer14),
            _ => Err(format!("unsupported engram layer_id {} (expected 1 or 14)", layer_id)),
        }
    }

    /// Compute exact 24 Engram row IDs for each position in `token_ids` (bit-exact with reference/engram.py).
    /// If `salt_shift` is true, applies anti-Potemkin Control #3: `(row - offset + prime/2) % prime + offset`.
    pub fn hash_sequence(
        &self,
        token_ids: &[u32],
        layer_id: u32,
        salt_shift: bool,
    ) -> Result<Vec<[u64; ENGRAM_COLS]>, String> {
        let lm = self.layer(layer_id)?;
        let seq_len = token_ids.len();
        let mut compressed = Vec::with_capacity(seq_len);
        for &tid in token_ids {
            let idx = tid as usize;
            if idx >= self.token_map.len() {
                return Err(format!("token_id {} out of range ({})", tid, self.token_map.len()));
            }
            compressed.push(self.token_map[idx] as i64);
        }
        let pad = self.pad_compressed_id as i64;
        let mut out = Vec::with_capacity(seq_len);

        for pos in 0..seq_len {
            let mut toks = [pad; ENGRAM_MAX_NGRAM];
            for shift in 0..ENGRAM_MAX_NGRAM {
                if pos >= shift {
                    toks[shift] = compressed[pos - shift];
                }
            }
            let mut prods = [0i64; ENGRAM_MAX_NGRAM];
            for s in 0..ENGRAM_MAX_NGRAM {
                prods[s] = toks[s].wrapping_mul(lm.mults[s]);
            }
            let mut rolling = prods[0];
            let mut row_ids = [0u64; ENGRAM_COLS];
            for ng in 1..ENGRAM_MAX_NGRAM {
                rolling ^= prods[ng];
                let col_base = (ng - 1) * ENGRAM_N_HEADS;
                for h in 0..ENGRAM_N_HEADS {
                    let col = col_base + h;
                    let prime = lm.primes[col] as i64;
                    // Python/PyTorch `%` for positive prime returns non-negative remainder in [0, prime-1]
                    let rem = rolling.rem_euclid(prime) as u64;
                    let mut id = rem + lm.offsets[col];
                    if salt_shift {
                        let p = lm.primes[col];
                        id = (rem + p / 2) % p + lm.offsets[col];
                    }
                    row_ids[col] = id;
                }
            }
            out.push(row_ids);
        }
        Ok(out)
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(560 * 1024);
        out.extend_from_slice(&self.compressed_vocab_size.to_le_bytes());
        out.extend_from_slice(&self.pad_compressed_id.to_le_bytes());
        out.extend_from_slice(&(self.token_map.len() as u32).to_le_bytes());
        for &v in &self.token_map {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for lm in [&self.layer1, &self.layer14] {
            out.extend_from_slice(&lm.layer_id.to_le_bytes());
            out.extend_from_slice(&lm.shard_id.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&lm.num_embeddings.to_le_bytes());
            for &p in &lm.primes {
                out.extend_from_slice(&p.to_le_bytes());
            }
            for &o in &lm.offsets {
                out.extend_from_slice(&o.to_le_bytes());
            }
            for &m in &lm.mults {
                out.extend_from_slice(&m.to_le_bytes());
            }
            out.extend_from_slice(&lm.weight_base_off.to_le_bytes());
            out.extend_from_slice(&lm.scale_base_off.to_le_bytes());
        }
        out
    }

    pub fn deserialize(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 12 {
            return Err("EngramHashMeta truncated".to_owned());
        }
        let compressed_vocab_size = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let pad_compressed_id = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let map_len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let mut pos = 12usize;
        if pos + map_len * 4 > buf.len() {
            return Err("EngramHashMeta token_map truncated".to_owned());
        }
        let mut token_map = Vec::with_capacity(map_len);
        for chunk in buf[pos..pos + map_len * 4].chunks_exact(4) {
            token_map.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        pos += map_len * 4;

        let mut layers = Vec::with_capacity(2);
        let layer_size = 4 + 2 + 2 + 8 + ENGRAM_COLS * 8 * 2 + ENGRAM_MAX_NGRAM * 8 + 16;
        for _ in 0..2 {
            if pos + layer_size > buf.len() {
                return Err("EngramHashMeta layer truncated".to_owned());
            }
            let layer_id = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
            let shard_id = u16::from_le_bytes(buf[pos + 4..pos + 6].try_into().unwrap());
            let num_embeddings = u64::from_le_bytes(buf[pos + 8..pos + 16].try_into().unwrap());
            pos += 16;
            let mut primes = [0u64; ENGRAM_COLS];
            for i in 0..ENGRAM_COLS {
                primes[i] = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
                if primes[i] == 0 || primes[i] > i64::MAX as u64 {
                    return Err(format!("invalid engram prime {}", primes[i]));
                }
                pos += 8;
            }
            let mut offsets = [0u64; ENGRAM_COLS];
            for i in 0..ENGRAM_COLS {
                offsets[i] = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
                pos += 8;
            }
            let mut mults = [0i64; ENGRAM_MAX_NGRAM];
            for i in 0..ENGRAM_MAX_NGRAM {
                mults[i] = i64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
                pos += 8;
            }
            let weight_base_off = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
            let scale_base_off = u64::from_le_bytes(buf[pos + 8..pos + 16].try_into().unwrap());
            pos += 16;
            layers.push(EngramLayerMeta {
                layer_id,
                shard_id,
                num_embeddings,
                primes,
                offsets,
                mults,
                weight_base_off,
                scale_base_off,
            });
        }
        Ok(Self {
            compressed_vocab_size,
            pad_compressed_id,
            token_map,
            layer1: layers.remove(0),
            layer14: layers.remove(0),
        })
    }
}

/// Persistent L2 Optane/NVMe fused 264-byte Engram slab (ring-buffered with key-header verification).
pub struct PersistentEngramSlab {
    pub path: PathBuf,
    file: File,
    slots: HashMap<u64, u64>, // composite key -> slot_index
    slot_keys: HashMap<u64, u64>, // slot_index -> composite key (for clean wraparound eviction)
    next_slot: u64,
    max_slots: u64,
}

const SLAB_RECORD_BYTES: usize = 8 + ENGRAM_FUSED_ROW_BYTES; // 8-byte key + 264-byte payload = 272 B

impl PersistentEngramSlab {
    pub fn open(path: &Path, max_slots: u64) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(path)?;
        advise_random(&file);
        let max_slots = max_slots.max(4);
        let len = file.metadata()?.len();
        let existing_slots = (len / (SLAB_RECORD_BYTES as u64)).min(max_slots);
        let mut slots = HashMap::with_capacity(existing_slots as usize + 64);
        let mut slot_keys = HashMap::with_capacity(existing_slots as usize + 64);
        let mut rec = [0u8; 8];
        for i in 0..existing_slots {
            let off = i * (SLAB_RECORD_BYTES as u64);
            if file.read_exact_at(&mut rec, off).is_ok() {
                let key = u64::from_le_bytes(rec);
                if let Some(old_slot) = slots.insert(key, i) {
                    slot_keys.remove(&old_slot);
                }
                slot_keys.insert(i, key);
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            slots,
            slot_keys,
            next_slot: existing_slots,
            max_slots,
        })
    }

    pub fn get(&mut self, key: u64, io_counter: &IoCounter) -> io::Result<Option<[u8; ENGRAM_FUSED_ROW_BYTES]>> {
        if let Some(&slot) = self.slots.get(&key) {
            let off = slot * (SLAB_RECORD_BYTES as u64);
            let mut rec = [0u8; SLAB_RECORD_BYTES];
            io_counter.read_exact_at(&self.file, off, &mut rec)?;
            let stored_key = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            if stored_key != key {
                // Displaced or corrupted slot — evict stale index entry rather than returning wrong row
                self.slots.remove(&key);
                return Ok(None);
            }
            let mut payload = [0u8; ENGRAM_FUSED_ROW_BYTES];
            payload.copy_from_slice(&rec[8..]);
            return Ok(Some(payload));
        }
        Ok(None)
    }

    pub fn put(&mut self, key: u64, row: &[u8; ENGRAM_FUSED_ROW_BYTES]) -> io::Result<()> {
        if self.slots.contains_key(&key) {
            return Ok(());
        }
        let slot = self.next_slot % self.max_slots;
        if let Some(old_key) = self.slot_keys.remove(&slot) {
            self.slots.remove(&old_key);
        }
        let off = slot * (SLAB_RECORD_BYTES as u64);
        let mut rec = [0u8; SLAB_RECORD_BYTES];
        rec[0..8].copy_from_slice(&key.to_le_bytes());
        rec[8..].copy_from_slice(row);
        self.file.write_all_at(&rec, off)?;
        self.slots.insert(key, slot);
        self.slot_keys.insert(slot, key);
        self.next_slot = self.next_slot.wrapping_add(1);
        Ok(())
    }

    /// Flush dirty pages before POSIX_FADV_DONTNEED so cold tests measure real media reads.
    pub fn drop_page_cache(&self) -> io::Result<()> {
        self.file.sync_data()?;
        advise_dontneed(&self.file, 0, 0)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }
}

#[derive(Debug, Clone, Default)]
pub struct EngramFetchStats {
    pub total_lookups: u64,
    pub unique_rows: u64,
    pub l1_ram_hits: u64,
    pub l2_slab_hits: u64,
    pub l3_hdd_misses: u64,
    pub logical_bytes_read: u64,
}

/// Two-tier RAM + Optane/NVMe fused 264-byte Engram reader with elevator-sorted HDD batch pread.
pub struct EngramStore {
    pub l1_ram: SlruCache<u64, [u8; ENGRAM_FUSED_ROW_BYTES]>,
    pub l2_slab: Option<PersistentEngramSlab>,
    pub io: IoCounter,
}

impl EngramStore {
    pub fn new(l1_capacity_rows: usize, l2_slab_path: Option<&Path>, l2_max_slots: u64) -> io::Result<Self> {
        let l2_slab = match l2_slab_path {
            Some(p) => Some(PersistentEngramSlab::open(p, l2_max_slots)?),
            None => None,
        };
        Ok(Self {
            l1_ram: SlruCache::new(l1_capacity_rows.max(64), 0.8, true),
            l2_slab,
            io: IoCounter::new(),
        })
    }

    #[inline]
    fn make_key(layer_id: u32, row_id: u64) -> u64 {
        ((layer_id as u64) << 48) | (row_id & ((1u64 << 48) - 1))
    }

    /// Fetch fused 264-byte rows for all `row_ids` (deduplicated; HDD misses sorted by ascending offset).
    pub fn fetch_batch(
        &mut self,
        layer: &EngramLayerMeta,
        shard_file: &File,
        row_ids: &[u64],
    ) -> io::Result<(HashMap<u64, [u8; ENGRAM_FUSED_ROW_BYTES]>, EngramFetchStats)> {
        let mut stats = EngramFetchStats {
            total_lookups: row_ids.len() as u64,
            ..Default::default()
        };
        let bytes_before = self.io.logical_bytes();

        // Deduplicate requested row IDs
        let mut unique: Vec<u64> = row_ids.to_vec();
        unique.sort_unstable();
        unique.dedup();
        stats.unique_rows = unique.len() as u64;

        let mut results: HashMap<u64, [u8; ENGRAM_FUSED_ROW_BYTES]> =
            HashMap::with_capacity(unique.len());
        let mut cold_misses: Vec<u64> = Vec::new();

        for &rid in &unique {
            if rid >= layer.num_embeddings {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("engram row {} >= {}", rid, layer.num_embeddings),
                ));
            }
            let key = Self::make_key(layer.layer_id, rid);
            if let Some(&cached) = self.l1_ram.get(&key) {
                stats.l1_ram_hits += 1;
                results.insert(rid, cached);
                continue;
            }
            if let Some(ref mut slab) = self.l2_slab {
                if let Some(row) = slab.get(key, &self.io)? {
                    stats.l2_slab_hits += 1;
                    self.l1_ram.insert(key, row, false);
                    results.insert(rid, row);
                    continue;
                }
            }
            cold_misses.push(rid);
        }

        // Elevator-scheduled batch pread: `cold_misses` is already sorted strictly ascending!
        // Sweep 1: read all 256-byte weights in monotonic ascending offset order
        // Sweep 2: read all 8-byte scales in monotonic ascending offset order
        if !cold_misses.is_empty() {
            stats.l3_hdd_misses = cold_misses.len() as u64;
            let mut weights: Vec<[u8; ENGRAM_WEIGHT_WIDTH]> =
                vec![[0u8; ENGRAM_WEIGHT_WIDTH]; cold_misses.len()];
            for (idx, &rid) in cold_misses.iter().enumerate() {
                let off = layer.weight_base_off + rid * (ENGRAM_WEIGHT_WIDTH as u64);
                self.io.read_exact_at(shard_file, off, &mut weights[idx])?;
            }
            let mut scales: Vec<[u8; ENGRAM_SCALE_WIDTH]> =
                vec![[0u8; ENGRAM_SCALE_WIDTH]; cold_misses.len()];
            for (idx, &rid) in cold_misses.iter().enumerate() {
                let off = layer.scale_base_off + rid * (ENGRAM_SCALE_WIDTH as u64);
                self.io.read_exact_at(shard_file, off, &mut scales[idx])?;
            }
            for (idx, &rid) in cold_misses.iter().enumerate() {
                let mut fused = [0u8; ENGRAM_FUSED_ROW_BYTES];
                fused[..ENGRAM_WEIGHT_WIDTH].copy_from_slice(&weights[idx]);
                fused[ENGRAM_WEIGHT_WIDTH..].copy_from_slice(&scales[idx]);
                let key = Self::make_key(layer.layer_id, rid);
                self.l1_ram.insert(key, fused, false);
                if let Some(ref mut slab) = self.l2_slab {
                    let _ = slab.put(key, &fused);
                }
                results.insert(rid, fused);
            }
        }

        stats.logical_bytes_read = self.io.logical_bytes() - bytes_before;
        Ok((results, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engram_hash_determinism_and_salt_shift() {
        let mut primes = [0u64; ENGRAM_COLS];
        let mut offsets = [0u64; ENGRAM_COLS];
        let mut acc = 0u64;
        for i in 0..ENGRAM_COLS {
            primes[i] = 101 + (i as u64) * 2;
            offsets[i] = acc;
            acc += primes[i];
        }
        let lm = EngramLayerMeta {
            layer_id: 1,
            shard_id: 10,
            num_embeddings: acc,
            primes,
            offsets,
            mults: [1000003, 2000003, 3000017, 4000037],
            weight_base_off: 0,
            scale_base_off: acc * 256,
        };
        let meta = EngramHashMeta {
            compressed_vocab_size: 16,
            pad_compressed_id: 2,
            token_map: (0..32u32).map(|x| x % 16).collect(),
            layer1: lm.clone(),
            layer14: EngramLayerMeta { layer_id: 14, ..lm },
        };
        let bytes = meta.serialize();
        let meta2 = EngramHashMeta::deserialize(&bytes).unwrap();

        let real = meta2.hash_sequence(&[0, 5, 11, 19], 1, false).unwrap();
        let shifted = meta2.hash_sequence(&[0, 5, 11, 19], 1, true).unwrap();
        assert_eq!(real.len(), 4);
        for pos in 0..4 {
            for c in 0..ENGRAM_COLS {
                assert_ne!(real[pos][c], shifted[pos][c], "salt shift must differ");
                assert!(real[pos][c] >= meta2.layer1.offsets[c]);
                assert!(real[pos][c] < meta2.layer1.offsets[c] + meta2.layer1.primes[c]);
                assert!(shifted[pos][c] >= meta2.layer1.offsets[c]);
                assert!(shifted[pos][c] < meta2.layer1.offsets[c] + meta2.layer1.primes[c]);
            }
        }
    }

    #[test]
    fn test_slab_wraparound_evicts_and_verifies_key() {
        let tmp = std::env::temp_dir().join("widx_test_slab_wrap.bin");
        let _ = std::fs::remove_file(&tmp);
        let io = IoCounter::new();
        let mut slab = PersistentEngramSlab::open(&tmp, 4).unwrap();
        for k in 1..=6u64 {
            let row = [k as u8; ENGRAM_FUSED_ROW_BYTES];
            slab.put(k, &row).unwrap();
        }
        assert_eq!(slab.len(), 4);
        // Keys 1 and 2 were overwritten by 5 and 6 -> MUST return None, never wrong payload!
        assert!(slab.get(1, &io).unwrap().is_none());
        assert!(slab.get(2, &io).unwrap().is_none());
        // Keys 3..=6 must return their exact payloads
        for k in 3..=6u64 {
            let got = slab.get(k, &io).unwrap().unwrap();
            assert_eq!(got, [k as u8; ENGRAM_FUSED_ROW_BYTES]);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
