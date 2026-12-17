//! RaBitQ 1-bit rotated binary quantization + coarse IVF scanner (Gao & Long, SIGMOD 2024/2025).
//!
//! Uses an exact orthogonal 5120-dim transform: 3 rounds of
//!   (1) seeded +-1 diagonal sign flip
//!   (2) normalized 1024-pt Fast Walsh-Hadamard Transform on each of the 5 blocks (5 * 1024 = 5120)
//!   (3) exact bijection permutation `dst[i] = src[(i * 1027) % 5120]` (gcd(1027, 5120) == 1)
//! Preserves exact L2 norm and inner products with zero padding and 0-byte matrix storage.

pub const RABITQ_DIM: usize = 5120;
pub const RABITQ_WORDS: usize = RABITQ_DIM / 64; // 80 u64s = 640 bytes
pub const FWHT_BLOCK: usize = 1024;
pub const FWHT_BLOCKS: usize = RABITQ_DIM / FWHT_BLOCK; // 5
pub const PERM_STRIDE: usize = 1027; // gcd(1027, 5120) == 1
pub const FWHT_ROUNDS: usize = 3;
pub const QUERY_QUANT_BITS: usize = 4; // 4-bit asymmetric RaBitQ fast scan

/// SplitMix64 deterministic PRNG (bit-identical between Rust and Python).
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Generate the 3 rounds of +-1 sign masks packed as 80 u64s per round.
pub fn generate_sign_masks(seed: u64) -> [[u64; RABITQ_WORDS]; FWHT_ROUNDS] {
    let mut state = seed;
    let mut masks = [[0u64; RABITQ_WORDS]; FWHT_ROUNDS];
    for r in 0..FWHT_ROUNDS {
        for w in 0..RABITQ_WORDS {
            masks[r][w] = splitmix64(&mut state);
        }
    }
    masks
}

#[inline]
fn fwht_1024_inplace(block: &mut [f32]) {
    debug_assert_eq!(block.len(), FWHT_BLOCK);
    let mut h = 1usize;
    while h < FWHT_BLOCK {
        let step = h << 1;
        let mut i = 0usize;
        while i < FWHT_BLOCK {
            for j in i..i + h {
                let x = block[j];
                let y = block[j + h];
                block[j] = x + y;
                block[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
    let scale = 1.0f32 / (FWHT_BLOCK as f32).sqrt(); // 1 / 32.0
    for v in block.iter_mut() {
        *v *= scale;
    }
}

/// Apply the exact orthogonal 3-round block-FWHT rotation to a 5120-dim vector.
pub fn orthogonal_rotate(input: &[f32], seed: u64, out: &mut [f32]) {
    assert_eq!(input.len(), RABITQ_DIM);
    assert_eq!(out.len(), RABITQ_DIM);
    let masks = generate_sign_masks(seed);
    let mut cur = input.to_vec();
    let mut tmp = vec![0.0f32; RABITQ_DIM];

    for r in 0..FWHT_ROUNDS {
        // 1. Seeded +-1 diagonal sign flip
        for w in 0..RABITQ_WORDS {
            let mut bits = masks[r][w];
            let base = w * 64;
            for b in 0..64 {
                if (bits & 1) == 1 {
                    cur[base + b] = -cur[base + b];
                }
                bits >>= 1;
            }
        }
        // 2. Normalized 1024-pt FWHT per block (exact orthogonal)
        for blk in 0..FWHT_BLOCKS {
            let start = blk * FWHT_BLOCK;
            fwht_1024_inplace(&mut cur[start..start + FWHT_BLOCK]);
        }
        // 3. Cross-block bijection permutation
        for i in 0..RABITQ_DIM {
            tmp[i] = cur[(i * PERM_STRIDE) % RABITQ_DIM];
        }
        std::mem::swap(&mut cur, &mut tmp);
    }
    out.copy_from_slice(&cur);
}

#[derive(Debug, Clone)]
pub struct RaBitQEntry {
    pub row_id: u32,
    pub l2_norm: f32,
    pub corr_c: f32,        // <b_bar, r_hat> = sum(|r_hat|) / sqrt(D)
    pub residual_norm: f32, // ||x - centroid||_2
    pub bits: [u64; RABITQ_WORDS],
}

pub const RABITQ_ENTRY_BYTES: usize = 4 + 4 + 4 + 4 + RABITQ_WORDS * 8; // 656 bytes

impl RaBitQEntry {
    pub fn encode(row_id: u32, x: &[f32], centroid: &[f32], seed: u64) -> Self {
        assert_eq!(x.len(), RABITQ_DIM);
        assert_eq!(centroid.len(), RABITQ_DIM);

        let mut x_norm_sq = 0.0f64;
        let mut r_norm_sq = 0.0f64;
        let mut residual = vec![0.0f32; RABITQ_DIM];
        for i in 0..RABITQ_DIM {
            x_norm_sq += (x[i] as f64) * (x[i] as f64);
            let d = x[i] - centroid[i];
            residual[i] = d;
            r_norm_sq += (d as f64) * (d as f64);
        }
        let l2_norm = x_norm_sq.sqrt() as f32;
        let residual_norm = r_norm_sq.sqrt() as f32;

        let mut rotated = vec![0.0f32; RABITQ_DIM];
        if residual_norm > 1e-12 {
            let inv_r = 1.0f32 / residual_norm;
            for v in &mut residual {
                *v *= inv_r;
            }
            orthogonal_rotate(&residual, seed, &mut rotated);
        }

        let mut bits = [0u64; RABITQ_WORDS];
        let mut abs_sum = 0.0f64;
        for i in 0..RABITQ_DIM {
            let v = rotated[i];
            abs_sum += (v as f64).abs();
            if v >= 0.0 {
                bits[i / 64] |= 1u64 << (i % 64);
            }
        }
        let corr_c = if residual_norm > 1e-12 {
            ((abs_sum / (RABITQ_DIM as f64).sqrt()) as f32).max(1e-6)
        } else {
            1.0
        };

        Self {
            row_id,
            l2_norm,
            corr_c,
            residual_norm,
            bits,
        }
    }

    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.row_id.to_le_bytes());
        out.extend_from_slice(&self.l2_norm.to_le_bytes());
        out.extend_from_slice(&self.corr_c.to_le_bytes());
        out.extend_from_slice(&self.residual_norm.to_le_bytes());
        for &w in &self.bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    pub fn read_le(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < RABITQ_ENTRY_BYTES {
            return Err("truncated RaBitQEntry".to_owned());
        }
        let row_id = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let l2_norm = f32::from_le_bytes(buf[4..8].try_into().unwrap());
        let corr_c = f32::from_le_bytes(buf[8..12].try_into().unwrap());
        let residual_norm = f32::from_le_bytes(buf[12..16].try_into().unwrap());
        let mut bits = [0u64; RABITQ_WORDS];
        for i in 0..RABITQ_WORDS {
            let off = 16 + i * 8;
            bits[i] = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
        }
        Ok(Self {
            row_id,
            l2_norm,
            corr_c,
            residual_norm,
            bits,
        })
    }
}

/// 4-bit asymmetrically quantized rotated query for ultra-fast popcount scanning.
pub struct QuantizedQuery {
    pub q_min: f32,
    pub delta: f32,
    pub sum_q: f32,
    pub planes: [[u64; RABITQ_WORDS]; QUERY_QUANT_BITS],
}

impl QuantizedQuery {
    pub fn from_rotated(rot_q: &[f32]) -> Self {
        assert_eq!(rot_q.len(), RABITQ_DIM);
        let mut q_min = f32::INFINITY;
        let mut q_max = f32::NEG_INFINITY;
        for &v in rot_q {
            if v < q_min {
                q_min = v;
            }
            if v > q_max {
                q_max = v;
            }
        }
        let levels = ((1u32 << QUERY_QUANT_BITS) - 1) as f32; // 15.0
        let span = (q_max - q_min).max(1e-12);
        let delta = span / levels;
        let inv_delta = 1.0f32 / delta;

        let mut planes = [[0u64; RABITQ_WORDS]; QUERY_QUANT_BITS];
        let mut sum_q_int = 0u64;
        for i in 0..RABITQ_DIM {
            let q_int = (((rot_q[i] - q_min) * inv_delta).round() as i32).clamp(0, 15) as u32;
            sum_q_int += q_int as u64;
            let w = i / 64;
            let mask = 1u64 << (i % 64);
            if (q_int & 1) != 0 {
                planes[0][w] |= mask;
            }
            if (q_int & 2) != 0 {
                planes[1][w] |= mask;
            }
            if (q_int & 4) != 0 {
                planes[2][w] |= mask;
            }
            if (q_int & 8) != 0 {
                planes[3][w] |= mask;
            }
        }
        // Exact sum of 4-bit quantized coordinates q_hat[i] = q_min + delta * q_int[i]
        // so that 2 * sum(q_hat * b) - sum_q == sum(q_hat * (2*b - 1)) with zero estimator bias.
        let sum_q_hat = (RABITQ_DIM as f64) * (q_min as f64) + (delta as f64) * (sum_q_int as f64);

        Self {
            q_min,
            delta,
            sum_q: sum_q_hat as f32,
            planes,
        }
    }

    /// Estimate <P q, x_unit> via 4-bit asymmetric RaBitQ popcount (150 ns/entry).
    /// Returns estimated inner product <q, x> (divide by l2_norm for cosine).
    #[inline]
    pub fn estimate_ip(&self, entry: &RaBitQEntry, q_dot_centroid: f32) -> f32 {
        if entry.residual_norm <= 1e-12 {
            return q_dot_centroid;
        }
        let mut pop_b = 0u32;
        let mut p0 = 0u32;
        let mut p1 = 0u32;
        let mut p2 = 0u32;
        let mut p3 = 0u32;
        for w in 0..RABITQ_WORDS {
            let b = entry.bits[w];
            pop_b += b.count_ones();
            p0 += (self.planes[0][w] & b).count_ones();
            p1 += (self.planes[1][w] & b).count_ones();
            p2 += (self.planes[2][w] & b).count_ones();
            p3 += (self.planes[3][w] & b).count_ones();
        }
        let weighted = (p0 as f32)
            + 2.0 * (p1 as f32)
            + 4.0 * (p2 as f32)
            + 8.0 * (p3 as f32);
        let dot_q_b = self.q_min * (pop_b as f32) + self.delta * weighted;
        // sum_i rot_q[i] * (2 * b_i - 1) = 2 * dot_q_b - sum_q
        let dot_q_signed = 2.0 * dot_q_b - self.sum_q;
        let inv_sqrt_d = 1.0f32 / (RABITQ_DIM as f32).sqrt();
        let dot_q_bbar = dot_q_signed * inv_sqrt_d;
        let est_r_ip = entry.residual_norm * (dot_q_bbar / entry.corr_c.max(1e-6));
        q_dot_centroid + est_r_ip
    }
}

/// Complete IVF + RaBitQ 1-bit index block held in RAM.
#[derive(Debug, Clone)]
pub struct RaBitQIvfBlock {
    pub nlist: usize,
    pub dim: usize,
    pub seed: u64,
    pub centroids: Vec<f32>, // [nlist * dim]
    pub list_offsets: Vec<u64>, // [nlist + 1]
    pub entries: Vec<RaBitQEntry>,
}

#[derive(Debug, Clone)]
pub struct ScanCandidate {
    pub row_id: u32,
    pub approx_score: f32,
    pub l2_norm: f32,
}

impl RaBitQIvfBlock {
    /// Scan top `nprobe` IVF clusters using 4-bit asymmetric RaBitQ popcount and return top `rerank_k` candidates.
    /// If `cosine` is true, scores are divided by each entry's stored `l2_norm` (assuming unit query).
    pub fn scan(
        &self,
        query: &[f32],
        nprobe: usize,
        rerank_k: usize,
        cosine: bool,
    ) -> (Vec<ScanCandidate>, usize) {
        assert_eq!(query.len(), self.dim);
        let mut q = query.to_vec();
        if cosine {
            let norm = q.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for v in &mut q {
                    *v *= inv;
                }
            }
        }

        // 1. Score all coarse centroids (exact f32 dot product)
        let mut centroid_scores: Vec<(usize, f32, f32)> = Vec::with_capacity(self.nlist);
        for c in 0..self.nlist {
            let c_slice = &self.centroids[c * self.dim..(c + 1) * self.dim];
            let mut dot = 0.0f32;
            let mut c_norm_sq = 0.0f32;
            for i in 0..self.dim {
                dot += q[i] * c_slice[i];
                c_norm_sq += c_slice[i] * c_slice[i];
            }
            // Rank clusters by cosine proximity to query (robust for unit-sphere search)
            let prox = if c_norm_sq > 1e-12 {
                dot / c_norm_sq.sqrt()
            } else {
                dot
            };
            centroid_scores.push((c, prox, dot));
        }
        centroid_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let probe = nprobe.min(self.nlist);

        // 2. Rotate query ONCE via exact orthogonal FWHT and build 4-bit planes
        let mut rot_q = vec![0.0f32; self.dim];
        orthogonal_rotate(&q, self.seed, &mut rot_q);
        let qq = QuantizedQuery::from_rotated(&rot_q);

        // 3. Scan probed lists via bitwise popcount
        let mut scanned = 0usize;
        let mut cands: Vec<ScanCandidate> = Vec::with_capacity(rerank_k.max(64) * 2);
        for &(cid, _prox, q_dot_c) in &centroid_scores[..probe] {
            let start = self.list_offsets[cid] as usize;
            let end = self.list_offsets[cid + 1] as usize;
            scanned += end - start;
            for entry in &self.entries[start..end] {
                let ip = qq.estimate_ip(entry, q_dot_c);
                let score = if cosine {
                    if entry.l2_norm > 1e-12 {
                        ip / entry.l2_norm
                    } else {
                        0.0
                    }
                } else {
                    ip
                };
                cands.push(ScanCandidate {
                    row_id: entry.row_id,
                    approx_score: score,
                    l2_norm: entry.l2_norm,
                });
            }
        }
        cands.sort_by(|a, b| b.approx_score.total_cmp(&a.approx_score));
        cands.truncate(rerank_k);
        (cands, scanned)
    }

    pub fn serialize(&self) -> Vec<u8> {
        let cap = 24
            + self.centroids.len() * 4
            + self.list_offsets.len() * 8
            + self.entries.len() * RABITQ_ENTRY_BYTES;
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&(self.nlist as u32).to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        for &v in &self.centroids {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &off in &self.list_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for e in &self.entries {
            e.write_le(&mut out);
        }
        out
    }

    pub fn deserialize(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 24 {
            return Err("RaBitQIvfBlock header truncated".to_owned());
        }
        let nlist = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let n_entries = u64::from_le_bytes(buf[8..16].try_into().unwrap()) as usize;
        let seed = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        if dim != RABITQ_DIM {
            return Err(format!("unsupported RaBitQ dim {} (expected {})", dim, RABITQ_DIM));
        }
        let mut pos = 24usize;
        let cent_bytes = nlist
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "centroid overflow".to_owned())?;
        let off_bytes = (nlist + 1)
            .checked_mul(8)
            .ok_or_else(|| "offsets overflow".to_owned())?;
        let ent_bytes = n_entries
            .checked_mul(RABITQ_ENTRY_BYTES)
            .ok_or_else(|| "entries overflow".to_owned())?;
        if pos + cent_bytes + off_bytes + ent_bytes > buf.len() {
            return Err("RaBitQIvfBlock truncated".to_owned());
        }

        let mut centroids = Vec::with_capacity(nlist * dim);
        for chunk in buf[pos..pos + cent_bytes].chunks_exact(4) {
            centroids.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        pos += cent_bytes;

        let mut list_offsets = Vec::with_capacity(nlist + 1);
        for chunk in buf[pos..pos + off_bytes].chunks_exact(8) {
            list_offsets.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        pos += off_bytes;
        if list_offsets.first().copied() != Some(0) {
            return Err("RaBitQIvfBlock list_offsets[0] != 0".to_owned());
        }
        for w in list_offsets.windows(2) {
            if w[1] < w[0] || w[1] > n_entries as u64 {
                return Err("RaBitQIvfBlock list_offsets non-monotonic or out of range".to_owned());
            }
        }
        if list_offsets.last().copied() != Some(n_entries as u64) {
            return Err("RaBitQIvfBlock list_offsets end != n_entries".to_owned());
        }

        let mut entries = Vec::with_capacity(n_entries);
        for i in 0..n_entries {
            let e_off = pos + i * RABITQ_ENTRY_BYTES;
            entries.push(RaBitQEntry::read_le(&buf[e_off..e_off + RABITQ_ENTRY_BYTES])?);
        }

        Ok(Self {
            nlist,
            dim,
            seed,
            centroids,
            list_offsets,
            entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(state: &mut u64, dim: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(dim);
        for _ in 0..dim {
            let u = (splitmix64(state) >> 11) as f64 / ((1u64 << 53) as f64);
            out.push((u * 2.0 - 1.0) as f32);
        }
        out
    }

    #[test]
    fn test_fwht_exact_orthogonality() {
        let mut rng = 0x1234_5678_9abc_def0u64;
        let x = rand_vec(&mut rng, RABITQ_DIM);
        let y = rand_vec(&mut rng, RABITQ_DIM);
        let mut rx = vec![0.0f32; RABITQ_DIM];
        let mut ry = vec![0.0f32; RABITQ_DIM];
        orthogonal_rotate(&x, 42, &mut rx);
        orthogonal_rotate(&y, 42, &mut ry);

        let nx: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let nrx: f64 = rx.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!((nx - nrx).abs() / nx < 1e-5, "norm mismatch: {} vs {}", nx, nrx);

        let ip: f64 = x.iter().zip(&y).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let rip: f64 = rx.iter().zip(&ry).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        assert!((ip - rip).abs() / (nx * nx) < 1e-5, "ip mismatch: {} vs {}", ip, rip);
    }

    #[test]
    fn test_rabitq_recall_vs_exact_and_random() {
        let mut rng = 0xfeed_face_cafe_babeu64;
        let nlist = 8usize;
        let per_cluster = 32usize;
        let total = nlist * per_cluster;
        let seed = 20261217u64;

        // Build clustered 5120-d vectors so IVF+RaBitQ exercises realistic structure
        let mut centroids = Vec::with_capacity(nlist * RABITQ_DIM);
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(total);
        let mut entries = Vec::with_capacity(total);
        let mut list_offsets = Vec::with_capacity(nlist + 1);
        list_offsets.push(0u64);

        for c in 0..nlist {
            let center = rand_vec(&mut rng, RABITQ_DIM);
            centroids.extend_from_slice(&center);
            for j in 0..per_cluster {
                let noise = rand_vec(&mut rng, RABITQ_DIM);
                let mut v = vec![0.0f32; RABITQ_DIM];
                for i in 0..RABITQ_DIM {
                    v[i] = center[i] + 0.35 * noise[i];
                }
                let row_id = (c * per_cluster + j) as u32;
                entries.push(RaBitQEntry::encode(row_id, &v, &center, seed));
                vecs.push(v);
            }
            list_offsets.push(entries.len() as u64);
        }

        let block = RaBitQIvfBlock {
            nlist,
            dim: RABITQ_DIM,
            seed,
            centroids,
            list_offsets,
            entries,
        };

        // Roundtrip serialize/deserialize
        let bytes = block.serialize();
        let loaded = RaBitQIvfBlock::deserialize(&bytes).unwrap();
        assert_eq!(loaded.entries.len(), total);

        // Evaluate Recall@10 over 5 queries
        let mut recall_hits = 0usize;
        for q_idx in 0..5 {
            let base = &vecs[q_idx * 40 + 3];
            let noise = rand_vec(&mut rng, RABITQ_DIM);
            let query: Vec<f32> = base.iter().zip(&noise).map(|(a, b)| a + 0.15 * b).collect();
            let qnorm = query.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt() as f32;

            // Exact cosine top-10
            let mut exact: Vec<(u32, f32)> = vecs
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let vn = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt() as f32;
                    let dot: f32 = query.iter().zip(v).map(|(a, b)| a * b).sum();
                    (i as u32, dot / (qnorm * vn))
                })
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top10: Vec<u32> = exact.iter().take(10).map(|x| x.0).collect();

            // RaBitQ top-32 candidate shortlist -> exact rescore -> top-10
            let (cands, _scanned) = loaded.scan(&query, 4, 32, true);
            let mut rescored: Vec<(u32, f32)> = cands
                .iter()
                .map(|c| {
                    let v = &vecs[c.row_id as usize];
                    let vn = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt() as f32;
                    let dot: f32 = query.iter().zip(v).map(|(a, b)| a * b).sum();
                    (c.row_id, dot / (qnorm * vn))
                })
                .collect();
            rescored.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(id, _) in rescored.iter().take(10) {
                if top10.contains(&id) {
                    recall_hits += 1;
                }
            }
        }
        let recall10 = (recall_hits as f64) / 50.0;
        assert!(recall10 >= 0.90, "RaBitQ Recall@10 too low: {}", recall10);
    }
}
