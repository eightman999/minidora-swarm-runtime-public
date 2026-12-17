//! Scan-resistant Segmented LRU (SLRU: 80% Protected / 20% Probationary) + 4-bit Count-Min Sketch (W-TinyLFU).
//!
//! Speculative prefetches strictly enter the Probationary segment so bad prefetches
//! never evict hot Protected entries. Demand hits in Probationary promote to Protected.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

/// Compact 4-bit Count-Min Sketch for W-TinyLFU frequency admission (<16 KB).
#[derive(Debug, Clone)]
pub struct FrequencySketch {
    width: usize,
    tables: [Vec<u8>; 4],
    total_inserts: u64,
    reset_threshold: u64,
}

impl FrequencySketch {
    pub fn new(capacity_hint: usize) -> Self {
        let width = (capacity_hint.next_power_of_two() * 2).clamp(256, 8192);
        let reset_threshold = (width as u64) * 10;
        Self {
            width,
            tables: [
                vec![0u8; width],
                vec![0u8; width],
                vec![0u8; width],
                vec![0u8; width],
            ],
            total_inserts: 0,
            reset_threshold,
        }
    }

    #[inline]
    fn hash_i(key: u64, salt: u64, mask: usize) -> usize {
        let mut x = key.wrapping_mul(salt).wrapping_add(0x9e3779b97f4a7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        (x as usize) & mask
    }

    pub fn increment(&mut self, key: u64) {
        const SALTS: [u64; 4] = [
            0x9e3779b97f4a7c15,
            0xbf58476d1ce4e5b9,
            0x94d049bb133111eb,
            0xd6e8feb86659fd93,
        ];
        let mask = self.width - 1;
        for i in 0..4 {
            let idx = Self::hash_i(key, SALTS[i], mask);
            if self.tables[i][idx] < 15 {
                self.tables[i][idx] += 1;
            }
        }
        self.total_inserts += 1;
        if self.total_inserts >= self.reset_threshold {
            for t in &mut self.tables {
                for c in t.iter_mut() {
                    *c >>= 1;
                }
            }
            self.total_inserts >>= 1;
        }
    }

    pub fn estimate(&self, key: u64) -> u8 {
        const SALTS: [u64; 4] = [
            0x9e3779b97f4a7c15,
            0xbf58476d1ce4e5b9,
            0x94d049bb133111eb,
            0xd6e8feb86659fd93,
        ];
        let mask = self.width - 1;
        let mut min_c = 15u8;
        for i in 0..4 {
            let idx = Self::hash_i(key, SALTS[i], mask);
            min_c = min_c.min(self.tables[i][idx]);
        }
        min_c
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment {
    Protected,
    Probationary,
}

#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    pub hits_protected: u64,
    pub hits_probationary: u64,
    pub misses: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub evictions: u64,
    pub prefetch_inserts: u64,
    pub prefetch_hits: u64,
    pub prefetch_pollutions: u64,
}

struct Entry<V> {
    value: V,
    segment: Segment,
    from_prefetch: bool,
    touched_by_demand: bool,
    seq: u64,
}

/// Scan-resistant SLRU (80% protected / 20% probationary) with optional TinyLFU admission filter.
pub struct SlruCache<K: Eq + Hash + Copy, V> {
    protected_cap: usize,
    probationary_cap: usize,
    use_tinylfu: bool,
    sketch: FrequencySketch,
    map: HashMap<K, Entry<V>>,
    protected_order: VecDeque<(K, u64)>,
    probationary_order: VecDeque<(K, u64)>,
    protected_len: usize,
    probationary_len: usize,
    seq: u64,
    pub stats: CacheStats,
}

impl<K: Eq + Hash + Copy + Into<u64>, V> SlruCache<K, V> {
    pub fn new(total_cap: usize, protected_ratio: f64, use_tinylfu: bool) -> Self {
        let total = total_cap.max(2);
        let protected_cap = ((total as f64) * protected_ratio).round() as usize;
        let protected_cap = protected_cap.clamp(1, total - 1);
        let probationary_cap = total - protected_cap;
        Self {
            protected_cap,
            probationary_cap,
            use_tinylfu,
            sketch: FrequencySketch::new(total),
            map: HashMap::with_capacity(total + 16),
            protected_order: VecDeque::with_capacity(protected_cap * 2),
            probationary_order: VecDeque::with_capacity(probationary_cap * 2),
            protected_len: 0,
            probationary_len: 0,
            seq: 0,
            stats: CacheStats::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn contains(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    pub fn protected_len(&self) -> usize {
        self.protected_len
    }

    pub fn probationary_len(&self) -> usize {
        self.probationary_len
    }

    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    fn pop_valid_protected(&mut self) -> Option<K> {
        while let Some((k, s)) = self.protected_order.pop_front() {
            if let Some(e) = self.map.get(&k) {
                if e.segment == Segment::Protected && e.seq == s {
                    return Some(k);
                }
            }
        }
        None
    }

    fn pop_valid_probationary(&mut self) -> Option<K> {
        while let Some((k, s)) = self.probationary_order.pop_front() {
            if let Some(e) = self.map.get(&k) {
                if e.segment == Segment::Probationary && e.seq == s {
                    return Some(k);
                }
            }
        }
        None
    }

    fn peek_valid_probationary(&mut self) -> Option<K> {
        while let Some(&(k, s)) = self.probationary_order.front() {
            if let Some(e) = self.map.get(&k) {
                if e.segment == Segment::Probationary && e.seq == s {
                    return Some(k);
                }
            }
            self.probationary_order.pop_front();
        }
        None
    }

    /// Demand lookup: promotes probationary hits into protected segment.
    pub fn get(&mut self, key: &K) -> Option<&V> {
        self.sketch.increment((*key).into());
        if !self.map.contains_key(key) {
            self.stats.misses += 1;
            return None;
        }
        let s = self.next_seq();
        let seg = self.map.get(key).unwrap().segment;
        match seg {
            Segment::Protected => {
                self.stats.hits_protected += 1;
                let e = self.map.get_mut(key).unwrap();
                e.seq = s;
                e.touched_by_demand = true;
                self.protected_order.push_back((*key, s));
            }
            Segment::Probationary => {
                self.stats.hits_probationary += 1;
                self.stats.promotions += 1;
                {
                    let e = self.map.get_mut(key).unwrap();
                    if e.from_prefetch && !e.touched_by_demand {
                        self.stats.prefetch_hits += 1;
                    }
                    e.segment = Segment::Protected;
                    e.touched_by_demand = true;
                    e.seq = s;
                }
                self.probationary_len -= 1;
                self.protected_len += 1;
                self.protected_order.push_back((*key, s));

                // Demote protected LRU to probationary if protected overflows
                if self.protected_len > self.protected_cap {
                    if let Some(demoted_k) = self.pop_valid_protected() {
                        let ds = self.next_seq();
                        if let Some(de) = self.map.get_mut(&demoted_k) {
                            de.segment = Segment::Probationary;
                            de.seq = ds;
                        }
                        self.protected_len -= 1;
                        self.probationary_len += 1;
                        self.stats.demotions += 1;
                        self.probationary_order.push_back((demoted_k, ds));
                        self.evict_probationary_if_needed(false);
                    }
                }
            }
        }
        self.map.get(key).map(|e| &e.value)
    }

    fn evict_probationary_if_needed(&mut self, is_prefetch: bool) -> Option<(K, V)> {
        let total_cap = self.protected_cap + self.probationary_cap;
        if self.protected_len + self.probationary_len <= total_cap {
            return None;
        }
        if let Some(victim_k) = self.pop_valid_probationary() {
            if let Some(victim) = self.map.remove(&victim_k) {
                self.probationary_len -= 1;
                self.stats.evictions += 1;
                if victim.from_prefetch && !victim.touched_by_demand {
                    self.stats.prefetch_pollutions += 1;
                }
                let _ = is_prefetch;
                return Some((victim_k, victim.value));
            }
        }
        None
    }

    /// Insert a new entry into Probationary. Speculative prefetches NEVER evict Protected entries.
    /// Returns evicted `(key, value)` if an item was displaced (to feed L2 cache).
    pub fn insert(&mut self, key: K, value: V, is_prefetch: bool) -> Option<(K, V)> {
        if self.map.contains_key(&key) {
            return None;
        }
        if is_prefetch {
            self.stats.prefetch_inserts += 1;
        } else {
            self.sketch.increment(key.into());
        }

        // TinyLFU admission check on total capacity overflow (never evicts Protected)
        let total_cap = self.protected_cap + self.probationary_cap;
        if self.use_tinylfu && (self.protected_len + self.probationary_len) >= total_cap {
            if let Some(victim_k) = self.peek_valid_probationary() {
                let cand_freq = self.sketch.estimate(key.into());
                let vic_freq = self.sketch.estimate(victim_k.into());
                if is_prefetch && cand_freq < vic_freq {
                    return None;
                }
            }
        }

        let s = self.next_seq();
        self.map.insert(
            key,
            Entry {
                value,
                segment: Segment::Probationary,
                from_prefetch: is_prefetch,
                touched_by_demand: !is_prefetch,
                seq: s,
            },
        );
        self.probationary_len += 1;
        self.probationary_order.push_back((key, s));
        self.evict_probationary_if_needed(is_prefetch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slru_scan_and_prefetch_pollution_resistance() {
        // 10 slots: 8 protected, 2 probationary
        let mut cache: SlruCache<u64, u64> = SlruCache::new(10, 0.8, true);

        // Warm 8 hot keys and promote all 8 into Protected via second access
        for k in 0..8u64 {
            cache.insert(k, k * 10, false);
            assert_eq!(cache.get(&k), Some(&(k * 10)));
        }
        assert_eq!(cache.protected_len(), 8);

        // Flood 50 bad speculative prefetches: NONE of the 8 hot protected keys should be evicted!
        for k in 100..150u64 {
            cache.insert(k, k * 10, true);
        }
        for k in 0..8u64 {
            assert!(cache.contains(&k), "hot protected key {} was polluted!", k);
        }
        assert!(cache.stats.prefetch_pollutions > 0);
    }
}
