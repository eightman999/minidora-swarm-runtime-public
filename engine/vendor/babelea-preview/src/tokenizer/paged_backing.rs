//! 4KiB on-demand `PagedCacheBacking` with bounded Clock/LRU page eviction and per-page
//! FNV-1a cryptographic/hash-list integrity verification for `< 300KB` `wasm32` and
//! memory-constrained edge deployments (Phase 8B, Sub-Issue #38).

use crate::fact::fnv1a;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::io;
use std::sync::Mutex;

/// Fixed 4,096-byte (4 KiB) virtual page granularity.
pub const PAGE_SIZE: usize = 4096;

/// Default bounded cache capacity for `< 300KB` `wasm32` environments (`48 * 4KiB = 192KiB`).
pub const DEFAULT_WASM32_CACHE_PAGES: usize = 48;

/// Error raised when a fetched 4KiB page fails FNV-1a hash-list verification (e.g. single-bit flip).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorruptPageError {
    pub page_index: usize,
    pub expected_fnv1a: u64,
    pub actual_fnv1a: u64,
}

impl fmt::Display for CorruptPageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "corrupt 4KiB page {} (expected FNV-1a 0x{:016x}, got 0x{:016x})",
            self.page_index, self.expected_fnv1a, self.actual_fnv1a
        )
    }
}

impl std::error::Error for CorruptPageError {}

/// Downcast an [`io::Error`] returned by [`PagedCacheBacking::read_range`] into [`CorruptPageError`].
pub fn as_corrupt_page_error(err: &io::Error) -> Option<&CorruptPageError> {
    err.get_ref()
        .and_then(|inner| inner.downcast_ref::<CorruptPageError>())
}

/// Precompute the per-4KiB-page FNV-1a hash list for an entire `.bpack` / `.bfmi` / `.bsrc` image.
pub fn compute_page_fnv1a_list(data: &[u8]) -> Vec<u64> {
    data.chunks(PAGE_SIZE).map(fnv1a).collect()
}

/// Abstract 4KiB on-demand page source (e.g. range-addressed remote storage, IndexedDB, or flash).
pub trait PageFetcher {
    /// Total logical byte length of the underlying binary artifact.
    fn total_len(&self) -> usize;

    /// Read the `page_index`-th 4KiB page (`offset = page_index * PAGE_SIZE`) into `buf`
    /// (`buf.len() <= PAGE_SIZE`), returning the number of bytes populated.
    fn fetch_page(&self, page_index: usize, buf: &mut [u8]) -> io::Result<usize>;
}

/// In-memory virtual multi-megabyte page source recording exact 4KiB page fetch history and
/// supporting bit-flip fault injection for deterministic testing.
pub struct VirtualByteFetcher {
    bytes: Vec<u8>,
    fetch_log: Mutex<Vec<usize>>,
}

impl VirtualByteFetcher {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            fetch_log: Mutex::new(Vec::new()),
        }
    }

    /// Flip bit `bit_idx` (`0..8`) at `byte_offset` in the underlying storage to simulate corruption.
    pub fn flip_bit(&mut self, byte_offset: usize, bit_idx: u8) {
        self.bytes[byte_offset] ^= 1u8 << (bit_idx & 7);
    }

    /// Chronological list of `page_index` values physically fetched from this source.
    pub fn fetch_history(&self) -> Vec<usize> {
        self.fetch_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl PageFetcher for VirtualByteFetcher {
    fn total_len(&self) -> usize {
        self.bytes.len()
    }

    fn fetch_page(&self, page_index: usize, buf: &mut [u8]) -> io::Result<usize> {
        let start = page_index.checked_mul(PAGE_SIZE).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "page_index byte offset overflow")
        })?;
        if start >= self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "page_index beyond virtual resource EOF",
            ));
        }
        let avail = (self.bytes.len() - start).min(PAGE_SIZE);
        let to_copy = avail.min(buf.len());
        buf[..to_copy].copy_from_slice(&self.bytes[start..start + to_copy]);
        self.fetch_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(page_index);
        Ok(to_copy)
    }
}

struct CacheSlot {
    page_index: usize,
    referenced: bool,
    data: Box<[u8]>,
}

struct ClockCacheState {
    slots: Vec<CacheSlot>,
    page_to_slot: HashMap<usize, usize>,
    clock_hand: usize,
    pages_fetched: usize,
    cache_hits: usize,
    cache_evictions: usize,
}

impl ClockCacheState {
    fn with_capacity(max_pages: usize, total_pages: usize) -> Self {
        let initial_cap = max_pages.min(total_pages).min(1024);
        Self {
            slots: Vec::with_capacity(initial_cap),
            page_to_slot: HashMap::with_capacity(initial_cap.saturating_mul(2)),
            clock_hand: 0,
            pages_fetched: 0,
            cache_hits: 0,
            cache_evictions: 0,
        }
    }
}

/// Bounded 4KiB Clock/Second-Chance-LRU page-cached backing store with on-fetch FNV-1a verification.
pub struct PagedCacheBacking<F: PageFetcher> {
    fetcher: F,
    total_len: usize,
    total_pages: usize,
    max_pages: usize,
    expected_page_hashes: Option<Vec<u64>>,
    state: Mutex<ClockCacheState>,
}

impl<F: PageFetcher> PagedCacheBacking<F> {
    /// Create a bounded 4KiB `PagedCacheBacking` holding at most `max_pages` resident 4KiB pages.
    ///
    /// When `expected_page_hashes` is `Some(hashes)`, its length must equal `total_len.div_ceil(4096)`,
    /// and every fetched 4KiB page is verified against `hashes[page_index]` prior to caching.
    pub fn new(
        fetcher: F,
        max_pages: usize,
        expected_page_hashes: Option<Vec<u64>>,
    ) -> io::Result<Self> {
        if max_pages == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "PagedCacheBacking max_pages must be >= 1",
            ));
        }
        let total_len = fetcher.total_len();
        let total_pages = total_len.div_ceil(PAGE_SIZE);
        if let Some(ref hashes) = expected_page_hashes {
            if hashes.len() != total_pages {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "page hash count {} does not match total 4KiB pages {}",
                        hashes.len(),
                        total_pages
                    ),
                ));
            }
        }
        Ok(Self {
            fetcher,
            total_len,
            total_pages,
            max_pages,
            expected_page_hashes,
            state: Mutex::new(ClockCacheState::with_capacity(max_pages, total_pages)),
        })
    }

    /// Create a verified `PagedCacheBacking` preconfigured for `< 300KB` `wasm32` memory budgets
    /// ([`DEFAULT_WASM32_CACHE_PAGES`] = 48 pages = 192 KiB max resident page buffer).
    pub fn with_wasm32_budget(fetcher: F, expected_page_hashes: Vec<u64>) -> io::Result<Self> {
        Self::new(
            fetcher,
            DEFAULT_WASM32_CACHE_PAGES,
            Some(expected_page_hashes),
        )
    }

    /// Create an unverified bounded `PagedCacheBacking` without a page hash list.
    pub fn unverified(fetcher: F, max_pages: usize) -> io::Result<Self> {
        Self::new(fetcher, max_pages, None)
    }

    /// Logical total byte size of the backing resource.
    pub fn total_len(&self) -> usize {
        self.total_len
    }

    /// Returns `true` when `total_len == 0`.
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    /// Total number of logical 4KiB pages spanning `total_len`.
    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    /// Maximum number of resident 4KiB pages permitted in the bounded cache.
    pub fn max_pages(&self) -> usize {
        self.max_pages
    }

    /// Upper bound on resident page payload bytes (`max_pages.saturating_mul(4096)`).
    pub fn max_cache_bytes(&self) -> usize {
        self.max_pages.saturating_mul(PAGE_SIZE)
    }

    /// Exact cumulative count of physical 4KiB page fetches issued to the underlying [`PageFetcher`].
    pub fn pages_fetched(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pages_fetched
    }

    /// Exact cumulative count of 4KiB page accesses satisfied directly from the resident cache.
    pub fn cache_hits(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cache_hits
    }

    /// Exact cumulative count of Clock page evictions performed when inserting into a full cache.
    pub fn cache_evictions(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cache_evictions
    }

    /// Current number of resident 4KiB pages in the cache (`<= max_pages`).
    pub fn resident_pages(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .len()
    }

    /// Current total byte footprint of resident cached page buffers.
    pub fn resident_cache_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .iter()
            .map(|s| s.data.len())
            .sum()
    }

    /// Check whether `page_index` is currently resident in the bounded cache without perturbing LRU bits.
    pub fn is_page_resident(&self, page_index: usize) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .page_to_slot
            .contains_key(&page_index)
    }

    /// Shared reference to the underlying [`PageFetcher`].
    pub fn fetcher(&self) -> &F {
        &self.fetcher
    }

    /// Mutable reference to the underlying [`PageFetcher`].
    pub fn fetcher_mut(&mut self) -> &mut F {
        &mut self.fetcher
    }

    #[inline]
    fn expected_page_len(&self, page_index: usize) -> usize {
        (self.total_len - page_index * PAGE_SIZE).min(PAGE_SIZE)
    }

    fn ensure_page_cached(
        fetcher: &F,
        total_len: usize,
        max_pages: usize,
        expected_hashes: &Option<Vec<u64>>,
        state: &mut ClockCacheState,
        page_index: usize,
    ) -> io::Result<usize> {
        if let Some(&slot_idx) = state.page_to_slot.get(&page_index) {
            state.slots[slot_idx].referenced = true;
            state.cache_hits += 1;
            return Ok(slot_idx);
        }

        let expected_len = (total_len - page_index * PAGE_SIZE).min(PAGE_SIZE);
        let mut buf = vec![0u8; expected_len];
        let got_len = fetcher.fetch_page(page_index, &mut buf)?;
        state.pages_fetched += 1;
        if got_len != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "short fetch on 4KiB page {page_index}: expected {expected_len} bytes, got {got_len}"
                ),
            ));
        }

        if let Some(ref hashes) = expected_hashes {
            let expected_fnv1a = hashes[page_index];
            let actual_fnv1a = fnv1a(&buf);
            if actual_fnv1a != expected_fnv1a {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    CorruptPageError {
                        page_index,
                        expected_fnv1a,
                        actual_fnv1a,
                    },
                ));
            }
        }

        if state.slots.len() < max_pages {
            let slot_idx = state.slots.len();
            state.slots.push(CacheSlot {
                page_index,
                referenced: true,
                data: buf.into_boxed_slice(),
            });
            state.page_to_slot.insert(page_index, slot_idx);
            Ok(slot_idx)
        } else {
            loop {
                let hand = state.clock_hand;
                if state.slots[hand].referenced {
                    state.slots[hand].referenced = false;
                    state.clock_hand = (hand + 1) % max_pages;
                } else {
                    let evicted_page = state.slots[hand].page_index;
                    state.page_to_slot.remove(&evicted_page);
                    state.slots[hand] = CacheSlot {
                        page_index,
                        referenced: true,
                        data: buf.into_boxed_slice(),
                    };
                    state.page_to_slot.insert(page_index, hand);
                    state.clock_hand = (hand + 1) % max_pages;
                    state.cache_evictions += 1;
                    return Ok(hand);
                }
            }
        }
    }

    fn validate_bounds(&self, offset: usize, len: usize) -> io::Result<usize> {
        let end = offset.checked_add(len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read_range offset + len overflow",
            )
        })?;
        if end > self.total_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "read_range({offset}..{end}) exceeds backing length {}",
                    self.total_len
                ),
            ));
        }
        Ok(end)
    }

    /// Read `[offset .. offset + len]` on demand, fetching and FNV-1a-verifying only the touched
    /// 4KiB pages and seamlessly stitching reads that straddle one or more 4KiB page boundaries.
    pub fn read_range(&self, offset: usize, len: usize) -> io::Result<Cow<'_, [u8]>> {
        let end = self.validate_bounds(offset, len)?;
        if len == 0 {
            return Ok(Cow::Borrowed(&[]));
        }

        let first_page = offset / PAGE_SIZE;
        let last_page = (end - 1) / PAGE_SIZE;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(len);

        for page_idx in first_page..=last_page {
            let slot_idx = Self::ensure_page_cached(
                &self.fetcher,
                self.total_len,
                self.max_pages,
                &self.expected_page_hashes,
                &mut state,
                page_idx,
            )?;
            let page_base = page_idx * PAGE_SIZE;
            let s = offset.saturating_sub(page_base);
            let e = (end - page_base).min(self.expected_page_len(page_idx));
            out.extend_from_slice(&state.slots[slot_idx].data[s..e]);
        }

        debug_assert_eq!(out.len(), len);
        Ok(Cow::Owned(out))
    }

    /// Exclusive-borrow variant of [`Self::read_range`] that returns zero-copy [`Cow::Borrowed`]
    /// whenever `[offset .. offset + len]` falls within a single 4KiB page, and [`Cow::Owned`]
    /// when stitching across a 4KiB page boundary.
    pub fn read_range_mut(&mut self, offset: usize, len: usize) -> io::Result<Cow<'_, [u8]>> {
        let end = self.validate_bounds(offset, len)?;
        if len == 0 {
            return Ok(Cow::Borrowed(&[]));
        }

        let first_page = offset / PAGE_SIZE;
        let last_page = (end - 1) / PAGE_SIZE;
        let total_len = self.total_len;
        let max_pages = self.max_pages;
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(|e| e.into_inner());

        if first_page == last_page {
            let slot_idx = Self::ensure_page_cached(
                &self.fetcher,
                total_len,
                max_pages,
                &self.expected_page_hashes,
                state,
                first_page,
            )?;
            let page_base = first_page * PAGE_SIZE;
            let s = offset - page_base;
            let e = end - page_base;
            return Ok(Cow::Borrowed(&state.slots[slot_idx].data[s..e]));
        }

        let mut out = Vec::with_capacity(len);
        for page_idx in first_page..=last_page {
            let slot_idx = Self::ensure_page_cached(
                &self.fetcher,
                total_len,
                max_pages,
                &self.expected_page_hashes,
                state,
                page_idx,
            )?;
            let page_base = page_idx * PAGE_SIZE;
            let s = offset.saturating_sub(page_base);
            let e = (end - page_base).min((total_len - page_base).min(PAGE_SIZE));
            out.extend_from_slice(&state.slots[slot_idx].data[s..e]);
        }
        Ok(Cow::Owned(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_backing_cross_boundary_and_single_bit_flip_detection() {
        let total = PAGE_SIZE * 5 + 321;
        let raw: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let hashes = compute_page_fnv1a_list(&raw);
        let mut backing =
            PagedCacheBacking::new(VirtualByteFetcher::new(raw.clone()), 3, Some(hashes)).unwrap();

        // Single-page zero-copy via read_range_mut
        let single = backing.read_range_mut(100, 200).unwrap();
        assert!(matches!(single, Cow::Borrowed(_)));
        assert_eq!(&single[..], &raw[100..300]);
        assert_eq!(backing.pages_fetched(), 1);

        // Cross-4KiB boundary spanning pages 0, 1, 2 (page 0 already cached -> only 2 new fetches!)
        let span = backing.read_range(4090, 4110).unwrap();
        assert_eq!(&span[..], &raw[4090..8200]);
        assert_eq!(backing.pages_fetched(), 3);
        assert_eq!(backing.cache_hits(), 1);

        // Flip 1 bit in untouched page 4 -> must fail with CorruptPageError
        backing.fetcher_mut().flip_bit(PAGE_SIZE * 4 + 17, 3);
        let err = backing.read_range(PAGE_SIZE * 4 + 10, 32).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let cpe = as_corrupt_page_error(&err).expect("downcast CorruptPageError");
        assert_eq!(cpe.page_index, 4);
        assert_ne!(cpe.expected_fnv1a, cpe.actual_fnv1a);
        assert!(!backing.is_page_resident(4));
    }
}
