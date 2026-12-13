//! P3.3: TIFF physical-tile cache with atomic LRU/accounting state.

use crate::terrain::tiling::touch_lru;
use std::{collections::{HashMap, VecDeque}, hash::Hash, sync::{Mutex, MutexGuard}};

/// Stable physical identity: (IFD/overview index, physical tile x, tile y).
pub type CogTileCacheKey = (u32, u32, u32);

#[derive(Debug, Clone, Default)]
pub struct CogCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub memory_used_bytes: u64,
    pub memory_budget_bytes: u64,
    pub byte_cache_used_bytes: u64,
    pub byte_cache_budget_bytes: u64,
    pub disk_cache_used_bytes: u64,
    pub disk_cache_budget_bytes: u64,
}

#[derive(PartialEq, Eq)]
pub(super) enum ExistingEntry {
    Keep,
    Replace,
}

pub(super) struct ByteBudgetLru<K, V> {
    entries: HashMap<K, V>,
    /// Least recent at the front. Every key occurs exactly once.
    lru: VecDeque<K>,
    used_bytes: u64,
    budget_bytes: u64,
}

impl<K: Copy + Eq + Hash, V> ByteBudgetLru<K, V> {
    pub(super) fn new(budget_bytes: u64) -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            used_bytes: 0,
            budget_bytes,
        }
    }

    pub(super) fn get(&mut self, key: &K) -> Option<&V> {
        let value = self.entries.get(key)?;
        touch_lru(&mut self.lru, *key);
        Some(value)
    }

    pub(super) fn insert(
        &mut self,
        key: K,
        value: V,
        existing: ExistingEntry,
        bytes: impl Fn(&V) -> u64,
    ) -> Option<u64> {
        let incoming = bytes(&value);
        return_if!(incoming > self.budget_bytes => None);
        if existing == ExistingEntry::Keep {
            return_if!(self.get(&key).is_some() => None);
        } else if let Some(old) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(bytes(&old));
            self.lru.retain(|candidate| *candidate != key);
        }

        let mut evictions = 0;
        while self.used_bytes.saturating_add(incoming) > self.budget_bytes {
            let victim = self.lru.pop_front()?;
            if let Some(old) = self.entries.remove(&victim) {
                self.used_bytes = self.used_bytes.saturating_sub(bytes(&old));
                evictions += 1;
            }
        }
        self.entries.insert(key, value);
        self.lru.push_back(key);
        self.used_bytes = self.used_bytes.saturating_add(incoming);
        Some(evictions)
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }

    field_getters! {
        pub(super) fn used_bytes(&self) -> u64 = used_bytes;
        pub(super) fn budget_bytes(&self) -> u64 = budget_bytes;
    }
}

struct CacheEntry {
    data: Vec<f32>,
    memory_bytes: usize,
}

struct CacheState {
    cache: ByteBudgetLru<CogTileCacheKey, CacheEntry>,
    high_water_bytes: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl CacheState {
    fn new(budget_bytes: u64) -> Self {
        Self {
            cache: ByteBudgetLru::new(budget_bytes),
            high_water_bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }
}

pub struct CogTileCache {
    state: Mutex<CacheState>,
    memory_budget_bytes: u64,
}

impl CogTileCache {
    pub fn new(budget_mb: u32) -> Self {
        let memory_budget_bytes = u64::from(budget_mb) * 1024 * 1024;
        Self {
            state: Mutex::new(CacheState::new(memory_budget_bytes)),
            memory_budget_bytes,
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn get(&self, key: &CogTileCacheKey) -> Option<Vec<f32>> {
        let mut state = self.lock_state();
        let data = state.cache.get(key).map(|entry| entry.data.clone());
        apply_if!(data.is_some() => state.hits += 1; otherwise state.misses += 1);
        data
    }

    pub fn insert(&self, key: CogTileCacheKey, data: Vec<f32>, memory_bytes: usize) {
        let mut state = self.lock_state();
        let entry = CacheEntry { data, memory_bytes };
        let bytes = |entry: &CacheEntry| entry.memory_bytes as u64;
        if let Some(evictions) = state.cache.insert(key, entry, ExistingEntry::Keep, bytes) {
            state.evictions += evictions;
            state.high_water_bytes = state.high_water_bytes.max(state.cache.used_bytes);
            debug_assert_eq!(
                state.cache.used_bytes,
                state.cache.entries.values().map(bytes).sum::<u64>()
            );
        }
    }

    pub fn stats(&self) -> CogCacheStats {
        let state = self.lock_state();
        CogCacheStats {
            hits: state.hits,
            misses: state.misses,
            evictions: state.evictions,
            memory_used_bytes: state.cache.used_bytes,
            memory_budget_bytes: self.memory_budget_bytes,
            byte_cache_used_bytes: 0,
            byte_cache_budget_bytes: 0,
            disk_cache_used_bytes: 0,
            disk_cache_budget_bytes: 0,
        }
    }

    pub fn high_water_bytes(&self) -> u64 {
        self.lock_state().high_water_bytes
    }

    pub fn clear(&self) {
        *self.lock_state() = CacheState::new(self.memory_budget_bytes);
    }

    pub fn memory_used(&self) -> u64 {
        self.lock_state().cache.used_bytes
    }

    pub fn memory_budget(&self) -> u64 {
        self.memory_budget_bytes
    }

    pub fn tile_count(&self) -> usize {
        self.lock_state().cache.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn duplicate_and_oversize_inserts_do_not_evict_resident_tiles() {
        let cache = CogTileCache::new(1);
        let a = (0, 0, 0);
        let b = (0, 1, 0);
        cache.insert(a, vec![1.0], 700 * 1024);
        cache.insert(b, vec![2.0], 300 * 1024);
        cache.insert(a, vec![9.0], 700 * 1024);
        cache.insert((0, 2, 0), vec![3.0], 2 * 1024 * 1024);
        assert_eq!(cache.get(&a), Some(vec![1.0]));
        assert_eq!(cache.get(&b), Some(vec![2.0]));
        assert_eq!(cache.memory_used(), 1000 * 1024);
    }

    #[test]
    fn runtime_get_touch_drives_true_lru_eviction() {
        let cache = CogTileCache::new(1);
        let a = (0, 0, 0);
        let b = (0, 1, 0);
        let c = (1, 0, 0);
        cache.insert(a, vec![1.0], 400 * 1024);
        cache.insert(b, vec![2.0], 400 * 1024);
        assert!(cache.get(&a).is_some());
        cache.insert(c, vec![3.0], 400 * 1024);
        assert!(cache.get(&a).is_some());
        assert!(cache.get(&b).is_none());
        assert!(cache.get(&c).is_some());
    }

    #[test]
    fn concurrent_insert_accounting_is_atomic_and_bounded() {
        let cache = Arc::new(CogTileCache::new(1));
        let barrier = Arc::new(Barrier::new(9));
        let mut threads = Vec::new();
        for x in 0..8 {
            let cache = cache.clone();
            let barrier = barrier.clone();
            threads.push(std::thread::spawn(move || {
                barrier.wait();
                cache.insert((0, x, 0), vec![x as f32], 256 * 1024);
            }));
        }
        barrier.wait();
        for thread in threads {
            thread.join().unwrap();
        }
        assert!(cache.memory_used() <= cache.memory_budget());
        assert!(cache.high_water_bytes() <= cache.memory_budget());
        assert_eq!(cache.memory_used(), cache.tile_count() as u64 * 256 * 1024);
    }
}
