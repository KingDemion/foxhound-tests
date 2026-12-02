//! Prototype allocator for sparse title-descriptor remapping on hosts whose
//! shader-visible view heap is smaller than the title's heap.
//!
//! This is deliberately not wired into descriptor mirroring or shader emission
//! yet. The runtime must update the matching GPU-visible indirection table and
//! keep mappings alive until every submitted command list that can use them has
//! completed. Keeping those lifetime rules out of this allocator makes the
//! allocation policy independently testable.

use std::collections::HashMap;

/// Maps title descriptor indices onto a bounded host heap.
///
/// The first direct host slots retain identity mapping. The remaining host
/// slots form a compact overflow region for title indices at or above direct.
#[derive(Debug)]
pub(crate) struct OverflowMap {
    direct: u32,
    host_count: u32,
    by_title: HashMap<u32, u32>,
    by_host: Vec<Option<u32>>,
    free: Vec<u32>,
}

impl OverflowMap {
    /// Reserves overflow_capacity host slots for sparse title indices.
    pub(crate) fn new(host_count: u32, overflow_capacity: u32) -> Option<Self> {
        if host_count == 0 || overflow_capacity == 0 || overflow_capacity >= host_count {
            return None;
        }
        let direct = host_count - overflow_capacity;
        let free = (direct..host_count).rev().collect();
        Some(Self {
            direct,
            host_count,
            by_title: HashMap::new(),
            by_host: vec![None; host_count as usize],
            free,
        })
    }

    /// Returns the physical host slot, allocating a stable overflow slot.
    /// None means the overflow region is full.
    pub(crate) fn map(&mut self, title: u32) -> Option<u32> {
        if title < self.direct {
            return Some(title);
        }
        if let Some(&host) = self.by_title.get(&title) {
            return Some(host);
        }
        let host = self.free.pop()?;
        debug_assert!(host >= self.direct && host < self.host_count);
        debug_assert!(self.by_host[host as usize].is_none());
        self.by_host[host as usize] = Some(title);
        self.by_title.insert(title, host);
        Some(host)
    }

    /// Looks up a mapping without allocating.
    pub(crate) fn get(&self, title: u32) -> Option<u32> {
        if title < self.direct {
            Some(title)
        } else {
            self.by_title.get(&title).copied()
        }
    }

    /// Releases an overflow mapping after all GPU work using it has completed.
    pub(crate) fn release(&mut self, title: u32) -> bool {
        if title < self.direct {
            return false;
        }
        let Some(host) = self.by_title.remove(&title) else {
            return false;
        };
        self.by_host[host as usize] = None;
        self.free.push(host);
        true
    }

    pub(crate) fn direct_limit(&self) -> u32 {
        self.direct
    }

    pub(crate) fn available(&self) -> usize {
        self.free.len()
    }

    /// Builds the CPU image for a GPU-readable title-index -> host-index table.
    ///
    /// Unmapped title slots point at the caller-provided, permanently-null
    /// host descriptor. The caller owns upload/publication and must not publish
    /// this snapshot while mappings can be mutated concurrently.
    pub(crate) fn table(&self, title_count: u32, null_slot: u32) -> Vec<u32> {
        (0..title_count)
            .map(|title| self.get(title).unwrap_or(null_slot))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::OverflowMap;

    #[test]
    fn direct_slots_keep_identity() {
        let mut map = OverflowMap::new(16, 4).unwrap();
        for title in 0..12 {
            assert_eq!(map.map(title), Some(title));
        }
        assert_eq!(map.direct_limit(), 12);
        assert_eq!(map.available(), 4);
    }

    #[test]
    fn overflow_slots_are_compact_stable_and_distinct() {
        let mut map = OverflowMap::new(16, 4).unwrap();
        let a = map.map(100).unwrap();
        let b = map.map(101).unwrap();
        assert_ne!(a, b);
        assert!((12..16).contains(&a));
        assert!((12..16).contains(&b));
        assert_eq!(map.map(100), Some(a));
        assert_eq!(map.get(101), Some(b));
        assert_eq!(map.available(), 2);
    }

    #[test]
    fn exhausted_overflow_fails_closed() {
        let mut map = OverflowMap::new(16, 2).unwrap();
        assert!(map.map(100).is_some());
        assert!(map.map(101).is_some());
        assert_eq!(map.map(102), None);
        assert_eq!(map.get(102), None);
    }

    #[test]
    fn released_slot_can_be_reused_without_aliasing_live_mapping() {
        let mut map = OverflowMap::new(16, 2).unwrap();
        let a = map.map(100).unwrap();
        let b = map.map(101).unwrap();
        assert!(map.release(100));
        assert!(!map.release(100));
        let c = map.map(102).unwrap();
        assert_eq!(c, a);
        assert_eq!(map.get(101), Some(b));
        assert_ne!(b, c);
    }

    #[test]
    fn gpu_table_keeps_identity_and_sends_unmapped_slots_to_null() {
        let mut map = OverflowMap::new(16, 4).unwrap();
        let mapped = map.map(100).unwrap();
        let table = map.table(128, 15);
        assert_eq!(&table[..12], &(0..12).collect::<Vec<_>>());
        assert_eq!(table[12], 15);
        assert_eq!(table[99], 15);
        assert_eq!(table[100], mapped);
        assert_eq!(table[101], 15);
    }

    #[test]
    fn invalid_partitions_are_rejected() {
        assert!(OverflowMap::new(0, 0).is_none());
        assert!(OverflowMap::new(8, 0).is_none());
        assert!(OverflowMap::new(8, 8).is_none());
        assert!(OverflowMap::new(8, 9).is_none());
    }
}
