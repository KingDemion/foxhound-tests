//! Prototype allocator for sparse title-descriptor remapping on hosts whose
//! shader-visible view heap is smaller than the title's heap.
//!
//! The final host descriptor is permanently reserved as the null descriptor.
//! The remaining slots are split into an identity range and a sparse overflow
//! region. Runtime mirroring, GPU table publication, and fence-safe retirement
//! are deliberately owned by the integration layer rather than this allocator.

use std::collections::HashMap;

/// Maps title descriptor indices onto a bounded host heap.
///
/// `host_count` includes the permanent null descriptor at its final index.
/// The first `direct_limit` usable slots retain identity mapping; the remaining
/// usable slots form a compact overflow region for higher title indices.
#[derive(Debug)]
pub(crate) struct OverflowMap {
    direct: u32,
    null_slot: u32,
    by_title: HashMap<u32, u32>,
    by_host: Vec<Option<u32>>,
    free: Vec<u32>,
}

impl OverflowMap {
    /// Reserves `overflow_capacity` slots, excluding the permanent null slot.
    pub(crate) fn new(host_count: u32, overflow_capacity: u32) -> Option<Self> {
        if host_count < 2 || overflow_capacity == 0 || overflow_capacity >= host_count - 1 {
            return None;
        }
        let null_slot = host_count - 1;
        let direct = null_slot - overflow_capacity;
        let free = (direct..null_slot).rev().collect();
        Some(Self {
            direct,
            null_slot,
            by_title: HashMap::new(),
            by_host: vec![None; null_slot as usize],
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
        debug_assert!(host >= self.direct && host < self.null_slot);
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

    pub(crate) fn null_slot(&self) -> u32 {
        self.null_slot
    }

    pub(crate) fn available(&self) -> usize {
        self.free.len()
    }

    /// Builds the GPU-readable title-index -> host-index table image.
    ///
    /// Unmapped entries point to the permanent null descriptor. The caller
    /// owns upload/publication and must not publish this snapshot while
    /// mappings can be mutated concurrently.
    pub(crate) fn table(&self, title_count: u32) -> Vec<u32> {
        (0..title_count)
            .map(|title| self.get(title).unwrap_or(self.null_slot))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::OverflowMap;

    #[test]
    fn direct_slots_keep_identity_and_null_is_reserved() {
        let mut map = OverflowMap::new(16, 4).unwrap();
        for title in 0..11 {
            assert_eq!(map.map(title), Some(title));
        }
        assert_eq!(map.direct_limit(), 11);
        assert_eq!(map.null_slot(), 15);
        assert_eq!(map.available(), 4);
    }

    #[test]
    fn overflow_slots_are_compact_stable_distinct_and_exclude_null() {
        let mut map = OverflowMap::new(16, 4).unwrap();
        let a = map.map(100).unwrap();
        let b = map.map(101).unwrap();
        assert_ne!(a, b);
        assert!((11..15).contains(&a));
        assert!((11..15).contains(&b));
        assert_ne!(a, map.null_slot());
        assert_ne!(b, map.null_slot());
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
        assert_eq!(map.null_slot(), 15);
    }

    #[test]
    fn gpu_table_keeps_identity_and_sends_unmapped_slots_to_null() {
        let mut map = OverflowMap::new(16, 4).unwrap();
        let mapped = map.map(100).unwrap();
        let table = map.table(128);
        assert_eq!(&table[..11], &(0..11).collect::<Vec<_>>());
        assert_eq!(table[11], 15);
        assert_eq!(table[99], 15);
        assert_eq!(table[100], mapped);
        assert_eq!(table[101], 15);
    }

    #[test]
    fn invalid_partitions_are_rejected() {
        assert!(OverflowMap::new(0, 0).is_none());
        assert!(OverflowMap::new(1, 0).is_none());
        assert!(OverflowMap::new(8, 0).is_none());
        assert!(OverflowMap::new(8, 7).is_none());
        assert!(OverflowMap::new(8, 8).is_none());
        assert!(OverflowMap::new(8, 9).is_none());
    }
}
