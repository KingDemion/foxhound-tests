//! Prototype allocator for sparse title-descriptor remapping on hosts whose
//! shader-visible view heap is smaller than the title's heap.
//!
//! The final host descriptor is permanently reserved as the null descriptor.
//! This module provides CPU-side allocation and fence-delayed retirement
//! primitives; runtime mirroring, GPU table publication, and D3D12 fence
//! integration remain responsibilities of the integration layer.

use std::collections::HashMap;


/// A complete, non-overlapping partition of a capped shader-visible view heap.
///
/// Physical layout is identity descriptors, sparse overflow descriptors,
/// dynamic per-draw descriptors, then the permanent null descriptor. The
/// caller supplies measured budgets; this type never silently reduces the
/// dynamic-table reservation to make overflow fit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HeapLayout {
    pub(crate) direct_limit: u32,
    pub(crate) overflow_start: u32,
    pub(crate) overflow_capacity: u32,
    pub(crate) dynamic_start: u32,
    pub(crate) dynamic_capacity: u32,
    pub(crate) null_slot: u32,
}

impl HeapLayout {
    /// Builds a layout ending at null_slot. Returns None if any requested
    /// region does not fit or if the arithmetic overflows.
    pub(crate) fn new(
        direct_limit: u32,
        overflow_capacity: u32,
        dynamic_capacity: u32,
        null_slot: u32,
    ) -> Option<Self> {
        if direct_limit == 0 || overflow_capacity == 0 || dynamic_capacity == 0 {
            return None;
        }
        let dynamic_start = direct_limit.checked_add(overflow_capacity)?;
        let dynamic_end = dynamic_start.checked_add(dynamic_capacity)?;
        if dynamic_end > null_slot {
            return None;
        }
        Some(Self {
            direct_limit,
            overflow_start: direct_limit,
            overflow_capacity,
            dynamic_start,
            dynamic_capacity,
            null_slot,
        })
    }
}

/// Maps title descriptor indices onto a bounded host heap.
///
/// The first `direct_limit` title slots retain identity mapping. A separately
/// reserved physical range holds sparse overflow mappings; unmapped indices
/// outside the identity range resolve to the permanent null descriptor.
#[derive(Debug)]
pub(crate) struct OverflowMap {
    direct: u32,
    null_slot: u32,
    by_title: HashMap<u32, u32>,
    /// Highest submission fence that may still reference each retiring title slot.
    retiring: HashMap<u32, u64>,
    free: Vec<u32>,
}

impl OverflowMap {
    /// Reserves an explicit physical range for overflow mappings.
    ///
    /// `direct_limit` is the first title index not preserved by identity;
    /// `overflow_start..overflow_start + overflow_capacity` is the physical
    /// range reserved for sparse mappings; `null_slot` is permanently null.
    /// Keeping the direct and overflow boundaries separate prevents consuming
    /// dynamic descriptor slots reserved for per-draw tables.
    pub(crate) fn new(
        direct_limit: u32,
        overflow_start: u32,
        overflow_capacity: u32,
        null_slot: u32,
    ) -> Option<Self> {
        let overflow_end = overflow_start.checked_add(overflow_capacity)?;
        if direct_limit > overflow_start || overflow_capacity == 0 || overflow_end > null_slot {
            return None;
        }
        let free = (overflow_start..overflow_end).rev().collect();
        Some(Self {
            direct: direct_limit,
            null_slot,
            by_title: HashMap::new(),
            retiring: HashMap::new(),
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
            // A slot pending retirement remains stable until its last-use fence
            // completes; a new lookup cancels retirement rather than aliasing it.
            self.retiring.remove(&title);
            return Some(host);
        }
        let host = self.free.pop()?;
        debug_assert!(host < self.null_slot);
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

    /// Marks an overflow mapping for retirement after `fence` completes.
    ///
    /// The mapping remains live and stable until [`Self::collect`] observes
    /// that fence as completed. Repeated retirement requests extend, never
    /// shorten, the required fence.
    pub(crate) fn retire_after(&mut self, title: u32, fence: u64) -> bool {
        if title < self.direct || !self.by_title.contains_key(&title) {
            return false;
        }
        self.retiring
            .entry(title)
            .and_modify(|pending| *pending = (*pending).max(fence))
            .or_insert(fence);
        true
    }

    /// Reclaims mappings whose last-use fences have completed.
    ///
    /// `completed_fence` must be the monotonically completed GPU fence value
    /// for the queue(s) that can reference this heap. The caller must not mix
    /// unrelated queue fence domains.
    pub(crate) fn collect(&mut self, completed_fence: u64) -> usize {
        let ready: Vec<u32> = self
            .retiring
            .iter()
            .filter_map(|(&title, &fence)| (fence <= completed_fence).then_some(title))
            .collect();
        for title in &ready {
            self.retiring.remove(title);
            if let Some(host) = self.by_title.remove(title) {
                self.free.push(host);
            }
        }
        ready.len()
    }

    /// Releases an overflow mapping immediately. The caller must have already
    /// waited for every submission that could reference it.
    pub(crate) fn release(&mut self, title: u32) -> bool {
        if title < self.direct {
            return false;
        }
        let Some(host) = self.by_title.remove(&title) else {
            return false;
        };
        self.retiring.remove(&title);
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

    pub(crate) fn retiring(&self) -> usize {
        self.retiring.len()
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
        let mut map = OverflowMap::new(11, 11, 4, 15).unwrap();
        for title in 0..11 {
            assert_eq!(map.map(title), Some(title));
        }
        assert_eq!(map.direct_limit(), 11);
        assert_eq!(map.null_slot(), 15);
        assert_eq!(map.available(), 4);
    }

    #[test]
    fn overflow_slots_are_stable_distinct_and_exclude_null() {
        let mut map = OverflowMap::new(11, 11, 4, 15).unwrap();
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
        let mut map = OverflowMap::new(13, 13, 2, 15).unwrap();
        assert!(map.map(100).is_some());
        assert!(map.map(101).is_some());
        assert_eq!(map.map(102), None);
        assert_eq!(map.get(102), None);
        // Exhaustion must not disturb mappings already visible to in-flight work.
        assert_eq!(map.map(100), map.get(100));
        assert_eq!(map.map(101), map.get(101));
    }

    #[test]
    fn released_slot_can_be_reused_without_aliasing_live_mapping() {
        let mut map = OverflowMap::new(13, 13, 2, 15).unwrap();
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
        let mut map = OverflowMap::new(11, 11, 4, 15).unwrap();
        let mapped = map.map(100).unwrap();
        let table = map.table(128);
        assert_eq!(&table[..11], &(0..11).collect::<Vec<_>>());
        assert_eq!(table[11], 15);
        assert_eq!(table[99], 15);
        assert_eq!(table[100], mapped);
        assert_eq!(table[101], 15);
    }

    #[test]
    fn reserved_dynamic_gap_is_neither_identity_mapped_nor_allocated() {
        let mut map = OverflowMap::new(8, 10, 2, 15).unwrap();
        assert_eq!(map.map(7), Some(7));
        assert_eq!(map.map(8), Some(10));
        assert_eq!(map.map(9), Some(11));
        assert_eq!(map.table(12)[8], 10);
        assert_eq!(map.table(12)[9], 11);
        assert_eq!(map.table(12)[10], 15);
        assert_eq!(map.null_slot(), 15);
    }

    #[test]
    fn retired_slots_wait_for_the_last_use_fence() {
        let mut map = OverflowMap::new(2, 4, 2, 6).unwrap();
        let a = map.map(100).unwrap();
        let b = map.map(101).unwrap();
        assert!(map.retire_after(100, 8));
        assert!(map.retire_after(100, 12));
        assert_eq!(map.retiring(), 1);
        assert_eq!(map.collect(11), 0);
        assert_eq!(map.map(100), Some(a));
        assert_eq!(map.available(), 0);
        assert_eq!(map.collect(12), 1);
        assert_eq!(map.get(100), None);
        assert_eq!(map.get(101), Some(b));
        assert_eq!(map.available(), 1);
        assert_eq!(map.map(102), Some(a));
    }

    #[test]
    fn lookup_cancels_pending_retirement() {
        let mut map = OverflowMap::new(2, 4, 1, 5).unwrap();
        let slot = map.map(100).unwrap();
        assert!(map.retire_after(100, 3));
        assert_eq!(map.map(100), Some(slot));
        assert_eq!(map.collect(3), 0);
        assert_eq!(map.get(100), Some(slot));
        assert_eq!(map.retiring(), 0);
    }

    #[test]
    fn identity_mapping_does_not_consume_overflow_or_release() {
        let mut map = OverflowMap::new(2, 4, 2, 6).unwrap();
        assert_eq!(map.map(0), Some(0));
        assert_eq!(map.get(1), Some(1));
        assert!(!map.release(1));
        assert_eq!(map.available(), 2);
    }

    #[test]
    fn overflow_range_may_end_immediately_before_null() {
        let mut map = OverflowMap::new(2, 4, 2, 6).unwrap();
        assert_eq!(map.map(99), Some(4));
        assert_eq!(map.map(100), Some(5));
        assert_eq!(map.map(101), None);
        assert_eq!(map.null_slot(), 6);
    }

    #[test]
    fn invalid_or_overlapping_partitions_are_rejected() {
        assert!(OverflowMap::new(0, 0, 0, 0).is_none());
        assert!(OverflowMap::new(4, 4, 0, 7).is_none());
        assert!(OverflowMap::new(4, 4, 4, 7).is_none());
        assert!(OverflowMap::new(5, 4, 2, 7).is_none());
        assert!(OverflowMap::new(4, 4, u32::MAX, u32::MAX).is_none());
        assert!(OverflowMap::new(8, 8, 2, 15).is_some());
    }
    #[test]
    fn heap_layout_preserves_dynamic_budget_and_reserves_null() {
        // Capped 1,000,000-slot host: 475,712 identity, 131,071 overflow,
        // 393,216 dynamic, and physical slot 999,999 permanently null.
        let layout = super::HeapLayout::new(475_712, 131_071, 393_216, 999_999).unwrap();
        assert_eq!(layout.overflow_start, 475_712);
        assert_eq!(layout.dynamic_start, 606_783);
        assert_eq!(layout.dynamic_start + layout.dynamic_capacity, layout.null_slot);
        assert_eq!(layout.null_slot, 999_999);
    }

    #[test]
    fn heap_layout_rejects_budgets_that_would_steal_dynamic_or_null_slots() {
        assert!(super::HeapLayout::new(475_712, 131_072, 393_216, 999_999).is_none());
        assert!(super::HeapLayout::new(475_712, 131_071, 393_217, 999_999).is_none());
        assert!(super::HeapLayout::new(475_712, 131_071, 393_216, 999_998).is_none());
        assert!(super::HeapLayout::new(u32::MAX, 1, 1, u32::MAX).is_none());
        assert!(super::HeapLayout::new(0, 1, 1, 10).is_none());
        assert!(super::HeapLayout::new(1, 0, 1, 10).is_none());
        assert!(super::HeapLayout::new(1, 1, 0, 10).is_none());
    }

}
