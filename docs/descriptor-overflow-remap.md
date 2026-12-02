# Descriptor heap overflow remapping (draft)

## Confirmed failure mode

A run reported:

    host view heap capped at 1000000; views past it read a null slot count=1245184

The renderer preserves title descriptor indices in the host heap. On a host
capped at one million descriptors, the shader translator clamps larger
indices to the null slot. Raising the heap size is not a safe fix: the driver
has already rejected a larger shader-visible heap.

## Proposed direction

Use sparse indirection for the title's high descriptor indices:

1. Keep a low range of host slots identity-mapped for the common case.
2. Reserve an explicit range of the existing host heap for overflow mappings.
   Keep the identity limit, overflow range, dynamic per-draw reservation, and
   permanent null slot as separate boundaries; the null slot is never allocated.
3. Mirror descriptor writes, copies, and placed-heap write-watch changes into
   the mapped physical slot, not the title index.
4. Publish a dedicated GPU-readable title-index-to-host-index buffer (kept
   separate from the existing stride/address metadata buffer). Shader heap
   handles must load this mapping before applying the host null-slot bounds
   check. The CPU-side allocator exposes a table-image builder that maps unmapped
   indices and any reserved gap to the permanent null slot.
5. Keep mappings stable while any submitted command list can reference them.
   Recycle an overflow slot only after the relevant GPU fence has completed.
6. On cache exhaustion, fail closed to the null descriptor and count/report
   the miss; never generate an out-of-bounds descriptor access.

The first implementation slice is descriptor/overflow.rs: a testable allocator
for the identity range and an explicitly reserved sparse overflow range. It
keeps the dynamic per-draw reservation separate from overflow capacity and
excludes the permanent null descriptor. It is not yet connected to
HostHeap::mirror, sync_heaps, descriptor-copy interception, shader emission,
or fence retirement. Those are required before this can
fix the in-game symptom.

## Integration hazards

- sync_heaps currently limits changed-record mirroring to
  min(title_count, host.count()); remapping must be applied before this cutoff.
- heap_handle_at currently clamps indices to the null slot. It must first
  consult the indirection table, then clamp the physical index.
- Dynamic slots are also used for per-draw tables. Overflow capacity must be
  budgeted against observed table demand; blindly consuming all dynamic slots
  can replace texture corruption with dropped draws.
- Descriptor copies and raw writes into placed heaps must update the same map.
- A mapping cannot be recycled merely because the title rewrote a slot. GPU
  submissions already in flight may still read the old mapping.

## Host-capacity constraint confirmed in the current allocator

The current `HostHeap::new` path does not leave an overflow range available:

- `probe_view_limit` selects the physical host view-heap limit (for the capped
  case, 1,000,000 descriptors, with the final slot used as null).
- `dynamic_slots(count, null)` reserves the dynamic descriptor-table region
  first.
- When the title heap is larger than the remaining range, `fitted` becomes
  `null - extra`; the host heap is then created at the fixed physical size.
  The title-visible identity range ends immediately before the dynamic range.

Consequently, choosing `overflow_start = direct_limit` would overlap live
per-draw table capacity, while placing overflow after the dynamic range would
run into the permanent null slot. The allocator prototype's explicit partition
API is correct in isolation, but the runtime cannot instantiate a non-empty
overflow partition under this existing layout without changing the capacity
policy.

That policy needs measured bounds for both (a) the title slots actually used
by shaders, including computed-index buffer/texture accesses, and (b) peak
simultaneous dynamic table demand. A safe implementation must reserve all
three ranges—direct, overflow, and dynamic—plus null within the probed physical
heap limit, and must fail closed if the measured/selected budgets cannot fit.
Do not silently shrink the dynamic range or assume the title's highest written
slot is its highest shader-visible index.

## Fence-retirement primitive

The allocator now also has a fence-delayed retirement path: `retire_after`
marks a title mapping with its last-use fence, and `collect(completed_fence)`
returns its physical slot to the free pool only after that fence completes.
Repeated retirement requests retain the greatest fence value. A lookup of a
still-live mapping cancels its pending retirement, preserving the mapping
rather than allowing a slot to be reassigned underneath it. The immediate
`release` operation remains available only to callers that have already
waited for every referencing submission.

This is still an allocator-level primitive, not runtime fence integration:
the D3D12 submission tracker must provide a fence value from the correct
queue domain, and descriptor updates/mapping-table publication must be
versioned or deferred so in-flight work cannot observe a rewritten physical
slot. The current renderer does not call these methods yet.

## Draft status

This PR is an intentionally incomplete prototype to review the mapping
policy and tests before wiring it into the Windows/D3D12 renderer. It does
not claim to fix the runtime yet. Next steps are to add a dedicated upload/default-heap mapping resource and
root-SRV binding, route every mirror path through the allocator, add
fence-safe retirement, then run Windows GPU tests and an A/B capture on a
capped NVIDIA heap.


## Explicit heap budget candidate (not yet runtime-selected)

For the measured capped-host case, a candidate that preserves the currently
measured dynamic-table reservation is:

| Physical range | Slots | Purpose |
|---|---:|---|
| 0..475,712 | 475,712 | Identity-mapped title descriptors |
| 475,712..606,783 | 131,071 | Sparse overflow descriptors |
| 606,783..999,999 | 393,216 | Dynamic per-draw descriptor tables |
| 999,999 | 1 | Permanent null descriptor |

The allocator now has a pure HeapLayout validator for this four-boundary
budget. It rejects a layout if either the requested overflow or dynamic
capacity would overlap the null descriptor. It does not choose the identity
limit itself: that must be based on the maximum shader-visible title index,
not merely the highest descriptor write observed. Likewise, the 393,216
dynamic slots are a measured workload reservation, not a universal guarantee.

This is a budget proof/test for the proposed layout, **not yet a change to
HostHeap::new**. The live dynamic allocator currently assumes dynamic
physical slots begin at HostHeap::count; inserting an overflow range requires
updating every dynamic allocation, release, mirror, write-watch, placed-heap,
and adaptive-split index calculation to use the new dynamic_start. Until
those paths are converted together, changing the heap's physical boundaries
would corrupt per-draw tables. The current runtime layout therefore remains
unchanged.
