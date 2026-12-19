//! Shared memory's host coherence: the flushes and invalidates Vulkan asks of mapped memory of a
//! Shared type that is not host-coherent.
//!
//! Shared storage lives in the first host-visible, host-cached memory type a buffer can use, a
//! host-coherent one first (`floor::choose`). Vulkan makes the host's writes to mapped memory of a
//! type without `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` available to the device only through
//! `vkFlushMappedMemoryRanges`, and the device's writes visible to the host only through
//! `vkInvalidateMappedMemoryRanges` ("Host Access to Device Memory Objects"). The device's make
//! reads the chosen type's `HOST_COHERENT` flag once ([`Coherence::of`]): where the type is
//! host-coherent, the device holds no [`Coherence`], keeps no ranges and makes neither call, as
//! Vulkan has them "unnecessary" there; where it is not, the device makes both calls, over the
//! ranges commands reach, as below.
//!
//! - **Before each submission**, the Shared memory its command buffers reach is flushed: each
//!   buffer, texture over a buffer, texture placed in a Shared heap's block, heap reached as
//!   below and block declared read (`CommandBuffer::declare_read_block`), as the commit found
//!   them ([`Ranges::of`]). This covers host writes made after commit and before the host value
//!   a segment waits for. The flush also covers the ranges each Managed copy-in reads
//!   (`crate::capture`). Commands on a Managed buffer with a device copy reach that copy.
//!   Only its copy-ins read its host bytes and its synchronize writes them.
//! - **Before the host can see the GPU's progress**, the Shared memory a command buffer may write
//!   is flushed, then invalidated ([`Coherence::settle`]): as it retires, before its status reads
//!   completed, a wait for it returns or its completed handlers run; and, for every command buffer
//!   in flight, before a shared event's value a GPU signal raised reaches a listener,
//!   `signaledValue` or a wait for it. The flush first keeps the host's own writes to those ranges, which Vulkan leaves
//!   undefined when a range written by the host is invalidated without a flush.
//! - **The runtime's own host accesses** of the Shared type: the bytes `replace_region` writes into
//!   a staging span are flushed before the copy is recorded; those a copy into a span wrote are
//!   invalidated before `get_bytes` reads them; and the zero source is flushed once, at its make.
//!
//! What a command buffer may write ([`Writes`]): each Shared buffer a command writes, or a
//! texture over one or placed in a Shared heap's block, as the command names it (a blit's
//! destination, a binding its function's interface writes, a `use_resource` with a write, a
//! render pass's attachment, a visibility result buffer, a synchronize's target); each heap's
//! block it keeps other than by a declaration; and, where a command may write through something
//! other than its bound slots (`CommandBuffer::writes_unbound`), each heap's block it declares
//! (`use_heap`) and each texture over a Shared buffer in an image of its own that it keeps. A
//! texture over a Shared buffer counts as its own bytes in the buffer
//! (`TextureObject::shared_range`: its bound image bytes in place, or its rows' span for a copied
//! single-plane image; the whole buffer for a texture buffer or a two-plane texture whose second
//! plane lives elsewhere in the buffer), and one placed in a heap's block as its image's bytes
//! there. A texture in an image of its own needs no rule of its own: the
//! copy back that brings its image to its buffer is owed only by a command of the command
//! buffer that wrote it, which names the texture, and is recorded in that command's segment,
//! before the next command that reaches the buffer or at the segment's end (`crate::over`). A
//! range a command reaches only through an address, with no binding or declaration naming it,
//! is neither flushed nor invalidated.
//!
//! A heap's block that is declared alone is reached through addresses alone: its buffers bound
//! to slots, and its textures over them, name their own bytes as any buffer does. So it is
//! flushed before a submission only where a command of the command buffer may read or write
//! through an address outside its slots (`CommandBuffer::reads_unbound`, `writes_unbound`: the
//! translator proves which functions never do), and settled only where one may write so.
//! A command buffer can thus declare a heap covering guest pages and bind a buffer in it
//! without paying for cache maintenance on the rest of the heap.
//!
//! Ranges are of the pool's Shared allocations, the runtime's own, and any non-coherent
//! host-pointer imports (`Own::Import { vk_mapped: true }`), which the runtime maps whole,
//! widened to whole multiples of the device's `nonCoherentAtomSize`: within a block, since a pool
//! block starts and ends at multiples of 64 KiB and a host-pointer import is mapped whole from 0
//! to its allocation size (so `Range::widened` clamps to `memory.len`). A coherent pointer import
//! is never mapped or flushed, and on a device that holds a [`Coherence`] the runtime imports no
//! dma-buf (`crate::import`), whose pages the consumer writes through its own cached mapping,
//! which no flush reaches.
//! Each call is counted, with its bytes, in [`Metrics`](crate::Metrics)'s `shared_flushes`,
//! `shared_flushed_bytes`, `shared_invalidates` and `shared_invalidated_bytes`; a call that fails
//! in `shared_coherence_failures`. Each flush's bytes are counted once more by its [`Point`], so
//! `shared_reach_flushed_bytes`, `shared_retire_flushed_bytes`, `shared_event_flushed_bytes`
//! and `shared_staging_flushed_bytes` sum to `shared_flushed_bytes`, a settle's flush counted
//! once at its point; and the host time inside each call, read by [`host_time`] at its call and
//! at its return, in `shared_flush_nanos` or `shared_invalidate_nanos`.

use crate::device::{lock, Core};
use crate::memory::{Memory, MemoryClass};
use crate::times::host_time;
use ash::vk;
use std::sync::{Arc, Mutex, Weak};

/// The most ranges a call names from an array on the stack; a call naming more collects them.
const ON_STACK: usize = 8;

/// A range of mapped memory: its allocation, and its first and end bytes there, each a multiple
/// of the device's `nonCoherentAtomSize` or the allocation's end.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "coherence-trace"),
    derive(PartialEq, Eq, PartialOrd, Ord)
)]
pub(crate) struct Range {
    memory: vk::DeviceMemory,
    start: u64,
    end: u64,
    #[cfg(feature = "coherence-trace")]
    trace: [u64; 3], // original range count, original bytes, atom-aligned bytes
}

#[cfg(feature = "coherence-trace")]
impl PartialEq for Range {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

#[cfg(feature = "coherence-trace")]
impl Eq for Range {}

#[cfg(feature = "coherence-trace")]
impl PartialOrd for Range {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(feature = "coherence-trace")]
impl Ord for Range {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.memory, self.start, self.end).cmp(&(other.memory, other.start, other.end))
    }
}

impl Range {
    /// The `len` bytes at `offset` of `memory`, widened to whole atoms of `atom` bytes and cut at
    /// `limit`, a multiple of `atom` or the allocation's end; `None` for no bytes.
    pub(crate) fn widened(
        memory: vk::DeviceMemory,
        offset: u64,
        len: u64,
        limit: u64,
        atom: u64,
    ) -> Option<Range> {
        if len == 0 {
            return None;
        }
        Some(Range {
            memory,
            start: offset - offset % atom,
            end: (offset + len).next_multiple_of(atom).min(limit),
            #[cfg(feature = "coherence-trace")]
            trace: [
                1,
                len,
                (offset + len).next_multiple_of(atom).min(limit) - (offset - offset % atom),
            ],
        })
    }

    /// Of a block's memory, the `len` bytes at `offset` in the block: where the block is Shared
    /// memory of the pool or a non-coherent host-pointer import mapped for coherence, which the
    /// runtime maps whole; `None` for a Private block, a coherent import, an export, or no bytes.
    pub(crate) fn of_block(memory: &Memory, offset: u64, len: u64, atom: u64) -> Option<Range> {
        let needs_coherence = match memory.own {
            None => true,
            Some(crate::memory::Own::Import {
                vk_mapped: true, ..
            }) => true,
            Some(_) => false,
        };
        if memory.class != MemoryClass::Shared || !needs_coherence || memory.mapping.is_none() {
            return None;
        }
        let base = memory.base();
        let len = len.min(memory.len.saturating_sub(offset));
        Range::widened(
            memory.device_memory(),
            base + offset,
            len,
            base + memory.len,
            atom,
        )
    }

    pub(crate) fn intersects(self, other: Range) -> bool {
        self.memory == other.memory && self.start < other.end && other.start < self.end
    }

    fn bytes(self) -> u64 {
        self.end - self.start
    }

    fn mapped(self) -> vk::MappedMemoryRange<'static> {
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(self.start)
            .size(self.end - self.start)
    }
}

/// Puts `ranges` in order, in place, each pair that meets or touches in one allocation made one.
pub(crate) fn merge(ranges: &mut Vec<Range>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        let meets = last.memory == next.memory && next.start <= last.end;
        if meets {
            last.end = last.end.max(next.end);
            #[cfg(feature = "coherence-trace")]
            add_trace(&mut last.trace, next.trace);
        }
        meets
    });
}

/// The Shared memory a recording's commands may write, as they name it: a range named again
/// right after itself is held once, and the ranges are merged each time their count reaches a
/// power of two from 64, so a recording that names a few ranges over and over holds each about
/// once.
#[derive(Default)]
pub(crate) struct Writes {
    ranges: Vec<Range>,
}

impl Writes {
    /// A command may write `range`; nothing for `None`.
    fn add(&mut self, range: Option<Range>) {
        let Some(range) = range else {
            return;
        };
        if self.ranges.last() == Some(&range) {
            #[cfg(feature = "coherence-trace")]
            add_trace(&mut self.ranges.last_mut().unwrap().trace, range.trace);
            return;
        }
        let len = self.ranges.len();
        if len >= 64 && len.is_power_of_two() {
            merge(&mut self.ranges);
        }
        self.ranges.push(range);
    }
}

/// What a command buffer holds of Shared memory, only where the device's Shared type is not
/// host-coherent ([`Coherence::recording`]): a device whose type is holds none, and its command
/// buffers name no range.
pub(crate) struct Recorded {
    /// The device's `nonCoherentAtomSize`, which its ranges widen to.
    pub(crate) atom: u64,
    /// What its commands may write, as they name it.
    pub(crate) writes: Writes,
    /// The heaps' blocks it declares with `use_heap`, each once.
    pub(crate) heaps: Vec<crate::memory::BlockId>,
    /// What its commands reach, as its commit found it: each submission that carries a segment of
    /// it flushes it all first, and its retirement settles what they may write. `None` before its
    /// commit and where it reaches none.
    pub(crate) reach: Option<Arc<Ranges>>,
}

impl Recorded {
    /// A command may write `range`; nothing for `None`.
    pub(crate) fn wrote(&mut self, range: Option<Range>) {
        self.writes.add(range);
    }

    /// The command buffer declares the heap whose memory is block `heap`.
    pub(crate) fn heap(&mut self, heap: crate::memory::BlockId) {
        if !self.heaps.contains(&heap) {
            self.heaps.push(heap);
        }
    }
}

/// What a committed command buffer's commands reach of Shared memory, merged: every range, which
/// each submission that carries one of its segments flushes first, and those they may write,
/// which the host's sight of their progress settles first ([`Coherence::settle`]).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Ranges {
    pub(crate) reached: Vec<Range>,
    pub(crate) written: Vec<Range>,
}

impl Ranges {
    /// Of a recording (`recorded`): each buffer and texture it keeps (`kept`), each heap's block it
    /// keeps (`blocks`, where Shared: written, but for a block it declares with `use_heap` alone),
    /// each block declared read (`read_blocks`: reached, not written), and what its commands may
    /// write. A block declared with `use_heap` alone is reached only through addresses: written
    /// where a command may write through something other than its bound slots (`writes_unbound`),
    /// reached where one may read so (`reads_unbound`), and left out where none does either. Where
    /// a command may write so, every texture over a Shared buffer in an image of its own it keeps
    /// counts as written too. `None` where it reaches no Shared memory.
    pub(crate) fn of(
        kept: &crate::kept::ByKind,
        blocks: &[Arc<crate::memory::Block>],
        read_blocks: &[Arc<crate::memory::Block>],
        recorded: &Recorded,
        reads_unbound: bool,
        writes_unbound: bool,
    ) -> Option<Ranges> {
        use crate::buffer::BufferObject;
        use crate::texture::TextureObject;
        let atom = recorded.atom;
        let mut written = recorded.writes.ranges.clone();
        let mut reached: Vec<Range> = (kept.buffers.iter())
            .filter_map(|buffer| buffer.shared_range(atom))
            .collect();
        for block in blocks {
            let declared = recorded.heaps.contains(&block.memory.id);
            let range = || Range::of_block(&block.memory, 0, block.memory.len, atom);
            if !declared || writes_unbound {
                written.extend(range());
            } else if reads_unbound {
                reached.extend(range());
            }
        }
        let read_heaps = (read_blocks.iter())
            .filter_map(|block| Range::of_block(&block.memory, 0, block.memory.len, atom));
        reached.extend(read_heaps);
        for texture in kept.textures.iter() {
            let range = texture.shared_range(atom);
            if writes_unbound && texture.copied_shared() {
                written.extend(range);
            }
            reached.extend(range);
        }
        reached.extend_from_slice(&written);
        if reached.is_empty() {
            return None;
        }
        merge(&mut reached);
        merge(&mut written);
        Some(Ranges { reached, written })
    }
}

/// The device's side of coherence, held only where its Shared type is not host-coherent: the atom
/// ranges widen to, and the written ranges of each command buffer committed and not yet retired
/// that may write Shared memory, which a shared event's signal seen settles.
pub(crate) struct Coherence {
    /// The device's `nonCoherentAtomSize`.
    pub(crate) atom: u64,
    flight: Mutex<Vec<Weak<Ranges>>>,
}

impl Coherence {
    /// The device's coherence, where its Shared type (`types.shared` of `memory`) lacks
    /// `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`; `None` where it has it. `atom` is the device's
    /// `nonCoherentAtomSize`.
    pub(crate) fn of(
        memory: &vk::PhysicalDeviceMemoryProperties,
        types: crate::floor::MemoryTypes,
        atom: u64,
    ) -> Option<Coherence> {
        let shared = memory.memory_types_as_slice()[types.shared as usize];
        let coherent = (shared.property_flags).contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        (!coherent).then(|| Coherence {
            atom: atom.max(1),
            flight: Mutex::new(Vec::new()),
        })
    }

    /// What a command buffer holds of Shared memory as its recording starts, nothing written yet:
    /// boxed, so a command buffer of a device whose Shared type is host-coherent holds one `None`
    /// pointer in its place.
    pub(crate) fn recording(&self) -> Box<Recorded> {
        Box::new(Recorded {
            atom: self.atom,
            writes: Writes::default(),
            heaps: Vec::new(),
            reach: None,
        })
    }

    /// A command buffer committed with `ranges`: while it lives in flight, a shared event's signal
    /// seen settles its written ranges. One that writes none is not held.
    pub(crate) fn committed(&self, ranges: &Arc<Ranges>) {
        if ranges.written.is_empty() {
            return;
        }
        let mut flight = lock(&self.flight);
        flight.retain(|held| held.strong_count() > 0);
        flight.push(Arc::downgrade(ranges));
    }

    /// A command buffer committed with `ranges` retires, before it lets go of the blocks they lie
    /// in: once this returns, no shared event's signal seen settles them. A settle under way
    /// finishes first, as it runs under the same lock ([`signal_seen`](Self::signal_seen)), so
    /// no call names memory a retired command buffer gave back.
    pub(crate) fn retired(&self, ranges: &Arc<Ranges>) {
        if ranges.written.is_empty() {
            return;
        }
        let mut flight = lock(&self.flight);
        flight.retain(|held| held.strong_count() > 0 && held.as_ptr() != Arc::as_ptr(ranges));
    }

    /// Before the host sees a value a GPU signal raised: flushes, then invalidates, the written
    /// ranges of every command buffer committed and not yet retired (`settle`), under the lock
    /// that keeps each of them from retiring meanwhile ([`retired`](Self::retired)).
    pub(crate) fn signal_seen(&self, core: &Core) {
        let mut flight = lock(&self.flight);
        flight.retain(|held| held.strong_count() > 0);
        let mut ranges = Vec::new();
        for held in flight.iter().filter_map(Weak::upgrade) {
            ranges.extend_from_slice(&held.written);
        }
        merge(&mut ranges);
        self.settle(core, Point::EventSeen, &ranges);
    }

    /// Flushes `ranges` (`vkFlushMappedMemoryRanges`) at `point`, counted and timed; nothing for
    /// none.
    pub(crate) fn flush(&self, core: &Core, point: Point, ranges: &[Range]) {
        if ranges.is_empty() {
            return;
        }
        // SAFETY: each range is of an allocation the runtime maps whole and keeps while the range
        // is named (a block a command buffer or upload keeps, a staging region, the zero source),
        // its ends at atoms or the allocation's end.
        let (failed, nanos) = with_mapped(ranges, |mapped| unsafe {
            let called = host_time();
            let failed = core.device.flush_mapped_memory_ranges(mapped).is_err();
            (failed, host_time().saturating_sub(called))
        });
        let call = Call::Flush(point);
        core.counters.coherence(call, bytes(ranges), nanos, failed);
    }

    /// Flushes `ranges`, then invalidates them (`vkInvalidateMappedMemoryRanges`), at `point`,
    /// counted and each call timed: the GPU's writes there are visible to the host's reads after
    /// it, and the host's own writes made before it are kept. Nothing for none.
    pub(crate) fn settle(&self, core: &Core, point: Point, ranges: &[Range]) {
        #[cfg(feature = "coherence-trace")]
        let trace_id = {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(1);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            trace_settle(id, point, ranges, "before", [0; 2], [false; 2]);
            id
        };
        if ranges.is_empty() {
            #[cfg(feature = "coherence-trace")]
            trace_settle(trace_id, point, ranges, "after", [0; 2], [false; 2]);
            return;
        }
        // SAFETY: as in `flush`.
        let [(flushed, flush_nanos), (invalidated, invalidate_nanos)] =
            with_mapped(ranges, |mapped| unsafe {
                let called = host_time();
                let flushed = core.device.flush_mapped_memory_ranges(mapped).is_err();
                let returned = host_time();
                let invalidated = core.device.invalidate_mapped_memory_ranges(mapped).is_err();
                let after = host_time();
                [
                    (flushed, returned.saturating_sub(called)),
                    (invalidated, after.saturating_sub(returned)),
                ]
            });
        let bytes = bytes(ranges);
        let counters = &core.counters;
        counters.coherence(Call::Flush(point), bytes, flush_nanos, flushed);
        counters.coherence(Call::Invalidate, bytes, invalidate_nanos, invalidated);
        #[cfg(feature = "coherence-trace")]
        trace_settle(
            trace_id,
            point,
            ranges,
            "after",
            [flush_nanos, invalidate_nanos],
            [flushed, invalidated],
        );
    }
}

/// `call` with `ranges` as Vulkan names them: from an array on the stack for up to [`ON_STACK`]
/// of them, else collected.
fn with_mapped<R>(ranges: &[Range], call: impl FnOnce(&[vk::MappedMemoryRange]) -> R) -> R {
    if ranges.len() <= ON_STACK {
        let mut mapped = [vk::MappedMemoryRange::default(); ON_STACK];
        for (slot, range) in mapped.iter_mut().zip(ranges) {
            *slot = range.mapped();
        }
        return call(&mapped[..ranges.len()]);
    }
    let mapped: Vec<vk::MappedMemoryRange> = ranges.iter().map(|range| range.mapped()).collect();
    call(&mapped)
}

/// Which call was made: a flush at its point, or an invalidate, which only a settle makes, after
/// its flush of the same ranges.
#[derive(Clone, Copy)]
pub(crate) enum Call {
    Flush(Point),
    Invalidate,
}

/// Where a flush, or a settle's flush and invalidate, is made: each counts its bytes in its own
/// field of [`Metrics`](crate::Metrics).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Point {
    /// Before a submission, over the Shared memory its command buffers reach and its Managed
    /// copy-ins read (`shared_reach_flushed_bytes`).
    Reach,
    /// As a command buffer retires, over what its commands may write
    /// (`shared_retire_flushed_bytes`).
    Retirement,
    /// Before the host sees a shared event's value a GPU signal raised, over what every command
    /// buffer in flight may write (`shared_event_flushed_bytes`).
    EventSeen,
    /// The runtime's own host accesses: `replace_region`'s staging span, `get_bytes`'s staging
    /// span and the zero source (`shared_staging_flushed_bytes`).
    Staging,
}

/// The bytes `ranges` name.
fn bytes(ranges: &[Range]) -> u64 {
    ranges.iter().map(|range| range.bytes()).sum()
}

#[cfg(feature = "coherence-trace")]
fn add_trace(total: &mut [u64; 3], added: [u64; 3]) {
    for (total, added) in total.iter_mut().zip(added) {
        *total = total.saturating_add(added);
    }
}

/// Provenance survives intermediate unions and consecutive duplicate elimination. Counts and
/// byte sums include repeated declarations; union bytes describe the actual mapped ranges.
#[cfg(feature = "coherence-trace")]
fn trace_counts(ranges: &[Range]) -> [u64; 6] {
    let mut total = [0; 3];
    for range in ranges {
        add_trace(&mut total, range.trace);
    }
    [
        total[0],
        total[1],
        total[0],
        total[2],
        ranges.len() as u64,
        bytes(ranges),
    ]
}

#[cfg(feature = "coherence-trace")]
fn trace_settle(
    id: u64,
    point: Point,
    ranges: &[Range],
    phase: &str,
    nanos: [u64; 2],
    failed: [bool; 2],
) {
    use std::io::Write;
    let [raw_ranges, raw_bytes, atom_ranges, atom_bytes, union_ranges, union_bytes] =
        trace_counts(ranges);
    let [flush_ns, invalidate_ns] = nanos;
    let [flush_failed, invalidate_failed] = failed;
    // A diagnostic write failure must not change command-buffer completion.
    let _ = writeln!(
        std::io::stderr().lock(),
        "m2v-coherence at_ns={} id={id} point={point:?} phase={phase} raw_ranges={raw_ranges} raw_bytes={raw_bytes} atom_ranges={atom_ranges} atom_bytes={atom_bytes} union_ranges={union_ranges} union_bytes={union_bytes} flush_ns={flush_ns} invalidate_ns={invalidate_ns} flush_failed={flush_failed} invalidate_failed={invalidate_failed}",
        host_time(),
    );
}

#[cfg(all(test, feature = "coherence-trace"))]
mod trace_tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn provenance_survives_alignment_duplicates_and_repeated_unions() {
        let range = |memory, start, len| {
            Range::widened(vk::DeviceMemory::from_raw(memory), start, len, 1000, 64).unwrap()
        };
        let mut writes = Writes::default();
        writes.add(Some(range(1, 1, 1)));
        writes.add(Some(range(1, 2, 2))); // equal atom range, different raw bytes
        assert_eq!(writes.ranges.len(), 1);
        assert_eq!(trace_counts(&writes.ranges), [2, 3, 2, 128, 1, 64]);
        let mut ranges = writes.ranges;
        ranges.extend([range(1, 63, 2), range(1, 128, 1), range(2, 1, 1)]);
        merge(&mut ranges);
        assert_eq!(trace_counts(&ranges), [5, 7, 5, 384, 2, 256]);
        merge(&mut ranges);
        assert_eq!(trace_counts(&ranges), [5, 7, 5, 384, 2, 256]);
        assert_eq!(trace_counts(&[range(3, 999, 1)]), [1, 1, 1, 40, 1, 40]);
        assert_eq!(trace_counts(&[]), [0; 6]);
        assert!(Range::widened(vk::DeviceMemory::null(), 0, 0, 64, 64).is_none());
    }
}
