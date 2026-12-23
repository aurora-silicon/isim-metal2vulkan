//! Visibility results (`setVisibilityResultMode:offset:`): the occlusion queries a render encoder
//! counts its draws in, the copies of their results into the pass's visibility result buffer,
//! and the pools the queries come from.
//!
//! Each `Boolean` or `Counting` mode set starts a segment, which the next mode set or the
//! encoder's end ends. A segment counts its draws in one precise occlusion query
//! (`VK_QUERY_CONTROL_PRECISE_BIT`, the floor's `occlusionQueryPrecise`), begun in the pass's
//! rendering before the segment's first draw and ended there as the segment ends; a segment with
//! no draw begins and ends its query as it ends, which counts no sample, so its offset is
//! written 0, as Metal writes it. After the pass's rendering ends, `vkCmdCopyQueryPoolResults`
//! writes each segment's 64-bit count, once the query is available
//! (`VK_QUERY_RESULT_WAIT_BIT`), into the visibility result buffer at its offset: one copy for
//! each run of segments whose offsets follow each other by 8 bytes and whose queries follow each
//! other in one pool. The pass's second barrier, recorded or owed, reaches every later command,
//! and the segment's end barrier the host where the buffer is Shared. An offset no mode of the
//! encoder took keeps its bytes.
//!
//! A count is added to what its word holds in place of that ([`Lands`]) where the word holds a
//! result it belongs to:
//!
//! - A command that ends the rendering ends the query too, which Vulkan keeps inside one
//!   rendering, and the segment's later draws count in a query more
//!   ([`split`](Results::split)). So does what else must not count, or runs under no query: a tile
//!   function's dispatch, and all but one of the draws of a stencil output drawn by bits.
//! - A mode set at an offset the encoder took before, or an encoder before it in one parallel
//!   render command encoder (`RenderPassDescriptor::visibility_offsets_taken`).
//! - Every mode of a pass whose `visibilityResultType` is `Accumulate`.
//!
//! Such counts go into blocks of the parameter ring, and after one barrier the device's own kernel
//! (`metal2vulkan::pipeline::OwnKernel::CountSums`) adds each to its word's low 32 bits, or, for a
//! `Boolean` mode, ORs 1 into it where a sample passed. An encoder with none records neither.
//!
//! A command buffer takes its queries in order from pools of its own ([`Queries`]),
//! [`POOL_QUERIES`] a pool, which the device lends it ([`QueryPools`]); it gives them back as
//! it retires, or as it drops uncommitted, each query it took reset on the host first
//! (`hostQueryReset`, the floor's), so no command the GPU runs resets a query, and no work that
//! names a pool is pending while it is reset. The timestamps a blit encoder writes into a buffer
//! (`BlitCommandEncoder::write_timestamp`) take their queries the same way, from the device's
//! pools of timestamp queries (`Core::marks`).

use crate::command::Building;
use crate::counters::{Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::memory::Mapping;
use crate::pipeline::PUSH_STAGES;
use crate::record::Reach;
use crate::ring::Placed;
use crate::times;
use ash::vk;
use metal2vulkan::pipeline::{CountSums, OwnKernel};
use std::collections::HashSet;
use std::sync::{Mutex, PoisonError};

/// The queries of a query pool.
pub(crate) const POOL_QUERIES: u32 = 256;

/// The most pools the device keeps free: a pool given back past them is destroyed.
pub(crate) const FREE_POOLS: usize = 16;

/// A query: its pool and its index there.
#[derive(Clone, Copy)]
pub(crate) struct Query {
    pub(crate) pool: vk::QueryPool,
    pub(crate) index: u32,
}

/// The device's query pools of one type that no command buffer holds: at most [`FREE_POOLS`],
/// every query of each reset. Every pool alive is counted (`gauge`: [`Gauge::OcclusionPools`] for
/// the occlusion queries of visibility results, [`Gauge::MarkPools`] for the timestamps blit
/// encoders write).
pub(crate) struct QueryPools {
    free: Mutex<Vec<vk::QueryPool>>,
    kind: vk::QueryType,
    gauge: Gauge,
}

impl QueryPools {
    pub(crate) fn new(kind: vk::QueryType, gauge: Gauge) -> QueryPools {
        QueryPools {
            free: Mutex::new(Vec::new()),
            kind,
            gauge,
        }
    }

    /// A pool, every query reset: a free one, else a new one.
    ///
    /// Err: [`Error::Vulkan`] where the device makes none.
    fn take(&self, core: &Core) -> Result<vk::QueryPool, Error> {
        if let Some(pool) = lock(&self.free).pop() {
            return Ok(pool);
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(self.kind)
            .query_count(POOL_QUERIES);
        // SAFETY: the info is complete.
        let pool = unsafe { core.device.create_query_pool(&info, None) }
            .map_err(Error::vulkan("vkCreateQueryPool"))?;
        times::reset(&core.device, pool, 0, POOL_QUERIES);
        core.counters.rise(self.gauge);
        Ok(pool)
    }

    /// Takes back `pool`, whose first `used` queries a command buffer took, once no work that
    /// names it is pending: those queries reset on the host, and the pool kept free, or destroyed
    /// where [`FREE_POOLS`] are.
    fn give_back(&self, core: &Core, pool: vk::QueryPool, used: u32) {
        times::reset(&core.device, pool, 0, used);
        let mut free = lock(&self.free);
        if free.len() < FREE_POOLS {
            free.push(pool);
            return;
        }
        drop(free);
        // SAFETY: no pending work names the pool, and no call reads it.
        unsafe { core.device.destroy_query_pool(pool, None) };
        core.counters.fall(self.gauge);
    }

    /// At the device's teardown, once it is idle: destroys every free pool.
    pub(crate) fn destroy(&mut self, device: &ash::Device, counters: &Counters) {
        let free = self.free.get_mut().unwrap_or_else(PoisonError::into_inner);
        for pool in free.drain(..) {
            // SAFETY: the device is idle, and no call reads the pool.
            unsafe { device.destroy_query_pool(pool, None) };
            counters.fall(self.gauge);
        }
    }
}

/// A command buffer's queries of one type: the pools it took, in order, and how many of the last
/// one's queries it took.
#[derive(Default)]
pub(crate) struct Queries {
    pools: Vec<vk::QueryPool>,
    next: u32,
}

impl Queries {
    /// The next query: of the last pool taken, or the first of a pool taken now from `from`, the
    /// device's pools of the type, where every one of that pool's is taken.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    pub(crate) fn take(&mut self, core: &Core, from: &QueryPools) -> Result<Query, Error> {
        let pool = match self.pools.last() {
            Some(&pool) if self.next < POOL_QUERIES => pool,
            _ => {
                let pool = from.take(core)?;
                self.pools.push(pool);
                self.next = 0;
                pool
            }
        };
        self.next += 1;
        Ok(Query {
            pool,
            index: self.next - 1,
        })
    }

    /// As its command buffer retires, or drops uncommitted: gives every pool back to `to`, the
    /// device's pools of the type, each query it took reset.
    pub(crate) fn give_back(self, core: &Core, to: &QueryPools) {
        let last = self.pools.len().saturating_sub(1);
        for (at, pool) in self.pools.into_iter().enumerate() {
            let used = match at == last {
                true => self.next,
                false => POOL_QUERIES,
            };
            to.give_back(core, pool, used);
        }
    }
}

/// How a segment's count goes into its word of the visibility result buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lands {
    /// Its 64 bits in place of the word: the encoder's first segment at the offset, in a pass
    /// whose results are `Reset`. A segment with no draw writes 0.
    Written,
    /// Added to the word's low 32 bits: a `Counting` mode's, at an offset that holds a result
    /// already. A segment with no draw changes nothing.
    Added,
    /// 1 ORed into the word where a sample passed: a `Boolean` mode's there.
    Ored,
}

/// A segment: a mode's draws, or, where a command ended the rendering between them, the draws of
/// it that one query counts.
#[derive(Clone, Copy)]
pub(crate) struct Segment {
    offset: u64,
    query: Query,
    /// Whether the mode is `Counting`, whose result each draw's passing samples add to.
    counted: bool,
    lands: Lands,
    /// Whether a draw began the query.
    begun: bool,
}

/// A count to add to its word after the pass: the word's offset, the query, and whether 1 is ORed
/// in place of the count's add.
struct Sum {
    offset: u64,
    query: Query,
    ors: bool,
}

/// A block of the ring for [`CountSums::MOST`] counts of [`Results::sums`]: where it lies, and its
/// host address.
type Block = (Placed, Mapping);

/// A render encoder's visibility results: the segment of the mode set last, and the segments
/// ended, each an offset and its query.
#[derive(Default)]
pub(crate) struct Results {
    /// The segment of the `Boolean` or `Counting` mode set last, where no mode set or end of the
    /// encoder ended it.
    segment: Option<Segment>,
    /// The segments ended whose counts are written, in order.
    ended: Vec<(u64, Query)>,
    /// The segments ended whose counts are added or ORed, in order.
    sums: Vec<Sum>,
    /// The offsets the encoder's modes took, and those an encoder before it took whose results
    /// its own add to.
    taken: HashSet<u64>,
    /// Whether the pass's results are `Accumulate`: added to what the buffer holds.
    accumulates: bool,
    /// Whether the encoder set a `Boolean` or `Counting` mode.
    set: bool,
    /// The segments that may still become one of [`sums`](Self::sums), and those that did: the
    /// entries `blocks` have room for.
    promised: usize,
    /// The blocks the sums are recorded through, made as a segment that needs them starts: the
    /// encoder's end, where they are recorded, cannot fail.
    blocks: Vec<Block>,
    /// The kernel that adds them (`OwnKernel::CountSums`), made with the first block.
    adds: vk::Pipeline,
}

impl Results {
    /// The results of an encoder of a pass whose `visibilityResultType` is `Accumulate`
    /// (`accumulates`) or `Reset`, which goes on from encoders that took the offsets `taken`
    /// (`RenderPassDescriptor::visibility_offsets_taken`).
    pub(crate) fn of(accumulates: bool, taken: &[u64]) -> Results {
        Results {
            taken: taken.iter().copied().collect(),
            accumulates,
            ..Results::default()
        }
    }

    /// Whether no mode of the encoder took an offset.
    pub(crate) fn is_empty(&self) -> bool {
        !self.set
    }

    /// Whether the open segment needs the rendering to end in: its query ends there, begun there
    /// first where no draw began it and its count is written ([`end`](Self::end)).
    pub(crate) fn open(&self) -> bool {
        (self.segment).is_some_and(|s| s.begun || s.lands == Lands::Written)
    }

    /// Whether a query counts the draws: begun in the rendering, it ends there, so the rendering
    /// ends only after [`pause`](Self::pause).
    pub(crate) fn counting(&self) -> bool {
        self.segment.is_some_and(|s| s.begun)
    }

    /// Whether the open segment is a mode's of `offset`, `Counting` where `counted`: the same mode
    /// set again goes on with it.
    pub(crate) fn goes_on(&self, offset: u64, counted: bool) -> bool {
        (self.segment).is_some_and(|s| s.offset == offset && s.counted == counted)
    }

    /// Takes the segment no draw has begun a query of out of the way of draws that are not the
    /// app's, for [`resume`](Self::resume) after them.
    pub(crate) fn hold(&mut self) -> Option<Segment> {
        debug_assert!(!self.counting());
        self.segment.take()
    }

    /// Puts back what [`hold`](Self::hold) took.
    pub(crate) fn resume(&mut self, held: Option<Segment>) {
        self.segment = held;
    }

    /// Whether a `Counting` mode's segment holds the draws: each draw adds its passing samples to
    /// the result.
    pub(crate) fn counts_samples(&self) -> bool {
        self.segment.is_some_and(|s| s.counted)
    }

    /// A segment at `offset` of a mode that is `Counting` where `counted`, for
    /// [`start`](Self::start): its query, and, where its count is added to a result, room for it
    /// in a block and the kernel.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no query pool, no memory or no pipeline;
    /// [`Error::Translation`] where the translator makes no kernel.
    pub(crate) fn segment(
        &mut self,
        building: &mut Building,
        core: &Core,
        offset: u64,
        counted: bool,
    ) -> Result<Segment, Error> {
        let lands = match (self.accumulates || self.taken.contains(&offset), counted) {
            (false, _) => Lands::Written,
            (true, true) => Lands::Added,
            (true, false) => Lands::Ored,
        };
        self.of_mode(building, core, (offset, counted), lands)
    }

    /// The segment that takes over from the open one after [`split`](Self::split): of its mode and
    /// offset, its count added to what the open one's leaves there. `None` where none is open.
    ///
    /// Err: as [`segment`](Self::segment).
    pub(crate) fn rest(
        &mut self,
        building: &mut Building,
        core: &Core,
    ) -> Result<Option<Segment>, Error> {
        let Some(open) = self.segment else {
            return Ok(None);
        };
        let lands = match open.counted {
            true => Lands::Added,
            false => Lands::Ored,
        };
        let mode = (open.offset, open.counted);
        self.of_mode(building, core, mode, lands).map(Some)
    }

    fn of_mode(
        &mut self,
        building: &mut Building,
        core: &Core,
        (offset, counted): (u64, bool),
        lands: Lands,
    ) -> Result<Segment, Error> {
        if lands != Lands::Written && self.promised == self.blocks.len() * CountSums::MOST as usize
        {
            if self.adds == vk::Pipeline::null() {
                self.adds = core.own.pipeline(core, OwnKernel::CountSums)?;
            }
            self.blocks.push(building.reserve_ring(CountSums::BYTES)?);
        }
        let query = building.take_query()?;
        if lands != Lands::Written {
            self.promised += 1;
        }
        Ok(Segment {
            offset,
            query,
            counted,
            lands,
            begun: false,
        })
    }

    /// `segment` starts, the one before it ended ([`end`](Self::end)).
    pub(crate) fn start(&mut self, segment: Segment) {
        self.set = true;
        self.taken.insert(segment.offset);
        self.segment = Some(segment);
    }

    /// Before a draw: begins the segment's query where no draw of it began it.
    ///
    /// # Safety
    ///
    /// `command` is inside the pass's rendering, and keeps the query's pool until it retires.
    pub(crate) unsafe fn draw(&mut self, device: &ash::Device, command: vk::CommandBuffer) {
        if let Some(segment) = self.segment.as_mut().filter(|s| !s.begun) {
            // SAFETY: by the caller; the query was reset on the host before any submission of it,
            // and no other query is active.
            unsafe { begin(device, command, segment.query) };
            segment.begun = true;
        }
    }

    /// Ends the segment, where one is: its query, begun first where no draw began it and its count
    /// is written, so it counts no sample. A count to add that no draw began is none.
    ///
    /// # Safety
    ///
    /// As [`draw`](Self::draw), where the segment needs the rendering ([`open`](Self::open)).
    pub(crate) unsafe fn end(&mut self, device: &ash::Device, command: vk::CommandBuffer) {
        let Some(segment) = self.segment.take() else {
            return;
        };
        let Segment {
            offset,
            query,
            lands,
            begun,
            ..
        } = segment;
        if !begun && lands != Lands::Written {
            self.promised -= 1;
            return;
        }
        // SAFETY: by the caller; a query no draw began is reset, and no other is active.
        unsafe {
            if !begun {
                begin(device, command, query);
            }
            device.cmd_end_query(command, query.pool, query.index);
        }
        match lands {
            Lands::Written => self.ended.push((offset, query)),
            lands => self.sums.push(Sum {
                offset,
                query,
                ors: lands == Lands::Ored,
            }),
        }
    }

    /// Ends the segment, whose query counts the draws, and has `rest` ([`rest`](Self::rest)) take
    /// the draws after it.
    ///
    /// # Safety
    ///
    /// As [`draw`](Self::draw).
    pub(crate) unsafe fn split(
        &mut self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        rest: Segment,
    ) {
        debug_assert!(self.counting());
        // SAFETY: by the caller.
        unsafe { self.end(device, command) };
        self.segment = Some(rest);
    }

    /// After the pass's rendering: copies each count that is written into the visibility result
    /// buffer, `buffer` from byte `at` of it, one `vkCmdCopyQueryPoolResults` for each run of
    /// segments whose offsets and queries follow each other; then, where counts are added, copies
    /// those into their blocks the same way, records one global barrier, and dispatches the kernel
    /// that adds them to the words from device address `words`, the buffer's first byte.
    ///
    /// # Safety
    ///
    /// Every segment ended ([`end`](Self::end)); `command` is `building`'s, records outside any
    /// rendering and keeps the buffer until it retires; `at` plus each offset is a multiple of 8
    /// whose 8 bytes lie in `buffer`.
    pub(crate) unsafe fn copy(
        &self,
        building: &mut Building,
        core: &Core,
        command: vk::CommandBuffer,
        (buffer, at): (vk::Buffer, u64),
        words: u64,
    ) {
        let device = &core.device;
        // SAFETY: by the caller.
        unsafe { copy_runs(device, command, &self.ended, (buffer, at)) };
        if self.sums.is_empty() {
            return;
        }
        let blocks = || (self.blocks.iter()).zip(self.sums.chunks(CountSums::MOST as usize));
        for (&(placed, host), sums) in blocks() {
            for (p, sum) in (0_u64..).zip(sums) {
                let entry = p * u64::from(CountSums::STRIDE);
                let address = (words + sum.offset).to_le_bytes();
                let how = u32::from(sum.ors).to_le_bytes();
                // SAFETY: a block has room for `CountSums::MOST` entries, and this command buffer,
                // which has not been submitted, alone reaches it until it retires.
                unsafe {
                    let to = host.at(entry + u64::from(CountSums::ADDRESS_AT)).as_ptr();
                    to.copy_from_nonoverlapping(address.as_ptr(), address.len());
                    let to = host.at(entry + u64::from(CountSums::HOW_AT)).as_ptr();
                    to.copy_from_nonoverlapping(how.as_ptr(), how.len());
                }
            }
            let counts: Vec<(u64, Query)> = (0..)
                .step_by(8)
                .zip(sums.iter().map(|sum| sum.query))
                .collect();
            let to = placed.offset + u64::from(CountSums::COUNTS_AT);
            // SAFETY: by the caller; the counts lie in the block, whose offset in its buffer is a
            // multiple of 16.
            unsafe { copy_runs(device, command, &counts, (placed.buffer, to)) };
        }
        // Before the adds: the counts, and the words the copies above wrote.
        building.barrier(command, Reach::Commands, Metric::OtherBarriers);
        for ((placed, _), sums) in blocks() {
            let push = placed.address.to_le_bytes();
            // SAFETY: the command buffer records outside any rendering; the pipeline is the
            // device's, of its layout, the kernel's push field lies in the layout's one push range,
            // of `PUSH_STAGES`; each entry's word lies in the buffer, by the caller. Dispatches
            // that add to one word do so atomically, so nothing orders them.
            unsafe {
                building.bind_compute(core, command, self.adds);
                if building.push_needed(&push) {
                    device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
                }
                device.cmd_dispatch(command, sums.len() as u32, 1, 1);
            }
        }
    }
}

/// Copies each query's 64-bit count, once it is available, to its offset past byte `at` of
/// `buffer`, one `vkCmdCopyQueryPoolResults` for each run whose offsets and queries follow each
/// other.
///
/// # Safety
///
/// Every query ended; `command` records outside any rendering and keeps the buffer and the
/// queries' pools until it retires; `at` plus each offset is a multiple of 8 whose 8 bytes lie in
/// `buffer`.
unsafe fn copy_runs(
    device: &ash::Device,
    command: vk::CommandBuffer,
    counts: &[(u64, Query)],
    (buffer, at): (vk::Buffer, u64),
) {
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
    let mut results = counts.iter().peekable();
    while let Some(&(offset, first)) = results.next() {
        let mut count = 1;
        while let Some(&&(next, query)) = results.peek() {
            let follows = query.pool == first.pool
                && query.index == first.index + count
                && next == offset + 8 * u64::from(count);
            if !follows {
                break;
            }
            count += 1;
            results.next();
        }
        // SAFETY: by the caller; the run lies in its pool.
        unsafe {
            device.cmd_copy_query_pool_results(
                command,
                first.pool,
                first.index,
                count,
                buffer,
                at + offset,
                8,
                flags,
            )
        };
    }
}

/// Begins `query`, precise.
///
/// # Safety
///
/// `command` is inside a rendering, and keeps the query's pool until it retires; the query is
/// reset, and no other occlusion query is active.
unsafe fn begin(device: &ash::Device, command: vk::CommandBuffer, query: Query) {
    // SAFETY: by the caller; the floor enables `occlusionQueryPrecise`.
    unsafe {
        device.cmd_begin_query(
            command,
            query.pool,
            query.index,
            vk::QueryControlFlags::PRECISE,
        )
    };
}
