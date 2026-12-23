//! A native tile function that waits for its whole tile, as a kernel between two renderings of the
//! pass (`crate::render::TileKernel`, tests/metal/native/tile_air.py): the fragment launch of a tile
//! function holds the threads of one SIMD group at a barrier, a compute launch those of the tile.
//!
//! One dispatch is, in order: the save program's draw, where the function reads the imageblock; the
//! rendering's end, which stores every attachment, the private imageblock word's too; a barrier;
//! the kernel, one threadgroup for each tile of the pass; a barrier; the rendering again, which
//! loads them; and the restore program's draw, where the function writes the imageblock. The
//! barriers order all commands, so the second rendering's vertex work waits for the first's
//! fragments.
use super::*;
use crate::counters::Site;
use crate::encoder::ComputeCommandEncoder;
use crate::memory::{self, MemoryClass};
use crate::render::TileLayout;
use crate::ring::Placed;

/// A pass's memory for its tile functions' kernels.
#[derive(Default)]
pub(crate) struct Memory {
    /// The frames of the last two dispatches. A dispatch takes the older one, whose restore
    /// program ran in a rendering before the current one.
    frames: [Option<Arc<memory::Block>>; 2],
    /// Each tile's threadgroup memory, which lasts for the pass, from the first dispatch of a
    /// function with some.
    threadgroup: Option<Arc<memory::Block>>,
    /// A dispatch stored into it.
    stored: bool,
    /// The rendering ended and began again where past the pass's edge its tiles then hold something
    /// else ([`edge_lost`]).
    edge_lost: bool,
}

/// One dispatch over the tiles of a pass.
#[derive(Debug, PartialEq, Eq)]
struct Grid {
    /// The parameter words (tile_air.py's `TILE_W` and on).
    words: Vec<u32>,
    tiles: [u32; 2],
    /// The bytes of the frame, and of every tile's threadgroup memory.
    frame: u32,
    threadgroup: u32,
}

/// Whether a pass of `area` has partial tiles.
fn partial(area: [u32; 2], side: u32) -> bool {
    area.iter().any(|&n| n % side != 0)
}

/// Whether past the edge of a pass of `area` its tiles read otherwise once its rendering has ended
/// and begun again, which loads every attachment: zero is what a colour reads there then where
/// every attachment ends with the pass, and before it `start`. What it reads beside a `larger`
/// attachment is not known.
fn edge_lost(area: [u32; 2], side: u32, start: &[u32; 32], larger: bool) -> bool {
    partial(area, side) && (larger || *start != [0; 32])
}

/// Whether what tiles of a rendering of `reach` ([`Pass::reach`]) hold past its edge is not known:
/// the last of them are partial, and an attachment, one of `extents`, goes on there.
fn edge_unknown(reach: [u32; 2], side: u32, extents: impl IntoIterator<Item = [u32; 2]>) -> bool {
    partial(reach, side) && extents.into_iter().any(|extent| extent != reach)
}

/// Where words 8 and 9 (`MEMORY` and `LOAD`) are.
const LOAD: usize = 9;

impl Grid {
    /// The dispatch of `threads` over a pass of `area` pixels in tiles of `side` that reserve
    /// `reserved` bytes of threadgroup memory, with the encoder's threadgroup `arguments`.
    ///
    /// Err: why it does not run.
    fn of(
        layout: &TileLayout,
        area: [u32; 2],
        (side, reserved): (u32, u32),
        threads: [u32; 2],
        arguments: Option<&TileArguments>,
    ) -> Result<Grid, &'static str> {
        if layout.matches && threads != [side; 2] {
            return Err("dispatchThreadsPerTile: threadsPerTile is not the pass's tile size, \
                        which the state's threadgroupSizeMatchesTileSize asks for");
        }
        if threads.iter().any(|&n| n == 0 || n > side) {
            return Err("dispatchThreadsPerTile: threadsPerTile is empty or past the pass's tile size");
        }
        // A tile has one threadgroup whatever its size, so threads stand `side` apart from tile to
        // tile; what Metal then counts as the grid's threads is not known.
        if layout.counts_threads && threads != [side; 2] {
            return Err("dispatchThreadsPerTile: a tile function with a threadgroup barrier and a \
                        threads_per_grid argument, and threadsPerTile below the pass's tile size");
        }
        let tiles = area.map(|n| n.div_ceil(side));
        let mut words = vec![side, side, tiles[0], tiles[1], area[0], area[1], threads[0], threads[1]];
        words.extend([reserved, 0]);
        let mut taken: Vec<[u32; 2]> = Vec::new();
        for &slot in &layout.arguments {
            let [length, offset] = arguments.map_or([0; 2], |a| a[slot as usize]);
            if length == 0 {
                return Err("dispatchThreadsPerTile: a threadgroup argument has no memory \
                            (setThreadgroupMemoryLength:offset:atIndex:)");
            }
            let end = offset.checked_add(length).filter(|&end| end <= reserved);
            let Some(end) = end.filter(|_| (length | offset) % 16 == 0) else {
                return Err("dispatchThreadsPerTile: a threadgroup argument is outside the pass's \
                            threadgroupMemoryLength or not in steps of 16 bytes");
            };
            if taken.iter().any(|&[from, to]| offset < to && from < end) {
                return Err("dispatchThreadsPerTile: two threadgroup arguments share memory");
            }
            taken.push([offset, end]);
            words.extend([length, offset]);
        }
        let count = u64::from(tiles[0]) * u64::from(tiles[1]);
        let bytes = |each: u64| u32::try_from(count * each).ok().filter(|&n| n <= 1 << 31);
        let pixel = u64::from(side) * u64::from(side) * u64::from(layout.pixel_bytes);
        let each = if layout.arguments.is_empty() { 0 } else { reserved };
        let (Some(frame), Some(threadgroup)) = (bytes(pixel), bytes(u64::from(each))) else {
            return Err("dispatchThreadsPerTile: a tile function's memory for this pass passes 2 GiB");
        };
        Ok(Grid {
            words,
            tiles,
            frame,
            threadgroup,
        })
    }

    fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
}

/// The start of `block`, bound as a buffer.
fn placed(block: &memory::Block) -> Placed {
    let (buffer, offset) = block.memory.range(0);
    Placed {
        address: block.memory.address,
        buffer,
        offset,
    }
}

fn refused(call: &'static str) -> Error {
    Error::Vulkan {
        call,
        result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
    }
}

impl RenderCommandEncoder {
    /// What each colour holds past the pass's edge from its start to its end, as a kernel reads it:
    /// its clear value, zero for one the pass loads or does not care for (`tile_edges_values`).
    fn tile_start(&self) -> [u32; 32] {
        let mut words = [0; 32];
        for (target, words) in self.pass.colors.iter().zip(words.as_chunks_mut::<4>().0) {
            if let Some(clear) = target.as_ref().and_then(|target| target.clear_color()) {
                // SAFETY: every member of the union is four 32-bit words.
                *words = unsafe { clear.uint32 };
            }
        }
        words
    }

    /// The size of every level the pass renders or resolves into.
    fn extents(&self) -> impl Iterator<Item = [u32; 2]> + '_ {
        let resolves = self.pass.resolving.then(|| self.pass.resolves());
        (self.pass.targets().map(|target| target.attachment.extent))
            .chain(resolves.into_iter().flatten().map(|resolve| resolve.attachment.extent))
    }

    /// Whether an attachment's level is larger than the pass's area.
    fn larger_attachment(&self) -> bool {
        self.extents().any(|extent| extent != self.pass.area)
    }

    /// Notes that the rendering ends and begins again.
    pub(super) fn tile_interrupted(&mut self) {
        if self.pass.native.is_some()
            && edge_lost(self.pass.area, self.pass.tile().0, &self.tile_start(), self.larger_attachment())
        {
            self.tile_memory().edge_lost = true;
        }
    }

    /// Err: the state set is a tile function that runs as a draw and writes memory, where what the
    /// threads past the pass's edge read is not known, or no longer what the pass started with.
    pub(super) fn tile_start_kept(&self) -> Result<(), Error> {
        if !self.base.as_ref().is_some_and(|state| state.native_stores()) {
            return Ok(());
        }
        if edge_unknown(self.pass.reach, self.pass.tile().0, self.extents()) {
            return Err(refused(
                "dispatchThreadsPerTile: a tile function without a threadgroup barrier that writes memory, in a pass whose last tiles are partial, where an attachment goes on past them",
            ));
        }
        if self.pass.native.as_ref().is_some_and(|native| native.memory.edge_lost) {
            return Err(refused(
                "dispatchThreadsPerTile: a tile function without a threadgroup barrier that writes memory, after one with a barrier or another interruption of the pass, with partial tiles and a clear colour other than zero or an attachment larger than the pass",
            ));
        }
        Ok(())
    }

    /// [`dispatch_threads_per_tile`](Self::dispatch_threads_per_tile) of `state`, whose content has
    /// a [`TileKernel`](crate::render::TileKernel). A refusal leaves the rendering as it was, or
    /// begun again with what it held.
    pub(super) fn dispatch_tile_kernel(
        &mut self,
        state: Lent<RenderPipelineState>,
        threads: [u32; 2],
    ) -> Result<(), Error> {
        let tile = (state.inner.compiled.tile_kernel.as_ref())
            .expect("the caller found the state's tile kernel");
        if let Some(kind) = self.refused {
            return Err(Error::Unsupported(Gap::Draw { kind }));
        }
        if self.results.counting() {
            return Err(self.interrupt_refused());
        }
        if self.pass.layers > 1 || self.pass.samples != vk::SampleCountFlags::TYPE_1 {
            return Err(refused(
                "dispatchThreadsPerTile: a tile function with a threadgroup barrier in a layered or multisampled pass",
            ));
        }
        // The threads past the pass's edge read imageblock memory too, which the kernel has to know.
        let side = self.pass.tile().0;
        if tile.layout.reads && partial(self.pass.area, side) {
            if !tile.layout.edges {
                return Err(refused(
                    "dispatchThreadsPerTile: a tile function with a threadgroup barrier that reads the imageblock in a pass whose last tiles are partial, where it may read what it wrote or a colour format whose clear value is not known",
                ));
            }
            if self.larger_attachment() {
                return Err(refused(
                    "dispatchThreadsPerTile: a tile function with a threadgroup barrier that reads the imageblock in a pass whose last tiles are partial and whose attachments are larger than it",
                ));
            }
        }
        // The kernel runs outside the rendering, where an attachment is not in a shader's layout.
        if let Some(tables) = &self.tile {
            let attached = |id| self.pass.targets().any(|t| t.texture.hazard_id() == id);
            let reads = &tile.kernel.inner.compiled.whole.interface.usages;
            if (reads.iter().filter_map(|&(slot, _)| tables.texture(slot)))
                .any(|texture| attached(texture.hazard_id()))
            {
                return Err(refused(
                    "dispatchThreadsPerTile: a tile function with a threadgroup barrier that also binds an attachment of its pass as a texture",
                ));
            }
        }
        let memory = self.threadgroup_memory.as_deref();
        let arguments = memory.and_then(|memory| memory.tile.as_ref());
        let mut grid = Grid::of(&tile.layout, self.pass.area, self.pass.tile(), threads, arguments)
            .map_err(refused)?;
        // Every allocation is made before anything is recorded.
        let frame = self.tile_frame(grid.frame)?;
        let threadgroup = match grid.threadgroup {
            0 => None,
            bytes => {
                let fresh = self.tile_memory().threadgroup.is_none();
                if fresh {
                    self.tile_memory().threadgroup = Some(self.tile_block(bytes)?);
                }
                grid.words[LOAD] = u32::from(self.tile_memory().stored);
                self.tile_memory().threadgroup.clone().map(|block| (block, bytes, fresh))
            }
        };
        if tile.layout.edges {
            grid.words.extend(self.tile_start());
        }
        let bytes = grid.bytes();
        let words = (self.building().write_ring_constant(&bytes)?, bytes.len() as u32);
        let held = (placed(&frame), grid.frame);

        // The app's visibility result counts no pixel of these draws.
        let counted = self.results.hold();
        self.rendering();
        let drawn = match tile.layout.reads {
            true => self.draw_helper(side, words, held),
            false => Ok(()),
        };
        let ran = drawn.and_then(|()| {
            self.run_tile_kernel(tile, &grid, threads, words, held, threadgroup.as_ref())?;
            let Some(restore) = &tile.restore else {
                return Ok(());
            };
            // SAFETY: the encoder's state holds the borrow until the app's is back below.
            let lent = unsafe { self.building().lend_render_pipeline(restore) };
            self.set_base(lent);
            let drawn = self.draw_helper(side, words, held);
            self.set_base(state.clone());
            drawn
        });
        self.results.resume(counted);
        ran
    }

    fn tile_memory(&mut self) -> &mut Memory {
        &mut self.pass.native.get_or_insert_default().memory
    }

    /// Memory of the pass's own, kept until the command buffer retires.
    fn tile_block(&mut self, bytes: u32) -> Result<Arc<memory::Block>, Error> {
        let building = (self.building.as_deref_mut())
            .expect("an encoder holds its command buffer's recording until it ends");
        let core = building.device.core();
        let memory = core.take_memory(MemoryClass::Private, u64::from(bytes), Site::PrivateArena)?;
        let block = Arc::new(memory::Block::new(memory, Arc::clone(core)));
        building.keep_block(&block);
        Ok(block)
    }

    /// The frame of the next dispatch, of `bytes` at least.
    fn tile_frame(&mut self, bytes: u32) -> Result<Arc<memory::Block>, Error> {
        self.tile_memory().frames.swap(0, 1);
        let block = match self.tile_memory().frames[0].take() {
            Some(block) if block.memory.len >= u64::from(bytes) => block,
            _ => self.tile_block(bytes)?,
        };
        self.tile_memory().frames[0] = Some(Arc::clone(&block));
        Ok(block)
    }

    /// The save or restore program, whichever is the state set, over the pass: its two buffers are
    /// the parameter words and the frame.
    fn draw_helper(
        &mut self,
        side: u32,
        words: (Placed, u32),
        frame: (Placed, u32),
    ) -> Result<(), Error> {
        let mut own = Box::new(Tables::new());
        own.buffers[0] = Bound::Bytes(words.0, words.1, 0);
        own.buffers[1] = Bound::Bytes(frame.0, frame.1, 0);
        let app = self.tile.replace(own);
        let memory = self.threadgroup_memory.take();
        let drawn = self.with_tile(|e| e.draw_tiles([side; 2]));
        self.threadgroup_memory = memory;
        self.tile = app;
        drawn
    }

    /// Ends the rendering, runs the kernel over the tiles, and begins the rendering again.
    fn run_tile_kernel(
        &mut self,
        tile: &crate::render::TileKernel,
        grid: &Grid,
        [width, height]: [u32; 2],
        words: (Placed, u32),
        frame: (Placed, u32),
        threadgroup: Option<&(Arc<memory::Block>, u32, bool)>,
    ) -> Result<(), Error> {
        self.lane_flush();
        let mut building = (self.building.take())
            .expect("an encoder holds its command buffer's recording until it ends");
        // SAFETY: the command buffer is inside the pass's rendering, which nothing else records
        // into while the encoder holds it.
        unsafe { self.pass.end(&self.core.device, self.command) };
        building.count(Metric::RenderingInterrupts);
        let ordered = |building: &mut Building| -> Result<(), Error> {
            let command = building.ordered_command()?;
            building.barrier(command, Reach::Commands, Metric::OtherBarriers);
            Ok(())
        };
        if let Some((block, bytes, true)) = threadgroup {
            let (buffer, offset) = block.memory.range(0);
            // SAFETY: the command buffer records outside any rendering and keeps the block, whose
            // first `bytes`, a multiple of 16, no command used yet.
            unsafe {
                let device = &self.core.device;
                device.cmd_fill_buffer(self.command, buffer, offset, u64::from(*bytes), 0);
            }
        }
        let mut ran = ordered(&mut building);
        let mut encoder = ComputeCommandEncoder::inside(self.command_buffer.clone(), building);
        if ran.is_ok() {
            ran = (|| {
                if let Some(tables) = &self.tile {
                    for (index, bound) in (0..).zip(&tables.buffers) {
                        match bound {
                            Bound::Empty => {}
                            Bound::Buffer { buffer, offset, .. } => {
                                encoder.set_lent_buffer(buffer, *offset, index)?
                            }
                            &Bound::Bytes(at, length, _) => encoder.set_placed(at, length, index)?,
                        }
                    }
                    for (index, texture) in (0..).zip(&tables.textures) {
                        if let Some(texture) = texture {
                            encoder.put_texture(Some(texture.clone()), index);
                        }
                    }
                    for (index, sampler) in tables.samplers.iter().enumerate() {
                        if let Some(sampler) = sampler {
                            encoder.set_lent_sampler(sampler, index);
                        }
                    }
                }
                encoder.set_placed(words.0, words.1, tile.layout.words)?;
                encoder.set_placed(frame.0, frame.1, tile.layout.frame)?;
                if let (Some(slot), Some((block, bytes, _))) = (tile.layout.memory, threadgroup) {
                    encoder.set_placed(placed(block), *bytes, slot)?;
                }
                // Each argument's length, as the parameter words hold it.
                for (&index, argument) in (tile.layout.arguments.iter())
                    .zip(grid.words[LOAD + 1..].as_chunks::<2>().0)
                {
                    encoder.set_threadgroup_memory_length(argument[0], index)?;
                }
                encoder.set_compute_pipeline_state(&tile.kernel)?;
                encoder.dispatch_threadgroups([grid.tiles[0], grid.tiles[1], 1], [width, height, 1])
            })();
        }
        building = encoder.release();
        self.tile_memory().stored |= ran.is_ok() && threadgroup.is_some();
        ran = ran.and(ordered(&mut building));
        // The kernel's push bytes replaced the draws'.
        building.pushes_lost();
        self.building = Some(building);
        // SAFETY: the command buffer records outside any rendering and keeps each attachment's
        // texture until it retires; each attachment stays in the layout the pass renders it in,
        // and the barriers above order the kernel after the rendering and before the next.
        unsafe { self.pass.begin(&self.core.device, self.command, true) };
        self.wrote = false;
        self.changed();
        ran
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(matches: bool, arguments: &[u32]) -> TileLayout {
        TileLayout {
            reads: true,
            restores: true,
            matches,
            counts_threads: false,
            words: 30,
            frame: 29,
            memory: (!arguments.is_empty()).then_some(28),
            arguments: arguments.to_vec(),
            pixel_bytes: 9,
            edges: false,
        }
    }

    #[test]
    fn the_edge_is_lost_where_the_tiles_held_more_than_zero() {
        let (zero, mut clear) = ([0; 32], [0; 32]);
        clear[7] = 1;
        for (area, start, larger, lost) in [
            ([64, 32], &clear, true, false), // whole tiles
            ([47, 32], &zero, false, false),
            ([47, 32], &clear, false, true),
            ([64, 49], &clear, false, true),
            ([47, 32], &zero, true, true),
        ] {
            assert_eq!(edge_lost(area, 32, start, larger), lost, "{area:?}");
        }
        assert!(partial([48, 32], 32) && !partial([48, 32], 16));
    }

    #[test]
    fn the_edge_is_unknown_where_an_attachment_passes_a_partial_rendering() {
        let (small, whole) = ([47, 49], [64, 64]);
        for (reach, extents, unknown) in [
            (small, vec![small, small], false),
            (small, vec![small, whole], true), // depth past the colour
            (small, vec![whole, small], true), // colour past the depth
            (small, vec![[47, 64]], true),
            (whole, vec![whole, [128, 128]], false), // renderTargetWidth: 47, 49 of one size
            (whole, vec![whole], false),
        ] {
            assert_eq!(edge_unknown(reach, 32, extents.clone()), unknown, "{reach:?} {extents:?}");
        }
    }

    #[test]
    fn a_grid_covers_the_pass_in_whole_tiles() {
        let grid = Grid::of(&layout(true, &[]), [70, 48], (32, 0), [32, 32], None).unwrap();
        assert_eq!(grid.words, [32, 32, 3, 2, 70, 48, 32, 32, 0, 0]);
        assert_eq!((grid.tiles, grid.frame, grid.threadgroup), ([3, 2], 6 * 1024 * 9, 0));
        // threadsPerTile below the tile: the same tiles and frame.
        let part = Grid::of(&layout(false, &[]), [70, 48], (32, 0), [8, 4], None).unwrap();
        assert_eq!((part.words[6], part.words[7], part.tiles), (8, 4, [3, 2]));
        let counts = TileLayout { counts_threads: true, ..layout(false, &[]) };
        assert!(Grid::of(&counts, [70, 48], (32, 0), [8, 4], None).is_err());
        assert!(Grid::of(&counts, [70, 48], (32, 0), [32, 32], None).is_ok());
        for (matches, threads) in [(true, [16, 32]), (false, [33, 1]), (false, [0, 4])] {
            assert!(Grid::of(&layout(matches, &[]), [70, 48], (32, 0), threads, None).is_err());
        }
        assert!(Grid::of(&layout(true, &[]), [16384, 16384], (32, 0), [32, 32], None).is_err());
    }

    #[test]
    fn threadgroup_arguments_lie_apart_in_the_memory_of_the_pass() {
        let of = |first: [u32; 2], second: [u32; 2]| {
            let mut arguments = [[0; 2]; 31];
            (arguments[0], arguments[5]) = (first, second);
            Grid::of(&layout(true, &[0, 5]), [32, 16], (16, 4096), [16, 16], Some(&arguments))
        };
        let grid = of([1024, 0], [3072, 1024]).unwrap();
        assert_eq!(grid.words[8..], [4096, 0, 1024, 0, 3072, 1024]);
        assert_eq!(grid.threadgroup, 2 * 4096);
        for (first, second) in [
            ([0, 0], [16, 0]),
            ([1024, 0], [3088, 1024]),
            ([1024, 0], [16, 1008]),
            ([24, 0], [16, 1024]),
            ([16, 8], [16, 1024]),
            ([16, u32::MAX - 15], [16, 0]),
        ] {
            assert!(of(first, second).is_err());
        }
        let none = Grid::of(&layout(true, &[0]), [32, 16], (16, 4096), [16, 16], None);
        assert!(none.is_err());
    }
}
