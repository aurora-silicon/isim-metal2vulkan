//! A native tile function that waits for its whole tile, as a kernel between two renderings of the
//! pass (`crate::render::TileKernel`, tests/metal/native/tile_air.py): the fragment launch of a tile
//! function holds the threads of one SIMD group at a barrier, a compute launch those of the tile.
//!
//! One dispatch is, in order: the save program's draw, where the function reads the imageblock; the
//! rendering's end, which stores every attachment, the private imageblock word's too; a barrier;
//! the kernel, one threadgroup for each tile in each layer of the pass; a barrier; the rendering again, which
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
    /// Each tile's threadgroup memory, which lasts for the pass, from the first dispatch or draw of
    /// a function with some.
    threadgroup: Option<Arc<memory::Block>>,
    /// It holds what the pass's tiles do: a dispatch stored into it, or a draw had it cleared.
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
    /// The threadgroups of the kernel's dispatch: the tiles across and down, and the layers.
    tiles: [u32; 3],
    /// The bytes of the frame, and of every tile's threadgroup memory, of all layers.
    frame: u32,
    threadgroup: u32,
}

/// Whether a pass of `area` has partial tiles.
fn partial(area: [u32; 2], tile: [u32; 2]) -> bool {
    area.iter().zip(tile).any(|(&n, side)| n % side != 0)
}

/// The pixels a pass of `area` has in whole tiles of size `tile`: where the threads of a tile
/// function run. An empty tile, which the driver refuses, has none past the area.
fn grid(area: [u32; 2], tile: [u32; 2]) -> [u32; 2] {
    std::array::from_fn(|k| area[k].checked_next_multiple_of(tile[k]).unwrap_or(area[k]))
}

/// Whether past a rendering's `reach` ([`Pass::reach`]) the threads of `grid` read otherwise once
/// it has ended and begun again, which loads every attachment that far: zero is what a colour reads
/// there then where every attachment ends with the pass, and before it `start`. What it reads
/// beside a `larger` attachment is not known. Nearer, a load brings back what was there.
fn edge_lost(reach: [u32; 2], grid: [u32; 2], start: &[u32; 32], larger: bool) -> bool {
    grid.iter().zip(reach).any(|(&n, reach)| n > reach) && (larger || *start != [0; 32])
}

/// Whether the threads of `grid` read what is not known: past a rendering's `reach`
/// ([`Pass::reach`]), which nothing loads or clears, in one of the attachments, of `extents`.
fn edge_unknown(reach: [u32; 2], grid: [u32; 2], extents: impl IntoIterator<Item = [u32; 2]>) -> bool {
    extents.into_iter().any(|extent| (0..2).any(|k| grid[k].min(extent[k]) > reach[k]))
}

/// How many tiles of size `tile` a pass of `area` has across and down.
fn tiles(area: [u32; 2], tile: [u32; 2]) -> [u32; 2] {
    [area[0].div_ceil(tile[0]), area[1].div_ceil(tile[1])]
}

/// Whether one of `extents`, the sizes of a pass's attachments, has tiles of size `tile` that the
/// pass, which ends at `area`, has not.
fn tiles_past(area: [u32; 2], tile: [u32; 2], extents: impl IntoIterator<Item = [u32; 2]>) -> bool {
    // An empty tile is the driver's to refuse.
    !tile.contains(&0) && extents.into_iter().any(|extent| tiles(extent, tile) != tiles(area, tile))
}

/// Where words 8 and 9 (`MEMORY` and `LOAD`) are.
const LOAD: usize = 9;

impl Grid {
    /// The dispatch of `threads` over a pass of `area` pixels and `layers` in tiles of size `tile`
    /// that reserve `reserved` bytes of threadgroup memory, with the encoder's threadgroup
    /// `arguments`.
    ///
    /// Err: why it does not run.
    fn of(
        layout: &TileLayout,
        (area, layers): ([u32; 2], u32),
        (tile, reserved): ([u32; 2], u32),
        threads: [u32; 2],
        arguments: Option<&TileArguments>,
    ) -> Result<Grid, &'static str> {
        if layout.matches && threads != tile {
            return Err("dispatchThreadsPerTile: threadsPerTile is not the pass's tile size, \
                        which the state's threadgroupSizeMatchesTileSize asks for");
        }
        if threads.iter().zip(tile).any(|(&n, side)| n == 0 || n > side) {
            return Err("dispatchThreadsPerTile: threadsPerTile is empty or past the pass's tile size");
        }
        // A tile has one threadgroup whatever its size, so threads stand a tile's side apart from
        // tile to tile; what Metal then counts as the grid's threads is not known.
        if layout.counts_threads && threads != tile {
            return Err("dispatchThreadsPerTile: a tile function with a threadgroup barrier and a \
                        threads_per_grid argument, and threadsPerTile below the pass's tile size");
        }
        let [across, down] = tiles(area, tile);
        let mut words = [tile, [across, down], area, threads].concat();
        words.extend([reserved, 0]);
        words.extend(places(&layout.arguments, reserved, arguments)?.into_iter().flatten());
        let count = u64::from(across) * u64::from(down) * u64::from(layers);
        let bytes = |each: u64| (count.checked_mul(each)).and_then(|n| u32::try_from(n).ok()).filter(|&n| n <= 1 << 31);
        let pixels = u64::from(tile[0]) * u64::from(tile[1]) * u64::from(layout.pixel_bytes);
        let threadgroup = match layout.arguments.is_empty() {
            true => 0,
            false => bytes(u64::from(reserved)).ok_or(MEMORY_LIMIT)?,
        };
        let Some(frame) = bytes(pixels) else {
            return Err("dispatchThreadsPerTile: a tile function's memory for this pass passes 2 GiB");
        };
        Ok(Grid {
            words,
            tiles: [across, down, layers],
            frame,
            threadgroup,
        })
    }

    fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
}

/// The length and offset of each of a function's threadgroup `slots` in the `reserved` bytes a tile
/// has, as the encoder's `arguments` place them.
///
/// Err: why the function does not run with them.
fn places(
    slots: &[u32],
    reserved: u32,
    arguments: Option<&TileArguments>,
) -> Result<Vec<[u32; 2]>, &'static str> {
    let mut taken: Vec<[u32; 2]> = Vec::new();
    for &slot in slots {
        let [length, offset] = arguments.map_or([0; 2], |a| a[slot as usize]);
        if length == 0 {
            return Err("a threadgroup argument has no memory (setThreadgroupMemoryLength:offset:atIndex:)");
        }
        let end = offset.checked_add(length).filter(|&end| end <= reserved);
        let Some(end) = end.filter(|_| (length | offset) % 16 == 0) else {
            return Err("a threadgroup argument is outside the pass's threadgroupMemoryLength or not in \
                        steps of 16 bytes");
        };
        if taken.iter().any(|&[from, length]| offset < from + length && from < end) {
            return Err("two threadgroup arguments share memory");
        }
        taken.push([offset, length]);
    }
    Ok(taken.into_iter().map(|[offset, length]| [length, offset]).collect())
}

const MEMORY_LIMIT: &str = "the threadgroup memory of the pass's tiles passes 2 GiB";

/// The bytes of the threadgroup memory of all `tiles` of a pass that reserves `reserved` in each.
fn memory_bytes(tiles: [u32; 2], reserved: u32) -> Result<u32, &'static str> {
    let bytes = u64::from(tiles[0]) * u64::from(tiles[1]) * u64::from(reserved);
    (u32::try_from(bytes).ok().filter(|&n| n <= 1 << 31))
        .ok_or(MEMORY_LIMIT)
}

/// The constant buffer of a fragment function with threadgroup arguments (tile_draw.py's `SHIFT_X`
/// and on): log2 of the tile's width, the tiles across the pass, the bytes of one tile's memory,
/// log2 of its height, then the address of each argument's place in the first tile's, which starts
/// at `address`.
fn memory_words(
    (tile, across, reserved): ([u32; 2], u32, u32),
    address: u64,
    places: &[[u32; 2]],
) -> Vec<u8> {
    let head = [tile[0].ilog2(), across, reserved, tile[1].ilog2()].into_iter().flat_map(u32::to_le_bytes);
    let addresses = places.iter().map(|&[_, offset]| address + u64::from(offset));
    head.chain(addresses.flat_map(u64::to_le_bytes)).collect()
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

/// Why a tile function that runs as a draw is refused in a pass with tiles of another size, `$tile`.
macro_rules! other_size {
    ($tile:literal) => {
        concat!(
            "dispatchThreadsPerTile: threadsPerTile is not the pass's tile size, ", $tile,
            ", and the tile function has no threadgroup barrier and no threadgroup memory"
        )
    };
}

/// Whether a tile function that runs as a draw, one thread for each pixel, can run with `threads` a
/// tile in a pass that names tiles of size `named`.
///
/// Err: why it does not.
fn whole_tile(threads: [u32; 2], named: Option<[u32; 2]>) -> Result<(), &'static str> {
    match named {
        Some(tile) if threads != tile => Err(match tile {
            [32, 32] => other_size!("32x32"),
            [32, 16] => other_size!("32x16"),
            _ => other_size!("16x16"),
        }),
        _ => Ok(()),
    }
}

fn refused(call: &'static str) -> Error {
    Error::Vulkan {
        call,
        result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
    }
}

impl RenderCommandEncoder {
    /// Refuses `threads` a tile of a tile function that runs as a draw ([`whole_tile`]).
    pub(super) fn whole_tile(&self, threads: [u32; 2]) -> Result<(), Error> {
        let named = self.pass.native.as_ref().and_then(|native| native.size);
        whole_tile(threads, named.map(|(tile, _)| tile)).map_err(refused)
    }

    /// Refuses `threads` a tile of a tile function that runs as a draw where the driver would run it
    /// on tiles outside the pass too, and keep what it writes there.
    pub(super) fn tiles_end(&self, threads: [u32; 2]) -> Result<(), Error> {
        let tile = self.base.as_ref().and_then(|state| state.inner.compiled.native_tile());
        let extents = || self.pass.targets().map(|target| target.attachment.extent);
        if tile.is_some_and(|tile| !tile.takes_area()) && tiles_past(self.pass.area, threads, extents()) {
            return Err(refused(
                "dispatchThreadsPerTile: a tile function without a threadgroup barrier and without threadgroup memory, in a pass that ends a tile or more before an attachment does, where this driver would run it too (TDA)",
            ));
        }
        Ok(())
    }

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
            && edge_lost(
                self.pass.reach,
                grid(self.pass.area, self.pass.tile().0),
                &self.tile_start(),
                self.larger_attachment(),
            )
        {
            self.tile_memory().edge_lost = true;
        }
    }

    /// Err: the state set is a tile function that runs as a draw and writes memory, where what the
    /// threads past the pass's edge read is not known, or no longer what the pass started with.
    ///
    /// One that writes memory where only its code shows it runs there, and the log says so once:
    /// most of an application's passes have partial tiles, and whether it stores anything that
    /// depends on what those threads read is not known (suite `tile_edges_argument`).
    pub(super) fn tile_start_kept(&self) -> Result<(), Error> {
        let state = self.base.as_ref();
        let named = state.is_some_and(|state| state.native_stores());
        if !named && !state.is_some_and(|state| state.native_unnamed_stores()) {
            return Ok(());
        }
        let threads = grid(self.pass.area, self.pass.tile().0);
        let call = if edge_unknown(self.pass.reach, threads, self.extents()) {
            "dispatchThreadsPerTile: a tile function without a threadgroup barrier that writes memory, in a pass whose last tiles are partial, where an attachment goes on past them"
        } else if self.pass.native.as_ref().is_some_and(|native| native.memory.edge_lost) {
            "dispatchThreadsPerTile: a tile function without a threadgroup barrier that writes memory, after one with a barrier or another interruption of the pass, with partial tiles and a clear colour other than zero or an attachment larger than the pass"
        } else {
            return Ok(());
        };
        if named {
            return Err(refused(call));
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            eprintln!("mtlvk: runs, though what it reads past the pass's edge is not known: {call} through an argument buffer");
        });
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
        if self.pass.layers > 1 && !tile.layout.layered {
            return Err(refused(
                "dispatchThreadsPerTile: a tile function with a threadgroup barrier, compiled for one layer, in a layered pass",
            ));
        }
        // The threads past the pass's edge read imageblock memory too, which the kernel has to know.
        let size = self.pass.tile().0;
        if tile.layout.reads && partial(self.pass.area, size) {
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
        let area = (self.pass.area, self.pass.layers.max(1));
        let mut grid = Grid::of(&tile.layout, area, self.pass.tile(), threads, arguments).map_err(refused)?;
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
        self.results_paused()?;
        let counted = self.results.hold();
        self.rendering();
        let drawn = match tile.layout.reads {
            true => self.draw_helper(size, words, held),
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
            let drawn = self.draw_helper(size, words, held);
            self.set_base(state.clone());
            drawn
        });
        self.results.resume(counted);
        ran
    }

    /// Before a draw of `call` under a state or threadgroup arguments no draw took yet: where the
    /// state's fragment function has threadgroup arguments, binds what it finds its tile's memory
    /// through ([`TILE_MEMORY_SLOT`]). That memory is the one the pass's tile functions fill, and
    /// starts as zero: a draw that reads it before any of them ends the rendering to clear it.
    ///
    /// Err: [`Error::Vulkan`] of `draw` naming what does not run. The draw is not recorded.
    pub(super) fn set_tile_memory(&mut self, call: Call<'_>) -> Result<(), Error> {
        let state = self.base.as_ref().filter(|state| state.inner.compiled.tile_arguments.is_some());
        let Some(compiled) = state.map(|state| Arc::clone(&state.inner.compiled)) else {
            self.tile_memory_set = true;
            return Ok(());
        };
        let slots = compiled.tile_arguments.as_deref().unwrap_or_default();
        if matches!(call, Call::Commands { .. }) {
            return Err(refused(
                "draw: an indirect command buffer with a fragment function that has threadgroup arguments",
            ));
        }
        if self.pass.layers > 1 {
            return Err(refused(
                "draw: a fragment function with threadgroup arguments in a layered pass",
            ));
        }
        let (tile, reserved) = self.pass.tile();
        let arguments = self.threadgroup_memory.as_deref().and_then(|memory| memory.tile.as_ref());
        let places = places(slots, reserved, arguments).map_err(refused)?;
        let tiles = tiles(self.pass.area, tile);
        let bytes = memory_bytes(tiles, reserved).map_err(refused)?;
        let held = self.tile_memory().threadgroup.clone();
        let block = match (held, self.tile_memory().stored) {
            (Some(block), true) => block,
            (held, _) => {
                let block = match held {
                    Some(block) => block,
                    None => self.tile_block(bytes)?,
                };
                let (command, (buffer, offset)) = (self.command, block.memory.range(0));
                self.interrupt(false, |building, core| {
                    // SAFETY: the command buffer records outside any rendering and keeps the block,
                    // of `bytes`, a multiple of 16, at least, which no command stored into yet.
                    unsafe {
                        core.device.cmd_fill_buffer(command, buffer, offset, u64::from(bytes), 0)
                    };
                    let command = building.ordered_command()?;
                    building.barrier(command, Reach::Commands, Metric::OtherBarriers);
                    Ok(())
                })?;
                let memory = self.tile_memory();
                (memory.threadgroup, memory.stored) = (Some(Arc::clone(&block)), true);
                self.changed();
                block
            }
        };
        let words = memory_words((tile, tiles[0], reserved), block.memory.address, &places);
        let placed = self.building().write_ring_constant(&words)?;
        self.tables[FRAGMENT].buffers[TILE_MEMORY_SLOT as usize] =
            Bound::Bytes(placed, words.len() as u32, 0);
        self.rebound(crate::lane::VB);
        self.tile_memory_set = true;
        Ok(())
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
        size: [u32; 2],
        words: (Placed, u32),
        frame: (Placed, u32),
    ) -> Result<(), Error> {
        let mut own = Box::new(Tables::new());
        own.buffers[0] = Bound::Bytes(words.0, words.1, 0);
        own.buffers[1] = Bound::Bytes(frame.0, frame.1, 0);
        let app = self.tile.replace(own);
        let memory = self.threadgroup_memory.take();
        let drawn = self.with_tile(|e| e.draw_tiles(size));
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
                encoder.dispatch_threadgroups(grid.tiles, [width, height, 1])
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
            layered: true,
        }
    }

    #[test]
    fn a_drawn_tile_function_covers_the_tile_the_pass_names() {
        for (threads, named, runs) in [
            ([32, 32], Some([32, 32]), true),
            ([32, 16], Some([32, 16]), true),
            ([32, 16], Some([32, 32]), false), // four samples: what the driver's own tile is
            ([16, 16], Some([32, 32]), false),
            ([32, 32], Some([16, 16]), false),
            ([16, 32], Some([32, 16]), false),
            ([32, 16], None, true), // the driver compares it with its own
        ] {
            let refused = whole_tile(threads, named).err();
            let [w, h] = named.unwrap_or(threads);
            let size = format!("dispatchThreadsPerTile: threadsPerTile is not the pass's tile size, {w}x{h}, and");
            assert_eq!(refused.is_none(), runs, "{threads:?} {named:?}");
            assert!(refused.is_none_or(|why| why.starts_with(&size)), "{refused:?} {named:?}");
        }
    }

    #[test]
    fn a_smaller_pass_has_fewer_tiles_than_an_attachment() {
        let (whole, narrow) = ([128, 128], [128, 64]);
        for (area, tile, extents, past) in [
            ([64, 64], [32, 16], vec![whole], true),
            ([64, 128], [32, 32], vec![whole], true),
            ([64, 64], [32, 32], vec![[64, 64], narrow], true), // a larger depth beside the colour
            ([128, 64], [32, 32], vec![narrow, narrow], false),
            ([47, 49], [32, 32], vec![[64, 64]], false), // the last tiles are the attachment's
            ([47, 49], [32, 16], vec![[64, 64]], false),
            ([47, 40], [32, 32], vec![[64, 64]], false),
            ([47, 40], [32, 16], vec![[64, 64]], true), // 40 rounds up to 64 with 32, to 48 with 16
            ([47, 64], [16, 16], vec![[64, 64]], true),
            ([64, 64], [0, 0], vec![whole], false), // the driver's to refuse
            ([64, 64], [32, 32], vec![], false),    // no attachment
        ] {
            assert_eq!(tiles_past(area, tile, extents.clone()), past, "{area:?} {tile:?} {extents:?}");
        }
    }

    #[test]
    fn the_edge_is_lost_where_the_tiles_held_more_than_zero() {
        let (zero, mut clear) = ([0; 32], [0; 32]);
        clear[7] = 1;
        for (area, reach, start, larger, lost) in [
            ([64, 32], [64, 32], &clear, true, false), // whole tiles
            ([47, 32], [47, 32], &zero, false, false),
            ([47, 32], [47, 32], &clear, false, true),
            ([64, 49], [64, 49], &clear, false, true),
            ([47, 32], [47, 32], &zero, true, true),
            ([97, 97], [128, 128], &clear, true, false), // the rendering reaches the tiles' end
            ([97, 97], [128, 120], &clear, true, true),
        ] {
            assert_eq!(edge_lost(reach, grid(area, [32, 32]), start, larger), lost, "{area:?} {reach:?}");
        }
        // The threads end before the rendering does.
        assert!(!edge_lost([64, 60], grid([64, 40], [32, 16]), &clear, true));
        assert_eq!((grid([64, 40], [32, 16]), grid([1, 33], [16, 16])), ([64, 48], [16, 48]));
        assert_eq!((grid([47, 49], [0, 0]), grid([u32::MAX, 1], [32, 32])), ([47, 49], [u32::MAX, 32]));
        assert!(partial([48, 32], [32, 32]) && !partial([48, 32], [16, 16]));
        assert!(!partial([64, 48], [32, 16]) && partial([48, 32], [32, 16]) && partial([64, 40], [32, 16]));
    }

    #[test]
    fn the_edge_is_unknown_where_an_attachment_passes_a_partial_rendering() {
        let (small, whole) = ([47, 49], [64, 64]);
        for (area, reach, tile, extents, unknown) in [
            (small, small, [32, 32], vec![small, small], false),
            (small, small, [32, 32], vec![small, whole], true), // depth past the colour
            (small, small, [32, 32], vec![whole, small], true), // colour past the depth
            (small, small, [32, 32], vec![[47, 64]], true),
            (small, whole, [32, 32], vec![whole, [128, 128]], false), // renderTargetWidth: 47, 49 of one size
            (small, whole, [32, 32], vec![whole], false),
            // The rendering ends inside a tile, and the threads before that: 40 has tiles to 48.
            ([64, 40], [64, 60], [32, 16], vec![[96, 60]], false),
            ([64, 40], [64, 60], [32, 32], vec![[96, 60]], false), // to 64, past which nothing is
            ([64, 40], [64, 60], [32, 32], vec![[96, 60], [64, 64]], true),
            ([64, 60], [64, 60], [32, 16], vec![[96, 60]], false), // the attachment goes on beside the tiles
            ([97, 97], [128, 128], [32, 32], vec![[200, 200], [200, 200]], false),
            (small, small, [0, 0], vec![whole], false), // the driver's to refuse
        ] {
            assert_eq!(edge_unknown(reach, grid(area, tile), extents.clone()), unknown, "{area:?} {reach:?} {tile:?} {extents:?}");
        }
    }

    #[test]
    fn a_grid_covers_the_pass_in_whole_tiles() {
        let grid = Grid::of(&layout(true, &[]), ([70, 48], 1), ([32, 32], 0), [32, 32], None).unwrap();
        assert_eq!(grid.words, [32, 32, 3, 2, 70, 48, 32, 32, 0, 0]);
        assert_eq!((grid.tiles, grid.frame, grid.threadgroup), ([3, 2, 1], 6 * 1024 * 9, 0));
        // threadsPerTile below the tile: the same tiles and frame.
        let part = Grid::of(&layout(false, &[]), ([70, 48], 1), ([32, 32], 0), [8, 4], None).unwrap();
        assert_eq!((part.words[6], part.words[7], part.tiles), (8, 4, [3, 2, 1]));
        let counts = TileLayout { counts_threads: true, ..layout(false, &[]) };
        assert!(Grid::of(&counts, ([70, 48], 1), ([32, 32], 0), [8, 4], None).is_err());
        assert!(Grid::of(&counts, ([70, 48], 1), ([32, 32], 0), [32, 32], None).is_ok());
        for (matches, threads) in [(true, [16, 32]), (false, [33, 1]), (false, [0, 4])] {
            assert!(Grid::of(&layout(matches, &[]), ([70, 48], 1), ([32, 32], 0), threads, None).is_err());
        }
        assert!(Grid::of(&layout(true, &[]), ([16384, 16384], 1), ([32, 32], 0), [32, 32], None).is_err());
        // A pass with four samples a pixel, whose layout counts the bytes of all of them.
        let wide = Grid::of(&layout(true, &[]), ([70, 40], 1), ([32, 16], 0), [32, 16], None).unwrap();
        assert_eq!(wide.words, [32, 16, 3, 3, 70, 40, 32, 16, 0, 0]);
        assert_eq!((wide.tiles, wide.frame), ([3, 3, 1], 9 * 512 * 9));
        for threads in [[16, 32], [32, 32], [16, 16]] {
            assert!(Grid::of(&layout(true, &[]), ([70, 40], 1), ([32, 16], 0), threads, None).is_err());
        }
        assert!(Grid::of(&layout(false, &[]), ([70, 40], 1), ([32, 16], 0), [16, 32], None).is_err());
        assert!(Grid::of(&layout(false, &[]), ([70, 40], 1), ([32, 16], 0), [32, 8], None).is_ok());
    }

    #[test]
    fn every_layer_has_a_frame_and_memory_of_its_own() {
        let mut arguments = [[0; 2]; 31];
        arguments[0] = [256, 0];
        let of = |area| Grid::of(&layout(true, &[0]), area, ([32, 32], 512), [32, 32], Some(&arguments));
        let (one, six) = (of(([70, 48], 1)).unwrap(), of(([70, 48], 6)).unwrap());
        assert_eq!((one.tiles, six.tiles), ([3, 2, 1], [3, 2, 6]));
        assert_eq!((six.frame, six.threadgroup), (6 * one.frame, 6 * one.threadgroup));
        // The programs count from their layer's own part: the same words.
        assert_eq!(six.words, one.words);
        assert!(of(([4096, 4096], 14)).is_ok() && of(([4096, 4096], 15)).is_err());
    }

    #[test]
    fn a_fragment_function_finds_its_tiles_memory() {
        let mut arguments = [[0; 2]; 31];
        (arguments[5], arguments[2]) = ([16, 4096], [4096, 0]);
        let held = places(&[5, 2], 8192, Some(&arguments)).unwrap();
        assert_eq!(held, [[16, 4096], [4096, 0]]);
        assert!(places(&[5, 2], 4096, Some(&arguments)).is_err());
        assert!(places(&[5], 0, Some(&arguments)).is_err()); // a pass that reserves none
        let words = memory_words(([32, 16], 3, 8192), 0x1_0000_0100, &held);
        let (head, addresses) = words.split_at(16);
        assert_eq!(head, [5u32, 3, 8192, 4].map(u32::to_le_bytes).as_flattened());
        assert_eq!(addresses, [0x1_0000_1100u64, 0x1_0000_0100].map(u64::to_le_bytes).as_flattened());
        assert_eq!(memory_bytes([3, 4], 8192), Ok(12 * 8192));
        assert!(memory_bytes([1024, 1024], 32768).is_err());
    }

    #[test]
    fn threadgroup_arguments_lie_apart_in_the_memory_of_the_pass() {
        let of = |first: [u32; 2], second: [u32; 2]| {
            let mut arguments = [[0; 2]; 31];
            (arguments[0], arguments[5]) = (first, second);
            Grid::of(&layout(true, &[0, 5]), ([32, 16], 1), ([16, 16], 4096), [16, 16], Some(&arguments))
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
        let none = Grid::of(&layout(true, &[0]), ([32, 16], 1), ([16, 16], 4096), [16, 16], None);
        assert!(none.is_err());
    }
}
