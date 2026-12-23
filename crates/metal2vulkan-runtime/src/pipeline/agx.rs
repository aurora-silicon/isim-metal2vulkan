//! Native compute pipelines: Apple-compiled kernels the operator's compiler
//! returns with an ISC1 recipe (tests/metal/native/compute.py), or the private
//! ahead-of-time cache (`ISIM_AGX_CACHE`, one reply per request digest, as for
//! render pipelines: tests/metal/native/aot.py) holds. No SPIR-V
//! module or translator cache is involved. The private ICD decodes and checks
//! the recipe again, and binds the code to its digest before any upload.
use super::*;
use crate::accel::Intersects;
use metal2vulkan::pipeline::UnboundAccesses;
use std::ffi::CStr;
use std::io::Read;
use sha2::{Digest, Sha256};
use std::os::unix::ffi::OsStrExt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The interface slot of Apple's indirect-command-buffer table (driver slot 49 of a kernel that encodes
/// indirect command buffers, tests/metal/native/icb_layout.md): no Metal buffer slot, so nothing an app binds.
pub(crate) const ICB_TABLE_SLOT: u32 = 49;
/// The bytes of that table a kernel may read by itself: its head, two addresses. A recipe that preloads them
/// into uniforms has the slot with [`BOUNDS`], and these are the bounds.
pub(crate) const ICB_TABLE_BYTES: u64 = 16;
/// The GPU address of the table the embedder keeps for those kernels (0: none yet).
static ICB_TABLE: AtomicU64 = AtomicU64::new(0);

/// Sets the address every kernel that encodes indirect command buffers reads its object table from.
pub fn set_icb_table(address: u64) {
    ICB_TABLE.store(address, Ordering::Release);
}

/// The table's address, or 0 before the embedder set one.
pub(crate) fn icb_table() -> u64 {
    ICB_TABLE.load(Ordering::Acquire)
}

type Create = unsafe extern "C" fn(
    vk::Device,
    *const u8,
    usize,
    *const u8,
    usize,
    *const u32,
    *const u32,
    u32,
    *mut vk::Pipeline,
) -> vk::Result;
type CreateLinked = unsafe extern "C" fn(
    vk::Device,
    *const u8,
    usize,
    *const u8,
    usize,
    *const u32,
    *const u32,
    u32,
    *mut u64,
    *mut u64,
    u32,
    *mut vk::Pipeline,
) -> vk::Result;
/// `isim_create_compute_tile`: `isim_create_compute` with the tile, width and height, the
/// kernel's imageblock is laid out in.
type CreateTile = unsafe extern "C" fn(
    vk::Device,
    *const u8,
    usize,
    *const u8,
    usize,
    *const u32,
    *const u32,
    u32,
    *const u32,
    *mut vk::Pipeline,
) -> vk::Result;
type Threads = unsafe extern "C" fn(vk::CommandBuffer, u32, u32, u32);

/// The ICD's exact-grid dispatch, resolved with the first native kernel.
static THREADS: OnceLock<Threads> = OnceLock::new();

const READ: u8 = 1;
const WRITE: u8 = 2;
const BOUNDS: u8 = 4;
/// A buffer a `[[stage_in]]` layout of `MTLBufferLayoutStrideDynamic` fetches from: its bind
/// stride is pushed after the stage-in region.
const STRIDE: u8 = 8;
/// A tensor argument (`ISIM_CS_ACCESS_TENSOR`, with [`BOUNDS`]): bound into the tensor table, its
/// bind offset pushed beside its address like any bounded buffer's. The ICD derives the table and
/// the tensor's index from the two.
#[cfg(test)]
const TENSOR: u8 = 16;
/// Uniform range kinds that carry bytes after their record: a literal (`2 * count` bytes) and a
/// literal's address (`ISIM_CS_RANGE_LITERAL_ADDRESS`: as many bytes as its offset field says).
const RANGE_LITERAL: u8 = 6;
const RANGE_LITERAL_ADDRESS: u8 = 9;
const WRITES_MEMORY: u8 = 1;
/// The kernel reads the stage-in region (`[[stage_in]]`), pushed after the resource words.
const STAGE_IN: u8 = 16;
/// The recipe has linked functions: an ISF1 trailer follows (FLAG_LINKED in compute.py).
const FLAG_LINKED: u8 = 64;
const FLAG_RAY_TRACING: u8 = 32;
/// The kernel has an imageblock (`ISIM_CS_FLAG_IMAGEBLOCK`): the byte after the threadgroups
/// is its sample size, at most [`MAX_IMAGEBLOCK_SAMPLE`].
const IMAGEBLOCK: u8 = 128;
const MAX_IMAGEBLOCK_SAMPLE: u8 = 32;
/// The side of the imageblock Borealis lays out for an Apple-compiled kernel (32 by 32 samples):
/// a dispatch's imageblock size may not pass it on either side.
pub(crate) const NATIVE_IMAGEBLOCK_SIDE: u32 = 32;
const HEADER: usize = 94;

/// Whether the code of a target of Apple's compiler traces rays with RIA3, the runtime of the M5's
/// encoding, or with RIA1. `None` for a target no driver of ours takes. A Max runs the Pro's.
pub(crate) fn ria3(target: &[u8]) -> Option<bool> {
    match target {
        b"g17g" | b"g17s" => Some(true),
        b"g15g" | b"g15s" | b"g16g" | b"g17p" => Some(false),
        _ => None,
    }
}

/// Whether the rays of a kernel for `chip` trace instance structures, by its SCS driver bytes per
/// thread. The recipe does not carry the compiler's answer (GPU_LD_MD field 35), and the worker
/// admits each size with one answer only (`inspect` in tests/metal/native/compute.py): RIA3's 40
/// and 244 bytes and RIA1's 72 and 276 without instances, RIA3's 72 and RIA1's 92 with. `None`
/// for any other.
fn instancing(chip: &[u8], driver_bytes: u32) -> Option<bool> {
    match (ria3(chip)?, driver_bytes) {
        (true, 40 | 244) | (false, 72 | 276) => Some(false),
        (true, 72) | (false, 92) => Some(true),
        _ => None,
    }
}

const MAX_REPLY: usize = 4 << 20;

/// A linked kernel's intersection table (`IFT3`, tests/metal/native/intersection.py).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Intersection {
    /// The Metal buffer argument it binds to.
    slot: u32,
    /// The table buffers its leaf program loads.
    buffers: u32,
    launch: Launch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Launch {
    Triangles,
    Boxes,
    InstanceBoxes,
}

/// The most box functions one launch behind instances selects from (Mesa ISIM_CS_MAX_INSTANCE_BOXES).
const MAX_INSTANCE_BOXES: usize = 4;

/// The parts of a recipe the runtime binds and tracks.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    buffers: Vec<(u32, u8)>,
    textures: Vec<(u32, u8)>,
    samplers: Vec<u32>,
    threadgroups: Vec<u32>,
    max_threads: u32,
    shared: u32,
    flags: u8,
    /// The recipe's buffer slot that stands for the indirect command buffer table, if the kernel has one.
    icb_table: Option<u32>,
    /// Linked functions the ISF1 trailer lays out (0: a plain kernel).
    functions: usize,
    /// The direct intersection table the IFT3 record describes.
    intersection: Option<Intersection>,
    /// The kernel traces rays: whether over instance structures ([`instancing`]).
    instancing: Option<bool>,
    /// The bytes of one sample of the kernel's imageblock, if it has one.
    imageblock: Option<u32>,
}

impl Plan {
    fn of(recipe: &[u8]) -> Option<Plan> {
        let header = recipe.get(..HEADER)?;
        if &header[..4] != b"ISC1" {
            return None;
        }
        let u16_at = |at: usize| u32::from(u16::from_le_bytes([header[at], header[at + 1]]));
        // Bytes 82..84: the ray-tracing driver byte count.
        let instancing = match header[84] & FLAG_RAY_TRACING {
            0 => None,
            _ => Some(instancing(&header[4..8], u16_at(82))?),
        };
        let counts = &header[85..94];
        let (nbuf, ntex, nsmp, ntg) = (
            counts[0] as usize,
            counts[1] as usize,
            counts[2] as usize,
            counts[8] as usize,
        );
        let lists = recipe.get(HEADER..HEADER + 2 * (nbuf + ntex) + nsmp)?;
        // Walk to the threadgroups: constexpr words, live inputs, pointers,
        // ranges (a literal carries its bytes), constants. An ISF1 trailer of
        // linked functions may follow them.
        let (nword, nlive, nptr, nrange, nconst) = (
            counts[3] as usize,
            counts[4] as usize,
            counts[5] as usize,
            counts[6] as usize,
            counts[7] as usize,
        );
        let mut at = HEADER + 2 * (nbuf + ntex) + nsmp + 8 * nword + 2 * nlive + 4 * nptr;
        for _ in 0..nrange {
            let range = recipe.get(at..at + 10)?;
            at += 10;
            match range[0] {
                RANGE_LITERAL => at += 2 * usize::from(u16::from_le_bytes([range[4], range[5]])),
                RANGE_LITERAL_ADDRESS => {
                    at += u32::from_le_bytes(range[6..10].try_into().ok()?) as usize
                }
                _ => {}
            }
        }
        at += 4 * nconst;
        let threadgroups = recipe.get(at..at + ntg)?;
        let mut rest = recipe.get(at + ntg..)?;
        let imageblock = if header[84] & IMAGEBLOCK != 0 {
            let (&bytes, tail) = rest.split_first()?;
            if bytes == 0 || bytes > MAX_IMAGEBLOCK_SAMPLE {
                return None;
            }
            rest = tail;
            Some(u32::from(bytes))
        } else {
            None
        };
        // FLAG_LINKED says an ISF1 trailer follows.
        let functions = match header[84] & FLAG_LINKED != 0 {
            false if rest.is_empty() => 0,
            true if rest.len() >= 8 && &rest[..4] == b"ISF1" => {
                usize::from(u16::from_le_bytes([rest[6], rest[7]]))
            }
            _ => return None,
        };
        let intersection = if functions != 0 && header[84] & FLAG_RAY_TRACING != 0 {
            // One table at argument 1, one or two entry offsets and a single launch program.
            let leaf = rest.get(9 + 4 * functions..)?;
            if rest.get(4..6)? != [1, 0] || rest[8] != 1 || leaf.get(..4)? != b"IFT3" {
                return None;
            }
            let half = |at: usize| Some(usize::from(u16::from_le_bytes(leaf.get(at..at + 2)?.try_into().ok()?)));
            let (count, literal) = (half(10)?, half(12)?);
            // (RIA3, SCS driver bytes, class, functions). RIA3 packs 40/72 bytes, RIA1 72/92.
            let launch = match (ria3(&header[4..8])?, u16_at(82), leaf.get(14..16)?, functions) {
                (true, 40, [0, 0], 1 | 2) | (false, 72, [0, 0], 1 | 2) => Launch::Boxes,
                (true, 72, [1, 0], 1) | (false, 92, [1, 0], 1) => Launch::Triangles,
                (true, 72, [0, 0], 1..=MAX_INSTANCE_BOXES)
                | (false, 92, [0, 0], 1..=MAX_INSTANCE_BOXES) => Launch::InstanceBoxes,
                _ => return None,
            };
            if count > 4 || !(4..=96).contains(&literal) || literal % 4 != 0 || leaf.len() != 16 + count + literal {
                return None;
            }
            let mut buffers = 0;
            for &index in leaf.get(16..16 + count)? {
                if index >= 31 || buffers & 1u32 << index != 0 {
                    return None;
                }
                buffers |= 1u32 << index;
            }
            Some(Intersection { slot: 1, buffers, launch })
        } else {
            None
        };
        let pairs = |bytes: &[u8]| -> Vec<(u32, u8)> {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[index, access]| (u32::from(index), access))
                .collect()
        };
        Some(Plan {
            buffers: pairs(&lists[..2 * nbuf]),
            textures: pairs(&lists[2 * nbuf..2 * (nbuf + ntex)]),
            samplers: lists[2 * (nbuf + ntex)..].iter().map(|&s| u32::from(s)).collect(),
            threadgroups: threadgroups.iter().map(|&i| u32::from(i)).collect(),
            max_threads: u16_at(74),
            shared: u32::from_le_bytes(header[60..64].try_into().ok()?),
            flags: header[84],
            icb_table: None,
            functions,
            intersection,
            instancing,
            imageblock,
        })
    }

    /// One push word per resource, in the recipe's order, then the stage-in region (two
    /// `uvec4`, its origin and its size) where the kernel reads it, then one word per buffer a
    /// layout of dynamic stride fetches from, in buffer order: the slot's bind stride
    /// ([`FieldValue::StageInStride`], in its low 32 bits).
    fn interface(&self) -> Interface {
        let mut fields = vec![];
        for &(slot, access) in &self.buffers {
            let mask = if access & BOUNDS != 0 { 3 } else { 0 };
            if Some(slot) == self.icb_table {
                fields.push(FieldValue::BufferAddress { slot: ICB_TABLE_SLOT, mask: 0 });
                continue;
            }
            fields.push(FieldValue::BufferAddress { slot, mask });
        }
        for &(slot, access) in &self.buffers {
            if access & BOUNDS != 0 {
                let slot = if Some(slot) == self.icb_table { ICB_TABLE_SLOT } else { slot };
                fields.push(FieldValue::BufferBounds(slot));
            }
        }
        fields.extend(self.textures.iter().map(|&(slot, _)| FieldValue::NativeTexture(slot)));
        fields.extend(self.samplers.iter().map(|&slot| FieldValue::SamplerId(slot)));
        let stage_in_region = self.flags & STAGE_IN != 0;
        if stage_in_region {
            fields.push(FieldValue::StageInRegion);
        }
        fields.extend(
            (self.buffers.iter())
                .filter(|&&(_, access)| access & STRIDE != 0)
                .map(|&(slot, _)| FieldValue::StageInStride(slot)),
        );
        // Each field takes a word but the region, which takes four.
        let mut push_len = 0;
        let fields = (fields.into_iter())
            .map(|value| {
                let place = Place::Push(push_len);
                push_len += match value {
                    FieldValue::StageInRegion => 32,
                    _ => 8,
                };
                Field { place, value }
            })
            .collect();
        let access = |bits: u8| match (bits & READ != 0, bits & WRITE != 0) {
            (true, true) => Access::ReadWrite,
            (false, true) => Access::Write,
            _ => Access::Read,
        };
        let usage = |bits: u8| {
            let mut usage = TextureUsage::empty();
            if bits & READ != 0 {
                usage |= TextureUsage::SHADER_READ;
            }
            if bits & WRITE != 0 {
                usage |= TextureUsage::SHADER_WRITE;
            }
            usage
        };
        let written = |bits: u8| bits & WRITE != 0;
        // Apple's metadata marks only the slots a kernel stores through. Any buffer may hold a GPU
        // address the kernel loads and then reads or writes through (an argument buffer's
        // pointers, in uniforms by a range or in registers by main), which no field records. A
        // kernel that reads a buffer therefore has effects and reaches memory past its slots,
        // whatever the recipe's flags say: one made before compute.py set WRITES_MEMORY for it
        // would otherwise record no dispatch at all.
        let addresses = !self.buffers.is_empty();
        Interface {
            buffers: (self.buffers.iter())
                .filter(|&&(slot, _)| Some(slot) != self.icb_table)
                .map(|&(slot, bits)| (slot, access(bits)))
                .collect(),
            views: vec![],
            uniform_masks: vec![],
            textures: (self.textures.iter())
                .map(|&(slot, bits)| (slot, access(bits)))
                .collect(),
            usages: (self.textures.iter())
                .map(|&(slot, bits)| (slot, usage(bits)))
                .collect(),
            storage_reads: (self.textures.iter())
                .filter(|&&(_, bits)| bits & (READ | WRITE) == READ | WRITE)
                .map(|&(slot, _)| slot)
                .collect(),
            open_cl_mode: false,
            formatless: (self.textures.iter())
                .filter(|&&(_, bits)| written(bits))
                .map(|&(slot, _)| slot)
                .collect(),
            numbered: vec![],
            constexprs: vec![],
            reads_unbound: addresses,
            handle_float_images: false,
            planes: false,
            writes_unbound: addresses,
            unbound_storage: false,
            reaches_unbound: addresses,
            has_effects: self.flags & WRITES_MEMORY != 0 || addresses,
            push_len,
            block_len: 0,
            block_address: 0,
            fields,
            stage_in_region,
            private_arena: None,
            imageblock: self.imageblock,
            constants: vec![],
            words: None,
            threadgroups: self.threadgroups.clone(),
            max_total_threads: self.max_threads,
            metal_max_total_threads: self.max_threads,
            memory: Memory {
                own: OwnMemory::Static(self.shared.next_multiple_of(16)),
                vote: 0,
            },
            multiples: vec![],
            required_subgroup_size: None,
            stage_flags: vk::PipelineShaderStageCreateFlags::empty(),
        }
    }
}

enum Entry {
    Plain(Create),
    /// A kernel with linked functions (`isim_create_compute_linked`).
    Linked(CreateLinked),
}

pub(super) struct Native {
    intersection: Option<Intersection>,
    instancing: Option<bool>,
    recipe: Box<[u8]>,
    text: Box<[u8]>,
    create: Entry,
    /// Where the callees of a kernel with linked functions run: the first
    /// pipeline's code, which every later variant calls, kept with the state.
    base: AtomicU64,
    functions: OnceLock<Box<[u64]>>,
    keep: OnceLock<(Arc<Core>, vk::Pipeline)>,
    /// Whether the kernel may store an imageblock slice ([`stores_imageblock_slices`]); `true`
    /// until [`state`] reads the kernel's module.
    slice_stores: bool,
    /// The private ICD's `isim_create_compute_tile`, for a plain kernel with an imageblock where
    /// the ICD has it: what lays the imageblock of a kernel that stores slices of it out in a
    /// tile of the imageblock's own size ([`slice_tile`]).
    tile: Option<CreateTile>,
}

/// The AIR name of every imageblock slice store (`write_imageblock_slice_to_texture_2d[_array]`).
const SLICE_STORE: &[u8] = b"air.write_imageblock_slice_to_texture";

/// Whether a kernel defined by the module `bitcode`, with `linked` functions, may store an
/// imageblock slice: its module names the store. Every module the translator decodes keeps its
/// names in one `STRTAB` blob of plain bytes, so a module that declares the store holds its name.
/// A module with no bytes, or a kernel that calls linked functions (whose modules are not read
/// here), may.
fn stores_imageblock_slices(bitcode: &[u8], linked: usize) -> bool {
    bitcode.is_empty()
        || linked != 0
        || bitcode
            .windows(SLICE_STORE.len())
            .any(|name| name == SLICE_STORE)
}

/// The tile a dispatch that sets the imageblock size `imageblock` lays the imageblock of a kernel
/// out in, where it is not the 32 by 32 one: the imageblock's own size, for a kernel that may
/// store slices of it (`slice_stores`), since a block-slice store writes its whole tile. Every
/// other kernel's imageblock stays in the 32 by 32 tile, whose plain writes address their own
/// texels at any imageblock size; so does a kernel's that reaches none (0 by 0).
fn slice_tile(slice_stores: bool, imageblock: [u32; 2]) -> Option<[u32; 2]> {
    (slice_stores && imageblock != [0, 0] && imageblock != [NATIVE_IMAGEBLOCK_SIDE; 2])
        .then_some(imageblock)
}

impl Native {
    /// Whether the kernel may store an imageblock slice ([`stores_imageblock_slices`]).
    pub(super) fn stores_imageblock_slices(&self) -> bool {
        self.slice_stores
    }

    /// Whether the private ICD lays this kernel's imageblock out in tiles other than 32 by 32
    /// (`isim_create_compute_tile`).
    pub(super) fn lays_out_tiles(&self) -> bool {
        self.tile.is_some()
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        if let Some((core, pipeline)) = self.keep.take() {
            // Freed like a variant: once every command buffer that used the state retired.
            core.counters.rise(Gauge::Pipelines);
            core.reaper.give(Job::Free(Free::Pipeline(pipeline)));
        }
    }
}

const CALL: &str = "native AGX compute pipeline";

fn refused() -> Error {
    Error::Vulkan {
        call: CALL,
        result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
    }
}

/// [`refused`], before the ICD sees the kernel: the program's log says why, as the ICD's does for
/// its own refusals. A compile that runs on ([`crate::agx_compiler::deferred`]) is no refusal:
/// its caller comes back for the reply.
fn refused_because(why: &str) -> Error {
    if !crate::agx_compiler::deferred() {
        eprintln!("metal2vulkan: native AGX compute pipeline refused: {why}");
    }
    refused()
}

/// The compiler gave no reply this runtime takes for `request` (as [`compile`] takes it): where it
/// refused the request saying why ([`crate::agx_compiler::refusal`]), [`Error::CompilerRefused`]
/// with that reason, which the program's log names too; else [`refused_because`].
fn no_reply(request: &[u8]) -> Error {
    let Some(reason) = crate::agx_compiler::refusal(&framed(request)) else {
        return refused_because(
            "the native compiler gave no reply this runtime takes (it refused the request, or its reply does not parse)",
        );
    };
    if !crate::agx_compiler::deferred() {
        eprintln!("{}", refusal_line(&reason));
    }
    Error::CompilerRefused {
        call: CALL,
        reason: Box::from(&*reason),
    }
}

/// The program's log line for a refusal that said why. It starts as [`refused_because`]'s line for
/// a refusal that says nothing: row scripts count refused pipelines by "native AGX ... pipeline
/// refused: the native compiler gave no reply" (a pipeline with linked functions logs no AOT miss).
fn refusal_line(reason: &str) -> String {
    format!(
        "metal2vulkan: native AGX compute pipeline refused: the native compiler gave no reply this \
         runtime takes (it refused the request: {reason})"
    )
}

/// A symbol of the single, explicitly selected private ICD, already resident.
fn symbol(name: &CStr) -> Option<*mut libc::c_void> {
    if std::env::var_os("VK_LOADER_LAYERS_DISABLE")? != "~all~"
        || std::env::var_os("VK_DRIVER_FILES")?
            .as_bytes()
            .contains(&b':')
    {
        return None;
    }
    let path = CString::new(std::env::var_os("ISIM_AGX_ICD")?.as_bytes()).ok()?;
    // SAFETY: NOLOAD never loads a second ICD. The Vulkan instance keeps this
    // library live for as long as any device handle it receives.
    unsafe {
        let handle = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if handle.is_null() {
            return None;
        }
        let symbol = libc::dlsym(handle, name.as_ptr());
        libc::dlclose(handle);
        (!symbol.is_null()).then_some(symbol)
    }
}

/// The layout of set 1 the private ICD mirrors into Metal heaps (`struct isim_metal_heap_layout`,
/// hk_isim_heaps.h).
#[repr(C)]
struct HeapLayout {
    size: u32,
    sampled: u32,
    storage: u32,
    uniform_texels: u32,
    storage_texels: u32,
    samplers: u32,
    compare_samplers: u32,
    textures: u32,
    sampler_count: u32,
}

/// Attach the Metal heaps to the argument array set `set` (the private ICD's
/// `isim_metal_heaps`, hk_isim_heaps.h): Apple's bindless shaders name a texture, texture
/// buffer or sampler by its `gpuResourceID`, an index into those heaps, which mirror set 1's
/// texture, texel-buffer and sampler arrays element by element over the indices a resource ID
/// reaches; a sampler entry is the comparison array's element where that one compares, the
/// plain array's otherwise. Kernels that read bound textures through the heaps name them by the
/// same index. Called once, right after set 1 is made and before any texture is written to it.
/// Does nothing without the private ICD; a failure leaves the heaps out, and every draw or
/// dispatch that reads them is refused by the driver.
pub(crate) fn metal_heaps(device: &ash::Device, set: vk::DescriptorSet) {
    use crate::arrays::{
        FIRST_SAMPLER_BINDING, SAMPLED_BINDING, STORAGE_BINDING, STORAGE_TEXELS_BINDING,
        UNIFORM_TEXELS_BINDING,
    };
    use crate::floor::{SAMPLERS, TEXTURES};
    let Some(attach) = symbol(c"isim_metal_heaps") else {
        return;
    };
    type Attach = unsafe extern "C" fn(vk::Device, vk::DescriptorSet, *const HeapLayout, *mut u64) -> vk::Result;
    let layout = HeapLayout {
        size: std::mem::size_of::<HeapLayout>() as u32,
        sampled: SAMPLED_BINDING,
        storage: STORAGE_BINDING,
        uniform_texels: UNIFORM_TEXELS_BINDING,
        storage_texels: STORAGE_TEXELS_BINDING,
        samplers: FIRST_SAMPLER_BINDING,
        compare_samplers: FIRST_SAMPLER_BINDING + 1,
        textures: TEXTURES,
        sampler_count: SAMPLERS,
    };
    let mut va = [0u64; 4];
    // SAFETY: the private overlay's entry point, with a live device, its set 1 and a layout
    // that outlives the call.
    let result = unsafe {
        std::mem::transmute::<*mut libc::c_void, Attach>(attach)(device.handle(), set, &layout, va.as_mut_ptr())
    };
    if result != vk::Result::SUCCESS {
        eprintln!("mtlvk: isim_metal_heaps failed {result:?}: bindless resources refuse");
    }
}

/// Give what this thread allocates on `device` from now on GPU addresses of a range of its own,
/// `range` (the private ICD's `isim_address_range`, hk_isim_heaps.h), 0 being the range every
/// other thread shares. The runtime's threads allocate while the consumer's do, so in one range the
/// address of either's next allocation depends on which came first, and with it the code and the
/// commands that name it. The first call of a device sets the ranges aside. Does nothing without
/// the private ICD.
pub(crate) fn address_range(device: &ash::Device, range: u32) {
    let Some(select) = symbol(c"isim_address_range") else {
        return;
    };
    type Select = unsafe extern "C" fn(vk::Device, u32) -> vk::Result;
    // SAFETY: the private overlay's entry point, with a live device.
    let result =
        unsafe { std::mem::transmute::<*mut libc::c_void, Select>(select)(device.handle(), range) };
    if result != vk::Result::SUCCESS {
        eprintln!("mtlvk: isim_address_range({range}) failed {result:?}: addresses vary by timing");
    }
}

/// The recipe forms the driver takes (`isim_recipe_accept`), read once; `None` for a driver
/// without the symbol. Framed after a kernel request as after a render request
/// (`render::agx::dynamic`), so the worker answers only in a form the driver decodes.
fn accepted() -> Option<&'static [u8]> {
    static ACCEPT: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    ACCEPT
        .get_or_init(|| {
            let accept = symbol(c"isim_recipe_accept")?;
            // SAFETY: the private ICD's entry point, of this exact signature; it returns a
            // static NUL-terminated string.
            unsafe {
                let f: unsafe extern "C" fn() -> *const libc::c_char = std::mem::transmute(accept);
                let p = f();
                (!p.is_null()).then(|| CStr::from_ptr(p).to_bytes().to_vec())
            }
            .and_then(crate::agx_compiler::usable)
        })
        .as_deref()
}

/// The driver's accept text as `accepted` reads it (the same single read): the space-separated
/// forms and capabilities the private ICD states, for a caller outside the runtime that answers
/// from them; `None` for a driver without `isim_recipe_accept`.
pub fn accept_text() -> Option<&'static [u8]> {
    accepted()
}

/// A kernel's recipe and code, and the buffer slot that stands for the indirect command buffer
/// table (an optional third part, `ICBT` and the slot).
type Reply = (Box<[u8]>, Box<[u8]>, Option<u32>);

/// `request` as the cache and the compiler see it: the driver's accept record framed after it,
/// when the driver states one.
fn framed(request: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    match accepted() {
        Some(accept) => {
            let mut data = Vec::with_capacity(request.len() + 4 + accept.len());
            data.extend_from_slice(request);
            data.extend_from_slice(&(accept.len() as u32).to_le_bytes());
            data.extend_from_slice(accept);
            std::borrow::Cow::Owned(data)
        }
        None => std::borrow::Cow::Borrowed(request),
    }
}

/// The operator's private ahead-of-time cache directory, if one is named.
fn cache_dir() -> Option<std::ffi::OsString> {
    std::env::var_os("ISIM_AGX_CACHE")
}

/// The reply to `request`, with the driver's accept record framed after it: from the private
/// ahead-of-time cache when it holds one, else from the compiler. Either is bound to the digest
/// of what was sent.
fn compile(request: &[u8]) -> Option<Reply> {
    if request.is_empty() {
        return None;
    }
    let framed = framed(request);
    let request = &framed[..];
    let cache = cache_dir();
    if let Some(reply) = cache.as_deref().and_then(|dir| cached(dir, request)) {
        return Some(reply);
    }
    // Inside [`crate::agx_compiler::deferring`] a miss compiles on a thread of its own and this is
    // `None` for now ([`crate::agx_compiler::deferred`]); the caller comes back for the reply. A
    // compile of the same request already under way ([`compute_ahead`]) is joined.
    let ask = |request: &[u8]| crate::agx_compiler::ask(request, MAX_REPLY);
    let check = |request: &[u8], reply: &[u8]| parse(request, reply).is_some();
    let log: fn(&[u8], bool, std::time::Duration) = if cache.is_some() { miss } else { |_, _, _| {} };
    match crate::agx_compiler::answer(request, ask, check, log) {
        crate::agx_compiler::Answer::Reply(reply) => return parse(request, &reply?),
        crate::agx_compiler::Answer::Deferred => return None,
        crate::agx_compiler::Answer::Wait => {}
    }
    if cache.is_none() {
        return compile_live(request);
    }
    let start = std::time::Instant::now();
    let reply = compile_live(request);
    miss(request, reply.is_some(), start.elapsed());
    reply
}

/// Starts the live compile of a kernel's `request` (as [`crate::Device::native_compute_pipeline_state`]
/// takes it) before any pipeline asks for it: mtlvk does so at LIB_NEW for each kernel whose
/// request it can already write. A compute pipeline of the same request then joins that
/// compile, or takes its reply, and never asks a second time. Nothing starts on a device that is
/// not native, for a request the ahead-of-time cache answers, or for one already compiling or
/// answered. Returns at once, with whether a compile started.
pub fn compute_ahead(request: &[u8]) -> bool {
    if request.is_empty() || !crate::render::native_agx() {
        return false;
    }
    let framed = framed(request);
    let request = &framed[..];
    if cache_dir().is_some_and(|dir| cached(&dir, request).is_some()) {
        return false;
    }
    let ask = |request: &[u8]| crate::agx_compiler::ask(request, MAX_REPLY);
    let check = |request: &[u8], reply: &[u8]| parse(request, reply).is_some();
    crate::agx_compiler::ahead(request, ask, check, ahead)
}

/// A compile ahead ([`compute_ahead`]) is over. A pipeline that asks for it says so itself,
/// as a miss the compile ahead answered (`crate::agx_compiler`).
fn ahead(request: &[u8], answered: bool, took: std::time::Duration) {
    eprintln!(
        "mtlvk: native ahead {}: live compiler {} in {:.0} ms",
        Sha256::digest(request)[..6]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        if answered { "answered" } else { "refused" },
        took.as_secs_f64() * 1e3
    );
}

/// A miss puts a compiler round trip on the app's critical path: say so, with its cost, so a
/// kit's AOT cache can be checked for full coverage (as render::agx::dynamic does).
fn miss(request: &[u8], answered: bool, took: std::time::Duration) {
    eprintln!(
        "mtlvk: native AOT miss {}: live compiler {} in {:.0} ms",
        Sha256::digest(request)[..6]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        if answered { "answered" } else { "refused" },
        took.as_secs_f64() * 1e3
    );
}

/// A reply from the ahead-of-time cache: `<dir>/<hex sha256(request)>`. A missing, unreadable
/// or mismatched entry falls back to the compiler.
fn cached(dir: &std::ffi::OsStr, request: &[u8]) -> Option<Reply> {
    let dir = std::path::Path::new(dir);
    if !dir.is_absolute() {
        return None;
    }
    let name: String = Sha256::digest(request)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let mut result = Vec::new();
    std::fs::File::open(dir.join(name))
        .ok()?
        .take(MAX_REPLY as u64 + 1)
        .read_to_end(&mut result)
        .ok()?;
    if result.len() > MAX_REPLY {
        return None;
    }
    parse(request, &result)
}

/// The compiler's reply to the framed `request`: a live compiler's socket
/// (`ISIM_AGX_SOCKET`) when one listens, else `ISIM_AGX_COMPILER`
/// (`agx_compiler::ask`).
fn compile_live(request: &[u8]) -> Option<Reply> {
    let result = crate::agx_compiler::ask(request, MAX_REPLY)?;
    parse(request, &result)
}

/// A reply's parts, if it answers `request`: `AGX1`, the request's digest, then the
/// length-prefixed recipe, code and optional table slot.
fn parse(request: &[u8], result: &[u8]) -> Option<Reply> {
    let digest = Sha256::digest(request);
    let mut input = result.strip_prefix(b"AGX1")?.strip_prefix(&digest[..])?;
    // Length-prefixed parts: recipe, text, and optionally the indirect command buffer table's slot.
    let mut parts: Vec<Box<[u8]>> = Vec::new();
    while !input.is_empty() && parts.len() < 3 {
        let (head, rest) = input.split_at_checked(4)?;
        let n = u32::from_le_bytes(head.try_into().ok()?) as usize;
        let (data, rest) = rest.split_at_checked(n)?;
        if n == 0 {
            return None;
        }
        parts.push(data.into());
        input = rest;
    }
    if !input.is_empty() || parts.len() < 2 {
        return None;
    }
    let table = match parts.get(2).map(|p| &p[..]) {
        None => None,
        Some([b'I', b'C', b'B', b'T', slot]) if *slot < 31 => Some(u32::from(*slot)),
        Some(_) => return None,
    };
    let mut parts = parts.into_iter();
    Some((parts.next()?, parts.next()?, table))
}

/// A kernel's reply inside another request's (`render::agx::dynamic`'s tile parts), which it names.
pub(crate) struct KernelReply(Reply);

impl KernelReply {
    /// `bytes` as the reply to the framed `request`: a plain kernel's, with no indirect command
    /// buffer table.
    pub(crate) fn of(request: &[u8], bytes: &[u8]) -> Option<KernelReply> {
        parse(request, bytes).filter(|reply| reply.2.is_none()).map(KernelReply)
    }
}

impl Native {
    fn load(request: &[u8]) -> Result<(Self, Plan), Error> {
        Self::of(compile(request).ok_or_else(|| no_reply(request))?)
    }

    fn of((recipe, text, table): Reply) -> Result<(Self, Plan), Error> {
        let threads = symbol(c"isim_cmd_dispatch_threads").ok_or_else(|| {
            refused_because("no isim_cmd_dispatch_threads: the private ICD is not the only one loaded")
        })?;
        let mut plan = Plan::of(&recipe)
            .ok_or_else(|| refused_because("the compiler's recipe is not one this runtime takes"))?;
        if let Some(slot) = table {
            // The table slot is one read-only buffer of the recipe, nothing an app binds.
            if !plan.buffers.iter().any(|&(s, access)| s == slot && access & !BOUNDS == READ) {
                return Err(refused_because("the recipe's indirect command table slot is not a read-only buffer"));
            }
            plan.icb_table = Some(slot);
        }
        let name = if plan.functions != 0 {
            c"isim_create_compute_linked"
        } else {
            c"isim_create_compute"
        };
        let create = symbol(name)
            .ok_or_else(|| refused_because("the private ICD has no isim_create_compute or isim_create_compute_linked"))?;
        // An ICD before the entry lays every imageblock out 32 by 32.
        let tile = (plan.imageblock.is_some() && plan.functions == 0)
            .then(|| symbol(c"isim_create_compute_tile"))
            .flatten();
        // SAFETY: the private ICD's entry points, of these exact signatures.
        unsafe {
            THREADS.get_or_init(|| std::mem::transmute::<*mut libc::c_void, Threads>(threads));
            let create = if plan.functions != 0 {
                Entry::Linked(std::mem::transmute::<*mut libc::c_void, CreateLinked>(create))
            } else {
                Entry::Plain(std::mem::transmute::<*mut libc::c_void, Create>(create))
            };
            Ok((
                Self {
                    intersection: plan.intersection,
                    instancing: plan.instancing,
                    recipe,
                    text,
                    create,
                    base: AtomicU64::new(0),
                    functions: OnceLock::new(),
                    keep: OnceLock::new(),
                    slice_stores: true,
                    // SAFETY: the private ICD's entry point, of this exact signature.
                    tile: tile.map(|f| std::mem::transmute::<*mut libc::c_void, CreateTile>(f)),
                },
                plan,
            ))
        }
    }

    /// Keeps the first pipeline of a kernel with linked functions: its code is where they run.
    fn keep(&self, core: &Arc<Core>, pipeline: vk::Pipeline) {
        let kept = self.keep.set((Arc::clone(core), pipeline));
        debug_assert!(kept.is_ok(), "one first pipeline");
    }

    /// The `VkPipeline` of threadgroup `size` with the dynamic threadgroup
    /// `lengths`, in the order of the interface's threadgroup arguments, and the imageblock size
    /// `imageblock` (0 by 0 where the kernel reaches none).
    pub(super) fn make(
        &self,
        core: &Core,
        size: [u32; 3],
        lengths: &[u32],
        imageblock: [u32; 2],
    ) -> Result<vk::Pipeline, Error> {
        let mut out = vk::Pipeline::null();
        if let Some(tile) = slice_tile(self.slice_stores, imageblock) {
            // The encoder refuses this dispatch where the ICD has no entry
            // (`Kernel::lays_out_imageblock_tiles`).
            let create = self.tile.ok_or(Error::Vulkan {
                call: "native AGX kernel that stores imageblock slices, with an imageblock other than 32 by 32",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            })?;
            // SAFETY: as for `isim_create_compute` below; `tile` lives through the call. The ICD
            // refuses by name a tile its GPU's compute launch does not lay out.
            unsafe {
                create(
                    core.device.handle(),
                    self.recipe.as_ptr(),
                    self.recipe.len(),
                    self.text.as_ptr(),
                    self.text.len(),
                    size.as_ptr(),
                    lengths.as_ptr(),
                    lengths.len() as u32,
                    tile.as_ptr(),
                    &mut out,
                )
            }
            .result()
            .map_err(Error::vulkan(
                "isim_create_compute_tile: a native AGX kernel that stores imageblock slices, with an imageblock its GPU lays out no tile of",
            ))?;
            return Ok(out);
        }
        let create = match self.create {
            Entry::Plain(create) => {
                // SAFETY: the ICD checks the recipe, the code's digest, the sizes and
                // the lengths before upload. All input storage lives through the call.
                unsafe {
                    create(
                        core.device.handle(),
                        self.recipe.as_ptr(),
                        self.recipe.len(),
                        self.text.as_ptr(),
                        self.text.len(),
                        size.as_ptr(),
                        lengths.as_ptr(),
                        lengths.len() as u32,
                        &mut out,
                    )
                }
            }
            Entry::Linked(create) => {
                // The first make (the state's probe) runs alone, before any variant.
                let mut base = self.base.load(Ordering::Acquire);
                let first = base == 0;
                let mut functions = vec![0u64; self.function_count()];
                // SAFETY: as above; `base` and `functions` live through the call, and
                // a variant's base is the kept first pipeline's.
                let result = unsafe {
                    create(
                        core.device.handle(),
                        self.recipe.as_ptr(),
                        self.recipe.len(),
                        self.text.as_ptr(),
                        self.text.len(),
                        size.as_ptr(),
                        lengths.as_ptr(),
                        lengths.len() as u32,
                        &mut base,
                        functions.as_mut_ptr(),
                        functions.len() as u32,
                        &mut out,
                    )
                };
                if result == vk::Result::SUCCESS && first {
                    self.base.store(base, Ordering::Release);
                    let _ = self.functions.set(functions.into());
                }
                result
            }
        };
        create.result().map_err(Error::vulkan("isim_create_compute"))?;
        Ok(out)
    }

    pub(super) fn bytes(&self) -> u64 {
        self.text.len() as u64
    }

    fn function_count(&self) -> usize {
        Plan::of(&self.recipe).map_or(0, |plan| plan.functions)
    }
}

impl ComputePipelineState {
    /// The native intersection table's Metal argument and the mask of table
    /// buffers accessed by the compiled traversal programs.
    pub fn native_intersection_table(&self) -> Option<(u32, u32)> {
        match &self.inner.compiled.whole.code {
            Code::Native(native) => native.intersection.map(|i| (i.slot, i.buffers)),
            _ => None,
        }
    }

    /// Whether the rays of a native kernel trace instance structures. `None` for a kernel that
    /// traces none, and for a translated one, whose queries take either kind.
    pub(crate) fn instancing(&self) -> Option<bool> {
        match &self.inner.compiled.whole.code {
            Code::Native(native) => native.instancing,
            _ => None,
        }
    }

    /// What the structure traced with its intersection table must be, if it has one.
    pub(crate) fn intersection_shape(&self) -> Option<Intersects> {
        let Code::Native(native) = &self.inner.compiled.whole.code else {
            return None;
        };
        Some(match native.intersection?.launch {
            Launch::Triangles => Intersects::Triangles,
            Launch::Boxes => Intersects::Boxes(native.functions.get()?.len()),
            Launch::InstanceBoxes => Intersects::InstanceBoxes,
        })
    }

    /// The device address of each linked function of a native kernel, in the
    /// order its request named them: the 64-bit entry a visible function
    /// table holds to call it. `None` for any other state.
    pub fn native_function_addresses(&self) -> Option<&[u64]> {
        match &self.inner.compiled.whole.code {
            Code::Native(native) => native.functions.get().map(|f| &f[..]),
            _ => None,
        }
    }
}

/// Records Metal's `dispatchThreads` of exactly `threads`, partial threadgroups
/// included, with the native kernel bound.
pub(crate) fn dispatch_threads(command: vk::CommandBuffer, threads: [u32; 3]) {
    let threads_fn = THREADS
        .get()
        .expect("a native kernel resolved the exact-grid dispatch");
    // SAFETY: the command buffer is recording outside a render pass with a
    // native kernel's pipeline bound (`Kernel::is_native`).
    unsafe { threads_fn(command, threads[0], threads[1], threads[2]) }
}

/// What the native kernel `f` of `d` reads and writes through anything but its bound slots, from
/// its AIR as a translation of it states (`Device::kernel_unbound_accesses`): the same AIR Apple's
/// compiler takes. None where the AIR does not decide it (no bitcode, or its decode,
/// specialization or memory plan refused), which leaves the metadata's answer.
fn unbound_accesses(
    core: &Core,
    f: &FunctionDescriptor,
    d: &ComputePipelineDescriptor,
) -> Option<UnboundAccesses> {
    if f.function.bitcode().is_empty() {
        return None;
    }
    let inputs = d.lowering_inputs();
    (core.translator)
        .kernel_unbound_accesses(f, &inputs, &Budget::standard(), &StageEntries::new())
        .ok()
}

/// `interface`, whose answers from Apple's metadata hold that a kernel binding a buffer may read,
/// write and reach anything through an address it loads ([`Plan::interface`]), narrowed to what
/// its AIR proves (`unbound`): each holds where both say it may. A serial encoder orders a kernel
/// proven to reach only its bound slots by those slots, as it orders a translation's, rather than
/// barriering it against every other command.
fn narrow_unbound(mut interface: Interface, unbound: Option<UnboundAccesses>) -> Interface {
    if let Some(u) = unbound {
        interface.reads_unbound &= u.reads;
        interface.writes_unbound &= u.writes;
        interface.reaches_unbound &= u.handles;
    }
    interface
}

pub(super) fn state(
    core: &Arc<Core>,
    d: &ComputePipelineDescriptor,
    request: Option<&[u8]>,
    ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<ComputePipelineState, Error> {
    let StageSource::Function(f) = &d.kernel else {
        return Err(refused_because("the kernel is not a library function"));
    };
    // The request carries a stage input descriptor to the compiler (mtlvk's CPS_NEW), whose
    // recipe asks for the stage-in region (`STAGE_IN`).
    if d.support_indirect_command_buffers || d.support_adding_binary_functions {
        return Err(refused_because(
            "the descriptor supports indirect command buffers or adding binary functions",
        ));
    }
    let request = request.ok_or_else(|| refused_because("no compiler request"))?;
    let (mut native, plan) = Native::load(request)?;
    native.slice_stores = stores_imageblock_slices(f.function.bitcode(), plan.functions);
    // What a kernel that binds a buffer reaches past its slots, from its AIR (none binds nothing).
    let unbound = (!plan.buffers.is_empty())
        .then(|| unbound_accesses(core, f, d))
        .flatten();
    let required = d.required_threads_per_threadgroup.unwrap_or([0; 3]);
    let mut compiled = finish(core, (native, plan), unbound, f.function.info().name, required)?;
    let numbered = number(core, &compiled.whole.interface, ids)?;
    if let Some(key) = compiled.main_key(d) {
        compiled.whole.make_ahead(core, key, VariantStart::Finish)?;
        compiled.main = Some(key);
    }
    eprintln!("mtlvk: direct AGX kernel {}", f.function.info().name);
    Ok(made(compiled, numbered))
}

/// The kernel of a tile function that waits for its whole tile (`render::agx`), of `reply`: it
/// keeps the metadata's answers of what it reaches, and has no sampler the runtime numbers.
pub(crate) fn tile_kernel(
    core: &Arc<Core>,
    KernelReply(reply): KernelReply,
    name: &str,
) -> Result<ComputePipelineState, Error> {
    let (mut native, plan) = Native::of(reply)?;
    if plan.functions != 0 || plan.imageblock.is_some() || plan.flags & STAGE_IN != 0 {
        return Err(refused_because("a tile function's kernel is a plain one"));
    }
    native.slice_stores = false;
    let compiled = finish(core, (native, plan), None, name, [0; 3])?;
    let numbered = number(core, &compiled.whole.interface, |_| Ok(vec![]))?;
    eprintln!("mtlvk: direct AGX kernel {name} (tile)");
    Ok(made(compiled, numbered))
}

/// The content of a native kernel `name` whose module reaches past its slots what `unbound` says.
fn finish(
    core: &Arc<Core>,
    (native, plan): (Native, Plan),
    unbound: Option<UnboundAccesses>,
    name: &str,
    required_threads_per_threadgroup: [u32; 3],
) -> Result<Compiled, Error> {
    // Check the recipe and code now, not at the first dispatch.
    let probe = native.make(core, [1, 1, 1], &vec![0; plan.threadgroups.len()], [0, 0])?;
    if plan.functions != 0 {
        native.keep(core, probe);
    } else {
        // SAFETY: made above; no command buffer references it.
        unsafe { core.device.destroy_pipeline(probe, None) };
    }
    let answers = Answers {
        thread_execution_width: 32,
        static_threadgroup_memory_length: plan.shared.next_multiple_of(16),
        required_threads_per_threadgroup,
        allocated_size: native.bytes(),
        ..Answers::default()
    };
    let name = CString::new(name.as_bytes())
        .map_err(|_| refused_because("the kernel's name holds a NUL byte"))?;
    let kernel = Kernel {
        code: Code::Native(native),
        entry: name,
        interface: narrow_unbound(plan.interface(), unbound),
        variants: Variants::default(),
    };
    Ok(Compiled::new(
        Arc::clone(core),
        kernel,
        Form::Sized {
            partial: Partial::Absent,
        },
        None,
        (vec![], answers),
    ))
}

fn made(compiled: Compiled, numbered: Numbered) -> ComputePipelineState {
    ComputePipelineState {
        inner: Arc::new(PipelineInner {
            compiled: Arc::new(compiled),
            tag: AtomicU64::new(0),
            numbered,
            // A native kernel must never request a translated variant.
            source: None,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_module_that_names_the_slice_store_may_store_slices() {
        let module = b"BC\xc0\xdeair.read_texture_2d.v4f32air.write_imageblock_slice_to_texture_2d.i16.v4f16";
        assert!(stores_imageblock_slices(module, 0));
        assert!(!stores_imageblock_slices(&module[..44], 0));
        assert!(stores_imageblock_slices(&module[..44], 1));
        assert!(stores_imageblock_slices(b"", 0));
    }

    #[test]
    fn a_slice_store_takes_the_tile_of_its_imageblock() {
        assert_eq!(slice_tile(true, [16, 32]), Some([16, 32]));
        assert_eq!(slice_tile(true, [32, 16]), Some([32, 16]));
        assert_eq!(slice_tile(true, [8, 8]), Some([8, 8]));
        assert_eq!(slice_tile(true, [32, 32]), None);
        assert_eq!(slice_tile(true, [0, 0]), None);
        assert_eq!(slice_tile(false, [16, 32]), None);
        assert_eq!(slice_tile(false, [16, 16]), None);
    }

    fn recipe() -> Vec<u8> {
        let mut blob = vec![0u8; HEADER];
        blob[..4].copy_from_slice(b"ISC1");
        blob[60..64].copy_from_slice(&20u32.to_le_bytes());
        blob[74..76].copy_from_slice(&512u16.to_le_bytes());
        blob[84] = WRITES_MEMORY;
        // Two buffers, one bounded; a read and a read-write texture; one
        // sampler; two dynamic threadgroup arguments at the end.
        blob[85..94].copy_from_slice(&[2, 2, 1, 0, 0, 0, 0, 0, 2]);
        blob.extend_from_slice(&[0, READ | BOUNDS, 3, READ | WRITE, 1, READ, 4, READ | WRITE, 5]);
        blob.extend_from_slice(&[0, 2]);
        blob
    }

    #[test]
    fn a_compiler_refusal_that_says_why_is_the_error() {
        let request = b"a request the compiler refuses".as_slice();
        assert!(matches!(
            no_reply(request),
            Error::Vulkan {
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
                ..
            }
        ));
        let why = b"ValueError: driver lacks the literal address range (CL)".as_slice();
        crate::agx_compiler::keep_reason(&framed(request), Some(why));
        let error = no_reply(request);
        assert_eq!(
            error.to_string(),
            "native AGX compute pipeline failed: the compiler refused it: \
             ValueError: driver lacks the literal address range (CL)"
        );
        assert!(error.basis().is_none());
        // The log line still says what row scripts count a refusal by.
        let line = refusal_line("ValueError: driver lacks the literal address range (CL)");
        assert!(line.starts_with(
            "metal2vulkan: native AGX compute pipeline refused: the native compiler gave no reply"
        ));
        assert!(line.ends_with("(it refused the request: ValueError: driver lacks the literal address range (CL))"));
        // An answer since: the reason goes with the refusal.
        crate::agx_compiler::keep_reason(&framed(request), None);
        assert!(matches!(no_reply(request), Error::Vulkan { .. }));
    }

    #[test]
    fn aot_cache_reply_bound_to_request() {
        fn part(out: &mut Vec<u8>, data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        let (request, other) = (b"request".as_slice(), b"another".as_slice());
        let mut reply = b"AGX1".to_vec();
        reply.extend_from_slice(&Sha256::digest(request));
        part(&mut reply, b"ISC1");
        part(&mut reply, b"code");
        let got = parse(request, &reply).unwrap();
        assert_eq!(
            (&got.0[..], &got.1[..], got.2),
            (&b"ISC1"[..], &b"code"[..], None)
        );
        // An entry stored under another request's name answers nothing.
        assert!(parse(other, &reply).is_none());
        assert!(cached(std::ffi::OsStr::new("relative"), request).is_none());
    }

    #[test]
    fn plan_order() {
        let plan = Plan::of(&recipe()).unwrap();
        assert_eq!(plan.buffers, vec![(0, READ | BOUNDS), (3, READ | WRITE)]);
        assert_eq!(plan.textures, vec![(1, READ), (4, READ | WRITE)]);
        assert_eq!(plan.samplers, vec![5]);
        assert_eq!(plan.threadgroups, vec![0, 2]);
        assert_eq!((plan.max_threads, plan.shared), (512, 20));
        assert!(Plan::of(&recipe()[..HEADER - 1]).is_none());
    }

    #[test]
    fn plan_takes_the_imageblock_sample() {
        let mut blob = recipe();
        blob[84] |= IMAGEBLOCK;
        assert!(Plan::of(&blob).is_none());
        for (bytes, ok) in [(0u8, false), (1, true), (16, true), (32, true), (33, false)] {
            let mut with = blob.clone();
            with.push(bytes);
            let plan = Plan::of(&with);
            assert_eq!(
                plan.map(|p| p.imageblock),
                ok.then_some(Some(u32::from(bytes)))
            );
        }
        let mut extra = blob.clone();
        extra.extend_from_slice(&[8, 0]);
        assert!(Plan::of(&extra).is_none());
        assert_eq!(Plan::of(&recipe()).unwrap().imageblock, None);
    }

    #[test]
    fn plan_walks_to_linked_functions() {
        // One buffer, one pointer, a literal range, one threadgroup argument,
        // then an ISF1 trailer of three functions.
        let mut blob = vec![0u8; HEADER];
        blob[..4].copy_from_slice(b"ISC1");
        blob[84] = FLAG_LINKED;
        blob[85..94].copy_from_slice(&[1, 0, 0, 0, 0, 1, 1, 0, 1]);
        blob.extend_from_slice(&[2, READ]);
        blob.extend_from_slice(&[43, 16, 0, 0]);
        blob.extend_from_slice(&[6, 0, 4, 0, 2, 0, 0, 0, 0, 0, 1, 2, 3, 4]);
        blob.push(7);
        let plain = blob.clone();
        blob.extend_from_slice(b"ISF1");
        blob.extend_from_slice(&[1, 0, 3, 0]);
        let plan = Plan::of(&blob).unwrap();
        assert_eq!((plan.functions, plan.threadgroups.clone()), (3, vec![7]));
        assert!(Plan::of(&plain).is_none(), "flagged without a trailer");
        let mut unflagged = blob.clone();
        unflagged[84] = 0;
        assert!(Plan::of(&unflagged).is_none(), "a trailer without the flag");
    }

    /// A tensor kernel: a literal address range carries its bytes (count in the offset field), and
    /// a tensor slot pushes its address and its bounds like any bounded buffer.
    #[test]
    fn plan_walks_past_literal_address_bytes() {
        let mut blob = vec![0u8; HEADER];
        blob[..4].copy_from_slice(b"ISC1");
        blob[84] = WRITES_MEMORY;
        // Two buffers, two pointers, a literal address range of 12 bytes, one threadgroup argument.
        blob[85..94].copy_from_slice(&[2, 0, 0, 0, 0, 2, 1, 0, 1]);
        blob.extend_from_slice(&[0, READ | WRITE, 2, READ | BOUNDS | TENSOR]);
        blob.extend_from_slice(&[64, 0, 0, 0, 2, 8, 0, 0]);
        blob.extend_from_slice(&[RANGE_LITERAL_ADDRESS, 0, 24, 0, 4, 0, 12, 0, 0, 0]);
        blob.extend_from_slice(&[0x40, 0x20, 0x20, 0x10, 0x10, 8, 8, 6, 6, 4, 2, 2]);
        blob.push(3);
        let plan = Plan::of(&blob).unwrap();
        assert_eq!(plan.threadgroups, vec![3]);
        assert_eq!(plan.buffers, vec![(0, READ | WRITE), (2, READ | BOUNDS | TENSOR)]);
        let layout = plan.interface();
        assert!(matches!(layout.fields[1].value, FieldValue::BufferAddress { slot: 2, mask: 3 }));
        assert!(matches!(layout.fields[2].value, FieldValue::BufferBounds(2)));
        assert_eq!(layout.push_len, 24);
        assert_eq!(layout.buffers, vec![(0, Access::ReadWrite), (2, Access::Read)]);
        // One literal byte short, or one too many.
        assert!(Plan::of(&blob[..blob.len() - 2]).is_none());
        let mut long = blob.clone();
        long.push(0);
        assert!(Plan::of(&long).is_none());
    }

    #[test]
    fn intersection_plan_checks_the_launch_record() {
        let build = |chip: &[u8; 4], bytes: u8, count: u8, class: u8| {
            let mut blob = vec![0; HEADER];
            blob[..4].copy_from_slice(b"ISC1");
            blob[4..8].copy_from_slice(chip);
            blob[82] = bytes;
            blob[84] = FLAG_LINKED | FLAG_RAY_TRACING;
            blob.extend_from_slice(b"ISF1");
            blob.extend_from_slice(&[1, 0, count, 0, 1]);
            blob.resize(blob.len() + 4 * usize::from(count), 0);
            blob.extend_from_slice(b"IFT3");
            blob.extend_from_slice(&[64, 0, 0, 0, 32, 0, 2, 0, 4, 0, class, 0, 0, 30, 0, 0, 0, 0]);
            blob
        };
        for chip in [b"g15g", b"g15s", b"g16g", b"g17p", b"g17g", b"g17s"] {
            let ria3 = matches!(chip, b"g17g" | b"g17s");
            for bytes in [0, 40, 72, 88, 92, 244] {
                for count in 1..=5 {
                    for class in 0..=2 {
                        let blob = build(chip, bytes, count, class);
                        let launch = match (ria3, bytes, count, class) {
                            (true, 40, 1 | 2, 0) | (false, 72, 1 | 2, 0) => Some(Launch::Boxes),
                            (true, 72, 1, 1) | (false, 92, 1, 1) => Some(Launch::Triangles),
                            (true, 72, 1..=4, 0) | (false, 92, 1..=4, 0) => Some(Launch::InstanceBoxes),
                            _ => None,
                        };
                        let want = launch.map(|launch| Intersection { slot: 1, buffers: 1 | 1 << 30, launch });
                        assert_eq!(Plan::of(&blob).and_then(|p| p.intersection), want,
                                   "{ria3} {bytes} {count} {class}");
                    }
                }
            }
        }
        let good = build(b"g17s", 40, 1, 0);
        // A repeated or out of range buffer, a reserved byte, an older record and every truncation.
        let end = good.len();
        for (at, value) in [(end - 5, 31), (end - 5, 0), (end - 7, 1), (end - 19, b'2')] {
            let mut bad = good.clone();
            bad[at] = value;
            assert!(Plan::of(&bad).is_none(), "{at}");
        }
        for n in HEADER..end {
            assert!(Plan::of(&good[..n]).is_none(), "{n}");
        }
        let mut long = good;
        long.push(0);
        assert!(Plan::of(&long).is_none());
    }

    /// The sizes the worker admits on each chip, each with its one answer. 72 bytes mean the
    /// opposite on RIA1 and RIA3.
    #[test]
    fn a_ray_kernels_driver_bytes_say_whether_it_traces_instances() {
        let traces = |chip: &[u8; 4], bytes: u16, flags: u8| {
            let mut blob = vec![0; HEADER];
            blob[..4].copy_from_slice(b"ISC1");
            blob[4..8].copy_from_slice(chip);
            blob[82..84].copy_from_slice(&bytes.to_le_bytes());
            blob[84] = flags;
            Plan::of(&blob).map(|plan| plan.instancing)
        };
        for bytes in [0, 40, 72, 88, 92, 244, 276, 304, 40 + 256] {
            let ria3 = match bytes {
                40 | 244 => Some(Some(false)),
                72 => Some(Some(true)),
                _ => None,
            };
            let ria1 = match bytes {
                72 | 276 => Some(Some(false)),
                92 => Some(Some(true)),
                _ => None,
            };
            for chip in [b"g17g", b"g17s"] {
                assert_eq!(traces(chip, bytes, FLAG_RAY_TRACING), ria3, "{bytes}");
            }
            for chip in [b"g15g", b"g15s", b"g16g", b"g17p"] {
                assert_eq!(traces(chip, bytes, FLAG_RAY_TRACING), ria1, "{bytes}");
            }
            // A chip whose sizes nobody has read, and a kernel that traces nothing.
            assert_eq!(traces(b"g18x", bytes, FLAG_RAY_TRACING), None, "{bytes}");
            assert_eq!(traces(b"g17s", bytes, 0), Some(None), "{bytes}");
        }
    }

    #[test]
    fn push_words() {
        let mut plan = Plan::of(&recipe()).unwrap();
        assert_eq!(plan.icb_table, None);
        let mut table = Plan::of(&recipe()).unwrap();
        table.buffers.push((30, READ));
        table.icb_table = Some(30);
        let with = table.interface();
        assert!(matches!(with.fields[2].value, FieldValue::BufferAddress { slot: ICB_TABLE_SLOT, mask: 0 }));
        assert!(with.buffers.iter().all(|&(slot, _)| slot != 30 && slot != ICB_TABLE_SLOT));
        // Its head preloaded into uniforms: the bounds are the table's too, not the free slot's.
        table.buffers.last_mut().unwrap().1 |= BOUNDS;
        let with = table.interface();
        assert!(matches!(with.fields[2].value, FieldValue::BufferAddress { slot: ICB_TABLE_SLOT, mask: 0 }));
        assert!(matches!(with.fields[3].value, FieldValue::BufferBounds(0)));
        assert!(matches!(with.fields[4].value, FieldValue::BufferBounds(ICB_TABLE_SLOT)));
        assert!(with.buffers.iter().all(|&(slot, _)| slot != 30 && slot != ICB_TABLE_SLOT));
        plan.icb_table = None;
        let layout = plan.interface();
        assert_eq!(layout.push_len, 48);
        assert!(layout.has_effects);
        assert!(matches!(layout.fields[0].value, FieldValue::BufferAddress { slot: 0, mask: 3 }));
        assert!(matches!(layout.fields[1].value, FieldValue::BufferAddress { slot: 3, mask: 0 }));
        assert!(matches!(layout.fields[2].value, FieldValue::BufferBounds(0)));
        assert!(matches!(layout.fields[3].value, FieldValue::NativeTexture(1)));
        assert!(matches!(layout.fields[5].value, FieldValue::SamplerId(5)));
        assert!(matches!(layout.fields[5].place, Place::Push(40)));
        assert_eq!(layout.formatless, vec![4]);
        assert_eq!(layout.storage_reads, vec![4]);
        assert_eq!(layout.threadgroups, vec![0, 2]);
    }

    /// modern_residency_*: `a.dst[i] = a.src[i] * 3u + 1u` through `constant Args &a
    /// [[buffer(0)]]`. Apple's metadata has no pointer table: buffer 0's bytes, the two pointers,
    /// are a bounded uniform range, and nothing marks the store through `a.dst`. An old recipe
    /// says the kernel writes nothing; its dispatch must still be recorded and ordered as one
    /// that reads and writes through addresses.
    #[test]
    fn pointers_from_buffer_bytes() {
        let mut blob = vec![0u8; HEADER];
        blob[..4].copy_from_slice(b"ISC1");
        blob[74..76].copy_from_slice(&1024u16.to_le_bytes());
        blob[85] = 1;
        blob.extend_from_slice(&[0, READ | BOUNDS]);
        let layout = Plan::of(&blob).unwrap().interface();
        assert!(layout.has_effects);
        assert!(layout.reads_unbound && layout.writes_unbound && layout.reaches_unbound);
        assert!(!layout.unbound_storage);
        assert_eq!(layout.buffers.len(), 1);
        assert!(matches!(layout.buffers[0], (0, Access::Read)));
        assert!(matches!(layout.fields[1].value, FieldValue::BufferBounds(0)));
    }

    /// Only a kernel that reads no buffer is known to have no effect past its images.
    #[test]
    fn no_buffer_no_address() {
        let mut blob = vec![0u8; HEADER];
        blob[..4].copy_from_slice(b"ISC1");
        blob[74..76].copy_from_slice(&1024u16.to_le_bytes());
        blob[86] = 1;
        blob.extend_from_slice(&[2, READ]);
        let layout = Plan::of(&blob).unwrap().interface();
        assert!(!layout.has_effects);
        assert!(!layout.reads_unbound && !layout.writes_unbound && !layout.reaches_unbound);
    }

    /// A buffer kernel's metadata cannot rule out an address it loads; its AIR can. With no AIR
    /// answer it reads, writes and reaches past its slots. With one, each fact holds where the AIR
    /// says it may: none for disjoint buffers, all of them for a store through a loaded address.
    /// Its effects stay.
    #[test]
    fn the_air_narrows_what_a_buffer_kernel_reaches() {
        let mut blob = vec![0u8; HEADER];
        blob[..4].copy_from_slice(b"ISC1");
        blob[74..76].copy_from_slice(&1024u16.to_le_bytes());
        blob[85] = 1;
        blob.extend_from_slice(&[0, READ | BOUNDS]);
        let plan = Plan::of(&blob).unwrap();
        let kept = narrow_unbound(plan.interface(), None);
        assert!(kept.reads_unbound && kept.writes_unbound && kept.reaches_unbound);
        let slots = narrow_unbound(plan.interface(), Some(UnboundAccesses::default()));
        assert!(!slots.reads_unbound && !slots.writes_unbound && !slots.reaches_unbound);
        assert!(slots.has_effects && !slots.unbound_storage);
        let reads = UnboundAccesses {
            reads: true,
            handles: true,
            ..UnboundAccesses::default()
        };
        let read = narrow_unbound(plan.interface(), Some(reads));
        assert!(read.reads_unbound && !read.writes_unbound && read.reaches_unbound);
        let all = UnboundAccesses {
            reads: true,
            writes: true,
            storage_textures: true,
            handles: true,
        };
        let through = narrow_unbound(plan.interface(), Some(all));
        assert!(through.reads_unbound && through.writes_unbound && through.reaches_unbound);
        assert!(!through.unbound_storage);
    }

    /// A `[[stage_in]]` kernel's region follows the resource words: 32 bytes the ICD reads as
    /// origin and size.
    #[test]
    fn stage_in_region_follows_the_resource_words() {
        let mut blob = recipe();
        blob[84] |= STAGE_IN;
        let layout = Plan::of(&blob).unwrap().interface();
        assert!(layout.stage_in_region);
        assert_eq!(layout.push_len, 48 + 32);
        assert!(matches!(layout.fields[6].value, FieldValue::StageInRegion));
        assert!(matches!(layout.fields[6].place, Place::Push(48)));
        assert_eq!(layout.fields.len(), 7);
        assert!(!Plan::of(&recipe()).unwrap().interface().stage_in_region);
    }

    /// A layout of dynamic stride's buffer pushes its bind stride after the region, one word
    /// each in buffer order.
    #[test]
    fn attribute_strides_follow_the_region() {
        let mut blob = recipe();
        blob[84] |= STAGE_IN;
        blob[HEADER + 1] |= STRIDE;
        blob[HEADER + 3] |= STRIDE;
        let layout = Plan::of(&blob).unwrap().interface();
        assert_eq!(layout.push_len, 48 + 32 + 16);
        assert!(matches!(layout.fields[6].value, FieldValue::StageInRegion));
        assert!(matches!(
            layout.fields[7].value,
            FieldValue::StageInStride(0)
        ));
        assert!(matches!(layout.fields[7].place, Place::Push(80)));
        assert!(matches!(
            layout.fields[8].value,
            FieldValue::StageInStride(3)
        ));
        assert!(matches!(layout.fields[8].place, Place::Push(88)));
        assert_eq!(
            layout.buffers,
            vec![(0, Access::Read), (3, Access::ReadWrite)]
        );
    }

    /// A texture's: written through the texture heap, with atomics or its PBE. Its write
    /// bit is set too, which is all the runtime reads.
    const HEAP_WRITE: u8 = 4;

    #[test]
    fn heap_written_textures_are_storage() {
        let mut blob = recipe();
        blob[HEADER + 5] = WRITE | HEAP_WRITE;
        let plan = Plan::of(&blob).unwrap();
        assert_eq!(plan.textures, vec![(1, WRITE | HEAP_WRITE), (4, READ | WRITE)]);
        let layout = plan.interface();
        assert_eq!(layout.textures, vec![(1, Access::Write), (4, Access::ReadWrite)]);
        assert_eq!(layout.formatless, vec![1, 4]);
        assert_eq!(layout.storage_reads, vec![4]);
        assert!(matches!(layout.fields[3].value, FieldValue::NativeTexture(1)));
    }
}
