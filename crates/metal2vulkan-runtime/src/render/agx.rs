// Private direct-AGX adapter. The driver independently checks both programs.
// Only the audited iOS 27.3 libraries and their exact pipeline layouts.
mod compiled;
mod dynamic;
mod mesh;
pub(super) use dynamic::refusal;
use mesh::no;
pub(super) use mesh::{check as check_mesh, load as load_mesh, object_functions, Unmade};
mod resources;
use super::*;
use metal2vulkan::metal::PixelFormat;
use metal2vulkan::pipeline::{ColorAttachmentDescriptor, FunctionDescriptor};
use std::ffi::CStr;
use std::os::unix::ffi::OsStrExt;

/// The private native ICD, where it is the single, explicitly selected driver: only it may
/// receive device handles.
pub(crate) fn private_icd() -> Option<CString> {
    let icd = CString::new(std::env::var_os("ISIM_AGX_ICD")?.as_bytes()).ok()?;
    if std::env::var_os("VK_LOADER_LAYERS_DISABLE")? != "~all~"
        || std::env::var_os("VK_DRIVER_FILES")?
            .as_bytes()
            .contains(&b':')
    {
        return None;
    }
    Some(icd)
}

type Import = unsafe extern "C" fn(
    vk::Device,
    *const u8,
    usize,
    *const u8,
    usize,
    *mut vk::ShaderEXT,
) -> vk::Result;
type CompiledImport = unsafe extern "C" fn(
    vk::Device,
    *const u8,
    usize,
    *const u8,
    usize,
    *mut vk::ShaderEXT,
    u32,
) -> vk::Result;
type Create = unsafe extern "C" fn(
    vk::Device,
    *const vk::GraphicsPipelineCreateInfo<'_>,
    *const vk::ShaderEXT,
    *mut vk::Pipeline,
) -> vk::Result;
type Release = unsafe extern "C" fn(vk::Device, *const vk::ShaderEXT);
/// `isim_shader_functions`: the device address of each linked function of an
/// imported fragment shader, in the order its request named them.
type Functions = unsafe extern "C" fn(vk::ShaderEXT, u32, *mut u64) -> vk::Result;
/// `isim_mesh_grid_ok`: whether a mesh grid runs as the one launch Apple's program reads; the
/// empty grid asks about an indirect draw's. `isim_object_grid_ok`: the same of the object grid of
/// a draw with an object function.
type GridOk = unsafe extern "C" fn(vk::Device, u32, u32, u32) -> bool;
/// `isim_object_draw_ok`: `isim_object_grid_ok` of a draw with this task stage, whose payloads
/// must have room too.
type ObjectDrawOk = unsafe extern "C" fn(vk::Device, vk::ShaderEXT, u32, u32, u32) -> bool;

/// The driver's check of the grids a mesh content draws (hk_isim_mesh.h).
#[derive(Clone, Copy)]
enum GridCheck {
    /// Of the grid alone, and whether it answers for an indirect draw's.
    Grid(GridOk, bool),
    /// Of the grid and the object function.
    Object(ObjectDrawOk),
}

impl GridCheck {
    /// Whether `groups` is drawn exactly, the empty grid for an indirect draw's. `stage` is the
    /// content's first stage, the task stage where it has an object function.
    fn ok(self, device: vk::Device, stage: vk::ShaderEXT, groups: [u32; 3]) -> bool {
        let [x, y, z] = groups;
        // SAFETY: pure checks of the device's chip, a stage the content holds and the three counts.
        match self {
            Self::Grid(ok, indirect) => {
                (indirect || groups != [0; 3]) && unsafe { ok(device, x, y, z) }
            }
            Self::Object(ok) => unsafe { ok(device, stage, x, y, z) },
        }
    }
}

pub(super) struct Native {
    /// The vertex or mesh stage and the fragment stage; an object pipeline's task (object), mesh
    /// and fragment stages (`isim_create_graphics_pipeline` reads the third only after a task).
    stages: [vk::ShaderEXT; 3],
    create: Create,
    release: Release,
    /// The device address of each fragment linked function (the fragment
    /// function descriptor's `linked.functions`, in order): the 64-bit entry a
    /// fragment visible function table holds to call it. Empty for a pipeline
    /// whose fragment function links none.
    functions: Box<[u64]>,
    /// A mesh content's grid check; `None` for a vertex function's.
    grid: Option<GridCheck>,
    /// A post-tessellation vertex function's tessellation state and patch draw; `None` for any
    /// other content.
    patches: Option<Patches>,
    /// A tile function's tile dispatch; `None` for any other content.
    tile: Option<Tile>,
    /// The threadgroup memory arguments of a mesh content's object function: the index of each and
    /// the bytes the content holds for it (`mesh::object_memory`).
    object_memory: Box<[(u32, u32)]>,
}

/// `struct isim_tile_dispatch` (mesa src/aurora/vulkan/hk_isim_tile.h), field for field.
#[repr(C)]
struct IsimTileDispatch {
    version: u32,
    width: u32,
    height: u32,
}
const ISIM_TILE_DISPATCH_VERSION: u32 = 1;
/// `struct isim_tile_dispatch_local` (hk_isim_tile.h), field for field: the encoder's threadgroup
/// arguments follow the grid.
#[repr(C)]
struct IsimTileDispatchLocal {
    base: IsimTileDispatch,
    arguments: TileArguments,
}
const ISIM_TILE_DISPATCH_LOCAL_VERSION: u32 = 2;
/// `struct isim_tile_dispatch_area` (hk_isim_tile.h), field for field: the size of the pass's area
/// follows the grid.
#[repr(C)]
struct IsimTileDispatchArea {
    base: IsimTileDispatch,
    area: [u32; 2],
}
const ISIM_TILE_DISPATCH_AREA_VERSION: u32 = 3;
/// A tile function's threadgroup memory arguments, by Metal index: length and offset. A length of
/// 0 is an argument never set.
pub(crate) type TileArguments = [[u32; 2]; 31];
/// The lengths of the threadgroup memory arguments set for object functions, by Metal index: 0 for
/// one never set.
pub(crate) type ObjectMemory = [u32; 31];
/// `isim_cmd_dispatch_tile` (hk_isim_tile.h): records one tile dispatch with the bound native
/// tile pipeline inside the rendering; a refusal records nothing.
type DispatchTile = unsafe extern "C" fn(vk::CommandBuffer, *const IsimTileDispatch) -> vk::Result;
/// `isim_tile_dispatch_refusal` (hk_isim_tile.h): why the driver refuses a dispatch in the
/// rendering as it stands, a text that lives as long as the driver, or null.
type TileRefusal =
    unsafe extern "C" fn(vk::CommandBuffer, *const IsimTileDispatch) -> *const libc::c_char;

/// A native tile function's dispatch (`dispatchThreadsPerTile:`) through the private ICD: the
/// worker imports the tile function as the fragment stage behind a vertex program of its own
/// that covers the viewport, and the driver draws that pair over every tile of the pass.
#[derive(Clone, Copy)]
pub(crate) struct Tile {
    dispatch: DispatchTile,
    /// `None` for a driver that gives the reason of a refusal in its log alone.
    refusal: Option<TileRefusal>,
    /// Whether the driver takes the pass's area with a dispatch (its form TDA). Any other draws
    /// over the tiles of the largest attachment.
    area: bool,
}

impl Tile {
    /// Whether a dispatch ends with the pass's area where an attachment is larger.
    pub(crate) fn takes_area(&self) -> bool {
        self.area
    }

    /// Records one dispatch of `threads` (`threadsPerTile`, width and height) over the tiles of a
    /// pass of `area` through the ICD, with the threadgroup memory `arguments` where the encoder
    /// set any and the driver takes no area: one that does has no tile function that reads them.
    ///
    /// # Safety
    ///
    /// The command buffer is recording inside the rendering, with this content's pipeline bound
    /// and every state a native draw of it reads recorded, the tile stage's bindings in the
    /// fragment stage's place.
    pub(crate) unsafe fn record(
        &self,
        command: vk::CommandBuffer,
        [width, height]: [u32; 2],
        area: [u32; 2],
        arguments: Option<&TileArguments>,
    ) -> vk::Result {
        let base = |version| IsimTileDispatch {
            version,
            width,
            height,
        };
        if self.area {
            let dispatch = IsimTileDispatchArea {
                base: base(ISIM_TILE_DISPATCH_AREA_VERSION),
                area,
            };
            // SAFETY: the ICD's entry point of this exact signature; the struct lives through the
            // call, and the version tells the ICD that the area follows.
            return unsafe { (self.dispatch)(command, (&raw const dispatch).cast()) };
        }
        match arguments {
            None => {
                let dispatch = base(ISIM_TILE_DISPATCH_VERSION);
                // SAFETY: the ICD's entry point of this exact signature; the struct lives through
                // the call.
                unsafe { (self.dispatch)(command, &dispatch) }
            }
            Some(&arguments) => {
                let dispatch = IsimTileDispatchLocal {
                    base: base(ISIM_TILE_DISPATCH_LOCAL_VERSION),
                    arguments,
                };
                // SAFETY: as above; the version tells the ICD that the arguments follow, and one
                // that does not know it refuses the dispatch having read only the version.
                unsafe { (self.dispatch)(command, (&raw const dispatch).cast()) }
            }
        }
    }

    /// Why the driver returned `result` for the dispatch [`record`](Self::record) has just been
    /// given with the same `threads` and `area`: its entry point with the reason it gives. `None`
    /// for any other failure than a refusal, and from a driver that gives none.
    ///
    /// # Safety
    ///
    /// As for `record`, with nothing recorded since.
    pub(crate) unsafe fn why(
        &self,
        command: vk::CommandBuffer,
        [width, height]: [u32; 2],
        area: [u32; 2],
        result: vk::Result,
    ) -> Option<&'static str> {
        let refusal = (self.refusal)
            .filter(|_| self.area && result == vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let dispatch = IsimTileDispatchArea {
            base: IsimTileDispatch {
                version: ISIM_TILE_DISPATCH_AREA_VERSION,
                width,
                height,
            },
            area,
        };
        // SAFETY: the ICD's entry point of this exact signature, which records nothing; the struct
        // lives through the call, and the text is NUL-terminated.
        let reason = unsafe {
            let reason = refusal(command, (&raw const dispatch).cast());
            (!reason.is_null()).then(|| CStr::from_ptr(reason))?
        };
        Some(dispatch_refused(&reason.to_string_lossy()))
    }
}

/// `isim_cmd_dispatch_tile` with the driver's `reason`, as an [`Error::Vulkan`] names a call. Each
/// text is made once and kept: a driver has a handful of reasons.
fn dispatch_refused(reason: &str) -> &'static str {
    static SAID: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let text = format!("isim_cmd_dispatch_tile ({reason})");
    let mut said = SAID.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(known) = said.iter().find(|&&known| known == text) {
        return known;
    }
    said.push(Box::leak(text.into_boxed_str()));
    said[said.len() - 1]
}

/// [`crate::Device::native_tile_memory`]: the driver's `isim_tile_memory` (hk_isim_tile.h).
pub(super) fn tile_memory(core: &Core) -> Option<u32> {
    type Memory = unsafe extern "C" fn(vk::Device) -> u32;
    let icd = private_icd()?;
    // SAFETY: as in `load`: NOLOAD finds the ICD the Vulkan instance holds, whose symbol has this
    // signature and only reads the device.
    unsafe {
        let handle = libc::dlopen(icd.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if handle.is_null() {
            return None;
        }
        let symbol = libc::dlsym(handle, c"isim_tile_memory".as_ptr());
        libc::dlclose(handle);
        (!symbol.is_null())
            .then(|| std::mem::transmute::<*mut libc::c_void, Memory>(symbol)(core.device.handle()))
    }
}

/// Whether a compile request (`dynamic::compile`'s: its text's `u32` length, then the text) is a
/// tile function's (`tests/metal/native/tile.py`'s header line).
fn tile_request(request: Option<&[u8]>) -> bool {
    request.and_then(|r| r.get(4..9)) == Some(&b"tile "[..])
}

/// `struct isim_patch_draw` (mesa src/aurora/vulkan/hk_isim_tess.h), field for field.
#[repr(C)]
struct IsimPatchDraw {
    version: u32,
    partition: u32,
    step: u32,
    format: u32,
    max_factor: u32,
    winding: u32,
    control_point_index_type: u32,
    control_points: u32,
    scale: f32,
    instance_stride: u32,
    factor_buffer: vk::Buffer,
    factor_offset: vk::DeviceSize,
    patch_start: u32,
    patch_count: u32,
    instance_count: u32,
    base_instance: u32,
}
const ISIM_PATCH_DRAW_VERSION: u32 = 1;
/// `isim_cmd_draw_patches` (hk_isim_tess.h): records one patch draw with the bound native
/// pipeline on the hardware tessellator; a refusal records nothing.
type DrawPatches = unsafe extern "C" fn(vk::CommandBuffer, *const IsimPatchDraw) -> vk::Result;

/// A native post-tessellation content's tessellation state (Metal's enum values, which are the
/// hardware's) and the private ICD's patch draw.
#[derive(Clone, Copy)]
pub(crate) struct Patches {
    draw: DrawPatches,
    partition: u32,
    step: u32,
    format: u32,
    max_factor: u32,
    winding: u32,
    index_type: u32,
    scale_enabled: bool,
}

/// One patch draw's own values: the encoder's factor scale, its factor buffer's `VkBuffer`, the
/// offset there and the instance stride, the draw's control points, patches (start, count) and
/// instances (count, base).
pub(crate) struct PatchCall {
    pub(crate) scale: f32,
    pub(crate) factors: (vk::Buffer, u64, u32),
    pub(crate) control_points: u32,
    pub(crate) patches: [u32; 2],
    pub(crate) instances: [u32; 2],
}

impl Patches {
    fn of(t: &metal2vulkan::pipeline::TessellationDescriptor, draw: DrawPatches) -> Patches {
        Patches {
            draw,
            partition: t.partition_mode.as_raw(),
            step: t.factor_step_function.as_raw(),
            format: t.factor_format.as_raw(),
            max_factor: t.max_tessellation_factor,
            winding: t.output_winding_order.as_raw(),
            index_type: t.control_point_index_type.as_raw(),
            scale_enabled: t.factor_scale_enabled,
        }
    }

    /// Records `call` through the ICD: the scale is the encoder's only where the pipeline's
    /// `tessellationFactorScaleEnabled` is YES, else 1.
    ///
    /// # Safety
    ///
    /// The command buffer is recording inside the rendering, with this content's pipeline bound
    /// and every state a native draw of it reads recorded; it keeps the factor buffer until it
    /// retires.
    pub(crate) unsafe fn record(&self, command: vk::CommandBuffer, call: &PatchCall) -> vk::Result {
        let (factor_buffer, factor_offset, instance_stride) = call.factors;
        let draw = IsimPatchDraw {
            version: ISIM_PATCH_DRAW_VERSION,
            partition: self.partition,
            step: self.step,
            format: self.format,
            max_factor: self.max_factor,
            winding: self.winding,
            control_point_index_type: self.index_type,
            control_points: call.control_points,
            scale: if self.scale_enabled { call.scale } else { 1.0 },
            instance_stride,
            factor_buffer,
            factor_offset,
            patch_start: call.patches[0],
            patch_count: call.patches[1],
            instance_count: call.instances[0],
            base_instance: call.instances[1],
        };
        // SAFETY: the ICD's entry point of this exact signature; the struct lives through the call.
        unsafe { (self.draw)(command, &draw) }
    }
}

impl Native {
    pub(super) fn functions(&self) -> &[u64] {
        &self.functions
    }
    pub(super) fn pipeline(
        &self,
        device: vk::Device,
        info: &vk::GraphicsPipelineCreateInfo<'_>,
    ) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
        let mut out = vk::Pipeline::null();
        // SAFETY: the device owns the stages and their code for the content's lifetime.
        unsafe { (self.create)(device, info, self.stages.as_ptr(), &mut out) }
            .result()
            .map(|_| vec![out])
            .map_err(|e| (vec![], e))
    }
    /// Whether this mesh content draws `groups` exactly, the empty grid for an indirect draw's;
    /// `None` for a vertex function's content.
    pub(super) fn grid_ok(&self, device: vk::Device, groups: [u32; 3]) -> Option<bool> {
        (self.grid).map(|check| check.ok(device, self.stages[0], groups))
    }
    /// Whether the content holds threadgroup memory of `lengths` for its object function's
    /// arguments; true for a content without any.
    pub(super) fn holds_object_memory(&self, lengths: &ObjectMemory) -> bool {
        (self.object_memory.iter()).all(|&(index, held)| lengths[index as usize] <= held)
    }
    /// A post-tessellation content's tessellation state and patch draw.
    pub(super) fn patches(&self) -> Option<Patches> {
        self.patches
    }
    /// A tile function content's tile dispatch.
    pub(super) fn tile(&self) -> Option<Tile> {
        self.tile
    }
    pub(super) fn release(&self, device: vk::Device) {
        // SAFETY: only called from RenderCompiled::drop. Each created pipeline holds its own references.
        unsafe { (self.release)(device, self.stages.as_ptr()) }
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Pair {
    Compiled(usize),
    Dynamic,
    Clear,
    Vfx,
    Plane8,
    Plane16,
}

fn matches(d: &RenderPipelineDescriptor, pair: Pair) -> bool {
    use metal2vulkan::metal::VertexFormat::*;
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    const VS: &[u8; 32] = &[
        240, 133, 171, 200, 228, 10, 5, 255, 12, 10, 245, 112, 194, 166, 33, 39, 210, 52, 105, 71,
        244, 76, 22, 174, 207, 206, 169, 247, 114, 147, 108, 123,
    ];
    const FS: &[u8; 32] = &[
        245, 169, 88, 64, 182, 157, 36, 182, 74, 36, 111, 109, 254, 137, 186, 103, 48, 85, 188, 0,
        92, 128, 63, 227, 132, 63, 213, 206, 145, 166, 178, 125,
    ];
    const LIB: &[u8; 32] = &[
        0x8d, 0xce, 0x26, 0xac, 0xae, 0x31, 0xe6, 0xdc, 0x05, 0x9a, 0x8a, 0x0c, 0x1f, 0xe3, 0x6e,
        0x98, 0xd4, 0xa9, 0xb9, 0x06, 0xbe, 0x71, 0xdc, 0xb8, 0xc3, 0x3e, 0xd2, 0x0a, 0x87, 0x8f,
        0x71, 0x00,
    ];
    let (StageSource::Function(v), Some(StageSource::Function(f))) = (&d.vertex, &d.fragment)
    else {
        return false;
    };
    const PLANE: &[u8; 32] = &[
        90, 108, 249, 217, 162, 125, 202, 86, 184, 139, 111, 40, 38, 252, 117, 105, 203, 5, 117,
        138, 95, 140, 29, 40, 36, 174, 171, 91, 231, 34, 50, 211,
    ];
    const F8: &[u8; 32] = &[
        27, 120, 105, 47, 129, 217, 12, 51, 165, 179, 136, 110, 14, 111, 54, 203, 9, 75, 106, 167,
        118, 218, 238, 12, 123, 154, 52, 102, 160, 117, 41, 82,
    ];
    const F16: &[u8; 32] = &[
        65, 17, 92, 99, 211, 50, 193, 157, 180, 40, 120, 54, 75, 30, 165, 122, 218, 199, 217, 17,
        226, 134, 239, 214, 200, 30, 47, 9, 24, 45, 108, 86,
    ];
    let (vh, fh, vn, fname) = match pair {
        Pair::Compiled(_) | Pair::Dynamic => return false,
        Pair::Vfx => (VS, FS, "Vfx", "Xc"),
        Pair::Clear => (LIB, LIB, "read_surf_vert", "attachment_clear_frag_lpf"),
        Pair::Plane8 => (PLANE, F8, "plane__vertex", "fca16feba4"),
        Pair::Plane16 => (PLANE, F16, "plane__vertex", "fca15dheba4"),
    };
    if v.function.library_content_hash() != vh
        || f.function.library_content_hash() != fh
        || v.function.info().name != vn
        || f.function.info().name != fname
        || !matches!(
            d.input_primitive_topology,
            PrimitiveTopologyClass::Triangle | PrimitiveTopologyClass::Unspecified
        )
    {
        return false;
    }
    let plain =
        |f: &FunctionDescriptor| StageSource::Function(FunctionDescriptor::new(f.function.clone()));
    let mut expected = RenderPipelineDescriptor::new(plain(v));
    expected.fragment = Some(plain(f));
    expected.input_primitive_topology = d.input_primitive_topology;
    if pair == Pair::Vfx {
        let mut vd = VertexDescriptor::new();
        vd.layouts
            .insert(1, VertexBufferLayoutDescriptor::new(Some(48)));
        for (i, (format, offset)) in [(Float4, 0), (Float2, 16), (Float2, 24), (Half4, 32)]
            .into_iter()
            .enumerate()
        {
            vd.attributes
                .insert(i as u32, VertexAttributeDescriptor::new(format, offset, 1));
        }
        expected.vertex_descriptor = Some(vd);
    }
    if matches!(pair, Pair::Plane8 | Pair::Plane16) {
        expected.stencil_format = Some(PixelFormat::Stencil8);
        let mut aux = ColorAttachmentDescriptor::new(PixelFormat::RG16Float);
        aux.write_mask = metal2vulkan::metal::ColorWriteMask::try_from(0u32).unwrap();
        expected.color_attachments[1] = Some(aux);
    }
    expected.color_attachments[0] = Some(ColorAttachmentDescriptor::new(match pair {
        Pair::Clear | Pair::Compiled(_) | Pair::Dynamic => PixelFormat::RGBA8Unorm,
        Pair::Plane16 => PixelFormat::RGBA16Float,
        Pair::Vfx | Pair::Plane8 => PixelFormat::BGRA8Unorm,
    }));
    d == &expected
}

/// A pair's stage code: what the cache or the live compiler answered, else a
/// fixed row's prebuilt `<prefix>-<suffix>.{vertex,fragment}.agx` files of at
/// most `limit` bytes. Only the fixed rows read those files, so an answered
/// pair needs no prefix and no files, and the files never override an answer.
fn stage_code(
    answered: Option<(&[u8], &[u8])>,
    prefix: Option<std::ffi::OsString>,
    suffix: &str,
    limit: u64,
) -> Option<(Vec<u8>, Vec<u8>)> {
    if let Some((vs, fs)) = answered {
        return Some((vs.to_vec(), fs.to_vec()));
    }
    let mut prefix = prefix?;
    prefix.push("-");
    prefix.push(suffix);
    let base = std::path::PathBuf::from(prefix);
    let mut code = [vec![], vec![]];
    for (out, ext) in code.iter_mut().zip(["vertex.agx", "fragment.agx"]) {
        let path = base.with_extension(ext);
        let file = std::fs::metadata(&path).ok()?;
        if !file.is_file() || file.len() > limit {
            return None;
        }
        *out = std::fs::read(&path).ok()?;
    }
    let [vs, fs] = code;
    Some((vs, fs))
}

/// Whether an answered pair rasterizes point lists, from whether Apple's vertex
/// function writes `[[point_size]]` (the flag of the pair's linkage), the
/// descriptor's input primitive topology class and whether it rasterizes. A
/// pair that writes none draws its point lists behind an empty scissor, as
/// Metal draws no point of such a function; one without rasterization discards
/// them itself, and needs neither the scissor nor a size. `None` for a pair
/// Metal makes no pipeline of, one that writes a point size under the line or
/// the triangle class, and for one that writes none under the point class,
/// whose native point size is undefined.
fn native_points(
    point_size: bool,
    class: PrimitiveTopologyClass,
    rasterizes: bool,
) -> Option<bool> {
    use PrimitiveTopologyClass::{Line, Point, Triangle};
    match (point_size, class) {
        (true, Line | Triangle) => None,
        _ if !rasterizes => Some(true),
        (false, Point) => None,
        _ => Some(point_size),
    }
}

pub(super) fn load(
    core: &Arc<Core>,
    d: &RenderPipelineDescriptor,
    digest: Hash256,
    request: Option<&[u8]>,
) -> Result<RenderCompiled, Unmade> {
    let answered = request.and_then(dynamic::compile);
    if (answered.as_ref()).is_some_and(|data| {
        let once = crate::agx_compiler::takes("TM1");
        tile_request(request) && runs_twice(data.tile.is_some(), d.raster_sample_count, once)
    }) {
        return no(
            "a tile function without a threadgroup barrier or threadgroup memory in a pass with \
             several samples a pixel: some of its threads would run twice",
        );
    }
    load_with(core, d, digest, request, answered)
}

/// Whether the driver would run some threads of a tile function twice. It draws one that does not
/// wait for its tile as a triangle larger than the pass, a fragment a thread, and the hardware cuts
/// a triangle this large into pieces: on G15S along two lines through the pass. With one sample a
/// pixel belongs to one piece. With several, a pixel on a line has samples in two pieces and gets a
/// fragment of each. A driver that keeps the lines outside the pass says so (`once`: its form TM1).
/// A function that waits runs as a kernel; its save and restore programs, drawn the same way, leave
/// the same values the second time.
fn runs_twice(waits: bool, samples: u32, once: bool) -> bool {
    !waits && samples > 1 && !once
}

/// The kernel and the restore program of a tile function that waits for its whole tile, `name`, of
/// descriptor `d`.
fn tile_kernel(
    core: &Arc<Core>,
    d: &RenderPipelineDescriptor,
    digest: Hash256,
    request: Option<&[u8]>,
    (parts, name): (dynamic::TileParts, &str),
) -> Result<TileKernel, Unmade> {
    let kernel = crate::pipeline::tile_kernel(core, parts.kernel, name)
        .or_else(|e| no(format!("tile function {name}'s kernel: {e}")))?;
    let restore = match parts.restore {
        None => None,
        Some(pair) => {
            let compiled = load_with(core, d, digest, request, Some(*pair))?;
            let numbered = number_samplers(core, vec![], &[], |_| Ok(vec![]), missing_native)
                .or_else(|e| no(format!("tile function {name}'s restore program: {e}")))?;
            Some(RenderPipelineState {
                inner: Arc::new(RenderInner {
                    compiled: Arc::new(compiled),
                    tag: AtomicU64::new(0),
                    numbered,
                    descriptor: None,
                    request: None,
                    recolored: Mutex::default(),
                    folded: OnceLock::new(),
                }),
            })
        }
    };
    Ok(TileKernel {
        kernel,
        restore,
        layout: parts.layout,
    })
}

fn load_with(
    core: &Arc<Core>,
    d: &RenderPipelineDescriptor,
    digest: Hash256,
    request: Option<&[u8]>,
    answered: Option<dynamic::Pair>,
) -> Result<RenderCompiled, Unmade> {
    let StageSource::Function(v) = &d.vertex else {
        return no("vertex stage without a Metal function");
    };
    let fragment = match &d.fragment {
        Some(StageSource::Function(f)) => f.function.info().name,
        // A vertex-only pipeline writes no colour, whatever its attachments.
        None => "",
        _ => return no("fragment stage without a Metal function"),
    };
    // A fragment function with linked functions (a fragment visible function
    // table's): only the compiler lays them out, and the driver names their addresses.
    let linked = match &d.fragment {
        Some(StageSource::Function(f)) => f.linked.functions.len(),
        _ => 0,
    };
    // A configured cache or compiler targets this device's chip, so it serves
    // every pipeline it can. The fixed rows below are only a fallback.
    let own = |data: &dynamic::Pair| data.fs.is_empty() == d.fragment.is_none();
    let others = answered.as_ref().is_some_and(|data| !own(data));
    let unanswered = || match others {
        true => Unmade::Refused("the compiler's reply holds other stages than the pipeline".into()),
        false => Unmade::NoReply,
    };
    let mut extra = answered.filter(own);
    // A pipeline whose compile was deferred fails for now, and no fixed row
    // stands in for it: its caller comes back for the compiler's reply.
    if extra.is_none() && crate::agx_compiler::deferred() {
        return Err(Unmade::NoReply);
    }
    // A post-tessellation vertex function draws patches on the hardware tessellator
    // (hk_isim_tess.h): only a compiled request imports one, and its draws are patch draws
    // whatever the descriptor's input primitive topology says.
    let post_tessellation = (v.function.properties(&metal2vulkan::Budget::standard()))
        .is_ok_and(|p| p.patch_type() != metal2vulkan::metal::PatchType::None);
    if post_tessellation && extra.is_none() {
        return Err(unanswered());
    }
    // A tile function runs only as the compiler's fragment stage, drawn by tile dispatches
    // (hk_isim_tile.h).
    let tiled = tile_request(request);
    if tiled && extra.is_none() {
        return Err(unanswered());
    }
    let tile_arguments = extra.as_mut().and_then(|data| data.tile_arguments.take());
    let tile_kernel = match extra.as_mut().and_then(|data| data.tile.take()) {
        None => None,
        Some(_) if !tiled => return no("the compiler's reply is a tile function's"),
        Some(parts) => Some(tile_kernel(core, d, digest, request, (parts, fragment))?),
    };
    let tessellation = d.tessellation.unwrap_or_default();
    // The fixed rows draw triangles.
    let rasterizes_points = match &extra {
        None => false,
        Some(data) => {
            let class = d.input_primitive_topology;
            let Some(points) = native_points(data.point_size, class, d.rasterization_enabled)
            else {
                let size = if data.point_size {
                    "written"
                } else {
                    "missing"
                };
                return no(format!("point size {size} under the {class:?} topology class"));
            };
            points
        }
    };
    if linked != 0 && extra.is_none() {
        return Err(unanswered());
    }
    let (pair, suffix) = if extra.is_some() {
        (Pair::Dynamic, "dynamic")
    } else if let Some(id) = compiled::find(d) {
        (Pair::Compiled(id), compiled::ROWS[id].suffix)
    } else {
        let known = match (v.function.info().name, fragment) {
            ("Vfx", "Xc") => Some((Pair::Vfx, "vfx")),
            ("read_surf_vert", "attachment_clear_frag_lpf") => Some((Pair::Clear, "clear")),
            ("plane__vertex", "fca16feba4") => Some((Pair::Plane8, "fca16feba4")),
            ("plane__vertex", "fca15dheba4") => Some((Pair::Plane16, "fca15dheba4")),
            _ => None,
        };
        known.filter(|(pair, _)| matches(d, *pair)).ok_or_else(unanswered)?
    };
    let recipe = if let Pair::Compiled(id) = pair {
        Some(&compiled::ROWS[id])
    } else {
        None
    };
    let Some(icd) = private_icd() else {
        return no("no private driver is selected (ISIM_AGX_ICD, VK_DRIVER_FILES)");
    };
    let (vs, fs) = stage_code(
        extra.as_ref().map(|data| (&data.vs[..], &data.fs[..])),
        std::env::var_os("ISIM_AGX_PREFIX"),
        suffix,
        if recipe.is_some() { 1024 * 1024 } else { 256 },
    )
    .ok_or(Unmade::NoReply)?;
    if recipe.is_none()
        && extra.is_none()
        && !matches!(
            (pair, vs.len(), fs.len()),
            (Pair::Clear, 94, 48)
                | (Pair::Clear, 92, 52)
                | (Pair::Vfx, 254, 94)
                | (Pair::Vfx, 256, 100)
                | (Pair::Plane8, 188, 54)
                | (Pair::Plane8, 186, 60)
                | (Pair::Plane16, 188 | 186, 48)
        )
    {
        return Err(Unmade::NoReply);
    }
    let samples = vk::SampleCountFlags::from_raw(d.raster_sample_count);
    let mut fixed = Fixed {
        samples,
        colors: vec![match pair {
            Pair::Clear | Pair::Compiled(_) | Pair::Dynamic => vk::Format::R8G8B8A8_UNORM,
            Pair::Plane16 => vk::Format::R16G16B16A16_SFLOAT,
            Pair::Vfx | Pair::Plane8 => vk::Format::B8G8R8A8_UNORM,
        }],
        blends: vec![
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        ],
        ..Default::default()
    };
    let mut bindings = vec![];
    // A pair's dense buffers past the vertex bindings are pushed (`resources::bind`).
    let (bound, pushed) = match extra {
        Some(ref data) => data
            .buffers
            .split_at(data.buffers.len().min(resources::VERTEX_BINDINGS)),
        None => (&[][..], &[][..]),
    };
    // Whether the length of an explicit imageblock's sample is known (`Pair::bytes`).
    let mut alone = true;
    if let Some(r) = recipe {
        compiled::setup(r.buffers, d, core.translator.profile(), &mut fixed, &mut bindings)
            .ok_or_else(|| Unmade::Refused("attachment state without a Vulkan form".into()))?;
    } else if let Some(ref data) = extra {
        // Table 2 belongs to a mesh pipeline's object function (mesh::load).
        if data.buffers.iter().any(|&(table, _)| table > 1) {
            return no("a buffer of an object function in a render pipeline");
        }
        compiled::setup(bound, d, core.translator.profile(), &mut fixed, &mut bindings)
            .ok_or_else(|| Unmade::Refused("attachment state without a Vulkan form".into()))?;
        fixed.stores_memory = data.stores_memory;
        fixed.unnamed_stores = data.unnamed_stores;
        // Its vertex function runs, for what it stores, and nothing reaches the attachments.
        fixed.discard = !d.rasterization_enabled;
        if data.imageblock != 0 {
            let slots = crate::pass::block_slots(data.imageblock);
            if !core.feedback_loop
                || fixed.colors.is_empty()
                || fixed.colors.len() + slots.len() > 8
                || fixed.planes != 0
                || d.raster_sample_count != 1
                || data.fs.is_empty()
            {
                return no(format!(
                    "explicit imageblock of {} bytes with {} colours at {} samples",
                    data.imageblock,
                    fixed.colors.len(),
                    d.raster_sample_count
                ));
            }
            alone = fixed.colors == [vk::Format::B8G8R8A8_UNORM];
            fixed.imageblock = data.imageblock;
            for (format, _) in slots {
                fixed.colors.push(format);
                fixed.blends.push(
                    vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::RGBA),
                );
            }
        }
    }
    if pair == Pair::Vfx {
        // Slot 1 supplies packed vertices. Slot 2 is a per-draw float4x4.
        for (binding, index, stride) in [(0, 1, 48), (1, 2, 0)] {
            bindings.push(DrawBinding {
                binding,
                index,
                stride: BindingStride::Static(stride),
            });
            fixed.bindings.push(
                vk::VertexInputBindingDescription::default()
                    .binding(binding)
                    .stride(stride),
            );
            fixed.attributes.push(
                vk::VertexInputAttributeDescription::default()
                    .location(binding)
                    .binding(binding)
                    .format(vk::Format::R32G32B32A32_SFLOAT),
            );
        }
    }
    if matches!(pair, Pair::Plane8 | Pair::Plane16) {
        fixed.stencil = vk::Format::S8_UINT;
        fixed.colors.push(vk::Format::R16G16_SFLOAT);
        fixed
            .blends
            .push(vk::PipelineColorBlendAttachmentState::default());
        for (binding, stride) in [
            (0, BindingStride::Static(0)),
            (1, BindingStride::FragmentConstants),
        ] {
            bindings.push(DrawBinding {
                binding,
                index: 0,
                stride,
            });
            fixed
                .bindings
                .push(vk::VertexInputBindingDescription::default().binding(binding));
        }
    }
    let pass = if core.feedback_loop {
        None
    } else {
        Some(
            (core.render_passes.compat(core, &fixed.form(), true))
                .or_else(|e| no(format!("no render pass of its attachments: {e}")))?,
        )
    };
    let mut draws = Draws {
        buffers: vec![],
        textures: vec![],
        texel_buffers: vec![],
        usages: vec![],
        storage_reads: vec![],
        formatless: vec![],
        own_pixel: vec![],
        fetched: vec![],
        planes_fetched: vec![],
        in_place_colors: vec![],
        in_place_textures: vec![],
        arrays: 0,
        bicubic: vec![],
        levels: vec![],
        // A native vertex function's dynamic-stride buffer binds the bind's stride (`compiled::setup`).
        strides: bindings
            .iter()
            .any(|b| matches!(b.stride, BindingStride::NativePerBind)),
        bindings,
        reads_unbound: false,
        handle_float_images: false,
        planes: false,
        inputs: false,
        writes_unbound: extra.as_ref().is_some_and(|data| data.writes_memory),
        unbound_storage: false,
        reaches_unbound: false,
        writes_memory: false,
        native_writes: extra.as_ref().is_some_and(|data| data.writes_memory),
        geometry_writes: extra.as_ref().is_some_and(|data| data.geometry_writes),
        push_len: 0,
        fields: vec![],
        offsets: None,
        blocks: [None; TABLES],
        first_instance_zero: false,
        patches: false,
        control_point_index_type: TessellationControlPointIndexType::None,
        selects_viewport: extra
            .as_ref()
            .is_some_and(|data| dynamic::selects_viewport(&data.driver)),
        stencil_bit: None,
        split_reads: SplitReads::default(),
    };
    let window = core.translator.profile().push_window();
    if let Some(r) = recipe {
        resources::bind(&mut draws, r.masks, 0, &[], window, VERTEX)
            .ok_or_else(|| Unmade::Refused("buffers past the push range".into()))?;
    } else if let Some(ref data) = extra {
        let written = data.writes_textures;
        resources::bind(&mut draws, data.masks, written, pushed, window, VERTEX)
            .ok_or_else(|| Unmade::Refused("buffers past the push range".into()))?;
    }
    if post_tessellation {
        draws.patches = true;
        draws.control_point_index_type = tessellation.control_point_index_type;
    }
    let mut stages = [vk::ShaderEXT::null(); 2];
    let mut patches = None;
    let mut tile = None;
    // SAFETY: a private overlay built against the matching driver patch. NOLOAD
    // prevents loading a second ICD. The Vulkan instance keeps this library live.
    let (create, release, functions) = unsafe {
        let handle = libc::dlopen(icd.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if handle.is_null() {
            return no("the private driver is not the loaded one");
        }
        let symbol = if extra.is_some() {
            c"isim_import_dynamic"
        } else if recipe.is_some() {
            c"isim_import_compiled"
        } else {
            c"isim_import_render"
        };
        let import = libc::dlsym(handle, symbol.as_ptr());
        let create = libc::dlsym(handle, c"isim_create_graphics_pipeline".as_ptr());
        let release = libc::dlsym(handle, c"isim_destroy_render".as_ptr());
        let functions = if linked != 0 {
            libc::dlsym(handle, c"isim_shader_functions".as_ptr())
        } else {
            std::ptr::null_mut()
        };
        let draw_patches = libc::dlsym(handle, c"isim_cmd_draw_patches".as_ptr());
        let dispatch_tile = libc::dlsym(handle, c"isim_cmd_dispatch_tile".as_ptr());
        let tile_refusal = libc::dlsym(handle, c"isim_tile_dispatch_refusal".as_ptr());
        libc::dlclose(handle);
        if import.is_null() || create.is_null() || release.is_null() {
            return no(format!("the driver has no {symbol:?}"));
        }
        if linked != 0 && functions.is_null() {
            return no("the driver has no isim_shader_functions");
        }
        if post_tessellation {
            if draw_patches.is_null() {
                return no("the driver has no isim_cmd_draw_patches");
            }
            let draw = std::mem::transmute::<*mut libc::c_void, DrawPatches>(draw_patches);
            patches = Some(Patches::of(&tessellation, draw));
        }
        if tiled {
            if dispatch_tile.is_null() {
                return no("the driver has no isim_cmd_dispatch_tile");
            }
            let dispatch = std::mem::transmute::<*mut libc::c_void, DispatchTile>(dispatch_tile);
            let area = crate::agx_compiler::takes("TDA");
            let refusal = (!tile_refusal.is_null())
                .then(|| std::mem::transmute::<*mut libc::c_void, TileRefusal>(tile_refusal));
            tile = Some(Tile { dispatch, refusal, area });
        }
        let handle = core.device.handle();
        if let Some(ref data) = extra {
            type Dynamic = unsafe extern "C" fn(
                vk::Device,
                *const u8,
                usize,
                *const u8,
                usize,
                *mut vk::ShaderEXT,
                *const u8,
                usize,
            ) -> vk::Result;
            let import = std::mem::transmute::<*mut libc::c_void, Dynamic>(import);
            import(
                handle,
                vs.as_ptr(),
                vs.len(),
                fs.as_ptr(),
                fs.len(),
                stages.as_mut_ptr(),
                data.driver.as_ptr(),
                data.driver.len(),
            )
        } else if let Pair::Compiled(id) = pair {
            let import = std::mem::transmute::<*mut libc::c_void, CompiledImport>(import);
            import(
                handle,
                vs.as_ptr(),
                vs.len(),
                fs.as_ptr(),
                fs.len(),
                stages.as_mut_ptr(),
                (id + 1) as u32,
            )
        } else {
            let import = std::mem::transmute::<*mut libc::c_void, Import>(import);
            import(
                handle,
                vs.as_ptr(),
                vs.len(),
                fs.as_ptr(),
                fs.len(),
                stages.as_mut_ptr(),
            )
        }
        .result()
        .or_else(|e| no(format!("the driver does not import the {suffix} pair: {e:?}")))?;
        let release = std::mem::transmute::<*mut libc::c_void, Release>(release);
        let mut addresses = vec![0u64; linked];
        if linked != 0 {
            let query = std::mem::transmute::<*mut libc::c_void, Functions>(functions);
            // SAFETY: the fragment stage was just imported; `addresses` holds `linked` words.
            let result = query(stages[1], linked as u32, addresses.as_mut_ptr());
            if result != vk::Result::SUCCESS || addresses.contains(&0) {
                // SAFETY: nothing else holds the stages yet.
                release(handle, [stages[0], stages[1], vk::ShaderEXT::null()].as_ptr());
                return no(format!("isim_shader_functions failed: {result:?}"));
            }
        }
        (
            std::mem::transmute::<*mut libc::c_void, Create>(create),
            release,
            addresses.into_boxed_slice(),
        )
    };
    core.counters.rise(Gauge::RenderContents);
    let compiled = RenderCompiled {
        core: Arc::clone(core),
        tile_kernel,
        tile_arguments,
        native: Some(Native {
            stages: [stages[0], stages[1], vk::ShaderEXT::null()],
            create,
            release,
            functions,
            object_memory: Box::new([]),
            grid: None,
            patches,
            tile,
        }),
        pass,
        stages: vec![],
        fixed,
        flags: vk::PipelineCreateFlags::empty(),
        cells: Cells::default(),
        named: None,
        words: None,
        bare: None,
        rasterizes_points,
        interpolates_at_sample: false,
        reads_position_depth: false,
        notes: vec![],
        digest,
        allocated_size: (vs.len() + fs.len()) as u64,
        draws,
        numbered: vec![],
        constexprs: vec![],
        imageblock_sample: alone.then_some(match pair {
            Pair::Compiled(id) => compiled::ROWS[id].bytes,
            Pair::Dynamic => extra.as_ref().map_or(0, |data| data.bytes),
            Pair::Plane8 => 8,
            Pair::Plane16 => 12,
            _ => 4,
        }),
        samples: d.raster_sample_count,
        indirect: false,
        mesh: None,
        id: CONTENT_IDS.fetch_add(1, Relaxed),
        content: (0, 0, [0; 2], Chroma::default()),
        twin: OnceLock::new(),
    };
    // Refuse the pipeline immediately if the driver rejects its primary variant.
    compiled
        .finish()
        .or_else(|e| no(format!("the driver makes no pipeline of it: {e}")))?;
    eprintln!(
        "mtlvk: direct AGX {}/{}{}",
        v.function.info().name,
        fragment,
        if post_tessellation {
            " (post-tessellation)"
        } else if tiled {
            " (tile)"
        } else {
            ""
        }
    );
    Ok(compiled)
}

impl RenderPipelineState {
    /// The device address of each linked function of a native pipeline's
    /// fragment function, in the order its descriptor names them: the 64-bit
    /// entry a fragment visible function table holds to call it. `None` for any
    /// other state, and for a native one whose fragment function links none.
    pub fn native_fragment_functions(&self) -> Option<&[u64]> {
        let native = self.inner.compiled.native.as_ref()?;
        (!native.functions().is_empty()).then(|| native.functions())
    }
}

#[cfg(test)]
mod stage_code_tests {
    use super::stage_code;

    fn dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("m2v-stage-code-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn an_answered_pair_needs_no_prebuilt_files() {
        let (vs, fs) = (&b"apple vs"[..], &b"apple fs"[..]);
        // No prefix at all: the answer is the import.
        assert_eq!(stage_code(Some((vs, fs)), None, "vfx", 256), Some((vs.to_vec(), fs.to_vec())));
        // A prefix whose files are missing changes nothing.
        let d = dir("missing");
        let prefix = d.join("g16g").into_os_string();
        assert_eq!(stage_code(Some((vs, fs)), Some(prefix.clone()), "vfx", 256), Some((vs.to_vec(), fs.to_vec())));
        // Nor do files that are present: they never override an answer.
        std::fs::write(d.join("g16g-vfx.vertex.agx"), b"old vs").unwrap();
        std::fs::write(d.join("g16g-vfx.fragment.agx"), b"old fs").unwrap();
        assert_eq!(stage_code(Some((vs, fs)), Some(prefix), "vfx", 256), Some((vs.to_vec(), fs.to_vec())));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_fixed_row_reads_its_files_or_nothing() {
        let d = dir("rows");
        let prefix = d.join("g15s").into_os_string();
        // Unanswered, no prefix or no files: no code.
        assert_eq!(stage_code(None, None, "clear", 256), None);
        assert_eq!(stage_code(None, Some(prefix.clone()), "clear", 256), None);
        std::fs::write(d.join("g15s-clear.vertex.agx"), b"vs").unwrap();
        assert_eq!(stage_code(None, Some(prefix.clone()), "clear", 256), None);
        std::fs::write(d.join("g15s-clear.fragment.agx"), b"fs").unwrap();
        assert_eq!(stage_code(None, Some(prefix.clone()), "clear", 256), Some((b"vs".to_vec(), b"fs".to_vec())));
        // A file past the row's limit is refused.
        assert_eq!(stage_code(None, Some(prefix), "clear", 1), None);
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod tile_tests {
    use super::{runs_twice, tile_request};

    #[test]
    fn only_a_drawn_tile_function_with_several_samples_runs_twice() {
        for samples in [2, 4, 8] {
            assert!(runs_twice(false, samples, false));
            assert!(!runs_twice(false, samples, true));
            assert!(!runs_twice(true, samples, false) && !runs_twice(true, samples, true));
        }
        assert!(!runs_twice(false, 1, false) && !runs_twice(true, 1, false));
        // A fragment function's request with several samples is no tile function's.
        assert!(tile_request(Some(b"\x04\0\0\0tile colors [] samples 4 matches 1")));
        assert!(!tile_request(Some(b"\x04\0\0\0colors [] depth 0 stencil 0 samples 4")));
        assert!(!tile_request(None));
    }
}

#[cfg(test)]
mod native_points_tests {
    use super::native_points;
    use super::PrimitiveTopologyClass::{Line, Point, Triangle, Unspecified};

    #[test]
    fn point_lists_rasterize_when_apples_vertex_writes_point_size() {
        // suite raster_points and raster_points_class: `[[point_size]]` under the
        // unspecified and the point class draws its points.
        assert_eq!(native_points(true, Unspecified, true), Some(true));
        assert_eq!(native_points(true, Point, true), Some(true));
        // Without one, point lists draw behind an empty scissor.
        assert_eq!(native_points(false, Unspecified, true), Some(false));
        assert_eq!(native_points(false, Triangle, true), Some(false));
        assert_eq!(native_points(false, Line, true), Some(false));
        // Pairs Metal makes no pipeline of, or whose point size is undefined.
        assert_eq!(native_points(true, Triangle, true), None);
        assert_eq!(native_points(true, Line, true), None);
        assert_eq!(native_points(false, Point, true), None);
        // Without rasterization no point needs a size or a scissor that hides it.
        for class in [Unspecified, Point, Line, Triangle] {
            assert_eq!(native_points(false, class, false), Some(true));
        }
        assert_eq!(native_points(true, Point, false), Some(true));
        assert_eq!(native_points(true, Triangle, false), None);
    }
}
