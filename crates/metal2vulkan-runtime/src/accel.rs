//! Metal primitive and instance acceleration structures. The ordinary buffer and the KHR object must
//! have the same address: native kernels consume the buffer slot directly.
use crate::buffer::{BufferInner, BufferObject};
use crate::command::Building;
use crate::device::{lock, Core};
use crate::memory::{Block, Own};
use crate::{Buffer, CommandBuffer, Device, Error, ImportHandle, Refusal};
use ash::{khr, vk};
use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// The native traversal base is addressed in 16 KiB pages.
pub const ACCELERATION_STRUCTURE_ALIGNMENT: u64 = 16384;

fn refused(reason: &'static str) -> Error {
    Error::Vulkan {
        call: reason,
        result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
    }
}

/// Enable the pair together, after checking the feature as well as the extension names.
pub(crate) fn enable(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    listed: &[vk::ExtensionProperties],
    extensions: &mut Vec<CString>,
) -> bool {
    let names = [
        khr::acceleration_structure::NAME,
        khr::deferred_host_operations::NAME,
    ];
    if names.iter().any(|&name| {
        !listed
            .iter()
            .any(|p| p.extension_name_as_c_str() == Ok(name))
    }) || extensions.iter().any(|n| n.as_c_str() == names[0])
    {
        return false;
    }
    let mut feature = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut feature);
    // SAFETY: this physical device lists the extension and belongs to the live instance.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    if feature.acceleration_structure != vk::TRUE {
        return false;
    }
    for name in names {
        if !extensions.iter().any(|n| n.as_c_str() == name) {
            extensions.push(name.to_owned());
        }
    }
    true
}

type ResourceId = unsafe extern "C" fn(vk::Device, u64) -> u32;
type BuildInstances = unsafe extern "C" fn(
    vk::CommandBuffer,
    *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    *const vk::AccelerationStructureBuildRangeInfoKHR,
    u64,
    u64,
    u32,
    *const u64,
    u32,
    u64,
) -> vk::Result;

/// `isim_cmd_build_marked_instances`: that, with the kind of each structure ([`Layout::kind`]) and
/// a word to mark when some triangle can reach a traversal non-opaque.
type BuildMarked = unsafe extern "C" fn(
    vk::CommandBuffer,
    *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    *const vk::AccelerationStructureBuildRangeInfoKHR,
    u64,
    u64,
    u32,
    *const u64,
    u32,
    u64,
    *const u8,
    u64,
) -> vk::Result;

/// `isim_cmd_build_boxes`: a build or update that writes a table offset for each geometry.
type BuildBoxes = unsafe extern "C" fn(
    vk::CommandBuffer,
    *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    *const vk::AccelerationStructureBuildRangeInfoKHR,
    *const u32,
) -> vk::Result;

#[derive(Default)]
struct Native {
    resource_id: Option<ResourceId>,
    build_instances: Option<BuildInstances>,
    build_marked: Option<BuildMarked>,
    build_boxes: Option<BuildBoxes>,
}

#[cfg(target_os = "linux")]
fn native_symbols(path: &std::path::Path) -> Option<Native> {
    use std::os::unix::ffi::OsStrExt;
    let path = CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: RTLD_NOLOAD only opens the resident ICD. As in pipeline/agx.rs, the instance
    // holds it for the lifetime of the device, including all calls through the function.
    unsafe {
        let lib = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if lib.is_null() {
            return None;
        }
        let lookup = libc::dlsym(lib, c"isim_acceleration_structure_id".as_ptr());
        let build = libc::dlsym(lib, c"isim_cmd_build_instances".as_ptr());
        let marked = libc::dlsym(lib, c"isim_cmd_build_marked_instances".as_ptr());
        let boxes = libc::dlsym(lib, c"isim_cmd_build_boxes".as_ptr());
        libc::dlclose(lib);
        Some(Native {
            resource_id: (!lookup.is_null())
                .then(|| std::mem::transmute::<*mut libc::c_void, ResourceId>(lookup)),
            build_instances: (!build.is_null())
                .then(|| std::mem::transmute::<*mut libc::c_void, BuildInstances>(build)),
            build_marked: (!marked.is_null())
                .then(|| std::mem::transmute::<*mut libc::c_void, BuildMarked>(marked)),
            build_boxes: (!boxes.is_null())
                .then(|| std::mem::transmute::<*mut libc::c_void, BuildBoxes>(boxes)),
        })
    }
}

#[cfg(not(target_os = "linux"))]
fn native_symbols(_: &std::path::Path) -> Option<Native> {
    None
}

pub(crate) struct Support {
    native: Native,
    max_instances: u64,
    api: khr::acceleration_structure::Device,
    alignment: u64,
    max_geometries: u64,
    max_primitives: u64,
    // A binding only carries a Buffer. The first use recorded keeps its AS too.
    buffers: Mutex<HashMap<u32, Weak<Storage>>>,
}

impl Support {
    pub(crate) fn new(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
        icd: Option<&std::path::Path>,
    ) -> Self {
        let mut limits = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
        // SAFETY: the extension was enabled on this device.
        unsafe { instance.get_physical_device_properties2(physical, &mut query) };
        Self {
            api: khr::acceleration_structure::Device::new(instance, device),
            native: icd.and_then(native_symbols).unwrap_or_default(),
            max_instances: limits.max_instance_count,
            alignment: limits
                .min_acceleration_structure_scratch_offset_alignment
                .into(),
            max_geometries: limits.max_geometry_count,
            max_primitives: limits.max_primitive_count,
            buffers: Mutex::default(),
        }
    }
}

fn support(core: &Core) -> Result<&Support, Error> {
    core.accel
        .as_ref()
        .ok_or_else(|| refused("acceleration structures disabled or unavailable"))
}

/// A triangle geometry in a primitive acceleration structure. Offsets are in bytes.
pub struct TriangleGeometry {
    /// Positions, starting at `vertex_offset`.
    pub vertex: Buffer,
    /// First vertex in the buffer.
    pub vertex_offset: u64,
    /// Bytes between vertices.
    pub vertex_stride: u64,
    /// Only `R32G32B32_SFLOAT` (Metal Float3) is supported.
    pub vertex_format: vk::Format,
    /// Optional buffer, byte offset and UINT16 or UINT32 index type.
    pub index: Option<(Buffer, u64, vk::IndexType)>,
    /// Number of triangles in this geometry.
    pub triangle_count: u32,
    /// Skip intersection callbacks for this geometry.
    pub opaque: bool,
    /// Only zero is supported.
    pub intersection_function_table_offset: u32,
}

/// A bounding-box geometry (`MTLAccelerationStructureBoundingBoxGeometryDescriptor`): `count`
/// `MTLAxisAlignedBoundingBox` records (packed float3 min, then max: the layout of
/// `VkAabbPositionsKHR`), `stride` bytes apart from `offset`. Offsets are in bytes.
pub struct BoundingBoxGeometry {
    /// The boxes, starting at `offset`.
    pub buffer: Buffer,
    /// First box in the buffer; its address must be 8-byte aligned.
    pub offset: u64,
    /// Bytes between boxes: at least 24 and a multiple of 8.
    pub stride: u64,
    /// Number of boxes in this geometry.
    pub count: u32,
    /// Skip intersection callbacks for this geometry.
    pub opaque: bool,
    /// Metal calls the function at this offset plus the instance's. Below 2^24. A linked kernel
    /// checks the ones it needs when it traces the structure.
    pub intersection_function_table_offset: u32,
}

/// Static, column-major instance descriptors and their BLAS index table.
pub struct InstanceGeometry {
    /// Metal descriptor array, read on the GPU at build time.
    pub buffer: Buffer,
    /// First byte of the first record.
    pub offset: u64,
    /// Byte spacing of successive records.
    pub stride: u64,
    /// Number of records.
    pub count: u32,
    /// UserID (68 bytes) or Default (64 bytes).
    pub user_id: bool,
    /// `instancedAccelerationStructures` in array order.
    pub structures: Vec<AccelerationStructure>,
}

/// A primitive acceleration structure descriptor (triangles or bounding boxes, never both:
/// Metal requires one geometry type per primitive structure) or an instance one.
pub struct AccelerationStructureDescriptor {
    /// Metal usage bits: Refit (1), PreferFastBuild (2), ExtendedLimits (4).
    pub usage: u32,
    /// Triangle geometries in primitive order.
    pub geometries: Vec<TriangleGeometry>,
    /// Bounding-box geometries in primitive order.
    pub boxes: Vec<BoundingBoxGeometry>,
    /// Present for a top-level structure. Its triangle list must be empty.
    pub instances: Option<InstanceGeometry>,
}

impl AccelerationStructureDescriptor {
    /// Every buffer the build reads.
    fn inputs(&self) -> impl Iterator<Item = &Buffer> {
        self.geometries
            .iter()
            .flat_map(|g| std::iter::once(&g.vertex).chain(g.index.as_ref().map(|i| &i.0)))
            .chain(self.boxes.iter().map(|b| &b.buffer))
    }
}

/// The bytes `count` records of `size` bytes, `stride` apart from `offset`, span in a buffer
/// of `length` bytes, or an error when they leave it.
fn records(length: u64, offset: u64, stride: u64, count: u32, size: u64) -> Result<u64, Error> {
    if count == 0 || stride < size {
        return Err(refused("invalid AS record stride or count"));
    }
    u64::from(count - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(size))
        .filter(|&n| offset <= length && n <= length - offset)
        .ok_or_else(|| refused("AS records out of range"))
}

/// `MTLAccelerationStructureSizes`, in bytes, including scratch alignment headroom.
#[derive(Clone, Copy, Default)]
pub struct AccelerationStructureSizes {
    /// Minimum acceleration structure storage.
    pub size: u64,
    /// Scratch storage for a build.
    pub build_scratch: u64,
    /// Scratch storage for a refit.
    pub refit_scratch: u64,
}

/// A KHR buffer view of the same memory. The pool's buffers lack both AS usage bits.
/// A view spans the block so unaligned vertex/index offsets do not become bind offsets.
struct Alias {
    core: Arc<Core>,
    _block: Arc<Block>,
    handle: vk::Buffer,
}

impl Drop for Alias {
    fn drop(&mut self) {
        // SAFETY: the command buffer retains the view until retirement, and the block is live.
        unsafe { self.core.device.destroy_buffer(self.handle, None) };
    }
}

impl Alias {
    fn new(core: &Arc<Core>, buffer: &Buffer, usage: vk::BufferUsageFlags) -> Result<Self, Error> {
        check_buffer(core, buffer)?;
        let (block, copy) = buffer.held();
        let memory = &block.memory;
        if copy.is_some() || memory.spilled() {
            return Err(refused("unsupported AS buffer placement"));
        }
        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut info = vk::BufferCreateInfo::default()
            .size(memory.len)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let ty = match memory.own {
            None => core.memory_type(memory.class),
            Some(Own::Import {
                handle: ImportHandle::HostMemory,
                memory_type,
            }) => {
                info = info.push_next(&mut external);
                memory_type
            }
            _ => return Err(refused("unsupported external AS buffer")),
        };
        let device = &core.device;
        // SAFETY: the block already backs a buffer of this length and the KHR feature is enabled.
        let handle = unsafe { device.create_buffer(&info, None) }
            .map_err(Error::vulkan("vkCreateBuffer"))?;
        let view = Self {
            core: core.clone(),
            _block: block.clone(),
            handle,
        };
        // SAFETY: the new buffer is live and not yet bound.
        let req = unsafe { device.get_buffer_memory_requirements(handle) };
        if req.size > memory.len
            || !memory.base().is_multiple_of(req.alignment)
            || req.memory_type_bits & (1 << ty) == 0
        {
            return Err(refused("incompatible AS buffer memory"));
        }
        // SAFETY: the block holds the full range and meets the view's memory requirements.
        unsafe { device.bind_buffer_memory(handle, memory.device_memory(), memory.base()) }
            .map_err(Error::vulkan("vkBindBufferMemory"))?;
        let query = vk::BufferDeviceAddressInfo::default().buffer(handle);
        // SAFETY: the buffer is bound and has SHADER_DEVICE_ADDRESS usage.
        if unsafe { device.get_buffer_device_address(&query) } != memory.address {
            return Err(refused("AS buffer alias changed device address"));
        }
        Ok(view)
    }
}

fn check_buffer(core: &Arc<Core>, buffer: &Buffer) -> Result<(), Error> {
    if !buffer.is_of(core) {
        return Err(Error::Refused(Refusal::OtherDevice));
    }
    Ok(())
}

// Retain BLAS handles and their memory with the TLAS, independently of
// later rebuilds. A backing never refers to a layout, so cycles are impossible.
struct Backing {
    alias: Alias,
    handle: vk::AccelerationStructureKHR,
}

struct Storage {
    backing: Arc<Backing>,
    buffer_id: u32,
    built: Mutex<Option<Arc<Layout>>>,
}

impl Drop for Storage {
    fn drop(&mut self) {
        let support = self.backing.alias.core.accel.as_ref().unwrap();
        lock(&support.buffers).remove(&self.buffer_id);
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        let support = self.alias.core.accel.as_ref().unwrap();
        // SAFETY: the last command using the structure has retired. The alias drops next.
        unsafe {
            support
                .api
                .destroy_acceleration_structure(self.handle, None)
        };
    }
}

/// `MTLAccelerationStructure`, backed by the buffer that is bound at a compute buffer index.
#[derive(Clone)]
pub struct AccelerationStructure {
    storage: Arc<Storage>,
    buffer: Buffer,
}

impl AccelerationStructure {
    /// The native kernel's buffer binding.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }
    /// The shared KHR and Metal address.
    pub fn gpu_address(&self) -> u64 {
        self.buffer.gpu_address()
    }
    /// The storage length in bytes.
    pub fn size(&self) -> u64 {
        self.buffer.length()
    }
    /// `gpuResourceID`: a driver-defined ID, unavailable on other ICDs.
    pub fn resource_id(&self) -> Option<u32> {
        let core = &self.storage.backing.alias.core;
        let lookup = core.accel.as_ref()?.native.resource_id?;
        // SAFETY: the selected ICD owns the live device and this structure at its exact address.
        let id = unsafe { lookup(core.device.handle(), self.gpu_address()) };
        (id != 0).then_some(id)
    }
}

impl Device {
    /// Whether this device enabled KHR acceleration structures for builds.
    pub fn supports_ray_tracing(&self) -> bool {
        self.core().accel.is_some()
    }

    /// No Metal counterpart: whether a kernel of this device can intersect an acceleration
    /// structure: device creation enabled them ([`Device::supports_ray_tracing`]) and the
    /// translator's profile names `rayQuery`, `accelerationStructure` and `bufferDeviceAddress`,
    /// the features its ray-query lowering needs. Where it is false, a kernel that intersects or
    /// takes an acceleration structure for anything but its instance count is refused when its
    /// state is made (`Unsupported{RayTracing}`), so a consumer that answers Metal's
    /// `supportsRaytracing` for translated kernels answers it from this.
    pub fn lowers_ray_queries(&self) -> bool {
        use metal2vulkan::device::VkFeature;
        let enabled = &self.translator().profile().enabled().features;
        self.supports_ray_tracing()
            && [
                VkFeature::RayQuery,
                VkFeature::AccelerationStructure,
                VkFeature::BufferDeviceAddress,
            ]
            .iter()
            .all(|f| enabled.contains(f))
    }

    /// Place one untyped acceleration structure over a dedicated region of a pool block.
    pub fn new_acceleration_structure(
        &self,
        buffer: Buffer,
    ) -> Result<AccelerationStructure, Error> {
        let core = self.core();
        let rt = support(core)?;
        if !buffer
            .gpu_address()
            .is_multiple_of(ACCELERATION_STRUCTURE_ALIGNMENT)
            || !buffer.offset().is_multiple_of(256)
        {
            return Err(refused("AS address must be 16 KiB aligned"));
        }
        let alias = Alias::new(
            core,
            &buffer,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        )?;
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(alias.handle)
            .offset(buffer.offset())
            .size(buffer.length())
            .ty(vk::AccelerationStructureTypeKHR::GENERIC);
        let mut buffers = lock(&rt.buffers);
        if buffers.contains_key(&buffer.id()) {
            return Err(refused("buffer already backs an AS"));
        }
        // SAFETY: the view has AS storage usage, the range is within it and the offset is aligned.
        let handle = unsafe { rt.api.create_acceleration_structure(&info, None) }
            .map_err(Error::vulkan("vkCreateAccelerationStructureKHR"))?;
        let storage = Arc::new(Storage {
            backing: Arc::new(Backing { alias, handle }),
            buffer_id: buffer.id(),
            built: Mutex::default(),
        });
        buffers.insert(buffer.id(), Arc::downgrade(&storage));
        drop(buffers);
        let query =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        // SAFETY: this structure is live on this device.
        if unsafe { rt.api.get_acceleration_structure_device_address(&query) }
            != buffer.gpu_address()
        {
            return Err(refused("AS device address differs from buffer address"));
        }
        Ok(AccelerationStructure { storage, buffer })
    }
}

type Flags = vk::BuildAccelerationStructureFlagsKHR;

fn build_flags(usage: u32) -> Result<Flags, Error> {
    if usage & !7 != 0 {
        return Err(refused("unsupported acceleration structure usage"));
    }
    let mut flags = if usage & 2 != 0 {
        Flags::PREFER_FAST_BUILD
    } else {
        Flags::PREFER_FAST_TRACE
    };
    if usage & 1 != 0 {
        flags |= Flags::ALLOW_UPDATE;
    }
    Ok(flags)
}

fn max_vertex(length: u64, offset: u64, stride: u64) -> Result<u32, Error> {
    if !(12..=u32::MAX as u64).contains(&stride) || !stride.is_multiple_of(4) {
        return Err(refused("invalid Float3 vertex stride"));
    }
    length
        .checked_sub(offset)
        .and_then(|n| (n / stride).checked_sub(1))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| refused("invalid vertex range"))
}

fn overlaps(a: u64, size_a: u64, b: u64, size_b: u64) -> bool {
    size_a != 0 && size_b != 0 && a < b.saturating_add(size_b) && b < a.saturating_add(size_a)
}

fn scratch_address(
    base: u64,
    len: u64,
    off: u64,
    required: u64,
    alignment: u64,
) -> Result<u64, Error> {
    let address = base
        .checked_add(off)
        .and_then(|a| a.checked_next_multiple_of(alignment))
        .ok_or_else(|| refused("invalid scratch offset"))?;
    if address - base >= len || required > len - (address - base) {
        return Err(refused("AS scratch range too small"));
    }
    Ok(address)
}

/// Fields Vulkan requires an update to preserve, plus the size needed for a clone.
struct Layout {
    instances: u32,
    children: Vec<Arc<Backing>>,
    flags: Flags,
    size: u64,
    /// Per geometry: type, primitive count, max vertex (0 for boxes), index type and opacity.
    triangles: Vec<(vk::GeometryTypeKHR, u32, u32, vk::IndexType, bool)>,
    /// The intersection function table offset of each bounding-box geometry.
    box_offsets: Vec<u32>,
    /// Those offsets are not all zero, and no driver wrote them into the structure.
    unplaced: AtomicBool,
    /// What an instance structure's own structures hold, when it was recorded.
    below: Below,
    /// The word this instance build marks when a triangle can reach a traversal non-opaque.
    mark: Option<Arc<BufferInner>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Below {
    boxes: bool,
    /// Boxes whose table offsets no driver wrote.
    unplaced: bool,
    /// Triangles, and no driver to say whether an instance's options make them non-opaque.
    unmarked: bool,
}

/// What a linked kernel's launch program covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Intersects {
    /// A filter of the triangles of an instance structure.
    Triangles,
    /// One box function for every geometry of a primitive structure, or one for each of two.
    Boxes(usize),
    /// Box functions behind instances, by the instance's table offset plus the geometry's.
    InstanceBoxes,
}

/// Whether a launch program covers a structure, or why not.
fn check_launch(launch: Intersects, layout: &Layout) -> Result<(), &'static str> {
    let below = layout.below;
    match launch {
        Intersects::Triangles if layout.instances == 0 || below.boxes => {
            Err("a linked triangle function needs an instance structure of triangles alone")
        }
        Intersects::Boxes(_) if layout.instances != 0 || !layout.boxes() => {
            Err("linked bounding-box functions of a primitive structure need one of bounding boxes")
        }
        Intersects::Boxes(1) if layout.box_offsets.iter().any(|&o| o != 0) => {
            Err("one linked bounding-box function needs intersection table offsets of 0")
        }
        Intersects::Boxes(2) if layout.box_offsets != [0, 1] => {
            Err("two linked bounding-box functions need two geometries at intersection table offsets 0 and 1")
        }
        Intersects::InstanceBoxes if layout.instances == 0 => {
            Err("linked bounding-box functions behind instances need an instance structure")
        }
        Intersects::InstanceBoxes if below.unplaced => {
            Err("the driver did not write a bounding-box structure's intersection table offsets")
        }
        Intersects::InstanceBoxes if below.unmarked => {
            Err("the driver cannot tell non-opaque triangles beside linked bounding-box functions")
        }
        _ => Ok(()),
    }
}

impl Layout {
    fn ty(&self) -> vk::AccelerationStructureTypeKHR {
        if self.instances == 0 {
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
        } else {
            vk::AccelerationStructureTypeKHR::TOP_LEVEL
        }
    }

    fn boxes(&self) -> bool {
        (self.triangles.iter()).any(|geometry| geometry.0 == vk::GeometryTypeKHR::AABBS)
    }

    /// Mesa's HK_ISIM_BLAS_* bits: it has triangles (1), and some that are not opaque (2).
    fn kind(&self) -> u8 {
        (self.triangles.iter())
            .filter(|geometry| geometry.0 == vk::GeometryTypeKHR::TRIANGLES)
            .fold(0, |kind, geometry| kind | if geometry.4 { 1 } else { 3 })
    }

    fn compatible(&self, other: &Self) -> bool {
        self.flags == other.flags
            && self.size == other.size
            && self.instances == other.instances
            && self.box_offsets == other.box_offsets
            && self.triangles == other.triangles
    }
}

fn instance_range(
    length: u64,
    offset: u64,
    stride: u64,
    count: u32,
    user_id: bool,
) -> Result<(), Error> {
    let width = if user_id { 68 } else { 64 };
    if count == 0
        || !offset.is_multiple_of(64)
        || stride < width
        || !stride.is_multiple_of(4)
        || u64::from(count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(offset))
            .and_then(|n| n.checked_add(width))
            .is_none_or(|end| end > length)
    {
        return Err(refused("invalid instance descriptor range"));
    }
    Ok(())
}

struct Build {
    instance_bytes: u64,
    layout: Layout,
    geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
    build_scratch: u64,
    refit_scratch: u64,
}

impl Build {
    fn new(core: &Arc<Core>, desc: &AccelerationStructureDescriptor) -> Result<Self, Error> {
        let rt = support(core)?;
        let flags = build_flags(desc.usage)?;
        let n = desc.geometries.len() + desc.boxes.len();
        let mut instance_bytes = 0;
        let mut children = Vec::new();
        let mut instances = 0;
        if let Some(g) = &desc.instances {
            check_buffer(core, &g.buffer)?;
            instance_range(g.buffer.length(), g.offset, g.stride, g.count, g.user_id)?;
            if n != 0
                || u64::from(g.count) > rt.max_instances
                || rt.native.build_instances.is_none()
                || g.structures.is_empty()
                || g.structures.len() > (u32::MAX / 8) as usize
                || !g.buffer.gpu_address().is_multiple_of(4)
                || g.buffer.held().1.is_some()
            {
                return Err(refused("unsupported instance geometry"));
            }
            for a in &g.structures {
                check_buffer(core, a.buffer())?;
                children.push(a.storage.backing.clone());
            }
            instances = g.count;
            // Keep the GPU's temporary KHR instance array disjoint from its build scratch.
            instance_bytes = (64 * u64::from(g.count)).next_multiple_of(rt.alignment.max(16));
        } else if n == 0
            || (!desc.geometries.is_empty() && !desc.boxes.is_empty())
            || n as u64 > rt.max_geometries
            || n > u32::MAX as usize
            || desc
                .geometries
                .iter()
                .map(|g| u64::from(g.triangle_count))
                .chain(desc.boxes.iter().map(|b| u64::from(b.count)))
                .sum::<u64>()
                > rt.max_primitives
        {
            return Err(refused("invalid AS geometry or primitive count"));
        }
        let mut geometries = Vec::with_capacity(n);
        let mut ranges = Vec::with_capacity(n);
        let mut counts = Vec::with_capacity(n);
        let mut triangles = Vec::with_capacity(n);
        for g in &desc.geometries {
            check_buffer(core, &g.vertex)?;
            if g.intersection_function_table_offset != 0 {
                return Err(refused("intersection function tables unsupported"));
            }
            let max = max_vertex(g.vertex.length(), g.vertex_offset, g.vertex_stride)?;
            let vertex_address = g.vertex.gpu_address() + g.vertex_offset;
            if g.vertex_format != vk::Format::R32G32B32_SFLOAT || !vertex_address.is_multiple_of(4)
            {
                return Err(refused("AS requires aligned Float3 vertices"));
            }
            let elements = 3 * u64::from(g.triangle_count);
            let (index_type, index_address) = if let Some((index, offset, ty)) = &g.index {
                check_buffer(core, index)?;
                let width = match *ty {
                    vk::IndexType::UINT16 => 2,
                    vk::IndexType::UINT32 => 4,
                    _ => return Err(refused("unsupported AS index type")),
                };
                if *offset > index.length()
                    || index.length() - offset < elements * width
                    || !(index.gpu_address() + offset).is_multiple_of(width)
                {
                    return Err(refused("invalid AS index range"));
                }
                (*ty, index.gpu_address() + offset)
            } else {
                if elements > u64::from(max) + 1 {
                    return Err(refused("AS triangle vertices out of range"));
                }
                (vk::IndexType::NONE_KHR, 0)
            };
            let data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(g.vertex_format)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: vertex_address,
                })
                .vertex_stride(g.vertex_stride)
                .max_vertex(max)
                .index_type(index_type)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: index_address,
                });
            geometries.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: data })
                    .flags(if g.opaque {
                        vk::GeometryFlagsKHR::OPAQUE
                    } else {
                        vk::GeometryFlagsKHR::empty()
                    }),
            );
            counts.push(g.triangle_count);
            ranges.push(
                vk::AccelerationStructureBuildRangeInfoKHR::default()
                    .primitive_count(g.triangle_count),
            );
            triangles.push((
                vk::GeometryTypeKHR::TRIANGLES,
                g.triangle_count,
                max,
                index_type,
                g.opaque,
            ));
        }
        let box_offsets: Vec<u32> =
            desc.boxes.iter().map(|b| b.intersection_function_table_offset).collect();
        if box_offsets.iter().any(|&o| o >= 1 << 24) {
            return Err(refused("a bounding-box intersection table offset of 2^24 or more"));
        }
        for b in &desc.boxes {
            check_buffer(core, &b.buffer)?;
            records(b.buffer.length(), b.offset, b.stride, b.count, 24)?;
            let address = b.buffer.gpu_address() + b.offset;
            if !address.is_multiple_of(8) || !b.stride.is_multiple_of(8) {
                return Err(refused("AS bounding boxes need 8-byte aligned records"));
            }
            let data = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: address,
                })
                .stride(b.stride);
            geometries.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: data })
                    .flags(if b.opaque {
                        vk::GeometryFlagsKHR::OPAQUE
                    } else {
                        vk::GeometryFlagsKHR::empty()
                    }),
            );
            counts.push(b.count);
            ranges.push(
                vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(b.count),
            );
            triangles.push((
                vk::GeometryTypeKHR::AABBS,
                b.count,
                0,
                vk::IndexType::NONE_KHR,
                b.opaque,
            ));
        }
        if instances != 0 {
            geometries.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                        instances: vk::AccelerationStructureGeometryInstancesDataKHR::default(),
                    }),
            );
            counts.push(instances);
            ranges.push(
                vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instances),
            );
        }
        let mut layout = Layout {
            box_offsets,
            unplaced: AtomicBool::new(false),
            below: Below::default(),
            mark: None,
            flags,
            size: 0,
            triangles,
            instances,
            children,
        };
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(layout.ty())
            .flags(flags)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: one count per validated geometry. A size query dereferences no device addresses.
        unsafe {
            rt.api.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &counts,
                &mut sizes,
            )
        };
        let size = sizes
            .acceleration_structure_size
            .checked_next_multiple_of(256)
            .filter(|&n| n != 0)
            .ok_or_else(|| refused("invalid AS build size"))?;
        layout.size = size;
        let scratch = |n: u64| {
            n.checked_add(instance_bytes)
                .ok_or_else(|| refused("AS scratch size overflow"))
        };
        Ok(Self {
            instance_bytes,
            layout,
            geometries,
            ranges,
            build_scratch: scratch(sizes.build_scratch_size)?,
            refit_scratch: scratch(sizes.update_scratch_size)?,
        })
    }
}

impl Device {
    /// `accelerationStructureSizesWithDescriptor:` for device builds.
    pub fn acceleration_structure_sizes(
        &self,
        desc: &AccelerationStructureDescriptor,
    ) -> Result<AccelerationStructureSizes, Error> {
        let build = Build::new(self.core(), desc)?;
        let alignment = support(self.core())?.alignment.max(16);
        let padded = |n: u64| {
            n.checked_add(alignment)
                .ok_or_else(|| refused("AS scratch size overflow"))
        };
        Ok(AccelerationStructureSizes {
            size: build.layout.size,
            build_scratch: padded(build.build_scratch)?,
            refit_scratch: padded(build.refit_scratch)?,
        })
    }
}

/// Whether a native kernel's rays may trace the structures bound at the buffer indices it uses.
/// `instancing`: its rays trace instance structures, and its launch has an instance level.
///
/// Without instancing, a kernel keeps its result where the G17S intersector writes an instance's
/// ray, so no instance structure passes. With it, a hit names its instance, and in a primitive
/// structure nothing writes one: no structure of boxes passes, nor do triangles alone. Triangles
/// beside an instance structure do, for a kernel may trace each with an intersector of its own.
fn check_kinds<'a>(
    instancing: bool,
    bound: impl Iterator<Item = (u32, &'a Layout)>,
) -> Result<(), Refusal> {
    let (mut triangles, mut instances) = (None, false);
    for (slot, layout) in bound {
        match (instancing, layout.instances != 0) {
            (false, true) => {
                return Err(Refusal::AccelerationStructureKind { slot, instances: true });
            }
            (true, false) if layout.boxes() => {
                return Err(Refusal::AccelerationStructureKind { slot, instances: false });
            }
            (true, false) => triangles = triangles.or(Some(slot)),
            (true, true) => instances = true,
            (false, false) => {}
        }
    }
    match triangles {
        Some(slot) if !instances => Err(Refusal::AccelerationStructureKind { slot, instances: false }),
        _ => Ok(()),
    }
}

/// Lives in the command buffer's GPU state, never retaining a public Device handle. Layouts
/// become visible to subsequent commands immediately, to other command buffers only at commit.
#[derive(Default)]
pub(crate) struct Recording {
    inputs: Vec<Alias>,
    bound: Vec<Arc<Storage>>,
    children: Vec<Arc<Backing>>,
    validation: Option<Arc<BufferInner>>,
    /// Instance structures that a launch of box functions traces: none may be marked.
    launched: Vec<Arc<Layout>>,
    writes: Vec<(Arc<Storage>, Arc<Layout>)>,
}

impl Recording {
    pub(crate) fn retain(&mut self, support: &Support, id: u32) {
        if let Some(storage) = lock(&support.buffers).get(&id).and_then(Weak::upgrade) {
            if let Some(layout) = lock(&storage.built).as_ref() {
                self.children.extend(layout.children.iter().cloned());
            }
            self.bound.push(storage);
        }
    }

    /// Whether a native kernel may trace the acceleration structures among the buffers `bound` at
    /// the indices it uses, of the kind its last build in the commit order gave each (a command
    /// buffer is encoded in it). A structure in an argument buffer is not among them: only the GPU
    /// reads which one it is.
    ///
    /// Err: [`Refusal::AccelerationStructureKind`]; a structure that no build has written.
    pub(crate) fn check_traced(
        &self,
        support: &Support,
        instancing: bool,
        bound: impl Iterator<Item = (u32, u32)>,
    ) -> Result<(), Error> {
        let mut layouts = vec![];
        for (slot, id) in bound {
            let Some(storage) = lock(&support.buffers).get(&id).and_then(Weak::upgrade) else {
                continue;
            };
            let layout = (self.storage_layout(&storage))
                .map_err(|_| refused("a kernel's rays trace an acceleration structure that was not built"))?;
            layouts.push((slot, layout));
        }
        check_kinds(instancing, layouts.iter().map(|(slot, layout)| (*slot, &**layout)))
            .map_err(Error::Refused)
    }

    /// Whether the structure bound as buffer `id` is one a linked kernel's launch program covers.
    pub(crate) fn check_intersection(
        &mut self,
        support: &Support,
        id: u32,
        launch: Intersects,
    ) -> Result<(), Error> {
        let storage = lock(&support.buffers).get(&id).and_then(Weak::upgrade)
            .ok_or_else(|| refused("intersection table requires an acceleration structure"))?;
        let layout = self.storage_layout(&storage)?;
        check_launch(launch, &layout).map_err(refused)?;
        if launch == Intersects::InstanceBoxes && layout.mark.is_some() {
            self.launched.push(layout);
        }
        Ok(())
    }

    fn layout(&self, src: &AccelerationStructure) -> Result<Arc<Layout>, Error> {
        self.storage_layout(&src.storage)
    }

    fn storage_layout(&self, storage: &Arc<Storage>) -> Result<Arc<Layout>, Error> {
        self.writes
            .iter()
            .rev()
            .find(|(s, _)| Arc::ptr_eq(s, storage))
            .map(|(_, l)| l.clone())
            .or_else(|| lock(&storage.built).clone())
            .ok_or_else(|| refused("source acceleration structure was not built"))
    }

    // Read only after completion and coherence settlement. One sticky GPU
    // error word covers every instance build in this command buffer. A mark is one build's, which
    // ran before the launches here that trace its structure.
    pub(crate) fn invalid_instances(&self) -> bool {
        let set = |buffer: &Arc<BufferInner>| {
            // SAFETY: a private four-byte range of a mapped Shared block, kept through retirement.
            unsafe { crate::readback::instance_error(buffer.contents().unwrap().as_ptr().cast::<u32>()) }
        };
        let marked = self.launched.iter().filter_map(|layout| layout.mark.as_ref()).any(set);
        if marked {
            eprintln!(
                "metal2vulkan: native AGX dispatch refused: linked bounding-box functions over \
                 instances of non-opaque triangles"
            );
        }
        marked || self.validation.as_ref().is_some_and(set)
    }

    pub(crate) fn commit(&self) {
        for (storage, layout) in &self.writes {
            *lock(&storage.built) = Some(layout.clone());
        }
    }
}

fn write(building: &mut Building, buffer: &Buffer) {
    building.keep(buffer);
    building.wrote_shared_buffer(buffer);
    building.wrote_managed(buffer);
    building.wrote_host();
}

fn validation_word(building: &mut Building) -> Result<u64, Error> {
    if let Some(buffer) = &building.acceleration().validation {
        return Ok(buffer.gpu_address());
    }
    let (word, address) = host_word(building)?;
    building.acceleration().validation = Some(word);
    Ok(address)
}

/// A zero word that this command buffer's GPU work may set, and its address.
fn host_word(building: &mut Building) -> Result<(Arc<BufferInner>, u64), Error> {
    let block = building.device.take_block(crate::MemoryClass::Shared, 4)?;
    let buffer = building.device.new_buffer(block.id, 0, 4, Some(0))?;
    if buffer.contents().is_none() {
        return Err(refused("unmapped AS validation word"));
    }
    write(building, &buffer);
    Ok((BufferObject::object(&buffer).clone(), buffer.gpu_address()))
}

fn record(
    building: &mut Building,
    dst: &AccelerationStructure,
    layout: Arc<Layout>,
    encode: impl FnOnce(&khr::acceleration_structure::Device, vk::CommandBuffer) -> Result<(), Error>,
) -> Result<(), Error> {
    let cmd = building.ordered_command()?;
    let core = building.device.core();
    let rt = support(core)?;
    // ALL_COMMANDS and MEMORY_READ | MEMORY_WRITE include the KHR AS build and copy accesses,
    // geometry shader reads, and the driver's internal compute work.
    crate::record::barrier(&core.device, cmd, crate::record::Reach::Commands);
    encode(&rt.api, cmd)?;
    crate::record::barrier(&core.device, cmd, crate::record::Reach::Commands);
    building.invalidate_bindings();
    write(building, dst.buffer());
    building
        .acceleration()
        .writes
        .push((dst.storage.clone(), layout));
    Ok(())
}

impl CommandBuffer {
    /// Record a triangle or instance build outside any open encoder.
    pub fn encode_build_acceleration_structure(
        &self,
        dst: &AccelerationStructure,
        desc: &AccelerationStructureDescriptor,
        scratch: &Buffer,
        scratch_offset: u64,
    ) -> Result<(), Error> {
        self.build_accel(None, dst, desc, scratch, scratch_offset)
    }

    /// Update a structure built with Metal's Refit usage, in place when `dst` is absent.
    pub fn encode_refit_acceleration_structure(
        &self,
        src: &AccelerationStructure,
        dst: Option<&AccelerationStructure>,
        desc: &AccelerationStructureDescriptor,
        scratch: &Buffer,
        scratch_offset: u64,
    ) -> Result<(), Error> {
        self.build_accel(Some(src), dst.unwrap_or(src), desc, scratch, scratch_offset)
    }

    fn build_accel(
        &self,
        src: Option<&AccelerationStructure>,
        dst: &AccelerationStructure,
        desc: &AccelerationStructureDescriptor,
        scratch: &Buffer,
        scratch_offset: u64,
    ) -> Result<(), Error> {
        self.building(|building| {
            let core = building.device.core().clone();
            let rt = support(&core)?;
            check_buffer(&core, dst.buffer())?;
            check_buffer(&core, scratch)?;
            let mut build = Build::new(&core, desc)?;
            if dst.size() < build.layout.size {
                return Err(refused("AS destination too small"));
            }
            let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(build.layout.ty())
                .flags(build.layout.flags)
                .dst_acceleration_structure(dst.storage.backing.handle);
            let required = if let Some(src) = src {
                check_buffer(&core, src.buffer())?;
                let original = building.acceleration().layout(src)?;
                if !original.flags.contains(Flags::ALLOW_UPDATE)
                    || !original.compatible(&build.layout)
                {
                    return Err(refused(
                        "AS refit requires Refit usage and matching geometry",
                    ));
                }
                building.keep(src.buffer());
                info = info
                    .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
                    .src_acceleration_structure(src.storage.backing.handle);
                build.refit_scratch
            } else {
                info = info.mode(vk::BuildAccelerationStructureModeKHR::BUILD);
                build.build_scratch
            };
            let address = scratch_address(
                scratch.gpu_address(),
                scratch.length(),
                scratch_offset,
                required,
                rt.alignment.max(16),
            )?;
            let touches_scratch =
                |a: &AccelerationStructure| overlaps(address, required, a.gpu_address(), a.size());
            if touches_scratch(dst) || src.is_some_and(touches_scratch) {
                return Err(refused("AS scratch overlaps structure"));
            }
            if src.is_some_and(|s| {
                !Arc::ptr_eq(&s.storage, &dst.storage)
                    && overlaps(s.gpu_address(), s.size(), dst.gpu_address(), dst.size())
            }) {
                return Err(refused("AS refit structures overlap"));
            }
            info = info.scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: address + build.instance_bytes,
            });
            if let Some(g) = &desc.instances {
                let driver = rt
                    .native
                    .build_instances
                    .ok_or_else(|| refused("instance builder unavailable"))?;
                if dst.resource_id().is_none()
                    || overlaps(g.buffer.gpu_address(), g.buffer.length(), address, required)
                    || overlaps(
                        g.buffer.gpu_address(),
                        g.buffer.length(),
                        dst.gpu_address(),
                        dst.size(),
                    )
                {
                    return Err(refused("invalid TLAS destination or scratch"));
                }
                let mut blases = Vec::with_capacity(g.structures.len());
                let mut kinds = Vec::with_capacity(g.structures.len());
                for a in &g.structures {
                    let child = building.acceleration().layout(a)?;
                    let below = &mut build.layout.below;
                    below.boxes |= child.boxes();
                    below.unplaced |= child.unplaced.load(Ordering::Relaxed);
                    kinds.push(child.kind());
                    if child.instances != 0
                        || a.resource_id().is_none()
                        || touches_scratch(a)
                        || overlaps(a.gpu_address(), a.size(), dst.gpu_address(), dst.size())
                    {
                        return Err(refused("invalid bottom-level AS reference"));
                    }
                    blases.push(a.gpu_address());
                    building.keep(a.buffer());
                }
                let error = validation_word(building)?;
                let mut marked = None;
                if kinds.iter().any(|&kind| kind != 0) {
                    if let Some(driver) = rt.native.build_marked {
                        let (word, address) = host_word(building)?;
                        build.layout.mark = Some(word);
                        marked = Some((driver, address));
                    }
                    build.layout.below.unmarked = marked.is_none();
                }
                building.keep(&g.buffer);
                write(building, scratch);
                build.geometries[0].geometry.instances =
                    vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
                        vk::DeviceOrHostAddressConstKHR {
                            device_address: address,
                        },
                    );
                info = info.geometries(&build.geometries);
                return record(building, dst, Arc::new(build.layout), |_, command| {
                    // SAFETY: the resident ICD owns command and copies the BLAS table.
                    // All device ranges and every referenced AS are kept through retirement.
                    let (range, source) = (&build.ranges[0], g.buffer.gpu_address() + g.offset);
                    let (table, count) = (blases.as_ptr(), blases.len() as u32);
                    let user = g.user_id.into();
                    let result = unsafe {
                        match marked {
                            Some((driver, mark)) => driver(
                                command, &info, range, source, g.stride, user, table, count, error,
                                kinds.as_ptr(), mark,
                            ),
                            None => driver(
                                command, &info, range, source, g.stride, user, table, count, error,
                            ),
                        }
                    };
                    result
                        .result()
                        .map_err(Error::vulkan("isim_cmd_build_instances"))
                });
            }
            info = info.geometries(&build.geometries);
            let mut inputs = Vec::new();
            let mut blocks = HashSet::new();
            {
                for buffer in desc.inputs() {
                    if overlaps(buffer.gpu_address(), buffer.length(), address, required)
                        || overlaps(
                            buffer.gpu_address(),
                            buffer.length(),
                            dst.gpu_address(),
                            dst.size(),
                        )
                    {
                        return Err(refused("AS scratch or destination overlaps geometry"));
                    }
                    // Geometries often share vertex and index storage. One view spans the block.
                    if buffer.held().1.is_some() {
                        return Err(refused("unsupported managed AS input"));
                    }
                    if blocks.insert(buffer.block()) {
                        inputs.push(Alias::new(
                            &core,
                            buffer,
                            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                        )?);
                    }
                    building.keep(buffer);
                }
            }
            write(building, scratch);
            building.acceleration().inputs.extend(inputs);
            let layout = Arc::new(build.layout);
            record(building, dst, layout.clone(), |api, command| {
                if layout.box_offsets.iter().any(|&o| o != 0) {
                    // SAFETY: the resident ICD owns command, and copies one offset per geometry.
                    // The rest is as for the Vulkan call below.
                    let built = rt.native.build_boxes.map(|build_boxes| unsafe {
                        build_boxes(command, &info, build.ranges.as_ptr(), layout.box_offsets.as_ptr())
                    });
                    match built {
                        // No place for them on this chip: they matter to a linked kernel behind an
                        // instance alone, which is refused.
                        None | Some(vk::Result::ERROR_FEATURE_NOT_PRESENT) => {
                            layout.unplaced.store(true, Ordering::Relaxed);
                        }
                        Some(result) => {
                            return result.result().map_err(Error::vulkan("isim_cmd_build_boxes"));
                        }
                    }
                }
                // SAFETY: the structure and aligned scratch fit the size query, each geometry
                // has one range, and the command buffer retains all buffers and aliases.
                unsafe {
                    api.cmd_build_acceleration_structures(command, &[info], &[&build.ranges])
                };
                Ok(())
            })
        })
    }

    /// Record a full clone outside any open encoder.
    pub fn encode_copy_acceleration_structure(
        &self,
        src: &AccelerationStructure,
        dst: &AccelerationStructure,
    ) -> Result<(), Error> {
        self.building(|building| {
            check_buffer(building.device.core(), src.buffer())?;
            check_buffer(building.device.core(), dst.buffer())?;
            let layout = building.acceleration().layout(src)?;
            if dst.size() < layout.size
                || overlaps(src.gpu_address(), src.size(), dst.gpu_address(), dst.size())
            {
                return Err(refused("invalid AS clone destination"));
            }
            building.keep(src.buffer());
            let info = vk::CopyAccelerationStructureInfoKHR::default()
                .src(src.storage.backing.handle)
                .dst(dst.storage.backing.handle)
                .mode(vk::CopyAccelerationStructureModeKHR::CLONE);
            record(building, dst, layout, |api, command| {
                // SAFETY: source and destination are distinct, sized, and retained until retirement.
                unsafe { api.cmd_copy_acceleration_structure(command, &info) };
                Ok(())
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_is_metal_not_vulkan() {
        assert!(build_flags(0).unwrap() == Flags::PREFER_FAST_TRACE);
        assert!(build_flags(7).unwrap() == Flags::ALLOW_UPDATE | Flags::PREFER_FAST_BUILD);
        assert!(build_flags(8).is_err());
    }

    #[test]
    fn storage_ranges_are_half_open() {
        assert!(overlaps(1024, 512, 1152, 24));
        assert!(overlaps(1000, 520, 512, 512));
        assert!(!overlaps(1024, 512, 1536, 512));
        assert!(!overlaps(1024, 512, 1200, 0));
    }

    #[test]
    fn instance_descriptors_have_exact_tails() {
        assert!(instance_range(128, 0, 64, 2, false).is_ok());
        assert!(instance_range(212, 64, 80, 2, true).is_ok());
        for (len, off, stride, count) in [
            (211, 64, 80, 2),
            (128, 0, 64, 2),
            (256, 4, 80, 2),
            (256, 0, 69, 2),
            (256, 0, 68, 0),
            (u64::MAX, 0, u64::MAX - 3, 3),
        ] {
            assert!(instance_range(len, off, stride, count, true).is_err());
        }
    }

    #[test]
    fn triangle_bounds() {
        assert_eq!(max_vertex(52, 4, 16).unwrap(), 2);
        for (length, offset, stride) in [(12, 13, 12), (12, 1, 12), (64, 0, 0), (64, 0, 14)] {
            assert!(max_vertex(length, offset, stride).is_err());
        }
    }

    #[test]
    fn box_records_stay_in_their_buffer() {
        assert_eq!(records(72, 0, 24, 3, 24).unwrap(), 72);
        assert_eq!(records(80, 8, 32, 2, 24).unwrap(), 56);
        for (length, offset, stride, count) in [
            (71, 0, 24, 3),
            (72, 8, 24, 3),
            (72, 0, 16, 3),
            (72, 0, 24, 0),
            (8, 16, 24, 1),
        ] {
            assert!(records(length, offset, stride, count, 24).is_err());
        }
        assert!(records(u64::MAX, 0, u64::MAX, u32::MAX, 24).is_err());
    }

    fn structure(instances: u32, geometry: Option<vk::GeometryTypeKHR>) -> Layout {
        let boxes = geometry == Some(vk::GeometryTypeKHR::AABBS);
        Layout {
            instances,
            children: vec![],
            flags: Flags::empty(),
            size: 256,
            triangles: (geometry.iter())
                .map(|&ty| (ty, 1, 0, vk::IndexType::NONE_KHR, true))
                .collect(),
            box_offsets: vec![0; usize::from(boxes)],
            unplaced: AtomicBool::new(false),
            below: Below::default(),
            mark: None,
        }
    }

    #[test]
    fn a_launch_program_covers_the_structure_or_says_why_not() {
        use Intersects::{Boxes, InstanceBoxes, Triangles};
        let (ty, boxes_ty) = (vk::GeometryTypeKHR::TRIANGLES, vk::GeometryTypeKHR::AABBS);
        let offsets = |o: &[u32]| Layout {
            triangles: vec![(boxes_ty, 1, 0, vk::IndexType::NONE_KHR, true); o.len()],
            box_offsets: o.to_vec(),
            ..structure(0, None)
        };
        let scene = |boxes, unplaced, unmarked| Layout {
            below: Below { boxes, unplaced, unmarked },
            ..structure(2, None)
        };
        let all = [Triangles, Boxes(1), Boxes(2), InstanceBoxes];
        for (layout, covered) in [
            (offsets(&[0]), [false, true, false, false]),
            (offsets(&[0, 0]), [false, true, false, false]),
            (offsets(&[0, 1]), [false, false, true, false]),
            (offsets(&[1, 0]), [false, false, false, false]),
            (offsets(&[0, 1, 1]), [false, false, false, false]),
            (structure(0, Some(ty)), [false, false, false, false]),
            (scene(false, false, false), [true, false, false, true]),
            (scene(false, false, true), [true, false, false, false]),
            (scene(true, false, false), [false, false, false, true]),
            (scene(true, true, false), [false, false, false, false]),
            (scene(true, false, true), [false, false, false, false]),
        ] {
            assert_eq!(all.map(|launch| check_launch(launch, &layout).is_ok()), covered,
                       "{:?} {:?}", layout.box_offsets, layout.below);
        }
        assert!(check_launch(InstanceBoxes, &scene(true, true, false)).unwrap_err().contains("table offsets"));
        assert!(check_launch(InstanceBoxes, &scene(true, false, true)).unwrap_err().contains("non-opaque"));
        // What the instance pass learns of a structure: triangles, and whether some ask a function.
        assert_eq!([structure(0, Some(boxes_ty)).kind(), structure(0, Some(ty)).kind()], [0, 1]);
        let mixed = [true, false].map(|opaque| (ty, 1, 0, vk::IndexType::NONE_KHR, opaque)).to_vec();
        assert_eq!(Layout { triangles: mixed, ..structure(0, None) }.kind(), 3);
        // A refit keeps its offsets.
        assert!(offsets(&[0, 2]).compatible(&offsets(&[0, 2])));
        assert!(!offsets(&[0, 2]).compatible(&offsets(&[0, 1])));
    }

    /// The kinds of structure a kernel traces, at one buffer index and at two.
    #[test]
    fn a_kernel_traces_the_kind_of_structure_it_was_compiled_for() {
        let triangles = structure(0, Some(vk::GeometryTypeKHR::TRIANGLES));
        let boxes = structure(0, Some(vk::GeometryTypeKHR::AABBS));
        let scene = structure(2, None);
        // An instance structure over boxes has no geometry of its own.
        let box_scene = Layout { below: Below { boxes: true, ..Below::default() }, ..structure(1, None) };
        let check = |instancing, bound: &[(u32, &Layout)]| check_kinds(instancing, bound.iter().copied());
        let kind = |slot, instances| Err(Refusal::AccelerationStructureKind { slot, instances });

        for (layout, primitive, instance) in [
            (&triangles, Ok(()), kind(7, false)),
            (&boxes, Ok(()), kind(7, false)),
            (&scene, kind(7, true), Ok(())),
            (&box_scene, kind(7, true), Ok(())),
        ] {
            assert_eq!(check(false, &[(7, layout)]), primitive);
            assert_eq!(check(true, &[(7, layout)]), instance);
        }
        // No structure at a buffer index: none, or one in an argument buffer.
        assert_eq!(check(false, &[]), Ok(()));
        assert_eq!(check(true, &[]), Ok(()));
        // Every index counts for a kernel without instancing.
        assert_eq!(check(false, &[(0, &triangles), (3, &boxes)]), Ok(()));
        assert_eq!(check(false, &[(0, &triangles), (3, &scene)]), kind(3, true));
        assert_eq!(check(false, &[(3, &scene), (0, &triangles)]), kind(3, true));
        // One with an instance level may trace triangles beside instances, never boxes.
        for pair in [[(0, &triangles), (3, &scene)], [(3, &scene), (0, &triangles)]] {
            assert_eq!(check(true, &pair), Ok(()));
        }
        for pair in [[(0, &boxes), (3, &scene)], [(3, &scene), (0, &boxes)]] {
            assert_eq!(check(true, &pair), kind(0, false));
        }
        assert_eq!(check(true, &[(2, &triangles), (5, &triangles)]), kind(2, false));
    }

    #[test]
    fn a_structure_of_the_wrong_kind_is_refused_by_name() {
        for (instances, said) in [
            (
                true,
                "an instance acceleration structure is bound at buffer index 4, and the kernel's rays \
                 trace primitive acceleration structures",
            ),
            (
                false,
                "a primitive acceleration structure is bound at buffer index 4, and the kernel's rays \
                 trace instance acceleration structures",
            ),
        ] {
            let error = Error::Refused(Refusal::AccelerationStructureKind { slot: 4, instances });
            assert!(error.to_string().contains(said), "{error}");
        }
    }

    #[test]
    fn scratch_uses_absolute_address_and_checks_tail() {
        assert_eq!(scratch_address(0x1001, 511, 3, 256, 256).unwrap(), 0x1100);
        assert!(scratch_address(0x1001, 510, 3, 256, 256).is_err());
        assert!(scratch_address(0x1001, 511, u64::MAX, 256, 256).is_err());
    }
}
