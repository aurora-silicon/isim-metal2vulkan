//! Sparse residency: the textures and buffers of Metal's sparse heaps and placement sparse
//! resources, whose tiles the consumer maps to the pages of sparse memory.
//!
//! A sparse texture is an image of sparse residency ([`Device::new_sparse_texture`]) and a sparse
//! buffer a buffer of sparse residency in a block of its own ([`Device::new_sparse_block`]), each
//! bound to nothing at its make. Sparse memory ([`Device::new_sparse_memory`]) is one allocation of
//! the Private type, which [`Device::bind_sparse`] binds tiles of those resources to, or unbinds
//! them from. What a texel no memory backs reads is the device's: zero, and writes dropped, where
//! it reports `residencyNonResidentStrict` ([`SparseSupport::non_resident_strict`]).
//!
//! A bind changes what every later command reads: [`Device::bind_sparse`] has the work committed
//! before it that can run submitted, waits, under the queue's lock, until every submission made
//! before it completed, binds, and waits for the bind, so the next submission sees it. Work held at
//! an event nobody has signalled is submitted after the bind and reads what it bound: the signal
//! may be the consumer's to give after this call. That work, as work not committed yet, is the
//! consumer's to wait for first where it must read what was bound before.

use crate::buffer::sparse_range;
use crate::counters::{Gauge, Metric};
use crate::device::{lock, Core, Device};
use crate::error::{Error, Gap};
use crate::memory::{self, MemoryClass};
use crate::texture::sparse_image;
use crate::Refusal;
use crate::{Block, Buffer, Texture, TextureDescriptor, TextureType};
use ash::vk;
use std::sync::Arc;

/// What the device's sparse residency offers ([`Device::sparse_support`]): the features device
/// creation enabled (`floor::SPARSE_RESOURCES`) and the device's residency property.
///
/// No Metal counterpart: Metal states its own as `MTLDevice`'s sparse tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseSupport {
    /// `sparseResidencyBuffer`: sparse buffers ([`Device::new_sparse_block`]).
    pub buffer: bool,
    /// `sparseResidencyImage2D`: sparse 2D, 2D array and cube textures of one sample.
    pub image_2d: bool,
    /// `sparseResidencyImage3D`: sparse 3D textures.
    pub image_3d: bool,
    /// `sparseResidency2Samples`: sparse 2D textures of 2 samples.
    pub samples_2: bool,
    /// `sparseResidency4Samples`: sparse 2D textures of 4 samples.
    pub samples_4: bool,
    /// `sparseResidencyAliased`: memory bound to two tiles at once, of one resource or two.
    /// Every sparse resource is made sparse aliased where it holds.
    pub aliased: bool,
    /// `shaderResourceResidency`: a function's residency queries.
    pub shader_residency: bool,
    /// `residencyNonResidentStrict`: a texel or byte no memory backs reads zero, and writes to it
    /// are dropped. Elsewhere what it reads is undefined.
    pub non_resident_strict: bool,
}

impl SparseSupport {
    /// The support of a device made with `features`, whose residency property is `strict`; `None`
    /// where device creation did not enable the sparse binding.
    pub(crate) fn of(features: &vk::PhysicalDeviceFeatures, strict: bool) -> Option<SparseSupport> {
        let on = |feature: vk::Bool32| feature == vk::TRUE;
        on(features.sparse_binding).then_some(SparseSupport {
            buffer: on(features.sparse_residency_buffer),
            image_2d: on(features.sparse_residency_image2_d),
            image_3d: on(features.sparse_residency_image3_d),
            samples_2: on(features.sparse_residency2_samples),
            samples_4: on(features.sparse_residency4_samples),
            aliased: on(features.sparse_residency_aliased),
            shader_residency: on(features.shader_resource_residency),
            non_resident_strict: strict,
        })
    }
}

/// The device's sparse layout of a sparse texture's image ([`Device::new_sparse_texture`]): its
/// colour aspect's `VkSparseImageMemoryRequirements` and its memory requirements.
///
/// No Metal counterpart: Metal states a texture's tile size and mip tail from its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseLayout {
    /// The texels of one sparse block (`imageGranularity`): width, height, depth.
    pub granularity: [u32; 3],
    /// `VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT`: one mip tail for every layer.
    pub single_mip_tail: bool,
    /// `VK_SPARSE_IMAGE_FORMAT_ALIGNED_MIP_SIZE_BIT`.
    pub aligned_mip_size: bool,
    /// `VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT`.
    pub nonstandard: bool,
    /// `imageMipTailFirstLod`: the first level of the mip tail; the image's level count where it
    /// has none.
    pub mip_tail_first_lod: u32,
    /// `imageMipTailSize`: the bytes of the mip tail (of each layer's, without the single tail).
    pub mip_tail_size: u64,
    /// `imageMipTailOffset`: the mip tail's opaque offset, which [`SparseBind::Tail`] binds from.
    pub mip_tail_offset: u64,
    /// `imageMipTailStride`: from one layer's tail to the next's, without the single tail.
    pub mip_tail_stride: u64,
    /// The bytes of one sparse block: the image's memory alignment.
    pub block_bytes: u64,
}

/// Memory sparse resources' tiles bind to ([`Device::bind_sparse`]): one allocation of the Private
/// type. A handle holds it; it is freed once the last handle goes, after the device idles.
///
/// No Metal counterpart: the memory of a sparse or placement heap.
#[derive(Clone)]
pub struct SparseMemory {
    inner: Arc<Allocation>,
}

struct Allocation {
    core: Arc<Core>,
    memory: vk::DeviceMemory,
    len: u64,
}

impl SparseMemory {
    /// Its bytes.
    pub fn bytes(&self) -> u64 {
        self.inner.len
    }

    /// Whether it is the same allocation as `other`.
    pub fn same(&self, other: &SparseMemory) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // A resource bound to it may still be in use: freed once the device idles. A bind the
        // consumer did not undo keeps no reference that a later command follows to it, as every
        // such resource's tiles are the consumer's to unbind before their memory goes.
        self.core.wait_idle();
        // SAFETY: the device is idle, so no work uses the memory.
        unsafe { memory::free(&self.core.device, self.memory) };
        self.core.counters.fall(Gauge::Blocks);
    }
}

/// One tile range [`Device::bind_sparse`] binds, to `memory` at its byte offset, or unbinds
/// (`memory` `None`).
pub enum SparseBind<'a> {
    /// The texels of `texture`'s `level` and `layer` from `offset` (texels), of `extent`
    /// (texels): a whole number of the device's binding units, the level's edge closing the last.
    Texels {
        /// A sparse texture ([`Device::new_sparse_texture`]).
        texture: &'a Texture,
        /// Its level.
        level: u32,
        /// Its layer (a cube's face, an array's slice).
        layer: u32,
        /// The first texel: x, y, z.
        offset: [u32; 3],
        /// The texels: width, height, depth.
        extent: [u32; 3],
        /// The memory and its byte the first unit binds to; `None` to unbind.
        memory: Option<(&'a SparseMemory, u64)>,
    },
    /// `size` bytes of `texture`'s mip tail from the opaque `offset`
    /// ([`SparseLayout::mip_tail_offset`] plus a layer's stride and the bytes into its tail).
    Tail {
        /// A sparse texture ([`Device::new_sparse_texture`]).
        texture: &'a Texture,
        /// The opaque offset of the first byte.
        offset: u64,
        /// The bytes.
        size: u64,
        /// The memory and its byte the first byte binds to; `None` to unbind.
        memory: Option<(&'a SparseMemory, u64)>,
    },
    /// `size` bytes of `buffer`, a buffer of a sparse block, from its byte `offset`.
    Buffer {
        /// A buffer of a sparse block ([`Device::new_sparse_block`]).
        buffer: &'a Buffer,
        /// The buffer's first byte bound.
        offset: u64,
        /// The bytes.
        size: u64,
        /// The memory and its byte the first byte binds to; `None` to unbind.
        memory: Option<(&'a SparseMemory, u64)>,
    },
}

impl Device {
    /// What the device's sparse residency offers; `None` where device creation did not enable the
    /// sparse binding (`floor::SPARSE_RESOURCES`): its queue family binds no sparse memory, or the
    /// device reports no `sparseBinding`.
    pub fn sparse_support(&self) -> Option<SparseSupport> {
        self.core().sparse
    }

    /// Sparse memory of `len` bytes, in the Private type: what a sparse or placement heap's pages
    /// are. Its contents are undefined until written.
    ///
    /// Err: [`Gap::SparseResource`] on a device without the sparse binding; [`Error::Limit`] at
    /// the device's allocation count; [`Error::Vulkan`] where the allocation fails.
    pub fn new_sparse_memory(&self, len: u64) -> Result<SparseMemory, Error> {
        let core = self.core();
        if core.sparse.is_none() {
            return Err(Error::Unsupported(Gap::SparseResource {
                pixel_format: None,
            }));
        }
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(core.memory_type(MemoryClass::Private))
            .push_next(&mut flags);
        // SAFETY: an allocation of the Private type, which every buffer of the floor's usage
        // takes.
        let memory = unsafe {
            memory::allocate(
                &core.device,
                &core.counters,
                core.max_allocations,
                &info,
                None,
            )
        }?;
        Ok(SparseMemory {
            inner: Arc::new(Allocation {
                core: Arc::clone(core),
                memory,
                len,
            }),
        })
    }

    /// A sparse texture of `descriptor` at `index`, as [`Device::new_texture`] makes one, but for
    /// its image: of sparse residency (and sparse aliased where the device offers it), bound to
    /// nothing, so every texel reads as one no memory backs until [`Device::bind_sparse`] binds
    /// its tile; with the device's layout of the image. Its contents are not cleared.
    ///
    /// Err: as [`Device::new_texture`]; [`Gap::SparseResource`] for a texture whose kind the
    /// device has no sparse residency for (2D, 2D array and cube textures need
    /// `sparseResidencyImage2D`, 3D ones `sparseResidencyImage3D`, multisampled ones that too and
    /// their sample count's), a format and usage its sparse image query answers nothing for, a
    /// format of two planes or of depth or stencil, or an image that does not take the Private
    /// memory type.
    pub fn new_sparse_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
    ) -> Result<(Texture, SparseLayout), Error> {
        let core = self.core();
        let gap = || {
            Error::Unsupported(Gap::SparseResource {
                pixel_format: Some(descriptor.pixel_format),
            })
        };
        let support = core.sparse.ok_or_else(gap)?;
        let kind = match descriptor.texture_type {
            TextureType::Type2D
            | TextureType::Type2DArray
            | TextureType::Cube
            | TextureType::CubeArray => support.image_2d,
            TextureType::Type2DMultisample | TextureType::Type2DMultisampleArray => {
                support.image_2d
                    && match descriptor.sample_count {
                        2 => support.samples_2,
                        4 => support.samples_4,
                        _ => false,
                    }
            }
            TextureType::Type3D => support.image_3d,
            _ => false,
        };
        if !kind {
            return Err(gap());
        }
        let (texture, image) = self.sparse_texture(descriptor, index, support.aliased)?;
        let device = &core.device;
        // SAFETY: the image is the device's.
        let needs = unsafe { device.get_image_memory_requirements(image) };
        // SAFETY: as above; the image is sparse.
        let sparse = unsafe { device.get_image_sparse_memory_requirements(image) };
        let private = 1 << core.memory_type(MemoryClass::Private);
        let color = (sparse.iter())
            .find(|r| r.format_properties.aspect_mask == vk::ImageAspectFlags::COLOR)
            .filter(|_| needs.memory_type_bits & private != 0)
            .ok_or_else(gap)?;
        let properties = &color.format_properties;
        let flags = properties.flags;
        let g = properties.image_granularity;
        let layout = SparseLayout {
            granularity: [g.width, g.height, g.depth],
            single_mip_tail: flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL),
            aligned_mip_size: flags.contains(vk::SparseImageFormatFlags::ALIGNED_MIP_SIZE),
            nonstandard: flags.contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE),
            mip_tail_first_lod: color.image_mip_tail_first_lod,
            mip_tail_size: color.image_mip_tail_size,
            mip_tail_offset: color.image_mip_tail_offset,
            mip_tail_stride: color.image_mip_tail_stride,
            block_bytes: needs.alignment,
        };
        Ok((texture, layout))
    }

    /// A block of `len` bytes over a sparse buffer of the floor's usage (and sparse aliased where
    /// the device offers it), bound to nothing: Private, never mapped, at the buffer's device
    /// address. Buffers placed in it ([`Device::new_buffer`]) read as bytes no memory backs until
    /// [`Device::bind_sparse`] binds their tiles; with the bytes of one tile the device binds, the
    /// buffer's memory alignment.
    ///
    /// Err: [`Gap::SparseResource`] on a device without sparse buffers, or for a buffer that does
    /// not take the Private memory type; [`Error::Limit`] where the block numbers run out;
    /// [`Error::Vulkan`] where the buffer cannot be made.
    pub fn new_sparse_block(&self, len: u64) -> Result<(Block, u64), Error> {
        let core = self.core();
        let gap = || Error::Unsupported(Gap::SparseResource { pixel_format: None });
        let support = core
            .sparse
            .filter(|support| support.buffer)
            .ok_or_else(gap)?;
        let mut flags =
            vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        if support.aliased {
            flags |= vk::BufferCreateFlags::SPARSE_ALIASED;
        }
        let info = vk::BufferCreateInfo::default()
            .flags(flags)
            .size(len)
            .usage(crate::floor::BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let device = &core.device;
        // SAFETY: the device was made with the sparse binding and sparse buffers.
        let buffer = unsafe { device.create_buffer(&info, None) }
            .map_err(Error::vulkan("vkCreateBuffer"))?;
        // SAFETY: the buffer is live.
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let private = 1 << core.memory_type(MemoryClass::Private);
        let numbers = match core.pool.own_numbers() {
            Ok(numbers) if needs.memory_type_bits & private != 0 => numbers,
            made => {
                // SAFETY: nothing uses or binds the buffer.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(made.err().unwrap_or_else(gap));
            }
        };
        let block = memory::residency_block(core, buffer, len, numbers);
        let info = block.memory.info();
        Ok((
            crate::block::Block::claim(core, info, block),
            needs.alignment,
        ))
    }

    /// Binds each of `binds` to its memory, or unbinds it, by one `vkQueueBindSparse` on the
    /// runtime's queue: after every command buffer committed before it that can run and every
    /// upload recorded before it (a CPU write of a texture's bytes) completed, as a Metal mapping
    /// change lands after the work before it, then under the queue's lock, and waited for, so the
    /// next submission reads what it bound. It waits for no command buffer held at an event's value
    /// neither set nor promised by a submitted signal, nor for one behind it on its queue: they go
    /// after the bind. Counted in
    /// [`Metrics::sparse_binds`](crate::Metrics::sparse_binds).
    ///
    /// Err: [`Refusal::OtherDevice`] for a resource or memory of another device, or one that is
    /// not sparse; [`Refusal::InScheduledHandler`] in a scheduled handler and
    /// [`Refusal::WaitOnOwnThread`] in a completed handler while a command buffer is in flight;
    /// [`Error::Quiesced`] after [`Device::quiesce`]; [`Error::Vulkan`] where the bind fails or
    /// the device was lost while it waited.
    pub fn bind_sparse(&self, binds: &[SparseBind<'_>]) -> Result<(), Error> {
        let core = self.core();
        let other = || Error::Refused(Refusal::OtherDevice);
        let memory_of = |memory: Option<(&SparseMemory, u64)>| match memory {
            None => Ok((vk::DeviceMemory::null(), 0)),
            Some((memory, offset)) if Arc::ptr_eq(&memory.inner.core, core) => {
                Ok((memory.inner.memory, offset))
            }
            Some(_) => Err(other()),
        };
        let mut buffers: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        let mut tails: Vec<(vk::Image, Vec<vk::SparseMemoryBind>)> = Vec::new();
        let mut texels: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)> = Vec::new();
        fn push<K: PartialEq, B>(list: &mut Vec<(K, Vec<B>)>, key: K, bind: B) {
            match list.iter_mut().find(|(k, _)| *k == key) {
                Some((_, binds)) => binds.push(bind),
                None => list.push((key, vec![bind])),
            }
        }
        for bind in binds {
            match *bind {
                SparseBind::Texels {
                    texture,
                    level,
                    layer,
                    offset,
                    extent,
                    memory,
                } => {
                    let image = sparse_image(texture, core).ok_or_else(other)?;
                    let (memory, memory_offset) = memory_of(memory)?;
                    let bind = vk::SparseImageMemoryBind::default()
                        .subresource(vk::ImageSubresource {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level,
                            array_layer: layer,
                        })
                        .offset(vk::Offset3D {
                            x: offset[0] as i32,
                            y: offset[1] as i32,
                            z: offset[2] as i32,
                        })
                        .extent(vk::Extent3D {
                            width: extent[0],
                            height: extent[1],
                            depth: extent[2],
                        })
                        .memory(memory)
                        .memory_offset(memory_offset);
                    push(&mut texels, image, bind);
                }
                SparseBind::Tail {
                    texture,
                    offset,
                    size,
                    memory,
                } => {
                    let image = sparse_image(texture, core).ok_or_else(other)?;
                    let (memory, memory_offset) = memory_of(memory)?;
                    let bind = vk::SparseMemoryBind::default()
                        .resource_offset(offset)
                        .size(size)
                        .memory(memory)
                        .memory_offset(memory_offset);
                    push(&mut tails, image, bind);
                }
                SparseBind::Buffer {
                    buffer,
                    offset,
                    size,
                    memory,
                } => {
                    let (buffer, at) = sparse_range(buffer, core, offset).ok_or_else(other)?;
                    let (memory, memory_offset) = memory_of(memory)?;
                    let bind = vk::SparseMemoryBind::default()
                        .resource_offset(at)
                        .size(size)
                        .memory(memory)
                        .memory_offset(memory_offset);
                    push(&mut buffers, buffer, bind);
                }
            }
        }
        if binds.is_empty() {
            return Ok(());
        }
        crate::command::not_in_scheduled_handler()?;
        if crate::device::on_completion_thread(core) && core.pool.in_flight() > 0 {
            return Err(Error::Refused(Refusal::WaitOnOwnThread));
        }
        if core.closed() {
            return Err(Error::Quiesced);
        }
        // Everything committed that can run and every upload recorded is submitted first, and
        // completes below: a bind is ordered against no command buffer.
        let uploads = core.work.flush();
        core.work.send_ready();
        core.done.wait(core, uploads)?;
        let buffer_binds: Vec<_> = (buffers.iter())
            .map(|(buffer, binds)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*buffer)
                    .binds(binds)
            })
            .collect();
        let tail_binds: Vec<_> = (tails.iter())
            .map(|(image, binds)| {
                vk::SparseImageOpaqueMemoryBindInfo::default()
                    .image(*image)
                    .binds(binds)
            })
            .collect();
        let texel_binds: Vec<_> = (texels.iter())
            .map(|(image, binds)| {
                vk::SparseImageMemoryBindInfo::default()
                    .image(*image)
                    .binds(binds)
            })
            .collect();
        let info = vk::BindSparseInfo::default()
            .buffer_binds(&buffer_binds)
            .image_opaque_binds(&tail_binds)
            .image_binds(&texel_binds);
        let device = &core.device;
        // SAFETY: the device is live.
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(Error::vulkan("vkCreateFence"))?;
        let queue = lock(&core.queue);
        // Every submission made so far completes first: a bind is ordered against no command
        // buffer, and the work before it reads what was bound before.
        // SAFETY: the queue is held.
        crate::complete::wait_through(core, || unsafe { device.queue_wait_idle(*queue) });
        core.counters.count(Metric::SparseBinds);
        // SAFETY: each resource is a sparse one of the device, each bind lies in it, and its
        // memory is the device's, of the Private type, which each takes; the queue's family binds
        // sparse memory (`floor::SPARSE_RESOURCES`) and the queue is held.
        let bound = unsafe { device.queue_bind_sparse(*queue, &[info], fence) }
            .map_err(Error::vulkan("vkQueueBindSparse"));
        if bound.is_ok() {
            // SAFETY: the fence is live and was submitted with the bind.
            crate::complete::wait_through(core, || unsafe {
                device.wait_for_fences(&[fence], true, u64::MAX)
            });
        }
        drop(queue);
        // SAFETY: the bind completed, or was never submitted.
        unsafe { device.destroy_fence(fence, None) };
        bound
    }
}
