//! No Metal counterpart: a Vulkan 1.2 device's Vulkan 1.3 commands.
//!
//! The floor takes a Vulkan 1.2 device whose Vulkan 1.3 features its promoted extensions report
//! (`floor::PROMOTED`), such as Mesa's Dozen, Vulkan on Direct3D 12 and WSL 2's driver. Such a
//! device answers no Vulkan 1.3 command by its core name: `vkGetDeviceProcAddr` gives each only by
//! its extension's (`vkCmdPipelineBarrier2KHR`, `vkCmdBeginRenderingKHR`, ...). [`reload`] loads
//! the device's commands again, each by its core name, else by the name of the KHR, else the EXT
//! it was promoted from, so every caller keeps calling the core command.
//!
//! Two commands of `VK_KHR_maintenance4` the runtime asks without the feature, and a device may
//! list no such extension: `vkGetDeviceBufferMemoryRequirements` and
//! `vkGetDeviceImageMemoryRequirements`. Where the device answers neither name, the runtime
//! answers them itself as Vulkan 1.0 does: it makes the buffer or image the question describes,
//! asks its requirements (`vkGet*MemoryRequirements2`, with the question's chain) and destroys it.
//! A command the device has no name for and the runtime no answer to stays unloaded; ash's stub
//! panics, naming it, where it is called.

use ash::vk;
use std::ffi::{c_void, CStr, CString};
use std::sync::atomic::{AtomicPtr, Ordering};

/// The instance's `vkGetDeviceProcAddr`, through which the runtime's own answers reach the device
/// that asks ([`reload`] stores it; the loader's trampoline answers for every device it made).
static GET_DEVICE_PROC_ADDR: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// `device`'s commands loaded again: each by its core name, else its KHR's, else its EXT's, else
/// the runtime's own answer ([`get_device_buffer_memory_requirements`],
/// [`get_device_image_memory_requirements`]).
///
/// # Safety
///
/// `device` was made from `instance`, and nothing else holds its command table.
pub(crate) unsafe fn reload(instance: &ash::Instance, device: &ash::Device) -> ash::Device {
    let handle = device.handle();
    // SAFETY: the caller's contract; every pointer `command_of` gives is the device's command of
    // that name, one of its promoted extensions' of the same signature, or the runtime's own of
    // that signature.
    unsafe { ash::Device::load_with(|name| command_of(instance, handle, name), handle) }
}

/// `device`'s command `name` as [`reload`] loads it: by its core name, else its KHR's, else its
/// EXT's, else the runtime's own answer; null where there is none. A wrapper that loads a Vulkan
/// 1.2 device's commands again by name (`tests::layouts`) finds them here.
///
/// # Safety
///
/// `device` was made from `instance`, and `name` is a device command's name.
pub(crate) unsafe fn command_of(
    instance: &ash::Instance,
    device: vk::Device,
    name: &CStr,
) -> *const c_void {
    let get = instance.fp_v1_0().get_device_proc_addr;
    GET_DEVICE_PROC_ADDR.store(get as *mut c_void, Ordering::Release);
    let find = |name: &CStr| -> *const c_void {
        // SAFETY: the caller's contract; `name` is a command's name, nul-terminated.
        unsafe { get(device, name.as_ptr()) }.map_or(std::ptr::null(), |f| f as *const c_void)
    };
    let core = find(name);
    if !core.is_null() {
        return core;
    }
    for suffix in [&b"KHR"[..], b"EXT"] {
        let promoted =
            CString::new([name.to_bytes(), suffix].concat()).expect("a command name holds no nul");
        let found = find(&promoted);
        if !found.is_null() {
            return found;
        }
    }
    match name.to_bytes() {
        b"vkGetDeviceBufferMemoryRequirements" => {
            get_device_buffer_memory_requirements as *const c_void
        }
        b"vkGetDeviceImageMemoryRequirements" => {
            get_device_image_memory_requirements as *const c_void
        }
        _ => std::ptr::null(),
    }
}

/// `device`'s command `name`, through the stored `vkGetDeviceProcAddr`.
///
/// # Safety
///
/// [`reload`] stored the instance's `vkGetDeviceProcAddr`, `device` is one of its devices, and `F`
/// is the command's function pointer type.
unsafe fn command<F: Copy>(device: vk::Device, name: &CStr) -> F {
    let get = GET_DEVICE_PROC_ADDR.load(Ordering::Acquire);
    assert!(
        !get.is_null(),
        "vk12::reload stores vkGetDeviceProcAddr first"
    );
    // SAFETY: the caller's contract: the stored pointer is a `PFN_vkGetDeviceProcAddr`.
    let get: vk::PFN_vkGetDeviceProcAddr = unsafe { std::mem::transmute(get) };
    // SAFETY: the caller's contract; a Vulkan 1.0 or 1.1 core command every device has.
    let found = unsafe { get(device, name.as_ptr()) }
        .unwrap_or_else(|| panic!("the device answers no {}", name.to_string_lossy()));
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of_val(&found));
    // SAFETY: the caller's contract: `F` is the command's type.
    unsafe { std::mem::transmute_copy(&found) }
}

/// The runtime's `vkGetDeviceBufferMemoryRequirements`: the requirements of a buffer made of the
/// question's create info, asked of that buffer with `out`'s chain and destroyed. A buffer the
/// device does not make answers no memory type.
unsafe extern "system" fn get_device_buffer_memory_requirements(
    device: vk::Device,
    info: *const vk::DeviceBufferMemoryRequirements<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    // SAFETY: Vulkan's contract for the command: `info` and `out` are valid, `device` is a device
    // `reload` loaded, and the commands are Vulkan 1.0's and 1.1's of those types.
    unsafe {
        let create: vk::PFN_vkCreateBuffer = command(device, c"vkCreateBuffer");
        let requirements: vk::PFN_vkGetBufferMemoryRequirements2 =
            command(device, c"vkGetBufferMemoryRequirements2");
        let destroy: vk::PFN_vkDestroyBuffer = command(device, c"vkDestroyBuffer");
        let mut buffer = vk::Buffer::null();
        if create(device, (*info).p_create_info, std::ptr::null(), &mut buffer)
            != vk::Result::SUCCESS
        {
            (*out).memory_requirements = vk::MemoryRequirements::default();
            return;
        }
        let question = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        requirements(device, &question, out);
        destroy(device, buffer, std::ptr::null());
    }
}

/// The runtime's `vkGetDeviceImageMemoryRequirements`: the requirements of an image made of the
/// question's create info, of its plane where the question names one, asked of that image with
/// `out`'s chain and destroyed. An image the device does not make answers no memory type.
unsafe extern "system" fn get_device_image_memory_requirements(
    device: vk::Device,
    info: *const vk::DeviceImageMemoryRequirements<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    // SAFETY: as for the buffers'.
    unsafe {
        let create: vk::PFN_vkCreateImage = command(device, c"vkCreateImage");
        let requirements: vk::PFN_vkGetImageMemoryRequirements2 =
            command(device, c"vkGetImageMemoryRequirements2");
        let destroy: vk::PFN_vkDestroyImage = command(device, c"vkDestroyImage");
        let mut image = vk::Image::null();
        if create(device, (*info).p_create_info, std::ptr::null(), &mut image)
            != vk::Result::SUCCESS
        {
            (*out).memory_requirements = vk::MemoryRequirements::default();
            return;
        }
        let mut plane =
            vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect((*info).plane_aspect);
        let mut question = vk::ImageMemoryRequirementsInfo2::default().image(image);
        // A plane is named only of a disjoint image, as the question names one.
        if !(*info).plane_aspect.is_empty() {
            question = question.push_next(&mut plane);
        }
        requirements(device, &question, out);
        destroy(device, image, std::ptr::null());
    }
}
