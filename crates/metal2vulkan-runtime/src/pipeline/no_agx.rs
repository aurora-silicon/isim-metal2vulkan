//! `pipeline::agx` off unix, where there is no native AGX path: Apple-compiled kernels reach the
//! GPU only through a private ICD that a unix loader holds (`dlopen`), so no kernel here is
//! native. A native state refuses as one without the ICD does, and every kernel is a
//! translation's.

use super::*;

/// The interface slot of Apple's indirect-command-buffer table, as `pipeline::agx` has it. Off
/// unix no table is ever set ([`icb_table`]), so no dispatch reads it.
pub(crate) const ICB_TABLE_SLOT: u32 = 49;

/// The bytes of that table a kernel may read by itself, as `pipeline::agx` has them.
pub(crate) const ICB_TABLE_BYTES: u64 = 16;

/// Sets the address every kernel that encodes indirect command buffers reads its object table
/// from. Only native kernels read it, and off unix none is native, so the address is not kept.
pub fn set_icb_table(_: u64) {}

/// The table's address: 0 off unix, as before an embedder sets one ([`set_icb_table`]).
pub(crate) fn icb_table() -> u64 {
    0
}

/// The side of the imageblock Borealis lays out for an Apple-compiled kernel, as `pipeline::agx`
/// has it. Only a native kernel is checked against it, and off unix there is none.
pub(crate) const NATIVE_IMAGEBLOCK_SIDE: u32 = 32;

/// A native kernel's recipe and code: none off unix.
pub(super) enum Native {}

impl Native {
    pub(super) fn stores_imageblock_slices(&self) -> bool {
        match *self {}
    }

    pub(super) fn lays_out_tiles(&self) -> bool {
        match *self {}
    }

    pub(super) fn make(
        &self,
        _: &Core,
        _: [u32; 3],
        _: &[u32],
        _: [u32; 2],
    ) -> Result<vk::Pipeline, Error> {
        match *self {}
    }

    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(super) fn bytes(&self) -> u64 {
        match *self {}
    }
}

/// No private ICD off unix, so no heaps to attach: as `pipeline::agx`'s does without the ICD.
pub(crate) fn metal_heaps(_: &ash::Device, _: vk::DescriptorSet) {}

pub(crate) fn address_range(_: &ash::Device, _: u32) {}

/// The private ICD's accept text (`isim_recipe_accept`): `None` off unix, where there is no
/// private ICD.
pub fn accept_text() -> Option<&'static [u8]> {
    None
}

/// Starts a kernel's live compile before its pipeline asks for it: off unix no device is native,
/// so none starts, and this is `false`.
pub fn compute_ahead(_: &[u8]) -> bool {
    false
}

impl ComputePipelineState {
    /// The device address of each linked function of a native kernel: `None` off unix, where no
    /// state is native.
    pub fn native_function_addresses(&self) -> Option<&[u64]> {
        None
    }
}

/// An exact-grid dispatch is a native kernel's alone (`Kernel::is_native`).
pub(crate) fn dispatch_threads(_: vk::CommandBuffer, _: [u32; 3]) {
    unreachable!("an exact-grid dispatch is a native kernel's, and off unix there is none")
}

/// A native kernel's state: refused off unix, as without the private ICD.
pub(super) fn state(
    _: &Arc<Core>,
    _: &ComputePipelineDescriptor,
    _: Option<&[u8]>,
    _: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<ComputePipelineState, Error> {
    Err(Error::Vulkan {
        call: "native AGX compute pipeline",
        result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
    })
}
