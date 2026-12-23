//! `render::agx` off unix, where there is no native AGX path: Apple-compiled programs reach the
//! GPU only through a private ICD that a unix loader holds (`dlopen`), so no content here is
//! native. Each load is [`Unmade::NoReply`], which the caller refuses by name (`missing_native`), and the
//! types a native content would carry are empty, so no native draw is ever recorded.

use super::*;

/// A native content's compiled stages: none off unix.
pub(super) enum Native {}

impl Native {
    pub(super) fn pipeline(
        &self,
        _: vk::Device,
        _: &vk::GraphicsPipelineCreateInfo<'_>,
    ) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
        match *self {}
    }

    pub(super) fn grid_ok(&self, _: vk::Device, _: [u32; 3]) -> Option<bool> {
        match *self {}
    }

    pub(super) fn holds_object_memory(&self, _: &ObjectMemory) -> bool {
        match *self {}
    }

    pub(super) fn patches(&self) -> Option<Patches> {
        match *self {}
    }

    pub(super) fn tile(&self) -> Option<Tile> {
        match *self {}
    }

    pub(super) fn release(&self, _: vk::Device) {
        match *self {}
    }
}

/// A native tile function's dispatch: none off unix.
#[derive(Clone, Copy)]
pub(crate) enum Tile {}

/// A tile function's threadgroup memory arguments, by Metal index: length and offset.
pub(crate) type TileArguments = [[u32; 2]; 31];

/// The lengths of the threadgroup memory arguments set for object functions, by Metal index.
pub(crate) type ObjectMemory = [u32; 31];

impl Tile {
    /// # Safety
    ///
    /// None needed: there is no tile to record.
    pub(crate) unsafe fn record(
        &self,
        _: vk::CommandBuffer,
        _: [u32; 2],
        _: [u32; 2],
        _: Option<&TileArguments>,
    ) -> vk::Result {
        match *self {}
    }

    /// # Safety
    ///
    /// None needed: there is no tile to record.
    pub(crate) unsafe fn why(
        &self,
        _: vk::CommandBuffer,
        _: [u32; 2],
        _: [u32; 2],
        _: vk::Result,
    ) -> Option<&'static str> {
        match *self {}
    }
}

/// A native post-tessellation content's patch draw: none off unix.
#[derive(Clone, Copy)]
pub(crate) enum Patches {}

impl Patches {
    /// # Safety
    ///
    /// None needed: there are no patches to record.
    pub(crate) unsafe fn record(&self, _: vk::CommandBuffer, _: &PatchCall) -> vk::Result {
        match *self {}
    }
}

/// One patch draw's own values, which the encoder gathers for [`Patches::record`] as it does on
/// unix.
#[allow(dead_code, reason = "off unix there are no patches to record them for")]
pub(crate) struct PatchCall {
    pub(crate) scale: f32,
    pub(crate) factors: (vk::Buffer, u64, u32),
    pub(crate) control_points: u32,
    pub(crate) patches: [u32; 2],
    pub(crate) instances: [u32; 2],
}

impl RenderPipelineState {
    /// The device address of each linked function of a native pipeline's fragment function:
    /// `None` off unix, where no state is native.
    pub fn native_fragment_functions(&self) -> Option<&[u64]> {
        None
    }
}

/// No native content off unix.
pub(super) fn refusal(_: &[u8]) -> Option<Arc<str>> {
    None
}

pub(super) fn load(
    _: &Arc<Core>,
    _: &RenderPipelineDescriptor,
    _: Hash256,
    _: Option<&[u8]>,
) -> Result<RenderCompiled, Unmade> {
    Err(Unmade::NoReply)
}

/// Why a pipeline has no native content (agx/mesh.rs has the words); only the first is made here.
#[allow(dead_code)]
pub(super) enum Unmade {
    NoReply,
    Refused(String),
}

/// No native mesh content off unix.
pub(super) fn load_mesh(
    _: &Arc<Core>,
    _: &MeshPipelineDescriptor,
    _: &[u8],
    _: [u32; 3],
    _: [u32; 3],
    _: &ObjectMemory,
) -> Result<RenderCompiled, Unmade> {
    Err(Unmade::NoReply)
}

/// As [`load_mesh`].
pub(super) fn check_mesh(
    _: &Arc<Core>,
    _: &MeshPipelineDescriptor,
    _: &[u8],
) -> Result<(), Unmade> {
    Err(Unmade::NoReply)
}

/// No private driver off unix, so nothing answers for its tiles.
pub(super) fn tile_memory(_: &Core) -> Option<u32> {
    None
}

/// No private driver off unix, so nothing answers for its object functions.
pub(super) fn object_functions(_: &Core) -> NativeObjects {
    NativeObjects::Unstated
}
