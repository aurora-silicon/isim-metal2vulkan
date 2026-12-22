//! The native lane: draws of a render encoder whose pipeline is native (Apple-compiled AGX,
//! `render::agx`) recorded as one word stream that Borealis' private `isim_cmd_stream` applies
//! in a single call, in place of a Vulkan call per state change and per draw.
//!
//! The stream's layout is the driver's `hk_isim_stream.h` (change both together): each op a
//! header word `op << 16 | payload words`, then its payload, 64-bit values low word first.
//!
//! The encoder arms the lane after an ordinary draw of a native pipeline that needed nothing a
//! draw looks at each time (`RenderCommandEncoder::lane_arm`), and its later draws take it while
//! only their buffers, bytes, textures, samplers, offsets, index buffer and counts change. The
//! pending words go to the driver before anything else records into the command buffer
//! (`RenderCommandEncoder::lane_flush`), so the order of the recording is the encoder's calls'.
use ash::vk;
use ash::vk::Handle;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(unix)]
use std::sync::OnceLock;

pub(crate) const OP_VB: u32 = 2;
pub(crate) const OP_PUSH: u32 = 3;
pub(crate) const OP_INDEX: u32 = 4;
pub(crate) const OP_DRAW: u32 = 13;
pub(crate) const OP_DRAW_INDEXED: u32 = 14;

/// Words pending past which a draw hands them over at once, so a long encoder's stream stays in
/// the cache.
const FLUSH_WORDS: usize = 1 << 14;

type Entry = unsafe extern "C" fn(vk::CommandBuffer, *const u32, u32) -> vk::Result;

/// `isim_cmd_stream` of the private ICD the native imports came from
/// ([`crate::render::private_icd`]), none where it is not loaded or has no lane.
#[cfg(unix)]
pub(crate) fn entry() -> Option<Entry> {
    static ENTRY: OnceLock<Option<Entry>> = OnceLock::new();
    *ENTRY.get_or_init(|| {
        let icd = crate::render::private_icd()?;
        // SAFETY: NOLOAD finds the ICD the Vulkan instance loaded, which keeps it live; the
        // symbol is the driver's private entry of the type above (`hk_isim_stream.h`).
        unsafe {
            let handle = libc::dlopen(icd.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
            if handle.is_null() {
                return None;
            }
            let symbol = libc::dlsym(handle, c"isim_cmd_stream".as_ptr());
            libc::dlclose(handle);
            (!symbol.is_null()).then(|| std::mem::transmute::<*mut libc::c_void, Entry>(symbol))
        }
    })
}

/// None off unix, where no private ICD is loaded (`render::agx` is unix-only).
#[cfg(not(unix))]
pub(crate) fn entry() -> Option<Entry> {
    None
}

/// Draws the lane recorded, the calls that handed them to the driver, and the draws of native
/// pipelines that took the ordinary path, since the process began.
static DRAWS: AtomicU64 = AtomicU64::new(0);
static FLUSHES: AtomicU64 = AtomicU64::new(0);
static ORDINARY: AtomicU64 = AtomicU64::new(0);

/// `(lane draws, driver calls, native draws on the ordinary path)` so far.
pub fn native_lane_counts() -> (u64, u64, u64) {
    (
        DRAWS.load(Relaxed),
        FLUSHES.load(Relaxed),
        ORDINARY.load(Relaxed),
    )
}

pub(crate) fn count_ordinary() {
    ORDINARY.fetch_add(1, Relaxed);
}

/// What changed since the lane's last draw that its next one looks at again.
pub(crate) const VB: u8 = 1;
pub(crate) const RESOURCES: u8 = 2;

#[derive(Default)]
pub(crate) struct Lane {
    /// The lane takes the encoder's draws: an ordinary draw armed it, and nothing it does not
    /// follow changed since.
    pub(crate) armed: bool,
    /// The pipeline, topology and raster state the arming draw drew with.
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) topology: Option<(vk::PrimitiveTopology, bool)>,
    pub(crate) raster: Option<crate::render::Raster>,
    /// [`VB`] and [`RESOURCES`] changed since the last draw.
    pub(crate) dirty: u8,
    /// The index buffer the command buffer holds bound, and the address of the buffer the
    /// command buffer was last asked to keep as one.
    pub(crate) index: Option<(vk::Buffer, u64, vk::IndexType)>,
    pub(crate) kept_index: usize,
    /// The pending stream.
    pub(crate) words: Vec<u32>,
    pending: u64,
}

impl Lane {
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }

    fn op(&mut self, op: u32, payload: u32) {
        self.words.push(op << 16 | payload);
    }

    fn u64(&mut self, value: u64) {
        self.words
            .extend_from_slice(&[value as u32, (value >> 32) as u32]);
    }

    pub(crate) fn vertex_buffer(&mut self, binding: u32, buffer: vk::Buffer, offset: u64) {
        self.op(OP_VB, 6);
        self.words.extend_from_slice(&[binding, 1]);
        self.u64(buffer.as_raw());
        self.u64(offset);
    }

    pub(crate) fn push(&mut self, offset: u32, bytes: &[u8]) {
        debug_assert!(bytes.len() % 4 == 0 && offset % 4 == 0);
        self.op(OP_PUSH, 2 + bytes.len() as u32 / 4);
        self.words.extend_from_slice(&[offset, bytes.len() as u32]);
        let (words, _) = bytes.as_chunks::<4>();
        let words = words.iter().map(|w| u32::from_le_bytes(*w));
        self.words.extend(words);
    }

    pub(crate) fn index_buffer(&mut self, buffer: vk::Buffer, offset: u64, ty: vk::IndexType) {
        self.op(OP_INDEX, 5);
        self.u64(buffer.as_raw());
        self.u64(offset);
        self.words.push(ty.as_raw() as u32);
    }

    pub(crate) fn draw(&mut self, [count, instances, first, base_instance]: [u32; 4]) {
        self.op(OP_DRAW, 4);
        self.words
            .extend_from_slice(&[count, instances, first, base_instance]);
        self.pending += 1;
    }

    pub(crate) fn draw_indexed(
        &mut self,
        count: u32,
        instances: u32,
        vertex_offset: i32,
        base_instance: u32,
    ) {
        self.op(OP_DRAW_INDEXED, 5);
        self.words
            .extend_from_slice(&[count, instances, 0, vertex_offset as u32, base_instance]);
        self.pending += 1;
    }

    /// Whether the pending words are past the size the lane hands over at.
    pub(crate) fn full(&self) -> bool {
        self.words.len() >= FLUSH_WORDS
    }

    /// Hands the pending words to the driver, recording them into `command`.
    ///
    /// # Safety
    ///
    /// `command` is the one the encoder records into, inside its pass's rendering with set 1 and
    /// the lane's pipeline bound, and keeps every object the words name until it retires.
    pub(crate) unsafe fn flush(&mut self, command: vk::CommandBuffer) -> Result<(), vk::Result> {
        if self.words.is_empty() {
            return Ok(());
        }
        let Some(entry) = entry() else {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        };
        // SAFETY: by the caller.
        let result = unsafe { entry(command, self.words.as_ptr(), self.words.len() as u32) };
        self.words.clear();
        DRAWS.fetch_add(std::mem::take(&mut self.pending), Relaxed);
        FLUSHES.fetch_add(1, Relaxed);
        result.result()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ops_carry_their_payload_lengths() {
        let mut lane = Lane::default();
        lane.vertex_buffer(1, vk::Buffer::from_raw(0x1_0000_0002), 0x30);
        lane.push(8, &[1, 0, 0, 0, 2, 0, 0, 0]);
        lane.index_buffer(vk::Buffer::from_raw(5), 128, vk::IndexType::UINT16);
        lane.draw_indexed(6, 1, -3, 0);
        lane.draw([3, 1, 0, 0]);
        assert_eq!(
            lane.words,
            [
                OP_VB << 16 | 6,
                1,
                1,
                2,
                1,
                0x30,
                0,
                OP_PUSH << 16 | 4,
                8,
                8,
                1,
                2,
                OP_INDEX << 16 | 5,
                5,
                0,
                128,
                0,
                0,
                OP_DRAW_INDEXED << 16 | 5,
                6,
                1,
                0,
                (-3i32) as u32,
                0,
                OP_DRAW << 16 | 4,
                3,
                1,
                0,
                0,
            ]
        );
        assert_eq!(lane.pending, 2);
    }
}
