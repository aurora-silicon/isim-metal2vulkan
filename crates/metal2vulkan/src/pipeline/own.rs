//! The kernels and draws a consumer runs for its own work beside a program's ([`OwnKernel`],
//! [`own_draw`]), built from no Metal function. Each has the interface every function the
//! translator compiles has: the pipeline layout's one push range, which holds the module's one
//! field at offset 0, the device address (`u64`) of its parameter block in memory the consumer
//! writes for the dispatch or draw ([`PushField::ArgumentTableAddress`]). A kernel is a compute
//! stage, entry point `main`, dispatched with the workgroups the kernel names; one names no
//! descriptor but [`OwnKernel::SamplesToBytes`], which reads set 1's sampled-image array.

mod samples;

pub use samples::{
    own_draw, own_ycbcr_draw, OwnDrawModules, SampleAspect, SampleBytes, SampleWrite, YCbCrDraw,
};

use crate::device::DeviceProfile;
use crate::error::Error;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    AtomicOp, BinOp, ConvOp, ExecMode, ExecModel, IoDir, MemAccess, Scope, Semantics, Type,
    TypedModule,
};

/// A kernel of a consumer's own work.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OwnKernel {
    /// The sequence counts of an execution of an indirect command buffer's commands over the range
    /// a buffer holds (Metal's `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`)
    /// that runs the buffer's commands as parts from command 0, each part a
    /// `vkCmdExecuteGeneratedCommandsEXT` whose `sequenceCountAddress` is its count. Workgroup `p`
    /// writes part `p`'s count: how many of its commands, from its first, it runs. That is through
    /// the range's last command, and none for a part wholly before the range's location or wholly
    /// past its end; a part that holds the location runs its commands before it too, which the
    /// vertex function's range test skips. The range is clamped to the buffer's commands. Its
    /// parameter block is [`ExecutionCounts`]'s, and it is dispatched with a workgroup a part.
    ExecutionCounts,
    /// Counts added to words of memory: what a consumer that counted a result in parts (occlusion
    /// queries, Metal's visibility results) adds past the first part. Workgroup `p` adds the low
    /// 32 bits of entry `p`'s count to the `u32` at its address, atomically and wrapping there, or,
    /// where the entry says so ([`CountSums::HOW_AT`]), ORs 1 into it where the count is not 0. So
    /// entries of one address, in one dispatch or several, all take effect, in any order. Its
    /// parameter block is [`CountSums`]'s, and it is dispatched with a workgroup an entry.
    CountSums,
    /// The units of each sample of a region of a multisample texture's depth or stencil aspect,
    /// read through the texture's element of set 1's sampled-image array (binding 0) and stored
    /// into memory at a device address: Metal's copy of such a texture into a buffer, in Metal's
    /// layout (`samples`'s module docs). Its parameter block is [`SampleBytes`]'s; it is
    /// dispatched with `ceil(width * samples / 64)` workgroups along x and one a row of the
    /// region along y.
    SamplesToBytes {
        /// The aspect it copies.
        aspect: SampleAspect,
        /// Whether the texture's element is a 2D multisample array's view, which the kernel
        /// reads at [`SampleBytes::LAYER_AT`]'s slice.
        arrayed: bool,
    },
}

/// The parameter block of [`OwnKernel::ExecutionCounts`]: 8-byte aligned, of
/// [`COUNTS_AT`](Self::COUNTS_AT) bytes and 4 a part.
#[derive(Clone, Copy, Debug)]
pub struct ExecutionCounts;

impl ExecutionCounts {
    /// The device address (`u64`) of the range: Metal's `MTLIndirectCommandBufferExecutionRange`
    /// there, a `u32` location, then a `u32` length; a multiple of 4.
    pub const RANGE_AT: u32 = 0;
    /// The commands of the buffer (`u32`).
    pub const CAPACITY_AT: u32 = 8;
    /// The commands of each part (`u32`, not 0); the last part holds the rest.
    pub const PART_AT: u32 = 12;
    /// Part 0's count (`u32`), part `p`'s at `COUNTS_AT + 4 * p`: what the kernel writes.
    pub const COUNTS_AT: u32 = 16;
}

/// The parameter block of [`OwnKernel::CountSums`]: 8-byte aligned, of [`BYTES`](Self::BYTES), its
/// at most [`MOST`](Self::MOST) entries first, [`STRIDE`](Self::STRIDE) bytes each, then their
/// counts, which a query pool's 64-bit results can be copied into one after another.
#[derive(Clone, Copy, Debug)]
pub struct CountSums;

impl CountSums {
    /// The most entries of a block.
    pub const MOST: u32 = 64;
    /// The bytes from one entry to the next.
    pub const STRIDE: u32 = 16;
    /// The device address (`u64`, a multiple of 4) of the word an entry's count goes to, in the
    /// entry.
    pub const ADDRESS_AT: u32 = 0;
    /// How the count goes there (`u32`), in the entry: 0 adds it, 1 ORs 1 where it is not 0.
    pub const HOW_AT: u32 = 8;
    /// Entry 0's count (`u64`), entry `p`'s at `COUNTS_AT + 8 * p`.
    pub const COUNTS_AT: u32 = Self::MOST * Self::STRIDE;
    /// The bytes of a block.
    pub const BYTES: u32 = Self::COUNTS_AT + 8 * Self::MOST;
}

/// `kernel`'s SPIR-V for a device of `profile` (entry point `main`), verified as a compiled
/// function's module is, set 1's sampled-image array at binding 0 where it reads it.
///
/// Err: what the verifier finds the profile lacks.
pub fn own_kernel(kernel: OwnKernel, profile: &DeviceProfile) -> Result<Vec<u32>, Error> {
    let module = match kernel {
        OwnKernel::ExecutionCounts => execution_counts()?,
        OwnKernel::CountSums => count_sums()?,
        OwnKernel::SamplesToBytes { aspect, arrayed } => {
            samples::samples_to_bytes(aspect, arrayed)?
        }
    };
    samples::verified(module, profile)
}

/// A `u32` constant.
fn k32(fb: &mut FunctionBuilder<'_>, v: u32) -> BResult<Value> {
    let c = fb.u32_const(v)?;
    fb.module().const_value(c)
}

/// The `u32` at `offset` bytes past device address `address`, which nothing writes while the
/// kernel runs.
fn word(fb: &mut FunctionBuilder<'_>, u32_: TypeId, address: Value, offset: u32) -> BResult<Value> {
    let at = match offset {
        0 => address,
        offset => {
            let offset = crate::memory::roots::k64(fb, u64::from(offset))?;
            fb.binary(BinOp::IAdd, address, offset)?
        }
    };
    let place = fb.device_place_read_only(at, u32_)?;
    let access = MemAccess {
        aligned: Some(4),
        ..MemAccess::default()
    };
    fb.load(place, access)
}

/// The lesser of `a` and `b`, unsigned.
fn umin(fb: &mut FunctionBuilder<'_>, a: Value, b: Value) -> BResult<Value> {
    let less = fb.binary(BinOp::ULessThan, a, b)?;
    fb.select(less, a, b)
}

/// The `u32` and `u64` types of a kernel [`grouped`] makes.
#[derive(Clone, Copy)]
struct Words {
    u32_: TypeId,
    u64_: TypeId,
}

/// The device address `offset` bytes, a `u32`, past device address `base`.
fn past(fb: &mut FunctionBuilder<'_>, t: Words, base: Value, offset: Value) -> BResult<Value> {
    let offset = fb.convert(ConvOp::UConvert, offset, t.u64_)?;
    fb.binary(BinOp::IAdd, base, offset)
}

/// A kernel of one invocation a workgroup, whose body takes its parameter block's device address
/// and its workgroup's index along x.
fn grouped(
    body: impl FnOnce(&mut FunctionBuilder<'_>, Words, Value, Value) -> BResult<()>,
) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let u32_ = mb.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let u64_ = mb.ty(Type::Int {
        width: 64,
        signed: false,
    })?;
    let uvec3 = mb.ty(Type::Vector { elem: u32_, len: 3 })?;
    let void = mb.ty(Type::Void)?;
    let field = mb.push_member(PushField::ArgumentTableAddress, u64_, 0)?;
    let push = mb.push_global()?;
    let group = mb.builtin(crate::spv::BuiltIn::WorkgroupId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let base = fb.module().global_value(push)?;
    let member = k32(&mut fb, field.index)?;
    let at = fb.access_chain(base, &[member])?;
    let block = fb.load(at, MemAccess::default())?;
    let group = fb.module().global_value(group)?;
    let group = fb.load(group, MemAccess::default())?;
    let p = fb.composite_extract(group, &[0])?;
    body(&mut fb, Words { u32_, u64_ }, block, p)?;
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(
        ExecModel::GLCompute,
        f,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )?;
    mb.finalize()
}

/// The `u64` at device address `at`, a multiple of 8, which nothing writes while the kernel runs.
fn long(fb: &mut FunctionBuilder<'_>, t: Words, at: Value) -> BResult<Value> {
    let place = fb.device_place_read_only(at, t.u64_)?;
    let access = MemAccess {
        aligned: Some(8),
        ..MemAccess::default()
    };
    fb.load(place, access)
}

/// [`OwnKernel::ExecutionCounts`].
fn execution_counts() -> BResult<TypedModule> {
    grouped(|fb, t, block, p| {
        let range = long(fb, t, block)?;
        let capacity = word(fb, t.u32_, block, ExecutionCounts::CAPACITY_AT)?;
        let part = word(fb, t.u32_, block, ExecutionCounts::PART_AT)?;
        let location = word(fb, t.u32_, range, 0)?;
        let length = word(fb, t.u32_, range, 4)?;
        // The range, clamped to the buffer's commands: `[first, end)`.
        let first = umin(fb, location, capacity)?;
        let room = fb.binary(BinOp::ISub, capacity, first)?;
        let taken = umin(fb, length, room)?;
        let end = fb.binary(BinOp::IAdd, first, taken)?;
        // Part `p`: `[start, stop)`.
        let start = fb.binary(BinOp::IMul, p, part)?;
        let whole = fb.binary(BinOp::IAdd, start, part)?;
        let stop = umin(fb, whole, capacity)?;
        let before_stop = fb.binary(BinOp::ULessThan, first, stop)?;
        let after_start = fb.binary(BinOp::UGreaterThan, end, start)?;
        let holds = fb.binary(BinOp::LogicalAnd, before_stop, after_start)?;
        let through = umin(fb, end, stop)?;
        let runs = fb.binary(BinOp::ISub, through, start)?;
        let none = k32(fb, 0)?;
        let count = fb.select(holds, runs, none)?;
        let four = k32(fb, 4)?;
        let offset = fb.binary(BinOp::IMul, p, four)?;
        let counts = k32(fb, ExecutionCounts::COUNTS_AT)?;
        let offset = fb.binary(BinOp::IAdd, offset, counts)?;
        let to = past(fb, t, block, offset)?;
        let to = fb.device_place(to, t.u32_)?;
        let access = MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        };
        fb.store(to, count, access)
    })
}

/// [`OwnKernel::CountSums`].
fn count_sums() -> BResult<TypedModule> {
    grouped(|fb, t, block, p| {
        let stride = k32(fb, CountSums::STRIDE)?;
        let entry = fb.binary(BinOp::IMul, p, stride)?;
        let entry = past(fb, t, block, entry)?;
        let address = long(fb, t, entry)?;
        let how = word(fb, t.u32_, entry, CountSums::HOW_AT)?;
        let eight = k32(fb, 8)?;
        let count = fb.binary(BinOp::IMul, p, eight)?;
        let count = past(fb, t, block, count)?;
        // The count's low half: little-endian.
        let count = word(fb, t.u32_, count, CountSums::COUNTS_AT)?;
        // Each entry does both, one of them with 0, which changes nothing.
        let none = k32(fb, 0)?;
        let one = k32(fb, 1)?;
        let adds = fb.binary(BinOp::IEqual, how, none)?;
        let added = fb.select(adds, count, none)?;
        let any = umin(fb, count, one)?;
        let ored = fb.select(adds, none, any)?;
        let to = fb.device_place(address, t.u32_)?;
        fb.atomic(AtomicOp::IAdd, to, Scope::Device, Semantics::RELAXED, added)?;
        fb.atomic(AtomicOp::Or, to, Scope::Device, Semantics::RELAXED, ored)?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::{
        count_sums, execution_counts, own_kernel, own_ycbcr_draw, samples, CountSums,
        ExecutionCounts, OwnKernel, YCbCrDraw,
    };
    use crate::spirv::interp::{run, Buffer, Config, Resources};

    /// Where the interpreter puts the parameter block and the range.
    const BLOCK: u64 = 0x1000_0000;
    const RANGE: u64 = 0x2000_0000;

    /// Part `p`'s count by brute force: one past the part's last command in the range, less the
    /// part's first; 0 where none of its commands is in the range.
    fn want(capacity: u32, part: u32, location: u32, length: u32) -> Vec<u32> {
        let end = u64::from(location) + u64::from(length);
        let held = |c: u32| c >= location && u64::from(c) < end;
        (0..capacity.div_ceil(part))
            .map(|p| {
                let start = p * part;
                let stop = (start + part).min(capacity);
                (start..stop)
                    .rev()
                    .find(|&c| held(c))
                    .map_or(0, |c| c + 1 - start)
            })
            .collect()
    }

    /// The counts the kernel writes on the interpreter, every count's word filled with a mark
    /// first.
    fn counts(capacity: u32, part: u32, location: u32, length: u32) -> Vec<u32> {
        let module = execution_counts().expect("the module");
        let parts = capacity.div_ceil(part);
        let mut block = RANGE.to_le_bytes().to_vec();
        block.extend(capacity.to_le_bytes());
        block.extend(part.to_le_bytes());
        assert_eq!(block.len(), ExecutionCounts::COUNTS_AT as usize);
        block.resize(block.len() + 4 * parts as usize, 0xAB);
        let range: Vec<u8> = [location, length]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let resources = Resources {
            buffers: vec![
                Buffer {
                    slot: None,
                    address: Some(BLOCK),
                    bytes: block,
                },
                Buffer {
                    slot: None,
                    address: Some(RANGE),
                    bytes: range,
                },
            ],
            push: BLOCK.to_le_bytes().to_vec(),
            spec: Default::default(),
        };
        let config = Config {
            workgroups: [parts, 1, 1],
            ..Config::default()
        };
        let out = run(&module, &config, resources).expect("the run");
        (out.buffers[0][ExecutionCounts::COUNTS_AT as usize..]
            .as_chunks::<4>()
            .0
            .iter())
        .map(|w| u32::from_le_bytes(*w))
        .collect()
    }

    /// Each part's count runs through the range's last command and no further, none for a part
    /// wholly before the location or past the end, over ranges at location 0, inside a part,
    /// across parts, empty, past the commands and of the widest `u32`s.
    #[test]
    fn each_parts_count_runs_through_the_ranges_last_command() {
        for (capacity, part) in [(10, 4), (785, 785), (1, 1), (64, 7), (8162, 2701)] {
            let ranges = [
                (0, capacity),
                (0, 0),
                (0, 3),
                (3, 2),
                (5, 3),
                (part, part),
                (part + part / 2, part),
                (capacity - 1, 100),
                (capacity + 2, 5),
                (0, u32::MAX),
                (u32::MAX, u32::MAX),
            ];
            for (location, length) in ranges {
                assert_eq!(
                    counts(capacity, part, location, length),
                    want(capacity, part, location, length),
                    "{capacity} commands in parts of {part}, the range {location} for {length}"
                );
            }
        }
    }

    /// Each entry adds its count's low half to its word, or ORs 1 into it where the count is not 0:
    /// entries of one word all take effect, an add wraps in its 32 bits, and no other word changes.
    #[test]
    fn each_entry_adds_or_ors_its_count_into_its_word() {
        const WORDS: u64 = RANGE;
        // The word of each entry, whether it ORs, and its count.
        let entries: [(u64, u32, u64); 9] = [
            (0, 0, 100),
            (0, 0, 7),
            (2, 0, 5),
            (4, 1, 4096),
            (6, 1, 0),
            (8, 1, 3),
            (8, 1, 9),
            (10, 0, 0),
            (12, 0, 1 << 32 | 2),
        ];
        let before: [u32; 16] = [
            1000,
            11,
            u32::MAX,
            12,
            0,
            13,
            0,
            14,
            6,
            15,
            77,
            16,
            40,
            17,
            18,
            19,
        ];
        let mut after = before;
        after[0] = 1107;
        after[2] = 4;
        after[4] = 1;
        after[8] = 7;
        after[12] = 42;
        let mut block = vec![0xAB; CountSums::BYTES as usize];
        for (p, (word, how, count)) in entries.iter().enumerate() {
            let entry = p * CountSums::STRIDE as usize;
            block[entry + CountSums::ADDRESS_AT as usize..][..8]
                .copy_from_slice(&(WORDS + 4 * word).to_le_bytes());
            block[entry + CountSums::HOW_AT as usize..][..4].copy_from_slice(&how.to_le_bytes());
            block[CountSums::COUNTS_AT as usize + 8 * p..][..8]
                .copy_from_slice(&count.to_le_bytes());
        }
        let resources = Resources {
            buffers: vec![
                Buffer {
                    slot: None,
                    address: Some(BLOCK),
                    bytes: block,
                },
                Buffer {
                    slot: None,
                    address: Some(WORDS),
                    bytes: before.iter().flat_map(|w| w.to_le_bytes()).collect(),
                },
            ],
            push: BLOCK.to_le_bytes().to_vec(),
            spec: Default::default(),
        };
        let config = Config {
            workgroups: [entries.len() as u32, 1, 1],
            ..Config::default()
        };
        let module = count_sums().expect("the module");
        let out = run(&module, &config, resources).expect("the run");
        let words: Vec<u32> = (out.buffers[1].as_chunks::<4>().0.iter())
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert_eq!(words, after);
    }

    /// Both kernels are valid SPIR-V (the owned verifier and `spirv-val`) on every committed
    /// profile, and the public function makes them there.
    #[test]
    fn the_count_kernels_are_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        for (stem, profile) in &profiles {
            for (kernel, module) in [
                (OwnKernel::ExecutionCounts, execution_counts()),
                (OwnKernel::CountSums, count_sums()),
            ] {
                let module = module.expect("the module");
                if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                    panic!("{stem} ({kernel:?}): {e}");
                }
                if let Err(e) = own_kernel(kernel, profile) {
                    panic!("{stem} ({kernel:?}): {e}");
                }
            }
        }
        assert!(!profiles.is_empty(), "no committed profile");
    }

    /// Both `RGB8_444_2P` helper draws emit valid relocated SPIR-V (vertex and fragment modules,
    /// with set 1 and set 2 bindings) passing `spirv-val` on every committed profile.
    #[test]
    fn ycbcr_draws_are_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        let vert = samples::triangle().expect("the vertex module");
        for (stem, profile) in &profiles {
            for draw in [YCbCrDraw::StoreRgb84442p, YCbCrDraw::LoadRgb84442p] {
                let frag = samples::ycbcr_fragment(draw).expect("the fragment module");
                let modules = own_ycbcr_draw(draw, profile)
                    .unwrap_or_else(|e| panic!("{stem} ({draw:?}): {e}"));
                for (stage, words, m) in [
                    ("vertex", &modules.vertex, &vert),
                    ("fragment", &modules.fragment, &frag),
                ] {
                    crate::spirv::testing::check_words_valid(
                        words,
                        crate::spirv::testing::requirements(m),
                        profile,
                    )
                    .unwrap_or_else(|e| panic!("{stem} ({draw:?} {stage}): {e}"));
                }
            }
        }
        assert!(!profiles.is_empty(), "no committed profile");
    }
}
