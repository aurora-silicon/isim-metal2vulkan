//! Indirect command buffers under the identity domains: GPU-encoded plain and indexed triangle
//! draws, and plain and indexed patch draws.
//!
//! - The owned fixture `engine/icb_merged_indexed.ll`'s kernels, which bind three vertex buffers
//!   and a fragment buffer of each command and draw indexed triangles of 16-bit and of 32-bit
//!   indices, and `engine/icb_indexed_extras.ll`'s `icb_extras_reset`, which resets render
//!   commands, compile and
//!   validate on every profile with device addresses.
//! - A kernel's plain triangle draws (`engine/icb_merged_draws.ll`'s `icb_merged_triangles`)
//!   compile and validate on the same profiles; its plain draws of points and of lines
//!   (`icb_merged_points`, `icb_merged_lines`) are refused,
//!   `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`.
//! - A kernel's patch draws (`engine/icb_merged_patches.ll`'s `icb_merged_patches`: three vertex
//!   buffers of each command, no patch index buffer, factors of its own) and its indexed patch
//!   draws (`engine/icb_merged_ipatches.ll`'s `icb_merged_ipatches`: the same, with 16-bit
//!   control-point indices of its own) compile and validate on the same profiles.
//! - An access past an argument buffer whose first member is a command buffer, by a signed
//!   run-time index that may reach the command buffer's field (`engine/icb_encoder_tail.ll`), is a
//!   plain access of the field's word: it compiles and validates.
//! - The vertex function of a state made with `supportIndirectCommandBuffers` pushes the execution
//!   range's address and its command (`PushField::IndirectRange`, `PushField::IndirectSequence`,
//!   `PushField::IndirectBase`)
//!   in its window; the same state made without it pushes neither. Both validate.
//! - A kernel's operation on a command buffer whose word is 0, the `gpuResourceID` of a nil
//!   command buffer (one the runtime refused to make), reads and writes nothing: run on the CPU
//!   interpreter, `icb_extras_reset` over a word of 0 reads no byte at address 0 and leaves the
//!   records as they were, and over the records' address resets the command.
//! - A kernel's command that names a nil buffer (an address of 0) writes the address of the nil
//!   buffer the header names in its place: run on the CPU interpreter, `icb_merged_ipatches` with
//!   its frame, control-point indices and factors nil.
//! - Kernels that encode compute commands (`engine/icb_replay_encode.ll`'s pipeline, kernel
//!   buffer and threadgroup-memory setters, both dispatches and a barrier, its buffers-only and
//!   dispatch-only forms, `engine/icb_inherited_dispatches.ll`'s dispatches and reset, and
//!   `engine/icb_reset_encode.ll`'s compute and render resets) compile and validate on every
//!   profile with device addresses; one that copies a command (`engine/icb_copy_encode.ll`) is
//!   refused, `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`.
//! - Run on the CPU interpreter, authored kernels' compute commands write the records the host's
//!   reader (`CommandBuffer::decode`) reads back as the command each call sets: the pipeline
//!   state's token, a kernel buffer's Metal address, a threadgroup length, a barrier, either
//!   dispatch; a reset leaves the command empty with its pipeline retained; a write past the
//!   capacity or past the header's kernel buffer or threadgroup-memory count writes nothing and
//!   sets the header's encoding fault; a command buffer word of 0 reads and writes nothing.
//!
//! `llvm-as` assembles the fixtures; without it a test skips visibly.

use std::num::NonZeroU64;

use crate::bind::indirect_commands::{
    Action, BufferBinding, BufferStage, CommandBuffer, CommandBufferError, CommandDescriptor,
    CommandRecord, ComputeDispatch, Inheritance, StateSource, COMMAND_BUFFER_HEADER_BYTES,
    COMMAND_BYTES,
};
use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Error, Feature, Needs};
use crate::library::Library;
use crate::lower::select::Plan;
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, description, engine_dir, link_and_validate, llvm_assemble, profile, typed_module,
    AssembleError,
};
use crate::pipeline::IndirectDrawLayout as Records;
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::check_words_valid;

use super::engine_word_phases::{bounds_word, slot_word};

/// Profiles with `bufferDeviceAddress` and `shaderInt64`.
const PROFILES: [&str; 2] = ["lavapipe", "moltenvk-m3"];

/// The bitcode of the engine fixture `name`, or `None` (printed) where `llvm-as` is missing.
fn assemble(name: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{name}.ll"))) {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{name}: {e:?}"),
    }
}

/// Kernels that bind each command's buffers, draw indexed triangles of either index size, or
/// reset commands compile and validate under the identity domains on every profile.
#[test]
fn kernels_encode_indexed_triangle_draws_and_resets_under_the_identity_domains() {
    let kernels = [
        ("icb_merged_indexed", "icb_indexed_16"),
        ("icb_merged_indexed", "icb_indexed_32"),
        ("icb_indexed_extras", "icb_extras_reset"),
    ];
    for (fixture, entry) in kernels {
        let Some(bc) = assemble(fixture) else {
            return;
        };
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain triangle draws into an indirect command buffer, with each command's three
/// vertex buffers, compile and validate under the identity domains on every profile.
#[test]
fn a_kernels_plain_triangle_draws_into_commands_compile_under_the_identity_domains() {
    let Some(bc) = assemble("icb_merged_draws") else {
        return;
    };
    for stem in PROFILES {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let entry = "icb_merged_triangles";
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    }
}

/// A kernel's patch draws into an indirect command buffer, with each command's three vertex
/// buffers and its factors' address, and its indexed patch draws, with their control-point
/// indices' address too, compile and validate under the identity domains on every profile.
#[test]
fn a_kernels_patch_draws_into_commands_compile_under_the_identity_domains() {
    for entry in ["icb_merged_patches", "icb_merged_ipatches"] {
        let Some(bc) = assemble(entry) else {
            return;
        };
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain draw of points or of lines into an indirect command buffer is refused: an
/// execution draws one topology, triangles.
#[test]
fn a_kernels_plain_draw_of_points_or_lines_into_commands_is_refused() {
    let Some(bc) = assemble("icb_merged_draws") else {
        return;
    };
    for stem in PROFILES {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        for entry in ["icb_merged_points", "icb_merged_lines"] {
            match compile(&bc, entry, &p) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, u.needs),
                    (Feature::GpuEncodedIndirectCommands, Needs::NotImplemented),
                    "{stem}: {entry}"
                ),
                other => panic!("{stem}: {entry}: {other:?}"),
            }
        }
    }
}

/// The words past an argument buffer whose first member is a command buffer, indexed by a signed
/// run-time index, which a negative index takes back into the command buffer's field: a vertex
/// function binds each command's buffers from the addresses there, and a kernel reads and writes
/// words there. The field holds the command buffer's word, so each access is a plain access and
/// both compile and validate.
#[test]
fn an_access_past_an_encoder_is_a_plain_access_of_its_command_buffers_word() {
    let Some(bc) = assemble("icb_encoder_tail") else {
        return;
    };
    for entry in ["tail_bind", "tail_count"] {
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// The vertex function of a state for indirect command buffers pushes the execution range's
/// address and its command; the same state without the flag pushes neither.
#[test]
fn a_state_for_indirect_command_buffers_pushes_its_execution_range() {
    let Some(bc) = assemble("icb_merged_indexed") else {
        return;
    };
    let library = Library::from_air(&bc).expect("the library");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    for stem in PROFILES {
        let desc = description(stem).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{e}"));
        for flagged in [false, true] {
            let mut d = RenderPipelineDescriptor::new(function("icb_indexed_vertex"));
            d.fragment = Some(function("icb_indexed_fragment"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.support_indirect_command_buffers = flagged;
            let p = (device.compile_render_pipeline(&d, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
            let vertex = &p.interface.push[0];
            let pushed = |field| {
                (vertex.fields.iter())
                    .any(|f| f.field == field && matches!(f.loc, PushLoc::Push { .. }))
            };
            assert_eq!(
                (
                    pushed(PushField::IndirectRange),
                    pushed(PushField::IndirectSequence),
                    pushed(PushField::IndirectBase)
                ),
                (flagged, flagged, flagged),
                "{stem}: flagged {flagged}"
            );
            for stage in &p.stages {
                check_words_valid(&stage.spirv, &p.requirements, device.profile()).unwrap_or_else(
                    |e| panic!("{stem}: flagged {flagged}: {:?}: {e}", stage.stage),
                );
            }
        }
    }
}

/// The Metal address of the interpreter runs' `[[buffer(i)]]`.
fn guest(i: usize) -> u64 {
    0x1_0000_0000 + i as u64 * 0x1_0000
}

/// The address of the records the interpreter runs' command buffer word may name.
const RECORDS: u64 = 0x2_0000_0000;

/// The address of the zero range the interpreter runs push (`PushField::ZeroAddress`).
const ZERO: u64 = 0x7_0000_0000;

/// The resources of `icb_extras_reset`'s `plan` for one thread: `[[buffer(0)]]` the encoder,
/// whose command buffer word is `word`, `[[buffer(1)]]` the parameters (command 0), then the
/// records at [`RECORDS`] and the zero range.
fn reset_resources(plan: &Plan, word: u64, records: &[u8]) -> Resources {
    let slots = [Some(word.to_le_bytes().to_vec()), Some(vec![0u8; 16])];
    thread_resources(plan, &slots, records)
}

/// The resources of a kernel's `plan` for one thread: `[[buffer(i)]]` the bytes of `slots[i]` at
/// [`guest`]`(i)`, or nil (address 0, no bytes) where it is `None`, then the records at
/// [`RECORDS`] and the zero range.
fn thread_resources(plan: &Plan, slots: &[Option<Vec<u8>>], records: &[u8]) -> Resources {
    let address = |i: usize| slots[i].as_ref().map_or(0, |_| guest(i));
    let len = |i: usize| slots[i].as_ref().map_or(0, Vec::len);
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{:?} spilled to the ArgumentTable", f.field);
        };
        let at = offset as usize;
        let bytes = match f.field {
            PushField::SlotBindOffset(_) | PushField::TailWord => vec![0; f.size as usize],
            // One thread: the first threadgroup, a threadgroup of 1, a grid of 1.
            PushField::DispatchRegion => [0u32, 0, 0, 0, 1, 1, 1, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
            PushField::SlotGuestBase(s) => {
                slot_word(address(s.index as usize)).to_le_bytes().to_vec()
            }
            PushField::SlotBounds(s) => bounds_word(len(s.index as usize), 0).to_vec(),
            PushField::ZeroAddress => ZERO.to_le_bytes().to_vec(),
            other => panic!("unexpected push field {other:?}"),
        };
        push[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    let slot = |index| ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index,
    };
    let mut buffers: Vec<Buffer> = (slots.iter().enumerate())
        .filter_map(|(i, b)| {
            Some(Buffer {
                slot: Some(slot(i as u32)),
                address: Some(guest(i)),
                bytes: b.clone()?,
            })
        })
        .collect();
    buffers.push(Buffer {
        slot: None,
        address: Some(RECORDS),
        bytes: records.to_vec(),
    });
    buffers.push(Buffer {
        slot: None,
        address: Some(ZERO),
        bytes: vec![0; 16],
    });
    Resources {
        buffers,
        push,
        spec: crate::pipeline::threadgroup_constants([1, 1, 1])
            .into_iter()
            .collect(),
    }
}

/// A reset of a command buffer whose word is 0, a nil command buffer's `gpuResourceID`, reads no
/// byte of its header at address 0 (the interpreter traps on an address no buffer holds) and
/// writes nothing; the same reset over the records' address resets command 0, so the operation
/// ran.
#[test]
fn an_operation_on_a_command_buffer_word_of_0_reads_and_writes_nothing() {
    let Some(bc) = assemble("icb_indexed_extras") else {
        return;
    };
    let entry = "icb_extras_reset";
    // Two commands of no slots, 64 bytes each, past the header; their bytes 0xAA.
    let mut records = vec![0xAAu8; (Records::HEADER_BYTES + 2 * 64) as usize];
    let header = [(Records::CAPACITY_AT, 2u32), (Records::VERTEX_SLOTS_AT, 0)]
        .into_iter()
        .chain([(Records::FRAGMENT_SLOTS_AT, 0), (Records::STRIDE_AT, 64)]);
    for (at, v) in header {
        records[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    let at = Records::RESET_INDEX_AT as usize;
    records[at..at + 8].copy_from_slice(&ZERO.to_le_bytes());
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let records_after = |word| {
            let out = run(
                &m,
                &Config::default(),
                reset_resources(&plan, word, &records),
            )
            .unwrap_or_else(|e| panic!("{stem}: a command buffer word of {word:#x}: {e}"));
            out.buffers[2].clone()
        };
        assert_eq!(records_after(0), records, "{stem}: a word of 0 wrote");
        assert_ne!(
            records_after(RECORDS),
            records,
            "{stem}: the reset wrote nothing"
        );
    }
}

/// The address of the nil buffer a command buffer's header names, which the interpreter runs
/// place apart from every buffer.
const NIL: u64 = 0x3_0000_0000;

/// A kernel's indexed patch draw that names nil buffers (an address of 0: a vertex buffer, the
/// control-point indices and the factors) writes the address of the nil buffer the header names
/// in their place, so that no execution reads at address 0; a buffer that is not nil keeps its
/// address, and the patch indices' nil stays 0, Metal's "none". Run on the CPU interpreter:
/// `icb_merged_ipatches` encodes command 0 with `frame`, `points` and `factors` nil.
#[test]
fn a_kernels_command_that_names_a_nil_buffer_writes_the_nil_buffers_address() {
    let Some(bc) = assemble("icb_merged_ipatches") else {
        return;
    };
    let entry = "icb_merged_ipatches";
    let layout = Records::new(3, 0).expect("a layout");
    let mut records = vec![0u8; layout.bytes(1) as usize];
    let header = [(Records::CAPACITY_AT, 1u32), (Records::VERTEX_SLOTS_AT, 3)]
        .into_iter()
        .chain([
            (Records::FRAGMENT_SLOTS_AT, 0),
            (Records::STRIDE_AT, layout.stride()),
        ]);
    for (at, v) in header {
        records[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    let at = Records::RESET_INDEX_AT as usize;
    records[at..at + 8].copy_from_slice(&ZERO.to_le_bytes());
    let at = Records::NIL_AT as usize;
    records[at..at + 8].copy_from_slice(&NIL.to_le_bytes());
    // The encoder, one draw (start 0, a patch, an instance, base 0), a mark, the frame (nil), the
    // corners, the control-point indices (nil) and the factors (nil).
    let draw: Vec<u8> = [0u32, 1, 1, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slots = [
        Some(RECORDS.to_le_bytes().to_vec()),
        Some(draw),
        Some(vec![0u8; 4]),
        None,
        Some(vec![0u8; 32]),
        None,
        None,
    ];
    let command = layout.command(0) as usize;
    let word = |bytes: &[u8], at: u32| {
        let at = command + at as usize;
        u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
    };
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let out = run(
            &m,
            &Config::default(),
            thread_resources(&plan, &slots, &records),
        )
        .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let after = &out.buffers[4];
        let written = [
            word(after, layout.vertex_slot(1)),
            word(after, layout.vertex_slot(2)),
            word(after, layout.factors()),
            word(after, layout.patch_indices()),
            word(after, layout.control_point_indices()),
        ];
        let want = [slot_word(NIL), slot_word(guest(4)), NIL, 0, NIL];
        assert_eq!(written, want, "{stem}: the nil buffers' addresses");
    }
}

// ---- Compute commands ----

/// Kernels that encode compute commands with the operations the identity domains lower compile
/// and validate on every profile; a kernel that copies a command is refused.
#[test]
fn kernels_encode_compute_commands_under_the_identity_domains() {
    let kernels = [
        ("icb_replay_encode", "icb_replay_encode"),
        ("icb_replay_encode_buffers", "icb_replay_encode_buffers"),
        ("icb_replay_encode_dispatch", "icb_replay_encode_dispatch"),
        ("icb_inherited_dispatches", "cid_encode"),
        ("icb_reset_encode", "icb_reset_encode"),
    ];
    for (fixture, entry) in kernels {
        let Some(bc) = assemble(fixture) else {
            return;
        };
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
    let Some(bc) = assemble("icb_copy_encode") else {
        return;
    };
    for stem in PROFILES {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        match compile(&bc, "icb_copy_encode", &p) {
            Err(Error::Unsupported(u)) => assert_eq!(
                (u.feature, u.needs),
                (Feature::GpuEncodedIndirectCommands, Needs::NotImplemented),
                "{stem}"
            ),
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
}

/// The data layout of the authored kernels.
const DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

/// The bitcode of an authored kernel `encode(enc, data, params)` whose body `body` follows the
/// loads of the argument buffer's command buffer (`%cmd`), its pipeline state (`%pso`), and the
/// command's index (`%i`) and a slot (`%s`) from `params`: `[[buffer(0)]]` the argument buffer
/// `{command_buffer commands; compute_pipeline_state pipeline;}`, `[[buffer(1)]]` a device buffer,
/// `[[buffer(2)]]` the two `uint`s. `None` (printed) where `llvm-as` is missing.
fn compute_encoder(name: &str, body: &str) -> Option<Vec<u8>> {
    let text = format!(
        r#"target datalayout = "{DATALAYOUT}"
target triple = "air64_v28-apple-macosx26.0.0"

%enc = type {{ ptr addrspace(1), ptr addrspace(1) }}

define void @encode(ptr addrspace(1) %enc, ptr addrspace(1) %data, ptr addrspace(1) %params) {{
entry:
  %pc = getelementptr inbounds %enc, ptr addrspace(1) %enc, i64 0, i32 0
  %cmd = load ptr addrspace(1), ptr addrspace(1) %pc, align 8
  %pp = getelementptr inbounds %enc, ptr addrspace(1) %enc, i64 0, i32 1
  %pso = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  %i = load i32, ptr addrspace(1) %params, align 4
  %sp = getelementptr inbounds i32, ptr addrspace(1) %params, i64 1
  %s = load i32, ptr addrspace(1) %sp, align 4
{body}
  ret void
}}

declare void @air.set_pipeline_state_compute_command(ptr addrspace(1), i32, ptr addrspace(1))
declare void @air.set_kernel_buffer_compute_command.p1i8(ptr addrspace(1), i32, ptr addrspace(1), i64, i32)
declare void @air.set_threadgroup_memory_length_compute_command(ptr addrspace(1), i32, i32, i32)
declare void @air.set_barrier_compute_command(ptr addrspace(1), i32)
declare void @air.clear_barrier_compute_command(ptr addrspace(1), i32)
declare void @air.concurrent_dispatch_threadgroups_compute_command(ptr addrspace(1), i32, <3 x i32>, <3 x i32>)
declare void @air.concurrent_dispatch_threads_compute_command(ptr addrspace(1), i32, <3 x i32>, <3 x i32>)
declare void @air.reset_compute_command(ptr addrspace(1), i32)

!air.kernel = !{{!0}}
!air.version = !{{!20}}
!air.language_version = !{{!21}}
!0 = !{{ptr @encode, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !4, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Encoder", !"air.arg_name", !"enc"}}
!4 = !{{i32 0, i32 8, i32 0, !"command_buffer", !"commands", !"air.indirect_argument", !5, i32 8, i32 8, i32 0, !"compute_pipeline_state", !"pipeline", !"air.indirect_argument", !6}}
!5 = !{{i32 0, !"air.command_buffer", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"command_buffer", !"air.arg_name", !"commands"}}
!6 = !{{i32 1, !"air.compute_pipeline_state", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"compute_pipeline_state", !"air.arg_name", !"pipeline"}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"data"}}
!8 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"params"}}
!20 = !{{i32 2, i32 8, i32 0}}
!21 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    );
    let dir = std::env::temp_dir().join(format!("m2v-icb-compute-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, &text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{name}: {e:?}\n{text}"),
    }
}

/// Every operation a command takes: its pipeline, kernel buffer `%s` (the device buffer), a
/// threadgroup length of 64 at index 0, a barrier, and a dispatch of 5 threads in threadgroups
/// of 4.
const ENCODE_ALL: &str = "  call void @air.set_pipeline_state_compute_command(ptr addrspace(1) %cmd, i32 %i, ptr addrspace(1) %pso)
  call void @air.set_kernel_buffer_compute_command.p1i8(ptr addrspace(1) %cmd, i32 %i, ptr addrspace(1) %data, i64 -1, i32 %s)
  call void @air.set_threadgroup_memory_length_compute_command(ptr addrspace(1) %cmd, i32 %i, i32 64, i32 0)
  call void @air.set_barrier_compute_command(ptr addrspace(1) %cmd, i32 %i)
  call void @air.concurrent_dispatch_threads_compute_command(ptr addrspace(1) %cmd, i32 %i, <3 x i32> <i32 5, i32 1, i32 1>, <3 x i32> <i32 4, i32 1, i32 1>)";

/// The pipeline state's word the interpreter runs' argument buffer holds: the token a consumer
/// handed out for it.
const TOKEN: u64 = 0x0123_4567_89ab_cdef;

/// The descriptor of the interpreter runs' buffer: both dispatches, two kernel buffers and one
/// threadgroup length.
const DISPATCHES: CommandDescriptor = CommandDescriptor::Compute {
    dispatch: ComputeDispatch::Both,
    max_buffer_bind_count: 2,
    max_threadgroup_memory_bind_count: 1,
    support_dynamic_attribute_stride: false,
};

/// Commands own their pipeline and buffers.
const OWNED: Inheritance = Inheritance {
    pipeline: StateSource::Command,
    buffers: StateSource::Command,
};

/// Two commands' records as the host initializes them.
fn dispatch_records() -> Vec<u8> {
    let mut records = vec![0xa5u8; COMMAND_BUFFER_HEADER_BYTES + 2 * COMMAND_BYTES];
    CommandBuffer::initialize(&mut records, 2, &DISPATCHES, OWNED).expect("initialized");
    records
}

/// The records after `bitcode`'s `encode` ran on one thread over `records` on `stem`, its
/// argument buffer's command buffer word `word`, its params command `index` and slot `slot`.
fn encode_on(stem: &str, bitcode: &[u8], word: u64, index: u32, slot: u32, records: &[u8]) -> Vec<u8> {
    let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
    let (plan, m) = typed_module(bitcode, "encode", &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
    let encoder: Vec<u8> = [word, TOKEN].iter().flat_map(|w| w.to_le_bytes()).collect();
    let params: Vec<u8> = [index, slot].iter().flat_map(|w| w.to_le_bytes()).collect();
    let slots = [Some(encoder), Some(vec![0u8; 64]), Some(params)];
    let out = run(&m, &Config::default(), thread_resources(&plan, &slots, records))
        .unwrap_or_else(|e| panic!("{stem}: {e}"));
    out.buffers[3].clone()
}

/// The two commands the records hold, read back as the host reads them.
fn read_back(records: &[u8]) -> Vec<CommandRecord> {
    let buffer = CommandBuffer::decode(records, &DISPATCHES, OWNED).expect("decoded");
    buffer.records(0..2).expect("the range").collect()
}

/// The command `ENCODE_ALL` sets with kernel buffer `slot`.
fn encoded_all(slot: usize) -> CommandRecord {
    let mut record = CommandRecord {
        action: Action::DispatchThreads {
            grid: [5, 1, 1],
            local_size: [4, 1, 1],
        },
        barrier: true,
        kernel_pipeline: true,
        ..Default::default()
    };
    record.bindings.pipeline = NonZeroU64::new(TOKEN);
    record.bindings.buffers_mut(BufferStage::Kernel)[slot] = Some(BufferBinding {
        address: guest(1),
        attribute_stride: None,
    });
    record.threadgroup_memory_lengths[0] = 64;
    record
}

/// A kernel's compute commands write the records the host's reader reads back as the command
/// each call sets: the pipeline state's token (flagged as a kernel's), the device buffer's Metal
/// address at its kernel slot (the pipeline's own stride), a threadgroup length, a barrier and a
/// dispatch of threads; the other command stays as the host initialized it.
#[test]
fn a_kernels_compute_commands_read_back_as_the_commands_they_set() {
    let Some(bc) = compute_encoder("all", ENCODE_ALL) else {
        return;
    };
    for stem in PROFILES {
        let after = encode_on(stem, &bc, RECORDS, 1, 1, &dispatch_records());
        assert_eq!(read_back(&after), [CommandRecord::default(), encoded_all(1)], "{stem}");
    }
}

/// A dispatch of threadgroups writes its own tag, and a cleared barrier the flag 0: a command
/// that sets and then clears its barrier runs without one.
#[test]
fn a_kernels_threadgroup_dispatch_and_cleared_barrier_read_back() {
    let body = "  call void @air.set_barrier_compute_command(ptr addrspace(1) %cmd, i32 %i)
  call void @air.clear_barrier_compute_command(ptr addrspace(1) %cmd, i32 %i)
  call void @air.concurrent_dispatch_threadgroups_compute_command(ptr addrspace(1) %cmd, i32 %i, <3 x i32> <i32 2, i32 3, i32 4>, <3 x i32> <i32 8, i32 2, i32 1>)";
    let Some(bc) = compute_encoder("groups", body) else {
        return;
    };
    let want = CommandRecord {
        action: Action::DispatchThreadgroups {
            grid: [2, 3, 4],
            local_size: [8, 2, 1],
        },
        ..Default::default()
    };
    for stem in PROFILES {
        let after = encode_on(stem, &bc, RECORDS, 0, 0, &dispatch_records());
        assert_eq!(read_back(&after), [want.clone(), CommandRecord::default()], "{stem}");
    }
}

/// A reset leaves the command as Metal's reset does: no action, barrier, buffer or threadgroup
/// length, and the pipeline it held retained, which the reader reports cleared and as the one the
/// command executes with.
#[test]
fn a_kernels_reset_leaves_the_command_empty_with_its_pipeline_retained() {
    let body = format!(
        "{ENCODE_ALL}\n  call void @air.reset_compute_command(ptr addrspace(1) %cmd, i32 %i)"
    );
    let Some(bc) = compute_encoder("reset", &body) else {
        return;
    };
    let want = CommandRecord {
        retained_pipeline: NonZeroU64::new(TOKEN),
        kernel_pipeline: true,
        ..Default::default()
    };
    for stem in PROFILES {
        let after = encode_on(stem, &bc, RECORDS, 0, 1, &dispatch_records());
        let read = read_back(&after);
        assert_eq!(read, [want.clone(), CommandRecord::default()], "{stem}");
    }
}

/// A write past the capacity, or past the header's kernel buffer count, writes nothing and sets
/// the header's encoding fault, which the reader refuses; a command buffer word of 0 reads and
/// writes nothing (the interpreter traps on an address no buffer holds).
#[test]
fn a_kernels_refused_compute_write_sets_the_encoding_fault() {
    let body = "  call void @air.set_kernel_buffer_compute_command.p1i8(ptr addrspace(1) %cmd, i32 %i, ptr addrspace(1) %data, i64 -1, i32 %s)";
    let (Some(buffer), Some(all)) = (compute_encoder("slot", body), compute_encoder("all", ENCODE_ALL))
    else {
        return;
    };
    let fault = 4..8;
    for stem in PROFILES {
        let records = dispatch_records();
        for (what, bitcode, index, slot) in [
            ("a slot past the count", &buffer, 0, 2),
            ("an index past the capacity", &buffer, 2, 0),
            ("every operation past the capacity", &all, 2, 0),
        ] {
            let after = encode_on(stem, bitcode, RECORDS, index, slot, &records);
            assert_eq!(&after[fault.clone()], &1u32.to_le_bytes(), "{stem}: {what}");
            assert_eq!(after[..fault.start], records[..fault.start], "{stem}: {what}");
            assert_eq!(after[fault.end..], records[fault.end..], "{stem}: {what}");
            assert_eq!(
                CommandBuffer::decode(&after, &DISPATCHES, OWNED).err(),
                Some(CommandBufferError::EncodingFault(1)),
                "{stem}: {what}"
            );
        }
        let after = encode_on(stem, &all, 0, 0, 0, &records);
        assert_eq!(after, records, "{stem}: a word of 0 wrote");
    }
}
