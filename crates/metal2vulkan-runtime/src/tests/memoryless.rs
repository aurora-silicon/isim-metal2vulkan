//! Textures of `Memoryless` storage, backed by transient lazily allocated attachments where
//! eligible and Private images elsewhere.
//!
//! - Under a device cfg, on every device of the cfg's kind, as `MTLResource.h` says of memoryless
//!   storage ("Blit operations are disallowed") and plain Metal fails the command buffer
//!   (`MTLCommandBufferErrorInvalidResource`, probes `memoryless_uses.m` and `memoryless_more.m`):
//!   a blit that reads or writes a memoryless texture, a copy out of it or into it, between it and
//!   a texture or a buffer, with an option or without, of no texel too, and mipmaps of two levels,
//!   each in a command buffer of its own, answers `Ok` and records nothing, a fill after it in the
//!   command buffer runs, and the command buffer ends in `CommandBufferStatus::Error` with
//!   `CommandBufferError::InvalidResource`; mipmaps of one level record nothing and fail nothing,
//!   as plain Metal's call fails nothing, in the queue's next command buffer, which completes.
//!   Every view of one is `Refusal::MemorylessView`, as plain Metal answers nil (probe
//!   `memoryless_uses.m`), of its own format, another, a swizzle or a range past its levels, while
//!   a Private texture of the same descriptor makes its view.
//! - Under a device cfg, on every device of the cfg's kind, as plain Metal fails a command buffer
//!   whose draw or dispatch reads a memoryless texture through a texture slot its function uses,
//!   or that uses one as a resource, with `InvalidResource` (probe `memoryless_bind.m`), each in a
//!   command buffer of its own: the harness's `sample_down` sampling one at its slot 0, a compute
//!   encoder's `use_resource` of one, `first_texel_fragment` reading one at its fragment slot 0,
//!   and a render encoder's `use_resource` of one each answer `Ok`, record nothing (the kernel's
//!   destination keeps its bytes, the pass's clear stands), and end the command buffer in
//!   `InvalidResource`; with the memoryless texture at a slot the function does not use (the
//!   kernel's slot 2, the fragment slot 1), the work runs with its texels and its command buffer
//!   completes. A pass whose 4-sample colour attachment resolves into a memoryless texture ends
//!   its command buffer in `InvalidResource` too, as plain Metal's (the header of probe
//!   `memoryless_late_store_action.m`), and one that resolves into a Private texture completes.
//!   `llvm-as` assembles the fixtures; without it the test skips visibly.
//! - Under a device cfg, on every device of the cfg's kind, as `MTLHeap.h` lets a heap of either
//!   mode make a texture of memoryless storage: placed in a Private heap and in a Shared one, at
//!   0, at the heap's end and past it, it is an image of its own, in no heap's memory and in the
//!   heap's use, as plain Metal makes one at any offset of a placement heap, past its end too, and
//!   takes none of the heap (probe `memoryless_load_heap.m`); a Private texture placed past the
//!   heap's end is still `Refusal::HeapTexturePlace`.
//! - Under a device cfg, on every device of the cfg's kind: `Device::image_bytes` reports the
//!   same non-transient image requirement for a memoryless descriptor as for a Private one at the
//!   lifted walk's shapes (2D, one sample, `RenderTarget`; `RG16Float`, `Depth32Float_Stencil8`,
//!   `RGBA16Float` and `BGRA8Unorm`; 1920 x 1080 and 3840 x 2160), each device's printed as a
//!   `memoryless bytes:` line (standalone eligible textures still take transient backing on
//!   devices with lazily allocated memory).
//! - Under a device cfg, on every device of the cfg's kind, both with and without the attachment
//!   feedback loop (simulating a lazily allocated memory type where the device offers none):
//!   standalone `Memoryless` depth/stencil and eligible colour targets take transient backing,
//!   retry on the ordinary pooled path on allocation OOM, fetch in place below `IN_PLACE_COLORS`,
//!   and lazily materialise a non-transient fallback when attached at or past `IN_PLACE_COLORS`
//!   (including when the parent handle drops before the command buffer retires) or in a pass
//!   without `own_inputs`.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::tests::command::on_device::{each_device, each_device_in_both_time_forms, finished};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, state, target as color_target, Buffers,
    };
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::tests::slot_usage::on_device::{kernel, texels, texture, FILL, TEXEL};
    use crate::texture::TextureObject;
    use crate::{
        host_time, BlitCommandEncoder, BlitOption, BufferLayout, CommandBuffer, CommandBufferError,
        CommandBufferStatus, DispatchType, Error, HeapRange, IndexClass, MemoryClass, PixelFormat,
        PrimitiveType, Refusal, Resource, ResourceUsage, SamplerDescriptor, StorageMode,
        TextureDescriptor, TexturePlace, TextureSwizzle, TextureSwizzleChannels, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;
    use std::sync::{Arc, Mutex};

    const SIDE: u32 = 16;

    /// A 2D `RGBA8Unorm` render target of `SIDE` x `SIDE` texels, `levels` levels and
    /// `storage_mode`.
    fn target(storage_mode: StorageMode, levels: u32) -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = storage_mode;
        d.mipmap_level_count = levels;
        d
    }

    /// Commits `command_buffer` and waits for its end, which is `InvalidResource` where `fails`
    /// and else a completion with no error.
    fn ended(name: &str, what: &str, command_buffer: &CommandBuffer, fails: bool) {
        command_buffer.commit().expect("a commit");
        finished(name, command_buffer);
        let (status, error) = match fails {
            true => (
                CommandBufferStatus::Error,
                Some(CommandBufferError::InvalidResource),
            ),
            false => (CommandBufferStatus::Completed, None),
        };
        assert_eq!(
            (command_buffer.status(), command_buffer.error()),
            (status, error),
            "{name}: {what}: the command buffer's end"
        );
    }

    /// Two reads of a memoryless tag, then fold its value into the persistent output.
    /// The second draw repeats the first with no state changes even across a restart.
    #[test]
    fn scratch_is_zero_at_begin_and_survives_rendering_interruptions() {
        use crate::tests::draw::on_device::{
            descriptor, examples, floats, library, read, readable, run, state, SIDE,
        };
        use crate::{
            ColorAttachmentDescriptor, FunctionDescriptor, LoadAction, PrimitiveType,
            RenderPassDescriptor, StageSource, StoreAction,
        };
        let dir = metal2vulkan_devtools::engine_dir();
        let (Some(vertex), Some(tag), Some(fold)) = (
            examples(),
            library(&dir.join("mli_memoryless_step.ll")),
            library(&dir.join("exf2_fetch_unwritten.ll")),
        ) else {
            return;
        };
        let format = PixelFormat::RGBA32Uint;
        let pipeline = |fragment| {
            let mut d = descriptor(&vertex, "colored_fragment", format);
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(fragment)));
            d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(format));
            d
        };
        let step = pipeline(tag.function("mli_tag_step").unwrap());
        let fold = pipeline(fold.function("exf2_fetch_unwritten").unwrap());
        each_device(Label::MemorylessStores, |name, _, device| {
            device.grant_indices(IndexClass::Texture, 4096, 2).unwrap();
            let output = readable(&device, format, 1, 4096);
            let mut td = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let scratch = device.new_texture(&td, Some(4097)).unwrap();
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(output.clone());
            pass.color_attachments[1].texture = Some(scratch);
            pass.color_attachments[1].store_action = StoreAction::DontCare;
            {
                let mut clipped = pass.clone();
                clipped.render_area_hint = Some([1, 2, 3, 4]);
                clipped.color_attachments[0].load_action = LoadAction::Load;
                let check = |desc: &RenderPassDescriptor| {
                    crate::pass::Pass::check(device.core(), desc).unwrap()
                };
                let p = check(&clipped);
                let area = p.area_for_stores(p.discard);
                assert_eq!(
                    (
                        area.offset.x,
                        area.offset.y,
                        area.extent.width,
                        area.extent.height
                    ),
                    (1, 2, 3, 4)
                );
                let full = p.area_for_stores(crate::pass::DiscardMask::EMPTY);
                assert_eq!((full.extent.width, full.extent.height), (SIDE, SIDE));
                clipped.color_attachments[0].load_action = LoadAction::Clear;
                let clear = check(&clipped);
                assert!(clear.area_for_stores(clear.discard) == full);
                clipped.color_attachments[0].load_action = LoadAction::Load;
                clipped.color_attachments[1].store_action = StoreAction::Store;
                let store = check(&clipped);
                assert!(store.area_for_stores(store.discard) == full);
            }
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let step = state(name, &device, &step);
            let fold = state(name, &device, &fold);
            let queue = device.new_command_queue(4).unwrap();
            for interrupts in [0, 1, 2, 0] {
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass).unwrap();
                assert!(encoder.stores_deferred());
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                encoder.set_render_pipeline_state(&step).unwrap();
                for i in 0..2 {
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .unwrap();
                    if i < interrupts {
                        encoder.interrupt_for_test().unwrap();
                        assert!(!encoder.stores_deferred());
                    }
                }
                encoder.set_render_pipeline_state(&fold).unwrap();
                encoder
                    .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .unwrap();
                encoder.end_encoding();
                run(name, &command);
                let pixel: Vec<_> = [2u32, 4, 6, 8]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(
                    read(&output, 16),
                    pixel.repeat((SIDE * SIDE) as usize),
                    "{name}: {interrupts} interruptions"
                );
            }
            // A late store, an unknown action and a load must keep the original stores.
            let command = queue.command_buffer().unwrap();
            let mut encoder = command.render_command_encoder(&pass).unwrap();
            encoder
                .set_color_store_action(StoreAction::Store, 1)
                .unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            pass.color_attachments[1].store_action = StoreAction::Unknown;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            pass.color_attachments[1].store_action = StoreAction::DontCare;
            pass.color_attachments[1].load_action = LoadAction::Load;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            run(name, &command);
        });
    }

    /// A `Memoryless` 4-sample colour attachment with `MultisampleResolve` defers its store so
    /// uninterrupted passes discard the multisample buffer while resolving into the persistent
    /// target; an interruption keeps the store and resumes cleanly.
    #[test]
    fn multisample_resolve_discards_memoryless_source_and_survives_interruption() {
        use crate::tests::draw::on_device::{
            descriptor, examples, read, run, state, target as shared_target, texels, vertices,
            BLACK, BLUE, GREEN, SIDE,
        };
        use crate::{
            CullMode, LoadAction, PrimitiveType, RenderPassDescriptor, ScissorRect, StoreAction,
        };
        let Some(library) = examples() else {
            return;
        };
        let mut pd = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        pd.raster_sample_count = 4;
        each_device(Label::MemorylessMsaaResolve, |name, _, device| {
            let drawn = state(name, &device, &pd);
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::RGBA8Unorm,
                SIDE,
                SIDE,
            );
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let msaa = device.new_texture_for_views(&td).unwrap();
            let resolved = shared_target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(msaa);
            pass.color_attachments[0].load_action = LoadAction::Clear;
            pass.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            pass.color_attachments[0].resolve_texture = Some(resolved.clone());
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).unwrap();
            for interrupt in [false, true] {
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass).unwrap();
                assert!(encoder.stores_deferred());
                encoder.set_cull_mode(CullMode::None);
                encoder.set_render_pipeline_state(&drawn).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                // Top half green; bottom half remains cleared black.
                encoder
                    .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .unwrap();
                if interrupt {
                    encoder.interrupt_for_test().unwrap();
                    assert!(!encoder.stores_deferred());
                    // Draw blue only in the bottom half so the top half proves the
                    // pre-interruption green survived in the memoryless MSAA attachment.
                    encoder.set_scissor_rect(ScissorRect {
                        x: 0,
                        y: u64::from(SIDE / 2),
                        width: u64::from(SIDE),
                        height: u64::from(SIDE / 2),
                    });
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                        .unwrap();
                }
                encoder.end_encoding();
                run(name, &command);
                let bottom = if interrupt { BLUE } else { BLACK };
                let expected = texels(|_, y| if y < SIDE / 2 { GREEN } else { bottom });
                assert_eq!(
                    read(&resolved, 4),
                    expected,
                    "{name}: interrupt={interrupt}"
                );
            }
            // StoreAndMultisampleResolve, Unknown, and Load must keep conservative stores.
            let command = queue.command_buffer().unwrap();
            pass.color_attachments[0].store_action = StoreAction::StoreAndMultisampleResolve;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            pass.color_attachments[0].store_action = StoreAction::Unknown;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            pass.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            pass.color_attachments[0].load_action = LoadAction::Load;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            run(name, &command);
        });
    }

    /// A pass with `Memoryless` depth and stencil attachments defers their stores on both dynamic
    /// rendering and render pass object paths, survives 0, 1, and 2 rendering interruptions with
    /// intact depth and stencil contents, and downgrades on late store action changes, `Unknown`,
    /// or `Load`.
    #[test]
    fn depth_and_stencil_memoryless_stores_survive_interruptions() {
        use crate::tests::draw::on_device::{
            descriptor, examples, read, run, state, target as shared_target, texels, vertices,
            BLACK, BLUE, SIDE,
        };
        use crate::{
            CompareFunction, CullMode, DepthStencilDescriptor, LoadAction, PrimitiveType,
            RenderPassDescriptor, StencilOperation, StoreAction,
        };
        let Some(library) = examples() else {
            return;
        };
        let mut pd = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        pd.depth_format = Some(PixelFormat::Depth32FloatStencil8);
        pd.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
        each_device(Label::MemorylessDepthStencil, |name, _, device| {
            let drawn = state(name, &device, &pd);
            let output = shared_target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut dsd_tex = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::Depth32FloatStencil8,
                SIDE,
                SIDE,
            );
            dsd_tex.usage = TextureUsage::RENDER_TARGET;
            dsd_tex.storage_mode = StorageMode::Memoryless;
            let memoryless_ds = device.new_texture_for_views(&dsd_tex).unwrap();
            dsd_tex.storage_mode = StorageMode::Private;
            let persistent_ds = device.new_texture_for_views(&dsd_tex).unwrap();

            // First draw writes depth and replaces stencil with 0x55 in the top half.
            let mut mark = DepthStencilDescriptor::default();
            mark.depth_compare_function = CompareFunction::LessEqual;
            mark.depth_write_enabled = true;
            for face in [&mut mark.front_face_stencil, &mut mark.back_face_stencil] {
                face.depth_stencil_pass_operation = StencilOperation::Replace;
            }
            // Second draw passes only where depth equals the written depth and stencil equals 0x55.
            let mut test = DepthStencilDescriptor::default();
            test.depth_compare_function = CompareFunction::Equal;
            test.depth_write_enabled = false;
            for face in [&mut test.front_face_stencil, &mut test.back_face_stencil] {
                face.stencil_compare_function = CompareFunction::Equal;
            }
            let mark = device.new_depth_stencil_state(&mark);
            let test = device.new_depth_stencil_state(&test);

            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).unwrap();

            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(output.clone());
            pass.color_attachments[0].load_action = LoadAction::Clear;
            pass.color_attachments[0].store_action = StoreAction::Store;
            pass.depth_attachment.texture = Some(memoryless_ds.clone());
            pass.depth_attachment.load_action = LoadAction::Clear;
            pass.depth_attachment.store_action = StoreAction::DontCare;
            pass.stencil_attachment.texture = Some(memoryless_ds.clone());
            pass.stencil_attachment.load_action = LoadAction::Clear;
            pass.stencil_attachment.store_action = StoreAction::DontCare;

            // Both lazy input-attachment deferral and eager own_inputs keep memoryless
            // depth/stencil stores deferred until the first draw or an interruption.
            for (prefer, interrupts) in [(false, 0), (true, 0), (true, 1), (true, 2)] {
                pass.prefer_own_inputs = prefer;
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass).unwrap();
                assert!(encoder.stores_deferred(), "{name}: deferred at begin");
                encoder.set_cull_mode(CullMode::None);
                encoder.set_render_pipeline_state(&drawn).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                encoder.set_stencil_reference_value(0x55);
                encoder.set_depth_stencil_state(Some(&mark)).unwrap();
                // Draw 0: top half green, marks depth + stencil = 0x55.
                encoder
                    .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .unwrap();
                if interrupts >= 1 {
                    encoder.interrupt_for_test().unwrap();
                    assert!(!encoder.stores_deferred(), "{name}: flushed on interrupt 1");
                }
                if interrupts >= 2 {
                    // Re-draw top half green before second interruption to verify repeated resumes.
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .unwrap();
                    encoder.interrupt_for_test().unwrap();
                    assert!(!encoder.stores_deferred(), "{name}: flushed on interrupt 2");
                }
                // Draw 1: full screen blue, passes only where depth & stencil match Draw 0 (top half).
                encoder.set_depth_stencil_state(Some(&test)).unwrap();
                encoder
                    .draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                    .unwrap();
                encoder.end_encoding();
                run(name, &command);
                let expected = texels(|_, y| if y < SIDE / 2 { BLUE } else { BLACK });
                assert_eq!(
                    read(&output, 4),
                    expected,
                    "{name}: depth+stencil with {interrupts} interruptions"
                );
            }

            pass.prefer_own_inputs = true;
            // Late depth/stencil store action updates, Unknown, and Load must downgrade deferral.
            let command = queue.command_buffer().unwrap();
            let mut encoder = command.render_command_encoder(&pass).unwrap();
            assert!(encoder.stores_deferred());
            encoder.set_depth_store_action(StoreAction::Store).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();

            let mut encoder = command.render_command_encoder(&pass).unwrap();
            assert!(encoder.stores_deferred());
            encoder
                .set_stencil_store_action(StoreAction::Store)
                .unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();

            pass.depth_attachment.store_action = StoreAction::Unknown;
            pass.stencil_attachment.store_action = StoreAction::Unknown;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();

            pass.depth_attachment.store_action = StoreAction::DontCare;
            pass.depth_attachment.load_action = LoadAction::Load;
            pass.stencil_attachment.store_action = StoreAction::DontCare;
            pass.stencil_attachment.load_action = LoadAction::Load;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();

            // Persistent depth/stencil with DontCare does not defer by itself, whereas a memoryless
            // colour attachment alongside persistent depth/stencil still defers colour stores.
            pass.depth_attachment.texture = Some(persistent_ds.clone());
            pass.depth_attachment.load_action = LoadAction::Clear;
            pass.depth_attachment.store_action = StoreAction::DontCare;
            pass.stencil_attachment.texture = Some(persistent_ds);
            pass.stencil_attachment.load_action = LoadAction::Clear;
            pass.stencil_attachment.store_action = StoreAction::DontCare;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();

            let mut scratch =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            scratch.usage = TextureUsage::RENDER_TARGET;
            scratch.storage_mode = StorageMode::Memoryless;
            pass.color_attachments[1].texture =
                Some(device.new_texture_for_views(&scratch).unwrap());
            pass.color_attachments[1].load_action = LoadAction::Clear;
            pass.color_attachments[1].store_action = StoreAction::DontCare;
            let mixed = crate::pass::Pass::check(device.core(), &pass).unwrap();
            assert_eq!(mixed.discard.colors, 1 << 1);
            assert!(!mixed.discard.depth && !mixed.discard.stencil);
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(encoder.stores_deferred());
            encoder.end_encoding();
            run(name, &command);
        });
    }

    #[test]
    fn every_device_fails_a_memoryless_texture_s_blits_refuses_its_views_and_runs_the_rest() {
        each_device(Label::MemorylessRefusals, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let chain = make(&target(StorageMode::Memoryless, 2));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let bytes = buffers.of(&device, &vec![0u8; len]);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(SIDE) * 4,
                bytes_per_image: 0,
            };
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let none = BlitOption::None;
            type Blit<'a> = &'a dyn Fn(&mut BlitCommandEncoder) -> Result<(), Error>;
            let blits: [(&str, Blit, bool); 8] = [
                (
                    "out of it",
                    &|blit| blit.copy_from_texture(&memoryless, at, whole, &private, at),
                    true,
                ),
                (
                    "into it",
                    &|blit| blit.copy_from_texture(&private, at, whole, &memoryless, at),
                    true,
                ),
                (
                    "no texel",
                    &|blit| blit.copy_from_texture(&memoryless, at, [0, 0, 1], &private, at),
                    true,
                ),
                (
                    "from a buffer",
                    &|blit| blit.copy_from_buffer(&bytes, layout, whole, &memoryless, at),
                    true,
                ),
                (
                    "from a buffer with an option",
                    &|blit| {
                        blit.copy_from_buffer_with_options(
                            &bytes,
                            layout,
                            whole,
                            &memoryless,
                            at,
                            none,
                        )
                    },
                    true,
                ),
                (
                    "into a buffer",
                    &|blit| {
                        blit.copy_from_texture_to_buffer(&memoryless, at, whole, &bytes, layout)
                    },
                    true,
                ),
                (
                    "mipmaps of two levels",
                    &|blit| blit.generate_mipmaps(&chain),
                    true,
                ),
                // One level has none to make, and plain Metal's call fails nothing: the queue's
                // next command buffer after the failed ones completes.
                (
                    "mipmaps of one level",
                    &|blit| blit.generate_mipmaps(&memoryless),
                    false,
                ),
            ];
            let queue = device.new_command_queue(4).expect("a queue");
            for (i, (what, call, fails)) in blits.into_iter().enumerate() {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                call(&mut blit).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                // The rest of the command buffer runs.
                let value = 0x10 + i as u8;
                (blit.fill_buffer(&filled, 0..len as u64, value))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the fill: {error}"));
                blit.end_encoding();
                ended(name, what, &command_buffer, fails);
                let contents = filled.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds `len` bytes, which the finished fill wrote and whose
                // writes reach the host.
                let read = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) };
                assert!(
                    read.iter().all(|&byte| byte == value),
                    "{name}: {what}: the fill after it"
                );
            }

            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let swizzle = TextureSwizzleChannels {
                red: TextureSwizzle::Blue,
                green: TextureSwizzle::Green,
                blue: TextureSwizzle::Red,
                alpha: TextureSwizzle::Alpha,
            };
            let (format, plane) = (PixelFormat::RGBA8Unorm, TextureType::Type2D);
            let views = [
                (
                    "its own format",
                    memoryless.new_texture_view(format, plane, 0..1, 0..1, Some(1)),
                ),
                (
                    "its sRGB sibling",
                    memoryless.new_texture_view(
                        PixelFormat::RGBA8UnormSRGB,
                        plane,
                        0..1,
                        0..1,
                        Some(1),
                    ),
                ),
                (
                    "a swizzle",
                    memoryless.new_texture_view_with_swizzle(
                        format,
                        plane,
                        0..1,
                        0..1,
                        swizzle,
                        Some(1),
                    ),
                ),
                (
                    "a range past its levels",
                    memoryless.new_texture_view(format, plane, 0..2, 0..1, Some(1)),
                ),
            ];
            for (what, view) in views {
                let view = view.map(drop);
                assert!(
                    matches!(view, Err(Error::Refused(Refusal::MemorylessView))),
                    "{name}: a view of {what}: {view:?}"
                );
            }
            let made = private.new_texture_view(format, plane, 0..1, 0..1, Some(1));
            made.unwrap_or_else(|error| panic!("{name}: the Private texture's view: {error}"));
        });
    }

    /// A command buffer a memoryless texture's blit fails (`InvalidResource`) whose fill after it
    /// ran on the GPU, both its timestamps written, adds its run to the GPU run histogram
    /// (`Metrics::gpu_run`), which counts each command buffer with GPU times: one count, and its
    /// `gpu_end_time` less its `gpu_start_time` to `Metrics::gpu_run_nanos`; as does the same
    /// command buffer without the failing blit, which completes.
    #[test]
    fn every_device_counts_the_gpu_run_of_a_command_buffer_a_memoryless_texture_failed() {
        each_device(Label::MemorylessGpuRun, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let queue = device.new_command_queue(4).expect("a queue");
            let runs = || {
                let metrics = device.counters().metrics();
                (metrics.gpu_run.iter().sum::<u64>(), metrics.gpu_run_nanos)
            };
            for (what, fails, value) in [("failed", true, 0x21_u8), ("completed", false, 0x22)] {
                let (before, before_nanos) = runs();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if fails {
                    (blit.copy_from_texture(&memoryless, at, whole, &private, at))
                        .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
                }
                (blit.fill_buffer(&filled, 0..len as u64, value))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the fill: {error}"));
                blit.end_encoding();
                ended(name, what, &command_buffer, fails);
                let contents = filled.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds `len` bytes, which the finished fill wrote and whose
                // writes reach the host.
                let read = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) };
                assert!(
                    read.iter().all(|&byte| byte == value),
                    "{name}: {what}: the fill ran"
                );
                let (after, after_nanos) = runs();
                let (added, nanos) = (after - before, after_nanos - before_nanos);
                let span = command_buffer.gpu_end_time() - command_buffer.gpu_start_time();
                println!(
                    "{name}: the {what} command buffer added {added} GPU runs of {nanos} ns, its \
                     GPU times {span} ns apart"
                );
                assert_eq!(
                    (added, nanos),
                    (1, span),
                    "{name}: {what}: the GPU run added"
                );
            }
        });
    }

    /// A command buffer a memoryless texture's blit fails (`InvalidResource`) whose fill after it
    /// ran on the GPU, both its timestamps written and read at its completion, reports the GPU
    /// times of that run, as Metal reports a command buffer that ended with an error after the GPU
    /// ran it: positive, no earlier than `host_time` read before its commit, which its kernel
    /// start follows and its GPU start never precedes, no later than the host time its completed
    /// handler reads, which follows the completion the runtime saw, and apart by its two
    /// timestamps' own span; as the same command buffer without the failing blit reports, which
    /// completes. In both of the device's forms of GPU times.
    #[test]
    fn every_device_gives_a_command_buffer_a_memoryless_texture_failed_the_gpu_times_of_its_run() {
        each_device_in_both_time_forms(Label::MemorylessErrorTimes, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let queue = device.new_command_queue(4).expect("a queue");
            let core = device.core();
            for (what, fails, value) in [("failed", true, 0x31_u8), ("completed", false, 0x32)] {
                lock(&core.stamped).clear();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if fails {
                    (blit.copy_from_texture(&memoryless, at, whole, &private, at))
                        .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
                }
                (blit.fill_buffer(&filled, 0..len as u64, value))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the fill: {error}"));
                blit.end_encoding();
                let handled: Arc<Mutex<Option<u64>>> = Arc::default();
                let handler = Arc::clone(&handled);
                command_buffer
                    .add_completed_handler(move |_| *lock(&handler) = Some(host_time()))
                    .expect("a completed handler");
                let before = host_time();
                ended(name, what, &command_buffer, fails);
                let handled = lock(&handled).expect("its completed handler ran");
                let stamped = lock(&core.stamped).clone();
                let pairs: Vec<_> = stamped.iter().filter(|pair| !pair.own).collect();
                let [pair] = pairs.as_slice() else {
                    panic!("{name}: {what}: its one pair of timestamps read: {stamped:?}");
                };
                let (start, end) = (
                    command_buffer.gpu_start_time(),
                    command_buffer.gpu_end_time(),
                );
                println!(
                    "{name}: the {what} command buffer's GPU times: {start} {end}, committed at \
                     {before}, its handler at {handled}"
                );
                assert!(
                    0 < before && before <= start && start <= end && end <= handled,
                    "{name}: {what}: GPU times {start} {end}, committed at {before}, its handler \
                     at {handled}"
                );
                let span = core.ticks.span(pair.start, pair.end);
                assert_eq!(
                    end - start,
                    span,
                    "{name}: {what}: its timestamps' own span"
                );
            }
        });
    }

    /// A command buffer whose one command is a memoryless texture's blit, which fails it
    /// (`InvalidResource`) and records nothing, has nothing for the GPU: it takes no submission
    /// and has no timestamp read. It reports the GPU times of a command buffer that does no work,
    /// as Metal reports positive, ordered GPU times for every command buffer measured to end with
    /// an error (`MTLCommandBuffer.h`: `GPUStartTime` "Returns zero if it has not started"): its
    /// start and end one time, positive, no earlier than the GPU end of its queue's command buffer
    /// before it and no earlier than its own kernel end. In both of the device's forms of GPU
    /// times.
    #[test]
    fn every_device_times_a_command_buffer_failed_with_nothing_for_the_gpu_as_an_empty_one() {
        each_device_in_both_time_forms(Label::MemorylessEmptyErrorTimes, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let queue = device.new_command_queue(4).expect("a queue");
            let core = device.core();
            // The queue's command buffer before it runs a fill, so it has a GPU end to follow.
            let first = queue.command_buffer().expect("a command buffer");
            let mut blit =
                (first.blit_command_encoder()).unwrap_or_else(|error| panic!("{name}: {error}"));
            (blit.fill_buffer(&filled, 0..len as u64, 0x41))
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            blit.end_encoding();
            ended(name, "the one before it", &first, false);
            lock(&core.stamped).clear();
            let before = device.counters().metrics().submissions;
            let failed = queue.command_buffer().expect("a command buffer");
            let mut blit =
                (failed.blit_command_encoder()).unwrap_or_else(|error| panic!("{name}: {error}"));
            (blit.copy_from_texture(&memoryless, at, whole, &private, at))
                .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
            blit.end_encoding();
            ended(name, "the failed one", &failed, true);
            let submissions = device.counters().metrics().submissions - before;
            assert_eq!(submissions, 0, "{name}: it took no submission");
            let stamped = lock(&core.stamped).clone();
            assert!(
                stamped.iter().all(|pair| pair.own),
                "{name}: it had no timestamp read: {stamped:?}"
            );
            let (start, end) = (failed.gpu_start_time(), failed.gpu_end_time());
            let (previous, kernel_end) = (first.gpu_end_time(), failed.kernel_end_time());
            println!(
                "{name}: the failed command buffer's GPU times: {start} {end}, the one before it \
                 ended at {previous}, its kernel end {kernel_end}"
            );
            assert_eq!(start, end, "{name}: one time");
            assert!(
                0 < start && previous <= start && kernel_end <= start,
                "{name}: GPU time {start}, the one before it ended at {previous}, its kernel end \
                 {kernel_end}"
            );
        });
    }

    #[test]
    fn every_device_fails_a_command_buffer_whose_draw_dispatch_or_use_reaches_a_memoryless_texture()
    {
        let Some(workloads) = library(&fixtures_dir().join("harness/workloads.ll")) else {
            return;
        };
        let Some(examples) = examples() else {
            return;
        };
        let sample_down = kernel(&workloads, "sample_down");
        let first_texel = descriptor(&examples, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::MemorylessUses, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sampler = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: the sampler: {error}"));
            let sampling = (device.new_compute_pipeline_state(&sample_down, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: sample_down: {error}"));
            let drawing = state(name, &device, &first_texel);
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Memoryless;
            let memoryless = (device.new_texture(&d, Some(1)))
                .unwrap_or_else(|error| panic!("{name}: the memoryless texture: {error}"));
            let (shader_read, shader_write) =
                (TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE);
            let source = texture(&device, 4, shader_read, Some(2), TEXEL);
            let bind = |what: &str, result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {what}: {error}"))
            };
            let queue = device.new_command_queue(1).expect("a queue");

            // A dispatch of `sample_down` from slot 0 into slot 1, the memoryless texture at
            // `at`, else the source at slot 0, or the encoder's use of it.
            let dispatches = [
                ("a dispatch that samples it", Some(0), true),
                (
                    "a dispatch whose kernel does not use its slot",
                    Some(2),
                    false,
                ),
                ("a compute encoder's use of it", None, true),
            ];
            for (i, (what, at, fails)) in dispatches.into_iter().enumerate() {
                let destination = texture(
                    &device,
                    2,
                    shader_read | shader_write,
                    Some(3 + i as u32),
                    [FILL; 4],
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                bind(what, encoder.set_compute_pipeline_state(&sampling));
                bind(what, encoder.set_sampler_state(Some(&sampler), 0));
                bind(what, encoder.set_texture(Some(&source), 0));
                bind(what, encoder.set_texture(Some(&destination), 1));
                match at {
                    Some(slot) => bind(what, encoder.set_texture(Some(&memoryless), slot)),
                    None => bind(
                        what,
                        encoder.use_resource(Resource::Texture(&memoryless), ResourceUsage::READ),
                    ),
                }
                bind(what, encoder.dispatch_threads([2, 2, 1], [2, 2, 1]));
                encoder.end_encoding();
                ended(name, what, &command_buffer, fails);
                // A failed command buffer's dispatch that samples the texture records nothing.
                let texel = match at {
                    Some(0) => [FILL; 4],
                    _ => TEXEL,
                };
                let wanted: Vec<u8> = (0..4).flat_map(|_| texel).collect();
                assert_eq!(
                    texels(&destination, 2),
                    wanted,
                    "{name}: {what}: the destination"
                );
            }

            // A draw of `first_texel_fragment`, which reads fragment slot 0, the memoryless
            // texture at `at`, else the source at slot 0, or the encoder's use of it.
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let draws = [
                ("a draw that reads it", Some(0), true),
                (
                    "a draw whose fragment function does not use its slot",
                    Some(1),
                    false,
                ),
                ("a render encoder's use of it", None, true),
            ];
            for (what, at, fails) in draws {
                let color = color_target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                bind(what, encoder.set_vertex_buffer(Some(&positions), 0, 0));
                bind(what, encoder.set_vertex_buffer(Some(&colors), 0, 1));
                bind(what, encoder.set_fragment_texture(Some(&source), 0));
                bind(what, encoder.set_render_pipeline_state(&drawing));
                match at {
                    Some(slot) => bind(what, encoder.set_fragment_texture(Some(&memoryless), slot)),
                    None => bind(
                        what,
                        encoder.use_resource(Resource::Texture(&memoryless), ResourceUsage::READ),
                    ),
                }
                bind(
                    what,
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                );
                encoder.end_encoding();
                ended(name, what, &command_buffer, fails);
                // A failed command buffer's draw that reads the texture records nothing: the
                // pass's clear stands.
                let texel = match at {
                    Some(0) => [0, 0, 0, 255],
                    _ => TEXEL,
                };
                let seen = read(&color, 4);
                assert!(
                    seen.chunks(4).all(|pixel| pixel == texel),
                    "{name}: {what}: every pixel {texel:?}, read {:?}",
                    &seen[..4]
                );
            }

            // A pass whose 4-sample colour attachment resolves into a texture of `storage_mode`.
            let mut samples = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::RGBA8Unorm,
                4,
                4,
            );
            samples.sample_count = 4;
            samples.usage = TextureUsage::RENDER_TARGET;
            samples.storage_mode = StorageMode::Private;
            let samples = (device.new_texture_for_views(&samples))
                .unwrap_or_else(|error| panic!("{name}: the 4-sample target: {error}"));
            for (what, storage_mode, fails) in [
                (
                    "a pass that resolves into it",
                    StorageMode::Memoryless,
                    true,
                ),
                (
                    "a pass that resolves into a Private texture",
                    StorageMode::Private,
                    false,
                ),
            ] {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = storage_mode;
                let resolved = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the resolve texture: {error}"));
                let mut descriptor = crate::RenderPassDescriptor::default();
                let c = &mut descriptor.color_attachments[0];
                c.texture = Some(samples.clone());
                c.load_action = crate::LoadAction::Clear;
                c.store_action = crate::StoreAction::MultisampleResolve;
                c.resolve_texture = Some(resolved);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer.render_command_encoder(&descriptor))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                encoder.end_encoding();
                ended(name, what, &command_buffer, fails);
            }
            println!(
                "{name}: a dispatch and a draw that read a memoryless texture, each encoder's use \
                 of one, and a pass that resolves into one fail their command buffers with \
                 InvalidResource, the dispatch and the draw recording nothing; at a slot their \
                 functions do not use, the work runs, and a resolve into a Private texture \
                 completes"
            );
        });
    }

    #[test]
    fn every_device_makes_a_memoryless_texture_in_a_heap_an_image_of_its_own() {
        each_device(Label::MemorylessHeap, |name, _, device| {
            let mut d = target(StorageMode::Memoryless, 1);
            (d.width, d.height) = (64, 64);
            for class in [MemoryClass::Private, MemoryClass::Shared] {
                let block = (device.take_block(class, class.block_len()))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: 4 << 20,
                };
                for offset in [0, heap.len, 2 * heap.len + 1] {
                    let texture = (device.new_heap_texture_for_views(&d, heap, offset))
                        .unwrap_or_else(|error| panic!("{name}: {class:?} at {offset}: {error}"));
                    let object = TextureObject::object(&texture);
                    assert!(
                        object.placement().is_none() && object.heap_block() == Some(block.id),
                        "{name}: {class:?} at {offset}: an image of its own, in the heap's use"
                    );
                }
                if class == MemoryClass::Private {
                    let twin = target(StorageMode::Private, 1);
                    let past = device.new_heap_texture_for_views(&twin, heap, heap.len);
                    let past = past.map(drop);
                    assert!(
                        matches!(past, Err(Error::Refused(Refusal::HeapTexturePlace { .. }))),
                        "{name}: a Private texture placed past the heap's end: {past:?}"
                    );
                }
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    #[test]
    fn every_device_holds_a_memoryless_texture_in_a_private_texture_s_bytes() {
        let formats = [
            PixelFormat::RG16Float,
            PixelFormat::Depth32FloatStencil8,
            PixelFormat::RGBA16Float,
            PixelFormat::BGRA8Unorm,
        ];
        each_device(Label::MemorylessBytes, |name, _, device| {
            for pixel_format in formats {
                for (width, height) in [(1920, 1080), (3840, 2160)] {
                    let shaped = |storage_mode| {
                        let mut d = TextureDescriptor::new(
                            TextureType::Type2D,
                            pixel_format,
                            width,
                            height,
                        );
                        d.usage = TextureUsage::RENDER_TARGET;
                        d.storage_mode = storage_mode;
                        d
                    };
                    let shape = format!("{pixel_format:?} {width} x {height}");
                    let [memoryless, private] = [StorageMode::Memoryless, StorageMode::Private]
                        .map(|mode| {
                            (device.image_bytes(&shaped(mode)))
                                .unwrap_or_else(|error| panic!("{name}: {shape}: {error}"))
                        });
                    assert_eq!(
                        memoryless, private,
                        "{name}: {shape}: a Private one's bytes"
                    );
                    let texture = (device.new_texture_for_views(&shaped(StorageMode::Memoryless)))
                        .unwrap_or_else(|error| panic!("{name}: {shape}: {error}"));
                    let (bytes, dedicated) = memoryless;
                    println!(
                        "memoryless bytes: {name}: {shape}: {bytes} bytes ({:.2} MiB){}",
                        bytes as f64 / f64::from(1 << 20),
                        match dedicated {
                            true => ", an allocation of its own",
                            false => "",
                        }
                    );
                    drop(texture);
                }
            }
        });
    }

    #[test]
    fn transient_memoryless_fetches_in_place_and_falls_back_past_bound_or_without_own_inputs() {
        use crate::tests::command::on_device::each_device_with;
        use crate::tests::draw::on_device::{
            descriptor, examples, floats, read, readable, run, state, SIDE,
        };
        use crate::{
            ClearColor, ColorAttachmentDescriptor, Device, DeviceOptions, FunctionDescriptor,
            Library, LoadAction, PrimitiveType, RenderPassDescriptor, StageSource, StoreAction,
            Texture,
        };
        use ash::vk::ImageUsageFlags;
        use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};
        use std::sync::atomic::Ordering;

        let Some(vertex) = examples() else { return };
        let bitcode = match llvm_assemble_text(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define <{ <4 x i32> }> @step_c1(<4 x i32> noundef %0) local_unnamed_addr {
  %2 = add <4 x i32> %0, <i32 1, i32 2, i32 3, i32 4>
  %3 = insertvalue <{ <4 x i32> }> undef, <4 x i32> %2, 0
  ret <{ <4 x i32> }> %3
}
define <{ <4 x i32> }> @fold_c1(<4 x i32> noundef %0) local_unnamed_addr {
  %2 = insertvalue <{ <4 x i32> }> undef, <4 x i32> %0, 0
  ret <{ <4 x i32> }> %2
}
define <{ <4 x i32> }> @step_c4(<4 x i32> noundef %0) local_unnamed_addr {
  %2 = add <4 x i32> %0, <i32 1, i32 2, i32 3, i32 4>
  %3 = insertvalue <{ <4 x i32> }> undef, <4 x i32> %2, 0
  ret <{ <4 x i32> }> %3
}
define <{ <4 x i32> }> @fold_c4(<4 x i32> noundef %0) local_unnamed_addr {
  %2 = insertvalue <{ <4 x i32> }> undef, <4 x i32> %0, 0
  ret <{ <4 x i32> }> %2
}
!air.fragment = !{!0, !5, !9, !14}
!air.compile_options = !{!18}
!air.version = !{!19}
!air.language_version = !{!20}
!0 = !{ptr @step_c1, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"tag"}
!3 = !{!4}
!4 = !{i32 0, !"air.render_target", i32 1, !"air.arg_type_name", !"uint4", !"air.arg_name", !"tag"}
!5 = !{ptr @fold_c1, !6, !3}
!6 = !{!7}
!7 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"out"}
!9 = !{ptr @step_c4, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 4, i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"tag"}
!12 = !{!13}
!13 = !{i32 0, !"air.render_target", i32 4, !"air.arg_type_name", !"uint4", !"air.arg_name", !"tag"}
!14 = !{ptr @fold_c4, !6, !12}
!18 = !{!"air.compile.framebuffer_fetch_enable"}
!19 = !{i32 2, i32 8, i32 0}
!20 = !{!"Metal", i32 4, i32 0, i32 0}"#,
        ) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => return eprintln!("SKIPPED: {why}"),
            Err(error) => panic!("assembling transient fetch AIR: {error:?}"),
        };
        let lib = Library::from_air(&bitcode).expect("transient fetch library");
        let format = PixelFormat::RGBA32Uint;
        let descs = [
            ("step_c1", 1),
            ("fold_c1", 1),
            ("step_c4", 4),
            ("fold_c4", 4),
        ]
        .map(|(e, s)| {
            let mut d = descriptor(&vertex, "colored_fragment", format);
            let fn_desc = FunctionDescriptor::new(lib.function(e).unwrap());
            d.fragment = Some(StageSource::Function(fn_desc));
            d.color_attachments[s] = Some(ColorAttachmentDescriptor::new(format));
            d
        });
        let expected = [2u32, 4, 6, 8]
            .map(u32::to_le_bytes)
            .concat()
            .repeat((SIDE * SIDE) as usize);

        let check_device = |name: &str, device: Device| {
            let core = device.core();
            core.simulate_lazily_allocated
                .store(true, Ordering::Relaxed);
            device.grant_indices(IndexClass::Texture, 4096, 6).unwrap();
            let output = readable(&device, format, 1, 4096);
            let mut td = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let [sc1, fc1, sc4, fc4] = std::array::from_fn(|i| state(name, &device, &descs[i]));
            let queue = device.new_command_queue(4).unwrap();
            let run_fetch = |out: &Texture, slot: usize, target: Texture| {
                let mut p = RenderPassDescriptor::default();
                p.color_attachments[0].texture = Some(out.clone());
                p.color_attachments[slot].texture = Some(target);
                p.color_attachments[slot].load_action = LoadAction::Clear;
                p.color_attachments[slot].clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
                p.color_attachments[slot].store_action = StoreAction::DontCare;
                let (step, fold) = if slot == 1 {
                    (&sc1, &fc1)
                } else {
                    (&sc4, &fc4)
                };
                let cmd = queue.command_buffer().unwrap();
                let mut enc = cmd.render_command_encoder(&p).unwrap();
                enc.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                enc.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                for (pso, n) in [(step, 2), (fold, 1)] {
                    enc.set_render_pipeline_state(pso).unwrap();
                    for _ in 0..n {
                        let tri = PrimitiveType::Triangle;
                        enc.draw_primitives(tri, 0, 3, 1, 0).unwrap();
                    }
                }
                enc.end_encoding();
                drop(p);
                run(name, &cmd);
            };
            let tr_bit = ImageUsageFlags::TRANSIENT_ATTACHMENT;
            let is_tr = |t: &Texture| t.object().image_usage().contains(tr_bit);

            // Depth/stencil `Memoryless` attachments take transient lazy backing with or without
            // the attachment feedback loop.
            let mut dtd = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::Depth32FloatStencil8,
                SIDE,
                SIDE,
            );
            dtd.usage = TextureUsage::RENDER_TARGET;
            dtd.storage_mode = StorageMode::Memoryless;
            let depth = device.new_texture_for_views(&dtd).unwrap();
            let depth_is_tr = is_tr(&depth);
            assert!(
                depth_is_tr,
                "{name}: lazy depth target must take transient backing"
            );
            let mut dp = RenderPassDescriptor::default();
            dp.color_attachments[0].texture = Some(output.clone());
            dp.depth_attachment.texture = Some(depth.clone());
            dp.depth_attachment.load_action = LoadAction::Clear;
            dp.depth_attachment.store_action = StoreAction::DontCare;
            dp.stencil_attachment.texture = Some(depth);
            dp.stencil_attachment.load_action = LoadAction::Clear;
            dp.stencil_attachment.store_action = StoreAction::DontCare;
            let cmd = queue.command_buffer().unwrap();
            let enc = cmd.render_command_encoder(&dp).unwrap();
            enc.end_encoding();
            drop(dp);
            run(name, &cmd);

            let scratch = device.new_texture(&td, Some(4097)).unwrap();
            let may_transient = !core.feedback_loop || core.tile_image_color_read;
            let scratch_is_tr = is_tr(&scratch);
            assert!(
                may_transient || !scratch_is_tr,
                "{name}: ineligible device must stay pooled"
            );
            if !core.feedback_loop {
                assert!(
                    scratch_is_tr,
                    "{name}: lazy color target without feedback loop must take transient backing"
                );
            }

            if scratch_is_tr {
                use crate::tests::allocation_retries::{holds, idle, settle};
                // Fail the transient image's allocation, its first call and its retry, so transient
                // creation falls back to the pooled path.
                settle(&device);
                let _ahead = core.pool.hold_ahead();
                // An idle Private allocation present, with the idle clock held so it stays idle
                // until the take: the failed first call frees it inline, so its retry always comes,
                // whether or not another free lands between the first call and the retry.
                let _clock = core.pool.hold_idle_clock();
                let unit = MemoryClass::Private.block_len();
                let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
                let before = device.counters().metrics();
                core.fail_private.store(2, Ordering::Relaxed);
                let pooled = device.new_texture(&td, Some(4101)).unwrap();
                assert_eq!(core.fail_private.swap(0, Ordering::Relaxed), 0, "{name}");
                assert!(
                    !holds(&device, MemoryClass::Private, allocation),
                    "{name}: the idle allocation freed"
                );
                let now = device.counters().metrics();
                assert_eq!(
                    (
                        now.allocation_retries - before.allocation_retries,
                        now.allocation_retries_made - before.allocation_retries_made,
                    ),
                    (1, 0),
                    "{name}: the transient allocation's retry, failed (retries, retries made)"
                );
                assert!(!is_tr(&pooled), "{name}: transient OOM retries pooled");
                run_fetch(&output, 1, pooled);
                assert_eq!(
                    read(&output, 16),
                    expected,
                    "{name}: transient OOM fallback"
                );
            }

            run_fetch(&output, 1, scratch.clone());
            assert_eq!(read(&output, 16), expected, "{name}: slot 1 in-place");
            assert!(!scratch.has_transient_fallback());

            run_fetch(&output, 4, scratch.clone());
            assert_eq!(read(&output, 16), expected, "{name}: slot 4 fallback");
            assert_eq!(scratch.has_transient_fallback(), scratch_is_tr, "{name}");

            run_fetch(&output, 4, device.new_texture(&td, Some(4098)).unwrap());
            assert_eq!(read(&output, 16), expected, "{name}: slot 4 dropped handle");

            if !core.feedback_loop {
                core.linear_inputs_refused.store(true, Ordering::Relaxed);
                let align = device.minimum_linear_texture_alignment(format).unwrap();
                let pitch = (u64::from(SIDE) * 16).next_multiple_of(align.max(1));
                let (at, bytes) = (65_536, u64::from(SIDE) * pitch + 65_536);
                let block = device.take_block(MemoryClass::Shared, at + bytes).unwrap();
                let buffer = device.new_buffer(block.id, at, bytes, None).unwrap();
                let mut ltd = td;
                ltd.usage |= TextureUsage::SHADER_READ;
                ltd.storage_mode = StorageMode::Shared;
                let linear_out = buffer.new_texture(&ltd, Some(4099), 0, pitch).unwrap();
                let mixed = device.new_texture(&td, Some(4100)).unwrap();
                let mixed_is_tr = is_tr(&mixed);
                run_fetch(&linear_out, 1, mixed.clone());
                assert_eq!(
                    mixed.has_transient_fallback(),
                    mixed_is_tr && !linear_out.takes_input(),
                    "{name}: mixed pass fallback"
                );
                assert_eq!(read(&linear_out, 16), expected, "{name}: mixed pass");
                drop((mixed, linear_out, buffer));
                device.release_block(block).unwrap();
            }

            println!(
                "memoryless transient: {name}: feedback_loop={} tile_image={} \
                 depth_transient={depth_is_tr} color_transient={scratch_is_tr}",
                core.feedback_loop, core.tile_image_color_read
            );
        };

        let run_all = |n: &_, _: &_, d: Device| check_device(n, d);
        each_device(Label::MemorylessTransientFetch, run_all);
        let opts = || DeviceOptions {
            without: crate::floor::ATTACHMENT_READ_EXTENSIONS,
            ..Default::default()
        };
        each_device_with(Label::MemorylessTransientFetchWithoutLoop, opts, run_all);
    }
}
