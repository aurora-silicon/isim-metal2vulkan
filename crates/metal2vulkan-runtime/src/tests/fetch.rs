//! Framebuffer fetch (`[[color(n)]]`) on every device of the cfg's kind: a pass of N draws of one
//! triangle over the whole target, each reading the colour under it and writing a function of
//! it, which Metal orders draw after draw, so the target holds that function applied N times.
//! The fetch reads the attachment's texture at the fragment's own pixel: through the attachment
//! feedback loop, one by-region barrier inside the rendering before each fetching draw after the
//! first, the rendering not ended; on a device without it, in place through the attachment's
//! input attachment, one in-pass barrier before each, where the image takes the input attachment
//! usage; or through the image's shadow, one copy before each, the rendering ended and begun
//! again around it. Every form is counted.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::floor::ATTACHMENT_READ_EXTENSIONS;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, read, readable, run, state, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandQueue, Device,
        DeviceOptions, DrawKind, Error, ExportHandle, FunctionDescriptor, Gap, IndexBuffer,
        IndexClass, IndexType, Instance, Library, LoadAction, MemoryClass, PixelFormat, PlaneSpec,
        PrimitiveType, Region, RenderPassDescriptor, RenderPipelineDescriptor, StageSource,
        StorageMode, SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace,
        TextureType, TextureUsage, VisibilityResultMode,
    };
    use metal2vulkan::metal::{BlendFactor, ColorWriteMask};
    use metal2vulkan_devtools::{engine_dir, llvm_assemble_text, AssembleError};

    /// The draw counts of the passes, each over a target of its own.
    const DRAWS: [u32; 2] = [1, 4];

    /// The opaque handle of this host.
    const OPAQUE: ExportHandle = match cfg!(windows) {
        true => ExportHandle::OpaqueWin32,
        false => ExportHandle::OpaqueFd,
    };

    /// The handles a surface plane is made over, where the device exports them.
    #[cfg(unix)]
    const HANDLES: [ExportHandle; 2] = [OPAQUE, ExportHandle::DmaBuf];
    #[cfg(not(unix))]
    const HANDLES: [ExportHandle; 1] = [OPAQUE];

    /// `colored_vertex` with `fragment` of the owned fixture `engine/<fixture>.ll`, into one
    /// colour attachment of `format`; `None` where `llvm-as` is missing.
    fn fetching(
        fixture: &str,
        fragment: &str,
        format: PixelFormat,
    ) -> Option<RenderPipelineDescriptor> {
        let vertex: Library = examples()?;
        let engine = library(&engine_dir().join(format!("{fixture}.ll")))?;
        let mut d = descriptor(&vertex, "colored_fragment", format);
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (engine.function(fragment)).expect("the function"),
        )));
        Some(d)
    }

    /// What a pass of draws changed: barriers, draws through the loop, copies into shadows and
    /// their bytes, barriers inside the rendering, and renderings ended and begun again.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Counted {
        barriers: u64,
        loop_reads: u64,
        in_place_reads: u64,
        copies: u64,
        copy_bytes: u64,
        in_pass_barriers: u64,
        interrupts: u64,
    }

    /// How a fetching draw reads its attachment.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Form {
        /// Through the attachment feedback loop.
        Loop,
        /// In place, through the attachment's input attachment.
        InPlace { ordered: bool },
        /// In place, through coherent `VK_EXT_shader_tile_image` reads.
        TileImage,
        /// Through a copy into the image's shadow.
        Copy,
    }

    impl Form {
        fn name(self) -> &'static str {
            match self {
                Form::Loop => "the feedback loop",
                Form::InPlace { ordered: true } => "the ordered input attachment, in place",
                Form::InPlace { ordered: false } => "the input attachment, in place",
                Form::TileImage => "shader tile image, in place",
                Form::Copy => "copies into the shadow",
            }
        }
    }

    /// The form of a fetch of a target whose image takes the feedback usage (`looped`), or, on a
    /// device without the loop, the input attachment usage, where the read may go in place
    /// (`inputs`).
    fn form(device: &Device, looped: bool, inputs: bool) -> Form {
        match (
            device.core().tile_image_color_read,
            device.core().render_pass_inputs,
            looped,
            inputs,
        ) {
            (true, _, _, true) => Form::TileImage,
            (_, true, _, true) => Form::InPlace {
                ordered: device.core().raster_order,
            },
            (_, _, true, _) => Form::Loop,
            (_, _, false, true) => Form::InPlace {
                ordered: device.core().raster_order,
            },
            (_, _, false, false) => Form::Copy,
        }
    }

    /// Whether a fetch of `color` on `device` reads in place where the function's read may:
    /// through coherent tile-image reads on a feedback-loop device, or through input attachments
    /// on a device using render-pass inputs.
    fn inputs(device: &Device, color: &Texture) -> bool {
        device.core().tile_image_color_read
            || (device.core().render_pass_inputs && color.takes_input())
    }

    /// A pass over `color`, cleared to `clear`, of `draws` draws of the triangle over the whole
    /// target through `state`: its result, and what it counted. The new target's move home is
    /// recorded first, in a submission of its own.
    fn pass_of(
        at: (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        color: &Texture,
        clear: ClearColor,
        draws: u32,
    ) -> (Result<(), Error>, Counted) {
        pass_at(at, state, (color, [0, 0]), clear, draws, 1)
    }

    /// [`pass_of`] over `color` from its slice `place[0]`, the pass's
    /// `render_target_array_length` `place[1]`, with `instances` overlapping triangles per draw.
    fn pass_at(
        at: (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        place: (&Texture, [u32; 2]),
        clear: ClearColor,
        draws: u32,
        instances: u32,
    ) -> (Result<(), Error>, Counted) {
        pass_with_red(at, state, place, clear, draws, instances, &[0.0])
    }

    /// All three vertices have the same red value, one for the pass or one per draw.
    fn pass_with_red(
        at: (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        place: (&Texture, [u32; 2]),
        clear: ClearColor,
        draws: u32,
        instances: u32,
        red: &[f32],
    ) -> (Result<(), Error>, Counted) {
        let colors: Vec<_> = red.iter().map(|&x| [x, 0.0, 0.0, 0.0]).collect();
        pass_with_colors(at, state, place, clear, draws, instances, &colors)
    }

    /// All three vertices have the same RGBA value, one for the pass or one per draw.
    fn pass_with_colors(
        (name, device, queue): (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        (color, [slice, layers]): (&Texture, [u32; 2]),
        clear: ClearColor,
        draws: u32,
        instances: u32,
        rgba: &[[f32; 4]],
    ) -> (Result<(), Error>, Counted) {
        pass_with_triangles(
            (name, device, queue),
            state,
            (color, [slice, layers]),
            clear,
            draws,
            (1, instances, None),
            rgba,
        )
    }

    /// `triangles` whole-target triangles a draw, each vertex's RGBA `rgba`'s value for the pass or
    /// its draw's.
    fn pass_with_triangles(
        (name, device, queue): (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        (color, [slice, layers]): (&Texture, [u32; 2]),
        clear: ClearColor,
        draws: u32,
        (triangles, instances, visibility): (u32, u32, Option<&Buffer>),
        rgba: &[[f32; 4]],
    ) -> (Result<(), Error>, Counted) {
        let mut buffers = Buffers::new(device);
        let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let positions = buffers.of(device, &floats(&whole.repeat(triangles as usize)));
        assert!(rgba.len() == 1 || rgba.len() == draws as usize);
        let vertices = 3 * triangles as usize;
        let values: Vec<[f32; 4]> = (rgba.iter())
            .flat_map(|&c| std::iter::repeat_n(c, vertices))
            .collect();
        let colors = buffers.of(device, &floats(values.as_flattened()));
        let upload = queue.command_buffer().expect("a command buffer");
        (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
        run(name, &upload);
        let counters = device.counters();
        settled(device);
        let before = counters.metrics();
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        c.slice = slice;
        c.load_action = LoadAction::Clear;
        c.clear_color = clear;
        d.render_target_array_length = layers;
        d.visibility_result_buffer = visibility.cloned();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let set = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        set(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        set(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        set(encoder.set_render_pipeline_state(state));
        if visibility.is_some() {
            set(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
        }
        let mut drew = Ok(());
        for draw in 0..draws {
            if rgba.len() > 1 && draw != 0 {
                let offset = u64::from(draw) * (vertices * size_of::<[f32; 4]>()) as u64;
                set(encoder.set_vertex_buffer_offset(offset, 1));
            }
            drew = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3 * triangles, instances, 0);
            if drew.is_err() {
                break;
            }
        }
        encoder.end_encoding();
        run(name, &command_buffer);
        let after = counters.metrics();
        let counted = Counted {
            barriers: after.barriers - before.barriers,
            loop_reads: after.attachment_loop_reads - before.attachment_loop_reads,
            in_place_reads: after.attachment_in_place_reads - before.attachment_in_place_reads,
            copies: after.attachment_read_copies - before.attachment_read_copies,
            copy_bytes: after.attachment_read_copy_bytes - before.attachment_read_copy_bytes,
            in_pass_barriers: after.in_pass_barriers - before.in_pass_barriers,
            interrupts: after.rendering_interrupts - before.rendering_interrupts,
        };
        (drew, counted)
    }

    /// What a pass of `draws` fetching draws counts beyond a pass of one, in `form`, copies of
    /// `texel` bytes a texel, and the loop reads it counts itself.
    fn more(form: Form, draws: u32, texel: u64) -> (Counted, u64) {
        let later = u64::from(draws - 1);
        let bytes = u64::from(SIDE * SIDE) * texel;
        let none = Counted {
            barriers: 0,
            loop_reads: 0,
            in_place_reads: 0,
            copies: 0,
            copy_bytes: 0,
            in_pass_barriers: 0,
            interrupts: 0,
        };
        match form {
            // One by-region barrier inside the rendering before each fetching draw after the
            // first, which it does not end; every draw through the loop.
            Form::Loop => (
                Counted {
                    barriers: later,
                    loop_reads: later,
                    in_pass_barriers: later,
                    ..none
                },
                u64::from(draws),
            ),
            // Without rasterization order every draw pays a barrier.
            Form::InPlace { ordered: false } => (
                Counted {
                    barriers: later,
                    in_place_reads: later,
                    in_pass_barriers: later,
                    ..none
                },
                0,
            ),
            // An ordered input attachment pays only for the load. A coherent tile-image
            // read needs no barrier. Neither adds a barrier beyond the first draw.
            Form::InPlace { ordered: true } | Form::TileImage => (
                Counted {
                    in_place_reads: later,
                    ..none
                },
                0,
            ),
            // One copy of the whole target before each, between two barriers of its own, the
            // rendering ended and begun again around it.
            Form::Copy => (
                Counted {
                    barriers: 2 * later,
                    copies: later,
                    copy_bytes: later * bytes,
                    interrupts: later,
                    ..none
                },
                0,
            ),
        }
    }

    /// The texels of `texture`, `texel` bytes each, through a blit into a Shared buffer: a
    /// surface plane's bytes, which the host reads no other way.
    fn blitted(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        texture: &Texture,
        texel: u64,
    ) -> Vec<u8> {
        let len = u64::from(SIDE * SIDE) * texel;
        let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
        let out = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(SIDE) * texel,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [SIDE, SIDE, 1],
            &out,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        encoder.end_encoding();
        run(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, `len` bytes long, and no GPU work uses it.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
    }

    /// The `half` of `2^e`, a normal number: its exponent field alone.
    fn half_power(e: i32) -> u16 {
        ((e + 15) as u16) << 10
    }

    /// The difference of two passes' counts.
    fn less(a: Counted, b: Counted) -> Counted {
        Counted {
            barriers: a.barriers - b.barriers,
            loop_reads: a.loop_reads - b.loop_reads,
            in_place_reads: a.in_place_reads - b.in_place_reads,
            copies: a.copies - b.copies,
            copy_bytes: a.copy_bytes - b.copy_bytes,
            in_pass_barriers: a.in_pass_barriers - b.in_pass_barriers,
            interrupts: a.interrupts - b.interrupts,
        }
    }

    /// An ordinary draw in one scissor must not force a full restart in another. Neither
    /// a second ordinary draw nor a disjoint fetch can erase the first draw's hazard.
    #[test]
    fn split_fetch_checks_all_intervening_scissors() {
        use crate::ScissorRect;
        let format = PixelFormat::RGBA32Uint;
        let (Some(fetch), Some(seed)) = (
            fetching("exf_fetch_count", "exf_fetch_count", format),
            fetching("mli_memoryless_step", "mli_count_seed", format),
        ) else {
            return;
        };
        each_device(Label::FetchScissors, |name, _, device| {
            if !device.core().render_pass_inputs || device.core().raster_order {
                return;
            }
            device.grant_indices(IndexClass::Texture, 4096, 1).unwrap();
            let color = readable(&device, format, 1, 4096);
            if !color.takes_input() {
                return;
            }
            let fetch = state(name, &device, &fetch);
            let seed = state(name, &device, &seed);
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let xyz = buffers.of(&device, &floats(&whole.repeat(2)));
            let colors = buffers.of(&device, &floats(&[0.0; 24]));
            let indices = buffers.of(&device, &[0, 0, 1, 0, 2, 0, 0, 0, 1, 0, 2, 0]);
            let queue = device.new_command_queue(4).unwrap();
            let mut pass = RenderPassDescriptor::default();
            let target = &mut pass.color_attachments[0];
            target.texture = Some(color.clone());
            target.load_action = LoadAction::Clear;
            target.clear_color = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            };
            let counters = device.counters();
            // Finish with either another split or a single triangle recorded whole.
            for (indexed, last) in [(false, 6), (true, 6), (false, 3), (true, 3)] {
                let before = counters.metrics();
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass).unwrap();
                encoder.set_vertex_buffer(Some(&xyz), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                // The first split orders the load. Columns 6–7 are clear of both writes,
                // but column 1 overlaps the first even after the second split.
                for (pipeline, x, width, n) in [
                    (&fetch, 0, 8, 6),
                    (&seed, 0, 2, 3),
                    (&seed, 4, 2, 3),
                    (&fetch, 6, 2, 6),
                    (&fetch, 1, 2, last),
                ] {
                    encoder.set_scissor_rect(ScissorRect {
                        x,
                        y: 0,
                        width,
                        height: u64::from(SIDE),
                    });
                    encoder.set_render_pipeline_state(pipeline).unwrap();
                    if indexed {
                        let index = IndexBuffer {
                            buffer: &indices,
                            offset: 0,
                            index_type: IndexType::UInt16,
                        };
                        encoder
                            .draw_indexed_primitives(PrimitiveType::Triangle, n, index, 1, 0, 0)
                            .unwrap();
                    } else {
                        encoder
                            .draw_primitives(PrimitiveType::Triangle, 0, n, 1, 0)
                            .unwrap();
                    }
                }
                encoder.end_encoding();
                run(name, &command);
                let after = counters.metrics();
                assert_eq!(
                    after.fetch_restarts_skipped - before.fetch_restarts_skipped,
                    1
                );
                assert_eq!(after.rendering_interrupts - before.rendering_interrupts, 2);
                // One triangle maps n to 3n + 1 in each lane, two to 9n + 4.
                let (one, four) = if last == 6 { (13, 40) } else { (4, 13) };
                let row: Vec<_> = [1u32, one, four, 4, 1, 1, 40, 40]
                    .into_iter()
                    .flat_map(|n| (1..=4).flat_map(move |k| (n * k).to_le_bytes()))
                    .collect();
                assert_eq!(
                    read(&color, 16),
                    row.repeat(SIDE as usize),
                    "{name}: indexed={indexed}, last={last}"
                );
            }
        });
    }

    #[test]
    fn overlapping_fetches_in_one_draw_see_both_writes_in_place() {
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        each_device(Label::FetchOverlapping, |name, _, device| {
            if device.core().feedback_loop || device.core().raster_order {
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .expect("a texture index");
            let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4096);
            if !color.takes_input() {
                return;
            }
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let (drew, counted) = pass_with_triangles(
                (name, &device, &queue),
                &state,
                (&color, [0, 0]),
                clear,
                1,
                (2, 1, None),
                &[[0.0; 4]],
            );
            drew.expect("one draw with two fully overlapping triangles");
            assert_eq!(
                counted.in_place_reads, 2,
                "{name}: one input read per triangle"
            );
            assert_eq!(counted.copies, 0, "{name}: no shadow copies");
            let texel: Vec<u8> = [4u32, 8, 12, 25]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                read(&color, 16),
                texel.repeat((SIDE * SIDE) as usize),
                "{name}"
            );

            // A second split draw in the same rendering still orders every triangle,
            // but no longer needs to store and reload the attachment between draws.
            let counters = device.counters();
            let before = counters.metrics().fetch_restarts_skipped;
            let (drew, pair) = pass_with_triangles(
                (name, &device, &queue),
                &state,
                (&color, [0, 0]),
                clear,
                2,
                (2, 1, None),
                &[[0.0; 4]],
            );
            drew.expect("two split draws");
            assert_eq!(pair.in_place_reads, 4, "{name}: four triangles");
            assert_eq!(pair.copies, 0, "{name}: no shadow copies");
            assert_eq!(
                pair.interrupts, counted.interrupts,
                "{name}: no new restart"
            );
            assert_eq!(
                counters.metrics().fetch_restarts_skipped - before,
                1,
                "{name}: only the second draw can skip its restart"
            );
            let texel: Vec<u8> = [40u32, 80, 120, 241]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                read(&color, 16),
                texel.repeat((SIDE * SIDE) as usize),
                "{name}: both draws see every earlier write"
            );

            let mut buffers = Buffers::new(&device);
            let visibility = buffers.of(&device, &[0; 8]);
            let (drew, counted) = pass_with_triangles(
                (name, &device, &queue),
                &state,
                (&color, [0, 0]),
                clear,
                1,
                (2, 1, Some(&visibility)),
                &[[0.0; 4]],
            );
            drew.expect("the first draw of a visibility segment");
            assert_eq!(
                counted.in_place_reads, 1,
                "{name}: leave the query's first draw intact"
            );
            let contents = visibility.contents().expect("shared visibility result");
            // SAFETY: the buffer holds eight bytes and the render commands finished in `run`.
            let samples = unsafe { contents.as_ptr().cast::<u64>().read_unaligned() };
            assert_eq!(u64::from_le(samples), u64::from(2 * SIDE * SIDE), "{name}");
        });
    }

    /// Two instances of one fetching draw over the same pixels, as Core Animation fills a path's
    /// coverage: without rasterization order each instance is a draw of its own, so the second
    /// reads what the first wrote, and with two triangles an instance, each of those too. The
    /// pass's second such draw follows the first one's last instance with no restart
    /// (`Metrics::fetch_restarts_skipped`).
    #[test]
    fn overlapping_instances_of_one_fetch_draw_see_both_writes_in_place() {
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        each_device(Label::FetchOverlappingInstances, |name, _, device| {
            if device.core().feedback_loop || device.core().raster_order {
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .expect("a texture index");
            let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4096);
            if !color.takes_input() {
                return;
            }
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            for (draws, triangles) in [(1, 1), (1, 2), (2, 1)] {
                let what = format!("{name}: {draws} draws of 2 instances of {triangles} triangles");
                let before = device.counters().metrics().fetch_restarts_skipped;
                let (drew, counted) = pass_with_triangles(
                    (name, &device, &queue),
                    &state,
                    (&color, [0, 0]),
                    clear,
                    draws,
                    (triangles, 2, None),
                    &[[0.0; 4]],
                );
                drew.unwrap_or_else(|error| panic!("{what}: {error}"));
                let skipped = device.counters().metrics().fetch_restarts_skipped - before;
                let fetches = 2 * draws * triangles;
                assert_eq!(counted.in_place_reads, u64::from(fetches), "{what}: reads");
                assert_eq!(counted.copies, 0, "{what}: no shadow copies");
                assert_eq!(skipped, u64::from(draws - 1), "{what}: restarts left out");
                assert_eq!(read(&color, 16), counted_texels(fetches), "{what}");
            }
        });
    }

    /// A four-vertex strip over the whole target, `strip_vertex`, whose fragments write its
    /// `[[instance_id]]`: `strip_fragment` adds it to three times the attachment it fetches,
    /// `strip_plain` writes it alone. `None` where nothing here assembles it.
    fn strips() -> Option<Library> {
        let bitcode = match llvm_assemble_text(
            r#"target datalayout = "e-p:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-v128:128:128"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, i32 }> @strip_vertex(i32 %id, i32 %instance) memory(none) {
  %right = and i32 %id, 1
  %left = icmp eq i32 %right, 0
  %x = select i1 %left, float -1.000000e+00, float 1.000000e+00
  %low = icmp ult i32 %id, 2
  %y = select i1 %low, float -1.000000e+00, float 1.000000e+00
  %across = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %x, i64 0
  %position = insertelement <4 x float> %across, float %y, i64 1
  %a = insertvalue <{ <4 x float>, i32 }> poison, <4 x float> %position, 0
  %b = insertvalue <{ <4 x float>, i32 }> %a, i32 %instance, 1
  ret <{ <4 x float>, i32 }> %b
}

define <4 x i32> @strip_fragment(<4 x i32> %count, i32 %instance) memory(none) {
  %three = mul <4 x i32> %count, splat (i32 3)
  %one = insertelement <4 x i32> poison, i32 %instance, i64 0
  %all = shufflevector <4 x i32> %one, <4 x i32> poison, <4 x i32> zeroinitializer
  %sum = add <4 x i32> %three, %all
  ret <4 x i32> %sum
}

define <4 x i32> @strip_plain(i32 %instance) memory(none) {
  %one = insertelement <4 x i32> poison, i32 %instance, i64 0
  %all = shufflevector <4 x i32> %one, <4 x i32> poison, <4 x i32> zeroinitializer
  ret <4 x i32> %all
}

define <4 x i32> @save_other(<4 x i32> %color) memory(none) {
  %saved = add <4 x i32> %color, splat (i32 5)
  ret <4 x i32> %saved
}

define <4 x i32> @add_both(<4 x i32> %color, <4 x i32> %saved) memory(none) {
  %sum = add <4 x i32> %color, %saved
  ret <4 x i32> %sum
}

!air.vertex = !{!0}
!air.fragment = !{!7, !16, !19, !23}
!air.version = !{!12}
!air.language_version = !{!13}
!air.compile_options = !{!14}
!0 = !{ptr @strip_vertex, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"generated(8instancej)", !"air.arg_type_name", !"uint", !"air.arg_name", !"instance"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!6 = !{i32 1, !"air.instance_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"instance"}
!7 = !{ptr @strip_fragment, !8, !9}
!8 = !{!15}
!9 = !{!10, !11}
!10 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"count"}
!11 = !{i32 1, !"air.fragment_input", !"generated(8instancej)", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"instance"}
!12 = !{i32 2, i32 8, i32 0}
!13 = !{!"Metal", i32 4, i32 0, i32 0}
!14 = !{!"air.compile.framebuffer_fetch_enable"}
!15 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4"}
!16 = !{ptr @strip_plain, !8, !17}
!17 = !{!18}
!18 = !{i32 0, !"air.fragment_input", !"generated(8instancej)", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"instance"}
!19 = !{ptr @save_other, !20, !22}
!20 = !{!21}
!21 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"uint4"}
!22 = !{!10}
!23 = !{ptr @add_both, !8, !24}
!24 = !{!10, !25}
!25 = !{i32 1, !"air.render_target", i32 1, !"air.arg_type_name", !"uint4", !"air.arg_name", !"saved"}"#,
        ) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return None;
            }
            Err(error) => panic!("the strip's functions: {error:?}"),
        };
        Some(Library::from_air(&bitcode).expect("the strip's library"))
    }

    /// A four-vertex strip over the whole target, `instances` of it from a base instance other
    /// than 0, as Core Animation draws a path's coverage, whose fragments write
    /// `count * 3 + [[instance_id]]`: every texel holds that of each instance in Metal's order
    /// only where both triangles use their instance's own `[[instance_id]]` and follow the
    /// preceding instance. The second draw, indexed, needs no restart after the first.
    #[test]
    fn instances_of_a_fetching_strip_draw_in_order_under_their_own_ids() {
        let Some(library) = strips() else { return };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let format = PixelFormat::RGBA32Uint;
        let mut desc = RenderPipelineDescriptor::new(function("strip_vertex"));
        desc.fragment = Some(function("strip_fragment"));
        desc.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        each_device(Label::FetchInstancedStrip, |name, _, device| {
            if device.core().feedback_loop || device.core().raster_order {
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .expect("a texture index");
            let color = readable(&device, format, 1, 4096);
            if !color.takes_input() {
                return;
            }
            let state = state(name, &device, &desc);
            let mut buffers = Buffers::new(&device);
            let strip = buffers.of(&device, &[0u16, 1, 2, 3].map(u16::to_le_bytes).concat());
            let indices = IndexBuffer {
                buffer: &strip,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let command = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let target = &mut pass.color_attachments[0];
            target.texture = Some(color.clone());
            target.load_action = LoadAction::Clear;
            target.clear_color = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let before = device.counters().metrics();
            let mut encoder = command
                .render_command_encoder(&pass)
                .expect("a render encoder");
            encoder
                .set_render_pipeline_state(&state)
                .expect("the pipeline state");
            encoder
                .draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 2, 3)
                .expect("instances 3 and 4");
            encoder
                .draw_indexed_primitives(PrimitiveType::TriangleStrip, 4, indices, 3, 0, 5)
                .expect("instances 5 to 7");
            encoder.end_encoding();
            run(name, &command);
            let after = device.counters().metrics();
            assert_eq!(
                after.attachment_in_place_reads - before.attachment_in_place_reads,
                5 * 2,
                "{name}: one input read per triangle of each instance"
            );
            assert_eq!(
                after.rendering_interrupts - before.rendering_interrupts,
                1,
                "{name}: only the first split restarts"
            );
            assert_eq!(
                after.fetch_restarts_skipped - before.fetch_restarts_skipped,
                1,
                "{name}: the second draw needs no restart"
            );
            let texel: Vec<u8> = [0u32, 0, 0, 1]
                .into_iter()
                .map(|count| (3..8).fold(count, |count, instance| count * 3 + instance))
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                read(&color, 16),
                texel.repeat((SIDE * SIDE) as usize),
                "{name}"
            );
        });
    }

    /// Scale the first triangle of the strip to cover the entire target without
    /// splitting the draw into two pieces.
    fn first_triangle_viewport() -> crate::Viewport {
        let side = f64::from(SIDE);
        crate::Viewport {
            origin_x: 0.0,
            origin_y: -side,
            width: 2.0 * side,
            height: 2.0 * side,
            znear: 0.0,
            zfar: 1.0,
        }
    }

    /// Single-triangle strips, which are recorded whole, as Core Animation blits a path's
    /// coverage where its clip leaves one: after an ordinary draw over the same pixels one
    /// restarts the rendering, as a split draw does, and reads what that draw wrote. One after
    /// another fetching draw, or first in its pass, restarts nothing, and a draw of no vertices or
    /// no instances neither restarts nor comes between two that fetch.
    #[test]
    fn a_fetch_draw_recorded_whole_restarts_after_an_ordinary_draw_alone() {
        let Some(library) = strips() else { return };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let format = PixelFormat::RGBA32Uint;
        let [plain, fetch] = ["strip_plain", "strip_fragment"].map(|fragment| {
            let mut desc = RenderPipelineDescriptor::new(function("strip_vertex"));
            desc.fragment = Some(function(fragment));
            desc.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
            desc
        });
        each_device(Label::FetchWholeStrip, |name, _, device| {
            if device.core().feedback_loop || device.core().raster_order {
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .expect("a texture index");
            let color = readable(&device, format, 1, 4096);
            if !color.takes_input() {
                return;
            }
            let [plain, fetch] = [&plain, &fetch].map(|desc| state(name, &device, desc));
            let queue = device.new_command_queue(4).expect("a queue");
            // Each pass's draws, whether each fetches, its vertices and instances and its base
            // instance, and the pass's restarts.
            let (one, no_vertices, no_instances) = ([3, 1], [0, 1], [3, 0]);
            for (draws, restarts) in [
                (&[(true, one, 5), (true, one, 6)][..], 0),
                (&[(false, one, 3), (true, one, 5), (true, one, 6)], 1),
                (
                    &[
                        (true, one, 4),
                        (false, one, 3),
                        (true, one, 5),
                        (true, one, 6),
                    ],
                    1,
                ),
                (
                    &[
                        (true, one, 4),
                        (false, one, 3),
                        (true, no_vertices, 5),
                        (true, no_instances, 6),
                    ],
                    0,
                ),
                (
                    &[
                        (true, one, 4),
                        (false, no_vertices, 3),
                        (false, no_instances, 3),
                        (true, one, 5),
                    ],
                    0,
                ),
            ] {
                let what = format!("{name}: {draws:?}");
                let command = queue.command_buffer().expect("a command buffer");
                let mut pass = RenderPassDescriptor::default();
                let target = &mut pass.color_attachments[0];
                target.texture = Some(color.clone());
                target.load_action = LoadAction::Clear;
                target.clear_color = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let before = device.counters().metrics();
                let mut encoder = command
                    .render_command_encoder(&pass)
                    .expect("a render encoder");
                encoder.set_viewport(first_triangle_viewport()).unwrap();
                for &(fetches, [vertices, instances], base) in draws {
                    encoder
                        .set_render_pipeline_state(if fetches { &fetch } else { &plain })
                        .expect("the pipeline state");
                    encoder
                        .draw_primitives(PrimitiveType::TriangleStrip, 0, vertices, instances, base)
                        .unwrap_or_else(|error| panic!("{what}: instance {base}: {error}"));
                }
                encoder.end_encoding();
                run(name, &command);
                let after = device.counters().metrics();
                let drawn = || draws.iter().filter(|(_, counts, _)| !counts.contains(&0));
                assert_eq!(
                    after.attachment_in_place_reads - before.attachment_in_place_reads,
                    drawn().filter(|(fetches, ..)| *fetches).count() as u64,
                    "{what}: one input read per fetching draw"
                );
                assert_eq!(
                    after.rendering_interrupts - before.rendering_interrupts,
                    restarts,
                    "{what}: restarts"
                );
                let texel: Vec<u8> = [0u32, 0, 0, 1]
                    .into_iter()
                    .map(|clear| {
                        drawn().fold(
                            clear,
                            |count, &(fetches, _, base)| {
                                if fetches {
                                    count * 3 + base
                                } else {
                                    base
                                }
                            },
                        )
                    })
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(
                    read(&color, 16),
                    texel.repeat((SIDE * SIDE) as usize),
                    "{what}"
                );
            }
        });
    }

    /// A draw fetching color 0 is followed by a draw fetching both colors. The first
    /// read of color 1 must see its last write or, if masked off, its clear. Repeating
    /// that draw or returning to just color 0 needs no further restart.
    #[test]
    fn a_fetch_of_another_color_sees_its_last_write_or_clear() {
        let Some(library) = strips() else { return };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let format = PixelFormat::RGBA32Uint;
        let pipeline = |fragment, output| {
            let mut desc = RenderPipelineDescriptor::new(function("strip_vertex"));
            desc.fragment = Some(function(fragment));
            for (slot, attachment) in desc.color_attachments[..2].iter_mut().enumerate() {
                let mut color = ColorAttachmentDescriptor::new(format);
                if slot != output {
                    color.write_mask = ColorWriteMask::NONE;
                }
                *attachment = Some(color);
            }
            desc
        };
        let descriptors = [
            pipeline("save_other", 1),
            pipeline("strip_fragment", 0),
            pipeline("add_both", 0),
            pipeline("strip_plain", 0),
        ];
        each_device(Label::FetchOtherColor, |name, _, device| {
            if device.core().feedback_loop || device.core().raster_order {
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .expect("two attachment indices");
            let colors = [4096, 4097].map(|slot| readable(&device, format, 1, slot));
            if !colors.iter().all(|color| color.takes_input()) {
                return;
            }
            let [save, triple, add, plain] =
                descriptors.each_ref().map(|d| state(name, &device, d));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut pass = RenderPassDescriptor::default();
            for (slot, texture) in colors.iter().enumerate() {
                let color = &mut pass.color_attachments[slot];
                color.texture = Some(texture.clone());
                color.load_action = LoadAction::Clear;
                color.clear_color = ClearColor {
                    red: 1.0,
                    green: 2.0,
                    blue: 3.0,
                    alpha: 4.0,
                };
            }
            // Also put ordinary writes in the left two columns. The first add on the
            // right still needs a restart for color 1. The second does not.
            for (vertices, write, left) in [
                (4, true, 0),
                (4, false, 0),
                (3, true, 0),
                (3, false, 0),
                (4, true, 2),
            ] {
                let what = format!("{name}: {vertices} vertices, write {write}, left {left}");
                let before = device.counters().metrics();
                let command = queue.command_buffer().expect("a command buffer");
                let mut encoder = command.render_command_encoder(&pass).expect("an encoder");
                if vertices == 3 {
                    encoder.set_viewport(first_triangle_viewport()).unwrap();
                }
                let side = u64::from(SIDE);
                let mut draw = |pipeline, x, width| {
                    encoder.set_scissor_rect(crate::ScissorRect {
                        x,
                        y: 0,
                        width,
                        height: side,
                    });
                    encoder
                        .set_render_pipeline_state(pipeline)
                        .expect("the pipeline state");
                    encoder
                        .draw_primitives(PrimitiveType::TriangleStrip, 0, vertices, 1, 0)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                };
                draw(if write { &save } else { &triple }, 0, side);
                for _ in 0..2 {
                    if left != 0 {
                        draw(&plain, 0, left);
                    }
                    draw(&add, left, side - left);
                }
                draw(&triple, left, side - left);
                encoder.end_encoding();
                run(name, &command);
                let after = device.counters().metrics();
                let texel: Vec<_> = [1u32, 2, 3, 4]
                    .into_iter()
                    .map(|initial| {
                        let saved = if write { initial + 5 } else { initial };
                        let base = if write { initial } else { initial * 3 };
                        3 * (base + 2 * saved)
                    })
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let mut row = texel.repeat(SIDE as usize);
                row[..left as usize * 16].fill(0);
                assert_eq!(read(&colors[0], 16), row.repeat(SIDE as usize), "{what}");
                // The first split also restarts to order the load.
                assert_eq!(
                    after.rendering_interrupts - before.rendering_interrupts,
                    u64::from(vertices == 4) + 1,
                    "{what}: restarts"
                );
            }
        });
    }

    /// Color 0 reads in place and color 4 reads through a shadow. The first draw populates the
    /// shadow, then writes over the same pixels before the split draw restarts the render pass.
    #[test]
    fn splitting_a_fetch_draw_keeps_earlier_writes_visible_to_its_shadow() {
        let Some(vertex) = examples() else { return };
        let bitcode = match llvm_assemble_text(
            r#"target datalayout = "e-p:64:64-i1:8:8-i8:8-i16:16-i32:32-i64:64-v128:128:128"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x i32>, <4 x i32> }> @fetch_mixed(<4 x i32> %in_place, <4 x i32> %shadow) memory(none) {
  %first = add <4 x i32> %in_place, splat (i32 1)
  %last = add <4 x i32> %shadow, splat (i32 1)
  %a = insertvalue <{ <4 x i32>, <4 x i32> }> poison, <4 x i32> %first, 0
  %b = insertvalue <{ <4 x i32>, <4 x i32> }> %a, <4 x i32> %last, 1
  ret <{ <4 x i32>, <4 x i32> }> %b
}

!air.fragment = !{!0}
!air.version = !{!7}
!air.language_version = !{!8}
!air.compile_options = !{!9}
!0 = !{ptr @fetch_mixed, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4"}
!3 = !{!"air.render_target", i32 4, i32 0, !"air.arg_type_name", !"uint4"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"in_place"}
!6 = !{i32 1, !"air.render_target", i32 4, !"air.arg_type_name", !"uint4", !"air.arg_name", !"shadow"}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
!9 = !{!"air.compile.framebuffer_fetch_enable"}"#,
        ) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("mixed fetch shader: {error:?}"),
        };
        let fragment = Library::from_air(&bitcode).expect("the mixed fetch library");
        let format = PixelFormat::RGBA32Uint;
        let mut desc = descriptor(&vertex, "colored_fragment", format);
        desc.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            fragment
                .function("fetch_mixed")
                .expect("the mixed fetch function"),
        )));
        desc.color_attachments[4] = Some(ColorAttachmentDescriptor::new(format));
        each_device(Label::FetchMixed, |name, _, device| {
            if device.core().feedback_loop || device.core().raster_order {
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .expect("attachment indices");
            let targets = [4096, 4097].map(|slot| readable(&device, format, 1, slot));
            if !targets[0].takes_input() {
                return;
            }
            let state = state(name, &device, &desc);
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let xyz = buffers.of(&device, &floats(&whole.repeat(2)));
            let colors = buffers.of(&device, &floats(&[0.0; 24]));
            let queue = device.new_command_queue(4).expect("a queue");
            let command = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            for (slot, target) in [0, 4].into_iter().zip(&targets) {
                let color = &mut pass.color_attachments[slot];
                color.texture = Some(target.clone());
                color.load_action = LoadAction::Clear;
                color.clear_color = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
            }
            let mut encoder = command
                .render_command_encoder(&pass)
                .expect("a render encoder");
            encoder
                .set_vertex_buffer(Some(&xyz), 0, 0)
                .expect("positions");
            encoder
                .set_vertex_buffer(Some(&colors), 0, 1)
                .expect("colors");
            encoder
                .set_render_pipeline_state(&state)
                .expect("the pipeline state");
            encoder
                .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .expect("seed the shadow");
            encoder
                .draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0)
                .expect("split the fetch");
            encoder.end_encoding();
            run(name, &command);
            let pixel: Vec<_> = [3u32, 3, 3, 4]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            for (slot, target) in [0, 4].into_iter().zip(&targets) {
                assert_eq!(
                    read(target, 16),
                    pixel.repeat((SIDE * SIDE) as usize),
                    "{name}: color {slot}"
                );
            }
        });
    }

    /// A draw that reads color 0 and returns color 1 alone, as a layer's backdrop is saved, reads
    /// what the slow draw before it rendered at every pixel, and leaves color 0 as it is,
    /// whatever mask and blend its pipeline states for the output it has not. On ARM's driver for
    /// Mali an input attachment's read is ordered after the writes of the attachments its draw
    /// writes too and of no other (`LoweringInputs::kept_colors`).
    #[test]
    fn a_draw_that_saves_the_color_below_it_reads_the_draws_before_it() {
        const WIDE: u32 = 512;
        let Some(vertex) = examples() else { return };
        let bitcode = match llvm_assemble_text(
            r#"target datalayout = "e-p:64:64-i1:8:8-i8:8-i16:16-i32:32-i64:64-v128:128:128"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float> }> @save(<4 x float> %below) memory(none) {
  %a = insertvalue <{ <4 x float> }> poison, <4 x float> %below, 0
  ret <{ <4 x float> }> %a
}

define <4 x float> @slow(<4 x float> %at) memory(none) {
entry:
  %x = extractelement <4 x float> %at, i64 0
  %y = extractelement <4 x float> %at, i64 1
  %column = fptoui float %x to i32
  %row = fptoui float %y to i32
  %high = shl i32 %row, 16
  %seed = or i32 %high, %column
  br label %body

body:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %word = phi i32 [ %seed, %entry ], [ %stepped, %body ]
  %scaled = mul i32 %word, 1664525
  %stepped = add i32 %scaled, 1013904223
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 4000
  br i1 %more, label %body, label %done

done:
  %code = lshr i32 %stepped, 24
  %shade = uitofp i32 %code to float
  %unit = fdiv float %shade, 2.550000e+02
  %r = insertelement <4 x float> <float 0.0, float 0x3FD99999A0000000, float 0x3FE99999A0000000, float 0x3FC99999A0000000>, float %unit, i64 0
  ret <4 x float> %r
}

!air.fragment = !{!0, !8}
!air.version = !{!5}
!air.language_version = !{!6}
!air.compile_options = !{!7}
!0 = !{ptr @save, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4}
!4 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"below"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
!7 = !{!"air.compile.framebuffer_fetch_enable"}
!8 = !{ptr @slow, !9, !11}
!9 = !{!10}
!10 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!11 = !{!12}
!12 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"at"}"#,
        ) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the saving shader: {error:?}"),
        };
        let saving = Library::from_air(&bitcode).expect("the saving library");
        let format = PixelFormat::BGRA8Unorm;
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                saving.function(name).expect("the function"),
            ))
        };
        let mut unwritten = ColorAttachmentDescriptor::new(format);
        unwritten.write_mask = ColorWriteMask::NONE;
        let mut drawing = descriptor(&vertex, "colored_fragment", format);
        drawing.fragment = Some(function("slow"));
        drawing.color_attachments[1] = Some(unwritten);
        unwritten.blending_enabled = true;
        unwritten.destination_rgb_blend_factor = BlendFactor::One;
        let mut save = descriptor(&vertex, "colored_fragment", format);
        save.fragment = Some(function("save"));
        save.color_attachments[0] = Some(unwritten);
        save.color_attachments[1] = Some(ColorAttachmentDescriptor::new(format));
        each_device(Label::FetchSavedColor, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("attachment indices");
            let targets = [4096, 4097].map(|index| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDE, WIDE);
                d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Shared;
                (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{name}: {e}"))
            });
            let (drawing, save) = (state(name, &device, &drawing), state(name, &device, &save));
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let xyz = buffers.of(&device, &floats(&whole));
            let shades = buffers.of(&device, &floats(&[0.0; 12]));
            let queue = device.new_command_queue(4).expect("a queue");
            // What `slow` returns at each pixel, in the format's order: its blue, green and alpha
            // are 204, 102 and 51 of 255, its red a code of the pixel's own.
            let (scale, step) = (0..4000).fold((1u32, 0u32), |(scale, step), _| {
                let next = |word: u32| word.wrapping_mul(1_664_525);
                (next(scale), next(step).wrapping_add(1_013_904_223))
            });
            let want: Vec<[u8; 4]> = (0..WIDE * WIDE)
                .map(|at| {
                    let seed = (at / WIDE) << 16 | (at % WIDE);
                    let word = seed.wrapping_mul(scale).wrapping_add(step);
                    [204, 102, (word >> 24) as u8, 51]
                })
                .collect();
            for round in 0..8 {
                let command = queue.command_buffer().expect("a command buffer");
                let mut pass = RenderPassDescriptor::default();
                for (slot, target) in targets.iter().enumerate() {
                    let color = &mut pass.color_attachments[slot];
                    color.texture = Some(target.clone());
                    color.load_action = LoadAction::Clear;
                    color.clear_color = ClearColor {
                        red: 0.0,
                        green: 0.0,
                        blue: 0.0,
                        alpha: 0.0,
                    };
                }
                let mut encoder = (command.render_command_encoder(&pass)).expect("an encoder");
                encoder
                    .set_vertex_buffer(Some(&xyz), 0, 0)
                    .expect("positions");
                encoder
                    .set_vertex_buffer(Some(&shades), 0, 1)
                    .expect("colors");
                for state in [&drawing, &save] {
                    encoder
                        .set_render_pipeline_state(state)
                        .expect("the pipeline state");
                    (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                }
                encoder.end_encoding();
                run(name, &command);
                let texels = |texture: &Texture| {
                    let row = WIDE as usize * 4;
                    let mut bytes = vec![0; row * WIDE as usize];
                    let region = Region {
                        origin: [0; 3],
                        size: [WIDE, WIDE, 1],
                    };
                    let layer = (row * WIDE as usize) as u64;
                    (texture.get_bytes(&mut bytes, row as u64, layer, region, 0, 0))
                        .expect("the texels");
                    bytes
                };
                let [drawn, saved] = [&targets[0], &targets[1]].map(texels);
                let other = |texels: &[u8]| {
                    (texels.chunks(4).zip(&want))
                        .filter(|(got, want)| got != want)
                        .count()
                };
                let wrong = [other(&drawn), other(&saved)];
                assert_eq!(
                    wrong, [0; 2],
                    "{name}: round {round}: texels drawn, then saved, wrong"
                );
            }
        });
    }

    /// `exf_fetch_count` reads its `RGBA32Uint` attachment and writes `count * 3 + (1, 2, 3, 4)`:
    /// after N draws over a target cleared to `(0, 0, 0, 1)` every texel holds
    /// `c * 3^N + (k + 1)(3^N - 1) / 2` in channel `k`, exact only where each draw read what the
    /// one before it wrote. Through the loop, a pass of N draws records N - 1 barriers more than
    /// a pass of one, each by region inside the rendering, which none ends, and counts N draws
    /// through the loop; through the shadow, N - 1 copies of the target more, each between two
    /// barriers, the rendering ended and begun again around each.
    #[test]
    fn every_device_orders_each_fetching_draw_after_the_draws_before_it() {
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        each_device(Label::Fetch, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, DRAWS.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let looped = device.core().feedback_loop;
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut counts = Vec::new();
            let mut reads = false;
            for (at, &draws) in DRAWS.iter().enumerate() {
                let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4096 + at as u32);
                reads = inputs(&device, &color);
                let (drew, counted) =
                    pass_of((name, &device, &queue), &state, &color, clear, draws);
                drew.unwrap_or_else(|error| panic!("{name}: {draws} draws: {error}"));
                let three = 3u32.pow(draws);
                let want: Vec<u8> = (0..SIDE * SIDE)
                    .flat_map(|_| {
                        [0u32, 0, 0, 1]
                            .into_iter()
                            .enumerate()
                            .map(move |(k, c)| c * three + (k as u32 + 1) * (three - 1) / 2)
                    })
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(read(&color, 16), want, "{name}: {draws} draws, every texel");
                counts.push(counted);
            }
            let draws = DRAWS[1];
            let form = form(&device, looped, reads);
            if matches!(form, Form::InPlace { .. }) {
                assert_eq!(counts[0].in_pass_barriers, 1, "{name}: load to first read");
            }
            let (want, loop_reads) = more(form, draws, 16);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(
                counts[1].loop_reads, loop_reads,
                "{name}: {draws} draws through the loop"
            );
            println!(
                "{name}: {draws} fetching draws exact, {form:?}: {:?} against one draw's {:?}",
                counts[1], counts[0],
            );
        });
    }

    /// Whether `device`'s physical device lists `VK_EXT_rasterization_order_attachment_access` and
    /// reports its colour feature, read apart from the runtime's floor check: where it does and
    /// the device lacks the attachment feedback loop, the runtime orders an input attachment read
    /// within a draw (`floor::Capabilities::raster_order`).
    pub(crate) fn offers_raster_order(instance: &Instance, device: &Device) -> bool {
        use ash::vk;

        let physical = device.core().physical;
        // SAFETY: `physical` is a physical device of this instance.
        let extensions = unsafe {
            instance
                .vk()
                .enumerate_device_extension_properties(physical)
        }
        .expect("the device extensions");
        let extension = ash::ext::rasterization_order_attachment_access::NAME;
        if !(extensions.iter()).any(|p| p.extension_name_as_c_str() == Ok(extension)) {
            return false;
        }
        let mut order = vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT::default();
        let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut order);
        // SAFETY: the device lists the extension, and the structures live through the call.
        unsafe {
            instance
                .vk()
                .get_physical_device_features2(physical, &mut query)
        };
        order.rasterization_order_color_attachment_access == vk::TRUE
    }

    /// Each instance covers the whole target. No barrier separates the instances of a draw,
    /// so only the ordered input attachment lets every instance see the preceding one's write.
    /// In the view of a device without the attachment feedback loop's extensions
    /// (`DeviceOptions::without`), where the fetch reads in place through an input attachment:
    /// the runtime orders it within a draw on a device that offers raster order, and on no
    /// other ([`offers_raster_order`]). Lavapipe offers it, so under `m2v_cpu_icd` the test
    /// asserts that it runs; elsewhere a device without it, or whose target takes no input
    /// attachment usage, skips visibly.
    #[test]
    fn ordered_input_attachments_fetch_earlier_instances_of_the_same_draw() {
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(Label::FetchOrdered, options, |name, instance, device| {
            assert!(
                !device.core().feedback_loop,
                "{name}: the view without the loop's extensions has the loop"
            );
            let offered = offers_raster_order(instance, &device);
            assert_eq!(
                device.core().raster_order,
                offered,
                "{name}: raster order where the device offers it, and nowhere else"
            );
            #[cfg(m2v_cpu_icd)]
            assert!(offered, "{name}: lavapipe offers raster order");
            if !offered {
                println!(
                    "SKIPPED: {name}: offers no raster order \
                     (VK_EXT_rasterization_order_attachment_access with its colour feature)"
                );
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4096);
            if !color.takes_input() {
                println!("SKIPPED: {name}: an RGBA32Uint target takes no input attachment usage");
                return;
            }
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            for (draws, instances) in [(1, 2), (1, 4), (2, 2), (1, 8)] {
                let (drew, counted) = pass_at(
                    (name, &device, &queue),
                    &state,
                    (&color, [0, 0]),
                    clear,
                    draws,
                    instances,
                );
                drew.unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(counted.in_place_reads, u64::from(draws), "{name}");
                assert_eq!(counted.copies, 0, "{name}");
                assert_eq!(
                    read(&color, 16),
                    counted_texels(draws * instances),
                    "{name}: {draws} draws of {instances} instances"
                );
                println!("{name}: {draws} draws of {instances} instances exact, {counted:?}");
            }
        });
    }

    /// Overlapping instances accumulate exactly, including terms too small to change
    /// a half at 1.0 and negative terms that take the final sum below zero.
    fn check_r32_add(name: &str, device: &Device, library: &Library, ordered: bool) {
        use metal2vulkan::metal::{BlendFactor, ColorWriteMask};
        let mut d = descriptor(library, "colored_fragment", PixelFormat::R32Float);
        let c = d.color_attachments[0].as_mut().unwrap();
        c.write_mask = ColorWriteMask::RED;
        c.blending_enabled = true;
        c.destination_rgb_blend_factor = BlendFactor::One;
        device.grant_indices(IndexClass::Texture, 4096, 1).unwrap();
        let color = readable(device, PixelFormat::R32Float, 1, 4096);
        #[cfg(m2v_cpu_icd)]
        assert!(
            !ordered || color.takes_input(),
            "{name}: lavapipe takes an R32Float input"
        );
        if ordered && !color.takes_input() {
            println!("SKIPPED: {name}: R32Float takes no input attachment usage");
            return;
        }
        let state = state(name, device, &d);
        if ordered {
            let bare = state.inner.compiled.pipeline(
                ash::vk::PrimitiveTopology::TRIANGLE_LIST,
                crate::render::Raster::default(),
                false,
                false,
            );
            assert!(
                matches!(
                    bare,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::FetchedAttachment,
                    }))
                ),
                "{name}: no ordered input in a bare pass"
            );
        }
        let queue = device.new_command_queue(4).unwrap();
        let clear = ClearColor {
            red: 1.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };
        let small = 1.0f32 / 16384.0;
        // Eight cancelling pairs, one more small edge and the negative of the clear.
        let mut cancel = [small; 18];
        for pair in cancel[..16].as_chunks_mut::<2>().0 {
            pair[1] = -small;
        }
        cancel[17] = -1.0;
        for (draws, instances, red, expected) in [
            (1, 8, &[small][..], 1.0 + 8.0 * small),
            (2, 3, &[-0.25], -0.5),
            (18, 1, &cancel, small),
        ] {
            let (drew, counted) = pass_with_red(
                (name, device, &queue),
                &state,
                (&color, [0, 0]),
                clear,
                draws,
                instances,
                red,
            );
            drew.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                counted.in_place_reads,
                if ordered { u64::from(draws) } else { 0 },
                "{name}"
            );
            assert_eq!(counted.copies, 0, "{name}");
            assert_eq!(counted.interrupts, 0, "{name}");
            let bytes = read(&color, 4);
            assert_eq!(bytes.len(), (SIDE * SIDE * 4) as usize);
            assert!(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| *pixel == expected.to_le_bytes()),
                "{name}: {draws} draws of {instances} instances, expected {expected}"
            );
            println!("{name}: R32Float addition, ordered input {ordered}, {draws} × {instances} exact, {counted:?}");
        }
    }

    #[test]
    fn a_device_that_blends_r32_keeps_the_native_addition() {
        let Some(library) = examples() else { return };
        each_device(Label::FetchNativeAdd, |name, _, device| {
            if !device.core().translator.profile().supports_format(
                metal2vulkan::vk::Format::R32_SFLOAT,
                metal2vulkan::device::FormatUsage::ColorAttachmentBlend,
            ) {
                println!("SKIPPED: {name}: no native R32Float blending");
                return;
            }
            check_r32_add(name, &device, &library, false);
        });
    }

    /// Hide the feedback loop and 32-bit float native blending, keeping the
    /// device's rasterization order feature and its actual attachment formats.
    #[test]
    fn ordered_inputs_accumulate_r32_when_its_format_cannot_blend() {
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
        use metal2vulkan::vk::{Format, FormatFeatureFlags2};
        let Some(library) = examples() else { return };
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            described: Some(|mut d| {
                for fmt in [
                    Format::R32_SFLOAT,
                    Format::R32G32_SFLOAT,
                    Format::R32G32B32A32_SFLOAT,
                ] {
                    if let Some(format) = d.formats.formats.get_mut(&fmt) {
                        format.optimal_tiling = format
                            .optimal_tiling
                            .difference(FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND);
                    }
                }
                d
            }),
            ..DeviceOptions::default()
        };
        each_device_with(Label::FetchOrderedAdd, options, |name, _, device| {
            assert!(!device.core().feedback_loop, "{name}");
            #[cfg(m2v_cpu_icd)]
            assert!(
                device.core().raster_order,
                "{name}: lavapipe offers raster order"
            );
            if !device.core().raster_order {
                println!("SKIPPED: {name}: no rasterization-order colour attachment reads");
                return;
            }
            check_r32_add(name, &device, &library, true);

            let queue = device.new_command_queue(4).unwrap();
            device.grant_indices(IndexClass::Texture, 4097, 2).unwrap();

            // RG32Float premultiplied over (`One + OneMinusSourceAlpha`, `Add`), 2 draws x 2 instances.
            let rg = readable(&device, PixelFormat::RG32Float, 1, 4097);
            if rg.takes_input() {
                let mut d = descriptor(&library, "colored_fragment", PixelFormat::RG32Float);
                let c = d.color_attachments[0].as_mut().unwrap();
                c.write_mask = M::ALL;
                c.blending_enabled = true;
                c.source_rgb_blend_factor = F::One;
                c.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                let st = state(name, &device, &d);
                let clear = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let (drew, counted) = pass_with_colors(
                    (name, &device, &queue),
                    &st,
                    (&rg, [0, 0]),
                    clear,
                    2,
                    2,
                    &[[0.5, 0.25, 0.0, 0.5]],
                );
                drew.unwrap_or_else(|e| panic!("{name} RG32Float: {e}"));
                assert_eq!(counted.in_place_reads, 2, "{name} RG32Float");
                assert_eq!(counted.copies, 0, "{name} RG32Float");
                assert_eq!(counted.interrupts, 0, "{name} RG32Float");
                let bytes = read(&rg, 8);
                let want = [0.9375f32.to_le_bytes(), 0.46875f32.to_le_bytes()].concat();
                assert!(
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .all(|px| px.as_slice() == want.as_slice()),
                    "{name}: RG32Float One + OneMinusSourceAlpha exact"
                );
                println!("{name}: RG32Float shader blend exact, {counted:?}");
            }

            // RGBA32Float source-over (`SourceAlpha + OneMinusSourceAlpha` RGB, `One + OneMinusSourceAlpha` A)
            // and `Max` blend op.
            let rgba = readable(&device, PixelFormat::RGBA32Float, 1, 4098);
            if rgba.takes_input() {
                let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA32Float);
                let c = d.color_attachments[0].as_mut().unwrap();
                c.write_mask = M::ALL;
                c.blending_enabled = true;
                c.source_rgb_blend_factor = F::SourceAlpha;
                c.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                c.source_alpha_blend_factor = F::One;
                c.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                let st = state(name, &device, &d);
                let clear = ClearColor {
                    red: 1.0,
                    green: 0.0,
                    blue: 0.5,
                    alpha: 0.5,
                };
                let (drew, counted) = pass_with_colors(
                    (name, &device, &queue),
                    &st,
                    (&rgba, [0, 0]),
                    clear,
                    2,
                    1,
                    &[[0.0, 1.0, 0.5, 0.5]],
                );
                drew.unwrap_or_else(|e| panic!("{name} RGBA32Float over: {e}"));
                assert_eq!(counted.in_place_reads, 2, "{name} RGBA32Float over");
                assert_eq!(counted.copies, 0, "{name} RGBA32Float over");
                let bytes = read(&rgba, 16);
                let want: Vec<u8> = [0.25f32, 0.75, 0.5, 0.875]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                assert!(
                    bytes
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .all(|px| px.as_slice() == want.as_slice()),
                    "{name}: RGBA32Float source-over exact"
                );

                let c = d.color_attachments[0].as_mut().unwrap();
                c.rgb_blend_operation = O::Max;
                c.alpha_blend_operation = O::Max;
                let st_max = state(name, &device, &d);
                let clear_max = ClearColor {
                    red: 0.25,
                    green: 0.75,
                    blue: -1.0,
                    alpha: 0.5,
                };
                let (drew, counted) = pass_with_colors(
                    (name, &device, &queue),
                    &st_max,
                    (&rgba, [0, 0]),
                    clear_max,
                    1,
                    1,
                    &[[0.5, 0.25, -0.5, 0.75]],
                );
                drew.unwrap_or_else(|e| panic!("{name} RGBA32Float max: {e}"));
                assert_eq!(counted.in_place_reads, 1, "{name} RGBA32Float max");
                let bytes = read(&rgba, 16);
                let want_max: Vec<u8> = [0.5f32, 0.75, -0.5, 0.75]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                assert!(
                    bytes
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .all(|px| px.as_slice() == want_max.as_slice()),
                    "{name}: RGBA32Float Max exact"
                );
                println!("{name}: RGBA32Float shader blend + Max exact, {counted:?}");
            }
        });
    }

    /// The texels `exf_fetch_count` leaves after `draws` draws over a target cleared to
    /// `(0, 0, 0, 1)`: `c * 3^N + (k + 1)(3^N - 1) / 2` in channel `k`, every texel.
    fn counted_texels(draws: u32) -> Vec<u8> {
        let three = 3u32.pow(draws);
        (0..SIDE * SIDE)
            .flat_map(|_| {
                [0u32, 0, 0, 1]
                    .into_iter()
                    .enumerate()
                    .map(move |(k, c)| c * three + (k as u32 + 1) * (three - 1) / 2)
            })
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    /// A 2D array texture whose first slice the pass renders, one layer, is fetched as a 2D
    /// texture is: `exf_fetch_count` over N draws, exact, through the feedback loop or the image's
    /// shadow, counted as on a 2D texture, into a one-slice array of a layered pass
    /// (`render_target_array_length` 1), and into slice 0 of a two-slice array in a pass of one
    /// layer, whose slice 1 keeps its bytes. Such a pass draws through a content of the state's
    /// whose fragment function fetches an arrayed element (`LoweringInputs::arrayed_fetches`),
    /// lowered at the first such pass's `set_render_pipeline_state` and kept in the device's
    /// bounded map of contents: lowered once over the passes, the map at a cap of 1 holding 1. A
    /// pass that renders slice 1 of the array, or both its slices, is
    /// `Gap::Draw { FetchedAttachment }`.
    #[test]
    fn every_device_fetches_the_first_slice_of_a_2d_array_rendering_one_layer() {
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        each_device(Label::FetchArray, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            device.core().kernels.set_cap(1);
            let counters = device.counters();
            let lowered = || counters.metrics().translations;
            let entries = || counters.gauges().kernel_entries;
            let state = state(name, &device, &d);
            assert_eq!(entries(), 1, "{name}: the state's content");
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut indices = 4096..;
            let mut array = |slices: u32| {
                let mut t = TextureDescriptor::new(
                    TextureType::Type2DArray,
                    PixelFormat::RGBA32Uint,
                    SIDE,
                    SIDE,
                );
                t.array_length = slices;
                t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                t.storage_mode = crate::StorageMode::Shared;
                (device.new_texture(&t, indices.next()))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let refused = |drew: &Result<(), Error>| {
                matches!(
                    drew,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::FetchedAttachment
                    }))
                )
            };
            let start = lowered();
            let mut counts = Vec::new();
            let mut lowerings = Vec::new();
            let mut looped = false;
            for &draws in &DRAWS {
                let color = array(1);
                looped = color.looped();
                let (drew, counted) = pass_at(
                    (name, &device, &queue),
                    &state,
                    (&color, [0, 1]),
                    clear,
                    draws,
                    1,
                );
                drew.unwrap_or_else(|error| {
                    panic!("{name}: one slice, layered, {draws} draws: {error}")
                });
                assert_eq!(
                    read(&color, 16),
                    counted_texels(draws),
                    "{name}: one slice, layered, {draws} draws, every texel"
                );
                counts.push(counted);
                lowerings.push(lowered() - start);
            }
            assert!(
                lowerings[0] > 0,
                "{name}: the arrayed content lowered at its first pass"
            );
            assert_eq!(
                lowerings[1], lowerings[0],
                "{name}: the arrayed content kept for the second pass"
            );
            assert_eq!(entries(), 1, "{name}: the map holds its cap");
            let draws = DRAWS[1];
            // An arrayed fetch reads no input attachment.
            let (want, loop_reads) = more(form(&device, looped, false), draws, 16);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(
                counts[1].loop_reads, loop_reads,
                "{name}: {draws} draws through the loop"
            );

            // Slice 0 of two in a pass of one layer; slice 1 keeps the bytes written to it.
            let two = array(2);
            let row = u64::from(SIDE) * 16;
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let kept: Vec<u8> = (0..row * u64::from(SIDE)).map(|at| at as u8).collect();
            (two.replace_region(
                whole,
                0,
                1,
                crate::HostBytes::from(&kept[..]),
                row,
                row * u64::from(SIDE),
            ))
            .unwrap_or_else(|error| panic!("{name}: slice 1's bytes: {error}"));
            let (drew, _) = pass_at(
                (name, &device, &queue),
                &state,
                (&two, [0, 0]),
                clear,
                draws,
                1,
            );
            drew.unwrap_or_else(|error| panic!("{name}: slice 0 of two: {error}"));
            assert_eq!(
                read(&two, 16),
                counted_texels(draws),
                "{name}: slice 0 of two, {draws} draws, every texel"
            );
            let mut second = vec![0; kept.len()];
            (two.get_bytes(&mut second, row, row * u64::from(SIDE), whole, 0, 1))
                .unwrap_or_else(|error| panic!("{name}: slice 1: {error}"));
            assert_eq!(second, kept, "{name}: slice 1 of two keeps its bytes");
            assert_eq!(
                lowered() - start,
                lowerings[0],
                "{name}: no lowering past the first"
            );

            // The slices past the first, and more than one layer, stay refused.
            for (what, place) in [("slice 1 of two", [1, 0]), ("both slices of two", [0, 2])] {
                let two = array(2);
                let (drew, _) =
                    pass_at((name, &device, &queue), &state, (&two, place), clear, 1, 1);
                assert!(refused(&drew), "{name}: {what}: {drew:?}");
            }
            println!(
                "fetch-array: {name}: {draws} fetching draws into a one-slice array exact through \
                 {}: {:?} against one draw's {:?}; slice 0 of two exact, slice 1 kept; slice 1 \
                 and both slices refused; {} lowerings for the arrayed content, once",
                if looped {
                    "the feedback loop"
                } else {
                    "copies into the shadow"
                },
                counts[1],
                counts[0],
                lowerings[0],
            );
        });
    }

    /// A target over a Shared buffer laid in place, a linear image on the buffer's memory, is
    /// fetched as a texture of an image of its own is: `exf_fetch_count` over N draws, exact in the
    /// buffer at its pitch, through the feedback loop where its linear image took the feedback
    /// usage, in place where, on a device without the loop, it took the input attachment usage,
    /// else through its shadow, counted as on a texture of its own image. The `RGBA32Uint`
    /// target is `SIDE` a side, its rows the texels rounded up to the device's linear alignment
    /// answer; each device prints whether it lies in place and its form.
    #[test]
    fn every_device_fetches_a_target_over_a_buffer_in_place() {
        const AT: u64 = 65_536;
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        each_device(Label::FetchOver, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, DRAWS.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA32Uint))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let row = u64::from(SIDE) * 16;
            let pitch = row.next_multiple_of(answer);
            let rows = u64::from(SIDE) * pitch;
            let mut counts = Vec::new();
            let (mut looped, mut in_place, mut reads) = (false, false, false);
            for (at, &draws) in DRAWS.iter().enumerate() {
                let block = (device.take_block(MemoryClass::Shared, AT + rows))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let buffer = (device.new_buffer(block.id, AT, rows, None))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut t = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA32Uint,
                    SIDE,
                    SIDE,
                );
                t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                t.storage_mode = crate::StorageMode::Shared;
                let color = (buffer.new_texture(&t, Some(4096 + at as u32), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (looped, in_place) = (color.looped(), color.copied_over().is_none());
                reads = inputs(&device, &color);
                let (drew, counted) =
                    pass_of((name, &device, &queue), &state, &color, clear, draws);
                drew.unwrap_or_else(|error| panic!("{name}: {draws} draws: {error}"));
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, `rows` bytes long, and no GPU work uses it.
                let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), rows as usize) };
                let texels: Vec<u8> = (bytes.chunks(pitch as usize))
                    .flat_map(|line| &line[..row as usize])
                    .copied()
                    .collect();
                assert_eq!(
                    texels,
                    counted_texels(draws),
                    "{name}: {draws} draws, every texel in the buffer"
                );
                counts.push(counted);
                drop((color, buffer));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let draws = DRAWS[1];
            let (want, loop_reads) = more(form(&device, looped, reads), draws, 16);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(
                counts[1].loop_reads, loop_reads,
                "{name}: {draws} draws through the loop"
            );
            assert!(
                looped || !device.core().feedback_loop || in_place,
                "{name}: an image of its own on a device with the loop reads through it"
            );
            println!(
                "fetch-over: {name}: {SIDE}x{SIDE} RGBA32Uint at pitch {pitch}, {}: {draws} \
                 fetching draws exact through {}: {:?} against one draw's {:?}",
                match in_place {
                    true => "in place",
                    false => "copied",
                },
                form(&device, looped, reads).name(),
                counts[1],
                counts[0],
            );
        });
    }

    /// A surface plane fetched as a texture of an image of its own is: for each handle the device
    /// exports and each format the compositor's fetches carry (`RGBA16Float`, `BGRA8Unorm` and
    /// `RGBA8Unorm`), a one-plane surface of a shader-read render target, whose image takes the
    /// feedback usage where the device has the loop and the handle's query offers it, or the input
    /// attachment usage where the device has no loop and the query offers that (printed with its
    /// form and pitch). On the `RGBA16Float` plane, `fetch_ordered` halves the colour
    /// under it in each of N draws over a target cleared to `(1, 0.5, 0.25, 1)`: every texel
    /// `2^-N` of it, exact in `half`, through the loop or the plane's shadow, counted as on a
    /// texture of its own image.
    #[test]
    fn every_device_fetches_a_surface_plane_through_the_loop_or_its_shadow() {
        let Some(d) = fetching("fragment_fetch", "fetch_ordered", PixelFormat::RGBA16Float) else {
            return;
        };
        each_device(Label::FetchSurface, |name, _, device| {
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 1.0,
                green: 0.5,
                blue: 0.25,
                alpha: 1.0,
            };
            for handle in HANDLES {
                if !device.core().exports.offers(handle) {
                    println!("fetch-surface: {name}: {handle:?} not exported");
                    continue;
                }
                for format in [
                    PixelFormat::RGBA16Float,
                    PixelFormat::BGRA8Unorm,
                    PixelFormat::RGBA8Unorm,
                ] {
                    let label = format!("{name}: {handle:?} {format:?}");
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    let planes = [PlaneSpec {
                        descriptor,
                        index: Some(first),
                        rows_below: 0,
                    }];
                    let spec = SurfaceSpec {
                        handle,
                        pitch_multiple: 4,
                        start_multiple: 1,
                        planes: &planes,
                        modifiers: &[],
                    };
                    let (surface, export) = (device.new_exported_surface(&spec))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    let plane = &surface.planes()[0];
                    // In place, the plane's image took the feedback usage where it reads through
                    // the loop; in the copy form the plane is a texture over a buffer.
                    let in_place = export.form == SurfaceForm::InPlace;
                    let looped = plane.looped();
                    let reads = inputs(&device, plane);
                    let readable = plane.attachment_reads() || reads;
                    println!(
                        "fetch-surface: {label}: form {:?}, pitch {}, the feedback usage in place \
                         {}, read through {}",
                        export.form,
                        export.planes[0].row_pitch,
                        in_place && looped,
                        match readable {
                            false => "nothing (refused)",
                            true => form(&device, looped, reads).name(),
                        },
                    );
                    if format != PixelFormat::RGBA16Float {
                        continue;
                    }
                    // Both counted passes draw into this one plane. Where it reads through its
                    // shadow, its first read makes the shadow, whose move home the next
                    // submission's upload records with barriers of its own: one uncounted pass
                    // first, so the counted ones differ only by their draws.
                    if readable {
                        let (drew, _) =
                            pass_of((label.as_str(), &device, &queue), &state, plane, clear, 1);
                        drew.unwrap_or_else(|error| panic!("{label}: the first pass: {error}"));
                    }
                    let mut counts = Vec::new();
                    for draws in DRAWS {
                        let (drew, counted) = pass_of(
                            (label.as_str(), &device, &queue),
                            &state,
                            plane,
                            clear,
                            draws,
                        );
                        if !readable {
                            assert!(
                                matches!(
                                    drew,
                                    Err(Error::Unsupported(Gap::Draw {
                                        kind: DrawKind::FetchedAttachment
                                    }))
                                ),
                                "{label}: a plane the draw cannot read through: {drew:?}"
                            );
                            break;
                        }
                        drew.unwrap_or_else(|error| panic!("{label}: {draws} draws: {error}"));
                        // The clear's channels are 2^0, 2^-1, 2^-2 and 2^0, each halved per draw.
                        let n = draws as i32;
                        let texel: Vec<u8> = [0, -1, -2, 0]
                            .into_iter()
                            .flat_map(|e| half_power(e - n).to_le_bytes())
                            .collect();
                        let want = texel.repeat((SIDE * SIDE) as usize);
                        assert_eq!(
                            blitted(&label, &device, &queue, plane, 8),
                            want,
                            "{label}: {draws} draws, every texel"
                        );
                        counts.push(counted);
                    }
                    if !readable {
                        continue;
                    }
                    let draws = DRAWS[1];
                    let (want, loop_reads) = more(form(&device, looped, reads), draws, 8);
                    assert_eq!(
                        less(counts[1], counts[0]),
                        want,
                        "{label}: {draws} draws against 1"
                    );
                    assert_eq!(
                        counts[1].loop_reads, loop_reads,
                        "{label}: through the loop"
                    );
                    println!(
                        "fetch-surface: {label}: {draws} fetching draws exact: {:?} against one \
                         draw's {:?}",
                        counts[1], counts[0],
                    );
                }
            }
        });
    }

    /// A dma-buf plane of the device's own DRM format modifiers (`SurfaceSpec::modifiers`) is
    /// fetched as a plane of none is: a one-plane `RGBA16Float` shader-read render target, the
    /// device's list for the format standing in for a compositor's (`DRM_FORMAT_MOD_LINEAR` left
    /// out where it lists another), printed with its form, the driver's modifier and how a draw
    /// reads it. `fetch_ordered` halves the colour under it in each of N draws over a target
    /// cleared to `(1, 0.5, 0.25, 1)`: every texel `2^-N` of it, exact in `half`, through the loop
    /// where the modifier's image took the feedback usage, counted as on a texture of its own
    /// image. A device that cannot make the plane in place leaves it the form it takes with no
    /// modifier, which the surface test above reads.
    #[cfg(unix)]
    #[test]
    fn every_device_fetches_a_modifier_plane_through_the_loop_or_its_shadow() {
        use crate::tests::surface_modifiers::on_device::{asked, listed, offers};
        let Some(d) = fetching("fragment_fetch", "fetch_ordered", PixelFormat::RGBA16Float) else {
            return;
        };
        each_device(Label::FetchModifierPlane, |name, _, device| {
            if !offers(&device) {
                println!("fetch-modifier-plane: {name}: no dma-buf of a modifier");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 1.0,
                green: 0.5,
                blue: 0.25,
                alpha: 1.0,
            };
            let asked = asked(&listed(&device, ash::vk::Format::R16G16B16A16_SFLOAT));
            let mut descriptor =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA16Float, SIDE, SIDE);
            descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let planes = [PlaneSpec {
                descriptor,
                index: Some(first),
                rows_below: 0,
            }];
            let mut spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
            spec.modifiers = &asked;
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plane = &surface.planes()[0];
            let looped = plane.looped();
            let reads = inputs(&device, plane);
            let readable = plane.attachment_reads() || reads;
            println!(
                "fetch-modifier-plane: {name}: asked {} modifiers; form {:?}, modifier {:#018x}, \
                 the feedback usage {looped}, read through {}",
                asked.len(),
                export.form,
                export.modifier.expect("a dma-buf's modifier"),
                match readable {
                    false => "nothing (refused)",
                    true => form(&device, looped, reads).name(),
                },
            );
            let chosen = export.modifier.expect("a dma-buf's modifier");
            if export.form != SurfaceForm::InPlace || !asked.contains(&chosen) {
                println!(
                    "fetch-modifier-plane: {name}: no plane of an asked modifier, so no fetch here"
                );
                return;
            }
            if readable {
                let (drew, _) = pass_of((name, &device, &queue), &state, plane, clear, 1);
                drew.unwrap_or_else(|error| panic!("{name}: the first pass: {error}"));
            }
            let mut counts = Vec::new();
            for draws in DRAWS {
                let (drew, counted) = pass_of((name, &device, &queue), &state, plane, clear, draws);
                if !readable {
                    assert!(
                        matches!(
                            drew,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::FetchedAttachment
                            }))
                        ),
                        "{name}: a plane the draw cannot read through: {drew:?}"
                    );
                    return;
                }
                drew.unwrap_or_else(|error| panic!("{name}: {draws} draws: {error}"));
                let n = draws as i32;
                let texel: Vec<u8> = [0, -1, -2, 0]
                    .into_iter()
                    .flat_map(|e| half_power(e - n).to_le_bytes())
                    .collect();
                let want = texel.repeat((SIDE * SIDE) as usize);
                assert_eq!(
                    blitted(name, &device, &queue, plane, 8),
                    want,
                    "{name}: {draws} draws, every texel"
                );
                counts.push(counted);
            }
            let draws = DRAWS[1];
            let (want, loop_reads) = more(form(&device, looped, reads), draws, 8);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(counts[1].loop_reads, loop_reads, "{name}: through the loop");
            println!(
                "fetch-modifier-plane: {name}: {draws} fetching draws exact: {:?} against one \
                 draw's {:?}",
                counts[1], counts[0],
            );
        });
    }

    /// A colour target made for nothing but rendering (`RenderTarget` alone), at an index, as a
    /// colour render target takes one, is fetched as a shader-read target is: `exf_fetch_count`
    /// over N draws, exact, through the feedback loop where the device's image format query
    /// offers the sampled and feedback usages beside the colour usage (printed), its home the
    /// attachment layout, else through the image's shadow, counted as on a shader-read target. A
    /// device whose query offers no such image refuses the first draw,
    /// `Gap::Draw { FetchedAttachment }`.
    #[test]
    fn every_device_fetches_a_target_made_for_rendering_alone() {
        use ash::vk;
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        each_device(Label::FetchRenderTarget, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, DRAWS.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let feedback = device.core().feedback_loop;
            // The feedback usage is the loop's extension's, so only a device with the loop is
            // asked it (`VUID-VkPhysicalDeviceImageFormatInfo2-usage-parameter`); the answer is
            // read only there.
            let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::COLOR_ATTACHMENT;
            if feedback {
                usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
            }
            let info = crate::facts::ImageQuery {
                format: vk::Format::R32G32B32A32_UINT,
                ty: vk::ImageType::TYPE_2D,
                tiling: vk::ImageTiling::OPTIMAL,
                usage,
                flags: vk::ImageCreateFlags::empty(),
                view_formats: Vec::new(),
            };
            let offered = device.core().image_format_properties(&info).is_some();
            println!(
                "fetch-render-target: {name}: feedback loop {feedback}; \
                 R32G32B32A32_UINT optimal 2D with transfer, sampled and colour usage{}: {}",
                if feedback {
                    " and the feedback usage"
                } else {
                    ""
                },
                if offered { "offered" } else { "refused" },
            );
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut counts = Vec::new();
            let (mut looped, mut reads) = (false, false);
            for (&draws, index) in DRAWS.iter().zip(4096..) {
                let mut t = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA32Uint,
                    SIDE,
                    SIDE,
                );
                t.usage = TextureUsage::RENDER_TARGET;
                t.storage_mode = crate::StorageMode::Shared;
                let color = (device.new_texture(&t, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(color.gpu_resource_id().index, index, "{name}: its index");
                looped = color.looped();
                reads = inputs(&device, &color);
                let readable = color.attachment_reads() || reads;
                if feedback && offered {
                    assert!(looped, "{name}: the image takes the feedback usage");
                }
                let (drew, counted) =
                    pass_of((name, &device, &queue), &state, &color, clear, draws);
                if !readable {
                    assert!(
                        matches!(
                            drew,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::FetchedAttachment
                            }))
                        ),
                        "{name}: a target the draw cannot read through: {drew:?}"
                    );
                    println!("fetch-render-target: {name}: the fetching draw refused");
                    return;
                }
                drew.unwrap_or_else(|error| panic!("{name}: {draws} draws: {error}"));
                let three = 3u32.pow(draws);
                let want: Vec<u8> = (0..SIDE * SIDE)
                    .flat_map(|_| {
                        [0u32, 0, 0, 1]
                            .into_iter()
                            .enumerate()
                            .map(move |(k, c)| c * three + (k as u32 + 1) * (three - 1) / 2)
                    })
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(read(&color, 16), want, "{name}: {draws} draws, every texel");
                counts.push(counted);
            }
            let draws = DRAWS[1];
            let (want, loop_reads) = more(form(&device, looped, reads), draws, 16);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(
                counts[1].loop_reads, loop_reads,
                "{name}: {draws} draws through the loop"
            );
            println!(
                "fetch-render-target: {name}: {draws} fetching draws exact through {}: {:?} \
                 against one draw's {:?}",
                form(&device, looped, reads).name(),
                counts[1],
                counts[0],
            );
        });
    }

    /// A target made for shader writes (`ShaderRead | ShaderWrite | RenderTarget`) or of an
    /// unknown usage, whose image has a storage view where the device stores `RGBA32Uint`
    /// through a storage image without a format, its home general, is fetched as a shader-read
    /// target is: `exf_fetch_count` over N draws, exact, through the feedback loop where the
    /// device's image format query offers the feedback usage beside the storage, sampled and
    /// colour usages (printed), else through the image's shadow, counted as on a shader-read
    /// target. A device whose query offers no such image refuses the first draw,
    /// `Gap::Draw { FetchedAttachment }`.
    #[test]
    fn every_device_fetches_a_target_made_for_shader_writes() {
        use ash::vk;
        let Some(d) = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        let usages = [
            (
                "shader writes",
                TextureUsage::SHADER_READ
                    | TextureUsage::SHADER_WRITE
                    | TextureUsage::RENDER_TARGET,
            ),
            ("an unknown usage", TextureUsage::empty()),
        ];
        each_device(Label::FetchStorage, |name, _, device| {
            let count = (usages.len() * DRAWS.len()) as u32;
            (device.grant_indices(IndexClass::Texture, 4096, count))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let feedback = device.core().feedback_loop;
            // The feedback usage is the loop's extension's, so only a device with the loop is
            // asked it (`VUID-VkPhysicalDeviceImageFormatInfo2-usage-parameter`); the answer is
            // read only there.
            let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT;
            if feedback {
                usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
            }
            let info = crate::facts::ImageQuery {
                format: vk::Format::R32G32B32A32_UINT,
                ty: vk::ImageType::TYPE_2D,
                tiling: vk::ImageTiling::OPTIMAL,
                usage,
                flags: vk::ImageCreateFlags::empty(),
                view_formats: Vec::new(),
            };
            let offered = device.core().image_format_properties(&info).is_some();
            println!(
                "fetch-storage: {name}: feedback loop {feedback}; \
                 R32G32B32A32_UINT optimal 2D with transfer, sampled, storage and colour usage{}: \
                 {}",
                if feedback {
                    " and the feedback usage"
                } else {
                    ""
                },
                if offered { "offered" } else { "refused" },
            );
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut index = 4096;
            for (what, usage) in usages {
                let label = format!("{name}: {what}");
                let mut counts = Vec::new();
                let (mut looped, mut reads) = (false, false);
                let mut readable = false;
                for &draws in &DRAWS {
                    let mut t = TextureDescriptor::new(
                        TextureType::Type2D,
                        PixelFormat::RGBA32Uint,
                        SIDE,
                        SIDE,
                    );
                    t.usage = usage;
                    t.storage_mode = crate::StorageMode::Shared;
                    let color = (device.new_texture(&t, Some(index)))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    index += 1;
                    assert!(
                        color.object().has_storage_view(),
                        "{label}: the image has a storage view, its home general"
                    );
                    looped = color.looped();
                    reads = inputs(&device, &color);
                    readable = color.attachment_reads() || reads;
                    if feedback && offered {
                        // Through the loop where the query offers the feedback usage beside the
                        // storage usage (an unknown usage's image also lists its view formats).
                        assert!(looped, "{label}: the image takes the feedback usage");
                    }
                    let (drew, counted) = pass_of(
                        (label.as_str(), &device, &queue),
                        &state,
                        &color,
                        clear,
                        draws,
                    );
                    if !readable {
                        assert!(
                            matches!(
                                drew,
                                Err(Error::Unsupported(Gap::Draw {
                                    kind: DrawKind::FetchedAttachment
                                }))
                            ),
                            "{label}: a target the draw cannot read through: {drew:?}"
                        );
                        break;
                    }
                    drew.unwrap_or_else(|error| panic!("{label}: {draws} draws: {error}"));
                    let three = 3u32.pow(draws);
                    let want: Vec<u8> = (0..SIDE * SIDE)
                        .flat_map(|_| {
                            [0u32, 0, 0, 1]
                                .into_iter()
                                .enumerate()
                                .map(move |(k, c)| c * three + (k as u32 + 1) * (three - 1) / 2)
                        })
                        .flat_map(u32::to_le_bytes)
                        .collect();
                    assert_eq!(
                        read(&color, 16),
                        want,
                        "{label}: {draws} draws, every texel"
                    );
                    counts.push(counted);
                }
                if !readable {
                    println!("fetch-storage: {label}: the fetching draw refused");
                    continue;
                }
                let draws = DRAWS[1];
                let (want, loop_reads) = more(form(&device, looped, reads), draws, 16);
                assert_eq!(
                    less(counts[1], counts[0]),
                    want,
                    "{label}: {draws} draws against 1"
                );
                assert_eq!(
                    counts[1].loop_reads, loop_reads,
                    "{label}: {draws} draws through the loop"
                );
                println!(
                    "fetch-storage: {label}: {draws} fetching draws exact through {}: {:?} \
                     against one draw's {:?}",
                    form(&device, looped, reads).name(),
                    counts[1],
                    counts[0],
                );
            }
        });
    }

    /// `a8r_targets`' `a8r_fetch` reads its `A8Unorm` attachment at its own pixel and stores the
    /// colour it read in buffer 1: Metal's `(0, 0, 0, a)`, the attachment's alpha. The pass clears
    /// the attachment to alpha 51/255, `a8r_fill` writes alpha 204/255 over the lower left half
    /// (`a8r_half_vertex`, its edge through the texel centres of the diagonal), and the fetching
    /// draw covers the target: each texel below the diagonal reads alpha 204/255, each above it
    /// 51/255, one on it either, and red, green and blue 0. A device that holds the format's alpha
    /// in red (no `A8_UNORM` image) reads the attachment through the texture's element, whose view
    /// presents Metal's channels; the line names how the device holds the format.
    #[test]
    fn every_device_fetches_an_a8unorm_attachment_as_metals_alpha() {
        use crate::ColorAttachmentDescriptor;
        use metal2vulkan::metal::format as formats;
        let Some(library) = library(&engine_dir().join("a8r_targets.ll")) else {
            return;
        };
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let pipeline = |vertex: &str, fragment: &str| {
            let mut d = RenderPipelineDescriptor::new(function(vertex));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::A8Unorm));
            d
        };
        let (fill, fetch) = (
            pipeline("a8r_half_vertex", "a8r_fill"),
            pipeline("a8r_vertex", "a8r_fetch"),
        );
        let (cleared, filled) = (51u32, 204u32);
        each_device(Label::FetchA8, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let held = formats::vk_format(
                PixelFormat::A8Unorm,
                &formats::texture_usages(PixelFormat::A8Unorm, usage),
                device.core().translator.profile(),
            )
            .map(|mapping| mapping.emulation);
            let (fill, fetch) = (state(name, &device, &fill), state(name, &device, &fetch));
            let queue = device.new_command_queue(4).expect("a queue");
            let color = readable(&device, PixelFormat::A8Unorm, 1, 4096);
            let mut buffers = Buffers::new(&device);
            let alpha = filled as f32 / 255.0;
            let fill_color = buffers.of(&device, &floats(&[0.0, 0.0, 0.0, alpha]));
            let fetch_color = buffers.of(&device, &floats(&[0.0; 4]));
            let texels = (SIDE * SIDE) as usize;
            let out = buffers.of(&device, &vec![0xab; 16 * texels]);
            let mut d = RenderPassDescriptor::default();
            let c = &mut d.color_attachments[0];
            c.texture = Some(color.clone());
            c.load_action = LoadAction::Clear;
            c.clear_color = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: f64::from(cleared) / 255.0,
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let set = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            set(encoder.set_render_pipeline_state(&fill));
            set(encoder.set_fragment_buffer(Some(&fill_color), 0, 0));
            set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            set(encoder.set_render_pipeline_state(&fetch));
            set(encoder.set_fragment_buffer(Some(&fetch_color), 0, 0));
            set(encoder.set_fragment_buffer(Some(&out), 0, 1));
            let drew = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
            encoder.end_encoding();
            run(name, &command_buffer);
            drew.unwrap_or_else(|error| panic!("{name}: the fetching draw: {error}"));
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, `16 * texels` bytes long, and no GPU work uses it.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 16 * texels) };
            let lanes: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let near = |x: f32, code: u32| (x - code as f32 / 255.0).abs() <= 1.0 / 1024.0;
            for (n, texel) in lanes.as_chunks::<4>().0.iter().enumerate() {
                let (x, y) = (n as u32 % SIDE, n as u32 / SIDE);
                let codes: &[u32] = match x.cmp(&y) {
                    std::cmp::Ordering::Less => &[filled],
                    std::cmp::Ordering::Greater => &[cleared],
                    std::cmp::Ordering::Equal => &[cleared, filled],
                };
                assert!(
                    texel[..3] == [0.0; 3] && codes.iter().any(|&c| near(texel[3], c)),
                    "{name}: A8Unorm held as {held:?}: texel ({x}, {y}) read {texel:?}, \
                     where Metal reads (0, 0, 0, a) of alpha codes {codes:?} / 255"
                );
            }
            println!(
                "fetch-a8: {name}: A8Unorm held as {held:?}; every texel's fetch read Metal's \
                 (0, 0, 0, a)"
            );
        });
    }
}
