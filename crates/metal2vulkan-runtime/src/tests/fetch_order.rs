//! The order of a fragment function's colour reads (`[[color(n)]]`) within one draw: Metal orders
//! each fragment's read after every earlier fragment at its pixel, those of the draw's earlier
//! primitives included. A draw each of whose reads a by-region barrier inside the pass's rendering
//! orders (in place through an input attachment of a render pass object of the own inputs form,
//! or through the attachment feedback loop in a pass of one layer and one sample) is drawn one
//! primitive at a time with that barrier between them (`FetchOrder::Split`), where its functions
//! cannot see the split; a draw whose reads order themselves (coherent tile images, input
//! attachments in rasterization order) is drawn whole, in order; any other draw of more than one
//! primitive is drawn whole, its overlapping fragments' reads unordered (`FetchOrder::Unordered`),
//! and counted (`Metrics::unordered_fetch_draws`).

use crate::render::SplitReads;
use crate::render_encoder::{FetchOrder, SPLIT_MOST};

/// The split's choice from what a draw is and what its functions read: a list of more than one
/// primitive whose reads an in-pass barrier orders is split where none of what its functions read
/// changes, and drawn whole up to that, within [`SPLIT_MOST`] primitives over its instances.
#[test]
fn a_draw_is_split_only_where_its_functions_cannot_see_the_split() {
    let none = SplitReads::default();
    let list = |k, primitives, indexed| Some((k, primitives, indexed));
    // Triangles, lines and points, direct and indexed, of one instance or two.
    for k in [1, 2, 3] {
        for indexed in [false, true] {
            for instances in [1, 2] {
                let order = FetchOrder::of(list(k, 4, indexed), instances, none, true);
                assert_eq!(order, FetchOrder::Split(k), "{k} {indexed} {instances}");
            }
        }
    }
    // Reads no in-pass barrier orders, or a draw that is no list (a strip, an indirect draw).
    assert_eq!(
        FetchOrder::of(list(3, 4, false), 1, none, false),
        FetchOrder::Unordered
    );
    assert_eq!(FetchOrder::of(None, 1, none, true), FetchOrder::Unordered);
    // The bound, over the instances.
    let at =
        |primitives, instances| FetchOrder::of(list(3, primitives, false), instances, none, true);
    assert_eq!(at(SPLIT_MOST, 1), FetchOrder::Split(3));
    assert_eq!(at(SPLIT_MOST + 1, 1), FetchOrder::Unordered);
    assert_eq!(at(SPLIT_MOST, 2), FetchOrder::Split(3));
    // `[[primitive_id]]`, which each split draw restarts: never split.
    let primitive_id = SplitReads {
        primitive_id: true,
        ..none
    };
    for indexed in [false, true] {
        let order = FetchOrder::of(list(3, 4, indexed), 1, primitive_id, true);
        assert_eq!(
            order,
            FetchOrder::Unordered,
            "[[primitive_id]], indexed {indexed}"
        );
    }
    // The base vertex: a direct draw's moves with its primitives, an indexed draw's does not.
    let base_vertex = SplitReads {
        base_vertex: true,
        ..none
    };
    assert_eq!(
        FetchOrder::of(list(3, 4, false), 1, base_vertex, true),
        FetchOrder::Unordered
    );
    assert_eq!(
        FetchOrder::of(list(3, 4, true), 1, base_vertex, true),
        FetchOrder::Split(3)
    );
    // The base instance, or a binding stepped per instance: one instance's does not move.
    let base_instance = SplitReads {
        base_instance: true,
        ..none
    };
    for indexed in [false, true] {
        let one = FetchOrder::of(list(3, 4, indexed), 1, base_instance, true);
        let two = FetchOrder::of(list(3, 4, indexed), 2, base_instance, true);
        assert_eq!(
            (one, two),
            (FetchOrder::Split(3), FetchOrder::Unordered),
            "{indexed}"
        );
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::floor::{ATTACHMENT_READ_EXTENSIONS, RASTER_ORDER_EXTENSIONS};
    use crate::render_encoder::SPLIT_MOST;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::tests::draw::on_device::{
        examples, floats, library, marked, read, readable, run, state, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::{
        ClearColor, ColorAttachmentDescriptor, CommandQueue, Device, DeviceOptions, Error,
        FunctionDescriptor, IndexBuffer, IndexClass, IndexType, Library, LoadAction, Metrics,
        PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, StageSource, StorageMode, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::{PrimitiveTopologyClass, VertexStepFunction};
    use metal2vulkan_devtools::engine_dir;

    /// The fullscreen triangles of the order cases' draws, each instance's.
    const TRIANGLES: u32 = 6;

    /// How a device reads a colour a fragment function fetches.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Reads {
        /// Through coherent tile images, which order a draw's fragments themselves.
        TileImage,
        /// Through the attachment feedback loop, ordered by a by-region barrier inside the
        /// rendering in a pass of one layer and one sample.
        Loop,
        /// In place through input attachments of a render pass object (the own inputs form) in
        /// rasterization order, which orders a draw's fragments itself.
        RasterOrder,
        /// In place through input attachments of a render pass object (the own inputs form).
        Objects,
    }

    impl Reads {
        fn of(device: &Device) -> Reads {
            let core = device.core();
            match (
                core.tile_image_color_read,
                core.feedback_loop,
                core.raster_order,
            ) {
                (true, _, _) => Reads::TileImage,
                (_, true, _) => Reads::Loop,
                (_, _, true) => Reads::RasterOrder,
                _ => Reads::Objects,
            }
        }

        /// Whether a single-sampled list draw that fetches a colour below 4 is drawn one
        /// primitive at a time; else it is drawn whole, its reads ordering themselves.
        fn splits(self) -> bool {
            matches!(self, Reads::Loop | Reads::Objects)
        }

        /// The loop reads ([`Metrics::attachment_loop_reads`]) one fetching draw counts.
        fn loop_reads(self) -> u64 {
            u64::from(self == Reads::Loop)
        }
    }

    /// The extensions the view without the loop leaves out.
    static WITHOUT_LOOP: &[&std::ffi::CStr] = ATTACHMENT_READ_EXTENSIONS;

    /// The extensions the view without the loop and rasterization order leaves out.
    static WITHOUT_ORDER: [&std::ffi::CStr; 4] = [
        ATTACHMENT_READ_EXTENSIONS[0],
        ATTACHMENT_READ_EXTENSIONS[1],
        ATTACHMENT_READ_EXTENSIONS[2],
        RASTER_ORDER_EXTENSIONS[0],
    ];

    /// Runs `body` on each device in its own form under `labels[0]`, then through the view of a
    /// device without the feedback loop and rasterization order under `labels[1]` (render pass
    /// objects, split), then through the view of a device without the loop under `labels[2]`
    /// (render pass objects, in rasterization order where the device offers it), each with the
    /// form it reads in.
    fn in_each_form(labels: [Label; 3], mut body: impl FnMut(&str, Reads, Device)) {
        each_device(labels[0], |name, _, device| {
            let reads = Reads::of(&device);
            body(name, reads, device)
        });
        let without_order = || DeviceOptions {
            without: &WITHOUT_ORDER,
            ..DeviceOptions::default()
        };
        each_device_with(labels[1], without_order, |name, _, device| {
            let reads = Reads::of(&device);
            assert_eq!(reads, Reads::Objects, "{name}: the view without the loop");
            body(
                &format!("{name}, without the loop and its order"),
                reads,
                device,
            )
        });
        let without_loop = || DeviceOptions {
            without: WITHOUT_LOOP,
            ..DeviceOptions::default()
        };
        each_device_with(labels[2], without_loop, |name, _, device| {
            let reads = Reads::of(&device);
            body(&format!("{name}, without the loop"), reads, device)
        });
    }

    /// `vertex` of `vertex_library` with `fragment` of the owned fixture `engine/<fixture>.ll`,
    /// into one colour attachment of `format`; `None` where `llvm-as` is missing.
    fn pipeline(
        (vertex_library, vertex): (&Library, &str),
        (fixture, fragment): (&str, &str),
        format: PixelFormat,
    ) -> Option<RenderPipelineDescriptor> {
        let engine = library(&engine_dir().join(format!("{fixture}.ll")))?;
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(vertex_library, vertex));
        d.fragment = Some(function(&engine, fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        Some(d)
    }

    /// What one pass counted of the split.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Counted {
        split: u64,
        unordered: u64,
        in_pass_barriers: u64,
        loop_reads: u64,
    }

    impl Counted {
        fn between(before: &Metrics, after: &Metrics) -> Counted {
            Counted {
                split: after.split_draw_primitives - before.split_draw_primitives,
                unordered: after.unordered_fetch_draws - before.unordered_fetch_draws,
                in_pass_barriers: after.in_pass_barriers - before.in_pass_barriers,
                loop_reads: after.attachment_loop_reads - before.attachment_loop_reads,
            }
        }
    }

    /// A pass over `color`, cleared to 0, its first colour attachment, that `draw` draws through
    /// `state` with the encoder's vertex buffers 0 and 1 `vertex`: what it counted. The new
    /// target's move home is recorded first, in a submission of its own.
    fn counted_pass(
        (name, device, queue): (&str, &Device, &CommandQueue),
        state: &RenderPipelineState,
        color: &Texture,
        vertex: [Option<&crate::Buffer>; 2],
        draw: impl FnOnce(&mut RenderCommandEncoder) -> Result<(), Error>,
    ) -> Counted {
        let upload = queue.command_buffer().expect("a command buffer");
        (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
        run(name, &upload);
        let counters = device.counters();
        settled(device);
        let before = counters.metrics();
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        c.load_action = LoadAction::Clear;
        c.clear_color = ClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        };
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let set = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        for (index, buffer) in vertex.into_iter().enumerate() {
            if let Some(buffer) = buffer {
                set(encoder.set_vertex_buffer(Some(buffer), 0, index as u32));
            }
        }
        set(encoder.set_render_pipeline_state(state));
        set(draw(&mut encoder));
        encoder.end_encoding();
        run(name, &command_buffer);
        Counted::between(&before, &counters.metrics())
    }

    /// `ipo_mix`'s map of primitive `k` (`engine/ipo_primitive_order.metal`): `3c + 1` where the
    /// bits set in `k` are odd, else `5c + 3`, wrapping.
    fn ipo_map(k: u32, c: u32) -> u32 {
        match k.count_ones() % 2 {
            1 => c.wrapping_mul(3).wrapping_add(1),
            _ => c.wrapping_mul(5).wrapping_add(3),
        }
    }

    /// What every pixel holds after fullscreen triangles of the primitive numbers `ks`, in order,
    /// over 0.
    fn ipo_after(ks: impl IntoIterator<Item = u32>) -> u32 {
        ks.into_iter().fold(0, |c, k| ipo_map(k, c))
    }

    /// The words of an `R32Uint` target.
    fn words(color: &Texture) -> Vec<u32> {
        (read(color, 4).as_chunks::<4>().0.iter())
            .map(|&word| u32::from_le_bytes(word))
            .collect()
    }

    /// One draw of [`TRIANGLES`] overlapping fullscreen triangles each instance, whose fragments
    /// each read their pixel's `R32Uint` colour and write it back through one of two maps that do
    /// not commute, picked by the triangle's number (`engine/ipo_primitive_order`'s `ipo_fan` and
    /// `ipo_mix`), leaves in each pixel the maps applied in Metal's primitive order: each
    /// instance's triangles in turn, instance after instance. Drawn directly from vertex 0 and from
    /// vertex 6 (numbers from 2), indexed through 16-bit and 32-bit indices from base vertex 3
    /// (numbers from 1), and as 2 instances from base instance 3 (numbers from 3, then from 4).
    ///
    /// Where the draw is split (through the feedback loop, each lab device's own form, or the
    /// own inputs form of the views without the loop), every pixel is exact and each draw counts
    /// one split draw a primitive (`Metrics::split_draw_primitives`) and an in-pass barrier
    /// between each two; where its reads order themselves (tile images, rasterization order), it
    /// is drawn whole, every pixel exact, nothing counted unordered. Each run prints its form and
    /// whether its pixels came out in order.
    #[test]
    fn every_device_orders_the_overlapping_triangles_of_one_fetching_draw() {
        let Some(order) = library(&engine_dir().join("ipo_primitive_order.ll")) else {
            return;
        };
        let Some(d) = pipeline(
            (&order, "ipo_fan"),
            ("ipo_primitive_order", "ipo_mix"),
            PixelFormat::R32Uint,
        ) else {
            return;
        };
        let labels = [
            Label::FetchSplit,
            Label::FetchSplitObjects,
            Label::FetchSplitRasterOrder,
        ];
        in_each_form(labels, |name, reads, device| {
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            (device.grant_indices(IndexClass::Texture, 4096, 5))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let vertices = 3 * TRIANGLES;
            let shorts: Vec<u8> = (0..vertices as u16).flat_map(u16::to_le_bytes).collect();
            let longs: Vec<u8> = (0..vertices).flat_map(u32::to_le_bytes).collect();
            let shorts = buffers.of(&device, &shorts);
            let longs = buffers.of(&device, &longs);
            type Drawn<'a> = Box<dyn Fn(&mut RenderCommandEncoder) -> Result<(), Error> + 'a>;
            let indexed = |buffer, index_type| -> Drawn<'_> {
                Box::new(move |e: &mut RenderCommandEncoder| {
                    let indices = IndexBuffer {
                        buffer,
                        offset: 0,
                        index_type,
                    };
                    e.draw_indexed_primitives(PrimitiveType::Triangle, vertices, indices, 1, 3, 0)
                })
            };
            let numbers = |first: u32| first..first + TRIANGLES;
            let cases: [(&str, Drawn<'_>, Vec<u32>, u64); 5] = [
                (
                    "direct",
                    Box::new(|e| e.draw_primitives(PrimitiveType::Triangle, 0, vertices, 1, 0)),
                    numbers(0).collect(),
                    u64::from(TRIANGLES),
                ),
                (
                    "direct from vertex 6",
                    Box::new(|e| e.draw_primitives(PrimitiveType::Triangle, 6, vertices, 1, 0)),
                    numbers(2).collect(),
                    u64::from(TRIANGLES),
                ),
                (
                    "16-bit indices from base vertex 3",
                    indexed(&shorts, IndexType::UInt16),
                    numbers(1).collect(),
                    u64::from(TRIANGLES),
                ),
                (
                    "32-bit indices from base vertex 3",
                    indexed(&longs, IndexType::UInt32),
                    numbers(1).collect(),
                    u64::from(TRIANGLES),
                ),
                (
                    "2 instances from base instance 3",
                    Box::new(|e| e.draw_primitives(PrimitiveType::Triangle, 0, vertices, 2, 3)),
                    numbers(3).chain(numbers(4)).collect(),
                    2 * u64::from(TRIANGLES),
                ),
            ];
            for (at, (case, draw, ks, primitives)) in cases.into_iter().enumerate() {
                let color = readable(&device, PixelFormat::R32Uint, 1, 4096 + at as u32);
                let counted =
                    counted_pass((name, &device, &queue), &state, &color, [None; 2], draw);
                let want = ipo_after(ks);
                let got = words(&color);
                let in_order = got.iter().all(|&word| word == want);
                assert!(in_order, "{name} {case}: every pixel {want:#x}: {got:x?}");
                if reads.splits() {
                    assert_eq!(
                        counted,
                        Counted {
                            split: primitives,
                            unordered: 0,
                            in_pass_barriers: primitives - 1,
                            loop_reads: reads.loop_reads(),
                        },
                        "{name} {case}: {reads:?}"
                    );
                } else {
                    assert_eq!(
                        (counted.split, counted.unordered),
                        (0, 0),
                        "{name} {case}: {reads:?}"
                    );
                }
                println!(
                    "fetch-split: {name} {case}: {reads:?}, {counted:?}, every pixel in order \
                     {in_order}"
                );
            }
        });
    }

    /// The texel `exf_fetch_count` leaves after `draws` reads over a texel cleared to 0: each
    /// read `c * 3 + (k + 1)` in channel `k`, wrapping.
    fn counted_texel(draws: u32) -> [u32; 4] {
        let mut texel = [0u32; 4];
        for _ in 0..draws {
            for (k, c) in texel.iter_mut().enumerate() {
                *c = c.wrapping_mul(3).wrapping_add(k as u32 + 1);
            }
        }
        texel
    }

    /// The texels of an `RGBA32Uint` target.
    fn texels(color: &Texture) -> Vec<[u32; 4]> {
        (read(color, 16).as_chunks::<16>().0.iter())
            .map(|bytes| {
                let word = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| bytes[at + i]));
                [word(0), word(4), word(8), word(12)]
            })
            .collect()
    }

    /// Points and lines are split as triangles are: one draw of `READS` points at the centre of
    /// the target's pixel (1, 1), and one of `READS` lines across its row 2, each fragment of
    /// `exf_fetch_count` reading its `RGBA32Uint` texel and writing `count * 3 + (1, 2, 3, 4)`,
    /// leave each texel they cover with every read applied, and every other texel as it was
    /// cleared, split or drawn whole where their reads order themselves.
    #[test]
    fn every_device_orders_the_overlapping_points_and_lines_of_one_fetching_draw() {
        const READS: u32 = 5;
        let Some(examples) = examples() else {
            return;
        };
        let Some(lines) = pipeline(
            (&examples, "colored_vertex"),
            ("exf_fetch_count", "exf_fetch_count"),
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        // A point of 1 pixel where the descriptor names the point class.
        let mut points = lines.clone();
        points.input_primitive_topology = PrimitiveTopologyClass::Point;
        let labels = [
            Label::FetchSplitLists,
            Label::FetchSplitListsObjects,
            Label::FetchSplitListsRasterOrder,
        ];
        in_each_form(labels, |name, reads, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            // Metal's clip space has y up: pixel (x, y)'s centre.
            let side = SIDE as f32;
            let centre =
                |x: f32, y: f32| [2.0 * (x + 0.5) / side - 1.0, 1.0 - 2.0 * (y + 0.5) / side];
            let point = centre(1.0, 1.0);
            let (left, right) = (centre(-0.5, 2.0), centre(side - 0.5, 2.0));
            let colors = buffers.of(&device, &floats(&[0.0; 4 * 2 * READS as usize]));
            let cases = [
                (
                    "points",
                    &points,
                    PrimitiveType::Point,
                    [point; 2].concat(),
                    1usize,
                ),
                (
                    "lines",
                    &lines,
                    PrimitiveType::Line,
                    [left, right].concat(),
                    2usize,
                ),
            ];
            for (at, (case, d, primitive, one, k)) in cases.into_iter().enumerate() {
                let state = state(name, &device, d);
                let positions: Vec<f32> = (0..READS).flat_map(|_| one[..2 * k].to_vec()).collect();
                let positions = buffers.of(&device, &floats(&positions));
                let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4096 + at as u32);
                let vertices = READS * k as u32;
                let counted = counted_pass(
                    (name, &device, &queue),
                    &state,
                    &color,
                    [Some(&positions), Some(&colors)],
                    |e| e.draw_primitives(primitive, 0, vertices, 1, 0),
                );
                let texels = texels(&color);
                let (cleared, read) = (counted_texel(0), counted_texel(READS));
                let covered = texels.iter().filter(|&&t| t == read).count();
                let exact = covered > 0 && texels.iter().all(|&t| t == cleared || t == read);
                assert!(
                    exact,
                    "{name} {case}: {READS} reads where covered: {texels:x?}"
                );
                if reads.splits() {
                    let want = Counted {
                        split: u64::from(READS),
                        unordered: 0,
                        in_pass_barriers: u64::from(READS) - 1,
                        loop_reads: reads.loop_reads(),
                    };
                    assert_eq!(counted, want, "{name} {case}: {reads:?}");
                } else {
                    assert_eq!(
                        (counted.split, counted.unordered),
                        (0, 0),
                        "{name} {case}: {reads:?}"
                    );
                }
                println!(
                    "fetch-split-lists: {name} {case}: {reads:?}, {counted:?}, {covered} texels \
                     covered, exact {exact}"
                );
            }
        });
    }

    /// What the split cannot order is drawn whole and counted unordered
    /// (`Metrics::unordered_fetch_draws`), on a device whose own form splits: a triangle strip, an
    /// indirect draw (its count the GPU's), a draw of 2 instances whose vertex binding steps per
    /// instance at a rate of 2 (on a device with the step rates), whose 1 instance is split, and a
    /// draw of more than `SPLIT_MOST` primitives over its instances, where one of `SPLIT_MOST` is
    /// split, exact. The draws over the bound are of 1 triangle over the target's first pixel, an
    /// instance each, through `colored_vertex` and `exf_fetch_count`.
    #[test]
    fn every_device_draws_whole_what_the_split_cannot_order() {
        let (Some(order), Some(examples), Some(merged)) = (
            library(&engine_dir().join("ipo_primitive_order.ll")),
            examples(),
            library(&engine_dir().join("icb_merged_attributes.ll")),
        ) else {
            return;
        };
        let Some(fan) = pipeline(
            (&order, "ipo_fan"),
            ("ipo_primitive_order", "ipo_mix"),
            PixelFormat::R32Uint,
        ) else {
            return;
        };
        let Some(counting) = pipeline(
            (&examples, "colored_vertex"),
            ("exf_fetch_count", "exf_fetch_count"),
            PixelFormat::RGBA32Uint,
        ) else {
            return;
        };
        let Some(engine) = library(&engine_dir().join("exf_fetch_count.ll")) else {
            return;
        };
        let mut stepped = marked(&merged, VertexStepFunction::PerInstance, 2);
        stepped.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            engine.function("exf_fetch_count").expect("the function"),
        )));
        each_device(Label::FetchSplitWhole, |name, _, device| {
            let reads = Reads::of(&device);
            if !reads.splits() {
                println!("{name}: {reads:?}: no draw is split");
                return;
            }
            let queue = device.new_command_queue(4).expect("a queue");
            (device.grant_indices(IndexClass::Texture, 4096, 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let at = (name, &device, &queue);
            let mut buffers = Buffers::new(&device);
            let whole = Counted {
                split: 0,
                unordered: 1,
                in_pass_barriers: 0,
                loop_reads: reads.loop_reads(),
            };
            let split = |primitives: u64| Counted {
                split: primitives,
                unordered: 0,
                in_pass_barriers: primitives - 1,
                loop_reads: reads.loop_reads(),
            };
            let vertices = 3 * TRIANGLES;
            // A strip, and an indirect draw of the list.
            let fan = state(name, &device, &fan);
            let color = readable(&device, PixelFormat::R32Uint, 1, 4096);
            let counted = counted_pass(at, &fan, &color, [None; 2], |e| {
                e.draw_primitives(PrimitiveType::TriangleStrip, 0, vertices, 1, 0)
            });
            assert_eq!(counted, whole, "{name}: a strip");
            let arguments: Vec<u8> = [vertices, 1, 0, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let arguments = buffers.of(&device, &arguments);
            let color = readable(&device, PixelFormat::R32Uint, 1, 4097);
            let counted = counted_pass(at, &fan, &color, [None; 2], |e| {
                e.draw_primitives_indirect(PrimitiveType::Triangle, &arguments, 0)
            });
            assert_eq!(counted, whole, "{name}: an indirect draw");

            // Over the bound, and at it: a triangle over the first pixel, an instance each.
            let counting = state(name, &device, &counting);
            let side = SIDE as f32;
            let corner = [-1.0, 1.0, -1.0 + 4.0 / side, 1.0, -1.0, 1.0 - 4.0 / side];
            let positions = buffers.of(&device, &floats(&corner));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let vertex = [Some(&positions), Some(&colors)];
            let most = SPLIT_MOST as u32;
            let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4098);
            let counted = counted_pass(at, &counting, &color, vertex, |e| {
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, most + 1, 0)
            });
            assert_eq!(counted, whole, "{name}: {} instances", most + 1);
            let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4099);
            let counted = counted_pass(at, &counting, &color, vertex, |e| {
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, most, 0)
            });
            assert_eq!(counted, split(SPLIT_MOST), "{name}: {most} instances");
            assert_eq!(
                texels(&color)[0],
                counted_texel(most),
                "{name}: {most} instances, the first pixel"
            );

            // A binding stepped at a rate of 2: 2 instances drawn whole, 1 split.
            let stepped = match device
                .new_render_pipeline_state(&stepped, crate::tests::no_constexpr_samplers)
            {
                Ok(stepped) => {
                    (stepped.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: {error}"));
                    stepped
                }
                Err(Error::Translation { .. }) => {
                    println!("{name}: no step rates; the stepped draw not made");
                    return;
                }
                Err(other) => panic!("{name}: {other}"),
            };
            let positions = floats(&[0.0, 0.0, 2.0 * side, 0.0, 0.0, 2.0 * side].repeat(2));
            let positions = buffers.of(&device, &positions);
            let marks = buffers.of(&device, &[0; 32]);
            let frame = buffers.of(&device, &floats(&[side, side, 0.0, 0.0]));
            for (instances, want) in [(2, whole), (1, split(2))] {
                let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4100 + instances);
                let counted = counted_pass(
                    at,
                    &stepped,
                    &color,
                    [Some(&positions), Some(&marks)],
                    |e| {
                        e.set_vertex_buffer(Some(&frame), 0, 2)?;
                        e.draw_primitives(PrimitiveType::Triangle, 0, 6, instances, 0)
                    },
                );
                assert_eq!(counted, want, "{name}: {instances} stepped instances");
            }
            println!("fetch-split-whole: {name}: {reads:?}: each drawn whole where the split cannot order it");
        });
    }

    /// A multisampled pass whose draw fetches: `ipo_fan` and `ipo_mix` into a 4-sample `R32Uint`
    /// target, [`TRIANGLES`] fullscreen triangles in one draw, each sample copied out by
    /// `engine/ido_draw_order`'s `ido_samples`. Through render pass objects (the own inputs
    /// form, the view without the loop and its order) the draw is split, every sample exact;
    /// through the feedback loop, whose by-region barrier orders a multisampled pass's reads
    /// nowhere (`RenderCommandEncoder::pixel_regions`), it is drawn whole and counted unordered,
    /// the draw counted a loop read; in rasterization order or through tile images it is drawn
    /// whole, every sample exact. A device that renders no 4-sample `R32Uint` target skips.
    #[test]
    fn every_device_splits_a_multisampled_fetching_draw_only_through_render_pass_objects() {
        let (Some(order), Some(samples_out)) = (
            library(&engine_dir().join("ipo_primitive_order.ll")),
            library(&engine_dir().join("ido_draw_order.ll")),
        ) else {
            return;
        };
        let Some(mut d) = pipeline(
            (&order, "ipo_fan"),
            ("ipo_primitive_order", "ipo_mix"),
            PixelFormat::R32Uint,
        ) else {
            return;
        };
        d.raster_sample_count = 4;
        let labels = [
            Label::FetchSplitMultisampled,
            Label::FetchSplitMultisampledObjects,
            Label::FetchSplitMultisampledRasterOrder,
        ];
        in_each_form(labels, |name, reads, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::R32Uint,
                SIDE,
                SIDE,
            );
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            td.storage_mode = StorageMode::Private;
            let color = match device.new_texture(&td, Some(4096)) {
                Ok(color) => color,
                Err(Error::Limit(crate::Limit::TextureSamples { .. })) => {
                    println!("{name}: no 4-sample R32Uint target");
                    return;
                }
                Err(error) => panic!("{name}: {error}"),
            };
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let counted = counted_pass((name, &device, &queue), &state, &color, [None; 2], |e| {
                e.draw_primitives(PrimitiveType::Triangle, 0, 3 * TRIANGLES, 1, 0)
            });
            let kernel = samples_out.function("ido_samples").expect("the kernel");
            let kernel = (device.new_compute_pipeline_state(
                &crate::ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(kernel),
                )),
                |samplers| Ok(vec![0; samplers.len()]),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0xffu8; 4 * 4 * (SIDE * SIDE) as usize]);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut compute = (command_buffer.compute_command_encoder(crate::DispatchType::Serial))
                .expect("an encoder");
            compute
                .set_compute_pipeline_state(&kernel)
                .expect("the state");
            compute.set_texture(Some(&color), 0).expect("a texture");
            compute.set_buffer(Some(&out), 0, 0).expect("a buffer");
            (compute.dispatch_threadgroups([1, 1, 1], [SIDE, SIDE, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            compute.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds four words for each of the `SIDE` square's pixels, which
            // the finished dispatch wrote and whose writes reach the host.
            let words = unsafe {
                std::slice::from_raw_parts(
                    contents.as_ptr().cast::<u32>(),
                    4 * (SIDE * SIDE) as usize,
                )
            };
            let want = ipo_after(0..TRIANGLES);
            let in_order = words.iter().all(|&word| word == want);
            let primitives = u64::from(TRIANGLES);
            match reads {
                Reads::Objects => {
                    assert!(in_order, "{name}: every sample {want:#x}: {words:x?}");
                    let want = Counted {
                        split: primitives,
                        unordered: 0,
                        in_pass_barriers: primitives - 1,
                        loop_reads: 0,
                    };
                    assert_eq!(counted, want, "{name}: render pass objects");
                }
                Reads::Loop => {
                    let want = Counted {
                        split: 0,
                        unordered: 1,
                        in_pass_barriers: 0,
                        loop_reads: 1,
                    };
                    assert_eq!(counted, want, "{name}: through the loop");
                }
                Reads::TileImage | Reads::RasterOrder => {
                    assert!(in_order, "{name}: every sample {want:#x}: {words:x?}");
                    assert_eq!((counted.split, counted.unordered), (0, 0), "{name}");
                }
            }
            println!(
                "fetch-split-multisampled: {name}: {reads:?}: {counted:?}, every sample in order \
                 {in_order}"
            );
            drop(color);
        });
    }
}
