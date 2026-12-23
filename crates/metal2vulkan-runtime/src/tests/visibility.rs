//! Visibility results (`setVisibilityResultMode:offset:`), under a device cfg on every device of the
//! cfg's kind, each pass an 8 by 8 `RGBA8Unorm` target that `colored_vertex` and
//! `colored_fragment` draw into, its visibility result buffer starting as `0xaa` bytes:
//!
//! - `Counting` and `Boolean` write the samples their draws pass, the CPU's count of the pixels
//!   each triangle covers at one sample: 64 for the whole target, 32 for its top half, three
//!   instances three times that, 0 for a triangle that covers no pixel and for a mode with no
//!   draw; `Disabled` counts nothing, and an offset no mode took keeps its bytes, a second pass
//!   rewriting only its own offset.
//! - A command buffer takes its occlusion queries from pools the device lends it and takes back as
//!   it retires, or as it drops uncommitted: 17 held at once are 17 pools, of which the device
//!   keeps 16 free and destroys the rest; a later command buffer of 300 modes takes two of them
//!   again, and makes none.
//! - 200 command buffers, one after another, each a pass that sets a `Counting` mode and draws,
//!   take one pool again and again: the pools read 1 after the 100th and the 200th, and 0 once
//!   the device drops.
//! - What Metal refuses is refused, the encoder's mode unchanged: a mode with no visibility result
//!   buffer, at an offset off a multiple of 8 or past the buffer, and at a byte of the buffer's
//!   allocation off a multiple of 8.
//! - An `Accumulate` pass adds each `Counting` result to its word's low 32 bits and ORs a `Boolean`
//!   one, as an Apple M3 Max and an M4 do (the conformance cases `visibility-*-accumulate*`).
//! - A mode at an offset the encoder took before, or an encoder it goes on from took, adds to what
//!   the word holds.
//! - A command that ends the rendering while a mode's query counts the draws, a memory barrier
//!   after a draw that wrote memory and a draw that reads its pass's attachment through a texture,
//!   loses no draw's samples: the mode's word is the sum of the draws on both sides, and the query
//!   that ended early is counted.
//!
//! `llvm-as` assembles the fixtures; without it a device test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, within};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, readable, run, state, target, Buffers, BLUE,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, ColorAttachmentDescriptor, Error, FunctionDescriptor, IndexClass, PixelFormat,
        PrimitiveType, Refusal, RenderCommandEncoder, RenderPipelineDescriptor, StageSource,
        TextureUsage, VisibilityResultMode, VisibilityResultType,
    };
    use metal2vulkan_devtools::engine_dir;

    /// A word no mode wrote.
    const UNWRITTEN: u64 = 0xaaaa_aaaa_aaaa_aaaa;

    /// The fixture's triangles for `colored_vertex`: the top half of clip space, the whole of it,
    /// and one of no area, three vertices each, all blue.
    fn triangles(device: &crate::Device, buffers: &mut Buffers) -> (Buffer, Buffer) {
        let top = [-1.0, 0.0, 3.0, 0.0, -1.0, 4.0];
        let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let none = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let positions: Vec<f32> = [top, whole, none].concat();
        let colors: Vec<f32> = [BLUE; 9].concat();
        (
            buffers.of(device, &floats(&positions)),
            buffers.of(device, &floats(&colors)),
        )
    }

    /// The first vertex of each triangle of [`triangles`].
    const TOP: u32 = 0;
    const WHOLE: u32 = 3;
    const NONE: u32 = 6;

    /// The 64-bit words of `buffer`, `count` of them.
    fn words(buffer: &Buffer, count: usize) -> Vec<u64> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds `count` words, which the finished command buffers wrote and
        // whose writes reach the host.
        let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 8 * count) };
        (bytes.as_chunks::<8>().0.iter())
            .map(|word| u64::from_le_bytes(*word))
            .collect()
    }

    /// `result` as text, for comparing errors.
    fn text(result: Result<(), Error>) -> String {
        format!("{result:?}")
    }

    /// A refusal of `refusal`, as text.
    fn refused(refusal: Refusal) -> String {
        text(Err(Error::Refused(refusal)))
    }

    /// `Counting` and `Boolean` count the samples their draws pass; `Disabled` counts none; an
    /// offset no mode took keeps its bytes; offsets 0 to 32, one run, and 56, another, are copied
    /// at the pass's end; a second pass rewrites its own offset alone.
    #[test]
    fn every_device_counts_the_samples_each_mode_s_draws_pass() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::VisibilityCounts, |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 64]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let encoder = |command_buffer: &crate::CommandBuffer| {
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder
            };
            let draw = |encoder: &mut RenderCommandEncoder, first: u32, instances: u32| {
                ok(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, instances, 0))
            };
            let (counting, boolean, disabled) = (
                VisibilityResultMode::Counting,
                VisibilityResultMode::Boolean,
                VisibilityResultMode::Disabled,
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = encoder(&command_buffer);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(counting, 8));
            draw(&mut e, TOP, 1);
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(boolean, 16));
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(boolean, 24));
            draw(&mut e, NONE, 1);
            ok(e.set_visibility_result_mode(counting, 32));
            ok(e.set_visibility_result_mode(disabled, 40));
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(counting, 56));
            draw(&mut e, WHOLE, 3);
            e.end_encoding();
            run(name, &command_buffer);
            // `Boolean` writes the count, nonzero exactly where a sample passed.
            let first = [64, 96, 64, 0, 0, UNWRITTEN, UNWRITTEN, 192];
            assert_eq!(
                words(&visibility, 8),
                first,
                "{name}: the first pass's words"
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = encoder(&command_buffer);
            ok(e.set_visibility_result_mode(counting, 48));
            draw(&mut e, TOP, 1);
            e.end_encoding();
            run(name, &command_buffer);
            let second = [64, 96, 64, 0, 0, UNWRITTEN, 32, 192];
            assert_eq!(
                words(&visibility, 8),
                second,
                "{name}: the second pass's words"
            );
            println!("{name}: visibility results {second:x?}");
        });
    }

    /// A command buffer's pools come from the device and go back as it retires or drops: 17
    /// command buffers that each set a mode, held at once, hold 17 pools; dropped uncommitted,
    /// the device keeps 16 free and destroys one. A command buffer of 300 modes in one encoder,
    /// whose queries fill one pool and start a second, takes two of the free ones, makes none,
    /// and writes 0 at each of the 300 offsets, a mode with no draw counting none; after it
    /// retires the device holds 16 again, and none once it drops.
    #[test]
    fn every_device_takes_back_and_bounds_its_occlusion_pools() {
        each_device(Label::VisibilityPools, |name, _, device| {
            let mut buffers = Buffers::new(&device);
            let visibility = buffers.of(&device, &[0xaa; 8 * 301]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(32).expect("a queue");
            let counters = device.counters();
            let pools = || counters.gauges().occlusion_pools;
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let encode = |modes: u64| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                for at in 0..modes {
                    ok(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 8 * at));
                }
                encoder.end_encoding();
                command_buffer
            };
            assert_eq!(pools(), 0, "{name}: a new device's pools");
            let held: Vec<_> = (0..17).map(|_| encode(1)).collect();
            assert_eq!(pools(), 17, "{name}: one pool for each command buffer");
            drop(held);
            assert_eq!(pools(), 16, "{name}: the pools kept free");
            let command_buffer = encode(300);
            assert_eq!(pools(), 16, "{name}: 300 queries from two free pools");
            run(name, &command_buffer);
            drop(command_buffer);
            within("the pools' return", || pools() == 16);
            let mut want = vec![0; 300];
            want.push(UNWRITTEN);
            assert_eq!(words(&visibility, 301), want, "{name}: the 300 words");
            println!("{name}: 17 pools held, 16 kept free, 300 queries from two of them");
        });
    }

    /// 200 command buffers, each a pass that sets a `Counting` mode and draws the whole target,
    /// run one after another: each takes the pool the last gave back as it retired, so the
    /// device's pools read 1 after the 100th and after the 200th, the word 64; and 0 once the
    /// device drops.
    #[test]
    fn every_device_s_occlusion_pools_stay_flat_over_200_passes_and_end_with_it() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::VisibilityPoolsFlat, |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 8]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut at = Vec::new();
            for iteration in 1..=200 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                let mut e = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(e.set_render_pipeline_state(&state));
                ok(e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(e.set_vertex_buffer(Some(&colors), 0, 1));
                ok(e.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
                e.end_encoding();
                run(name, &command_buffer);
                if iteration == 100 || iteration == 200 {
                    at.push(counters.gauges().occlusion_pools);
                }
            }
            assert_eq!(
                at,
                [1, 1],
                "{name}: the pools after the 100th and the 200th"
            );
            assert_eq!(words(&visibility, 1), [64], "{name}: the word");
            drop((state, buffers, positions, colors, visibility, color, queue));
            drop(device);
            assert_eq!(
                counters.gauges().occlusion_pools,
                0,
                "{name}: the pools at the device's drop"
            );
            println!("{name}: 200 passes flat at 1 pool after the 100th and the 200th; 0 at drop");
        });
    }

    /// Metal's refusals of a mode, each leaving the encoder's mode as it was: no visibility result
    /// buffer, an offset off a multiple of 8, past the buffer, taken before in the encoder, and
    /// one at a byte of the buffer's allocation off a multiple of 8. `Disabled` takes any offset
    /// with no buffer. The mode set after them counts the encoder's draw.
    #[test]
    fn every_device_refuses_what_metal_refuses_of_a_visibility_mode() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::VisibilityRefusals, |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 16]);
            let skewed = buffers.at(&device, &[0xaa; 16], 4);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let counting = VisibilityResultMode::Counting;
            // No buffer: `Disabled` at any offset, and no other mode.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_visibility_result_mode(VisibilityResultMode::Disabled, 1 << 40));
            assert_eq!(
                text(e.set_visibility_result_mode(VisibilityResultMode::Boolean, 0)),
                refused(Refusal::NoVisibilityResultBuffer),
                "{name}: no buffer"
            );
            e.end_encoding();
            run(name, &command_buffer);
            // A buffer whose allocation byte is off a multiple of 8.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(skewed.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (_, at) = crate::buffer::BufferObject::device_range(&skewed);
            assert_eq!(
                text(e.set_visibility_result_mode(counting, 8)),
                refused(Refusal::ArgumentPlace {
                    place: at + 8,
                    alignment: 8
                }),
                "{name}: a skewed buffer"
            );
            e.end_encoding();
            run(name, &command_buffer);
            // Offsets off 8 and past the buffer.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_render_pipeline_state(&state));
            ok(e.set_vertex_buffer(Some(&positions), 0, 0));
            ok(e.set_vertex_buffer(Some(&colors), 0, 1));
            for offset in [4, 16, u64::MAX - 7] {
                assert_eq!(
                    text(e.set_visibility_result_mode(counting, offset)),
                    refused(Refusal::VisibilityResultOffset { offset, length: 16 }),
                    "{name}: offset {offset}"
                );
            }
            ok(e.set_visibility_result_mode(counting, 0));
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.set_visibility_result_mode(counting, 8));
            ok(e.draw_primitives(PrimitiveType::Triangle, TOP, 3, 1, 0));
            e.end_encoding();
            run(name, &command_buffer);
            assert_eq!(words(&visibility, 2), [64, 32], "{name}: the words");
            println!("{name}: Metal's refusals of a visibility mode refused");
        });
    }

    /// Two `Accumulate` passes of one command buffer over words that hold values: a `Counting`
    /// result adds to its word's low 32 bits, which wrap, its high 32 bits kept; a `Boolean` one ORs
    /// 1 into it where a sample passed; a mode whose draws pass none, or that has none, and an
    /// offset no mode took, keep the word. The words of the recordings of the conformance cases
    /// `visibility-counting-accumulate`, `visibility-counting-accumulate-one-command-buffer` and
    /// `visibility-boolean-accumulate`, at this target's 64 samples.
    #[test]
    fn every_device_adds_an_accumulate_pass_s_results_to_its_words() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::VisibilityAccumulate, |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            const HIGH: u64 = 5 << 32;
            let start = [100, 5, 7, HIGH | 0xffff_fff8, 0, 2, 3, 0, 9, UNWRITTEN];
            let bytes: Vec<u8> = start.iter().flat_map(|w: &u64| w.to_le_bytes()).collect();
            let visibility = buffers.of(&device, &bytes);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let (counting, boolean) = (
                VisibilityResultMode::Counting,
                VisibilityResultMode::Boolean,
            );
            let first = [
                (counting, 0, Some(WHOLE)),
                (counting, 8, Some(NONE)),
                (counting, 16, None),
                (counting, 24, Some(WHOLE)),
                (boolean, 32, Some(TOP)),
                (boolean, 40, Some(TOP)),
                (boolean, 48, Some(TOP)),
                (boolean, 56, Some(NONE)),
                (boolean, 64, None),
            ];
            let second = [
                (counting, 0, Some(TOP)),
                (counting, 8, None),
                (boolean, 56, Some(WHOLE)),
            ];
            for modes in [&first[..], &second[..]] {
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                d.visibility_result_type = VisibilityResultType::Accumulate;
                let mut e = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(e.set_render_pipeline_state(&state));
                ok(e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(e.set_vertex_buffer(Some(&colors), 0, 1));
                for &(mode, offset, triangle) in modes {
                    ok(e.set_visibility_result_mode(mode, offset));
                    if let Some(first) = triangle {
                        ok(e.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
                    }
                }
                ok(e.set_visibility_result_mode(VisibilityResultMode::Disabled, 0));
                ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
                e.end_encoding();
            }
            run(name, &command_buffer);
            let want = [196, 5, 7, HIGH | 56, 1, 3, 3, 1, 9, UNWRITTEN];
            assert_eq!(words(&visibility, 10), want, "{name}: the words");
            println!("{name}: two Accumulate passes left {want:x?}");
        });
    }

    /// More counts to add than one of the kernel's blocks holds, in one encoder: 150 `Counting`
    /// modes of an `Accumulate` pass, the k-th of k % 3 draws, over words that hold k. Then a
    /// `Reset` pass whose modes take offsets again: the word is the sum of its draws, `Disabled`
    /// between or another offset, or the same mode set twice; and one that goes on from an encoder
    /// that took offset 8, whose word keeps that encoder's count and adds its own, while offset 0 is
    /// written anew.
    #[test]
    fn every_device_adds_a_mode_s_count_at_an_offset_taken_before() {
        const MODES: u64 = 150;
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::VisibilityRevisit, |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let bytes: Vec<u8> = (0..MODES).flat_map(u64::to_le_bytes).collect();
            let many = buffers.of(&device, &bytes);
            let visibility = buffers.of(&device, &[0xaa; 24]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = |results: &Buffer, kind, taken: &[u64]| {
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(results.clone());
                d.visibility_result_type = kind;
                d.visibility_offsets_taken = taken.to_vec();
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder
            };
            let draw = |encoder: &mut RenderCommandEncoder, first: u32| {
                ok(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0))
            };
            let counting = VisibilityResultMode::Counting;
            let (reset, accumulate) = (
                VisibilityResultType::Reset,
                VisibilityResultType::Accumulate,
            );
            let mut e = encoder(&many, accumulate, &[]);
            for k in 0..MODES {
                ok(e.set_visibility_result_mode(counting, 8 * k));
                for _ in 0..k % 3 {
                    draw(&mut e, TOP);
                }
            }
            e.end_encoding();
            let mut e = encoder(&visibility, reset, &[]);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(VisibilityResultMode::Disabled, 0));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, TOP);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, TOP);
            ok(e.set_visibility_result_mode(counting, 8));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(counting, 8));
            e.end_encoding();
            run(name, &command_buffer);
            let sums: Vec<u64> = (0..MODES).map(|k| k + 32 * (k % 3)).collect();
            assert_eq!(words(&many, MODES as usize), sums, "{name}: 150 sums");
            let first = [64 + 32 + 32 + 64, 64, UNWRITTEN];
            assert_eq!(words(&visibility, 3), first, "{name}: offsets taken again");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            d.visibility_offsets_taken = vec![8];
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_render_pipeline_state(&state));
            ok(e.set_vertex_buffer(Some(&positions), 0, 0));
            ok(e.set_vertex_buffer(Some(&colors), 0, 1));
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, TOP);
            ok(e.set_visibility_result_mode(counting, 8));
            draw(&mut e, TOP);
            e.end_encoding();
            run(name, &command_buffer);
            let second = [32, 64 + 32, UNWRITTEN];
            assert_eq!(
                words(&visibility, 3),
                second,
                "{name}: going on from an encoder"
            );
            println!("{name}: offsets taken again hold {first:x?}, then {second:x?}");
        });
    }

    /// A memory barrier after a draw that wrote memory, which ends the rendering, between two draws a
    /// mode counts: the mode's word is the sum of both, the query that ended early counted. The same
    /// barrier after a mode set and before its first draw splits no query. The draws that write
    /// memory rasterize nothing.
    #[test]
    fn every_device_counts_a_mode_s_draws_on_both_sides_of_a_memory_barrier() {
        let (Some(library), Some(engine)) =
            (examples(), library(&engine_dir().join("rvc_draw_bases.ll")))
        else {
            return;
        };
        let colored = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            (engine.function("draw_bases_in_a_vertex_function")).expect("the function"),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        each_device(Label::VisibilityBarrier, |name, _, device| {
            let writes = state(name, &device, &d);
            let colored = state(name, &device, &colored);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let out = buffers.of(&device, &[0u8; 32 * 16]);
            let visibility = buffers.of(&device, &[0xaa; 16]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.metrics();
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let counting = VisibilityResultMode::Counting;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let write = |e: &mut RenderCommandEncoder| {
                ok(e.set_render_pipeline_state(&writes));
                ok(e.set_vertex_buffer(Some(&out), 0, 0));
                ok(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            };
            let draw = |e: &mut RenderCommandEncoder, first: u32| {
                ok(e.set_render_pipeline_state(&colored));
                ok(e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(e.set_vertex_buffer(Some(&colors), 0, 1));
                ok(e.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
            };
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, WHOLE);
            write(&mut e);
            ok(e.memory_barrier());
            draw(&mut e, TOP);
            write(&mut e);
            ok(e.set_visibility_result_mode(counting, 8));
            ok(e.memory_barrier());
            draw(&mut e, WHOLE);
            e.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(words(&visibility, 2), [64 + 32, 64], "{name}: the words");
            assert_eq!(
                after.visibility_query_splits - before.visibility_query_splits,
                1,
                "{name}: the query that ended early"
            );
            println!("{name}: a mode counted 96 samples across a memory barrier");
        });
    }

    /// A draw that reads its pass's attachment through a texture, which ends the rendering first (a
    /// move to the feedback layout, or a copy into the attachment's shadow), after a draw a mode
    /// counts: the mode's word is the sum of both, the query that ended early counted; as a mode's
    /// first draw it splits none. A read in place, on a device without the loop whose target takes
    /// the input usage, ends nothing.
    #[test]
    fn every_device_counts_a_mode_s_draws_on_both_sides_of_an_attachment_read() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::VisibilityAttachmentRead, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let own = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 16]);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let in_place = !device.core().feedback_loop && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.metrics().visibility_query_splits;
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let counting = VisibilityResultMode::Counting;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_vertex_buffer(Some(&positions), 0, 0));
            ok(e.set_vertex_buffer(Some(&colors), 0, 1));
            ok(e.set_fragment_texture(Some(&color), 0));
            ok(e.set_render_pipeline_state(&plain));
            ok(e.set_visibility_result_mode(counting, 0));
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.set_render_pipeline_state(&own));
            ok(e.draw_primitives(PrimitiveType::Triangle, TOP, 3, 1, 0));
            ok(e.set_visibility_result_mode(counting, 8));
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            e.end_encoding();
            run(name, &command_buffer);
            let splits = counters.metrics().visibility_query_splits - before;
            assert_eq!(words(&visibility, 2), [64 + 32, 64], "{name}: the words");
            assert_eq!(
                splits,
                u64::from(!in_place),
                "{name}: the queries that ended early"
            );
            println!("{name}: a mode counted 96 samples across an attachment read, {splits} split");
        });
    }
}
