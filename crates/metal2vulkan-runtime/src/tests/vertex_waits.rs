// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! Draws whose vertex functions read what an earlier pass rendered, where a pass's first barrier
//! leaves its vertex stages out (`crate::unseen`): a barrier that reaches them comes before the
//! draw, once, ahead of the rendering where the draw is the pass's first and else between two
//! renderings, and the draw reads what the pass rendered; a draw that reads no such texture has
//! none.
//!
//! A texture placed in a heap is known by name as another is, and a draw whose vertex function
//! reads a placement that shares its memory with another waits too.
//!
//! What a pass's end copies, after the barrier that moves its attachments home, is memory that the
//! vertex stages after the pass wait for: a two-plane target's store and a resolve's copy into a
//! buffer.
//!
//! `examples/icb_direct_arguments`' `texture_vertex` reads the first texel of its texture and its
//! fragment function returns it over the whole target. `llvm-as` assembles the functions; without
//! it the test skips visibly.

use crate::tests::blit::on_device::settled;
use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::{library, pass, read, readable, run, state, SIDE};
use crate::tests::labels::Label;
use crate::texture::TextureObject;
use crate::{
    ClearColor, ColorAttachmentDescriptor, CommandBuffer, Error, FunctionDescriptor, HeapRange,
    HostBytes, IndexClass, LoadAction, MemoryClass, PixelFormat, PrimitiveType, Region,
    RenderPipelineDescriptor, StageSource, StorageMode, StoreAction, Texture, TextureDescriptor,
    TextureType, TextureUsage,
};
use metal2vulkan_devtools::fixtures_dir;

/// Passes of one command buffer, each drawing the texel its vertex function reads into the texture
/// the next one reads, after a pass that cleared the first: each reads what the pass before it
/// rendered. On a device whose passes render such a texture at home, each has one barrier more,
/// before its first draw of that texture, and ends its rendering for it where it drew another
/// before; a pass that draws a texture the host wrote has none, and neither has any where each pass
/// moves its attachment, whose first barrier reaches every stage.
#[test]
fn every_device_draws_what_an_earlier_pass_rendered_through_a_vertex_texture() {
    let Some(library) = library(&fixtures_dir().join("examples/icb_direct_arguments.ll")) else {
        return;
    };
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("texture_vertex"));
    d.fragment = Some(function("plain_fragment"));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    each_device(Label::VertexWaits, |name, _, device| {
        (device.grant_indices(IndexClass::Texture, 4096, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let reading = state(name, &device, &d);
        let targets: Vec<Texture> = (0..5)
            .map(|i| readable(&device, PixelFormat::RGBA8Unorm, 1, 4096 + i))
            .collect();
        let host = readable(&device, PixelFormat::RGBA8Unorm, 1, 4102);
        let [green, red] = [[0u8, 255, 0, 255], [255u8, 0, 0, 255]]
            .map(|texel| texel.repeat((SIDE * SIDE) as usize));
        let whole = Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        let row = u64::from(SIDE * 4);
        (host.replace_region(
            whole,
            0,
            0,
            HostBytes::from(&green[..]),
            row,
            row * u64::from(SIDE),
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let queue = device.new_command_queue(4).expect("a queue");
        // The upload that moves the new textures to their home layouts, in a submission apart.
        let upload = queue.command_buffer().expect("a command buffer");
        (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
        run(name, &upload);
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let counters = device.counters();
        settled(&device);
        let before = counters.metrics();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        // Red from a clear, then through each texture after it; green from the host's last.
        let mut cleared = pass(&targets[0], None);
        cleared.color_attachments[0].load_action = LoadAction::Clear;
        cleared.color_attachments[0].clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
        (command_buffer.render_command_encoder(&cleared))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .end_encoding();
        let reads = [
            [&targets[0], &targets[0]],
            [&targets[1], &targets[1]],
            [&host, &targets[2]],
            [&host, &host],
        ];
        for (sources, target) in reads.into_iter().zip(&targets[1..]) {
            let mut encoder = (command_buffer.render_command_encoder(&pass(target, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&reading));
            for source in sources {
                ok(encoder.set_vertex_texture(Some(source), 0));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            }
            encoder.end_encoding();
        }
        run(name, &command_buffer);
        let after = counters.metrics();
        for (at, target) in targets.iter().enumerate() {
            let want = if at == 4 { &green } else { &red };
            assert!(read(target, 4) == *want, "{name}: target {at}'s texels");
        }
        assert_eq!(
            [
                after.other_barriers - before.other_barriers,
                after.rendering_interrupts - before.rendering_interrupts
            ],
            if targets[0].renders_at_home() {
                [3, 1]
            } else {
                [0, 0]
            },
            "{name}: barriers, one for each pass that reads what the pass before it rendered, and \
             renderings ended for one, where the passes render at home"
        );
    });
}

/// The same of textures placed in a heap: a pass after one that rendered `alone`, whose bytes no
/// other placement's meet, leaves its vertex stages out of its first barrier, and has another
/// where its draw's vertex function reads `alone`, or `shared`, whose memory another placement
/// shares; a pass whose draws read a texture of memory of its own has none.
#[test]
fn every_device_waits_for_a_placed_texture_where_a_vertex_function_may_read_it() {
    let Some(library) = library(&fixtures_dir().join("examples/icb_direct_arguments.ll")) else {
        return;
    };
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("texture_vertex"));
    d.fragment = Some(function("plain_fragment"));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    each_device(Label::VertexWaitsHeap, |name, _, device| {
        (device.grant_indices(IndexClass::Texture, 4096, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let reading = state(name, &device, &d);
        let len = MemoryClass::Private.block_len();
        let block = (device.take_block(MemoryClass::Private, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let heap = HeapRange {
            block: block.id,
            offset: 0,
            len,
        };
        let mut t =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        t.storage_mode = StorageMode::Private;
        let fit = (device.heap_texture_size_and_align(&t))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let stride = fit.size.next_multiple_of(fit.align);
        let place = |at: u64, index| {
            (device.new_heap_texture(&t, Some(index), heap, at * stride))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let [alone, shared, over] = [(0, 4096), (1, 4097), (1, 4098)].map(|(at, i)| place(at, i));
        let targets: Vec<Texture> = (0..3)
            .map(|i| readable(&device, PixelFormat::RGBA8Unorm, 1, 4099 + i))
            .collect();
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let clear = |commands: &CommandBuffer, texture: &Texture, color| {
            let mut cleared = pass(texture, None);
            cleared.color_attachments[0].load_action = LoadAction::Clear;
            cleared.color_attachments[0].clear_color = color;
            (commands.render_command_encoder(&cleared))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
        };
        let queue = device.new_command_queue(4).expect("a queue");
        let before = queue.command_buffer().expect("a command buffer");
        clear(&before, &shared, ClearColor::new(0.0, 0.0, 1.0, 1.0));
        clear(&before, &targets[2], ClearColor::new(0.0, 1.0, 0.0, 1.0));
        run(name, &before);
        let counters = device.counters();
        settled(&device);
        let before = counters.metrics();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let draw = |source: &Texture, target: &Texture| {
            let mut encoder = (command_buffer.render_command_encoder(&pass(target, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_vertex_texture(Some(source), 0));
            ok(encoder.set_render_pipeline_state(&reading));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
        };
        clear(&command_buffer, &alone, ClearColor::new(1.0, 0.0, 0.0, 1.0));
        draw(&alone, &targets[0]);
        clear(&command_buffer, &alone, ClearColor::new(0.0, 0.0, 0.0, 1.0));
        // Green, which the command buffer before rendered.
        draw(&targets[2], &targets[1]);
        clear(&command_buffer, &alone, ClearColor::new(0.0, 0.0, 0.0, 1.0));
        draw(&shared, &targets[2]);
        run(name, &command_buffer);
        let after = counters.metrics();
        let [red, green, blue] = [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]]
            .map(|texel| texel.repeat((SIDE * SIDE) as usize));
        for (at, (target, want)) in targets.iter().zip([red, green, blue]).enumerate() {
            assert!(read(target, 4) == want, "{name}: target {at}'s texels");
        }
        let home = targets[0].renders_at_home() && alone.renders_at_home();
        assert_eq!(
            after.other_barriers - before.other_barriers,
            if home { 2 } else { 0 },
            "{name}: barriers for the reads of `alone` and `shared`"
        );
        drop((alone, shared, over, targets, command_buffer, queue));
        (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
    });
}

/// The draws that store a two-plane target's planes come after the pass and before what reads the
/// planes: one barrier orders them after what the pass rendered, whether the pass moves another
/// attachment home (a depth texture shaders read) or nothing, and a vertex function of the next
/// pass that reads the luma's bytes through a texture of its own reads what they stored.
#[test]
fn every_device_orders_a_two_plane_target_s_store_after_its_pass_and_before_a_vertex_function() {
    const WIDE: u32 = 512;
    const LUMA: u64 = WIDE as u64;
    const CHROMA: u64 = 2 * WIDE as u64;
    let Some(library) = library(&fixtures_dir().join("examples/icb_direct_arguments.ll")) else {
        return;
    };
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("texture_vertex"));
    d.fragment = Some(function("plain_fragment"));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    each_device(Label::VertexWaitsPlanes, |name, _, device| {
        if !device.core().translator.profile().second_planes() {
            println!("{name}: no second planes");
            return;
        }
        (device.grant_indices(IndexClass::Texture, 4096, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let reading = state(name, &device, &d);
        let len = u64::from(WIDE) * (LUMA + CHROMA);
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let buffer = (device.new_buffer(block.id, 0, len, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let sized = |format, usage| {
            let mut t = TextureDescriptor::new(TextureType::Type2D, format, WIDE, WIDE);
            t.usage = usage;
            t
        };
        let read_and_rendered = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        // Two indices each: the texture and its chroma plane.
        let planes = [
            (PixelFormat::RGB84442P, 4096),
            (PixelFormat::RGB84202P, 4101),
        ];
        let planes = planes.map(|(format, index)| {
            (buffer.new_ycbcr_texture(
                &sized(format, read_and_rendered),
                Some(index),
                [(0, LUMA), (u64::from(WIDE) * LUMA, CHROMA)],
                (crate::YCbCrRange::Full, crate::YCbCrMatrix::Bt709),
            ))
            .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
        });
        let luma = (buffer.new_texture(
            &sized(PixelFormat::R8Unorm, TextureUsage::SHADER_READ),
            Some(4098),
            0,
            LUMA,
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut deep = sized(PixelFormat::Depth32Float, read_and_rendered);
        deep.storage_mode = StorageMode::Private;
        let depth = (device.new_texture(&deep, Some(4099)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let target = readable(&device, PixelFormat::RGBA8Unorm, 1, 4100);
        let queue = device.new_command_queue(4).expect("a queue");
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let counters = device.counters();
        // The luma is the green, another in each case.
        let cases = [
            (51u8, &planes[0], None),
            (102, &planes[0], Some(&depth)),
            (153, &planes[1], None),
            (204, &planes[1], Some(&depth)),
        ];
        for (code, planes, sibling) in cases {
            let format = planes.descriptor().pixel_format;
            let with = sibling.map_or("alone", |_| "beside a depth texture");
            let with = format!("{format:?} {with}");
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut cleared = pass(planes, None);
            cleared.color_attachments[0].clear_color =
                ClearColor::new(0.2, f64::from(code) / 255.0, 0.6, 1.0);
            if let Some(depth) = sibling {
                cleared.depth_attachment.texture = Some(depth.clone());
                cleared.depth_attachment.load_action = LoadAction::Clear;
            }
            (command_buffer.render_command_encoder(&cleared))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            assert!(
                command_buffer.wrote_memory_for_test().expect("a recording"),
                "{name}: {with}: the stored planes are kept for the vertex stages after the pass"
            );
            let mut encoder = (command_buffer.render_command_encoder(&pass(&target, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&reading));
            ok(encoder.set_vertex_texture(Some(&luma), 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert!(
                after.pass_home_barriers - before.pass_home_barriers >= 1,
                "{name}: {with}: no barrier between the pass and the draws that store its planes"
            );
            let want = [code, 0, 0, 255].repeat((SIDE * SIDE) as usize);
            assert!(
                read(&target, 4) == want,
                "{name}: {with}: the luma a vertex function read"
            );
        }
    });
}

/// A resolve into a texture over a buffer that no pass renders into in place goes through the
/// texture's resolve image, which a copy takes to the buffer after the barrier that ends the pass:
/// a vertex function of the next pass that reads the buffer's bytes through a texture of its own
/// reads what the copy wrote, as after a resolve in place.
#[test]
fn every_device_orders_a_resolve_s_copy_into_a_buffer_before_a_vertex_function() {
    const WIDE: u32 = 512;
    const ROW: u64 = 4 * WIDE as u64;
    let Some(library) = library(&fixtures_dir().join("examples/icb_direct_arguments.ll")) else {
        return;
    };
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("texture_vertex"));
    d.fragment = Some(function("plain_fragment"));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    each_device(Label::VertexWaitsResolve, |name, _, device| {
        (device.grant_indices(IndexClass::Texture, 4096, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let reading = state(name, &device, &d);
        let len = u64::from(WIDE) * ROW;
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let buffer = (device.new_buffer(block.id, 0, len, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let format = PixelFormat::RGBA8Unorm;
        let mut td = TextureDescriptor::new(TextureType::Type2D, format, WIDE, WIDE);
        td.usage = TextureUsage::SHADER_READ;
        let [over, bytes] = [4096, 4097].map(|index| {
            (buffer.new_texture(&td, Some(index), 0, ROW))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        });
        let renders =
            (over.object().image_usage()).contains(ash::vk::ImageUsageFlags::COLOR_ATTACHMENT);
        let through = over.copied_over().is_none() && !renders;
        println!("{name}: through a resolve image: {through}");
        let mut samples =
            TextureDescriptor::new(TextureType::Type2DMultisample, format, WIDE, WIDE);
        samples.sample_count = 4;
        samples.usage = TextureUsage::RENDER_TARGET;
        samples.storage_mode = StorageMode::Private;
        let samples = (device.new_texture(&samples, Some(4098)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let target = readable(&device, format, 1, 4099);
        let queue = device.new_command_queue(4).expect("a queue");
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        for code in [102u8, 204] {
            settled(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut resolving = pass(&samples, None);
            let color = &mut resolving.color_attachments[0];
            color.clear_color = ClearColor::new(f64::from(code) / 255.0, 0.0, 0.0, 1.0);
            color.store_action = StoreAction::MultisampleResolve;
            color.resolve_texture = Some(over.clone());
            (command_buffer.render_command_encoder(&resolving))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            assert!(
                !through || command_buffer.wrote_memory_for_test().expect("a recording"),
                "{name}: the copied bytes are kept for the vertex stages after the pass"
            );
            let mut encoder = (command_buffer.render_command_encoder(&pass(&target, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&reading));
            ok(encoder.set_vertex_texture(Some(&bytes), 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let want = [code, 0, 0, 255].repeat((SIDE * SIDE) as usize);
            assert!(
                read(&target, 4) == want,
                "{name}: the texel a vertex function read"
            );
        }
    });
}
