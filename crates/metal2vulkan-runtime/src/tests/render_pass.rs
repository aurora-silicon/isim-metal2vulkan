//! The render pass objects of a device without the attachment feedback loop
//! (`crate::render_pass`), on the host.
//!
//! - A pipeline's object takes each colour attachment, by index, and second planes past them; an
//!   absent colour is none.
//! - Of the own inputs form, its subpass takes each colour below `IN_PLACE_COLORS`, including
//!   second planes, as the input attachment of its index. Of the no inputs
//!   form, none.
//! - One depth and stencil attachment, of the depth format where it is set, else the stencil's.
//! - The begin again loads every attachment but a resolve's.
//! - The device keeps the last 64 objects: past them the least recently used goes.
//!
//! Under a device cfg, on every device of the cfg's kind (lavapipe through the driver shim that
//! hides the loop for the form without it; a device with the loop holds no render pass object or
//! framebuffer):
//!
//! - A device without the loop keeps a pass's framebuffer for its views: 200 passes over the same
//!   target make one, the gauge 1 at the 100th and the 200th, 0 at the device's drop.
//! - A target dropped and its views freed, a new one of the same descriptor makes a framebuffer of
//!   its own, whether or not Vulkan gave its view the freed one's handle, and renders right.
//! - Past 64 targets the least recently used framebuffer goes from the device's list, but one a
//!   command buffer in flight began through lives until that command buffer retires; once the
//!   targets go, the next pass's miss drops every framebuffer of theirs.
//! - The begin's twin that loads every attachment is made at the encoder's first early end of its
//!   rendering, not as the pass begins.

use crate::pass::DiscardMask;
use crate::render_pass::{Form, Kept, Shape, KEPT};
use ash::vk;

const A: vk::Format = vk::Format::B8G8R8A8_UNORM;
const B: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const D: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const NONE: vk::Format = vk::Format::UNDEFINED;
const FOUR: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

fn form(colors: &[vk::Format], depth: vk::Format, stencil: vk::Format) -> Form {
    Form {
        colors: colors.to_vec(),
        depth,
        stencil,
        samples: FOUR,
    }
}

#[test]
fn colours_by_index_and_one_depth_and_stencil_attachment() {
    for inputs in [false, true] {
        let ([colors, resolves, depth_stencil], _) =
            Shape::of(&form(&[A, NONE, B], D, D), inputs).references();
        let each = |f: vk::Format| Some((f, FOUR));
        assert!(colors == [each(A), None, each(B)]);
        assert!(resolves.is_empty());
        assert!(depth_stencil == [each(D)]);
    }
}

#[test]
fn the_own_inputs_form_takes_each_colour_below_four_as_its_own_input() {
    let each = |f: vk::Format| Some((f, FOUR));
    // Five colours and a second plane: the inputs are the first four colours, absent ones none.
    let colors = [A, NONE, B, A, B, vk::Format::R8_UNORM];
    let own = Shape::of(&form(&colors, D, D), true);
    let (_, inputs) = own.references();
    assert!(inputs == Some(vec![each(A), None, each(B), each(A)]));
    assert!(own.inputs_are_colors());
    // Two colours and a plane: the plane below `IN_PLACE_COLORS` is its own input too.
    let (_, inputs) =
        Shape::of(&form(&[A, B, vk::Format::R8_UNORM], NONE, NONE), true).references();
    assert!(inputs == Some(vec![each(A), each(B), each(vk::Format::R8_UNORM)]));
    // No colour: no input, the form still its own.
    let (_, inputs) = Shape::of(&form(&[], D, NONE), true).references();
    assert!(inputs == Some(Vec::new()));
}

#[test]
fn the_no_inputs_form_takes_no_input() {
    let (_, inputs) = Shape::of(&form(&[A, B], D, D), false).references();
    assert!(inputs.is_none());
}

#[test]
fn compatibility_and_active_render_passes_share_self_dependency() {
    let colour = form(&[A, B], D, D);
    let depth_only = form(&[], D, NONE);

    // Without feedback_loop: only own-inputs carries the INPUT_ATTACHMENT_READ self-dependency.
    assert!(
        Shape::of(&colour, true).self_dependency(false)
            == Some((
                vk::AccessFlags::INPUT_ATTACHMENT_READ,
                vk::DependencyFlags::BY_REGION,
            ))
    );
    assert!(Shape::of(&colour, false).self_dependency(false).is_none());
    assert!(
        Shape::of(&depth_only, true).self_dependency(false)
            == Some((
                vk::AccessFlags::INPUT_ATTACHMENT_READ,
                vk::DependencyFlags::BY_REGION,
            ))
    );
    assert!(Shape::of(&depth_only, false)
        .self_dependency(false)
        .is_none());

    // With feedback_loop on mixed-capability devices: compatibility and active shapes emit the
    // exact same feedback-capable self-dependency so `feedback_moves` preserves compatibility
    // (`VUID-vkCmdDraw-renderPass-02684`).
    let own = Shape::of(&colour, true);
    let want_own = Some((
        vk::AccessFlags::INPUT_ATTACHMENT_READ | vk::AccessFlags::SHADER_READ,
        vk::DependencyFlags::BY_REGION | vk::DependencyFlags::FEEDBACK_LOOP_EXT,
    ));
    assert!(own.self_dependency(true) == want_own);
    assert!(own.resumed().self_dependency(true) == want_own);
    assert!(
        own.discarding(DiscardMask {
            colors: 0b1,
            depth: false,
            stencil: false,
        })
        .self_dependency(true)
            == want_own
    );

    let bare = Shape::of(&colour, false);
    let want_bare = Some((
        vk::AccessFlags::SHADER_READ,
        vk::DependencyFlags::BY_REGION | vk::DependencyFlags::FEEDBACK_LOOP_EXT,
    ));
    assert!(bare.self_dependency(true) == want_bare);
    assert!(bare.resumed().self_dependency(true) == want_bare);

    // Depth-only passes have no colour attachments and take no feedback-loop dependency.
    assert!(Shape::of(&depth_only, false)
        .self_dependency(true)
        .is_none());
    assert!(
        Shape::of(&depth_only, true).self_dependency(true)
            == Some((
                vk::AccessFlags::INPUT_ATTACHMENT_READ,
                vk::DependencyFlags::BY_REGION,
            ))
    );
}

#[test]
fn single_sample_colour_own_inputs_takes_two_subpasses() {
    let one = |colors: &[vk::Format]| Form {
        colors: colors.to_vec(),
        depth: D,
        stencil: D,
        samples: vk::SampleCountFlags::TYPE_1,
    };
    let single = Shape::of(&one(&[A]), true);
    assert!(single.two_subpasses());
    assert!(single.resumed().two_subpasses());
    let multi = Shape::of(&one(&[A, B]), true);
    assert!(multi.two_subpasses());
    assert!(multi.resumed().two_subpasses());
    assert!(Shape::of(&one(&[A, NONE, B]), true).two_subpasses());
    assert!(!Shape::of(&one(&[]), true).two_subpasses());
    assert!(!Shape::of(&one(&[A]), false).two_subpasses());
    assert!(!Shape::of(&one(&[A, B]), false).two_subpasses());
    assert!(!Shape::of(&form(&[A], D, D), true).two_subpasses());
    assert!(!Shape::of(&form(&[A, B], D, D), true).two_subpasses());
}

#[test]
fn second_planes_are_colours_past_metal_s() {
    let ([colors, _, depth_stencil], _) =
        Shape::of(&form(&[A, vk::Format::R8_UNORM], NONE, NONE), false).references();
    assert!(colors == [Some((A, FOUR)), Some((vk::Format::R8_UNORM, FOUR))]);
    assert!(depth_stencil == [None]);
}

#[test]
fn one_depth_and_stencil_attachment() {
    let stencil = vk::Format::S8_UINT;
    let ([_, _, only], _) = Shape::of(&form(&[], NONE, stencil), false).references();
    assert!(only == [Some((stencil, FOUR))]);
    let ([_, _, depth], _) = Shape::of(&form(&[], D, NONE), false).references();
    assert!(depth == [Some((D, FOUR))]);
}

#[test]
fn optional_stores_only_change_the_selected_colour_descriptions() {
    let mut form = form(&[A, NONE, B, A], NONE, NONE);
    form.samples = vk::SampleCountFlags::TYPE_1;
    let store = vk::AttachmentStoreOp::STORE;
    let skip = vk::AttachmentStoreOp::DONT_CARE;
    for inputs in [false, true] {
        let initial = Shape::of(&form, inputs);
        let final_pass = initial.discarding(DiscardMask {
            colors: 0b1100,
            depth: false,
            stencil: false,
        });
        assert!(initial != final_pass);
        assert!(initial.references() == final_pass.references());
        assert!(initial.loads() == final_pass.loads());
        assert!(initial.two_subpasses() == final_pass.two_subpasses());
        assert!(initial.stores() == [store; 3]);
        assert!(initial.resumed().stores() == [store; 3]);
        assert!(final_pass.stores() == [store, skip, skip]);
    }
}

#[test]
fn optional_stores_for_multisample_resolve_keep_the_resolve_store() {
    let form = form(&[A], NONE, NONE);
    let store = vk::AttachmentStoreOp::STORE;
    let skip = vk::AttachmentStoreOp::DONT_CARE;
    for inputs in [false, true] {
        let initial = Shape::of(&form, inputs).with_resolve(0);
        let final_pass = initial.discarding(DiscardMask {
            colors: 0b1,
            depth: false,
            stencil: false,
        });
        assert!(initial != final_pass);
        assert!(initial.references() == final_pass.references());
        assert!(initial.loads() == final_pass.loads());
        assert!(!initial.two_subpasses());
        assert!(!final_pass.two_subpasses());
        assert!(initial.stores() == [store, store]);
        assert!(initial.resumed().stores() == [store, store]);
        assert!(final_pass.stores() == [skip, store]);
    }
}

#[test]
fn optional_stores_update_depth_and_stencil_independently() {
    let mut form = form(&[A, B], D, D);
    form.samples = vk::SampleCountFlags::TYPE_1;
    let store = vk::AttachmentStoreOp::STORE;
    let skip = vk::AttachmentStoreOp::DONT_CARE;
    for inputs in [false, true] {
        let initial = Shape::of(&form, inputs);
        assert!(initial.stores() == [store, store, store]);
        assert!(initial.stencil_stores() == [skip, skip, store]);

        let depth_only = initial.discarding(DiscardMask {
            colors: 0,
            depth: true,
            stencil: false,
        });
        assert!(initial != depth_only);
        assert!(initial.references() == depth_only.references());
        assert!(initial.loads() == depth_only.loads());
        assert!(initial.two_subpasses() == depth_only.two_subpasses());
        assert!(depth_only.stores() == [store, store, skip]);
        assert!(depth_only.stencil_stores() == [skip, skip, store]);

        let stencil_only = initial.discarding(DiscardMask {
            colors: 0,
            depth: false,
            stencil: true,
        });
        assert!(initial != stencil_only);
        assert!(initial.references() == stencil_only.references());
        assert!(initial.loads() == stencil_only.loads());
        assert!(initial.two_subpasses() == stencil_only.two_subpasses());
        assert!(stencil_only.stores() == [store, store, store]);
        assert!(stencil_only.stencil_stores() == [skip, skip, skip]);

        let color_and_both = initial.discarding(DiscardMask {
            colors: 0b10,
            depth: true,
            stencil: true,
        });
        assert!(initial != color_and_both);
        assert!(initial.references() == color_and_both.references());
        assert!(initial.loads() == color_and_both.loads());
        assert!(initial.two_subpasses() == color_and_both.two_subpasses());
        assert!(color_and_both.stores() == [store, skip, skip]);
        assert!(color_and_both.stencil_stores() == [skip, skip, skip]);
    }
}

#[test]
fn the_begin_again_loads_everything() {
    for inputs in [false, true] {
        let shape = Shape::of(&form(&[A, B], D, D), inputs);
        let load = vk::AttachmentLoadOp::LOAD;
        assert!(shape
            .resumed()
            .loads()
            .iter()
            .all(|&ops| ops == (load, load)));
        assert!(shape.resumed() == shape.resumed().resumed());
    }
}

#[test]
fn the_device_keeps_the_last_kept() {
    let mut kept: Kept<u32, u32> = Kept::new();
    for key in 0..KEPT as u32 {
        kept.keep(key, key);
    }
    assert_eq!(kept.len(), KEPT, "nothing goes out below {KEPT}");
    // Key 0 used again: key 1 is the least recently used.
    assert_eq!(kept.find(&0), Some(0));
    kept.keep(1000, 1000);
    assert_eq!(kept.len(), KEPT, "one past KEPT puts one out");
    assert_eq!(kept.find(&1), None);
    assert_eq!(kept.find(&0), Some(0));
    assert_eq!(kept.find(&1000), Some(1000));
    for key in 2000..2000 + 2 * KEPT as u32 {
        kept.keep(key, key);
    }
    assert_eq!(kept.len(), KEPT);
}

/// What the device stops keeping it hands back, for the caller to drop once it has let go of the
/// lock over what it keeps: a framebuffer's drop gives the reaper a job. The 65th value kept hands
/// back the least recently used, and a retain the values it forgets; none is dropped inside.
#[test]
fn the_device_hands_back_what_it_stops_keeping() {
    let values: Vec<std::sync::Arc<u32>> = (0..=KEPT as u32).map(std::sync::Arc::new).collect();
    let mut kept: Kept<u32, std::sync::Arc<u32>> = Kept::new();
    for key in 0..KEPT as u32 {
        assert!(
            kept.keep(key, std::sync::Arc::clone(&values[key as usize]))
                .is_none(),
            "nothing goes out below {KEPT}"
        );
    }
    let out = kept.keep(KEPT as u32, std::sync::Arc::clone(&values[KEPT]));
    let out = out.expect("the 65th hands one back");
    assert_eq!(*out, 0, "the least recently used");
    assert_eq!(
        std::sync::Arc::strong_count(&values[0]),
        2,
        "not dropped inside"
    );
    drop(out);
    let gone = kept.retain(|key| key % 2 == 0);
    assert_eq!(gone.len(), KEPT / 2, "the odd keys");
    assert!(gone.iter().all(|value| **value % 2 == 1));
    assert!(gone
        .iter()
        .all(|value| std::sync::Arc::strong_count(value) == 2));
    assert_eq!(kept.len(), KEPT / 2, "the even keys, 2 to 64");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::Core;
    use crate::reaper::Job;
    use crate::render_pass::KEPT;
    use crate::tests::command::on_device::{each_device, finished, shared_event, within, PATIENCE};
    use crate::tests::draw::on_device::{
        descriptor, examples, library, pass, read, run, state, target, texels, vertices, Buffers,
        BLACK, BLUE, GREEN, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        ClearColor, CommandBuffer, CommandBufferStatus, CommandQueue, CullMode, Device, Error,
        PixelFormat, PrimitiveType, Texture, TextureUsage,
    };
    use std::sync::{mpsc, Arc};

    /// The framebuffers this thread's passes made (`crate::render_pass::FRAMEBUFFERS_MADE`).
    fn made() -> u64 {
        crate::render_pass::FRAMEBUFFERS_MADE.with(std::cell::Cell::get)
    }

    /// An `RGBA8Unorm` render target of the draw tests' side.
    fn color(device: &Device) -> Texture {
        target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET)
    }

    /// One pass in `command_buffer` that clears `texture` to `clear` and draws nothing.
    fn clear(name: &str, command_buffer: &CommandBuffer, texture: &Texture, clear: [f32; 4]) {
        let mut d = pass(texture, None);
        let [r, g, b, a] = clear.map(f64::from);
        d.color_attachments[0].clear_color = ClearColor::new(r, g, b, a);
        (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .end_encoding();
    }

    /// [`clear`] in a command buffer of its own on `queue`, committed and complete with no error.
    fn cleared(name: &str, queue: &CommandQueue, texture: &Texture, color: [f32; 4]) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        clear(name, &command_buffer, texture, color);
        run(name, &command_buffer);
    }

    /// Holds `device`'s reaper at a job of the test's until the sender this returns drops, at the
    /// test's word or in its panic: the frees given it meanwhile wait, and the gauges they lower
    /// with them.
    fn held_reaper(device: &Device) -> mpsc::Sender<()> {
        let (resume, parked) = mpsc::channel::<()>();
        (device.core().reaper).give(Job::Teardown(Box::new(move |_: &Arc<Core>| {
            let _ = parked.recv();
        })));
        resume
    }

    /// Waits for `device`'s reaper to do every job given it before this call: it does its queue
    /// in order, one job at a time (`crate::reaper::run`), so the job this gives it runs after
    /// them, each free's gauge lowered.
    fn reaped(device: &Device) {
        let (done, at) = mpsc::channel::<()>();
        (device.core().reaper).give(Job::Teardown(Box::new(move |_: &Arc<Core>| {
            let _ = done.send(());
        })));
        (at.recv_timeout(PATIENCE)).expect("the reaper at the test's job");
    }

    /// A device with the loop: a pass made no framebuffer (`made_by_it`) and the gauge reads 0.
    fn none_with_the_loop(name: &str, device: &Device, made_by_it: u64) {
        assert_eq!(
            made_by_it, 0,
            "{name}: a device with the loop makes no framebuffer"
        );
        assert_eq!(device.counters().gauges().framebuffers, 0, "{name}");
        println!("{name}: the loop: no framebuffer");
    }

    /// A device with the attachment feedback loop renders through dynamic rendering alone, so it
    /// holds no render pass object or framebuffer; one without it renders each pass through a
    /// render pass object and a framebuffer of the pass's views, which it keeps past the pass's
    /// command buffer. At the device's drop both gauges read zero.
    #[test]
    fn every_device_renders_through_render_pass_objects_only_without_the_loop() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let test = Label::RenderPassObjects;
        each_device(test, |name, _, device| {
            let looped = !device.core().render_pass_inputs;
            let counters = device.counters();
            let drawn = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&drawn));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            let encoded = counters.gauges();
            println!(
                "{name}: loop {looped}: render pass objects {}, framebuffers {}",
                encoded.render_passes, encoded.framebuffers
            );
            match looped {
                true => assert_eq!(
                    (encoded.render_passes, encoded.framebuffers),
                    (0, 0),
                    "{name}: a device with the loop renders through dynamic rendering alone"
                ),
                false => {
                    // At least the state's object and the pass's begin.
                    assert!(encoded.render_passes >= 2, "{name}: render pass objects");
                    assert_eq!(encoded.framebuffers, 1, "{name}: the pass's framebuffer");
                }
            }
            run(name, &command_buffer);
            assert_eq!(read(&color, 4), texels(|_, _| BLUE), "{name}");
            drop(command_buffer);
            // The device keeps the pass's framebuffer past its command buffer, for its views.
            let kept = counters.gauges().framebuffers;
            assert_eq!(
                kept,
                u64::from(!looped),
                "{name}: the framebuffer the device keeps"
            );
            // The render pass objects and the framebuffer the device keeps go with it.
            drop((drawn, buffers, positions, colors, color, queue));
            drop(device);
            let dropped = counters.gauges();
            for (kind, value) in [
                ("render_passes", dropped.render_passes),
                ("framebuffers", dropped.framebuffers),
            ] {
                println!("M2V-MATRIX gauge {test}/{kind}@drop {value}");
            }
            assert_eq!(
                (dropped.render_passes, dropped.framebuffers),
                (0, 0),
                "{name}: the render pass objects' gauges at the device's drop"
            );
        });
    }

    /// 200 passes over one target, each cleared in a command buffer of its own, run and retired:
    /// a device without the loop makes one framebuffer, which it keeps, so the gauge reads 1 at
    /// the 100th pass and at the 200th, and 0 at the device's drop. The target reads the last
    /// pass's clear.
    #[test]
    fn every_device_without_the_loop_makes_one_framebuffer_for_two_hundred_passes_over_one_target()
    {
        each_device(Label::FramebuffersKept, |name, _, device| {
            let looped = !device.core().render_pass_inputs;
            let counters = device.counters();
            let queue = device.new_command_queue(4).expect("a queue");
            let target = color(&device);
            let before = made();
            let mut gauged = Vec::new();
            for n in 1..=200 {
                let clear = [BLUE, GREEN][n % 2];
                cleared(name, &queue, &target, clear);
                if n % 100 == 0 {
                    gauged.push(counters.gauges().framebuffers);
                }
            }
            let made_by_it = made() - before;
            println!("{name}: loop {looped}: 200 passes made {made_by_it} framebuffers, gauged {gauged:?}");
            assert_eq!(
                read(&target, 4),
                texels(|_, _| BLUE),
                "{name}: the last clear"
            );
            if looped {
                return none_with_the_loop(name, &device, made_by_it);
            }
            assert_eq!(made_by_it, 1, "{name}: framebuffers made");
            assert_eq!(
                gauged,
                [1, 1],
                "{name}: the gauge at the 100th and the 200th pass"
            );
        });
    }

    /// A target cleared, then dropped and its views freed, then a target of the same descriptor
    /// cleared, eight times: each pass makes a framebuffer of its own, the device's kept one of
    /// the dropped target's views matching it never, and each target reads its clear. Whether
    /// Vulkan gave the new view the freed one's handle is printed, and gates nothing.
    #[test]
    fn every_device_without_the_loop_makes_a_framebuffer_for_a_new_view_on_a_freed_handle() {
        each_device(Label::FramebuffersFreedHandles, |name, _, device| {
            let looped = !device.core().render_pass_inputs;
            let counters = device.counters();
            let queue = device.new_command_queue(4).expect("a queue");
            let views = counters.gauges().attachment_views;
            let before = made();
            let mut freed = Vec::new();
            let mut reused = 0;
            for round in 0..8 {
                let target = color(&device);
                let clear = [BLUE, GREEN][round % 2];
                cleared(name, &queue, &target, clear);
                assert_eq!(
                    read(&target, 4),
                    texels(|_, _| clear),
                    "{name}: round {round}"
                );
                let handles = target.attachment_view_handles();
                reused += usize::from(handles.iter().any(|h| freed.contains(h)));
                assert_eq!(
                    made() - before,
                    if looped { 0 } else { round as u64 + 1 },
                    "{name}: round {round}: one framebuffer for each new target's pass"
                );
                freed = handles;
                drop(target);
                within("the target's views freed", || {
                    counters.gauges().attachment_views == views
                });
            }
            println!(
                "{name}: loop {looped}: {reused} of 7 new views took the handle of the view freed \
                 before them"
            );
            if looped {
                none_with_the_loop(name, &device, made() - before);
            }
        });
    }

    /// 65 targets, each cleared once: the first by a command buffer that then waits at an event,
    /// in flight, the other 64 on another queue, each retired before the next. The device's list
    /// keeps the last 64 framebuffers; the first, the least recently used, goes from it, but its
    /// command buffer keeps it, so the gauge reads 65 while that command buffer is in flight and
    /// 64 once it retires, and the first target reads its clear. With every target dropped, the
    /// next pass, over a new target, finds no framebuffer of its views and drops every one of the
    /// targets' as it keeps its own. Each goes to the reaper, whose free lowers the gauge: with
    /// the reaper held over that pass the gauge reads 65, and 1 once the reaper has done the jobs
    /// given it before one of the test's.
    #[test]
    fn every_device_without_the_loop_keeps_64_framebuffers_and_one_in_flight_past_them() {
        each_device(Label::FramebuffersPastBound, |name, _, device| {
            let looped = !device.core().render_pass_inputs;
            let counters = device.counters();
            let gauge = || counters.gauges().framebuffers;
            let queue = device.new_command_queue(4).expect("a queue");
            let other = device.new_command_queue(4).expect("a queue");
            let views = counters.gauges().attachment_views;
            let targets: Vec<Texture> = (0..=KEPT).map(|_| color(&device)).collect();
            let (ran, release) = (shared_event(&device), shared_event(&device));
            let before = made();

            let held = queue.command_buffer().expect("a command buffer");
            clear(name, &held, &targets[0], BLUE);
            (held.encode_signal_event(ran.as_event(), 1)).expect("a signal");
            (held.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            assert!(
                (ran.wait_until_signaled_value(1, PATIENCE)).expect("a wait"),
                "{name}: the held command buffer's pass ran"
            );
            for target in &targets[1..] {
                cleared(name, &other, target, GREEN);
            }
            let (in_flight, made_by_them) = (gauge(), made() - before);
            println!(
                "{name}: loop {looped}: {made_by_them} framebuffers for {} targets, {in_flight} \
                 live with one in flight",
                KEPT + 1
            );
            assert_eq!(
                held.status(),
                CommandBufferStatus::Committed,
                "{name}: in flight"
            );
            if !looped {
                assert_eq!(
                    made_by_them,
                    KEPT as u64 + 1,
                    "{name}: one framebuffer a target"
                );
                assert_eq!(
                    in_flight,
                    KEPT as u64 + 1,
                    "{name}: the list's {KEPT} and the one the command buffer in flight keeps"
                );
            }
            release.set_signaled_value(1);
            finished(name, &held);
            assert_eq!(held.error(), None, "{name}");
            drop(held);
            if !looped {
                within("the held framebuffer's free", || gauge() == KEPT as u64);
            }
            assert_eq!(
                read(&targets[0], 4),
                texels(|_, _| BLUE),
                "{name}: the held pass"
            );
            drop(targets);
            within("the targets' views freed", || {
                counters.gauges().attachment_views == views
            });
            let last = color(&device);
            let resume = held_reaper(&device);
            cleared(name, &other, &last, BLUE);
            let held = gauge();
            drop(resume);
            reaped(&device);
            let after = gauge();
            println!(
                "{name}: {held} with the reaper held, {after} once it went on, after the targets \
                 went and one more pass"
            );
            if looped {
                return none_with_the_loop(name, &device, made() - before);
            }
            assert_eq!(
                held,
                KEPT as u64 + 1,
                "{name}: the dead framebuffers' frees wait for the reaper"
            );
            assert_eq!(
                after, 1,
                "{name}: the dead framebuffers dropped at the next miss"
            );
        });
    }

    /// A pass that clears its target and draws, its rendering never ended early, makes one render
    /// pass object past its state's, its begin; a pass of the same descriptor whose memory barrier
    /// after a draw that writes memory (`rvc_draw_bases.ll`'s `draw_bases_in_a_vertex_function`,
    /// rasterization disabled) ends its rendering and begins it again makes one more, the twin
    /// that loads every attachment. Both read green over the clear's black.
    #[test]
    fn every_device_without_the_loop_makes_a_begin_s_twin_at_its_first_early_end() {
        use crate::{
            ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
        };
        let Some(examples) = examples() else {
            return;
        };
        let Some(engine) = library(&metal2vulkan_devtools::engine_dir().join("rvc_draw_bases.ll"))
        else {
            return;
        };
        let plain = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut storing =
            RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
                (engine.function("draw_bases_in_a_vertex_function")).expect("the function"),
            )));
        storing.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        storing.rasterization_enabled = false;
        each_device(Label::RenderPassTwin, |name, _, device| {
            let looped = !device.core().render_pass_inputs;
            let counters = device.counters();
            let plain = state(name, &device, &plain);
            let storing = state(name, &device, &storing);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let out = buffers.of(&device, &[0u8; 32 * 16]);
            let queue = device.new_command_queue(4).expect("a queue");
            let target = color(&device);
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The top half green over the clear's black; where `interrupted`, a draw that writes
            // memory and a barrier after it end the rendering and begin it again.
            let encoded = |interrupted: bool| {
                let objects = counters.gauges().render_passes;
                let interrupts = counters.metrics().rendering_interrupts;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&target, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.set_cull_mode(CullMode::None);
                draw(encoder.set_render_pipeline_state(&plain));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                if interrupted {
                    draw(encoder.set_render_pipeline_state(&storing));
                    draw(encoder.set_vertex_buffer(Some(&out), 0, 0));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    draw(encoder.memory_barrier());
                }
                encoder.end_encoding();
                let made = counters.gauges().render_passes - objects;
                run(name, &command_buffer);
                let want = texels(|_, y| if y < SIDE / 2 { GREEN } else { BLACK });
                assert_eq!(read(&target, 4), want, "{name}: interrupted {interrupted}");
                let ended = counters.metrics().rendering_interrupts - interrupts;
                assert_eq!(
                    ended,
                    u64::from(interrupted),
                    "{name}: renderings ended early"
                );
                made
            };
            let begun = encoded(false);
            let resumed = encoded(true);
            println!(
                "{name}: loop {looped}: render pass objects made: {begun} by a pass, {resumed} by \
                 one of its shape ended early"
            );
            let want = if looped { [0, 0] } else { [1, 1] };
            assert_eq!([begun, resumed], want, "{name}: the begin, then its twin");
            drop((
                plain, storing, buffers, positions, colors, out, target, queue,
            ));
        });
    }

    /// On `adreno_two_subpasses`, inline single-sample colour passes defer choosing the
    /// two-subpass `own_inputs` form until a draw actually reads an attachment in place:
    /// - a plain non-fetching pass stays in single-subpass `no_inputs` with 0 interrupts,
    /// - a pass whose first draw reads in place opens directly in `own_inputs` with 0 interrupts,
    /// - a mixed pass (non-fetching draw 0 followed by an in-place read draw 1) upgrades cleanly
    ///   and preserves exact pixel values.
    #[test]
    fn lazy_own_inputs_skips_two_subpasses_when_unused_and_upgrades_on_demand() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::LazyOwnInputs, |name, _, device| {
            let adreno = device.core().adreno_two_subpasses;
            let looped = device.core().feedback_loop;
            let uses_passes = device.core().render_pass_inputs;
            (device.grant_indices(crate::IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain_state = state(name, &device, &plain);
            let own_state = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(
                &device,
                &crate::tests::draw::on_device::floats(&[whole; 3].concat()),
            );
            let colors: Vec<f32> = [BLUE, [0.0, 1.0, 0.0, 0.0], BLUE]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &crate::tests::draw::on_device::floats(&colors));
            let color =
                crate::tests::draw::on_device::readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let uses_own = uses_passes && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));

            // 1. Plain non-fetching pass: stays `no_inputs` on Adreno, 0 interrupts.
            let before = counters.metrics();
            let cb = queue.command_buffer().expect("cb");
            let mut enc = cb.render_command_encoder(&pass(&color, None)).expect("enc");
            draw(enc.set_render_pipeline_state(&plain_state));
            draw(enc.set_vertex_buffer(Some(&positions), 0, 0));
            draw(enc.set_vertex_buffer(Some(&colors), 0, 1));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            if adreno {
                assert!(
                    !enc.is_own_inputs(),
                    "{name}: plain pass stays single-subpass"
                );
            }
            enc.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            assert_eq!(
                after.rendering_interrupts - before.rendering_interrupts,
                0,
                "{name}: plain pass interrupts"
            );
            assert_eq!(read(&color, 4), texels(|_, _| BLUE), "{name}: plain pixels");

            // 2. Mixed pass: draw 0 plain (BLUE) -> draw 1 in-place read (+GREEN) upgrades cleanly.
            let cb = queue.command_buffer().expect("cb");
            let mut enc = cb.render_command_encoder(&pass(&color, None)).expect("enc");
            draw(enc.set_vertex_buffer(Some(&positions), 0, 0));
            draw(enc.set_vertex_buffer(Some(&colors), 0, 1));
            draw(enc.set_render_pipeline_state(&plain_state));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            if adreno {
                assert!(
                    !enc.is_own_inputs(),
                    "{name}: mixed pass starts single-subpass on draw 0"
                );
            }
            draw(enc.memory_barrier());
            draw(enc.set_fragment_texture(Some(&color), 0));
            draw(enc.set_render_pipeline_state(&own_state));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            if uses_own {
                assert!(
                    enc.is_own_inputs(),
                    "{name}: mixed pass upgrades to own_inputs for draw 1"
                );
            }
            enc.end_encoding();
            run(name, &cb);
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [0.0, 1.0, 1.0, 1.0]),
                "{name}: mixed pass pixels (BLUE + GREEN)"
            );

            // 3. Draw-0 in-place read: opens directly in `own_inputs` with 0 interrupts.
            // On feedback-loop devices, `feedback_moves` opens the cleared pass before moving the
            // attachment into the feedback layout, which counts 1 interruption.
            let before = counters.metrics();
            let cb = queue.command_buffer().expect("cb");
            let mut enc = cb.render_command_encoder(&pass(&color, None)).expect("enc");
            draw(enc.set_vertex_buffer(Some(&positions), 0, 0));
            draw(enc.set_vertex_buffer(Some(&colors), 0, 1));
            draw(enc.set_fragment_texture(Some(&color), 0));
            draw(enc.set_render_pipeline_state(&own_state));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            if uses_own {
                assert!(
                    enc.is_own_inputs(),
                    "{name}: draw-0 fetch opens directly in own_inputs"
                );
            }
            enc.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            if uses_own {
                assert_eq!(
                    after.rendering_interrupts - before.rendering_interrupts,
                    0,
                    "{name}: draw-0 fetch interrupts"
                );
            } else if looped {
                assert_eq!(
                    after.rendering_interrupts - before.rendering_interrupts,
                    1,
                    "{name}: draw-0 cleared feedback-loop fetch interrupts"
                );
            }
            assert_eq!(
                read(&color, 4),
                texels(|_, _| BLUE),
                "{name}: draw-0 fetch pixels"
            );

            // Case 4: mixed pass with prefer_own_inputs = true opens directly in own_inputs with
            // zero mid-pass upgrade interrupts on devices using own-input render passes.
            let before = counters.metrics();
            let cb = queue.command_buffer().expect("cb");
            let mut desc = pass(&color, None);
            desc.prefer_own_inputs = true;
            let mut enc = cb
                .render_command_encoder(&desc)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            if uses_own {
                assert!(
                    enc.is_own_inputs(),
                    "{name}: prefer_own_inputs opens directly in own_inputs"
                );
            }
            draw(enc.set_vertex_buffer(Some(&positions), 0, 0));
            draw(enc.set_vertex_buffer(Some(&colors), 0, 1));
            draw(enc.set_render_pipeline_state(&plain_state));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(enc.memory_barrier());
            draw(enc.set_fragment_texture(Some(&color), 0));
            draw(enc.set_render_pipeline_state(&own_state));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            enc.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            if uses_own {
                assert_eq!(
                    after.rendering_interrupts - before.rendering_interrupts,
                    0,
                    "{name}: prefer_own_inputs mixed pass interrupts"
                );
            }
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [0.0, 1.0, 1.0, 1.0]),
                "{name}: prefer_own_inputs mixed pass pixels (BLUE + GREEN)"
            );

            // Case 5: drawless Clear+Store pass materializes on end_encoding with 0 interrupts.
            let before = counters.metrics();
            let cb = queue.command_buffer().expect("cb");
            let mut clear_desc = pass(&color, None);
            clear_desc.color_attachments[0].clear_color = ClearColor {
                red: 1.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let enc = cb
                .render_command_encoder(&clear_desc)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            enc.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            assert_eq!(
                after.rendering_interrupts - before.rendering_interrupts,
                0,
                "{name}: drawless Clear+Store interrupts"
            );
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [1.0, 0.0, 0.0, 1.0]),
                "{name}: drawless Clear+Store pixels (RED)"
            );

            // Case 6: uses_own_inputs() distinguishes plain vs static framebuffer-fetch pipelines.
            assert!(
                !plain_state.uses_own_inputs(),
                "{name}: plain pipeline does not use own inputs"
            );
            if let Some(engine) = crate::tests::draw::on_device::library(
                &metal2vulkan_devtools::engine_dir().join("fragment_fetch.ll"),
            ) {
                let mut fd = descriptor(&library, "colored_fragment", PixelFormat::RGBA16Float);
                fd.fragment = Some(metal2vulkan::pipeline::StageSource::Function(
                    crate::FunctionDescriptor::new(
                        engine.function("fetch_ordered").expect("fetch_ordered"),
                    ),
                ));
                let fetch_state = state(name, &device, &fd);
                assert!(
                    fetch_state.uses_own_inputs(),
                    "{name}: static framebuffer-fetch pipeline reports uses_own_inputs()"
                );
            }

            // Case 7: a pass with discardable memoryless scratch still defers `own_inputs` on
            // Adreno and keeps deferred stores (`stores_deferred()`) without opening an eager
            // secondary; a mixed pass with memoryless scratch upgrades cleanly.
            let mut scratch_td = crate::TextureDescriptor::new(
                crate::TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                SIDE,
                SIDE,
            );
            scratch_td.usage = TextureUsage::RENDER_TARGET;
            scratch_td.storage_mode = crate::StorageMode::Memoryless;
            let scratch = device
                .new_texture_for_views(&scratch_td)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut plain_s = plain.clone();
            plain_s.color_attachments[1] = Some(crate::ColorAttachmentDescriptor::new(
                PixelFormat::RGBA8Unorm,
            ));
            let plain_s_state = state(name, &device, &plain_s);
            let mut own_s = own.clone();
            own_s.color_attachments[1] = Some(crate::ColorAttachmentDescriptor::new(
                PixelFormat::RGBA8Unorm,
            ));
            let own_s_state = state(name, &device, &own_s);
            let mut scratch_pass = pass(&color, None);
            scratch_pass.color_attachments[1].texture = Some(scratch);
            scratch_pass.color_attachments[1].load_action = crate::LoadAction::Clear;
            scratch_pass.color_attachments[1].store_action = crate::StoreAction::DontCare;

            let before = counters.metrics();
            let cb = queue.command_buffer().expect("cb");
            let mut enc = cb.render_command_encoder(&scratch_pass).expect("enc");
            assert!(
                enc.stores_deferred(),
                "{name}: memoryless scratch pass defers stores before draw"
            );
            draw(enc.set_render_pipeline_state(&plain_s_state));
            draw(enc.set_vertex_buffer(Some(&positions), 0, 0));
            draw(enc.set_vertex_buffer(Some(&colors), 0, 1));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            if adreno {
                assert!(
                    !enc.is_own_inputs(),
                    "{name}: memoryless scratch plain pass stays single-subpass"
                );
            }
            assert!(
                enc.stores_deferred(),
                "{name}: memoryless scratch plain pass keeps deferred stores after draw"
            );
            enc.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            assert_eq!(
                after.rendering_interrupts - before.rendering_interrupts,
                0,
                "{name}: memoryless scratch plain pass interrupts"
            );
            assert_eq!(
                read(&color, 4),
                texels(|_, _| BLUE),
                "{name}: memoryless scratch plain pass pixels"
            );

            let cb = queue.command_buffer().expect("cb");
            let mut enc = cb.render_command_encoder(&scratch_pass).expect("enc");
            draw(enc.set_vertex_buffer(Some(&positions), 0, 0));
            draw(enc.set_vertex_buffer(Some(&colors), 0, 1));
            draw(enc.set_render_pipeline_state(&plain_s_state));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            let was_own = enc.is_own_inputs();
            draw(enc.memory_barrier());
            draw(enc.set_fragment_texture(Some(&color), 0));
            draw(enc.set_render_pipeline_state(&own_s_state));
            draw(enc.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            if uses_own {
                assert!(
                    enc.is_own_inputs(),
                    "{name}: memoryless scratch mixed pass uses own_inputs"
                );
                if !was_own {
                    assert!(
                        !enc.stores_deferred(),
                        "{name}: upgraded pass drops deferred stores"
                    );
                }
            }
            enc.end_encoding();
            run(name, &cb);
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [0.0, 1.0, 1.0, 1.0]),
                "{name}: memoryless scratch mixed pass pixels (BLUE + GREEN)"
            );
        });
    }
}
