//! A `ulong` texture's `atomic_min` and `atomic_max`, under a device cfg, on every device of the
//! cfg's kind. The texture is `RG32Uint`, 4 by 4, made with `ShaderRead`, `ShaderWrite` and
//! `ShaderAtomic`: a texel is one 64-bit value, its low word in R and its high word in G.
//!
//! The kernel's thread `g` of 64 takes texel `g % 16`, and its 64-bit value `g * 0x9e3779b97f4a7c15`
//! (wrapping): the maximum of the two at the texels of the top two rows, the minimum at the rest.
//! Four threads meet at each texel, so every texel ends at the maximum or the minimum of its start
//! value and four values. Every texel's end differs from its start in both words, and at some
//! texels from what 32-bit atomics on each word alone would leave.
//!
//! - Where the device enables 64-bit image atomics (`Core::image_int64_atomics`), the texture
//!   takes an `R64_UINT` view, the kernel's state is made, and every texel ends where 64-bit
//!   atomics end it, read back through the texture's `RG32Uint` copy.
//! - Elsewhere the state is refused, `Unsupported{ImageAtomics}`.
//!
//! `llvm-as` assembles the kernel; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::tests::texture_buffers::on_device::library;
    use crate::{
        ComputePipelineDescriptor, DispatchType, Error, FunctionDescriptor, HostBytes, IndexClass,
        PixelFormat, Region, StageSource, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::error::Feature;
    use metal2vulkan_devtools::llvm_assemble_text;

    /// Threads per dispatch.
    const THREADS: u32 = 64;
    /// Texels of the texture: 4 by 4.
    const SIDE: u32 = 4;
    const TEXELS: u32 = SIDE * SIDE;
    /// A row's bytes: a texel is 8.
    const ROW: u64 = SIDE as u64 * 8;
    /// The multiplier of a thread's value.
    const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
    /// The texels the kernel takes the maximum at (the top two rows); the rest take the minimum.
    const MAXED: u32 = 8;
    /// The texture's index.
    const FIRST: u32 = 4096;

    /// `ulong_minmax(t, g)`: thread `g` takes texel `g % 16` of `t`, a
    /// `texture2d<ulong, read_write>`, and `g * 0x9e3779b97f4a7c15`, by `atomic_max` at the
    /// texels below [`MAXED`] and `atomic_min` at the rest.
    const KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @ulong_minmax(ptr addrspace(1) %t, i32 noundef %g) {
entry:
  %i = and i32 %g, 15
  %x = and i32 %i, 3
  %y = lshr i32 %i, 2
  %c0 = insertelement <2 x i32> undef, i32 %x, i64 0
  %c = insertelement <2 x i32> %c0, i32 %y, i64 1
  %g64 = zext i32 %g to i64
  %w = mul i64 %g64, -7046029254386353131
  %v = insertelement <4 x i64> <i64 poison, i64 0, i64 0, i64 0>, i64 %w, i64 0
  %top = icmp ult i32 %i, 8
  br i1 %top, label %max, label %min

max:
  call void @air.atomic_max_explicit_texture_2d.u.v4i64(ptr addrspace(1) %t, <2 x i32> %c, <2 x i32> zeroinitializer, <4 x i64> %v, i32 0, i32 3)
  br label %done

min:
  call void @air.atomic_min_explicit_texture_2d.u.v4i64(ptr addrspace(1) %t, <2 x i32> %c, <2 x i32> zeroinitializer, <4 x i64> %v, i32 0, i32 3)
  br label %done

done:
  ret void
}

declare void @air.atomic_max_explicit_texture_2d.u.v4i64(ptr addrspace(1), <2 x i32>, <2 x i32>, <4 x i64>, i32, i32)
declare void @air.atomic_min_explicit_texture_2d.u.v4i64(ptr addrspace(1), <2 x i32>, <2 x i32>, <4 x i64>, i32, i32)

!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @ulong_minmax, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<ulong, read_write>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// The start value of texel `i`: `i` in both words, low where the kernel takes the maximum and
    /// its complement, high, where it takes the minimum, so every thread's value can move it.
    fn start(i: u32) -> u64 {
        let both = u64::from(i) << 32 | u64::from(i);
        match i < MAXED {
            true => both,
            false => !both,
        }
    }

    /// Thread `g`'s value.
    fn value(g: u32) -> u64 {
        u64::from(g).wrapping_mul(GOLDEN)
    }

    /// The value texel `i` ends at: its start's and its four threads' maximum below [`MAXED`],
    /// their minimum from it.
    fn end(i: u32) -> u64 {
        let values = (0..THREADS).filter(|g| g % TEXELS == i).map(value);
        match i < MAXED {
            true => values.fold(start(i), u64::max),
            false => values.fold(start(i), u64::min),
        }
    }

    /// The texels' values as one byte string, row by row: each texel's low word, then its high
    /// word, as the texture's `RG32Uint` texels hold them.
    fn bytes(values: impl Iterator<Item = u64>) -> Vec<u8> {
        values.flat_map(u64::to_le_bytes).collect()
    }

    #[test]
    fn every_device_takes_a_ulong_texture_s_min_and_max_where_it_enables_64_bit_image_atomics() {
        // The checks below rest on the kernel's values: every texel moves, through both words, and
        // a 32-bit atomic on each word alone would end some texel elsewhere.
        let mut wordwise = 0;
        for i in 0..TEXELS {
            let (was, now) = (start(i), end(i));
            assert!(
                was as u32 != now as u32 && (was >> 32) != (now >> 32),
                "texel {i}: {was:#x} -> {now:#x}"
            );
            let words = |shift: u32| {
                let values = (0..THREADS).filter(|g| g % TEXELS == i);
                let values = values.map(|g| (value(g) >> shift) as u32);
                match i < MAXED {
                    true => values.fold((was >> shift) as u32, u32::max),
                    false => values.fold((was >> shift) as u32, u32::min),
                }
            };
            if (u64::from(words(32)) << 32 | u64::from(words(0))) != now {
                wordwise += 1;
            }
        }
        assert!(wordwise > 0, "no texel tells 64-bit atomics from word ones");
        let Some(library) = library("ulong texture atomics", llvm_assemble_text(KERNEL)) else {
            return;
        };
        each_device(Label::UlongTextureAtomics, |name, _, device| {
            let enabled = device.core().image_int64_atomics;
            let function = library.function("ulong_minmax").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let made = device
                .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()]));
            let state = match made {
                Ok(state) if enabled => state,
                Ok(_) => panic!("{name}: made without 64-bit image atomics"),
                Err(Error::Translation {
                    error: metal2vulkan::error::Error::Unsupported(u),
                    ..
                }) if !enabled => {
                    assert_eq!(u.feature, Feature::ImageAtomics, "{name}: {u:?}");
                    println!("ulong texture atomics: {name}: no 64-bit image atomics; refused");
                    return;
                }
                Err(error) => panic!("{name}: {error}"),
            };
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RG32Uint, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE
                | TextureUsage::SHADER_ATOMIC;
            let texture = (device.new_texture(&d, Some(FIRST)))
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let starts = bytes((0..TEXELS).map(start));
            let image = ROW * u64::from(SIDE);
            (texture.replace_region(whole, 0, 0, HostBytes::from(&starts[..]), ROW, image))
                .unwrap_or_else(|error| panic!("{name}: the upload: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder
                .set_compute_pipeline_state(&state)
                .expect("the state");
            encoder.set_texture(Some(&texture), 0).expect("a texture");
            (encoder.dispatch_threadgroups([1, 1, 1], [THREADS, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished("ulong texture atomics", &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let mut read = vec![0u8; starts.len()];
            (texture.get_bytes(&mut read, ROW, image, whole, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: the readback: {error}"));
            let wrong: Vec<String> = (0..TEXELS)
                .filter_map(|i| {
                    let at = 8 * i as usize;
                    let got = u64::from_le_bytes(read[at..at + 8].try_into().expect("a texel"));
                    (got != end(i)).then(|| format!("{i}: {got:#x}, not {:#x}", end(i)))
                })
                .collect();
            assert!(wrong.is_empty(), "{name}: wrong texels: {wrong:?}");
            println!(
                "ulong texture atomics: {name}: {TEXELS} texels right through the R64_UINT view"
            );
        });
    }
}
