//! Device tensors (`tensor<device T, …>`, `air.tensor`) end to end on the CPU interpreter.
//!
//! A tensor argument is bound at its buffer slot to its tensor's descriptor, whose fields
//! `canon::matmul2d::global` reads: the data address at byte 0, extents at 16 + 4d (d < 4) and
//! 64 + 4(d - 4), byte strides of dimensions 1 and up at 32 + 4(d - 1) (d <= 3) and
//! 112 + 4(d - 4), as the isim Metal suite's tensor cases build them. The kernels below reach
//! elements through `air.get_data_pointer_global_tensor`, read and write them, and query extents
//! and strides, over such descriptors whose data lies in allocations of its own, at the guest
//! addresses the descriptors hold. Each module passes L3 and runs in both scheduling orders, and
//! every word read back must be the reference's. A form the lowering does not read is refused as
//! `Unsupported{Tensors}`, naming it. `llvm-as` assembles the kernels; without it the tests skip
//! visibly.

use crate::budget::SPIRV_WORDS;
use crate::error::{Error, Feature};
use crate::library::FunctionConstantValues;
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::testing::meter;

use super::engine_pointer_memory::{
    alloc_guest, assemble, checked, le_words, profiles, resources, run_orders, words, Memory,
};

/// The descriptor's bytes for data at guest address `data`, of `dims` extents (innermost first)
/// and `strides` element strides of `size`-byte elements: the suite's layout.
pub(super) fn descriptor(data: u64, dims: &[u32], strides: &[u32], size: u32) -> Vec<u8> {
    let mut out = vec![0u8; 256];
    out[..8].copy_from_slice(&data.to_le_bytes());
    for (d, &e) in dims.iter().enumerate() {
        let at = if d < 4 { 16 + 4 * d } else { 64 + 4 * (d - 4) };
        out[at..at + 4].copy_from_slice(&e.to_le_bytes());
    }
    for (d, &s) in strides.iter().enumerate().skip(1) {
        let at = if d <= 3 {
            32 + 4 * (d - 1)
        } else {
            112 + 4 * (d - 4)
        };
        out[at..at + 4].copy_from_slice(&(s * size).to_le_bytes());
    }
    out[54] = dims.len() as u8;
    out
}

/// Kernel metadata: the parameter nodes `args` (written from `!10` on) of entry `name`.
pub(super) fn meta(name: &str, args: &[String]) -> String {
    let refs: Vec<String> = (0..args.len()).map(|i| format!("!{}", 10 + i)).collect();
    let mut s = format!(
        "!air.kernel = !{{!0}}\n!air.version = !{{!90}}\n!air.language_version = !{{!91}}\n\
         !0 = !{{ptr @{name}, !1, !2}}\n!1 = !{{}}\n!2 = !{{{}}}\n",
        refs.join(", ")
    );
    for (i, a) in args.iter().enumerate() {
        s.push_str(&format!("!{} = !{{i32 {i}, {a}}}\n", 10 + i));
    }
    s.push_str("!90 = !{i32 2, i32 8, i32 0}\n!91 = !{!\"Metal\", i32 4, i32 0, i32 0}\n");
    s
}

/// A device tensor's node at buffer `slot`, as Apple's toolchain writes it.
pub(super) fn tensor_node(slot: u32, ty: &str, name: &str) -> String {
    format!(
        "!\"air.tensor\", !\"air.location_index\", i32 {slot}, i32 1, !\"air.read_write\", \
         !\"air.address_space\", i32 1, !\"air.arg_type_name\", !\"{ty}\", !\"air.arg_name\", !\"{name}\""
    )
}

/// An `int` buffer's node at buffer `slot`.
fn buffer_node(slot: u32, name: &str) -> String {
    format!(
        "!\"air.buffer\", !\"air.location_index\", i32 {slot}, i32 1, !\"air.read_write\", \
         !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", \
         i32 4, !\"air.arg_type_name\", !\"int\", !\"air.arg_name\", !\"{name}\""
    )
}

const THREAD: &str = "!\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"";

const DECLS: &str = "declare ptr addrspace(1) @air.get_data_pointer_global_tensor.s.i32.global(ptr addrspace(1), i16, ptr)
declare ptr addrspace(1) @air.get_data_pointer_global_tensor.s.i64.global(ptr addrspace(1), i16, ptr)
declare i16 @air.get_extent_global_tensor.i16(ptr addrspace(1), i16, i16)
declare i32 @air.get_extent_global_tensor.i32(ptr addrspace(1), i16, i16)
declare i64 @air.get_extent_global_tensor.i64(ptr addrspace(1), i16, i16)
declare i32 @air.get_stride_global_tensor.i32(ptr addrspace(1), i16, i16)
declare i64 @air.get_stride_global_tensor.i64(ptr addrspace(1), i16, i16)
attributes #0 = { \"air.tensor.element_type\"=\"0\" }
attributes #1 = { \"air.tensor.element_type\"=\"1\" }
";

/// `b[x, y] = 2 a[x, y]` over two `float` tensors of rank 2 (`int` indices) for thread
/// `t = x + 3y`, and thread 0 stores `a`'s extents and strides (`int`) to `q`.
const COPY: &str = "define void @tensor_copy(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) noundef \"air-buffer-no-alias\" %q, i32 %t) {
entry:
  %idx = alloca [2 x i32], align 4
  %x = urem i32 %t, 3
  %y = udiv i32 %t, 3
  store i32 %x, ptr %idx, align 4
  %i1 = getelementptr inbounds [2 x i32], ptr %idx, i64 0, i64 1
  store i32 %y, ptr %i1, align 4
  %pa = call ptr addrspace(1) @air.get_data_pointer_global_tensor.s.i32.global(ptr addrspace(1) %a, i16 2, ptr %idx) #0
  %v = load float, ptr addrspace(1) %pa, align 4
  %w = fmul float %v, 2.000000e+00
  %pb = call ptr addrspace(1) @air.get_data_pointer_global_tensor.s.i32.global(ptr addrspace(1) %b, i16 2, ptr %idx) #0
  store float %w, ptr addrspace(1) %pb, align 4
  %first = icmp eq i32 %t, 0
  br i1 %first, label %query, label %done
query:
  %e0 = call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) %a, i16 2, i16 0)
  store i32 %e0, ptr addrspace(1) %q, align 4
  %e1 = call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) %a, i16 2, i16 1)
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 1
  store i32 %e1, ptr addrspace(1) %q1, align 4
  %s0 = call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) %a, i16 2, i16 0)
  %q2 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 2
  store i32 %s0, ptr addrspace(1) %q2, align 4
  %s1 = call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) %a, i16 2, i16 1)
  %q3 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 3
  store i32 %s1, ptr addrspace(1) %q3, align 4
  br label %done
done:
  ret void
}
";

/// A `float` tensor read and a packed one written, rank 2: `a` is 3x4 at element strides (1, 6),
/// its padding words -7; `b` is 3x4 packed with 4 words after it, all -1 before the dispatch.
/// Every element of `b` is twice `a`'s, its tail stays -1, and `a`'s extents and strides are
/// (3, 4) and (1, 6).
#[test]
fn a_tensor_copy_reads_and_writes_every_element_and_its_shape() {
    let args = [
        tensor_node(0, "tensor<float, dextents<int, 2>>", "a"),
        tensor_node(1, "tensor<float, dextents<int, 2>>", "b"),
        buffer_node(2, "q"),
        THREAD.to_owned(),
    ];
    let text = format!("{COPY}\n{DECLS}\n{}", meta("tensor_copy", &args));
    let Some(bc) = assemble("tensor_copy", &text) else {
        return;
    };
    let value = |x: u32, y: u32| x as f32 + 0.5 + 10.0 * y as f32;
    let mut a = vec![(-7.0f32).to_bits(); 24];
    for y in 0..4 {
        for x in 0..3 {
            a[(x + 6 * y) as usize] = value(x, y).to_bits();
        }
    }
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "tensor_copy", &p, &LowerInputs::new(), &what);
        let mem = Memory {
            slots: vec![
                descriptor(alloc_guest(0), &[3, 4], &[1, 6], 4),
                descriptor(alloc_guest(1), &[3, 4], &[1, 3], 4),
                vec![0; 16],
            ],
            allocs: vec![le_words(&a), le_words(&[(-1.0f32).to_bits(); 16])],
        };
        let (res, at) = resources(&plan, &mem, 12);
        for out in run_orders(&m, &res, &what) {
            let b = words(&out[at.alloc(1)]);
            for y in 0..4 {
                for x in 0..3 {
                    let got = f32::from_bits(b[(x + 3 * y) as usize]);
                    assert_eq!(got, 2.0 * value(x, y), "{what}: b[{x}, {y}]");
                }
            }
            assert_eq!(&b[12..], &[(-1.0f32).to_bits(); 4], "{what}: b's tail");
            assert_eq!(words(&out[at.alloc(0)]), a, "{what}: a is unchanged");
            assert_eq!(words(&out[at.slot(2)]), [3, 4, 1, 6], "{what}: a's shape");
        }
    }
}

/// `o[t] = h[t % 2, 0, t / 2 % 3, 0, t / 6]` over a `half` tensor of rank 5 (`long` indices),
/// and thread 0 stores extents 2 and 4 and strides 3 and 4 (as `long`, truncated) and extent 0
/// (as `short`, extended) to `q`.
const RANK5: &str = "define void @tensor_rank5(ptr addrspace(1) %h, ptr addrspace(1) noundef \"air-buffer-no-alias\" %o, ptr addrspace(1) noundef \"air-buffer-no-alias\" %q, i32 %t) {
entry:
  %idx = alloca [5 x i64], align 8
  %x0 = urem i32 %t, 2
  %t2 = udiv i32 %t, 2
  %x2 = urem i32 %t2, 3
  %x4 = udiv i32 %t, 6
  %w0 = zext i32 %x0 to i64
  %w2 = zext i32 %x2 to i64
  %w4 = zext i32 %x4 to i64
  store i64 %w0, ptr %idx, align 8
  %i1 = getelementptr inbounds [5 x i64], ptr %idx, i64 0, i64 1
  store i64 0, ptr %i1, align 8
  %i2 = getelementptr inbounds [5 x i64], ptr %idx, i64 0, i64 2
  store i64 %w2, ptr %i2, align 8
  %i3 = getelementptr inbounds [5 x i64], ptr %idx, i64 0, i64 3
  store i64 0, ptr %i3, align 8
  %i4 = getelementptr inbounds [5 x i64], ptr %idx, i64 0, i64 4
  store i64 %w4, ptr %i4, align 8
  %p = call ptr addrspace(1) @air.get_data_pointer_global_tensor.s.i64.global(ptr addrspace(1) %h, i16 5, ptr %idx) #1
  %v = load half, ptr addrspace(1) %p, align 2
  %f = fpext half %v to float
  %po = getelementptr inbounds float, ptr addrspace(1) %o, i32 %t
  store float %f, ptr addrspace(1) %po, align 4
  %first = icmp eq i32 %t, 0
  br i1 %first, label %query, label %done
query:
  %e2 = call i64 @air.get_extent_global_tensor.i64(ptr addrspace(1) %h, i16 5, i16 2)
  %e2w = trunc i64 %e2 to i32
  store i32 %e2w, ptr addrspace(1) %q, align 4
  %e4 = call i64 @air.get_extent_global_tensor.i64(ptr addrspace(1) %h, i16 5, i16 4)
  %e4w = trunc i64 %e4 to i32
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 1
  store i32 %e4w, ptr addrspace(1) %q1, align 4
  %s3 = call i64 @air.get_stride_global_tensor.i64(ptr addrspace(1) %h, i16 5, i16 3)
  %s3w = trunc i64 %s3 to i32
  %q2 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 2
  store i32 %s3w, ptr addrspace(1) %q2, align 4
  %s4 = call i64 @air.get_stride_global_tensor.i64(ptr addrspace(1) %h, i16 5, i16 4)
  %s4w = trunc i64 %s4 to i32
  %q3 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 3
  store i32 %s4w, ptr addrspace(1) %q3, align 4
  %e0 = call i16 @air.get_extent_global_tensor.i16(ptr addrspace(1) %h, i16 5, i16 0)
  %e0w = sext i16 %e0 to i32
  %q4 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 4
  store i32 %e0w, ptr addrspace(1) %q4, align 4
  br label %done
done:
  ret void
}
";

/// A `half` tensor of rank 5, 2x1x3x1x2 at element strides (1, 2, 3, 11, 13), read with `long`
/// indices: each element read is the half at its offset (dimension 4's stride and extent come
/// from the descriptor's second block of fields), and extents (3, 2) of dimensions 2 and 4,
/// strides (11, 13) of dimensions 3 and 4, and extent 2 of dimension 0 as a `short`.
#[test]
fn a_rank_5_half_tensor_reads_its_second_block_of_fields() {
    let args = [
        tensor_node(0, "tensor<half, dextents<long, 5>>", "h"),
        buffer_node(1, "o"),
        buffer_node(2, "q"),
        THREAD.to_owned(),
    ];
    let text = format!("{RANK5}\n{DECLS}\n{}", meta("tensor_rank5", &args));
    let Some(bc) = assemble("tensor_rank5", &text) else {
        return;
    };
    // The half at offset k is 1 + k / 4 (exact); 22 halves, the last one padding.
    let halves: Vec<u16> = (0..22).map(|k| half_bits(1.0 + k as f32 / 4.0)).collect();
    let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "tensor_rank5", &p, &LowerInputs::new(), &what);
        let mem = Memory {
            slots: vec![
                descriptor(alloc_guest(0), &[2, 1, 3, 1, 2], &[1, 2, 3, 11, 13], 2),
                vec![0; 4 * 12],
                vec![0; 4 * 5],
            ],
            allocs: vec![bytes.clone()],
        };
        let (res, at) = resources(&plan, &mem, 12);
        for out in run_orders(&m, &res, &what) {
            let o = words(&out[at.slot(1)]);
            for t in 0..12u32 {
                let k = t % 2 + 3 * (t / 2 % 3) + 13 * (t / 6);
                let want = 1.0 + k as f32 / 4.0;
                assert_eq!(f32::from_bits(o[t as usize]), want, "{what}: element {t}");
            }
            assert_eq!(words(&out[at.slot(2)]), [3, 2, 11, 13, 2], "{what}: shape");
        }
    }
}

/// The IEEE half bits of `v`, a value exact in half with a normal exponent.
pub(super) fn half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (b >> 13) & 0x3ff;
    assert!((1..31).contains(&exp) && b & 0x1fff == 0, "{v}");
    ((b >> 16) & 0x8000) as u16 | (exp as u16) << 10 | mant as u16
}

/// A tensor operation of a form not read is refused as `Unsupported{Tensors}`, at the call,
/// naming it: an element type no measured kernel states, a stride of a tensor no element access
/// types, and a rank past 12.
#[test]
fn unread_tensor_forms_are_refused_naming_them() {
    let args = [
        tensor_node(0, "tensor<float, dextents<int, 2>>", "a"),
        tensor_node(1, "tensor<float, dextents<int, 2>>", "b"),
        buffer_node(2, "q"),
        THREAD.to_owned(),
    ];
    let cases = [
        // `uchar`'s value is not among the measured ones.
        (
            COPY.replace(") #0\n  %v", ") #2\n  %v"),
            "air.tensor.element_type 4",
        ),
        // `a`'s only element access states no element type, so its stride has no element size.
        (
            COPY.replace(") #0\n  %v", ")\n  %v"),
            "no element access states",
        ),
        (
            COPY.replace("%a, i16 2, ptr %idx", "%a, i16 13, ptr %idx"),
            "rank",
        ),
    ];
    let profiles = profiles();
    let p = &profiles[0].1;
    for (body, why) in cases {
        let text = format!(
            "{body}\n{DECLS}attributes #2 = {{ \"air.tensor.element_type\"=\"4\" }}\n{}",
            meta("tensor_copy", &args)
        );
        let Some(bc) = assemble("tensor_refused", &text) else {
            return;
        };
        let e = compile_bitcode(
            &bc,
            EntryRef::Name("tensor_copy"),
            &FunctionConstantValues::defaults(),
            p,
            &LowerInputs::new(),
            &mut meter(),
            SPIRV_WORDS,
        )
        .err()
        .unwrap_or_else(|| panic!("{why}: translated"));
        let Error::Unsupported(u) = &e else {
            panic!("{why}: {e}");
        };
        assert_eq!(u.feature, Feature::Tensors, "{why}: {e}");
        let named = u
            .symbol
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        assert!(named.contains(why), "{why}: {named}");
        assert!(u.location.is_some(), "{why}: {e}");
    }
}
