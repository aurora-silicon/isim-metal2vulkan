//! `matmul2d` `run`s into a tensor destination on the CPU interpreter.
//!
//! The kernels below pass each tensor operand as the isim suite's `modern_tensor_ops_matmul_*`
//! kernels do: a slice of a `tensor<device T, dextents<int, 2>>` argument, an `alloca` of
//! `{ { { [2 x i32] } }, ptr addrspace(1) }` holding the slice's origin (innermost first) and the
//! argument, by the descriptor type `tensor_offset` (1). The descriptors' fields are the suite's
//! (`engine_device_tensor`). Every element of the tile within the destination slice's extents
//! must be the sum over `k` ascending of the inputs' products (zero past an input's extents),
//! started from the destination's element in `multiply_accumulate` mode, and every other word of
//! the destination must keep its sentinel. The values are small integers, exact in `half` and in
//! any order of the sum. Each module passes L3 and runs in both scheduling orders at its device's
//! subgroup width. A form not modeled is refused as `Unsupported{Tensors}` at the call, naming
//! it. `llvm-as` assembles the kernels; without it the tests skip visibly.

use crate::budget::SPIRV_WORDS;
use crate::error::{Error, Feature};
use crate::library::FunctionConstantValues;
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::testing::meter;
use crate::spirv::interp::{run, Config, Order, Resources, SubgroupSize};
use crate::spirv::ir::TypedModule;

use super::engine_device_tensor::{descriptor, half_bits, meta, tensor_node};
use super::engine_pointer_memory::{
    alloc_guest, assemble, checked, le_words, profiles, resources, words, Memory,
};

/// `run(desc, A, B, C)` over slices of the three tensor arguments: `@ORIGINS@` stores each
/// slice's origin, `@DESC@` is the descriptor, `@RUN@` the `run` form called, `@KIND@` A's
/// descriptor type, and `@SCOPE@` the scope's thread count.
const SLICED: &str = "%mm.desc = type { i32, i32, i32, i8, i8, i8, i32 }
%mm.slice = type { { { [2 x i32] } }, ptr addrspace(1) }
%mm.wide = type { [2 x i64], ptr addrspace(1) }

@mm.d = internal constant %mm.desc @DESC@

define void @mm(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c) {
entry:
  %sa = alloca @SA@, align 8
  %sb = alloca %mm.slice, align 8
  %sc = alloca %mm.slice, align 8
  @ORIGINS@
  %pa = getelementptr inbounds %mm.slice, ptr %sa, i64 0, i32 1
  store ptr addrspace(1) %a, ptr %pa, align 8
  %pb = getelementptr inbounds %mm.slice, ptr %sb, i64 0, i32 1
  store ptr addrspace(1) %b, ptr %pb, align 8
  %pc = getelementptr inbounds %mm.slice, ptr %sc, i64 0, i32 1
  store ptr addrspace(1) %c, ptr %pc, align 8
  call void @__tensorops_impl_matmul2d_op_@RUN@(ptr @mm.d, ptr %sa, i32 @KIND@, ptr %sb, i32 1, ptr %sc, i32 1, i32 @SCOPE@)
  ret void
}

declare void @__tensorops_impl_matmul2d_op_@RUN@(ptr, ptr, i32, ptr, i32, ptr, i32, i32) section \"air.externally_defined\"
";

/// Stores of origins `(o0, o1)` into slices `sa`, `sb` and `sc`.
fn origins(o: [(u32, u32); 3]) -> String {
    let mut s = String::new();
    for (name, (o0, o1)) in ["sa", "sb", "sc"].into_iter().zip(o) {
        s.push_str(&format!(
            "store i32 {o0}, ptr %{name}, align 8\n  \
             %{name}1 = getelementptr inbounds %mm.slice, ptr %{name}, i64 0, i32 0, i32 0, i32 0, i64 1\n  \
             store i32 {o1}, ptr %{name}1, align 4\n  "
        ));
    }
    s
}

/// A kernel of [`SLICED`].
fn sliced(desc: &str, run_form: &str, o: [(u32, u32); 3], scope: u32) -> String {
    SLICED
        .replace("@DESC@", desc)
        .replace("@RUN@", run_form)
        .replace("@ORIGINS@", &origins(o))
        .replace("@SA@", "%mm.slice")
        .replace("@KIND@", "1")
        .replace("@SCOPE@", &scope.to_string())
}

/// The module of kernel `body` over tensors of element types `types` (A, B, C).
fn module(body: &str, types: [&str; 3]) -> String {
    let args = [
        tensor_node(0, &format!("tensor<{}, dextents<int, 2>>", types[0]), "A"),
        tensor_node(1, &format!("tensor<{}, dextents<int, 2>>", types[1]), "B"),
        tensor_node(2, &format!("tensor<{}, dextents<int, 2>>", types[2]), "C"),
    ];
    format!("{body}\n{}", meta("mm", &args))
}

/// The suite's left values: `a(k, m) = (3k + 5m) mod 7 - 3`.
fn a_value(k: u32, m: u32) -> i32 {
    ((3 * k + 5 * m) % 7) as i32 - 3
}

/// The suite's right values: `b(n, k) = (2n + 3k + 1) mod 5 - 2`.
fn b_value(n: u32, k: u32) -> i32 {
    ((2 * n + 3 * k + 1) % 5) as i32 - 2
}

/// A destination's starting values: `c(n, m) = (n + 11 - (2m mod 11)) mod 11 - 5`.
fn c_value(n: u32, m: u32) -> i32 {
    ((n + 11 - (2 * m) % 11) % 11) as i32 - 5
}

/// The half bits of integer `v` (exact in half).
fn half_of(v: i32) -> u16 {
    if v == 0 {
        0
    } else {
        half_bits(v as f32)
    }
}

/// The bytes of a tensor of `dims` (innermost first) at element strides `(1, stride)`, its
/// elements `value(x0, x1)` and its padding `pad`, each element `bytes(v)`.
fn fill<const N: usize>(
    dims: [u32; 2],
    stride: u32,
    value: impl Fn(u32, u32) -> i32,
    pad: i32,
    bytes: impl Fn(i32) -> [u8; N],
) -> Vec<u8> {
    let mut out = Vec::new();
    for x1 in 0..dims[1] {
        for x0 in 0..stride {
            let v = if x0 < dims[0] { value(x0, x1) } else { pad };
            out.extend_from_slice(&bytes(v));
        }
    }
    out
}

/// Run `m` with `res` at the subgroup width of profile `what` (lavapipe's 8, where the module
/// emulates its simdgroups, else 32), in both scheduling orders, which must agree: the buffers.
fn run_both(m: &TypedModule, res: &Resources, what: &str) -> Vec<Vec<u8>> {
    let width = if what == "lavapipe" {
        SubgroupSize::W8
    } else {
        SubgroupSize::W32
    };
    let mut outs: Vec<Vec<Vec<u8>>> = [Order::Forward, Order::Reverse]
        .into_iter()
        .map(|order| {
            let cfg = Config {
                subgroup: width,
                order,
                ..Config::default()
            };
            run(m, &cfg, res.clone())
                .unwrap_or_else(|e| panic!("{what} {order:?}: {e}"))
                .buffers
        })
        .collect();
    assert!(outs[0] == outs[1], "{what}: the orders disagree");
    outs.swap_remove(0)
}

/// `half` A 5x14 at element strides (1, 7) sliced at (0, 2), times `half` B 10x5 at strides
/// (1, 12) sliced at (3, 0), into `float` C 9x15 at strides (1, 9) sliced at (1, 2), all -1
/// before the dispatch with 8 words after it: `matmul2d<(16, 8, dynamic k)>` on a 32-thread scope
/// (four elements of the tile each). `k` is A's slice's extent 5; rows of the tile past A's
/// extent and columns past B's sum to zero but are written; C's rows and columns outside its
/// slice keep -1, as does its tail. The padding of A and B (100) is never read.
#[test]
fn a_run_into_a_device_tensor_slice_sums_within_its_extents() {
    let kernel = sliced(
        "{ i32 16, i32 8, i32 -1, i8 0, i8 0, i8 0, i32 0 }",
        "run_dv_f16_dv_f16_dv_f32",
        [(0, 2), (3, 0), (1, 2)],
        32,
    );
    let text = module(&kernel, ["half", "half", "float"]);
    let Some(bc) = assemble("mm_slice", &text) else {
        return;
    };
    let a = fill([5, 14], 7, a_value, 100, |v| half_of(v).to_le_bytes());
    let b = fill([10, 5], 12, b_value, 100, |v| half_of(v).to_le_bytes());
    let c = le_words(&[(-1.0f32).to_bits(); 9 * 15 + 8]);
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "mm", &p, &LowerInputs::new(), &what);
        let mem = Memory {
            slots: vec![
                descriptor(alloc_guest(0), &[5, 14], &[1, 7], 2),
                descriptor(alloc_guest(1), &[10, 5], &[1, 12], 2),
                descriptor(alloc_guest(2), &[9, 15], &[1, 9], 4),
            ],
            allocs: vec![a.clone(), b.clone(), c.clone()],
        };
        let (res, at) = resources(&plan, &mem, 32);
        let out = run_both(&m, &res, &what);
        let got = words(&out[at.alloc(2)]);
        for row in 0..15u32 {
            for col in 0..9u32 {
                let inside = (1..=8).contains(&col) && (2..15).contains(&row);
                let want = if inside {
                    (0..5)
                        .map(|k| {
                            let av = if row < 14 { a_value(k, row) } else { 0 };
                            let bv = if col + 2 < 10 { b_value(col + 2, k) } else { 0 };
                            av * bv
                        })
                        .sum::<i32>() as f32
                } else {
                    -1.0
                };
                let w = got[(col + 9 * row) as usize];
                assert_eq!(f32::from_bits(w), want, "{what}: C[{col}, {row}]");
            }
        }
        assert_eq!(&got[135..], &[(-1.0f32).to_bits(); 8], "{what}: C's tail");
        assert_eq!(out[at.alloc(0)], a, "{what}: A is unchanged");
        assert_eq!(out[at.alloc(1)], b, "{what}: B is unchanged");
    }
}

/// `half` A 6x8 times `half` B stored transposed (B[k, n], 6x7 at strides (1, 6)) into `half` C
/// 8x7 at strides (1, 8) with an eighth row past its extents: `matmul2d<(8, 8, 6),
/// transpose_right, multiply_accumulate>` on a 64-thread scope (two simdgroups, one element of the
/// tile each). Each element within C's extents is its starting value plus the sum, rounded to
/// `half` once (exact here); column 7 of B is past its extents and adds nothing; C's eighth row
/// keeps its values.
#[test]
fn a_transposed_half_run_accumulates_into_a_half_tensor() {
    let kernel = sliced(
        "{ i32 8, i32 8, i32 6, i8 0, i8 1, i8 0, i32 1 }",
        "run_dv_f16_dv_f16_dv_f16",
        [(0, 0), (0, 0), (0, 0)],
        64,
    );
    let text = module(&kernel, ["half", "half", "half"]);
    let Some(bc) = assemble("mm_accumulate", &text) else {
        return;
    };
    let half = |v: i32| half_of(v).to_le_bytes();
    let a = fill([6, 8], 6, a_value, 100, half);
    let b = fill([6, 7], 6, |k, n| b_value(n, k), 100, half);
    let c = fill([8, 8], 8, c_value, 100, half);
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "mm", &p, &LowerInputs::new(), &what);
        let mem = Memory {
            slots: vec![
                descriptor(alloc_guest(0), &[6, 8], &[1, 6], 2),
                descriptor(alloc_guest(1), &[6, 7], &[1, 6], 2),
                descriptor(alloc_guest(2), &[8, 7], &[1, 8], 2),
            ],
            allocs: vec![a.clone(), b.clone(), c.clone()],
        };
        let (res, at) = resources(&plan, &mem, 64);
        let out = run_both(&m, &res, &what);
        let got: Vec<u16> = out[at.alloc(2)]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|h| u16::from_le_bytes(*h))
            .collect();
        for row in 0..8u32 {
            for col in 0..8u32 {
                let want = if row < 7 {
                    c_value(col, row)
                        + (0..6)
                            .map(|k| {
                                let bv = if col < 7 { b_value(col, k) } else { 0 };
                                a_value(k, row) * bv
                            })
                            .sum::<i32>()
                } else {
                    c_value(col, row)
                };
                let w = got[(col + 8 * row) as usize];
                assert_eq!(w, half_of(want), "{what}: C[{col}, {row}] = {want}");
            }
        }
    }
}

/// A `run` into a tensor of a form no measured kernel takes is refused as `Unsupported{Tensors}`
/// at the call, naming it: an operand of descriptor type `tensor_handle` (0), a slice object of
/// another layout (`long` origins), a transposed left input, relaxed precision, integer elements,
/// the `_v2` spelling, and a cooperative left input.
#[test]
fn unmodeled_runs_into_a_tensor_are_refused_naming_them() {
    let base = |desc: &str, run_form: &str| sliced(desc, run_form, [(0, 0); 3], 32);
    let plain = "{ i32 16, i32 8, i32 -1, i8 0, i8 0, i8 0, i32 0 }";
    let run_form = "run_dv_f16_dv_f16_dv_f32";
    let v2 = base(plain, run_form)
        .replace(
            &format!(
                "{run_form}(ptr @mm.d, ptr %sa, i32 1, ptr %sb, i32 1, ptr %sc, i32 1, i32 32)"
            ),
            &format!(
                "{run_form}_v2(ptr @mm.d, ptr %sa, i32 1, i32 0, i32 0, i32 0, i32 -1, i32 -1, \
                 ptr %sb, i32 1, i32 0, i32 0, i32 0, i32 -1, i32 -1, ptr %sc, i32 1, i32 -1, \
                 i32 -1, i32 32)"
            ),
        )
        .replace(
            &format!("{run_form}(ptr, ptr, i32, ptr, i32, ptr, i32, i32)"),
            &format!(
                "{run_form}_v2(ptr, ptr, i32, i32, i32, i32, i32, i32, ptr, i32, i32, i32, i32, \
                 i32, i32, ptr, i32, i32, i32, i32)"
            ),
        );
    let cooperative_left = base(plain, "run_cooperative_f16_dv_f16_dv_f32")
        .replace(
            "(ptr @mm.d, ptr %sa, i32 1, ptr %sb",
            "(ptr @mm.d, ptr %storage, ptr %sb",
        )
        .replace(
            "(ptr, ptr, i32, ptr, i32, ptr, i32, i32)",
            "(ptr, ptr, ptr, i32, ptr, i32, i32)",
        )
        .replace(
            "entry:\n",
            "entry:\n  %storage = alloca [64 x i8], align 8\n",
        );
    assert_eq!(v2.matches("_v2(").count(), 2, "the _v2 spelling");
    assert_eq!(
        cooperative_left.matches("%storage").count(),
        2,
        "the cooperative left input"
    );
    let cases = [
        (
            base(plain, run_form).replace("ptr %sa, i32 1", "ptr %sa, i32 0"),
            "other than tensor_inline or a device tensor's slice",
        ),
        (
            SLICED
                .replace("@DESC@", plain)
                .replace("@RUN@", run_form)
                .replace("@ORIGINS@", &origins([(0, 0); 3]))
                .replace("@SA@", "%mm.wide")
                .replace("@KIND@", "1")
                .replace("@SCOPE@", "32"),
            "other than tensor_inline or a device tensor's slice",
        ),
        (
            base(
                "{ i32 16, i32 8, i32 -1, i8 1, i8 0, i8 0, i32 0 }",
                run_form,
            ),
            "into a tensor",
        ),
        (
            base(
                "{ i32 16, i32 8, i32 -1, i8 0, i8 0, i8 1, i32 0 }",
                run_form,
            ),
            "into a tensor",
        ),
        (base(plain, "run_dv_i32_dv_i32_dv_i32"), "into Int32 tensor"),
        (v2, "a _v2 matmul2d run into a tensor"),
        (cooperative_left, "into a tensor from a cooperative input"),
    ];
    let profiles = profiles();
    let p = &profiles[0].1;
    for (kernel, why) in cases {
        let text = module(&kernel, ["half", "half", "float"]);
        let Some(bc) = assemble("mm_refused", &text) else {
            return;
        };
        let e = compile_bitcode(
            &bc,
            EntryRef::Name("mm"),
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
