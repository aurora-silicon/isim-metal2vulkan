//! The bodies [`super::expand`] gives the calls it lowers, built as plain AIR.
//!
//! Each lowered call becomes a call to a function built here, whose parameters are the call's
//! arguments followed, when the body reads them ([`needs_lanes`]), by the lane's index in its
//! simdgroup and the simdgroup's index in the threadgroup. An argument the call site knows (a
//! constant, or an integer [`super::eval`] reads) is that constant in the body. The inliner then
//! takes the function like any other callee. What a body decides from the call's constant
//! arguments (the descriptor, the operand, the element types, the scope) is decided by
//! [`Helper::of_call`] and [`Run::of_call`], from the caller's values.

use crate::budget::Meter;
use crate::error::DiagName;
use crate::error::{Error, Feature, Unsupported};
use crate::intrinsics::{AirIntrinsic, Convert, Elem, Fp8, NumKind, NumTy, Tensor};
use crate::ir::{
    AddrSpace, ArgIdx, BinOp, CallConv, CastOp, Const, FnAttrs, FuncId, Function, IntPredicate,
    Linkage, ModuleParts, Param, ParamAttrs, Type, TypeId, UnnamedAddr, Value, Visibility,
};
use crate::tensor_ops::{
    DataType, Descriptor, DescriptorType, Inner, MatMul2dFn, Mode, OperandForm, OperandIndex,
    RunForm, TensorSpace, DYNAMIC_EXTENT, NO_SCALE, RESERVED_INDEX,
};

use super::super::out::Out;
use super::super::rewrite::invariant;
use super::layout::{lane_place, Arith, Holds, Layout};
use super::{global, tensor};

/// A refusal of a `matmul2d` or tensor form this lowering does not model.
pub(super) fn refuse(what: impl Into<String>) -> Error {
    let what: String = what.into();
    Unsupported::not_implemented(Feature::Tensors)
        .naming(DiagName::new(what))
        .into()
}

/// The argument positions of a cooperative-tensor helper (the header's 26.2 declarations): the
/// element index, the three element types (left, right, destination; `None` where the form
/// passes fewer), and the scope's thread count.
struct Positions {
    index: Option<usize>,
    types: [Option<usize>; 3],
    threads: Option<usize>,
}

/// The storage argument of every helper that takes one.
const STORAGE: usize = 8;

/// `get_coordinate`'s coordinates pointer and coordinate type.
const COORDINATES: usize = 10;
const COORDINATE_TYPE: usize = 11;

fn positions(f: MatMul2dFn) -> Option<Positions> {
    let p = |index, types, threads| Positions {
        index,
        types,
        threads,
    };
    Some(match f {
        MatMul2dFn::TensorDataSize => p(None, [Some(8), Some(9), Some(10)], Some(11)),
        MatMul2dFn::TensorNumElements => p(None, [Some(9), Some(10), None], Some(11)),
        MatMul2dFn::TensorGetElementPointer => p(Some(9), [Some(10), Some(11), Some(12)], None),
        MatMul2dFn::TensorGetCoordinate => p(Some(9), [Some(13), Some(14), Some(15)], Some(12)),
        MatMul2dFn::TensorInit => p(None, [Some(9), Some(10), Some(11)], Some(12)),
        MatMul2dFn::TensorIsValidElement => p(Some(9), [Some(10), Some(11), Some(12)], Some(13)),
        MatMul2dFn::TensorGetElementIndex | MatMul2dFn::Run(_) | MatMul2dFn::Unmodeled => {
            return None
        }
    })
}

/// The bytes of one element of `t`, for the element types modeled.
fn elem_bytes(t: DataType) -> Option<u64> {
    match t {
        DataType::Float32 | DataType::Int32 => Some(4),
        DataType::Float16 | DataType::BFloat16 => Some(2),
        DataType::Int8 | DataType::Fp8E4M3 | DataType::Fp8E5M2 => Some(1),
        _ => None,
    }
}

/// Whether a product of these element types (left, right, destination) is modeled, as measured:
/// float, half, or bfloat inputs into float, 8-bit float inputs (both e4m3 or both e5m2) into
/// float, and `int8_t` inputs into `int32_t`.
fn modeled_types(types: [DataType; 3]) -> bool {
    matches!(
        types,
        [DataType::Float32, DataType::Float32, DataType::Float32]
            | [DataType::Float16, DataType::Float16, DataType::Float32]
            | [DataType::BFloat16, DataType::BFloat16, DataType::Float32]
            | [DataType::Fp8E4M3, DataType::Fp8E4M3, DataType::Float32]
            | [DataType::Fp8E5M2, DataType::Fp8E5M2, DataType::Float32]
            | [DataType::Int8, DataType::Int8, DataType::Int32]
    )
}

/// Refuse a product of 8-bit floats (`left` the left input's element type) beyond what was
/// measured (`tns_mm_fp8`): the descriptor 32 x 32 x 32, the left input not transposed, without
/// relaxed precision, over one simdgroup (`simdgroups`, when the form names its scope), and no
/// cooperative input (`cooperative_input`: none was measured, and no `run` form takes one).
fn fp8_measured(
    left: DataType,
    desc: &Descriptor,
    simdgroups: Option<u32>,
    cooperative_input: bool,
) -> Result<(), Error> {
    if !matches!(left, DataType::Fp8E4M3 | DataType::Fp8E5M2) {
        return Ok(());
    }
    let measured = (desc.m, desc.n, desc.k) == (32, 32, Inner::Static(32))
        && !desc.transpose_left
        && !desc.relaxed_precision
        && simdgroups.is_none_or(|s| s == 1);
    if !measured {
        let over = simdgroups.map_or(String::new(), |s| format!(" over {s} simdgroups"));
        return Err(refuse(format!("matmul2d {desc} over {left:?}{over}")));
    }
    if cooperative_input {
        return Err(refuse(format!("a cooperative matmul2d input of {left:?}")));
    }
    Ok(())
}

/// The simdgroups of a scope of `threads` threads (`air.get_simdgroup_size` is 32).
fn scope(threads: u64) -> Result<u32, Error> {
    match threads {
        32 => Ok(1),
        64 => Ok(2),
        128 => Ok(4),
        _ => Err(refuse(format!("a matmul2d scope of {threads} threads"))),
    }
}

/// What a cooperative-tensor helper call names, read from the caller's constant arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Helper {
    f: MatMul2dFn,
    holds: Holds,
    desc: Descriptor,
    /// The operand's element type, when the form passes it.
    elem: Option<DataType>,
    /// The layout, when the form passes the scope.
    layout: Option<Layout>,
}

impl Helper {
    /// The helper `f` called with `args`, whose integer values `eval` reads.
    pub fn of_call(
        f: MatMul2dFn,
        args: &[Value],
        eval: &dyn Fn(Value) -> Option<u64>,
    ) -> Result<Helper, Error> {
        let pos = positions(f).ok_or_else(|| refuse(format!("matmul2d {f:?}")))?;
        if Some(args.len()) != f.arity() {
            return Err(refuse(format!("matmul2d {f:?} of another arity")));
        }
        let arg = |i: usize| args.get(i).copied().and_then(eval);
        let holds = match arg(0).and_then(OperandIndex::from_raw) {
            Some(OperandIndex::Destination) => Holds::Destination,
            Some(OperandIndex::Right) => Holds::Right,
            Some(OperandIndex::Left) => Holds::Left,
            None => return Err(refuse("a cooperative tensor of an unknown operand")),
        };
        let mut fields = [0u64; 7];
        for (i, slot) in fields.iter_mut().enumerate() {
            *slot = arg(1 + i).ok_or_else(|| refuse("a matmul2d descriptor not constant"))?;
        }
        let desc = Descriptor::from_fields(fields)
            .ok_or_else(|| refuse("a malformed matmul2d descriptor"))?;
        let ty = |slot: Option<usize>| -> Result<Option<DataType>, Error> {
            match slot {
                None => Ok(None),
                Some(i) => arg(i)
                    .and_then(DataType::from_raw)
                    .map(Some)
                    .ok_or_else(|| refuse("a matmul2d element type not constant")),
            }
        };
        let [left, right, dest] = [ty(pos.types[0])?, ty(pos.types[1])?, ty(pos.types[2])?];
        if let (Some(l), Some(r)) = (left, right) {
            // `num_elements` names no destination type: the inputs' own destination stands in.
            let d = dest.unwrap_or(if l.is_integer() {
                DataType::Int32
            } else {
                DataType::Float32
            });
            if !modeled_types([l, r, d]) {
                return Err(refuse(format!("matmul2d over {l:?} x {r:?} into {d:?}")));
            }
        }
        let elem = match holds {
            Holds::Left => left,
            Holds::Destination => dest,
            Holds::Right => right,
        };
        if f == MatMul2dFn::TensorGetCoordinate {
            let coord = arg(COORDINATE_TYPE).and_then(DataType::from_raw);
            if !matches!(coord, Some(DataType::Int32 | DataType::UInt32)) {
                return Err(refuse(
                    "a matmul2d coordinate of a type other than int or uint",
                ));
            }
        }
        let simdgroups = match pos.threads {
            None => None,
            Some(i) => {
                let threads = arg(i).ok_or_else(|| refuse("a matmul2d scope not constant"))?;
                Some(scope(threads)?)
            }
        };
        if let Some(l) = left {
            fp8_measured(l, &desc, simdgroups, holds != Holds::Destination)?;
        }
        let layout = match simdgroups {
            None => None,
            Some(simdgroups) => Some(Layout::of(holds, &desc, simdgroups).ok_or_else(|| {
                refuse(format!(
                    "matmul2d {desc} {holds:?} over {simdgroups} simdgroups"
                ))
            })?),
        };
        Ok(Helper {
            f,
            holds,
            desc,
            elem,
            layout,
        })
    }

    fn layout(&self) -> Result<Layout, Error> {
        self.layout
            .ok_or_else(|| invariant("a matmul2d helper without its scope"))
    }

    fn elem_bytes(&self) -> Result<u64, Error> {
        self.elem
            .and_then(elem_bytes)
            .ok_or_else(|| refuse("a cooperative tensor of an unmodeled element type"))
    }

    /// The constant a size helper answers, `None` for another helper.
    pub fn size(&self) -> Result<Option<u64>, Error> {
        Ok(match self.f {
            MatMul2dFn::TensorNumElements => Some(u64::from(self.layout()?.capacity())),
            MatMul2dFn::TensorDataSize => {
                Some(u64::from(self.layout()?.capacity()) * self.elem_bytes()?)
            }
            _ => None,
        })
    }
}

/// A `run` call: its form, the descriptor its cooperative operands name, and the destination's
/// layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Run {
    form: RunForm,
    desc: Descriptor,
    /// The scope's simdgroups.
    simdgroups: u32,
    /// A cooperative destination's layout; `None` for a tensor destination.
    dest: Option<Layout>,
    /// A cooperative left input's layout.
    left: Option<Layout>,
    /// A cooperative right input's layout.
    right: Option<Layout>,
    /// How each tensor operand's object is formed (left, right, destination): `tensor_inline` or
    /// a device tensor's slice; `None` for a cooperative operand.
    objects: [Option<DescriptorType>; 3],
}

/// Whether a product of these element types (left, right, destination) into a tensor
/// destination is modeled: the measured kernels' (the isim suite's `modern_tensor_ops_matmul_*`),
/// `half` into `float`, `float` into `float`, and `half` into `half`.
fn tensor_destination_types(types: [DataType; 3]) -> bool {
    matches!(
        types,
        [DataType::Float16, DataType::Float16, DataType::Float32]
            | [DataType::Float32, DataType::Float32, DataType::Float32]
            | [DataType::Float16, DataType::Float16, DataType::Float16]
    )
}

impl Run {
    /// The `run` form `form` called with `args`, whose descriptor argument points at `desc`
    /// (when it is a constant), whose destination's (and a cooperative input's) storage
    /// `storage` reads as the helper call that made it, and whose device tensor slices `slice`
    /// admits ([`global::is_slice`]). A refusal names the first of: the form, the descriptor, the
    /// shape, then the storage. A `_v2` run whose tensor operands have no scale factors and only
    /// dynamic extents passes them as the earlier form does, so it is that form's run.
    ///
    /// A tensor destination is modeled as the measured kernels (the isim suite's
    /// `modern_tensor_ops_matmul_*`) use it: the earlier form, tensor inputs, the element types of
    /// [`tensor_destination_types`], the left input not transposed, without relaxed precision,
    /// and a `k` constant or dynamic (the left input's extent).
    pub fn of_call(
        form: RunForm,
        args: &[Value],
        desc: Option<Descriptor>,
        eval: &dyn Fn(Value) -> Option<u64>,
        storage: &dyn Fn(Value) -> Option<Helper>,
        slice: &dyn Fn(Value) -> bool,
    ) -> Result<Run, Error> {
        if form.single_thread {
            return Err(refuse("a matmul2d run of the single-thread form"));
        }
        if args.len() != form.arity() {
            return Err(refuse("a matmul2d run of another arity"));
        }
        let into_tensor = !form.destination.is_cooperative();
        let types = [form.left.elem(), form.right.elem(), form.destination.elem()];
        let modeled = if into_tensor {
            tensor_destination_types(types)
        } else {
            modeled_types(types)
        };
        if !modeled {
            let into = if into_tensor { " tensor" } else { "" };
            return Err(refuse(format!(
                "matmul2d over {:?} x {:?} into {:?}{into}",
                types[0], types[1], types[2]
            )));
        }
        if into_tensor && form.v2 {
            return Err(refuse("a _v2 matmul2d run into a tensor"));
        }
        let [left, right, dest] = form.operand_args();
        let mut objects = [None; 3];
        for (object, (operand, at)) in objects.iter_mut().zip([
            (form.left, left),
            (form.right, right),
            (form.destination, dest),
        ]) {
            let OperandForm::Tensor { space, .. } = operand else {
                continue;
            };
            if space == TensorSpace::Thread {
                return Err(refuse("a matmul2d tensor in thread memory"));
            }
            let kind = args.get(at + 1).copied().and_then(eval);
            // `tensor_inline` in device or threadgroup memory, and a device tensor's slice in
            // device memory.
            *object = Some(match kind.and_then(DescriptorType::from_raw) {
                Some(DescriptorType::Inline) => DescriptorType::Inline,
                Some(DescriptorType::Offset)
                    if space == TensorSpace::Device && args.get(at).is_some_and(|&v| slice(v)) =>
                {
                    DescriptorType::Offset
                }
                _ => {
                    return Err(refuse(
                        "a matmul2d tensor other than tensor_inline or a device tensor's slice",
                    ))
                }
            });
            if let Some([scale, block0, block1, extent0, extent1]) = form.v2_tensor_args(at) {
                let word = |i: usize| args.get(i).copied().and_then(eval);
                if word(scale) != Some(NO_SCALE)
                    || word(block0) != Some(0)
                    || word(block1) != Some(0)
                {
                    return Err(refuse("a matmul2d tensor with scale factors"));
                }
                if word(extent0) != Some(DYNAMIC_EXTENT) || word(extent1) != Some(DYNAMIC_EXTENT) {
                    return Err(refuse("a matmul2d tensor of a static extent"));
                }
            }
        }
        let desc =
            desc.ok_or_else(|| refuse("a matmul2d run whose descriptor is not a constant"))?;
        if into_tensor {
            if desc.transpose_left || desc.relaxed_precision {
                return Err(refuse(format!("matmul2d {desc} into a tensor")));
            }
        } else if desc.k == Inner::Dynamic {
            return Err(refuse(format!("matmul2d {desc}")));
        }
        let threads = args
            .last()
            .copied()
            .and_then(eval)
            .ok_or_else(|| refuse("a matmul2d scope not constant"))?;
        let simdgroups = scope(threads)?;
        if into_tensor {
            // A cooperative input's elements are read by shuffles at a cooperative
            // destination's places, which a tensor destination does not have.
            if form.left.is_cooperative() || form.right.is_cooperative() {
                return Err(refuse(
                    "a matmul2d run into a tensor from a cooperative input",
                ));
            }
            desc.m
                .checked_mul(desc.n)
                .ok_or_else(|| refuse(format!("matmul2d {desc} into a tensor")))?;
            return Ok(Run {
                form,
                desc,
                simdgroups,
                dest: None,
                left: None,
                right: None,
                objects,
            });
        }
        fp8_measured(
            types[0],
            &desc,
            Some(simdgroups),
            form.left.is_cooperative() || form.right.is_cooperative(),
        )?;
        let unmeasured = || refuse(format!("matmul2d {desc} over {simdgroups} simdgroups"));
        let dest_layout =
            Layout::of(Holds::Destination, &desc, simdgroups).ok_or_else(unmeasured)?;
        let layout_of = |cooperative: bool, holds: Holds| -> Result<Option<Layout>, Error> {
            match cooperative {
                true => Ok(Some(
                    Layout::of(holds, &desc, simdgroups).ok_or_else(unmeasured)?,
                )),
                false => Ok(None),
            }
        };
        let left_layout = layout_of(form.left.is_cooperative(), Holds::Left)?;
        let right_layout = layout_of(form.right.is_cooperative(), Holds::Right)?;
        // The cooperative operands' storage is the header's `get_element_pointer` of the
        // reserved index, made for this descriptor.
        let made_for = |at: usize, holds: Holds| -> Result<(), Error> {
            let h = args
                .get(at)
                .copied()
                .and_then(storage)
                .ok_or_else(|| refuse("a matmul2d run whose storage is not a helper's"))?;
            if h.holds != holds || h.desc != desc {
                return Err(refuse(
                    "a matmul2d run whose storage is another operand's or descriptor's",
                ));
            }
            Ok(())
        };
        made_for(dest, Holds::Destination)?;
        if form.left.is_cooperative() {
            made_for(left, Holds::Left)?;
        }
        if form.right.is_cooperative() {
            made_for(right, Holds::Right)?;
        }
        Ok(Run {
            form,
            desc,
            simdgroups,
            dest: Some(dest_layout),
            left: left_layout,
            right: right_layout,
            objects,
        })
    }
}

/// How one call is lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Lowered {
    /// The call answers a constant of `bits` bits (a size).
    Const {
        value: u64,
        bits: u8,
    },
    /// The call does nothing (a copy nothing reads).
    Nothing,
    Helper(Helper),
    Run(Run),
    /// A tensor operation of [`tensor::form`] `rank`.
    Tensor {
        op: Tensor,
        rank: u64,
    },
    /// A device tensor operation ([`global::form`]).
    Global(global::Op),
}

/// Whether `l`'s body reads the lane's and the simdgroup's index.
pub(super) fn needs_lanes(l: &Lowered) -> bool {
    match l {
        Lowered::Run(_) => true,
        Lowered::Helper(h) => h.f == MatMul2dFn::TensorGetCoordinate,
        Lowered::Const { .. } | Lowered::Nothing | Lowered::Tensor { .. } | Lowered::Global(_) => {
            false
        }
    }
}

/// Build `l`'s function, of parameters `params` (the call's argument types, then two `i32` lane
/// parameters when [`needs_lanes`]) returning `ret`. The body reads each parameter as the
/// constant `params` gives it, where it gives one.
pub(super) fn function(
    parts: &mut ModuleParts,
    l: &Lowered,
    params: &[(TypeId, Option<Value>)],
    ret: TypeId,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let n = params.len();
    let mut types = Vec::new();
    let mut args = Vec::new();
    m.reserve(&mut types, n)?;
    m.reserve(&mut args, n)?;
    for (i, &(ty, known)) in params.iter().enumerate() {
        let arg = u32::try_from(i)
            .map(|i| Value::Arg(ArgIdx::new(i)))
            .map_err(|_| invariant("parameters"))?;
        types.push(ty);
        args.push(known.unwrap_or(arg));
    }
    let fn_ty = parts.types.intern(
        Type::Function {
            ret,
            params: types.as_slice().into(),
            vararg: false,
        },
        m,
    )?;
    m.release(types.capacity() * std::mem::size_of::<TypeId>());
    drop(types);
    let lanes = match (needs_lanes(l), n.checked_sub(2)) {
        (true, Some(at)) => Some(Lanes {
            lane: arg_at(&args, at)?,
            simdgroup: arg_at(&args, at + 1)?,
        }),
        (true, None) => return Err(invariant("a lowering without its lanes")),
        (false, _) => None,
    };
    let mut out = Out::new(parts);
    out.open(None)?;
    let result = match l {
        Lowered::Const { value, bits } => Some(out.int(*bits, *value, m)?),
        Lowered::Nothing => None,
        Lowered::Helper(h) => helper(&mut out, h, &args, lanes, m)?,
        Lowered::Run(r) => {
            let lanes = lanes.ok_or_else(|| invariant("a run without its lanes"))?;
            run(&mut out, r, &args, lanes, m)?;
            None
        }
        Lowered::Tensor { op, rank } => tensor_op(&mut out, *op, *rank, &args, m)?,
        Lowered::Global(op) => Some(global::lower(&mut out, *op, &args, m)?),
    };
    out.ret(result, m)?;
    let Out { body, parts, .. } = out;
    m.release(args.capacity() * std::mem::size_of::<Value>());
    let name = format!("__m2v.matmul2d.{}", parts.funcs.len());
    let name = parts.symbols.intern(name.as_bytes(), m)?;
    let mut ps = Vec::new();
    m.reserve(&mut ps, n)?;
    ps.resize(n, Param::default());
    let f = Function {
        name,
        ty: fn_ty,
        linkage: Linkage::Internal,
        visibility: Visibility::Default,
        unnamed_addr: UnnamedAddr::Significant,
        cconv: CallConv::C,
        attrs: FnAttrs::default(),
        ret_attrs: ParamAttrs::default(),
        params: ps.into_boxed_slice(),
        body: Some(body),
        section: None,
        align: None,
    };
    parts.funcs.push(f, m)
}

/// The lane's index in its simdgroup and the simdgroup's index in the threadgroup.
#[derive(Clone, Copy)]
struct Lanes {
    lane: Value,
    simdgroup: Value,
}

/// The argument at `i`.
fn arg_at(args: &[Value], i: usize) -> Result<Value, Error> {
    args.get(i)
        .copied()
        .ok_or_else(|| invariant("a lowered call missing an argument"))
}

/// [`Arith`] emitted into `out`, metering `m`.
struct Emit<'a, 'p> {
    out: &'a mut Out<'p>,
    m: &'a mut Meter,
}

impl Arith for Emit<'_, '_> {
    type V = Value;
    fn k(&mut self, v: u32) -> Result<Value, Error> {
        self.out.k32(v, self.m)
    }
    fn op(&mut self, op: BinOp, a: Value, b: Value) -> Result<Value, Error> {
        self.out.i32op(op, a, b, self.m)
    }
}

/// `v` (an `i16` element index) as an `i32`.
fn index32(out: &mut Out<'_>, v: Value, m: &mut Meter) -> Result<Value, Error> {
    let i32t = out.int_ty(32, m)?;
    out.cast(CastOp::ZExt, v, i32t, m)
}

/// `base + i * size` in thread memory, `i` an `i32`.
fn element_at(
    out: &mut Out<'_>,
    base: Value,
    i: Value,
    size: u64,
    m: &mut Meter,
) -> Result<Value, Error> {
    let i64t = out.int_ty(64, m)?;
    let i = out.cast(CastOp::ZExt, i, i64t, m)?;
    let size = out.k64(size, m)?;
    let off = out.bin(i64t, BinOp::Mul, i, size, m)?;
    out.byte_gep(AddrSpace::Thread, base, off, m)
}

fn helper(
    out: &mut Out<'_>,
    h: &Helper,
    args: &[Value],
    lanes: Option<Lanes>,
    m: &mut Meter,
) -> Result<Option<Value>, Error> {
    let pos = positions(h.f).ok_or_else(|| invariant("a lowered matmul2d helper"))?;
    let index = |out: &mut Out<'_>, m: &mut Meter| -> Result<Value, Error> {
        let at = pos
            .index
            .ok_or_else(|| invariant("a helper without an index"))?;
        index32(out, arg_at(args, at)?, m)
    };
    match h.f {
        // Construction zeroes the elements the thread holds (`+0` over floats), a destination's,
        // a right input's and a left input's alike: Metal's answers to `tns_init` and
        // `tns_init_left`, whose loops construct each round's tensor over the storage the round
        // before set, and to the gather kernels, which construct their destination in a loop's
        // body and accumulate into it.
        MatMul2dFn::TensorInit => {
            let elem = h
                .elem
                .ok_or_else(|| invariant("a cooperative tensor without its type"))?;
            let size = h.elem_bytes()?;
            let base = arg_at(args, STORAGE)?;
            let ty = elem_ty(out, elem, m)?;
            let bits = match elem {
                DataType::Float32 | DataType::Float16 => Const::Float(0),
                _ => Const::Int(0),
            };
            let zero = out.constant(ty, bits, m)?;
            let cap = out.k32(h.layout()?.capacity(), m)?;
            out.counted_loop(cap, &[], m, &mut |out, e, _, m| {
                let slot = element_at(out, base, e, size, m)?;
                out.store(zero, slot, size, m)?;
                Ok(Vec::new())
            })?;
            Ok(None)
        }
        MatMul2dFn::TensorIsValidElement => {
            // Every element of every measured layout is valid.
            let cap = h.layout()?.capacity();
            let e = index(out, m)?;
            let cap = out.k32(cap, m)?;
            Ok(Some(out.icmp(IntPredicate::Ult, e, cap, m)?))
        }
        MatMul2dFn::TensorGetElementPointer => {
            // Element `i` of the storage; the reserved index names the storage itself.
            let size = h.elem_bytes()?;
            let base = arg_at(args, STORAGE)?;
            let i = index(out, m)?;
            let reserved = out.k32(u32::from(RESERVED_INDEX), m)?;
            let is_reserved = out.icmp(IntPredicate::Eq, i, reserved, m)?;
            let zero = out.k32(0, m)?;
            let i32t = out.int_ty(32, m)?;
            let i = out.select(i32t, is_reserved, zero, i, m)?;
            Ok(Some(element_at(out, base, i, size, m)?))
        }
        MatMul2dFn::TensorGetCoordinate => {
            let l = h.layout()?;
            let coords = arg_at(args, COORDINATES)?;
            let lanes = lanes.ok_or_else(|| invariant("a coordinate without its lanes"))?;
            let e = index(out, m)?;
            let a = &mut Emit { out, m };
            let lp = lane_place(a, lanes.lane)?;
            let (row, col) = l.place(a, e, lp, lanes.simdgroup)?;
            let (c0, c1) = if l.row_first { (row, col) } else { (col, row) };
            out.store(c0, coords, 4, m)?;
            let second = out.byte_gep_k(AddrSpace::Thread, coords, 4, m)?;
            out.store(c1, second, 4, m)?;
            Ok(None)
        }
        MatMul2dFn::TensorDataSize
        | MatMul2dFn::TensorNumElements
        | MatMul2dFn::TensorGetElementIndex
        | MatMul2dFn::Run(_)
        | MatMul2dFn::Unmodeled => Err(invariant("a matmul2d helper lowered as a body")),
    }
}

/// The type the product reads elements of `t` as: `float`, or `i32` for an integer.
fn wide_ty(out: &mut Out<'_>, t: DataType, m: &mut Meter) -> Result<TypeId, Error> {
    if t.is_integer() {
        out.int_ty(32, m)
    } else {
        out.ty(Type::Float, m)
    }
}

/// The zero of [`wide_ty`].
fn wide_zero(out: &mut Out<'_>, t: DataType, m: &mut Meter) -> Result<Value, Error> {
    if t.is_integer() {
        out.k32(0, m)
    } else {
        out.f32k(0.0, m)
    }
}

/// The type the product loads an element of `t` as: `bfloat` as its `i16` bits.
fn elem_ty(out: &mut Out<'_>, t: DataType, m: &mut Meter) -> Result<TypeId, Error> {
    match t {
        DataType::Float32 => out.ty(Type::Float, m),
        DataType::Float16 => out.ty(Type::Half, m),
        DataType::Int32 => out.int_ty(32, m),
        DataType::BFloat16 => out.int_ty(16, m),
        DataType::Int8 => out.int_ty(8, m),
        _ => Err(invariant("a lowered matmul2d element type")),
    }
}

/// Load the element of type `t` at `ptr` and widen it exactly to [`wide_ty`].
fn load_wide(out: &mut Out<'_>, t: DataType, ptr: Value, m: &mut Meter) -> Result<Value, Error> {
    let i32t = out.int_ty(32, m)?;
    let f32t = out.ty(Type::Float, m)?;
    match t {
        DataType::Float32 => out.load(f32t, ptr, 4, m),
        DataType::Int32 => out.load(i32t, ptr, 4, m),
        DataType::Float16 => {
            let half = out.ty(Type::Half, m)?;
            let h = out.load(half, ptr, 2, m)?;
            out.cast(CastOp::FPExt, h, f32t, m)
        }
        DataType::BFloat16 => {
            // A bfloat is the high half of the float of the same value.
            let i16t = out.int_ty(16, m)?;
            let bits = out.load(i16t, ptr, 2, m)?;
            let wide = out.cast(CastOp::ZExt, bits, i32t, m)?;
            let wide = out.i32k(BinOp::Shl, wide, 16, m)?;
            out.cast(CastOp::Bitcast, wide, f32t, m)
        }
        DataType::Int8 => {
            let i8t = out.int_ty(8, m)?;
            let b = out.load(i8t, ptr, 1, m)?;
            out.cast(CastOp::SExt, b, i32t, m)
        }
        DataType::Fp8E4M3 | DataType::Fp8E5M2 => {
            let i8t = out.int_ty(8, m)?;
            let b = out.load(i8t, ptr, 1, m)?;
            fp8_wide(out, t, b, m)
        }
        _ => Err(invariant("a lowered matmul2d element type")),
    }
}

/// The float of the 8-bit float `t` whose byte is `b` (an `i8`), exactly: an `air.convert` of
/// the tensor's format ([`Fp8::TensorE4M3`], [`Fp8::TensorE5M2`]: Metal's reading, measured on the
/// M3 Max, a subnormal kept, a signed zero kept; e4m3 has no infinity or NaN, `0x7F` and `0xFF`
/// reading 480 and -480; e5m2's infinities are infinities and its NaNs the quiet NaN
/// `0x7FC00000`). Lowering widens it as every 8-bit float conversion: by integer arithmetic on
/// the fields as Metal reads them.
fn fp8_wide(out: &mut Out<'_>, t: DataType, b: Value, m: &mut Meter) -> Result<Value, Error> {
    let (format, name) = match t {
        DataType::Fp8E4M3 => (Fp8::TensorE4M3, "air.convert.f.f32.f.f8e4m3.tensor"),
        DataType::Fp8E5M2 => (Fp8::TensorE5M2, "air.convert.f.f32.f.f8e5m2.tensor"),
        _ => return Err(invariant("an 8-bit float of another format")),
    };
    let i8t = out.int_ty(8, m)?;
    let f32t = out.ty(Type::Float, m)?;
    let op = AirIntrinsic::Convert(Convert {
        dst: NumTy::scalar(Elem::F32),
        dst_kind: NumKind::Float,
        src: NumTy::scalar(Elem::I8),
        src_kind: NumKind::Float,
        src_fp8: Some(format),
        rounding: None,
        saturate: false,
    });
    out.air_call(name, op, f32t, &[i8t], &[b], m)
}

/// A tensor operand's fields, read once from its object: a `tensor_inline`'s ([`tensor`]), or a
/// device tensor's slice's descriptor read from the slice's origin ([`global::slice`]).
#[derive(Clone, Copy)]
struct TensorView {
    space: AddrSpace,
    data: Value,
    extents: [Value; 2],
    /// Element strides.
    strides: [Value; 2],
    elem: DataType,
}

impl TensorView {
    /// The operand of `space` and element type `elem` whose object is `obj`, formed as `object`
    /// says.
    fn of(
        out: &mut Out<'_>,
        obj: Value,
        (space, elem): (TensorSpace, DataType),
        object: Option<DescriptorType>,
        m: &mut Meter,
    ) -> Result<TensorView, Error> {
        match object {
            Some(DescriptorType::Inline) => TensorView::read(out, obj, space, elem, m),
            Some(DescriptorType::Offset) if space == TensorSpace::Device => {
                TensorView::slice(out, obj, elem, m)
            }
            _ => Err(invariant("a lowered matmul2d tensor of another object")),
        }
    }

    fn read(
        out: &mut Out<'_>,
        obj: Value,
        space: TensorSpace,
        elem: DataType,
        m: &mut Meter,
    ) -> Result<TensorView, Error> {
        let space = match space {
            TensorSpace::Device => AddrSpace::Device,
            TensorSpace::Threadgroup => AddrSpace::Threadgroup,
            TensorSpace::Thread => return Err(invariant("a lowered tensor in thread memory")),
        };
        let ptr = out.ptr_ty(space, m)?;
        let data = out.load(ptr, obj, tensor::ALIGN, m)?;
        let i32t = out.int_ty(32, m)?;
        let mut field = |off: u64, m: &mut Meter| -> Result<Value, Error> {
            let p = out.byte_gep_k(AddrSpace::Thread, obj, off, m)?;
            out.load(i32t, p, tensor::INDEX_BYTES, m)
        };
        let extents = [
            field(tensor::extent_at(0), m)?,
            field(tensor::extent_at(1), m)?,
        ];
        let strides = [
            field(tensor::stride_at(2, 0), m)?,
            field(tensor::stride_at(2, 1), m)?,
        ];
        Ok(TensorView {
            space,
            data,
            extents,
            strides,
            elem,
        })
    }

    /// A device tensor's slice whose object ([`global::slice`]) is `obj`: the tensor seen from the
    /// slice's origin `o`. Its data starts at element `o`, its extents are the tensor's less `o`
    /// (so an index is past them exactly where the tensor's own index is), and its element
    /// strides are 1 and dimension 1's byte stride over the element's size.
    fn slice(
        out: &mut Out<'_>,
        obj: Value,
        elem: DataType,
        m: &mut Meter,
    ) -> Result<TensorView, Error> {
        let size = elem_bytes(elem).ok_or_else(|| invariant("a lowered element type"))?;
        let i32t = out.int_ty(32, m)?;
        let i64t = out.int_ty(64, m)?;
        let device = out.ptr_ty(AddrSpace::Device, m)?;
        let p = out.byte_gep_k(AddrSpace::Thread, obj, global::slice::ORIGIN, m)?;
        let origin0 = out.load(i32t, p, 4, m)?;
        let p = out.byte_gep_k(AddrSpace::Thread, obj, global::slice::ORIGIN + 4, m)?;
        let origin1 = out.load(i32t, p, 4, m)?;
        let p = out.byte_gep_k(AddrSpace::Thread, obj, global::slice::DESCRIPTOR, m)?;
        let desc = out.load(device, p, 8, m)?;
        let mut field = |off: u64, m: &mut Meter| -> Result<Value, Error> {
            let p = out.byte_gep_k(AddrSpace::Device, desc, off, m)?;
            out.load(i32t, p, 4, m)
        };
        let extents = [
            field(global::extent_at(0), m)?,
            field(global::extent_at(1), m)?,
        ];
        let bytes1 = field(global::stride_at(1), m)?;
        let p = out.byte_gep_k(AddrSpace::Device, desc, global::field::DATA, m)?;
        let data = out.load(device, p, 8, m)?;
        let size32 = out.k32(
            u32::try_from(size).map_err(|_| invariant("an element size"))?,
            m,
        )?;
        let stride1 = out.i32op(BinOp::UDiv, bytes1, size32, m)?;
        // The origin's byte offset: o0 * size + o1 * (dimension 1's byte stride).
        let o0 = out.cast(CastOp::SExt, origin0, i64t, m)?;
        let o1 = out.cast(CastOp::SExt, origin1, i64t, m)?;
        let size64 = out.k64(size, m)?;
        let b1 = out.cast(CastOp::ZExt, bytes1, i64t, m)?;
        let x0 = out.bin(i64t, BinOp::Mul, o0, size64, m)?;
        let x1 = out.bin(i64t, BinOp::Mul, o1, b1, m)?;
        let off = out.bin(i64t, BinOp::Add, x0, x1, m)?;
        let data = out.byte_gep(AddrSpace::Device, data, off, m)?;
        let e0 = out.i32op(BinOp::Sub, extents[0], origin0, m)?;
        let e1 = out.i32op(BinOp::Sub, extents[1], origin1, m)?;
        let one = out.k32(1, m)?;
        Ok(TensorView {
            space: AddrSpace::Device,
            data,
            extents: [e0, e1],
            strides: [one, stride1],
            elem,
        })
    }

    /// Whether tensor index `(i0, i1)` (each at least zero) is within the extents.
    fn inside(
        self,
        out: &mut Out<'_>,
        (i0, i1): (Value, Value),
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let in0 = out.icmp(IntPredicate::Slt, i0, self.extents[0], m)?;
        let in1 = out.icmp(IntPredicate::Slt, i1, self.extents[1], m)?;
        let i1t = out.int_ty(1, m)?;
        out.bin(i1t, BinOp::And, in0, in1, m)
    }

    /// The address of the element at tensor index `(i0, i1)`.
    fn address(
        self,
        out: &mut Out<'_>,
        (i0, i1): (Value, Value),
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let size = elem_bytes(self.elem).ok_or_else(|| invariant("a lowered element type"))?;
        let i64t = out.int_ty(64, m)?;
        let mut off = out.k64(0, m)?;
        for (i, s) in [(i0, self.strides[0]), (i1, self.strides[1])] {
            let i = out.cast(CastOp::SExt, i, i64t, m)?;
            let s = out.cast(CastOp::SExt, s, i64t, m)?;
            let t = out.bin(i64t, BinOp::Mul, i, s, m)?;
            off = out.bin(i64t, BinOp::Add, off, t, m)?;
        }
        let size = out.k64(size, m)?;
        let off = out.bin(i64t, BinOp::Mul, off, size, m)?;
        out.byte_gep(self.space, self.data, off, m)
    }

    /// The element at tensor index `(i0, i1)`, widened, or zero past the extents (loaded only
    /// within them).
    fn element(self, out: &mut Out<'_>, at: (Value, Value), m: &mut Meter) -> Result<Value, Error> {
        let ty = wide_ty(out, self.elem, m)?;
        let zero = wide_zero(out, self.elem, m)?;
        let inside = self.inside(out, at, m)?;
        out.cond_value(inside, ty, zero, m, &mut |out, m| {
            let p = self.address(out, at, m)?;
            load_wide(out, self.elem, p, m)
        })
    }
}

/// Store `v`, of [`wide_ty`] of `t`, at `ptr` as an element of `t`: a `half` is the float rounded
/// to the nearest `half` (`fptrunc`).
fn store_narrow(
    out: &mut Out<'_>,
    t: DataType,
    v: Value,
    ptr: Value,
    m: &mut Meter,
) -> Result<(), Error> {
    match t {
        DataType::Float32 | DataType::Int32 => out.store(v, ptr, 4, m),
        DataType::Float16 => {
            let half = out.ty(Type::Half, m)?;
            let h = out.cast(CastOp::FPTrunc, v, half, m)?;
            out.store(h, ptr, 2, m)
        }
        _ => Err(invariant("a lowered matmul2d destination type")),
    }
}

/// An input of a `run`.
enum Input {
    Tensor(TensorView),
    /// A cooperative input: its storage, element type, and layout.
    Cooperative {
        storage: Value,
        elem: DataType,
        layout: Layout,
    },
}

impl Input {
    /// The input of `form` at argument `at` of `args`, `object` how a tensor's is formed and
    /// `layout` a cooperative one's.
    fn read(
        out: &mut Out<'_>,
        form: OperandForm,
        args: &[Value],
        at: usize,
        (object, layout): (Option<DescriptorType>, Option<Layout>),
        m: &mut Meter,
    ) -> Result<Input, Error> {
        Ok(match form {
            OperandForm::Tensor { space, elem } => Input::Tensor(TensorView::of(
                out,
                arg_at(args, at)?,
                (space, elem),
                object,
                m,
            )?),
            OperandForm::Cooperative { elem } => Input::Cooperative {
                storage: arg_at(args, at)?,
                elem,
                layout: layout.ok_or_else(|| invariant("a cooperative input's layout"))?,
            },
        })
    }
}

/// One step of a product's sum: `fma(a, b, acc)` over floats (one rounding), `acc + a * b` over
/// integers (wrapping).
fn step(
    out: &mut Out<'_>,
    float: bool,
    (a, b, acc): (Value, Value, Value),
    m: &mut Meter,
) -> Result<Value, Error> {
    if float {
        let f32t = out.ty(Type::Float, m)?;
        out.intrinsic("llvm.fma.f32", f32t, &[f32t, f32t, f32t], &[a, b, acc], m)
    } else {
        let p = out.i32op(BinOp::Mul, a, b, m)?;
        out.i32op(BinOp::Add, acc, p, m)
    }
}

/// `run`: every destination element is, for `k` ascending below the descriptor's `k`, `acc =
/// fma(a, b, acc)` over floats (one rounding per step, the order Metal's sums were measured to
/// take, with or without relaxed precision) and `acc += a * b` over integers (wrapping), from
/// `acc = C` in `multiply_accumulate` mode and from zero in `multiply` mode (`+0` over floats),
/// where `a` and `b` read zero past their tensors' extents. A cooperative destination holds the
/// elements of its layout ([`run_cooperative`]); a tensor destination's are spread over the
/// scope's threads ([`run_into_tensor`]).
fn run(
    out: &mut Out<'_>,
    r: &Run,
    args: &[Value],
    lanes: Lanes,
    m: &mut Meter,
) -> Result<(), Error> {
    match r.dest {
        Some(l) => run_cooperative(out, r, l, args, lanes, m),
        None => run_into_tensor(out, r, args, lanes, m),
    }
}

/// [`run`] into a cooperative destination of layout `l`: each element the thread holds. A
/// cooperative input's element is another lane's, read with a shuffle every lane runs before any
/// branch.
fn run_cooperative(
    out: &mut Out<'_>,
    r: &Run,
    l: Layout,
    args: &[Value],
    lanes: Lanes,
    m: &mut Meter,
) -> Result<(), Error> {
    let [left_at, right_at, dest_at] = r.form.operand_args();
    let a = Input::read(out, r.form.left, args, left_at, (r.objects[0], r.left), m)?;
    let b = Input::read(
        out,
        r.form.right,
        args,
        right_at,
        (r.objects[1], r.right),
        m,
    )?;
    let dest = arg_at(args, dest_at)?;
    let dest_ty = r.form.destination.elem();
    let acc_ty = wide_ty(out, dest_ty, m)?;
    let float = !dest_ty.is_integer();
    let Inner::Static(k_total) = r.desc.k else {
        return Err(invariant("a lowered run with a dynamic k"));
    };
    let (tl, tr) = (r.desc.transpose_left, r.desc.transpose_right);
    let accumulate = r.desc.mode == Mode::MultiplyAccumulate;
    let lp = lane_place(&mut Emit { out, m }, lanes.lane)?;
    let cap = out.k32(l.capacity(), m)?;
    out.counted_loop(cap, &[], m, &mut |out, e, _, m| {
        let (row, col) = l.place(&mut Emit { out, m }, e, lp, lanes.simdgroup)?;
        let slot = element_at(out, dest, e, 4, m)?;
        let start = if accumulate {
            out.load(acc_ty, slot, 4, m)?
        } else if float {
            // Metal's float `multiply` starts from `+0`, so a sum of `-0` products is `+0`
            // (`matmul2d-edge-float-multiply-mode`).
            out.f32k(0.0, m)?
        } else {
            out.k32(0, m)?
        };
        let k_n = out.k32(k_total, m)?;
        let acc = out.counted_loop(k_n, &[(acc_ty, start)], m, &mut |out, k, carried, m| {
            let [acc] = carried else {
                return Err(invariant("a matmul2d accumulator"));
            };
            // The cooperative inputs' elements first, A's (row, k) and B's (k, col): each is
            // another lane's, read with a shuffle every lane runs, before any branch.
            let av = shuffled(out, &a, true, (row, k), lanes.lane, m)?;
            let bv = shuffled(out, &b, false, (k, col), lanes.lane, m)?;
            let bv = match (&b, bv) {
                (Input::Tensor(b), _) => b.element(out, if tr { (k, col) } else { (col, k) }, m)?,
                (Input::Cooperative { .. }, Some(v)) => v,
                (Input::Cooperative { .. }, None) => return Err(invariant("a shuffled input")),
            };
            let av = match (&a, av) {
                (Input::Tensor(a), _) => a.element(out, if tl { (row, k) } else { (k, row) }, m)?,
                (Input::Cooperative { .. }, Some(v)) => v,
                (Input::Cooperative { .. }, None) => return Err(invariant("a shuffled input")),
            };
            Ok(vec![step(out, float, (av, bv, *acc), m)?])
        })?;
        let [acc] = acc.as_slice() else {
            return Err(invariant("a matmul2d accumulator"));
        };
        out.store(*acc, slot, 4, m)?;
        Ok(Vec::new())
    })?;
    Ok(())
}

/// The tensor operand of `form`, its object formed as `object`, at argument `at` of `args`.
fn tensor_operand(
    out: &mut Out<'_>,
    (form, object): (OperandForm, Option<DescriptorType>),
    args: &[Value],
    at: usize,
    m: &mut Meter,
) -> Result<TensorView, Error> {
    let OperandForm::Tensor { space, elem } = form else {
        return Err(invariant("a cooperative operand of a run into a tensor"));
    };
    TensorView::of(out, arg_at(args, at)?, (space, elem), object, m)
}

/// [`run`] into a tensor: thread `t = 32 * simdgroup + lane` of the scope's `T` threads computes
/// the tile's elements `t`, `t + T`, `t + 2T`, … (row-major over the `m x n` tile: element `e`
/// at row `e / n` and column `e % n`, the destination's index `(column, row)`) that lie within
/// the destination's extents, and stores each as the destination's element type; nothing else of
/// the destination is read or written. A dynamic `k` is the left input's (the extent of its
/// dimension 0, none below zero), and `b` past the right input's extents reads zero. A thread of
/// a simdgroup past the scope's computes nothing: the measured kernels dispatch threadgroups of
/// exactly the scope's threads.
fn run_into_tensor(
    out: &mut Out<'_>,
    r: &Run,
    args: &[Value],
    lanes: Lanes,
    m: &mut Meter,
) -> Result<(), Error> {
    let [left_at, right_at, dest_at] = r.form.operand_args();
    let a = tensor_operand(out, (r.form.left, r.objects[0]), args, left_at, m)?;
    let b = tensor_operand(out, (r.form.right, r.objects[1]), args, right_at, m)?;
    let c = tensor_operand(out, (r.form.destination, r.objects[2]), args, dest_at, m)?;
    let dest_ty = r.form.destination.elem();
    let acc_ty = wide_ty(out, dest_ty, m)?;
    let float = !dest_ty.is_integer();
    let tr = r.desc.transpose_right;
    let accumulate = r.desc.mode == Mode::MultiplyAccumulate;
    let i32t = out.int_ty(32, m)?;
    let zero = out.k32(0, m)?;
    let k_n = match r.desc.k {
        Inner::Static(k) => out.k32(k, m)?,
        Inner::Dynamic => {
            let below = out.icmp(IntPredicate::Slt, a.extents[0], zero, m)?;
            out.select(i32t, below, zero, a.extents[0], m)?
        }
    };
    let n = r.desc.n;
    let tile = r
        .desc
        .m
        .checked_mul(n)
        .ok_or_else(|| invariant("a run's tile"))?;
    let threads = 32 * r.simdgroups;
    let t = out.i32k(BinOp::Shl, lanes.simdgroup, 5, m)?;
    let t = out.i32op(BinOp::Add, t, lanes.lane, m)?;
    let threads_k = out.k32(threads, m)?;
    let ours = out.icmp(IntPredicate::Ult, t, threads_k, m)?;
    out.cond_value(ours, i32t, zero, m, &mut |out, m| {
        let rounds = out.k32(tile.div_ceil(threads), m)?;
        out.counted_loop(rounds, &[], m, &mut |out, j, _, m| {
            let e = out.i32k(BinOp::Mul, j, threads, m)?;
            let e = out.i32op(BinOp::Add, e, t, m)?;
            let tile_k = out.k32(tile, m)?;
            let in_tile = out.icmp(IntPredicate::Ult, e, tile_k, m)?;
            out.cond_value(in_tile, i32t, zero, m, &mut |out, m| {
                let row = out.i32k(BinOp::UDiv, e, n, m)?;
                let col = out.i32k(BinOp::URem, e, n, m)?;
                let inside = c.inside(out, (col, row), m)?;
                out.cond_value(inside, i32t, zero, m, &mut |out, m| {
                    let slot = c.address(out, (col, row), m)?;
                    let start = if accumulate {
                        load_wide(out, dest_ty, slot, m)?
                    } else {
                        // From `+0` over floats, as into a cooperative destination.
                        wide_zero(out, dest_ty, m)?
                    };
                    let acc =
                        out.counted_loop(k_n, &[(acc_ty, start)], m, &mut |out, k, carried, m| {
                            let [acc] = carried else {
                                return Err(invariant("a matmul2d accumulator"));
                            };
                            let av = a.element(out, (k, row), m)?;
                            let bv = b.element(out, if tr { (k, col) } else { (col, k) }, m)?;
                            Ok(vec![step(out, float, (av, bv, *acc), m)?])
                        })?;
                    let [acc] = acc.as_slice() else {
                        return Err(invariant("a matmul2d accumulator"));
                    };
                    store_narrow(out, dest_ty, *acc, slot, m)?;
                    Ok(zero)
                })?;
                Ok(zero)
            })?;
            Ok(Vec::new())
        })?;
        Ok(zero)
    })?;
    Ok(())
}

/// A cooperative input's element, `None` for a tensor: the left input's at `(row, k)` when `left`
/// ([`Layout::left_holder`]), else the right input's at `(k, col)` ([`Layout::right_holder`]),
/// `row` and `col` the place of one of the lane's own destination elements.
fn shuffled(
    out: &mut Out<'_>,
    input: &Input,
    left: bool,
    at: (Value, Value),
    lane: Value,
    m: &mut Meter,
) -> Result<Option<Value>, Error> {
    let Input::Cooperative {
        storage,
        elem,
        layout,
    } = input
    else {
        return Ok(None);
    };
    let a = &mut Emit { out, m };
    let held = match left {
        true => layout.left_holder(a, at, lane)?,
        false => layout.right_holder(a, at, lane)?,
    };
    cooperative_element(out, *storage, *elem, held, m).map(Some)
}

/// A cooperative input's element held by lane `src` at element `e` ([`Layout::left_holder`],
/// [`Layout::right_holder`]), an index the same in every lane, so every lane loads its own
/// element there and shuffles.
fn cooperative_element(
    out: &mut Out<'_>,
    storage: Value,
    elem: DataType,
    (src, e): (Value, Value),
    m: &mut Meter,
) -> Result<Value, Error> {
    let size = elem_bytes(elem).ok_or_else(|| invariant("a lowered element type"))?;
    let mine = element_at(out, storage, e, size, m)?;
    let v = load_wide(out, elem, mine, m)?;
    let i16t = out.int_ty(16, m)?;
    let src = out.cast(CastOp::Trunc, src, i16t, m)?;
    if elem.is_integer() {
        let i32t = out.int_ty(32, m)?;
        out.intrinsic("air.simd_shuffle.u.i32", i32t, &[i32t, i16t], &[v, src], m)
    } else {
        let f32t = out.ty(Type::Float, m)?;
        out.intrinsic("air.simd_shuffle.f32", f32t, &[f32t, i16t], &[v, src], m)
    }
}

/// A tensor operation of [`tensor::form`] `rank` over this translation's tensor objects.
fn tensor_op(
    out: &mut Out<'_>,
    t: Tensor,
    rank: u64,
    args: &[Value],
    m: &mut Meter,
) -> Result<Option<Value>, Error> {
    match t {
        Tensor::Extent { .. } => tensor::extent(out, args, m).map(Some),
        Tensor::InitStrided { .. } => tensor::init(out, args, rank, m).map(|()| None),
        Tensor::Slice => tensor::copy(out, args, rank, m).map(|()| None),
        Tensor::DescriptorSize => Err(invariant("a tensor size lowered as a body")),
        Tensor::GlobalDataPointer { .. }
        | Tensor::GlobalExtent { .. }
        | Tensor::GlobalStride { .. } => Err(invariant(
            "a device tensor operation lowered as an object's",
        )),
    }
}
