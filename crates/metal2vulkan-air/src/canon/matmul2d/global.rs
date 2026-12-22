//! Device tensors: the `air.*_global_tensor` intrinsics over a tensor argument's descriptor.
//!
//! A kernel's `tensor<device T, …>` argument (`air.tensor`) is bound at a buffer slot to its
//! tensor's descriptor, a 256-byte record the kernel only reads (the ABI reads the argument as a
//! device buffer at its location). The kernel reaches the tensor through three intrinsics, each
//! given a body here that reads the descriptor's fields ([`field`]):
//!
//! - `air.get_data_pointer_global_tensor` (an element's address): the data address plus, for
//!   each dimension, its index times its byte stride. Dimension 0 is the innermost, and its byte
//!   stride is the element's size, which the call states (`air.tensor.element_type`,
//!   [`stated_element`]); the descriptor holds the byte strides of dimensions 1 and up. Indices
//!   are sign- or zero-extended as the form says (`s` or `u`), and the sum is 64-bit.
//! - `air.get_extent_global_tensor`: extent `dim`.
//! - `air.get_stride_global_tensor`: stride `dim` in elements: 1 for dimension 0, else its byte
//!   stride divided by the element's size, the size the kernel's element accesses of the same
//!   tensor state ([`elements`]).
//!
//! Only what the measured kernels do is read: a rank from 1 to [`MAX_RANK`], a `dim` the call
//! states as a constant below the rank, and the element types of [`element_bytes`]. Any other form
//! stays a call, which [`super::refuse_left`] refuses as `Unsupported{Tensors}`, naming it.
//!
//! A `matmul2d` `run` reaches a device tensor through a slice of it ([`slice`](mod@slice)): the same
//! descriptor, read from the slice's origin.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, Tensor};
use crate::ir::{
    AddrSpace, BinOp, Body, Call, Callee, CastOp, Const, InstKind, ModuleParts, Type, TypeId,
    TypeLayouts, Value,
};

use super::super::out::Out;
use super::super::rewrite::invariant;
use super::synth::refuse;

/// The descriptor's fields, as byte offsets from its start.
///
/// The basis is our own measurement: the descriptors the isim Metal suite's tensor cases build
/// (`tensor_table` in `tests/metal/native/suite/cases/modern_tensor.py`), whose element values,
/// extents and strides kernels compiled by Apple's toolchain read back on our Macs' native rows.
/// Dimension `d` counts from the innermost (0).
pub mod field {
    /// The data address (`u64`): the address of the element at every index 0.
    pub const DATA: u64 = 0;
    /// Extent `d` (`u32`) of dimensions 0 to 3, at `EXTENTS + 4 d`.
    pub const EXTENTS: u64 = 16;
    /// Byte stride `d` (`u32`) of dimensions 1 to 3, at `STRIDES + 4 (d - 1)`.
    pub const STRIDES: u64 = 32;
    /// Extent `d` (`u32`) of dimensions 4 and up, at `EXTENTS_FROM_4 + 4 (d - 4)`.
    pub const EXTENTS_FROM_4: u64 = 64;
    /// Byte stride `d` (`u32`) of dimensions 4 and up, at `STRIDES_FROM_4 + 4 (d - 4)`.
    pub const STRIDES_FROM_4: u64 = 112;
}

/// The largest rank read: the measured kernels' (rank 12 reads extent 11 at byte 92 and stride 11
/// at byte 140).
pub const MAX_RANK: u64 = 12;

/// The call-site attribute that states an element access's element type.
const ELEMENT_TYPE: &[u8] = b"air.tensor.element_type";

/// The byte offset of extent `d`.
pub fn extent_at(d: u64) -> u64 {
    if d < 4 {
        field::EXTENTS + 4 * d
    } else {
        field::EXTENTS_FROM_4 + 4 * (d - 4)
    }
}

/// The byte offset of byte stride `d`, `d >= 1` (dimension 0's is the element's size, which the
/// descriptor does not hold).
pub fn stride_at(d: u64) -> u64 {
    if d <= 3 {
        field::STRIDES + 4 * (d - 1)
    } else {
        field::STRIDES_FROM_4 + 4 * (d - 4)
    }
}

/// A device tensor's slice as a `matmul2d` `run` takes it, by the descriptor type
/// `tensor_offset` (1): an object in thread memory holding the slice's origin and the address of
/// the tensor's descriptor.
///
/// The basis is the measured kernels' own AIR: the isim suite's `modern_tensor_ops_matmul_*`
/// kernels slice `tensor<device T, dextents<int32_t, 2>>` arguments and pass each slice as an
/// `alloca` of the toolchain's `metal::tensor`, typed `{ { { [2 x i32] } }, ptr addrspace(1) }`,
/// whose two origins they store at bytes 0 and 4 (innermost first) and the argument at byte 8.
/// [`is_slice`] admits only an object of that type, so an origin of another index type is not
/// read as one.
pub mod slice {
    /// Origin `d` (`i32`) of dimensions 0 and 1, at `ORIGIN + 4 d`.
    pub const ORIGIN: u64 = 0;
    /// The descriptor's address (a device pointer).
    pub const DESCRIPTOR: u64 = 8;
}

/// The most casts [`is_slice`] follows to an object's `alloca`.
const SLICE_CASTS: u32 = 4;

/// Whether `obj` is a device tensor's slice object ([`slice`](mod@slice)): a `bitcast` (or none) of an
/// `alloca` of one element whose type lays out, leaf by leaf, as `i32` at byte 0, `i32` at byte
/// 4 and a device pointer at byte 8.
pub fn is_slice(body: &Body, parts: &ModuleParts, layouts: &TypeLayouts, obj: Value) -> bool {
    let mut v = obj;
    for _ in 0..=SLICE_CASTS {
        let Value::Inst(i) = v else {
            return false;
        };
        match body.insts.get(i).map(|i| &i.kind) {
            Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v: from,
            }) => v = *from,
            Some(InstKind::Alloca { ty, count, .. }) => {
                let one = matches!(count, Value::Const(c)
                    if parts.consts.get(*c).map(|c| &c.value) == Some(&Const::Int(1)));
                let mut leaves = Leaves::default();
                return one
                    && leaves.read(parts, layouts, *ty, 0, 0).is_some()
                    && leaves.is(parts, &[(0, I32), (4, I32), (8, DEVICE_PTR)]);
            }
            _ => return false,
        }
    }
    false
}

/// A leaf type [`Leaves::is`] compares.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Leaf {
    Int(u8),
    Ptr(AddrSpace),
}

const I32: Leaf = Leaf::Int(32);
const DEVICE_PTR: Leaf = Leaf::Ptr(AddrSpace::Device);

/// The most leaves, and the deepest nesting, [`Leaves::read`] reads.
const MAX_LEAVES: usize = 3;
const MAX_NESTING: u32 = 8;

/// A type's scalar leaves and their byte offsets, at most [`MAX_LEAVES`].
#[derive(Default)]
struct Leaves {
    at: [(u64, Option<TypeId>); MAX_LEAVES],
    len: usize,
}

impl Leaves {
    /// Append the leaves of `ty` placed at byte `base`; `None` past [`MAX_LEAVES`] or
    /// [`MAX_NESTING`], or for a type without a layout.
    fn read(
        &mut self,
        parts: &ModuleParts,
        layouts: &TypeLayouts,
        ty: TypeId,
        base: u64,
        depth: u32,
    ) -> Option<()> {
        if depth > MAX_NESTING {
            return None;
        }
        match parts.types.get(ty)? {
            Type::Struct { fields, .. } => {
                let offsets = layouts.field_offsets(ty)?;
                for (&f, &o) in fields.iter().zip(offsets) {
                    self.read(parts, layouts, f, base.checked_add(o)?, depth + 1)?;
                }
            }
            Type::Array { elem, len } => {
                let size = layouts.alloc_size(*elem)?;
                if *len > MAX_LEAVES as u64 {
                    return None;
                }
                for i in 0..*len {
                    let at = base.checked_add(i.checked_mul(size)?)?;
                    self.read(parts, layouts, *elem, at, depth + 1)?;
                }
            }
            _ => {
                let slot = self.at.get_mut(self.len)?;
                *slot = (base, Some(ty));
                self.len += 1;
            }
        }
        Some(())
    }

    /// Whether the leaves are exactly `want`.
    fn is(&self, parts: &ModuleParts, want: &[(u64, Leaf)]) -> bool {
        self.len == want.len()
            && self.at.iter().zip(want).all(|(&(at, ty), &(off, leaf))| {
                let got = match ty.and_then(|t| parts.types.get(t)) {
                    Some(Type::Int(bits)) => Some(Leaf::Int(*bits)),
                    Some(Type::Ptr { space }) => Some(Leaf::Ptr(*space)),
                    _ => None,
                };
                at == off && got == Some(leaf)
            })
    }
}

/// The element size in bytes of `air.tensor.element_type` value `v`, for the values Apple's
/// toolchain was seen to state for the suite's kernels: `float` 0, `half` 1, `bfloat` 2,
/// `char` 3, `ushort` 6 and `int` 7. `None` for any other.
pub fn element_bytes(v: &[u8]) -> Option<u64> {
    Some(match v {
        b"0" | b"7" => 4,
        b"1" | b"2" | b"6" => 2,
        b"3" => 1,
        _ => return None,
    })
}

/// The element size `call`, an element access, states: its `air.tensor.element_type` attribute.
/// `Err` naming the value when it is one [`element_bytes`] does not read, `Ok(None)` when the call
/// states none.
pub fn stated_element(parts: &ModuleParts, call: &Call) -> Result<Option<u64>, String> {
    let Some(attrs) = &call.attrs else {
        return Ok(None);
    };
    for &(k, v) in attrs.func.strings.iter() {
        if parts.symbols.get(k) != Some(ELEMENT_TYPE) {
            continue;
        }
        let v = parts.symbols.get(v).unwrap_or_default();
        return element_bytes(v).map(Some).ok_or_else(|| {
            format!(
                "a device tensor element of air.tensor.element_type {}",
                String::from_utf8_lossy(v)
            )
        });
    }
    Ok(None)
}

/// Per device tensor (the value its calls name it by), the element size its element accesses
/// state, `None` where they disagree or one states none or another.
pub type Elements = BTreeMap<Value, Option<u64>>;

/// The bytes [`elements`] charges per tensor.
const ELEMENT_BYTES: usize = std::mem::size_of::<(Value, Option<u64>)>();

/// The element size of each device tensor `body`'s element accesses reach.
pub fn elements(body: &Body, parts: &ModuleParts, m: &mut Meter) -> Result<Elements, Error> {
    let mut out = Elements::new();
    for inst in body.insts.values() {
        m.tick(1)?;
        let InstKind::Call(call) = &inst.kind else {
            continue;
        };
        let Callee::Air {
            op: AirIntrinsic::Tensor(Tensor::GlobalDataPointer { .. }),
            ..
        } = call.callee
        else {
            continue;
        };
        let Some(&tensor) = call.args.first() else {
            continue;
        };
        let stated = stated_element(parts, call).ok().flatten();
        match out.get_mut(&tensor) {
            Some(known) => {
                if *known != stated {
                    *known = None;
                }
            }
            None => {
                m.charge(ELEMENT_BYTES)?;
                out.insert(tensor, stated);
            }
        }
    }
    Ok(out)
}

/// Release what [`elements`] charged for `e`.
pub fn release(e: Elements, m: &mut Meter) {
    m.release(e.len() * ELEMENT_BYTES);
}

/// A device tensor operation of a modeled form, as [`form`] reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// An element's address: `rank` indices of `index_bits` bits, signed or not, over elements of
    /// `elem` bytes.
    Element {
        rank: u64,
        index_bits: u8,
        signed: bool,
        elem: u64,
    },
    /// Extent `dim`, as `bits` bits.
    Extent { dim: u64, bits: u8 },
    /// Stride `dim` in elements of `elem` bytes, as `bits` bits.
    Stride { dim: u64, bits: u8, elem: u64 },
}

/// Whether `t` is a device tensor operation.
pub fn is_global(t: Tensor) -> bool {
    matches!(
        t,
        Tensor::GlobalDataPointer { .. }
            | Tensor::GlobalExtent { .. }
            | Tensor::GlobalStride { .. }
    )
}

/// The modeled form of `call`, device tensor operation `t`, reading constants with `int` and each
/// tensor's element size from `elements`; `Err` (`Unsupported{Tensors}`) naming the form when it
/// is not one.
pub fn form(
    t: Tensor,
    call: &Call,
    parts: &ModuleParts,
    int: &dyn Fn(Value) -> Option<u64>,
    elements: &Elements,
) -> Result<Op, Error> {
    let [tensor, rank, third] = *call.args else {
        return Err(refuse(format!(
            "a device tensor operation {t:?} of another form"
        )));
    };
    let rank = int(rank)
        .filter(|r| (1..=MAX_RANK).contains(r))
        .ok_or_else(|| {
            refuse(format!(
                "a device tensor operation {t:?} of rank 0, past {MAX_RANK} or not known"
            ))
        })?;
    let dim = || {
        int(third).filter(|&d| d < rank).ok_or_else(|| {
            refuse(format!(
                "a device tensor operation {t:?} of a dimension not known or past rank {rank}"
            ))
        })
    };
    let no_element = || {
        refuse(format!(
            "a device tensor operation {t:?} of a tensor no element access states one element type of"
        ))
    };
    Ok(match t {
        Tensor::GlobalDataPointer { index_bits, signed } => {
            let elem = stated_element(parts, call)
                .map_err(refuse)?
                .ok_or_else(no_element)?;
            Op::Element {
                rank,
                index_bits,
                signed,
                elem,
            }
        }
        Tensor::GlobalExtent { bits } => Op::Extent { dim: dim()?, bits },
        Tensor::GlobalStride { bits } => {
            let dim = dim()?;
            let elem = elements
                .get(&tensor)
                .copied()
                .flatten()
                .ok_or_else(no_element)?;
            Op::Stride { dim, bits, elem }
        }
        _ => {
            return Err(invariant(
                "a tensor object operation read as a device tensor's",
            ))
        }
    })
}

/// The body of `op` over `args` (the tensor, the rank, and the indices or the dimension): its
/// value.
pub fn lower(out: &mut Out<'_>, op: Op, args: &[Value], m: &mut Meter) -> Result<Value, Error> {
    let [tensor, _, third] = *args else {
        return Err(invariant("a device tensor operation of another form"));
    };
    let i32t = out.int_ty(32, m)?;
    let i64t = out.int_ty(64, m)?;
    match op {
        Op::Element {
            rank,
            index_bits,
            signed,
            elem,
        } => {
            let ptr = out.ptr_ty(AddrSpace::Device, m)?;
            let at = out.byte_gep_k(AddrSpace::Device, tensor, field::DATA, m)?;
            let data = out.load(ptr, at, 8, m)?;
            let index_ty = out.int_ty(index_bits, m)?;
            let index_bytes = u64::from(index_bits / 8);
            let mut offset = None;
            for d in 0..rank {
                let at = out.byte_gep_k(AddrSpace::Thread, third, index_bytes * d, m)?;
                let i = out.load(index_ty, at, index_bytes, m)?;
                let i = match (index_bits, signed) {
                    (64, _) => i,
                    (_, true) => out.cast(CastOp::SExt, i, i64t, m)?,
                    (_, false) => out.cast(CastOp::ZExt, i, i64t, m)?,
                };
                let stride = if d == 0 {
                    out.k64(elem, m)?
                } else {
                    let at = out.byte_gep_k(AddrSpace::Device, tensor, stride_at(d), m)?;
                    let s = out.load(i32t, at, 4, m)?;
                    out.cast(CastOp::ZExt, s, i64t, m)?
                };
                let term = out.bin(i64t, BinOp::Mul, i, stride, m)?;
                offset = Some(match offset {
                    None => term,
                    Some(o) => out.bin(i64t, BinOp::Add, o, term, m)?,
                });
            }
            let offset = offset.ok_or_else(|| invariant("a device tensor of rank 0"))?;
            out.byte_gep(AddrSpace::Device, data, offset, m)
        }
        Op::Extent { dim, bits } => {
            let at = out.byte_gep_k(AddrSpace::Device, tensor, extent_at(dim), m)?;
            let e = out.load(i32t, at, 4, m)?;
            resize(out, e, bits, m)
        }
        Op::Stride { dim: 0, bits, .. } => out.int(bits, 1, m),
        Op::Stride { dim, bits, elem } => {
            let at = out.byte_gep_k(AddrSpace::Device, tensor, stride_at(dim), m)?;
            let s = out.load(i32t, at, 4, m)?;
            let s = resize(out, s, bits, m)?;
            let ty = out.int_ty(bits, m)?;
            let size = out.int(bits, elem, m)?;
            out.bin(ty, BinOp::UDiv, s, size, m)
        }
    }
}

/// The `u32` field `v` as an integer of `bits` bits (zero-extended or truncated).
fn resize(out: &mut Out<'_>, v: Value, bits: u8, m: &mut Meter) -> Result<Value, Error> {
    let ty = out.int_ty(bits, m)?;
    match bits {
        32 => Ok(v),
        64 => out.cast(CastOp::ZExt, v, ty, m),
        _ => out.cast(CastOp::Trunc, v, ty, m),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fields of every dimension of the largest rank read sit where the suite's descriptors
    /// put them, inside the 256-byte descriptor and clear of one another.
    #[test]
    fn the_fields_are_the_measured_descriptors() {
        let extents: Vec<u64> = (0..MAX_RANK).map(extent_at).collect();
        assert_eq!(extents, [16, 20, 24, 28, 64, 68, 72, 76, 80, 84, 88, 92]);
        let strides: Vec<u64> = (1..MAX_RANK).map(stride_at).collect();
        assert_eq!(
            strides,
            [32, 36, 40, 112, 116, 120, 124, 128, 132, 136, 140]
        );
        let mut used: Vec<u64> = std::iter::once(field::DATA)
            .chain(extents)
            .chain(strides)
            .collect();
        used.sort_unstable();
        assert!(used.windows(2).all(|w| w[1] - w[0] >= 4), "{used:?}");
        assert!(used.iter().all(|&at| at + 4 <= 256));
    }

    /// The element types read are the six the suite's kernels state, by size; every other value
    /// is not read.
    #[test]
    fn element_types_read_are_the_measured_ones() {
        for (v, size) in [("0", 4), ("1", 2), ("2", 2), ("3", 1), ("6", 2), ("7", 4)] {
            assert_eq!(element_bytes(v.as_bytes()), Some(size), "{v}");
        }
        for v in ["4", "5", "8", "9", "", "00", "x"] {
            assert_eq!(element_bytes(v.as_bytes()), None, "{v}");
        }
    }
}
