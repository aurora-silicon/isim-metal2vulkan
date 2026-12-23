//! applegpu-nt numbers a stage's bound resources densely, in ascending
//! Metal slot order. Each draw publishes their existing set-1 resource IDs,
//! vertex textures, vertex samplers, fragment textures, fragment samplers:
//! 8 bytes each while there are at most [`WIDE`]. Past that a texture
//! publishes its low word (the index the driver reads), 4 bytes, and a
//! sampler stays whole, since the driver applies its high word, the
//! `SamplerWord`; up to [`WORDS`] resources. The driver derives the same
//! places from the same masks (`isim_push_offset()` in `hk_cmd_buffer.c`).
//! It appends the compiler's constexpr samplers after the bound ones.
//!
//! A pair's dense buffers past the [`VERTEX_BINDINGS`] vertex bindings, up to
//! Metal's 31 per stage, are pushed after the resource IDs: each one's address
//! word ([`FieldValue::BufferAddress`], at a multiple of 4) at the next multiple
//! of 8, 8 bytes each, where the driver reads it (`isim_pushed_buffer_offset()`).
use super::{Access, DrawPlace, Draws, FRAGMENT, FieldValue, TextureUsage, VERTEX};
use crate::encoder::SAMPLER_SLOTS;

type Masks = [(u32, u32); 2];

/// Resources published as whole 8-byte IDs, within Vulkan's 128-byte floor.
const WIDE: usize = 16;
/// Resources published at all: Metal's 31 textures (4-byte low words) and 16
/// samplers (whole IDs) of a stage fit the native driver's 256-byte window.
const WORDS: usize = 64;
/// Dense buffers bound as Vulkan vertex bindings (AGX_MAX_VBUFS): a pair's
/// first ones. The driver's `ISIM_MAX_BUFFERS`.
pub(super) const VERTEX_BINDINGS: usize = 32;

fn slots(mut mask: u32) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let slot = mask.trailing_zeros();
        mask &= mask - 1;
        Some(slot)
    })
}

/// What [`fields`] finds: each field's place, push offset and value, and the push bytes they take.
type Fields = (Vec<(DrawPlace, usize, FieldValue)>, u32);

/// The fields and the push bytes they take in a `window` of push bytes. A
/// 4-byte texture field is written as its whole ID in ascending order, so its
/// high word lands under the next ID's low word, or past the fields. The
/// `pushed` buffers' addresses follow, from the next multiple of 8.
fn fields(masks: Masks, pushed: &[(usize, u32)], window: u32) -> Option<Fields> {
    let mut values = Vec::new();
    for (table, (textures, samplers)) in [VERTEX, FRAGMENT].into_iter().zip(masks) {
        if samplers >> SAMPLER_SLOTS != 0 {
            return None;
        }
        let images = slots(textures).map(move |slot| (table, FieldValue::TextureId(slot)));
        let states = slots(samplers).map(move |slot| (table, FieldValue::SamplerId(slot)));
        values.extend(images.chain(states));
    }
    if values.len() > WORDS {
        return None;
    }
    let step = if values.len() <= WIDE { 8 } else { 4 };
    let (mut next, mut len) = (0_usize, 0_usize);
    let mut list = Vec::with_capacity(values.len());
    for (table, value) in values {
        list.push((DrawPlace::Push(next as u32), table, value));
        // The last ID is written whole.
        len = next + 8;
        next += if matches!(value, FieldValue::TextureId(_)) { step } else { 8 };
    }
    if !pushed.is_empty() {
        len = len.next_multiple_of(8);
    }
    for &(table, slot) in pushed {
        let value = FieldValue::BufferAddress { slot, mask: 3 };
        list.push((DrawPlace::Push(len as u32), table, value));
        len += 8;
    }
    (len <= window as usize).then_some((list, len as u32))
}

/// Use the ordinary draw's resource lifetimes, attachment feedback views,
/// hazard tracking and per-bind invalidation. Vertex buffers are separate; a
/// pushed buffer (`pushed`: table and Metal slot) is read as they are.
/// `first` is the table of the stage before the fragment one: `VERTEX`, or a
/// mesh content's `MESH`, whose resources the driver reads as its first
/// stage's. The fragment function writes its texture slots in `written`
/// (`Pair::writes_textures`); whether it reads them as well is not known.
pub(super) fn bind(
    draws: &mut Draws,
    masks: Masks,
    written: u32,
    pushed: &[(usize, u32)],
    window: u32,
    first: usize,
) -> Option<()> {
    if !draws.fields.is_empty() || draws.push_len != 0 || draws.blocks.iter().any(Option::is_some) {
        return None;
    }
    let (mut list, len) = fields(masks, pushed, window)?;
    for (_, table, _) in &mut list {
        if *table == VERTEX {
            *table = first;
        }
    }
    (draws.fields, draws.push_len) = (list, len);
    for &(_, table, field) in &draws.fields {
        match field {
            FieldValue::TextureId(slot) => {
                let (access, usage) = match table == FRAGMENT && written >> slot & 1 == 1 {
                    true => (Access::ReadWrite, TextureUsage::SHADER_WRITE),
                    false => (Access::Read, TextureUsage::SHADER_READ),
                };
                draws.textures.push((table, slot, access));
                draws.usages.push((table, slot, usage));
            }
            FieldValue::BufferAddress { slot, .. } => draws.buffers.push((table, slot, Access::Read)),
            _ => {}
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_xgc_texture_and_sampler_offsets() {
        let (list, len) = fields([(0, 0), (0x7ff9, 3)], &[], 128).unwrap();
        assert_eq!((list.len(), len), (15, 120));
        for (i, &(place, table, field)) in list.iter().enumerate() {
            assert_eq!(table, FRAGMENT);
            assert!(matches!(place, DrawPlace::Push(offset) if offset == 8 * i as u32));
            match (i, field) {
                (0, FieldValue::TextureId(0)) => (),
                (1..=12, FieldValue::TextureId(slot)) => assert_eq!(slot, i as u32 + 2),
                (13..=14, FieldValue::SamplerId(slot)) => assert_eq!(slot, i as u32 - 13),
                _ => panic!("unexpected Xgc resource"),
            }
        }
    }

    #[test]
    fn a_written_texture_is_the_fragment_functions() {
        let mut draws = crate::tests::indirect::draws(Vec::new());
        draws.push_len = 0;
        // Slots 1 and 3 of both stages; the fragment function writes 3, and 5, which it does not name.
        bind(&mut draws, [(0b1010, 0), (0b1010, 0)], 0b10_1000, &[], 128, VERTEX).unwrap();
        assert_eq!(
            draws.textures,
            [
                (VERTEX, 1, Access::Read),
                (VERTEX, 3, Access::Read),
                (FRAGMENT, 1, Access::Read),
                (FRAGMENT, 3, Access::ReadWrite),
            ]
        );
        // A texture made to be written alone is one it may write.
        let asked: Vec<_> = draws.usages.iter().map(|&(_, _, usage)| usage).collect();
        let (read, write) = (TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE);
        assert_eq!(asked, [read, read, read, write]);
    }

    #[test]
    fn stages_do_not_alias() {
        let (list, _) = fields([(2, 1), (2, 1)], &[], 128).unwrap();
        assert!(matches!(
            list[..],
            [
                (DrawPlace::Push(0), VERTEX, FieldValue::TextureId(1)),
                (DrawPlace::Push(8), VERTEX, FieldValue::SamplerId(0)),
                (DrawPlace::Push(16), FRAGMENT, FieldValue::TextureId(1)),
                (DrawPlace::Push(24), FRAGMENT, FieldValue::SamplerId(0))
            ]
        ));
        assert!(fields([(0, 0), (0, 1 << 16)], &[], 256).is_none());
        assert_eq!(fields([(0, 0), (0, 0)], &[], 128).map(|(list, len)| (list.len(), len)), Some((0, 0)));
    }

    #[test]
    fn pushed_buffers_follow_the_resource_ids() {
        // Metal's 31 buffers in each stage: 30 of the fragment's are pushed.
        let pushed: Vec<_> = (1..31).map(|slot| (FRAGMENT, slot)).collect();
        let (list, len) = fields([(0, 0), (0, 0)], &pushed, 256).unwrap();
        assert_eq!((list.len(), len), (30, 240));
        for (i, &(place, table, field)) in list.iter().enumerate() {
            assert_eq!(table, FRAGMENT);
            assert!(matches!(place, DrawPlace::Push(at) if at == 8 * i as u32));
            assert!(matches!(field, FieldValue::BufferAddress { slot, mask: 3 } if slot == i as u32 + 1));
        }
        // After a 4-byte texture word, from the next multiple of 8.
        let textures = (0x1ffff, 0);
        let (list, len) = fields([textures, (0, 0)], &pushed[..2], 256).unwrap();
        assert_eq!((list.len(), len), (19, 88));
        assert!(matches!(list[16], (DrawPlace::Push(64), VERTEX, FieldValue::TextureId(16))));
        assert!(matches!(list[17], (DrawPlace::Push(72), FRAGMENT, FieldValue::BufferAddress { slot: 1, .. })));
        assert!(matches!(list[18], (DrawPlace::Push(80), FRAGMENT, FieldValue::BufferAddress { slot: 2, .. })));
        // Past the window: refused.
        assert!(fields([(0x7, 0), (0, 0)], &pushed, 256).is_none());
        assert!(fields([(0x3, 0), (0, 0)], &pushed, 256).is_some());
        assert!(fields([(0, 0), (0, 0)], &pushed, 128).is_none());
    }

    #[test]
    fn metal_limits_take_texture_low_words() {
        // 17 resources: textures in 4-byte steps, the last ID's high word past them.
        let (list, len) = fields([(0xffff, 0), (1, 0)], &[], 128).unwrap();
        assert_eq!((list.len(), len), (17, 72));
        assert!(matches!(list[16], (DrawPlace::Push(64), FRAGMENT, FieldValue::TextureId(0))));
        // A stage at Metal's limits: samplers stay whole after the textures.
        let (list, len) = fields([(0, 0), (0x7fff_ffff, 0xffff)], &[], 256).unwrap();
        assert_eq!((list.len(), len), (47, 252));
        assert!(matches!(list[30], (DrawPlace::Push(120), FRAGMENT, FieldValue::TextureId(30))));
        assert!(matches!(list[31], (DrawPlace::Push(124), FRAGMENT, FieldValue::SamplerId(0))));
        assert!(matches!(list[46], (DrawPlace::Push(244), FRAGMENT, FieldValue::SamplerId(15))));
        // A vertex texture and sampler, then the fragment's.
        let (list, len) = fields([(1, 1), (0xffff, 0x7)], &[], 256).unwrap();
        assert_eq!((list.len(), len), (21, 100));
        assert!(matches!(list[1], (DrawPlace::Push(4), VERTEX, FieldValue::SamplerId(0))));
        assert!(matches!(list[2], (DrawPlace::Push(12), FRAGMENT, FieldValue::TextureId(0))));
        assert!(matches!(list[18], (DrawPlace::Push(76), FRAGMENT, FieldValue::SamplerId(0))));
        // Past the window, or past 64 resources: refused.
        assert!(fields([(1, 1), (0x7fff_ffff, 0xffff)], &[], 256).is_none());
        assert!(fields([(0, 0), (0x7fff_ffff, 0xffff)], &[], 128).is_none());
        assert!(fields([(0x7fff_ffff, 0xffff), (0x7fff_ffff, 0xffff)], &[], 256).is_none());
    }
}
