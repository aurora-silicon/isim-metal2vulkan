//! [`Device::holds_texture_directly`](crate::Device::holds_texture_directly): the plan
//! `new_texture` makes, asked with nothing made, and whether it holds the pixel format in that
//! format's own Vulkan format, its sRGB sibling listed among its views where it has one.
//!
//! The lock, on the recorded profiles (no device; the format query and the view list, which the
//! profile alone decides): `moltenvk-m3`, whose Apple GPU samples ETC2 and EAC blocks, holds each
//! of the ten formats of `ShaderRead` usage directly, and none of `ShaderWrite` usage, which no
//! block format stores (the plan makes such a texture without a storage view, its writes refused
//! where they are bound); `lavapipe` holds none of them, and holds `BC1_RGBA` and `RGBA8Unorm`.
//! On a device, `tests/held_textures.rs` makes each format and usage the answer holds.
//!
//! The same plan lists a written texture's integer twin (`metal::format::written_view`): on
//! both profiles, a single-sample texture of a normalized format made with `ShaderRead | ShaderWrite` usage
//! and no `PixelFormatView` (as Apple's simulator driver makes the textures it decodes ETC2 and
//! EAC blocks into in a placement heap) lists its twin's Vulkan format among its image's views,
//! and one of `ShaderRead` usage alone does not; `tests/view.rs` makes the view on a device.

use super::{checked, form, formats, holds_directly, listed, vk};
use crate::{PixelFormat, TextureDescriptor, TextureType, TextureUsage};
use metal2vulkan::device::DeviceProfile;

/// The ETC2 and EAC formats.
const ETC: [PixelFormat; 10] = [
    PixelFormat::EACR11Unorm,
    PixelFormat::EACR11Snorm,
    PixelFormat::EACRG11Unorm,
    PixelFormat::EACRG11Snorm,
    PixelFormat::EACRGBA8,
    PixelFormat::EACRGBA8SRGB,
    PixelFormat::ETC2RGB8,
    PixelFormat::ETC2RGB8SRGB,
    PixelFormat::ETC2RGB8A1,
    PixelFormat::ETC2RGB8A1SRGB,
];

/// A 2D texture of `pf`, 8 x 8 texels, one level, made with `usage`.
fn descriptor(pf: PixelFormat, usage: TextureUsage) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 8, 8);
    d.usage = usage;
    d
}

/// The answer's parts the profile decides: `form`'s plan, with its view list.
fn profile_holds(profile: &DeviceProfile, pf: PixelFormat, usage: TextureUsage) -> bool {
    let d = descriptor(pf, usage);
    let (_, taken) = checked(&d).expect("a texture");
    (form(profile, &d, taken)).is_ok_and(|plan| {
        let extended = listed(profile, &d, taken, plan, true);
        holds_directly(&d, taken, &extended)
    })
}

#[test]
fn a_device_that_samples_etc2_holds_it_and_lavapipe_does_not() {
    let (_, apple) = super::listed_tests::profile("moltenvk-m3");
    let (_, lavapipe) = super::listed_tests::profile("lavapipe");
    let read = TextureUsage::SHADER_READ;
    for pf in ETC {
        assert!(profile_holds(&apple, pf, read), "moltenvk-m3: {pf:?} read");
        assert!(
            profile_holds(&apple, pf, read | TextureUsage::PIXEL_FORMAT_VIEW),
            "moltenvk-m3: {pf:?} read with views"
        );
        assert!(
            !profile_holds(&apple, pf, read | TextureUsage::SHADER_WRITE),
            "moltenvk-m3: {pf:?} written"
        );
        for usage in [read, read | TextureUsage::SHADER_WRITE] {
            assert!(
                !profile_holds(&lavapipe, pf, usage),
                "lavapipe: {pf:?} {usage:?}"
            );
        }
    }
    for pf in [PixelFormat::BC1RGBA, PixelFormat::RGBA8Unorm] {
        assert!(profile_holds(&lavapipe, pf, read), "lavapipe: {pf:?} read");
    }
}

/// The formats the image of `form`'s plan, with its view list, lists for its views.
fn view_list(profile: &DeviceProfile, pf: PixelFormat, usage: TextureUsage) -> Vec<vk::Format> {
    let d = descriptor(pf, usage);
    let (_, taken) = checked(&d).expect("a texture");
    let plan = form(profile, &d, taken).expect("a plan");
    listed(profile, &d, taken, plan, true).view_formats
}

#[test]
fn a_written_normalized_texture_lists_its_integer_twin() {
    let read = TextureUsage::SHADER_READ;
    let written = read | TextureUsage::SHADER_WRITE;
    for name in ["moltenvk-m3", "lavapipe"] {
        let (_, profile) = super::listed_tests::profile(name);
        for (pf, twin) in [
            (PixelFormat::RGBA8Unorm, PixelFormat::RGBA8Uint),
            (PixelFormat::RGBA8Snorm, PixelFormat::RGBA8Sint),
            (PixelFormat::R16Unorm, PixelFormat::R16Uint),
            (PixelFormat::R16Snorm, PixelFormat::R16Sint),
            (PixelFormat::RG16Unorm, PixelFormat::RG16Uint),
            (PixelFormat::RG16Snorm, PixelFormat::RG16Sint),
        ] {
            assert_eq!(formats::written_view(pf, written), Some(twin), "{pf:?}");
            assert_eq!(formats::written_view(pf, read), None, "{pf:?}");
            let format: vk::Format = (formats::direct_format(twin))
                .expect("a direct format")
                .into();
            let own: vk::Format = (formats::direct_format(pf))
                .expect("a direct format")
                .into();
            let list = view_list(&profile, pf, written);
            assert!(
                list.first() == Some(&own) && list.contains(&format),
                "{name}: {pf:?} written lists {twin:?}: {:?}",
                list.iter()
                    .map(|format| format.as_raw())
                    .collect::<Vec<_>>()
            );
            assert!(
                !view_list(&profile, pf, read).contains(&format),
                "{name}: {pf:?} read only lists no {twin:?}"
            );
        }
    }
}

/// An extra integer format disables AGX M5 multisample colour compression.
#[test]
fn multisample_targets_only_list_integer_twins_for_explicit_views() {
    for name in ["moltenvk-m3", "lavapipe"] {
        let (_, profile) = super::listed_tests::profile(name);
        for (pf, twin) in [
            (PixelFormat::RGBA8Unorm, PixelFormat::RGBA8Uint),
            (PixelFormat::RGBA8Snorm, PixelFormat::RGBA8Sint),
        ] {
            let format: vk::Format = formats::direct_format(twin).expect("a direct format").into();
            for explicit in [false, true] {
                let mut usage = TextureUsage::RENDER_TARGET
                    | TextureUsage::SHADER_READ
                    | TextureUsage::SHADER_WRITE;
                if explicit {
                    usage |= TextureUsage::PIXEL_FORMAT_VIEW;
                }
                let mut d = descriptor(pf, usage);
                d.texture_type = TextureType::Type2DMultisample;
                for samples in [2, 4] {
                    d.sample_count = samples;
                    let (_, taken) = checked(&d).expect("a multisample target");
                    let plan = form(&profile, &d, taken).expect("a plan");
                    let views = listed(&profile, &d, taken, plan, true).view_formats;
                    assert_eq!(
                        views.contains(&format), explicit,
                        "{name}: {pf:?} {samples}x explicit={explicit}"
                    );
                }
            }
        }
    }
}
