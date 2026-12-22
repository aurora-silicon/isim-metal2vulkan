//! [`Device::holds_texture_directly`](crate::Device::holds_texture_directly) on a device, under a
//! device cfg on every device of the cfg's kind and under the validation layer: each format and
//! usage the answer holds is made by `new_texture`, as an image of the format's own Vulkan format,
//! so the answer and the make are one plan (`texture::holds_directly`). The formats are the ETC2
//! and EAC ones and four others; on lavapipe, which holds no ETC2 or EAC block, the others answer.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::texture::TextureObject;
    use crate::{
        Device, DeviceOptions, IndexClass, PixelFormat, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan::metal::format as formats;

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

    /// The first of the texture indices the test grants, one a texture it makes.
    const FIRST: u32 = 4096;

    /// Each format and usage the answer holds is made, as an image of the format's own Vulkan
    /// format. Every usage asked reaches shaders, so each texture takes an index.
    #[test]
    fn every_device_makes_what_it_answers_it_holds() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(
            !devices.is_empty(),
            "the loader lists no device of this cfg's kind"
        );
        let others = [
            PixelFormat::BC1RGBA,
            PixelFormat::RGBA8Unorm,
            PixelFormat::RGBA8UnormSRGB,
            PixelFormat::R16Unorm,
        ];
        let read = TextureUsage::SHADER_READ;
        let usages = [
            read,
            read | TextureUsage::PIXEL_FORMAT_VIEW,
            read | TextureUsage::SHADER_WRITE,
            TextureUsage::SHADER_WRITE,
            read | TextureUsage::RENDER_TARGET,
        ];
        for (name, physical) in devices {
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _granted = device
                .grant_indices(IndexClass::Texture, FIRST, 128)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut held = 0;
            let mut asked = 0;
            for (pf, usage) in ETC
                .into_iter()
                .chain(others)
                .flat_map(|pf| usages.map(|usage| (pf, usage)))
            {
                asked += 1;
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 8, 8);
                d.usage = usage;
                if !device.holds_texture_directly(&d) {
                    continue;
                }
                let texture = device
                    .new_texture(&d, Some(FIRST + held))
                    .unwrap_or_else(|error| panic!("{name}: {pf:?} {usage:?}: held, then {error}"));
                let own = formats::direct_format(pf).map(ash::vk::Format::from);
                assert!(
                    own == Some(texture.image_format()),
                    "{name}: {pf:?} {usage:?}: made in {:?}, not {:?}",
                    texture.image_format().as_raw(),
                    own.map(|format| format.as_raw())
                );
                held += 1;
            }
            assert!(held > 0, "{name}: holds nothing");
            println!("{name}: {held} of {asked} formats and usages held directly, each made so");
        }
    }
}
