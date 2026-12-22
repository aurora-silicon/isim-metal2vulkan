//! The matching table is generated from an inspected local compiler capture.
//! Metal and the ICD both verify their own inputs before a pipeline can run.
use super::*;
use metal2vulkan::device::FormatUsage;
use metal2vulkan::metal::{BlendFactor as B, BlendOperation, ColorWriteMask};

pub(super) struct Recipe {
    pub suffix: &'static str,
    vs: Hash256,
    fs: Hash256,
    vs_name: &'static str,
    fs_name: &'static str,
    colors: &'static str,
    layout: &'static str,
    samples: u32,
    triangle: bool,
    stencil: bool,
    pub buffers: &'static [(usize, u32)],
    pub masks: [(u32, u32); 2],
    pub bytes: u32,
}

pub(super) static ROWS: &[Recipe] = include!("recipes.rs");

pub(super) fn find(d: &RenderPipelineDescriptor) -> Option<usize> {
    let (StageSource::Function(v), Some(StageSource::Function(f))) = (&d.vertex, &d.fragment)
    else {
        return None;
    };
    let plain =
        |f: &FunctionDescriptor| StageSource::Function(FunctionDescriptor::new(f.function.clone()));
    let mut expected = RenderPipelineDescriptor::new(plain(v));
    expected.fragment = Some(plain(f));
    expected.input_primitive_topology = d.input_primitive_topology;
    expected.vertex_descriptor.clone_from(&d.vertex_descriptor);
    expected.color_attachments.clone_from(&d.color_attachments);
    expected.stencil_format = d.stencil_format;
    expected.raster_sample_count = d.raster_sample_count;
    if d != &expected || !matches!(d.stencil_format, None | Some(PixelFormat::Stencil8)) {
        return None;
    }
    let triangle = match d.input_primitive_topology {
        PrimitiveTopologyClass::Triangle => true,
        PrimitiveTopologyClass::Unspecified => false,
        _ => return None,
    };
    let colors = format!("{:?}", d.color_attachments);
    let layout = format!("{:?}", d.vertex_descriptor);
    ROWS.iter().position(|r| {
        &r.vs == v.function.library_content_hash()
            && &r.fs == f.function.library_content_hash()
            && r.vs_name == v.function.info().name
            && r.fs_name == f.function.info().name
            && r.samples == d.raster_sample_count
            && r.triangle == triangle
            && r.stencil == d.stencil_format.is_some()
            && r.colors == colors
            && r.layout == layout
    })
}

fn factor(f: B) -> Option<vk::BlendFactor> {
    Some(match f {
        B::Zero => vk::BlendFactor::ZERO,
        B::One => vk::BlendFactor::ONE,
        B::SourceColor => vk::BlendFactor::SRC_COLOR,
        B::OneMinusSourceColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        B::SourceAlpha => vk::BlendFactor::SRC_ALPHA,
        B::OneMinusSourceAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        B::DestinationColor => vk::BlendFactor::DST_COLOR,
        B::OneMinusDestinationColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        B::DestinationAlpha => vk::BlendFactor::DST_ALPHA,
        B::OneMinusDestinationAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        B::SourceAlphaSaturated => vk::BlendFactor::SRC_ALPHA_SATURATE,
        B::BlendColor => vk::BlendFactor::CONSTANT_COLOR,
        B::OneMinusBlendColor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        B::BlendAlpha => vk::BlendFactor::CONSTANT_ALPHA,
        B::OneMinusBlendAlpha => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        B::Source1Color => vk::BlendFactor::SRC1_COLOR,
        B::OneMinusSource1Color => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        B::Source1Alpha => vk::BlendFactor::SRC1_ALPHA,
        B::OneMinusSource1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        _ => return None,
    })
}

/// Metal's write mask (red 8, green 4, blue 2, alpha 1) as Vulkan components.
fn components(mask: ColorWriteMask) -> vk::ColorComponentFlags {
    let raw = mask.as_raw();
    [
        (8, vk::ColorComponentFlags::R),
        (4, vk::ColorComponentFlags::G),
        (2, vk::ColorComponentFlags::B),
        (1, vk::ColorComponentFlags::A),
    ]
    .into_iter()
    .filter(|(bit, _)| raw & bit != 0)
    .fold(vk::ColorComponentFlags::empty(), |a, (_, c)| a | c)
}

/// The Vulkan attachment format the translator states for `pf` under `usages`.
fn attachment(
    pf: PixelFormat,
    usages: &[FormatUsage],
    profile: &metal2vulkan::device::DeviceProfile,
) -> Option<vk::Format> {
    let usages = usages.iter().copied().collect();
    let mapping = metal2vulkan::metal::format::vk_format(pf, &usages, profile).ok()?;
    Some(vk::Format::from_raw(mapping.format.as_raw()))
}

fn operation(op: BlendOperation) -> Option<vk::BlendOp> {
    Some(match op {
        BlendOperation::Add => vk::BlendOp::ADD,
        BlendOperation::Subtract => vk::BlendOp::SUBTRACT,
        BlendOperation::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOperation::Min => vk::BlendOp::MIN,
        BlendOperation::Max => vk::BlendOp::MAX,
        _ => return None,
    })
}

pub(super) fn setup(
    buffers: &[(usize, u32)],
    d: &RenderPipelineDescriptor,
    profile: &metal2vulkan::device::DeviceProfile,
    fixed: &mut Fixed,
    bindings: &mut Vec<DrawBinding>,
) -> Option<()> {
    fixed.colors.clear();
    fixed.blends.clear();
    let ds = [FormatUsage::DepthStencilAttachment];
    fixed.depth = match d.depth_format {
        Some(pf) => attachment(pf, &ds, profile)?,
        None => vk::Format::UNDEFINED,
    };
    fixed.stencil = match d.stencil_format {
        Some(pf) => attachment(pf, &ds, profile)?,
        None => vk::Format::UNDEFINED,
    };
    // Apple compiled alpha to coverage and alpha to one into the fragment; the
    // driver links it only under the same state.
    fixed.alpha_to_coverage = d.alpha_to_coverage;
    fixed.alpha_to_one = d.alpha_to_one;
    // A vertex-only pipeline writes no colour, whatever its attachments.
    let writes = d.fragment.is_some();
    // Colours by Metal index up to the last present one, an absent one `UNDEFINED`, as the
    // pass lists its attachments and translated contents state theirs (`Fixed::colors`). An
    // absent one takes the first present one's blend state, as translated contents do
    // (`GraphicsState::color_blend_attachments`); the driver writes nothing to it.
    let used = (d.color_attachments.iter())
        .rposition(Option::is_some)
        .map_or(0, |i| i + 1);
    let present = d.color_attachments.iter().flatten().next();
    for slot in d.color_attachments.iter().take(used) {
        fixed.colors.push(match slot {
            Some(a) => {
                let mut usages = vec![FormatUsage::ColorAttachment];
                if a.blending_enabled {
                    usages.push(FormatUsage::ColorAttachmentBlend);
                }
                attachment(a.pixel_format, &usages, profile)?
            }
            None => vk::Format::UNDEFINED,
        });
        let a = slot.as_ref().or(present)?;
        fixed.blends.push(
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(match writes {
                    true => components(a.write_mask),
                    false => vk::ColorComponentFlags::empty(),
                })
                .blend_enable(a.blending_enabled)
                .color_blend_op(operation(a.rgb_blend_operation)?)
                .alpha_blend_op(operation(a.alpha_blend_operation)?)
                .src_color_blend_factor(factor(a.source_rgb_blend_factor)?)
                .dst_color_blend_factor(factor(a.destination_rgb_blend_factor)?)
                .src_alpha_blend_factor(factor(a.source_alpha_blend_factor)?)
                .dst_alpha_blend_factor(factor(a.destination_alpha_blend_factor)?),
        );
    }
    for (i, &(stage, index)) in buffers.iter().enumerate() {
        let binding = i as u32;
        let stride = match stage {
            0 => vertex_stride(d.vertex_descriptor.as_ref(), index),
            1 => BindingStride::FragmentConstants,
            2 => BindingStride::ObjectConstants,
            _ => return None,
        };
        // A stride set per bind is dynamic state, as a translated content's (`Fixed::strides`).
        fixed.strides |= matches!(stride, BindingStride::NativePerBind);
        bindings.push(DrawBinding {
            binding,
            index,
            stride,
        });
        fixed
            .bindings
            .push(vk::VertexInputBindingDescription::default().binding(binding));
    }
    Some(())
}

/// The stride of the native vertex function's buffer `index`: the bind's where the descriptor's
/// layout for it is `MTLBufferLayoutStrideDynamic` (Apple's fetch reads it from the AttributeStride
/// words the driver fills), else 0, a binding whose stride nothing reads.
fn vertex_stride(vd: Option<&metal2vulkan::pipeline::VertexDescriptor>, index: u32) -> BindingStride {
    match vd.and_then(|vd| vd.layouts.get(&index)) {
        Some(layout) if layout.stride.is_none() => BindingStride::NativePerBind,
        _ => BindingStride::Static(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::DrawKind;
    use metal2vulkan::pipeline::{VertexBufferLayoutDescriptor, VertexDescriptor};

    #[test]
    fn dynamic_layouts_bind_their_stride() {
        let mut vd = VertexDescriptor::new();
        vd.layouts.insert(0, VertexBufferLayoutDescriptor::new(None));
        vd.layouts.insert(2, VertexBufferLayoutDescriptor::new(Some(16)));
        assert!(matches!(vertex_stride(Some(&vd), 0), BindingStride::NativePerBind));
        assert!(matches!(vertex_stride(Some(&vd), 2), BindingStride::Static(0)));
        assert!(matches!(vertex_stride(Some(&vd), 5), BindingStride::Static(0)));
        assert!(matches!(vertex_stride(None, 0), BindingStride::Static(0)));
    }

    #[test]
    fn native_strides_fit_the_driver() {
        assert_eq!(crate::render::native_bind_stride(0).ok(), Some(0));
        assert_eq!(crate::render::native_bind_stride(20).ok(), Some(20));
        assert_eq!(crate::render::native_bind_stride(65535).ok(), Some(65535));
        for bound in [65536, u64::from(u32::MAX)] {
            assert!(matches!(
                crate::render::native_bind_stride(bound),
                Err(Error::Unsupported(Gap::Draw { kind: DrawKind::VertexStride }))
            ));
        }
    }
}
