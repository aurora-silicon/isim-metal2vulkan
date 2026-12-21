//! Fragment output to XR attachments (`LoweringInputs::extended_unorm_colors`). Both
//! `BGR10_XR` formats use `A2B10G10R10_UNORM_PACK32`. `BGRA10_XR` uses `R16G16B16A16_UNORM`,
//! each code in the top ten bits of its field. Both layouts put blue in Vulkan's red lane.
//!
//! `RGB10A8_2P_XR10` uses `A2R10G10B10_UNORM_PACK32` with RGB in order, or, on a device that
//! renders no such format, `A2B10G10R10_UNORM_PACK32` with red and blue exchanged
//! (`ExtendedUnormColor::exchanged`). Its two alpha
//! bits are zero. Its alpha lane holds the clamped source alpha where Vulkan
//! blends there, read by the blend's `SRC_ALPHA` factors (`pipeline::extended_blend`) with the
//! bits blended to zeros. Under the fixed multiply ([`plane_multiply`]) the function writes the clamped
//! mask's complement in red, green and blue and XR black's code over the field's maximum in that
//! lane, which the blend's `SRC_ALPHA` reads.
//! Its alpha plane, a color attachment of its own
//! (`ExtendedUnormColor::plane`), takes an output of its own beside it ([`plane_value`]): the
//! alpha's byte (the output rounded to `half`, clamped to `[0, 1]`, a NaN 0, `RoundHalfEven(a *
//! 255)`) over 255, or under a blend of the alpha other than one and zero, added, the clamped
//! alpha, which Vulkan blends natively, in every lane.
//!
//! The function writes each such output through a `float` variable of four components ([`plan`],
//! [`encode`]). Unblended, each channel is the code Metal stores for the output (a `float` output
//! rounded to `half` first, nearest even, then encoded as a kernel write encodes it,
//! `arith::extended_range::write_codes`) as its field's value, over the field's maximum
//! (`metal::format::extended_unorm_field`: a little above the code, which a device's conversion
//! to the UNORM field stores as that code), `BGRA10_XR`'s low six bits zero; `BGR10_XR`'s alpha is
//! 1, its two alpha bits ones, as Metal writes them.
//!
//! `BGR10_XR_sRGB` blends in linear light ([`linear_blend`]). When needed the
//! destination is a decoded color fetch. The input clamp ends at code 1022, but
//! the blend's result can reach code 1023 at the signed sRGB store.
//!
//! Where Vulkan's blend cannot give a linear format's blend (not at all, or only through a second
//! output a device without dual-source blending cannot read), the function blends in the shader
//! over an in-place read of the attachment ([`InPlaceBlend`]).
//!
//! Where the pipeline blends there, the output is first clamped as Metal's blend clamps its source
//! (measured, an Apple M3 Max under macOS 27.0.1): each color channel to the values of codes 0 and
//! 1022, a NaN to code 0's, and alpha to `[0, 1]`, a NaN to 0. Under a blend that stores the
//! source as it is (one and zero, added) the function writes the clamped output's codes as an
//! unblended one does, which Metal's store is. For other blends on a linear attachment,
//! it writes the value `X` that makes
//! Vulkan's blend of the codes, with a source factor of one, Metal's blend of the values
//! (`pipeline::extended_blend`): with `r = 510 / m` and `c = 384 / m`, `X = Fs v r + (1 - Fd) c`
//! under an addition, `Fs v r + (1 + Fd) c` under a subtraction, and `v r + c` under a minimum or a
//! maximum, `Fs` and `Fd` Metal's factors' values from the clamped output; `BGR10_XR`'s alpha is 1,
//! but where the blend's factors read the source's alpha from this output
//! (`pipeline::extended_blend::lane_alpha`), which holds the clamped output's alpha there, and the
//! blend's alpha factors of zero store its two alpha bits as zeros.

use crate::device::requirements::VkFeature;
use crate::error::{Error, Feature, FormatCause, Unsupported};
use crate::lower::arith::extended_range::{per_lane_f, write_codes};
use crate::lower::arith::narrow;
use crate::lower::arith::{FloatFmt, Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::lower::texture::extended_unorm::Fields;
use crate::metal::format::{extended_unorm_field, ExtendedRange};
use crate::metal::{BlendFactor, BlendOperation, PixelFormat};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::extended_blend::{
    covered, covered_on, lane_alpha, notes, plane_multiply, shader_blend,
    shader_blend_needs_dst_alpha, shader_blend_supported, ShaderBlend,
};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::lower_inputs::{ExtendedUnormBlend, ExtendedUnormColor};
use crate::pipeline::stage_io::{IoNumeric, IoType};
use crate::pipeline::sym::{SampledType, Stage};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, Type};

/// Plan for a color attachment (`RGB10A8_2P_XR10`, `BGR10_XR` or `BGRA10_XR`) whose blend is
/// computed in the fragment shader over an in-place read of the attachment because fixed-function
/// Vulkan blending does not cover it (`pipeline::extended_blend::shader_blend_supported`): through
/// its input attachment, or its coherent tile image ([`plan_in_place_blend`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InPlaceBlend {
    /// Fields of the attachment's color plane (`Fields::Ten`).
    pub(super) fields: Fields,
    /// When the RGB blend factors read destination alpha from `RGB10A8_2P_XR10`'s second plane,
    /// the alpha plane's Vulkan input attachment index (`VariantKey::input_attachments`).
    pub(super) plane_input: Option<u32>,
}

/// The color plane of `RGB10A8_2P_XR10` uses linear `BGR10_XR` codes.
const PLANE_CODES: ExtendedRange = ExtendedRange::Bgr10 { srgb: false };

/// Plan output `f` (dual-source `index`) of a fragment function to color attachment `color`: where
/// `LoweringInputs::extended_unorm_colors` lists the attachment and the output is a first output
/// of `float` or `half`, record the attachment on the interface
/// (`StageIo::extended_unorm_colors`) and the encode each return stores, and give the type the
/// output variable is declared with, four `float`s. `None` where the output is stored as it is:
/// another attachment's, a second output, or an integer output (link refuses its pipeline).
pub(super) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    index: u32,
    f: Form,
) -> Result<Option<IoType>, Error> {
    if cx.stage != Stage::Fragment || index != 0 {
        return Ok(None);
    }
    let Some(e) = cx.inputs.extended_unorm_colors.get(&color).copied() else {
        return Ok(None);
    };
    let Some(fmt) = f.float_fmt() else {
        return Ok(None);
    };
    if !matches!(fmt, FloatFmt::F32 | FloatFmt::Half) {
        return Err(Unsupported::not_implemented(Feature::Format).into());
    }
    if e.pixel_format == PixelFormat::BGR10XRSRGB {
        cx.precision.insert(PrecisionNote::DevicePackConversion);
    }
    if let Some(b) = e.blend {
        let pf = e.pixel_format;
        if let Some(blend) = shader_blend(pf, &b) {
            if blend == ShaderBlend::Fetch {
                crate::lower::fragment::plan_fetch(cx, color, f, (false, None))?;
                cx.precision.insert(PrecisionNote::ExtendedRangeFetch);
            }
            cx.precision.insert(PrecisionNote::ExtendedRangeBlend);
        } else if covered_on(pf, &b, cx.profile) {
            cx.precision.extend(notes(pf, &b));
        } else if plane_multiply(pf, &b)
            && !cx.inputs.multisampled
            && !can_read_color_in_place(cx, color)
        {
            // A bare pass or a slot beyond the in-place inputs still has fixed-function multiply.
            cx.precision.extend(notes(pf, &b));
        } else if shader_blend_supported(pf, &b, cx.profile) {
            match plan_in_place_blend(cx, color, e, &b) {
                Ok(()) => {}
                // Covered but for the device's dual-source blending: Vulkan's blend, which link
                // refuses naming `DualSourceBlending`, as without the shader's.
                Err(_) if covered(pf, &b, cx.profile) => cx.precision.extend(notes(pf, &b)),
                Err(err) => return Err(err),
            }
        } else if covered(pf, &b, cx.profile) {
            cx.precision.extend(notes(pf, &b));
        } else {
            return Err(refused_blend(e));
        }
    }
    let sp = &mut cx.families.stage_io;
    sp.interface.extended_unorm_colors.insert(color, e);
    sp.extended_unorm.insert(color, e);
    Ok(Some(IoType {
        numeric: IoNumeric::Float,
        components: 4,
        source_bits: 32,
        bfloat: false,
    }))
}

fn can_read_color_in_place(cx: &SelectCx<'_>, color: u32) -> bool {
    let tile_image = cx.inputs.tile_image_attachments;
    if tile_image
        && !cx
            .profile
            .fields()
            .enabled
            .features
            .contains(&VkFeature::ShaderTileImageColorReadAccess)
    {
        return false;
    }
    !cx.inputs.arrayed_fetches.contains(&color)
        && cx.inputs.input_attachments.get(&color) == Some(&SampledType::Float)
}

fn refused_blend(e: ExtendedUnormColor) -> Error {
    match e.plane {
        Some(_) => Unsupported::format_use(FormatCause::TwoPlaneBlend),
        None => Unsupported::not_implemented(Feature::Format),
    }
    .into()
}

/// Plan a shader-emulated RGB blend for color attachment `color` (`RGB10A8_2P_XR10` or
/// `BGR10_XR`) through subpass inputs or coherent tile images.
///
/// Subpass inputs read in primitive order within a draw only with
/// `VK_EXT_rasterization_order_attachment_access`. Without it the function records
/// `PrecisionNote::UnorderedFetchWithinDraw`, as a color fetch does, and the consumer orders the
/// reads between draws by a barrier, and within a draw where it can split it into triangles.
///
/// Retains the pipeline refusal where a destination plane the blend uses cannot be read in place
/// (feedback-loop / dynamic-rendering paths, `bare` passes without input attachments, tile images
/// without coherent color reads, arrayed fetches, or planes past `IN_PLACE_COLORS`).
fn plan_in_place_blend(
    cx: &mut SelectCx<'_>,
    color: u32,
    e: ExtendedUnormColor,
    b: &ExtendedUnormBlend,
) -> Result<(), Error> {
    let Some(fields) = Fields::of(e.pixel_format) else {
        return Err(cx.invariant("an extended-range color whose fields are not known"));
    };
    if e.plane.is_some() && cx.inputs.multisampled {
        return Err(Unsupported::format_use(FormatCause::TwoPlaneSamples).into());
    }
    let features = &cx.profile.fields().enabled.features;
    let tile_image = cx.inputs.tile_image_attachments;
    if tile_image && !features.contains(&VkFeature::ShaderTileImageColorReadAccess) {
        return Err(refused_blend(e));
    }
    let unordered =
        !tile_image && !features.contains(&VkFeature::RasterizationOrderColorAttachmentAccess);
    if cx.inputs.arrayed_fetches.contains(&color)
        || cx.inputs.input_attachments.get(&color) != Some(&SampledType::Float)
    {
        return Err(refused_blend(e));
    }
    let needs_alpha = e.plane.is_some() && shader_blend_needs_dst_alpha(b);
    let plane_input = if needs_alpha {
        let Some(slot) = e
            .plane
            .filter(|slot| cx.inputs.input_attachments.get(slot) == Some(&SampledType::Float))
        else {
            return Err(refused_blend(e));
        };
        Some(slot)
    } else {
        None
    };
    cx.families
        .fragment
        .inputs
        .insert(color, SampledType::Float);
    if let Some(slot) = plane_input {
        cx.families.fragment.inputs.insert(slot, SampledType::Float);
    }
    // The blend reads the raw texel (`encode`) and exchanges red and blue back itself.
    cx.families
        .fragment
        .in_place_colors
        .insert(color, crate::lower::fragment::InPlaceSwizzle::Identity);
    cx.facts.insert(RuntimeFact::FramebufferFetch { color });
    crate::lower::fragment::fetch::plan_sample(cx)?;
    cx.precision.insert(PrecisionNote::ExtendedRangeFetch);
    cx.precision.insert(PrecisionNote::ExtendedRangeBlend);
    if unordered {
        cx.precision.insert(PrecisionNote::UnorderedFetchWithinDraw);
    }
    cx.families.stage_io.extended_unorm_shader_blends.insert(
        color,
        InPlaceBlend {
            fields,
            plane_input,
        },
    );
    Ok(())
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to
/// the attachment `e`, in its image's channels (the module docs).
pub(super) fn encode(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    e: ExtendedUnormColor,
    f: Form,
    x: Value,
) -> BResult<Value> {
    let four = e.pixel_format == PixelFormat::BGRA10XR;
    let (scale, max, offset) = extended_unorm_field(four);
    // The code's maximum: 1023, or a 16-bit field's 65535 over the 64 its six low bits count.
    let m = f64::from(max) / f64::from(scale);
    let codes_form = ExtendedRange::of_codes(e.pixel_format).unwrap_or(PLANE_CODES);
    let v = super::extended_color::held(fb, codes_form, f, x)?;
    let v = match e.blend {
        Some(_) => clamped(cx, fb, codes_form, v)?,
        None => v,
    };
    // The image holds Metal's red and blue exchanged: `BGR10_XR`'s and `BGRA10_XR`'s own holding,
    // and `RGB10A8_2P_XR10`'s color plane in its fallback (`ExtendedUnormColor::exchanged`).
    let exchanged = ExtendedRange::of_codes(e.pixel_format).is_some() || e.exchanged;
    if let Some(sb) = cx
        .plan
        .families
        .stage_io
        .extended_unorm_shader_blends
        .get(&color)
        .copied()
    {
        let Some(b) = e.blend else {
            return Err(cx.fail("shader-emulated extended blend without blend state"));
        };
        let raw_dst = crate::lower::fragment::input::texel(cx, fb, color)?;
        let dst = crate::lower::texture::extended_unorm::fetched(fb, sb.fields, raw_dst)?;
        // The destination in Metal's order, as the source is.
        let dst = match exchanged {
            true => fb.vector_shuffle(dst, dst, &[2, 1, 0, 3])?,
            false => dst,
        };
        let dst = match sb.plane_input {
            Some(slot) => {
                let byte = crate::lower::fragment::input::texel(cx, fb, slot)?;
                let half = Form {
                    held: Held::Float(FloatFmt::Half),
                    lanes: 4,
                };
                let byte = narrow::round(fb, half, byte)?;
                fb.vector_shuffle(dst, byte, &[0, 1, 2, 4])?
            }
            None => dst,
        };
        let dst = clamped(cx, fb, codes_form, dst)?;
        let result = blend_rgb(fb, b, v, dst)?;
        // `BGRA10_XR` stores its alpha: Metal's alpha equation over lane 3, whose color factors
        // read the alphas there (an alpha term's source color is the source's alpha), and whose
        // `SourceAlphaSaturated` factor is 1 (Metal's alpha-lane rule).
        let result = match four {
            true => {
                let alpha_factor = |f| match f {
                    BlendFactor::SourceAlphaSaturated => BlendFactor::One,
                    other => other,
                };
                let equation = (
                    b.alpha_operation,
                    alpha_factor(b.source_alpha),
                    alpha_factor(b.destination_alpha),
                );
                let alpha = blend_equation(fb, equation, v, dst)?;
                fb.vector_shuffle(result, alpha, &[0, 1, 2, 7])?
            }
            false => result,
        };
        let codes = write_codes(fb, codes_form, result)?;
        let ft = vec4(fb)?;
        let codes = fb.convert(ConvOp::ConvertUToF, codes, ft)?;
        let scale = per_lane_f(fb, [scale; 4])?;
        let offset = per_lane_f(fb, [offset; 4])?;
        let fields = fb.binary(BinOp::FMul, codes, scale)?;
        let fields = fb.binary(BinOp::FAdd, fields, offset)?;
        let k = per_lane_f(fb, [1.0 / max; 4])?;
        let fractions = fb.binary(BinOp::FMul, fields, k)?;
        if four {
            return fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3]);
        }
        // Back to the image's order where it holds red and blue exchanged.
        let fractions = match exchanged {
            true => fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3])?,
            false => fractions,
        };
        let alpha_val = match e.plane.is_some() {
            true => per_lane_f(fb, [0.0; 4])?,
            false => per_lane_f(fb, [1.0; 4])?,
        };
        return fb.vector_shuffle(fractions, alpha_val, &[0, 1, 2, 7]);
    }
    if e.blend.is_some_and(|b| plane_multiply(e.pixel_format, &b)) {
        let one = per_lane_f(fb, [1.0; 4])?;
        let inv = fb.binary(BinOp::FSub, one, v)?;
        // The multiply's factors, per channel, in the image's order (`ExtendedUnormColor::exchanged`).
        let inv = match e.exchanged {
            true => fb.vector_shuffle(inv, inv, &[2, 1, 0, 3])?,
            false => inv,
        };
        let black = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
        return fb.vector_shuffle(inv, black, &[0, 1, 2, 7]);
    }
    let shader = e.blend.and_then(|b| shader_blend(e.pixel_format, &b));
    let v = match (e.blend, shader) {
        (Some(b), Some(blend)) => {
            let dst = match blend {
                ShaderBlend::Source => per_lane_f(fb, [0.0; 4])?,
                ShaderBlend::Fetch => {
                    use crate::lower::texture::extended_unorm::fetched;
                    let texel = crate::lower::fragment::input_texel(cx, fb, color)?;
                    fetched(fb, Fields::TenSrgb, texel)?
                }
            };
            // `write_codes` clamps the stored result to the full ten-bit range.
            linear_blend(cx, fb, &b, v, dst)?
        }
        _ => v,
    };
    let blended = shader.is_none() && e.blend.is_some_and(|b| !b.stores_source(e.pixel_format));
    let fractions = match e.blend {
        Some(b) if blended => {
            let color = corrected(
                fb,
                b.source_rgb,
                b.destination_rgb,
                b.rgb_operation,
                false,
                v,
                m,
            )?;
            let alpha = corrected(
                fb,
                b.source_alpha,
                b.destination_alpha,
                b.alpha_operation,
                true,
                v,
                m,
            )?;
            fb.vector_shuffle(color, alpha, &[0, 1, 2, 7])?
        }
        _ => {
            let codes = write_codes(fb, codes_form, v)?;
            let ft = vec4(fb)?;
            let codes = fb.convert(ConvOp::ConvertUToF, codes, ft)?;
            let scale = per_lane_f(fb, [scale; 4])?;
            let offset = per_lane_f(fb, [offset; 4])?;
            let fields = fb.binary(BinOp::FMul, codes, scale)?;
            let fields = fb.binary(BinOp::FAdd, fields, offset)?;
            let k = per_lane_f(fb, [1.0 / max; 4])?;
            fb.binary(BinOp::FMul, fields, k)?
        }
    };
    if four {
        return fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3]);
    }
    // `RGB10A8_2P_XR10`'s color plane in its fallback, red and blue exchanged
    // (`ExtendedUnormColor::exchanged`).
    let fractions = match e.exchanged {
        true => fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3])?,
        false => fractions,
    };
    // `RGB10A8_2P_XR10`'s color plane: its alpha bits zeros, or under Vulkan's blend the clamped
    // source alpha, which the blend's factors read and its alpha factors of zero store as zeros.
    if e.plane.is_some() {
        return match blended {
            true => fb.vector_shuffle(fractions, v, &[0, 1, 2, 7]),
            false => {
                let zero = per_lane_f(fb, [0.0; 4])?;
                fb.vector_shuffle(fractions, zero, &[0, 1, 2, 7])
            }
        };
    }
    // `BGR10_XR`, blue in the image's red lane: the clamped source alpha where the blend's factors
    // read it here, which its alpha factors of zero store as zeros; elsewhere 1, its two alpha bits
    // ones.
    if blended && e.blend.is_some_and(|b| lane_alpha(e.pixel_format, &b)) {
        return fb.vector_shuffle(fractions, v, &[2, 1, 0, 7]);
    }
    let one = per_lane_f(fb, [1.0; 4])?;
    fb.vector_shuffle(fractions, one, &[2, 1, 0, 7])
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to the
/// alpha plane of the `RGB10A8_2P_XR10` attachment `e` (the module docs): the alpha's byte over
/// 255 in every lane, or under a blend of the alpha other than one and zero, added, the alpha
/// clamped as Metal's blend clamps its source.
pub(super) fn plane_value(
    fb: &mut FunctionBuilder<'_>,
    e: ExtendedUnormColor,
    f: Form,
    x: Value,
) -> BResult<Value> {
    let v = super::extended_color::held(fb, PLANE_CODES, f, x)?;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let a = fb.glsl(GlslOp::NClamp, &[a, zero, one])?;
    if e.blend.is_some_and(|b| !b.stores_alpha()) {
        return Ok(a);
    }
    let bytes = per_lane_f(fb, [255.0; 4])?;
    let a = fb.binary(BinOp::FMul, a, bytes)?;
    let a = fb.glsl(GlslOp::RoundEven, &[a])?;
    let k = per_lane_f(fb, [1.0 / 255.0; 4])?;
    fb.binary(BinOp::FMul, a, k)
}

/// `v` (a `vec4` of `f32`, red first) clamped as Metal's blend clamps its source (the module
/// docs): red, green and blue to the values of codes 0 and 1022, alpha to `[0, 1]`, a NaN to the
/// lower bound.
fn clamped(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    codes: ExtendedRange,
    v: Value,
) -> BResult<Value> {
    // The endpoints are linear-light values even when the attachment holds sRGB codes.
    let (Some(low), Some(high)) = (codes.read_value(0, false), codes.read_value(1022, false))
    else {
        return Err(cx.fail("an extended UNORM blend without XR color codes"));
    };
    let lo = per_lane_f(fb, [low, low, low, 0.0])?;
    let hi = per_lane_f(fb, [high, high, high, 1.0])?;
    fb.glsl(GlslOp::NClamp, &[v, lo, hi])
}

/// The `vec4` of `f32` type.
fn vec4(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    let f32_ = fb.module().ty(Type::Float { width: 32 })?;
    fb.module().ty(Type::Vector { elem: f32_, len: 4 })
}

/// Blend the linear RGB returned by the shader with the decoded attachment.
/// The alpha lane is discarded. Destination alpha factors use one, even when the
/// two padding bits in the backing image are zero.
fn linear_blend(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ExtendedUnormBlend,
    src: Value,
    dst: Value,
) -> BResult<Value> {
    use BlendOperation as O;
    match b.rgb_operation {
        O::Min => return fb.glsl(GlslOp::FMin, &[src, dst]),
        O::Max => return fb.glsl(GlslOp::FMax, &[src, dst]),
        _ => {}
    }
    let weight = |fb: &mut FunctionBuilder<'_>, f| match f {
        BlendFactor::DestinationColor => Ok(dst),
        BlendFactor::OneMinusDestinationColor => {
            let one = per_lane_f(fb, [1.0; 4])?;
            fb.binary(BinOp::FSub, one, dst)
        }
        _ => factor(fb, f, false, src),
    };
    let fs = weight(fb, b.source_rgb)?;
    let fd = weight(fb, b.destination_rgb)?;
    let s = fb.binary(BinOp::FMul, fs, src)?;
    let d = fb.binary(BinOp::FMul, fd, dst)?;
    match b.rgb_operation {
        O::Add => fb.binary(BinOp::FAdd, s, d),
        O::Subtract => fb.binary(BinOp::FSub, s, d),
        O::ReverseSubtract => fb.binary(BinOp::FSub, d, s),
        _ => Err(cx.fail("unplanned XR blend operation")),
    }
}

/// `X` of the term of Metal's source factor `src`, destination factor `dst` and operation `op`
/// for the `half` output `v` (a `vec4` of `f32`), each lane's, a term of the alpha where `alpha`
/// (whose source color factors read the source's alpha), at codes of maximum `m` (the module
/// docs).
fn corrected(
    fb: &mut FunctionBuilder<'_>,
    src: BlendFactor,
    dst: BlendFactor,
    op: BlendOperation,
    alpha: bool,
    v: Value,
    m: f64,
) -> BResult<Value> {
    let r = per_lane_f(fb, [(510.0 / m) as f32; 4])?;
    let c = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let s = match op {
        BlendOperation::Min | BlendOperation::Max => v,
        _ => {
            let fs = factor(fb, src, alpha, v)?;
            fb.binary(BinOp::FMul, fs, v)?
        }
    };
    let scaled = fb.binary(BinOp::FMul, s, r)?;
    let weight = match op {
        BlendOperation::Min | BlendOperation::Max => one,
        BlendOperation::Subtract => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FAdd, one, fd)?
        }
        _ => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FSub, one, fd)?
        }
    };
    let offset = fb.binary(BinOp::FMul, weight, c)?;
    fb.binary(BinOp::FAdd, scaled, offset)
}

/// The value of Metal's factor `f` in each lane for the `half` output `v`, of a term of the
/// alpha where `alpha`: the factors `pipeline::extended_blend` covers, at a `BGR10_XR` attachment
/// whose destination alpha Metal reads as 1. A factor it does not cover is refused before
/// (`plan`), and reads 0 here.
fn factor(fb: &mut FunctionBuilder<'_>, f: BlendFactor, alpha: bool, v: Value) -> BResult<Value> {
    use BlendFactor as F;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let source = match alpha {
        true => a,
        false => v,
    };
    let one = per_lane_f(fb, [1.0; 4])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    Ok(match f {
        F::One | F::DestinationAlpha => one,
        F::SourceColor => source,
        F::OneMinusSourceColor => fb.binary(BinOp::FSub, one, source)?,
        F::SourceAlpha => a,
        F::OneMinusSourceAlpha => fb.binary(BinOp::FSub, one, a)?,
        // Metal's saturated source alpha is `min(a, 1 - 1)` in a color term, 1 in an alpha one.
        F::SourceAlphaSaturated if alpha => one,
        F::SourceAlphaSaturated => fb.glsl(GlslOp::FMin, &[a, zero])?,
        _ => zero,
    })
}

/// Evaluates Metal's RGB blend equation `b` in the fragment shader for clamped source `src` and
/// decoded destination `dst` (both `vec4<f32>`, with `dst.a` from the alpha plane for
/// `RGB10A8_2P_XR10` when needed, or `1.0` for `BGR10_XR`).
fn blend_rgb(
    fb: &mut FunctionBuilder<'_>,
    b: ExtendedUnormBlend,
    src: Value,
    dst: Value,
) -> BResult<Value> {
    let equation = (b.rgb_operation, b.source_rgb, b.destination_rgb);
    blend_equation(fb, equation, src, dst)
}

/// Metal's blend equation `(op, source factor, destination factor)` in every lane, for clamped
/// source `src` and decoded destination `dst`.
fn blend_equation(
    fb: &mut FunctionBuilder<'_>,
    (op, source, destination): (BlendOperation, BlendFactor, BlendFactor),
    src: Value,
    dst: Value,
) -> BResult<Value> {
    match op {
        BlendOperation::Min => fb.glsl(GlslOp::FMin, &[src, dst]),
        BlendOperation::Max => fb.glsl(GlslOp::FMax, &[src, dst]),
        BlendOperation::Add | BlendOperation::Subtract | BlendOperation::ReverseSubtract => {
            let fs = shader_factor(fb, source, src, dst)?;
            let fd = shader_factor(fb, destination, src, dst)?;
            let s = fb.binary(BinOp::FMul, fs, src)?;
            let d = fb.binary(BinOp::FMul, fd, dst)?;
            match op {
                BlendOperation::Add => fb.binary(BinOp::FAdd, s, d),
                BlendOperation::Subtract => fb.binary(BinOp::FSub, s, d),
                BlendOperation::ReverseSubtract => fb.binary(BinOp::FSub, d, s),
                _ => unreachable!(),
            }
        }
        BlendOperation::Unspecialized => Ok(src),
    }
}

/// Evaluates Metal's RGB blend factor `f` for clamped source `src` and decoded destination `dst`.
fn shader_factor(
    fb: &mut FunctionBuilder<'_>,
    f: BlendFactor,
    src: Value,
    dst: Value,
) -> BResult<Value> {
    use BlendFactor as F;
    let one = per_lane_f(fb, [1.0; 4])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    let src_a = fb.vector_shuffle(src, src, &[3, 3, 3, 3])?;
    let dst_a = fb.vector_shuffle(dst, dst, &[3, 3, 3, 3])?;
    Ok(match f {
        F::Zero => zero,
        F::One => one,
        F::SourceColor => src,
        F::OneMinusSourceColor => fb.binary(BinOp::FSub, one, src)?,
        F::SourceAlpha => src_a,
        F::OneMinusSourceAlpha => fb.binary(BinOp::FSub, one, src_a)?,
        F::DestinationColor => dst,
        F::OneMinusDestinationColor => fb.binary(BinOp::FSub, one, dst)?,
        F::DestinationAlpha => dst_a,
        F::OneMinusDestinationAlpha => fb.binary(BinOp::FSub, one, dst_a)?,
        F::SourceAlphaSaturated => {
            let inv_dst_a = fb.binary(BinOp::FSub, one, dst_a)?;
            fb.glsl(GlslOp::FMin, &[src_a, inv_dst_a])?
        }
        _ => zero,
    })
}
