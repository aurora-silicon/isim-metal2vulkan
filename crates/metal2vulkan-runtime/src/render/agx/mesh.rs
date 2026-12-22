// Private direct-AGX mesh render pipelines: an Apple-compiled mesh function and its fragment
// function, imported by the private ICD (`isim_import_mesh`, hk_isim_mesh.h), and on M5 an object
// function with them (`isim_import_object_mesh`), as the driver's native task stage. The mesh and
// object threadgroup sizes are baked into the driver's stages, so each content is made for one
// `threadsPerMeshThreadgroup` and `threadsPerObjectThreadgroup` (`MeshThreads::required`); the
// caller keeps one per pair. The object function's buffers are the object table's (slot table 2).
use super::*;
use crate::agx_compiler::takes;

type MeshImport = unsafe extern "C" fn(
    vk::Device,
    *const u8,
    usize,
    *const u8,
    usize,
    *const u32,
    *mut vk::ShaderEXT,
    *const u8,
    usize,
) -> vk::Result;
type ObjectMeshImport = unsafe extern "C" fn(
    vk::Device,
    *const u8,
    usize,
    *const u8,
    usize,
    *const u32,
    *const u32,
    *mut vk::ShaderEXT,
    *const u8,
    usize,
) -> vk::Result;

/// Why no content was made.
pub(in crate::render) enum Unmade {
    /// The compiler gave no reply; its refusal, where it gave one, says why.
    NoReply,
    /// The runtime or the driver takes no such pipeline or draw: what and why.
    Refused(String),
}

/// [`Unmade::Refused`] with `why`.
pub(super) fn no<T>(why: impl Into<String>) -> Result<T, Unmade> {
    Err(Unmade::Refused(why.into()))
}

/// The least threads of an object threadgroup for a driver without `OT1`: the lanes Apple's object
/// program publishes the child grid's three counts from.
const OBJECT_THREADS: u32 = 3;
/// Metal's most threads of an object or mesh threadgroup.
const MOST_THREADS: u32 = 1024;

/// The threads of one `stage` threadgroup of `size`, from `least` to [`MOST_THREADS`].
fn threadgroup(stage: &str, size: [u32; 3], least: u32) -> Result<u32, Unmade> {
    let total = size.iter().try_fold(1u32, |a, &t| a.checked_mul(t));
    match total.filter(|total| (least..=MOST_THREADS).contains(total)) {
        Some(total) => Ok(total),
        None => no(format!(
            "{stage} threadgroup of {size:?} threads: {least} to {MOST_THREADS} are imported"
        )),
    }
}

pub(in crate::render) fn load(
    core: &Arc<Core>,
    d: &MeshPipelineDescriptor,
    request: &[u8],
    threads: [u32; 3],
    object: [u32; 3],
) -> Result<RenderCompiled, Unmade> {
    let object_total = match d.object {
        Some(StageSource::Function(_)) => {
            let least = if takes("OT1") { 1 } else { OBJECT_THREADS };
            Some(threadgroup("object", object, least)?)
        }
        Some(_) => return no("object stage without a Metal function"),
        None => None,
    };
    let StageSource::Function(m) = &d.mesh else {
        return no("mesh stage without a Metal function");
    };
    let Some(StageSource::Function(f)) = &d.fragment else {
        return no("mesh pipeline without a fragment function");
    };
    let total = threadgroup("mesh", threads, 1)?;
    let data = dynamic::compile(request).ok_or(Unmade::NoReply)?;
    if data.fs.is_empty() || data.vs.is_empty() || data.tile.is_some() {
        return no("the compiler's reply holds other stages than the pipeline");
    }
    if data.imageblock != 0 {
        return no("explicit imageblock in a mesh pipeline's fragment function");
    }
    let Some(icd) = private_icd() else {
        return no("no private driver is selected (ISIM_AGX_ICD, VK_DRIVER_FILES)");
    };
    // The attachments as a render descriptor's: compiled::setup reads only them, the samples, alpha
    // to coverage and one, and whether a fragment function writes the colours (a pipeline without
    // one writes none).
    let mut r = RenderPipelineDescriptor::new(d.mesh.clone());
    r.fragment = d.fragment.clone();
    r.alpha_to_coverage = d.alpha_to_coverage;
    r.alpha_to_one = d.alpha_to_one;
    r.color_attachments = d.color_attachments;
    r.depth_format = d.depth_format;
    r.stencil_format = d.stencil_format;
    r.raster_sample_count = d.raster_sample_count;
    let mut fixed = Fixed {
        samples: vk::SampleCountFlags::from_raw(d.raster_sample_count),
        ..Default::default()
    };
    fixed.stores_memory = data.stores_memory;
    let mut bindings = vec![];
    // The fragment function's dense buffers past the vertex bindings are pushed (`resources::bind`).
    let (bound, pushed) =
        (data.buffers).split_at(data.buffers.len().min(resources::VERTEX_BINDINGS));
    if pushed.iter().any(|&(table, _)| table != FRAGMENT) {
        return no(format!(
            "{} buffers in an object pipeline",
            data.buffers.len()
        ));
    }
    if compiled::setup(
        bound,
        &r,
        core.translator.profile(),
        &mut fixed,
        &mut bindings,
    )
    .is_none()
    {
        return no("attachment state without a Vulkan form");
    }
    // The recipe's stage 0 buffers are the mesh function's: they read the mesh table.
    for b in &mut bindings {
        if let BindingStride::Static(0) = b.stride {
            b.stride = BindingStride::MeshConstants;
        }
    }
    let pass = if core.feedback_loop {
        None
    } else {
        match core.render_passes.compat(core, &fixed.form(), true) {
            Ok(pass) => Some(pass),
            Err(e) => return no(format!("no render pass for its attachments: {e}")),
        }
    };
    let mut draws = Draws {
        buffers: vec![],
        textures: vec![],
        texel_buffers: vec![],
        usages: vec![],
        storage_reads: vec![],
        formatless: vec![],
        own_pixel: vec![],
        fetched: vec![],
        planes_fetched: vec![],
        in_place_colors: vec![],
        in_place_textures: vec![],
        arrays: 0,
        bicubic: vec![],
        levels: vec![],
        bindings,
        strides: false,
        reads_unbound: false,
        handle_float_images: false,
        planes: false,
        inputs: false,
        writes_unbound: false,
        unbound_storage: false,
        reaches_unbound: false,
        writes_memory: false,
        push_len: 0,
        fields: vec![],
        offsets: None,
        blocks: [None; TABLES],
        first_instance_zero: false,
        patches: false,
        control_point_index_type: TessellationControlPointIndexType::None,
        selects_viewport: false,
        stencil_bit: None,
        split_reads: SplitReads::default(),
    };
    let window = core.translator.profile().push_window();
    if resources::bind(&mut draws, data.masks, pushed, window, MESH).is_none() {
        return no(format!("more resources than its {window} push bytes name"));
    }
    let mut stages = [vk::ShaderEXT::null(); 3];
    // SAFETY: as agx::load: a private overlay built against the matching driver patch, never a
    // second ICD (NOLOAD), kept live by the Vulkan instance.
    let (create, release, grid) = unsafe {
        let handle = libc::dlopen(icd.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if handle.is_null() {
            return no("the private driver is not loaded");
        }
        let import = match object_total {
            Some(_) => libc::dlsym(handle, c"isim_import_object_mesh".as_ptr()),
            None => libc::dlsym(handle, c"isim_import_mesh".as_ptr()),
        };
        let create = libc::dlsym(handle, c"isim_create_graphics_pipeline".as_ptr());
        let release = libc::dlsym(handle, c"isim_destroy_render".as_ptr());
        let grid = libc::dlsym(handle, c"isim_mesh_grid_ok".as_ptr());
        libc::dlclose(handle);
        if import.is_null() || create.is_null() || release.is_null() || grid.is_null() {
            return no("the private driver has no mesh import");
        }
        let imported = match object_total {
            // stages: the task, mesh and fragment stages.
            Some(_) => std::mem::transmute::<*mut libc::c_void, ObjectMeshImport>(import)(
                core.device.handle(),
                data.vs.as_ptr(),
                data.vs.len(),
                data.fs.as_ptr(),
                data.fs.len(),
                threads.as_ptr(),
                object.as_ptr(),
                stages.as_mut_ptr(),
                data.driver.as_ptr(),
                data.driver.len(),
            ),
            None => std::mem::transmute::<*mut libc::c_void, MeshImport>(import)(
                core.device.handle(),
                data.vs.as_ptr(),
                data.vs.len(),
                data.fs.as_ptr(),
                data.fs.len(),
                threads.as_ptr(),
                stages.as_mut_ptr(),
                data.driver.as_ptr(),
                data.driver.len(),
            ),
        };
        if let Err(e) = imported.result() {
            eprintln!("mtlvk: import mesh failed {e:?}");
            return no(format!("the driver's mesh import: {e:?}"));
        }
        (
            std::mem::transmute::<*mut libc::c_void, Create>(create),
            std::mem::transmute::<*mut libc::c_void, Release>(release),
            std::mem::transmute::<*mut libc::c_void, GridOk>(grid),
        )
    };
    let mut digest = [0u8; 32];
    {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"isim-mesh");
        h.update(request);
        for t in threads.into_iter().chain(object) {
            h.update(t.to_le_bytes());
        }
        digest.copy_from_slice(&h.finalize());
    }
    core.counters.rise(Gauge::RenderContents);
    let compiled = RenderCompiled {
        core: Arc::clone(core),
        tile_kernel: None,
        native: Some(Native {
            stages,
            create,
            release,
            grid: Some(grid),
            patches: None,
            tile: None,
            functions: Box::new([]),
        }),
        pass,
        stages: vec![],
        fixed,
        flags: vk::PipelineCreateFlags::empty(),
        cells: Cells::default(),
        named: None,
        words: None,
        bare: None,
        rasterizes_points: false,
        interpolates_at_sample: false,
        reads_position_depth: false,
        notes: vec![],
        digest,
        allocated_size: (data.vs.len() + data.fs.len()) as u64,
        draws,
        numbered: vec![],
        constexprs: vec![],
        imageblock_sample: Some(data.bytes),
        samples: d.raster_sample_count,
        indirect: false,
        mesh: Some(MeshThreads {
            object: object_total,
            mesh: total,
            workgroups: [object_total.unwrap_or(0), total],
            grid: (d.max_total_threadgroups_per_mesh_grid)
                .filter(|&grid| grid > 0)
                .unwrap_or(METAL_MESH_GRID),
            required: [if object_total.is_some() { object } else { [0; 3] }, threads],
            metal: [if object_total.is_some() { 1024 } else { 0 }, 1024],
            caps: [(WorkGroupLimit::Invocations, 1024); 2],
            task_grid: ([0; 3], 0),
        }),
        id: CONTENT_IDS.fetch_add(1, Relaxed),
        content: (0, 0, [0; 2], Chroma::default()),
        twin: OnceLock::new(),
    };
    if let Err(e) = compiled.finish() {
        return no(format!("its Vulkan pipeline: {e}"));
    }
    eprintln!(
        "mtlvk: direct AGX mesh {}/{} {:?}{}",
        m.function.info().name,
        f.function.info().name,
        threads,
        match object_total {
            Some(_) => format!(" object {object:?}"),
            None => String::new(),
        }
    );
    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_threadgroup_says_its_size_and_the_limits() {
        assert!(matches!(threadgroup("mesh", [3, 1, 1], 1), Ok(3)));
        assert!(matches!(
            threadgroup("object", [16, 8, 8], OBJECT_THREADS),
            Ok(1024)
        ));
        for (stage, size, least, why) in [
            (
                "mesh",
                [0, 1, 1],
                1,
                "mesh threadgroup of [0, 1, 1] threads: 1 to 1024 are imported",
            ),
            (
                "mesh",
                [1025, 1, 1],
                1,
                "mesh threadgroup of [1025, 1, 1] threads: 1 to 1024 are imported",
            ),
            (
                "object",
                [1 << 16, 1 << 16, 2],
                1,
                "object threadgroup of [65536, 65536, 2] threads: 1 to 1024 are imported",
            ),
        ] {
            assert!(
                matches!(threadgroup(stage, size, least), Err(Unmade::Refused(said)) if said == why)
            );
        }
    }
}
