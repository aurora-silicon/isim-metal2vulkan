// Private direct-AGX mesh render pipelines: an Apple-compiled mesh function and its fragment
// function, imported by the private ICD (`isim_import_mesh`, hk_isim_mesh.h), and an object
// function with them (`isim_import_object_mesh`): the driver's native task stage on M5, and on gen1
// a compute kernel the driver runs ahead of the render (hk_isim_object_kernel.h). The mesh and
// object threadgroup sizes are baked into the driver's stages, so each content is made for one
// `threadsPerMeshThreadgroup` and `threadsPerObjectThreadgroup` (`MeshThreads::required`); the
// caller keeps one per pair. The object function's buffers are the object table's (slot table 2).
// Its threadgroup memory arguments are baked in too: a content holds memory of the lengths it was
// made for, and draws with any that are no longer (`object_memory`).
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
/// Metal's most threadgroup memory of an object threadgroup.
const MOST_MEMORY: u32 = 32768;
/// The last of a driver blob with the places of an object function's threadgroup memory arguments
/// (tests/metal/native/mesh.py `OBJECT_MEMORY_MAGIC`).
const OBJECT_MEMORY_MAGIC: &[u8; 4] = b"OBJM";
/// `struct isim_object` (hk_isim_mesh.h) at the end of an OBJ1 section, behind its magic.
const OBJECT_MAGIC: &[u8; 4] = b"OBJ1";
const OBJECT_WORDS: usize = 5;

/// The length to make a content for where a draw asks for `length` bytes: 16 at least, and one of
/// four steps to the next power of two, so that an encoder which sizes the memory anew for each
/// draw leaves a few contents behind and not one for each length.
fn step(length: u64) -> u64 {
    length.next_multiple_of((length.next_power_of_two() / 8).max(16))
}

/// Gives the object function of `driver`, a reply's driver blob, its threadgroup memory arguments:
/// `lengths` (`setObjectThreadgroupMemoryLength:atIndex:`, by index), one behind the other and
/// behind the function's own memory. The compiler left their places behind the OBJ1 section, u32
/// index and u32 distance back from the section's end to the four bytes of the offset, then their
/// count and [`OBJECT_MEMORY_MAGIC`]; the driver gets the blob without them. The index of each and
/// the length its memory has, which is the draw's or more ([`step`]): none for a function that
/// takes none, whose blob stays as it is.
fn object_memory(
    driver: &mut Vec<u8>,
    lengths: &ObjectMemory,
) -> Result<Box<[(u32, u32)]>, Unmade> {
    let word = |driver: &[u8], at: usize| {
        let bytes = driver.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    if !driver.ends_with(OBJECT_MEMORY_MAGIC) {
        return Ok(Box::new([]));
    }
    // (index, where its offset goes) of each, where the OBJ1 section ends, and its own memory.
    let places = || {
        let last = driver.len().checked_sub(8)?;
        let count = word(driver, last)? as usize;
        let end = last.checked_sub(count.checked_mul(8)?)?;
        let words = end.checked_sub(4 * OBJECT_WORDS)?;
        if count == 0 || driver.get(words.checked_sub(4)?..words)? != OBJECT_MAGIC {
            return None;
        }
        let places = (0..count).map(|k| {
            let (index, back) = (word(driver, end + 8 * k)?, word(driver, end + 8 * k + 4)?);
            let at = end.checked_sub(back as usize)?;
            let fits = (index as usize) < lengths.len() && at + 4 <= words - 4;
            (fits && word(driver, at)? == 0).then_some((index, at))
        });
        Some((
            places.collect::<Option<Vec<_>>>()?,
            end,
            word(driver, words + 8)?,
        ))
    };
    let Some((places, end, own)) = places() else {
        return no(
            "the compiler's reply misplaces an object function's threadgroup memory arguments",
        );
    };
    let (own, most) = (u64::from(own), u64::from(MOST_MEMORY));
    let asked = |&(index, _): &(u32, usize)| u64::from(lengths[index as usize]);
    let mut sizes: Vec<u64> = places.iter().map(|p| step(asked(p))).collect();
    if own + sizes.iter().sum::<u64>() > most {
        // No room for the steps: as asked, and what is left to the last.
        sizes = places
            .iter()
            .map(|p| asked(p).next_multiple_of(16))
            .collect();
        let total = own + sizes.iter().sum::<u64>();
        if total > most {
            return no(format!(
                "object threadgroup memory of {total} bytes, {own} of them the function's own: {most} at most"
            ));
        }
        if let Some(last) = sizes.last_mut() {
            *last += most - total;
        }
    }
    let mut total = own as u32;
    let mut made = vec![];
    for (&(index, at), size) in places.iter().zip(sizes) {
        driver[at..at + 4].copy_from_slice(&total.to_le_bytes());
        total += size as u32;
        made.push((index, size as u32));
    }
    let shared = end - 4 * OBJECT_WORDS + 8;
    driver[shared..shared + 4].copy_from_slice(&total.to_le_bytes());
    driver.truncate(end);
    Ok(made.into())
}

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

/// Compile and import a mesh pipeline when it is made, with the least threadgroups, and drop what
/// that makes: whatever the compiler or the driver refuses of it is known now, as a kernel's
/// (`pipeline::agx`'s `finish`), not at its first draw. Only a draw's own threadgroups are left for
/// [`load`] to refuse there.
pub(in crate::render) fn check(
    core: &Arc<Core>,
    d: &MeshPipelineDescriptor,
    request: &[u8],
) -> Result<(), Unmade> {
    let object = if takes("OT1") { 1 } else { OBJECT_THREADS };
    load(core, d, request, [1; 3], [object, 1, 1], &[0; 31]).map(drop)
}

/// [`crate::Device::native_object_functions`]: the driver's `isim_object_payload_limit`
/// (hk_isim_object.h), the most payload bytes or a negative reason.
pub(in crate::render) fn object_functions(core: &Core) -> NativeObjects {
    type Limit = unsafe extern "C" fn(vk::Device) -> i32;
    let Some(icd) = private_icd() else {
        return NativeObjects::Unstated;
    };
    // SAFETY: as in `load`: NOLOAD finds the ICD the Vulkan instance holds, whose symbol has
    // this signature and only reads the device.
    let limit = unsafe {
        let handle = libc::dlopen(icd.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if handle.is_null() {
            return NativeObjects::Unstated;
        }
        let symbol = libc::dlsym(handle, c"isim_object_payload_limit".as_ptr());
        libc::dlclose(handle);
        (!symbol.is_null())
            .then(|| std::mem::transmute::<*mut libc::c_void, Limit>(symbol)(core.device.handle()))
    };
    stated(limit)
}

/// The driver's answer, `None` from a driver without the question.
fn stated(limit: Option<i32>) -> NativeObjects {
    match limit {
        None => NativeObjects::Unstated,
        Some(-1) => NativeObjects::NoKernelStorage,
        Some(limit) => {
            u32::try_from(limit).map_or(NativeObjects::Unsupported, NativeObjects::Payload)
        }
    }
}

pub(in crate::render) fn load(
    core: &Arc<Core>,
    d: &MeshPipelineDescriptor,
    request: &[u8],
    threads: [u32; 3],
    object: [u32; 3],
    memory: &ObjectMemory,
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
    // None: a depth-only pass, which draws with the driver's empty fragment.
    let f = match &d.fragment {
        Some(StageSource::Function(f)) => Some(f),
        Some(_) => return no("fragment stage without a Metal function"),
        None => None,
    };
    let total = threadgroup("mesh", threads, 1)?;
    let mut data = dynamic::compile(request).ok_or(Unmade::NoReply)?;
    let object_memory = object_memory(&mut data.driver, memory)?;
    if data.fs.is_empty() != f.is_none() || data.vs.is_empty() || data.tile.is_some() {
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
        writes_unbound: data.writes_memory,
        unbound_storage: false,
        reaches_unbound: false,
        writes_memory: false,
        // The driver takes each object function for one that stores.
        native_writes: data.writes_memory || object_total.is_some(),
        geometry_writes: data.geometry_writes,
        push_len: 0,
        fields: vec![],
        offsets: None,
        blocks: [None; TABLES],
        first_instance_zero: false,
        patches: false,
        control_point_index_type: TessellationControlPointIndexType::None,
        selects_viewport: dynamic::selects_viewport(&data.driver),
        stencil_bit: None,
        split_reads: SplitReads::default(),
    };
    let window = core.translator.profile().push_window();
    let written = data.writes_textures;
    if resources::bind(&mut draws, data.masks, written, pushed, window, MESH).is_none() {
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
        // The checks a driver may have, the best first. One before isim_object_draw_ok does not
        // count an object function's payloads; one before isim_object_grid_ok has only the mesh
        // grid's check, which says nothing of an indirect object grid.
        let checks = [
            c"isim_object_draw_ok",
            c"isim_object_grid_ok",
            c"isim_mesh_grid_ok",
        ];
        let first = if object_total.is_some() { 0 } else { 2 };
        let grid = (checks.iter().enumerate().skip(first))
            .map(|(k, name)| (k, libc::dlsym(handle, name.as_ptr())))
            .find(|(_, check)| !check.is_null());
        libc::dlclose(handle);
        let (Some(grid), false) = (
            grid,
            import.is_null() || create.is_null() || release.is_null(),
        ) else {
            return no("the private driver has no mesh import");
        };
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
            match grid {
                (0, check) => GridCheck::Object(std::mem::transmute::<
                    *mut libc::c_void,
                    ObjectDrawOk,
                >(check)),
                (k, check) => GridCheck::Grid(
                    std::mem::transmute::<*mut libc::c_void, GridOk>(check),
                    k == 1 || object_total.is_none(),
                ),
            },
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
        for (_, length) in object_memory.iter() {
            h.update(length.to_le_bytes());
        }
        digest.copy_from_slice(&h.finalize());
    }
    core.counters.rise(Gauge::RenderContents);
    let compiled = RenderCompiled {
        core: Arc::clone(core),
        tile_kernel: None,
        tile_arguments: data.tile_arguments.take(),
        native: Some(Native {
            stages,
            create,
            release,
            grid: Some(grid),
            patches: None,
            tile: None,
            functions: Box::new([]),
            object_memory,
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
        f.map_or("-", |f| &f.function.info().name),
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

    /// A driver blob whose object program loads the offsets of `arguments` at bytes 4, 12, ... of
    /// it, and has `own` bytes of threadgroup memory of its own.
    fn blob(own: u32, arguments: &[u32]) -> Vec<u8> {
        let words = |words: &[u32]| {
            words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let mut blob = [
            vec![0xaa; 4],
            [vec![0; 4], vec![0xaa; 4]].concat().repeat(3),
        ]
        .concat();
        blob.extend_from_slice(OBJECT_MAGIC);
        blob.extend(words(&[16, 32, own, 7, 9]));
        let end = blob.len() as u32;
        for (k, &index) in (0u32..).zip(arguments) {
            blob.extend(words(&[index, end - (4 + 8 * k)]));
        }
        blob.extend(words(&[arguments.len() as u32]));
        blob.extend_from_slice(OBJECT_MEMORY_MAGIC);
        blob
    }

    fn at(blob: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(blob[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn object_arguments_follow_the_functions_own_memory() {
        let mut lengths = [0; 31];
        (lengths[0], lengths[2], lengths[5]) = (64, 100, 4096);
        let mut driver = blob(48, &[2, 0]);
        let end = driver.len() - 8 - 16;
        let made = object_memory(&mut driver, &lengths).ok().unwrap();
        assert_eq!(*made, [(2, 112), (0, 64)]);
        assert_eq!(
            (at(&driver, 4), at(&driver, 12), at(&driver, 20)),
            (48, 160, 0)
        );
        // The section's threadgroup bytes, and no other of its words.
        assert_eq!(driver.len(), end);
        assert_eq!(
            [20, 16, 12, 8, 4].map(|back| at(&driver, end - back)),
            [16, 32, 224, 7, 9]
        );
        // An argument whose length no draw set has none; it still has its place.
        let mut driver = blob(16, &[1]);
        assert_eq!(
            *object_memory(&mut driver, &lengths).ok().unwrap(),
            [(1, 0)]
        );
        assert_eq!(at(&driver, 4), 16);
        // A function without arguments keeps its blob.
        let plain = driver.clone();
        assert!(object_memory(&mut driver, &lengths)
            .ok()
            .unwrap()
            .is_empty());
        assert_eq!(driver, plain);
    }

    #[test]
    fn object_memory_goes_up_in_steps_to_metals_most() {
        assert_eq!(
            [0, 1, 16, 17, 112, 129, 1025, 5000].map(step),
            [0, 16, 16, 32, 112, 160, 1280, 5120]
        );
        let steps: std::collections::BTreeSet<u64> = (1..=32768).map(step).collect();
        assert!(
            steps.len() <= 48 && (1..=32768).all(|n| step(n) >= n && step(n) * 4 <= 5 * n.max(64))
        );
        let made = |own, first, second| {
            let mut lengths = [0; 31];
            (lengths[0], lengths[1]) = (first, second);
            let mut driver = blob(own, &[0, 1]);
            object_memory(&mut driver, &lengths).map(|made| (made[0].1, made[1].1, at(&driver, 12)))
        };
        // Without room for the steps the last takes what is left.
        assert_eq!(made(16, 28672, 2100).ok(), Some((28672, 2560, 28688)));
        assert_eq!(made(16, 16400, 16000).ok(), Some((16400, 16352, 16416)));
        assert_eq!(made(0, 16384, 16384).ok(), Some((16384, 16384, 16384)));
        for (own, first, second) in [(16, 16384, 16384), (0, 32769, 0), (0, u32::MAX, u32::MAX)] {
            assert!(
                matches!(made(own, first, second), Err(Unmade::Refused(why)) if why.ends_with("32768 at most"))
            );
        }
    }

    #[test]
    fn the_grid_check_gets_the_object_stage_and_the_empty_grid() {
        use ash::vk::Handle;
        unsafe extern "C" fn grid(_: vk::Device, x: u32, y: u32, z: u32) -> bool {
            x * y * z <= 8
        }
        // As the driver's: 64 bytes for each object threadgroup, 512 in all.
        unsafe extern "C" fn draw(
            _: vk::Device,
            stage: vk::ShaderEXT,
            x: u32,
            y: u32,
            z: u32,
        ) -> bool {
            u64::from(x * y * z) * stage.as_raw() <= 512
        }
        let ok = |check: GridCheck, payload, groups| {
            check.ok(vk::Device::null(), vk::ShaderEXT::from_raw(payload), groups)
        };
        for (check, payload, want) in [
            (GridCheck::Grid(grid, true), 0, [true, true, false]),
            // A driver that does not answer for an indirect draw is not asked.
            (GridCheck::Grid(grid, false), 0, [false, true, false]),
            (GridCheck::Object(draw), 64, [true, true, false]),
            (GridCheck::Object(draw), 65, [true, false, false]),
            (GridCheck::Object(draw), 16, [true, true, true]),
        ] {
            let got = [[0; 3], [2, 2, 2], [3, 3, 1]].map(|groups| ok(check, payload, groups));
            assert_eq!(got, want, "{payload}");
        }
    }

    #[test]
    fn misplaced_object_arguments_are_refused() {
        let lengths = [16; 31];
        let whole = blob(16, &[0, 1]);
        let n = whole.len();
        for (at, word) in [
            (n - 8, 0), // no argument
            (n - 8, 3), // one too many: the section is not where it should be
            (n - 8, u32::MAX),
            (n - 24, 31),       // an index past Metal's
            (n - 20, 0),        // an offset behind the section
            (n - 20, 24),       // in its trailer
            (n - 20, u32::MAX), // before the blob
            (n - 20, 52),       // on bytes the compiler did not leave for it
        ] {
            let mut driver = whole.clone();
            driver[at..at + 4].copy_from_slice(&u32::to_le_bytes(word));
            assert!(object_memory(&mut driver, &lengths).is_err(), "{at} {word}");
        }
        for cut in 1..n - 8 {
            assert!(
                object_memory(&mut whole[cut..].to_vec(), &lengths).is_err() || cut <= 4,
                "{cut}"
            );
        }
    }

    #[test]
    fn a_negative_limit_is_no_object_function_and_no_answer_an_older_driver() {
        assert_eq!(stated(None), NativeObjects::Unstated);
        assert_eq!(stated(Some(-1)), NativeObjects::NoKernelStorage);
        assert_eq!(stated(Some(-2)), NativeObjects::Unsupported);
        assert_eq!(stated(Some(i32::MIN)), NativeObjects::Unsupported);
        assert_eq!(stated(Some(0)), NativeObjects::Payload(0));
        assert_eq!(stated(Some(1008)), NativeObjects::Payload(1008));
        assert_eq!(stated(Some(16384)), NativeObjects::Payload(16384));
    }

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
