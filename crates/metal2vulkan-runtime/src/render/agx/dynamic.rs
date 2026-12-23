//! Import an Apple-compiled pair for a descriptor. A private ahead-of-time cache
//! (`ISIM_AGX_CACHE`, one reply per request digest) answers known pipelines
//! without a compiler; a previously unseen descriptor is compiled synchronously
//! by the live compiler the operator selects ([`crate::agx_compiler`]). Only framed data crosses either
//! boundary, and every reply names the digest of the exact request it answers.
use super::{TileLayout, FRAGMENT, TILE_MEMORY_SLOT};
use crate::agx_compiler::{accepted, Answer};
use sha2::{Digest, Sha256};
use std::io::Read;

/// A tile function that waits for its whole tile, as the compiler returns it
/// (tests/metal/native/tile_air.py): the pair is its save program, and these the rest.
pub(super) struct TileParts {
    pub layout: TileLayout,
    pub kernel: crate::pipeline::KernelReply,
    pub restore: Option<Box<Pair>>,
}

pub(super) struct Pair {
    pub buffers: Vec<(usize, u32)>,
    pub masks: [(u32, u32); 2],
    pub bytes: u32,
    /// Bytes a pixel of the explicit imageblock, as its private attachments hold it, or 0.
    pub imageblock: u32,
    /// Whether the fragment or tile function stores to memory, but not what `unnamed_stores` says.
    pub stores_memory: bool,
    /// Whether it is a tile function that stores to memory only where its code alone shows it, as
    /// through a pointer in an argument buffer: none of the buffers it names is written.
    pub unnamed_stores: bool,
    /// Whether a function of the pair stores to memory, on every chip.
    pub writes_memory: bool,
    /// Whether one before the rasterizer does: the vertex, mesh or object function.
    pub geometry_writes: bool,
    /// The fragment function's texture slots that it writes, one bit each.
    pub writes_textures: u32,
    pub driver: Vec<u8>,
    pub vs: Vec<u8>,
    pub fs: Vec<u8>,
    /// Whether Apple's vertex function writes `[[point_size]]`, from its linkage.
    pub point_size: bool,
    pub tile: Option<TileParts>,
    /// The threadgroup arguments of a fragment function that has some (tests/metal/native/tile_draw.py), in
    /// the order its constant buffer, `TILE_MEMORY_SLOT` of `buffers`, holds their addresses.
    pub tile_arguments: Option<Box<[u32]>>,
}

/// The version and the flags of the linkage that follows the recipe in the
/// driver data (`chip[4] | u32 n | recipe[n] | linkage`).
fn linkage(driver: &[u8]) -> Option<(u8, u8)> {
    let n = u32::from_le_bytes(driver.get(4..8)?.try_into().ok()?) as usize;
    match driver.get(8usize.checked_add(n)?..)? {
        [version, flags, ..] => Some((*version, *flags)),
        _ => None,
    }
}

/// The point size flag of the driver data's linkage. Versions 1 and 2 both
/// keep it in bit 0 of their flags byte; refuse any other version.
fn writes_point_size(driver: &[u8]) -> Option<bool> {
    match linkage(driver)? {
        (1 | 2, flags) => Some(flags & 1 != 0),
        _ => None,
    }
}

/// Whether the program's primitives may reach a viewport past the first: bit 2
/// of a version 2 linkage's flags, version 1 being for programs without one. A
/// vertex program with it writes `[[viewport_array_index]]`; a mesh program's
/// vertices have the layer/viewport word, and the flag does not say which of
/// the two the function writes.
pub(super) fn selects_viewport(driver: &[u8]) -> bool {
    matches!(linkage(driver), Some((2, flags)) if flags & 4 != 0)
}

/// Record 15's bytes a pixel, 0 without one, and whether record 12 has the flag of a fragment that
/// stores to memory (`ISIM_RECIPE_WRITES_MEMORY`); `None` where the driver data is not whole.
fn block_record(driver: &[u8]) -> Option<(u32, bool)> {
    // Every target a driver of ours takes; all but G15S only with one that also accepts form TQ3.
    let Some((target, mut bytes)) = driver.split_first_chunk::<4>() else {
        return Some((0, false));
    };
    if crate::pipeline::native_ria3(target).is_none() {
        return Some((0, false));
    }
    let n = word(&mut bytes)?;
    let Some(recipe) = bytes.get(..n as usize)?.strip_prefix(b"ISR2") else {
        return Some((0, false));
    };
    let (&count, mut rest) = recipe.split_first()?;
    let (mut found, mut stores) = (0, false);
    for _ in 0..count {
        let [tag, lo, hi, payload @ ..] = rest else { return None };
        let size = u16::from_le_bytes([*lo, *hi]) as usize;
        let (body, tail) = payload.split_at_checked(size)?;
        if *tag == 0x15 {
            let &[size] = body else { return None };
            if found != 0 || crate::pass::block_slots(size.into()).is_empty() {
                return None;
            }
            found = size.into();
        }
        if *tag == 0x12 {
            stores = body.get(5)? & 1 != 0;
        }
        rest = tail;
    }
    rest.is_empty().then_some((found, stores))
}

/// `ISIM_RECIPE_WRITES_MEMORY` in record PIXEL: the fragment or tile function stores to memory.
const FRAGMENT_WRITES: u32 = 1 << 8;
/// `ISIM_RECIPE_VERTEX_WRITES_MEMORY`: the vertex, mesh or object function does.
const VERTEX_WRITES: u32 = 1 << 11;

/// Record `tag` of the recipe of the driver data (`chip[4] | u32 n | recipe[n]`), of any chip:
/// `Some(None)` where the recipe has none, `None` where it is not whole.
fn record(driver: &[u8], tag: u8) -> Option<Option<&[u8]>> {
    let mut bytes = driver.get(4..)?;
    let n = word(&mut bytes)?;
    let Some(recipe) = bytes.get(..n as usize)?.strip_prefix(b"ISR2") else {
        return Some(None);
    };
    let (&count, mut rest) = recipe.split_first()?;
    for _ in 0..count {
        let [at, lo, hi, payload @ ..] = rest else { return None };
        let size = u16::from_le_bytes([*lo, *hi]) as usize;
        let (body, tail) = payload.split_at_checked(size)?;
        if *at == tag {
            return Some(Some(body));
        }
        rest = tail;
    }
    Some(None)
}

/// Whether the recipe has one of `which` flags in record PIXEL. One that is not whole may.
fn flagged(driver: &[u8], which: u32) -> bool {
    const PIXEL: u8 = 0x12;
    let flags = || match record(driver, PIXEL)? {
        Some(body) => word(&mut body.get(4..)?),
        None => Some(0),
    };
    flags().is_none_or(|flags| flags & which != 0)
}

/// The texture slots the fragment function writes: record IMAGES, `u8 version | u32 slots`, and
/// behind them, from version 2, their types. All of them where the recipe does not say.
fn written_textures(driver: &[u8]) -> u32 {
    const IMAGES: u8 = 0x32;
    let slots = || match record(driver, IMAGES)? {
        Some([1 | 2, body @ ..]) => {
            let mut body = body;
            word(&mut body)
        }
        Some(_) => None,
        None => Some(0),
    };
    slots().unwrap_or(u32::MAX)
}

fn word(input: &mut &[u8]) -> Option<u32> {
    let (head, rest) = input.split_at_checked(4)?;
    *input = rest;
    Some(u32::from_le_bytes(head.try_into().ok()?))
}

fn part(input: &mut &[u8]) -> Option<Vec<u8>> {
    let n = word(input)? as usize;
    if n == 0 || n > 1 << 20 {
        return None;
    }
    let (part, rest) = input.split_at_checked(n)?;
    *input = rest;
    Some(part.to_vec())
}

/// A reply from the ahead-of-time cache: `<dir>/<hex sha256(request)>`. A
/// missing, unreadable or mismatched entry falls back to the compiler.
fn cached(request: &[u8]) -> Option<Pair> {
    let dir = std::path::PathBuf::from(std::env::var_os("ISIM_AGX_CACHE")?);
    if !dir.is_absolute() || request.is_empty() {
        return None;
    }
    let name: String = Sha256::digest(request)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let mut result = Vec::new();
    std::fs::File::open(dir.join(name))
        .ok()?
        .take((4 << 20) + 1)
        .read_to_end(&mut result)
        .ok()?;
    parse(request, &result)
}

/// The request as the cache and the compiler see it: the four pipeline
/// records, the driver's accept record, then the dynamic library record the
/// consumer appends after them (the libraries the stage libraries were linked
/// against). The libraries follow the accept record and only it, since the
/// compiler reads a fifth record as the accept record: a driver without one
/// gets none, and then cannot resolve their calls.
fn frame(request: &[u8], accept: Option<&[u8]>) -> Vec<u8> {
    let mut end = 0usize;
    for _ in 0..4 {
        let Some(n) = request.get(end..end + 4) else {
            end = request.len();
            break;
        };
        let n = u32::from_le_bytes(n.try_into().unwrap()) as usize;
        end = end.saturating_add(4).saturating_add(n).min(request.len());
    }
    let (records, libraries) = request.split_at(end);
    match accept {
        Some(accept) if !request.is_empty() => {
            let mut data = Vec::with_capacity(request.len() + 4 + accept.len());
            data.extend_from_slice(records);
            data.extend_from_slice(&(accept.len() as u32).to_le_bytes());
            data.extend_from_slice(accept);
            data.extend_from_slice(libraries);
            data
        }
        _ => records.to_vec(),
    }
}

/// Why the compiler refused `request` (as [`compile`] takes it), where its last answer to it was a
/// refusal that said why.
pub(in crate::render) fn refusal(request: &[u8]) -> Option<std::sync::Arc<str>> {
    crate::agx_compiler::refusal(&frame(request, accepted()))
}

/// Frames the driver's accepted forms after the four request records, so both
/// the cache key and the compiler see what this driver can import.
pub(super) fn compile(request: &[u8]) -> Option<Pair> {
    let framed = frame(request, accepted());
    let request = &framed[..];
    if let Some(pair) = cached(request) {
        return Some(pair);
    }
    // A miss puts a compiler round trip on the app's critical path unless the
    // caller defers it (`crate::agx_compiler::deferring`): then it fails for now
    // and comes back for the reply.
    let ask = |request: &[u8]| crate::agx_compiler::ask(request, 4 << 20);
    let check = |request: &[u8], reply: &[u8]| parse(request, reply).is_some();
    match crate::agx_compiler::answer(request, ask, check, miss) {
        Answer::Reply(reply) => return reply.and_then(|reply| parse(request, &reply)),
        Answer::Deferred => return None,
        Answer::Wait => {}
    }
    let start = std::time::Instant::now();
    let pair = compile_live(request);
    miss(request, pair.is_some(), start.elapsed());
    pair
}

/// Says that a request missed the cache, with what the compiler cost, so a
/// kit's AOT cache can be checked for full coverage.
fn miss(request: &[u8], answered: bool, took: std::time::Duration) {
    eprintln!(
        "mtlvk: native AOT miss {}: live compiler {} in {:.0} ms",
        Sha256::digest(request)[..6]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        if answered { "answered" } else { "refused" },
        took.as_secs_f64() * 1e3
    );
}

fn compile_live(request: &[u8]) -> Option<Pair> {
    parse(request, &crate::agx_compiler::ask(request, 4 << 20)?)
}

/// The parts after a save program's pair: `TILC`'s, the kernel's reply and the restore program's,
/// both to the same request, the last empty for a function that writes no imageblock member.
fn tile_parts(request: &[u8], input: &mut &[u8]) -> Option<TileParts> {
    let layout = TileLayout::of(&part(input)?)?;
    let kernel = crate::pipeline::KernelReply::of(request, &part(input)?)?;
    let restore = match layout.restores {
        false => (word(input)? == 0).then_some(None)?,
        true => {
            let pair = parse(request, &part(input)?)?;
            if pair.tile.is_some() {
                return None;
            }
            Some(Box::new(pair))
        }
    };
    Some(TileParts { layout, kernel, restore })
}

/// `TMEM`'s part, u8 version, u8 buffer slot, u8 argument count and a u8 slot per argument: the
/// arguments, that slot of the fragment function's in `buffers` having become [`TILE_MEMORY_SLOT`].
fn tile_arguments(part: &[u8], buffers: &mut [(usize, u32)]) -> Option<Box<[u32]>> {
    let &[1, slot, count, ref arguments @ ..] = part.strip_prefix(b"TMEM")? else {
        return None;
    };
    let seen = arguments.iter().try_fold(0u32, |seen, &a| {
        (a < 31 && seen >> a & 1 == 0).then(|| seen | 1 << a)
    })?;
    if seen == 0 || arguments.len() != usize::from(count) {
        return None;
    }
    let own = buffers.iter_mut().find(|own| **own == (FRAGMENT, u32::from(slot)))?;
    own.1 = TILE_MEMORY_SLOT;
    Some(arguments.iter().map(|&a| a.into()).collect())
}

fn parse(request: &[u8], result: &[u8]) -> Option<Pair> {
    if result.len() > 4 << 20 {
        return None;
    }
    let mut input = result
        .strip_prefix(b"AGX1")?
        .strip_prefix(&Sha256::digest(request)[..])?;
    let masks = [
        (word(&mut input)?, word(&mut input)?),
        (word(&mut input)?, word(&mut input)?),
    ];
    let (&bytes, rest) = input.split_first()?;
    let (&count, rest) = rest.split_first()?;
    // Both stages' dense buffers, up to Metal's 31 each: the first become Vulkan
    // vertex bindings (`resources::VERTEX_BINDINGS`, AGX_MAX_VBUFS), the rest
    // pushed addresses (`resources::bind`). `bytes` is the imageblock sample
    // length: up to eight 16-byte colours, none for a pass without colour or a
    // depth-only fragment.
    // Older runtimes refuse lengths above 128. 0x84 requires the matching
    // driver record and the private imageblock pass, never a normal MRT.
    let block = bytes == 0x84;
    // Bit 7 is for `unnamed_stores`. Older runtimes refuse it.
    let (count, unnamed_stores) = (count & 0x7f, count & 0x80 != 0);
    if count > 62 || (bytes > 128 && !block) {
        return None;
    }
    let (slots, rest) = rest.split_at_checked(2 * count as usize)?;
    let mut buffers = Vec::new();
    for p in slots.as_chunks::<2>().0 {
        let key = (p[0] as usize, p[1] as u32);
        // Tables 0 and 1: the vertex or mesh and the fragment stage; 2: an object function's.
        if key.0 > 2 || key.1 >= 31 || buffers.last().is_some_and(|prev| *prev >= key) {
            return None;
        }
        buffers.push(key);
    }
    input = rest;
    let driver = part(&mut input)?;
    // Any other reply's driver data is the driver's to check.
    let (imageblock, stores_memory) = match (block, block_record(&driver)) {
        (true, Some((size, stores))) if size != 0 => (size, stores),
        (false, None) => (0, false),
        (false, Some((0, stores))) => (0, stores),
        _ => return None,
    };
    let vs = part(&mut input)?;
    let fs = if input == [0; 4] {
        input = &[];
        Vec::new()
    } else {
        part(&mut input)?
    };
    // A pass without colour attachments has no colour bytes in its tile,
    // whether or not the pair has a fragment (a depth-only pass).
    let (mut tile, mut arguments) = (None, None);
    if input.get(4..).is_some_and(|part| part.starts_with(b"TMEM")) {
        arguments = Some(tile_arguments(&part(&mut input)?, &mut buffers)?);
    } else if !input.is_empty() {
        tile = Some(tile_parts(request, &mut input)?);
    }
    if !input.is_empty() {
        return None;
    }
    Some(Pair {
        buffers,
        masks,
        // Metal's length beside one BGRA8 colour counts the struct from byte 8. A pass of one word
        // is known by 4 as well.
        bytes: match imageblock {
            0 => bytes.into(),
            4 => 4,
            size => 8 + size,
        },
        imageblock,
        stores_memory: stores_memory && !unnamed_stores,
        unnamed_stores,
        writes_memory: flagged(&driver, FRAGMENT_WRITES | VERTEX_WRITES),
        geometry_writes: flagged(&driver, VERTEX_WRITES),
        writes_textures: written_textures(&driver),
        point_size: writes_point_size(&driver)?,
        driver,
        vs,
        fs,
        tile,
        tile_arguments: arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records(parts: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for part in parts {
            out.extend_from_slice(&(part.len() as u32).to_le_bytes());
            out.extend_from_slice(part);
        }
        out
    }

    #[test]
    fn a_refused_render_pipeline_says_why() {
        use crate::agx_compiler::keep_reason;
        let request = records(&[b"a request nobody else makes", b"state", b"vs", b"fs"]);
        let error = || crate::render::refused_native(Some(&request)).to_string();
        let silent = crate::render::missing_native().to_string();
        assert_eq!(error(), silent);
        let sent = frame(&request, accepted());
        keep_reason(&sent, Some(b"ValueError: a tile function reads a depth sample"));
        assert_eq!(
            error(),
            "isim_import_render (native AGX required) failed: the compiler refused it: \
             ValueError: a tile function reads a depth sample"
        );
        assert_eq!(crate::render::refused_native(None).to_string(), silent);
        // A mesh pipeline's error is the same, and says why where the runtime or the driver refused.
        use crate::render::{agx::Unmade, unmade};
        assert_eq!(unmade(Unmade::NoReply, Some(&request)).to_string(), error());
        assert_eq!(
            unmade(Unmade::Refused("why".into()), Some(&request)).to_string(),
            "isim_import_render (native AGX required) failed: not imported: why"
        );
        // An answer since: the reason goes with the refusal.
        keep_reason(&sent, None);
        assert_eq!(error(), silent);
    }

    #[test]
    fn dynamic_libraries_follow_the_accept_record() {
        let plain = records(&[b"txt", b"state", b"vs", b""]);
        assert_eq!(frame(&plain, None), plain);
        let accepted = [plain.clone(), records(&[b"RC"])].concat();
        assert_eq!(frame(&plain, Some(b"RC")), accepted);
        // The consumer's library record moves behind the accept record.
        let linked = [plain.clone(), records(&[b"libs"])].concat();
        assert_eq!(frame(&linked, Some(b"RC")), [accepted, records(&[b"libs"])].concat());
        // A driver without an accept record takes no libraries.
        assert_eq!(frame(&linked, None), plain);
        assert!(frame(b"", Some(b"RC")).is_empty());
        // A short request is passed whole, as before.
        assert_eq!(frame(b"\x09\0\0\0txt", None), b"\x09\0\0\0txt");
    }

    /// A reply to `request` of `bytes` colour bytes, no buffers, and `fs`.
    fn reply(request: &[u8], bytes: u8, fs: &[u8]) -> Vec<u8> {
        let mut out = b"AGX1".to_vec();
        out.extend_from_slice(&Sha256::digest(request));
        out.extend_from_slice(&[0; 16]);
        out.extend_from_slice(&[bytes, 0]);
        // A v1 linkage that writes no point size (writes_point_size).
        let drv = driver(&[1, 0, 4, 0, 0]);
        for part in [&drv[..], b"vs", fs] {
            out.extend_from_slice(&(part.len() as u32).to_le_bytes());
            out.extend_from_slice(part);
        }
        out
    }

    #[test]
    fn colour_bytes() {
        let request = b"request";
        assert_eq!(parse(request, &reply(request, 4, b"fs")).unwrap().bytes, 4);
        // A pair without colour attachments has no colour bytes.
        let pair = parse(request, &reply(request, 0, b"")).unwrap();
        assert!(pair.bytes == 0 && pair.fs.is_empty());
        // So has a depth-only fragment; no sample holds more than eight 16-byte colours.
        assert_eq!(parse(request, &reply(request, 0, b"fs")).unwrap().bytes, 0);
        assert_eq!(parse(request, &reply(request, 128, b"fs")).unwrap().bytes, 128);
        assert!(parse(request, &reply(request, 129, b"fs")).is_none());
    }

    #[test]
    fn a_tile_function_that_waits_for_its_tile_has_three_more_parts() {
        let request = b"request";
        let kernel = |request: &[u8]| {
            let mut out = b"AGX1".to_vec();
            out.extend_from_slice(&Sha256::digest(request));
            out.extend(records(&[b"ISC1", b"code"]));
            out
        };
        let layout = |flags: u8| [&b"TILC"[..], &[1, flags, 30, 29, 28, 1, 9, 0, 3]].concat();
        let whole = |parts: &[&[u8]]| [reply(request, 4, b"fs"), records(parts)].concat();
        let back = reply(request, 4, b"back");
        let (code, other) = (kernel(request), kernel(b"other"));
        let tile = parse(request, &whole(&[&layout(7), &code, &back])).unwrap().tile.unwrap();
        assert_eq!(tile.restore.unwrap().fs, b"back");
        assert_eq!((tile.layout.pixel_bytes, tile.layout.arguments), (9, vec![3]));
        let tile = parse(request, &whole(&[&layout(5), &code, b""])).unwrap().tile.unwrap();
        assert!(tile.restore.is_none());
        let edges = |flags| parse(request, &whole(&[&layout(flags), &code, &back])).unwrap().tile.unwrap().layout.edges;
        assert!(edges(23) && !edges(7));
        let layered = |flags| parse(request, &whole(&[&layout(flags), &code, &back])).unwrap().tile.unwrap().layout.layered;
        assert!(layered(39) && !layered(23));
        let nested = whole(&[&layout(5), &code, b""]);
        for bad in [
            &[&layout(7)[..], &code, b""][..], // no restore program where the flag says one
            &[&layout(5), &code, &back],       // one where it says none
            &[&layout(7), &code],
            &[&layout(7), &code, &back, b"more"],
            &[&layout(7), &other, &back],      // another request's
            &[&layout(7), &code, &reply(b"other", 4, b"back")],
            &[&layout(7), &code, &nested],
            &[&layout(7)[..12], &code, &back],
            &[&layout(71), &code, &back],
            &[b"", &code, &back],
        ] {
            assert!(parse(request, &whole(bad)).is_none());
        }
        assert!(parse(request, &reply(request, 4, b"fs")).unwrap().tile.is_none());
    }

    #[test]
    fn a_fragment_functions_threadgroup_arguments_follow_its_pair() {
        let request = b"x";
        let slots = reply_slots(request, &[(0, 30), (1, 0), (1, 30)]);
        // The reply ends with the length of the fragment program it has none of.
        let vertex_only = slots.strip_suffix(&[0; 4]).unwrap();
        let with = |part: &[u8]| parse(request, &[vertex_only, &records(&[b"fs", part])].concat());
        let good = b"TMEM\x01\x1e\x02\x05\x02";
        let pair = with(good).unwrap();
        assert_eq!(pair.fs, b"fs");
        assert_eq!(pair.buffers, [(0, 30), (1, 0), (1, TILE_MEMORY_SLOT)]);
        assert_eq!(pair.tile_arguments.as_deref(), Some(&[5, 2][..]));
        assert!(pair.tile.is_none());
        for part in [
            &b"TMEM\x02\x1e\x01\x05"[..], // a later version
            b"TMEM\x01\x1d\x01\x05",      // a slot the function does not have
            b"TMEM\x01\x1e\x02\x05",      // fewer than it counts
            b"TMEM\x01\x1e\x02\x05\x05",
            b"TMEM\x01\x1e\x01\x1f",
            b"TMEM\x01\x1e\x00",
        ] {
            assert!(with(part).is_none(), "{part:?}");
        }
        // The arguments are a fragment function's, so its program is there too.
        assert!(parse(request, &[&slots[..], &records(&[good])].concat()).is_none());
        assert!(parse(request, &slots).unwrap().tile_arguments.is_none());
    }

    fn driver(link: &[u8]) -> Vec<u8> {
        let mut d = b"g17s".to_vec();
        d.extend(3u32.to_le_bytes());
        d.extend(b"ISR");
        d.extend(link);
        d
    }

    #[test]
    fn explicit_word_requires_both_markers_and_a_bounded_record() {
        let build = |chip: &[u8], tag: u8, records: &[u8]| {
            let mut driver = chip.to_vec();
            driver.extend(((records.len() + 4) as u32).to_le_bytes());
            driver.extend(b"ISR2");
            driver.extend(records);
            driver.extend([1, 0, 4, 0, 0]);
            let mut out = reply(b"r", tag, b"fs");
            out.truncate(54);
            out.extend(self::records(&[&driver, b"vs", b"fs"]));
            out
        };
        let word = [1, 0x15, 1, 0, 4];
        for chip in [b"g15g", b"g15s", b"g16g", b"g17p", b"g17g", b"g17s"] {
            let p = parse(b"r", &build(chip, 0x84, &word)).unwrap();
            assert_eq!((p.imageblock, p.bytes), (4, 4));
            let p = parse(b"r", &build(chip, 0x84, &[1, 0x15, 1, 0, 24])).unwrap();
            assert_eq!((p.imageblock, p.bytes), (24, 32));
            for (flag, stores) in [(0, false), (1, true)] {
                let pixel = [1, 0x12, 8, 0, 1, 1, 0, 0, 0, flag, 0, 0];
                assert_eq!(parse(b"r", &build(chip, 4, &pixel)).unwrap().stores_memory, stores);
            }
            // Stores that no buffer of a tile function shows are told apart, and no fewer are waited for.
            let mut reply = build(chip, 4, &[1, 0x12, 8, 0, 1, 1, 0, 0, 0, 1, 0, 0]);
            let all = |p: Pair| (p.stores_memory, p.unnamed_stores, p.writes_memory, p.buffers.len());
            assert_eq!(all(parse(b"r", &reply).unwrap()), (true, false, true, 0));
            reply[53] = 0x80;
            assert_eq!(all(parse(b"r", &reply).unwrap()), (false, true, true, 0));
            assert!(parse(b"r", &build(chip, 4, &word)).is_none());
        }
        // The fragment's flag and the vertex function's, beside others, on each chip.
        for chip in [b"g15s", b"g16g", b"g17p", b"g17s"] {
            let writes = |recipe: &[u8]| {
                let pair = parse(b"r", &build(chip, 4, recipe)).unwrap();
                (pair.writes_memory, pair.geometry_writes)
            };
            for (flags, stores) in [
                (0, (false, false)),
                (1, (true, false)),
                (8, (true, true)),
                (9, (true, true)),
                (2 | 4 | 16, (false, false)),
            ] {
                let pixel = [2, 0x21, 1, 0, 7, 0x12, 8, 0, 1, 1, 0, 0, 0xff, flags, 0, 0];
                assert_eq!(writes(&pixel), stores);
            }
            assert_eq!(writes(&[0]), (false, false));
            // The textures it writes, without and with their types; a version of its own names none.
            let textures = |recipe: &[u8]| parse(b"r", &build(chip, 4, recipe)).unwrap().writes_textures;
            assert_eq!(textures(&[0]), 0);
            assert_eq!(textures(&[2, 0x21, 1, 0, 7, 0x32, 5, 0, 1, 0b1010, 0, 0, 0x80]), 0x8000_000a);
            let mut typed = vec![1, 0x32, 17, 0, 2, 4, 0, 0, 0, 4];
            typed.extend([0; 11]);
            assert_eq!(textures(&typed), 4);
            typed[4] = 3;
            assert_eq!(textures(&typed), u32::MAX);
            assert_eq!(textures(&[1, 0x32, 3, 0, 1, 4, 0]), u32::MAX);
        }
        assert!(parse(b"r", &build(b"g18x", 0x84, &word)).is_none());
        for bad in [
            &word[..4],
            &[1, 0x15, 1, 0, 12],
            &[1, 0x15, 1, 0, 0],
            &[1, 0x15, 1, 0, 68],
            &[1, 0x15, 2, 0, 4, 4],
            &[1, 0x15, 1, 0, 4, 0],
            &[2, 0x15, 1, 0, 4, 0x15, 1, 0, 4],
            &[1, 0x15, 255, 255, 4],
        ] {
            for chip in [b"g15g", b"g15s", b"g16g", b"g17p", b"g17g", b"g17s"] {
                assert!(parse(b"r", &build(chip, 0x84, bad)).is_none());
            }
        }
    }

    #[test]
    fn point_size_from_linkage_flags() {
        assert_eq!(writes_point_size(&driver(&[1, 1, 5, 0, 0])), Some(true));
        assert_eq!(writes_point_size(&driver(&[1, 2, 5, 1, 0])), Some(false));
        let v2 = |flags| driver(&[2, flags, 5, 0, 0, 0, 0]);
        assert_eq!(writes_point_size(&v2(5)), Some(true));
        assert_eq!(writes_point_size(&v2(4)), Some(false));
        assert!(selects_viewport(&v2(4)) && selects_viewport(&v2(5)));
        assert!(!selects_viewport(&v2(1)) && !selects_viewport(&v2(0b11011)));
    }

    /// A vertex-only reply with `slots` dense (stage, Metal index) buffers.
    fn reply_slots(request: &[u8], slots: &[(u8, u8)]) -> Vec<u8> {
        let mut r = b"AGX1".to_vec();
        r.extend(Sha256::digest(request));
        r.extend([0; 16]);
        r.extend([4, slots.len() as u8]);
        r.extend(slots.iter().flat_map(|&(stage, index)| [stage, index]));
        for part in [driver(&[1, 0, 4, 0, 0]), vec![0; 8]] {
            r.extend((part.len() as u32).to_le_bytes());
            r.extend(part);
        }
        r.extend([0; 4]);
        r
    }

    #[test]
    fn dense_buffers_up_to_metal_slots() {
        let thirty_one: Vec<_> = (0..31).map(|i| (1, i)).collect();
        let pair = parse(b"r", &reply_slots(b"r", &thirty_one)).unwrap();
        assert_eq!(pair.buffers.len(), 31);
        assert!(!pair.point_size);
        let both: Vec<_> = [(0, 0)].into_iter().chain(thirty_one.iter().copied()).collect();
        assert_eq!(parse(b"r", &reply_slots(b"r", &both)).unwrap().buffers.len(), 32);
        // Metal's 31 buffers in each stage: 62 dense buffers, 30 of them pushed.
        let all: Vec<_> = (0..31).map(|i| (0, i)).chain(thirty_one).collect();
        assert_eq!(parse(b"r", &reply_slots(b"r", &all)).unwrap().buffers.len(), 62);
        assert!(parse(b"r", &reply_slots(b"r", &[(1, 31)])).is_none());
        // Table 2 is an object function's (mesh pipelines): a render pair that
        // names it is refused at load, not here. Table 3 never parses.
        assert!(parse(b"r", &reply_slots(b"r", &[(3, 0)])).is_none());
        assert!(parse(b"r", &reply_slots(b"r", &[(1, 2), (1, 1)])).is_none());
    }

    #[test]
    fn malformed_linkage_is_refused() {
        assert_eq!(writes_point_size(&driver(&[3, 1, 5, 0, 0])), None);
        assert!(!selects_viewport(&driver(&[3, 4, 5, 0, 0])) && !selects_viewport(b"g17s"));
        assert_eq!(writes_point_size(&driver(&[1])), None);
        assert_eq!(writes_point_size(&driver(&[])), None);
        assert_eq!(writes_point_size(b"g17s"), None);
        let mut long = driver(&[1, 1, 5, 0, 0]);
        long[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(writes_point_size(&long), None);
    }
}
