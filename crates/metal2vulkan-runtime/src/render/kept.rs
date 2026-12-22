//! A native render pipeline state's compiler request, kept for the content a pass asks for after
//! the state was made: the state's own with the pass's colours
//! ([`RenderPipelineState::native_for_pass`](super::RenderPipelineState::native_for_pass)).
//!
//! The request is the consumer's (`Device::native_render_pipeline_state`): records of a `u32`
//! length and its bytes, which are the descriptor's text, its state's text, a library for each
//! stage, and the dynamic libraries they load. The two texts alone name the colours. A function
//! holds its library only as long as the application does, so the state keeps the records, equal
//! ones once for every state: an application makes hundreds of pipelines of one library.
use metal2vulkan::pipeline::ColorAttachmentDescriptor;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

/// A descriptor's colour attachments, by index.
pub(super) type Colors = [Option<ColorAttachmentDescriptor>; 8];

/// A request in its records.
pub(super) struct Kept {
    /// The descriptor's text: `colors ["0:BGRA8Unorm+blend", ...] depth ...`, then the functions'
    /// lines. A tile function's begins `tile colors [`.
    text: String,
    /// The state's text, whose first line is the colour attachments' `Debug`.
    state: String,
    /// The records after them.
    libraries: Vec<Arc<[u8]>>,
}

/// The records states keep, by length.
static RECORDS: LazyLock<Mutex<HashMap<usize, Vec<Weak<[u8]>>>>> = LazyLock::new(Default::default);

/// `record`, the one kept already where a state keeps an equal one.
fn shared(record: &[u8]) -> Arc<[u8]> {
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    if !records.contains_key(&record.len()) {
        // A length no state has: the time to forget the lengths of records nobody keeps.
        records.retain(|_, kept| kept.iter().any(|one| one.strong_count() != 0));
    }
    let same = records.entry(record.len()).or_default();
    same.retain(|one| one.strong_count() != 0);
    if let Some(one) = (same.iter().filter_map(Weak::upgrade)).find(|one| **one == *record) {
        return one;
    }
    let one: Arc<[u8]> = record.into();
    same.push(Arc::downgrade(&one));
    one
}

/// The first record of `input`, which it leaves at the next. `None` for a length past its end.
fn record<'a>(input: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (length, rest) = input.split_first_chunk::<4>()?;
    let (record, rest) = rest.split_at_checked(u32::from_le_bytes(*length) as usize)?;
    *input = rest;
    Some(record)
}

/// `colors` as a request's text names them: `0:BGRA8Unorm+blend`, by index.
pub(super) fn names(colors: &Colors) -> Vec<String> {
    (colors.iter().enumerate())
        .filter_map(|(at, color)| {
            let color = color.as_ref()?;
            let blend = if color.blending_enabled { "+blend" } else { "" };
            Some(format!("{at}:{:?}{blend}", color.pixel_format))
        })
        .collect()
}

/// [`names`] quoted, between the text's brackets.
fn quoted(colors: &Colors) -> String {
    let names: Vec<String> = names(colors)
        .iter()
        .map(|name| format!("{name:?}"))
        .collect();
    names.join(", ")
}

impl Kept {
    /// `request`'s records. `None` for bytes that are not at least a text, a state and two
    /// libraries.
    pub(super) fn of(mut request: &[u8]) -> Option<Self> {
        let input = &mut request;
        let mut text = || String::from_utf8(record(input)?.to_vec()).ok();
        let (text, state) = (text()?, text()?);
        let mut libraries = Vec::new();
        while !input.is_empty() {
            libraries.push(shared(record(input)?));
        }
        (libraries.len() >= 2).then_some(Kept {
            text,
            state,
            libraries,
        })
    }

    /// The request of the same descriptor with the colours `to` for its own, `from`. `None` where
    /// the texts do not name `from`.
    pub(super) fn with_colors(&self, from: &Colors, to: &Colors) -> Option<Vec<u8>> {
        let (before, rest) = self.text.split_once("colors [")?;
        let (named, after) = rest.split_once(']')?;
        if !matches!(before, "" | "tile ") || named != quoted(from) {
            return None;
        }
        let (colors, state) = self.state.split_once('\n')?;
        if colors != format!("{from:?}") {
            return None;
        }
        let text = format!("{before}colors [{}]{after}", quoted(to));
        let state = format!("{to:?}\n{state}");
        let mut request = Vec::new();
        for record in [text.as_bytes(), state.as_bytes()]
            .into_iter()
            .chain(self.libraries.iter().map(|library| &**library))
        {
            request.extend_from_slice(&(record.len() as u32).to_le_bytes());
            request.extend_from_slice(record);
        }
        Some(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::metal::PixelFormat;

    /// The colours of `formats`, by index.
    fn colors(formats: &[Option<PixelFormat>]) -> Colors {
        std::array::from_fn(|at| (formats.get(at)?).map(ColorAttachmentDescriptor::new))
    }

    /// The request mtlvk writes for a descriptor of `colors`, which its text names `named`.
    fn request(named: &str, colors: &Colors, libraries: &[&[u8]]) -> Vec<u8> {
        let text = format!("{named} depth 260 stencil 260 samples 1\nvert: v\nfrag: f\n");
        let state = format!("{colors:?}\nNone\nconstants [1]\n");
        let mut out = Vec::new();
        for record in [text.as_bytes(), state.as_bytes()].iter().chain(libraries) {
            out.extend_from_slice(&(record.len() as u32).to_le_bytes());
            out.extend_from_slice(record);
        }
        out
    }

    #[test]
    fn a_request_with_a_passes_colours_is_the_one_of_the_descriptor_with_them() {
        let (bgra, rg) = (
            Some(PixelFormat::BGRA8UnormSRGB),
            Some(PixelFormat::RG16Float),
        );
        let mut blended = colors(&[bgra, rg]);
        blended[0].as_mut().unwrap().blending_enabled = true;
        let mut first = blended;
        first[1] = None;
        let libraries: [&[u8]; 3] = [b"vertex library", b"fragment library", b"dynamic"];
        let both = r#"colors ["0:BGRA8UnormSRGB", "1:RG16Float"]"#;
        for (from, was, to, is) in [
            // Maps: its one colour, in a pass of depth and stencil attachments alone.
            (
                colors(&[bgra]),
                r#"colors ["0:BGRA8UnormSRGB"]"#,
                colors(&[]),
                "colors []",
            ),
            (
                colors(&[bgra, rg]),
                both,
                colors(&[bgra]),
                r#"colors ["0:BGRA8UnormSRGB"]"#,
            ),
            (
                colors(&[bgra]),
                r#"colors ["0:BGRA8UnormSRGB"]"#,
                colors(&[bgra, rg]),
                both,
            ),
            (
                blended,
                r#"colors ["0:BGRA8UnormSRGB+blend", "1:RG16Float"]"#,
                first,
                r#"colors ["0:BGRA8UnormSRGB+blend"]"#,
            ),
            (
                colors(&[]),
                "colors []",
                colors(&[None, rg]),
                r#"colors ["1:RG16Float"]"#,
            ),
        ] {
            for head in ["", "tile "] {
                let kept = Kept::of(&request(&format!("{head}{was}"), &from, &libraries)).unwrap();
                let made = kept.with_colors(&from, &to).expect("the other request");
                assert_eq!(made, request(&format!("{head}{is}"), &to, &libraries));
            }
        }
    }

    #[test]
    fn texts_that_do_not_name_the_colours_make_no_request() {
        let bgra = Some(PixelFormat::BGRA8Unorm);
        let (one, two, none) = (colors(&[bgra]), colors(&[bgra, bgra]), colors(&[]));
        let named = r#"colors ["0:BGRA8Unorm"]"#;
        let libraries: [&[u8]; 2] = [b"v", b"f"];
        let kept = |named: &str, of| Kept::of(&request(named, of, &libraries)).unwrap();
        assert!(kept(named, &one).with_colors(&one, &none).is_some());
        // Another descriptor's texts, one of them another's, and a request of another kind.
        assert!(kept(named, &one).with_colors(&two, &none).is_none());
        assert!(kept(named, &two).with_colors(&one, &none).is_none());
        assert!(kept("colors []", &one).with_colors(&one, &none).is_none());
        assert!(kept(&format!("mesh {named}"), &one)
            .with_colors(&one, &none)
            .is_none());
        // Cut short, and without a fragment library's record.
        let whole = request(named, &one, &libraries);
        assert!(Kept::of(&whole[..whole.len() - 1]).is_none());
        assert!(Kept::of(&request(named, &one, &libraries[..1])).is_none());
        assert!(Kept::of(b"").is_none());
    }

    #[test]
    fn states_of_one_library_keep_it_once_and_only_while_they_live() {
        let (library, other) = (vec![7u8; 54_321], vec![8u8; 54_321]);
        let of =
            |libraries: &[&[u8]]| Kept::of(&request("colors []", &colors(&[]), libraries)).unwrap();
        let (first, second) = (of(&[&library, &other]), of(&[&other, &library]));
        assert!(Arc::ptr_eq(&first.libraries[0], &second.libraries[1]));
        assert!(Arc::ptr_eq(&first.libraries[1], &second.libraries[0]));
        assert!(!Arc::ptr_eq(&first.libraries[0], &first.libraries[1]));
        let gone = Arc::downgrade(&first.libraries[0]);
        drop((first, second));
        assert!(gone.upgrade().is_none());
    }
}
