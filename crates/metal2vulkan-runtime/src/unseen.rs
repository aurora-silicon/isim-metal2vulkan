// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! What the commands of a segment wrote that a vertex function may not see yet: the fact a render
//! pass's first barrier, and a dispatch's after a render pass, are as narrow as.
//!
//! A tile-based GPU runs a pass's vertex work on one unit and its fragments on another, so the
//! vertex work of a pass can run while the fragments of the pass before it do, unless a barrier
//! between them makes it wait. One that orders every command before every command
//! ([`Reach::Commands`]) does, and Metal has none such: it orders a pass after another by the
//! textures the two share, at the stages that touch them, and passes of one frame share the
//! texture the first renders and a fragment function of the second samples.
//!
//! So the runtime keeps, since the last barrier that reached every command, the textures the
//! passes and the dispatches wrote, and whether they wrote anything else. Where they did not, the
//! next pass's first barrier orders everything before it before the pass's fragments alone
//! ([`Reach::Fragments`]), and a dispatch after a pass's end orders it before the dispatches alone
//! ([`Reach::Compute`]). Neither reaches a vertex stage, and no write before them can matter to one
//! but through a texture it reads, so the writes stay here, and a draw whose vertex stages may
//! read one of them, or may write what an earlier command still reads, has a barrier that reaches
//! every command before it, which ends a rendering that has begun
//! (`RenderCommandEncoder::vertex_waits`). What else a vertex stage reads, its buffers, indices and
//! indirect arguments, is memory no such command wrote.
//!
//! A texture over a buffer, or in a surface's memory, counts as memory: what else lies there is
//! read under another name. One placed in a heap is kept by name, though another placement may lie
//! over its bytes (`crate::alias`). What a command wrote there is nothing to that one, which holds
//! undefined contents until a write of its own, kept here in its turn; but a program may read it
//! all the same, so while a placed texture is here a draw whose vertex stages read a placement
//! whose bytes another's meet waits too ([`Unseen::placed`]). A barrier that reaches every command,
//! a segment's end among them, starts over, so nothing is here at a command buffer's start.

use crate::command::Owed;
use crate::record::Reach;

/// The most textures kept by name; past them the writes count as memory. The passes of a frame of
/// iOS's write a few tens.
const MOST: usize = 64;

/// What was written since the last barrier that reached every command.
#[derive(Debug, Default)]
pub(crate) struct Unseen {
    /// The hazard id (`Texture::hazard_id`) of each texture written.
    textures: Vec<u32>,
    /// One of them is placed in a heap.
    placed: bool,
    /// Something else was.
    memory: bool,
    /// A render pass's first barrier since then left its vertex stages out.
    narrowed: bool,
}

impl Unseen {
    /// A barrier reached every command: every write before it is seen.
    pub(crate) fn seen(&mut self) {
        self.textures.clear();
        (self.placed, self.memory, self.narrowed) = (false, false, false);
    }

    /// A render pass's first barrier reaches its fragments alone.
    pub(crate) fn narrowed(&mut self) {
        self.narrowed = true;
    }

    /// A command wrote the texture of hazard id `texture`: memory that is reached as a texture
    /// alone, its own or, where `placed`, its heap's.
    pub(crate) fn texture(&mut self, texture: u32, placed: bool) {
        self.placed |= placed;
        if self.textures.contains(&texture) {
            return;
        }
        match self.textures.len() < MOST {
            true => self.textures.push(texture),
            false => self.memory(),
        }
    }

    /// A command wrote anything else.
    pub(crate) fn memory(&mut self) {
        self.memory = true;
    }

    /// Whether nothing but textures was written, so a barrier may leave the vertex stages out.
    pub(crate) fn textures_alone(&self) -> bool {
        !self.memory
    }

    /// Whether the vertex stages of the pass that records wait for the commands before it: no
    /// barrier left them out since the last one that reached every command.
    pub(crate) fn vertices_wait(&self) -> bool {
        !self.narrowed
    }

    /// Whether one of the textures is placed in a heap, whose bytes another placement's may meet.
    pub(crate) fn placed(&self) -> bool {
        self.placed
    }

    /// Whether the texture of hazard id `texture` is.
    pub(crate) fn holds(&self, texture: u32) -> bool {
        self.textures.contains(&texture)
    }

    /// What a render pass's first barrier reaches, `owed` what the commands before it owe: the
    /// pass's fragments alone after a pass or a compute encoder that wrote textures alone; every
    /// command after anything else, a command that owes nothing among it, which may be one this
    /// does not keep the writes of.
    pub(crate) fn pass(&self, owed: Option<Owed>) -> Reach {
        match owed {
            Some(Owed::PassEnd | Owed::EncoderEnd) if self.textures_alone() => Reach::Fragments,
            _ => Reach::Commands,
        }
    }

    /// What a barrier that reaches `reach` is recorded as where it pays one owed after a render
    /// pass, which orders the pass before what follows it whatever pays it: for dispatches, every
    /// command before every later dispatch, where textures alone were written; else every
    /// command.
    pub(crate) fn after_pass(&self, reach: Reach) -> Reach {
        match reach {
            Reach::Dispatches { indirect } if self.textures_alone() => Reach::Compute { indirect },
            Reach::Host => Reach::Host,
            _ => Reach::Commands,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Unseen, MOST};
    use crate::command::Owed;
    use crate::record::Reach;

    /// Passes and dispatches that write textures alone leave a pass's first barrier to its
    /// fragments and a dispatch's after a pass to the dispatches; a write of anything else, or a
    /// cause that is not their end, does not.
    #[test]
    fn only_writes_of_textures_narrow_a_barrier() {
        let mut unseen = Unseen::default();
        for owed in [Owed::PassEnd, Owed::EncoderEnd] {
            unseen.seen();
            unseen.texture(7, false);
            assert!(matches!(unseen.pass(Some(owed)), Reach::Fragments));
            unseen.memory();
            assert!(matches!(unseen.pass(Some(owed)), Reach::Commands));
            // A texture written after it takes nothing back.
            unseen.texture(8, false);
            assert!(matches!(unseen.pass(Some(owed)), Reach::Commands));
        }
        unseen.seen();
        for owed in [
            None,
            Some(Owed::Unbound),
            Some(Owed::ArenaPiece),
            Some(Owed::Other),
        ] {
            assert!(matches!(unseen.pass(owed), Reach::Commands));
        }
        for indirect in [false, true] {
            let reach = Reach::Dispatches { indirect };
            assert!(
                matches!(unseen.after_pass(reach), Reach::Compute { indirect: i } if i == indirect)
            );
        }
        assert!(matches!(
            unseen.after_pass(Reach::Commands),
            Reach::Commands
        ));
        assert!(matches!(unseen.after_pass(Reach::Host), Reach::Host));
        unseen.memory();
        let reach = Reach::Dispatches { indirect: true };
        assert!(matches!(unseen.after_pass(reach), Reach::Commands));
    }

    /// Every texture written since the last barrier that reached every command is kept, through
    /// the barriers that did not; past the most kept, the writes count as memory.
    #[test]
    fn the_textures_written_are_kept_until_every_command_sees_them() {
        let mut unseen = Unseen::default();
        assert!(unseen.vertices_wait());
        for id in (0..MOST as u32).chain(0..4) {
            unseen.texture(id, false);
        }
        unseen.narrowed();
        assert!(!unseen.vertices_wait() && unseen.textures_alone());
        assert!(unseen.holds(0) && unseen.holds(MOST as u32 - 1) && !unseen.holds(MOST as u32));
        unseen.texture(MOST as u32, false);
        assert!(!unseen.textures_alone());
        unseen.seen();
        assert!(unseen.textures_alone() && unseen.vertices_wait() && !unseen.holds(0));
    }

    /// A placed texture narrows a barrier as another does, and is known for one until every
    /// command sees it, kept by name before or not.
    #[test]
    fn a_placed_texture_is_known_until_every_command_sees_it() {
        let mut unseen = Unseen::default();
        unseen.texture(7, false);
        assert!(!unseen.placed());
        unseen.texture(7, true);
        unseen.texture(8, false);
        assert!(unseen.placed() && unseen.textures_alone());
        assert!(matches!(unseen.pass(Some(Owed::PassEnd)), Reach::Fragments));
        unseen.seen();
        assert!(!unseen.placed());
    }
}
