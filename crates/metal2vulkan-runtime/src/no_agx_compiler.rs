//! `agx_compiler` off unix, where there is no live AGX compiler: it serves only the native AGX
//! path, which is unix-only (`render::agx`). Each answer is the one the live compiler gives with
//! no server or compiler to ask: nothing is prefetched, deferred or running.

use std::sync::Arc;

/// The app loaded `library`: off unix there is no server to tell, which changes nothing.
pub fn prefetch(_: &[u8]) {}

/// Called, from the thread that compiled it, for each caller that deferred a pipeline to a live
/// compile ([`deferring`]); off unix none does.
pub type Waker = Arc<dyn Fn() + Send + Sync>;

/// Runs `f`. Off unix no request is compiled live, so none is deferred: `wake` is never called
/// and no digest is returned.
pub fn deferring<R>(_: Waker, f: impl FnOnce() -> R) -> (R, Option<[u8; 32]>) {
    (f(), None)
}

/// Whether this thread deferred a compile in the current [`deferring`]: never off unix.
pub fn deferred() -> bool {
    false
}

/// Whether the deferred compile of a request digest is over: off unix none runs, so every one is.
pub fn ready(_: &[u8; 32]) -> bool {
    true
}
