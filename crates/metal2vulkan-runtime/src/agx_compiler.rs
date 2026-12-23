//! The live AGX compiler that mtlvk asks for a native pipeline its
//! ahead-of-time cache lacks.
//!
//! `ISIM_AGX_SOCKET` names a server that answers one request per connection
//! (`tests/metal/native/oncc.py serve`, `bridge.py`): the request goes in, the
//! write side closes, the reply comes back until end of file. mtlvk talks to
//! that server directly, so no process starts on the app's critical path.
//! Without a reachable server, `ISIM_AGX_COMPILER` runs once per request with
//! the request on stdin and the reply on stdout. The reply is only bytes here:
//! callers check that it names the digest of their request. A server's refusal
//! may say why; [`refusal`] keeps that reason for the pipeline's error.
//!
//! [`prefetch`] tells the server which library the app just loaded, so it can
//! compile ahead the pipelines it has seen use it.
//!
//! [`deferring`] lets a caller go on while the compiler works: a connection
//! serving an app answers its other messages, and its other threads' pipelines
//! compile at the same time, instead of queueing behind one compile.
//!
//! [`ahead`] starts a request's compile before any pipeline asks for it (a kernel
//! at LIB_NEW). Every compile of a request digest is one entry of one table: a
//! pipeline that asks while it runs joins it, whether it defers or waits, and one
//! that asks after gets its reply. No request is asked twice while its compile
//! runs. Compiles that a pipeline waits for take their turn before compiles ahead.
//!
//! The table keeps only what the compiler said about a request: a reply, or a
//! refusal (a server's [`REFUSAL`] or closed connection, a compiler's exit 1, a
//! reply that does not parse). A compiler that could not answer ([`Asked::failed`]:
//! no server or compiler to reach, a broken or timed-out connection, another exit,
//! or a server that gave up on a temporary failure) says nothing about it: that
//! request is asked again after [`FAILED_HOLD`]. Refusals are kept while the same
//! server process answers; a server in another process (a restart, a new payload)
//! is asked again for each of them.
use sha2::{Digest, Sha256};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// As the compiler's own clients: a server retries temporary failures before
/// it answers or refuses.
const TIMEOUT: Duration = Duration::from_secs(1800);

/// The selected compiler's reply to `request`, if it answers with at most
/// `max` bytes.
pub(crate) fn ask(request: &[u8], max: usize) -> Option<Vec<u8>> {
    let socket = std::env::var_os("ISIM_AGX_SOCKET");
    let tool = std::env::var_os("ISIM_AGX_COMPILER");
    ask_with(
        request,
        max,
        socket.as_deref().map(Path::new),
        tool.as_deref().map(Path::new),
    )
}

/// [`ask`] with the socket and the compiler given rather than read from the environment.
pub(crate) fn ask_with(
    request: &[u8],
    max: usize,
    socket: Option<&Path>,
    tool: Option<&Path>,
) -> Option<Vec<u8>> {
    ASKED.with(|a| a.set(Asked::default()));
    if request.is_empty() {
        return None;
    }
    let socket = socket.filter(|p| p.is_absolute());
    if let Some(conn) = socket.and_then(|p| UnixStream::connect(p).ok()) {
        let server = peer(&conn);
        saw_server(server);
        ASKED.with(|a| a.set(Asked { server, ..a.get() }));
        return over(conn, request, max);
    }
    match tool.filter(|p| p.is_absolute()) {
        Some(tool) => run(tool, request, max),
        // A server named but out of reach; with neither, nothing could ever answer.
        None if socket.is_some() => failed(),
        None => None,
    }
}

fn over(mut conn: UnixStream, request: &[u8], max: usize) -> Option<Vec<u8>> {
    let mut result = Vec::new();
    let done = conn
        .set_read_timeout(Some(TIMEOUT))
        .and_then(|()| conn.set_write_timeout(Some(TIMEOUT)))
        .and_then(|()| conn.write_all(request))
        .and_then(|()| conn.shutdown(std::net::Shutdown::Write))
        .and_then(|()| (&conn).take(max as u64 + 1).read_to_end(&mut result));
    if done.is_err() {
        return failed();
    }
    // A refusal closes the connection without a reply, or with one that says why.
    let why = result.strip_prefix(REFUSAL);
    keep_reason(request, why);
    if why.is_some_and(exhausted) {
        return failed();
    }
    (!result.is_empty() && !result.starts_with(REFUSAL) && result.len() <= max).then_some(result)
}

/// What the last [`ask_with`] on this thread met besides its reply.
#[derive(Clone, Copy, Default)]
struct Asked {
    /// The compiler could not answer, which says nothing about the request: a server named but
    /// out of reach, a connection that broke or timed out, a compiler that could not start or
    /// exited other than 0 or 1 (the worker, as `oncc_client.py` says: 75 for a timeout, 255 when
    /// ssh cannot reach the compile host), or a refusal that is a temporary failure ([`exhausted`]).
    failed: bool,
    /// The server process that answered, where the platform says ([`peer`]).
    server: Option<i32>,
}

thread_local! {
    static ASKED: Cell<Asked> = const { Cell::new(Asked { failed: false, server: None }) };
}

/// The compiler could not answer ([`Asked::failed`]): no reply.
fn failed() -> Option<Vec<u8>> {
    ASKED.with(|a| {
        a.set(Asked {
            failed: true,
            ..a.get()
        })
    });
    None
}

/// Whether a refusal's reason is `oncc.py`'s `Exhausted`, a temporary failure (a tool's timeout
/// or crash, a lost shell) that lasted through every retry the server made: the server sends
/// `Exhausted: temporary failure N times: ...`, and `oncc.py`'s client prints it after its own
/// words (`native compiler refused request: Exhausted: ...`). The server never remembers it either.
fn exhausted(why: &[u8]) -> bool {
    const EXHAUSTED: &[u8] = b"Exhausted: ";
    let why = why.trim_ascii();
    why.starts_with(EXHAUSTED)
        || why
            .windows(EXHAUSTED.len() + 2)
            .any(|w| w.starts_with(b": ") && w.ends_with(EXHAUSTED))
}

/// The process at the other end of `conn`: the one that made the server's socket listen.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn peer(conn: &UnixStream) -> Option<i32> {
    use std::os::fd::AsRawFd;
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut size = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: SO_PEERCRED writes a ucred, at most `size` bytes, to `cred`.
    let got = unsafe {
        libc::getsockopt(
            conn.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut cred).cast(),
            &mut size,
        )
    };
    (got == 0 && cred.pid > 0).then_some(cred.pid)
}

/// The process at the other end of `conn`: unknown here.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn peer(_: &UnixStream) -> Option<i32> {
    None
}

/// A connection reached the server in process `server`. One in another process than the last
/// (a restart, a new payload) may answer otherwise: the refusals kept are forgotten, and each
/// is asked again.
fn saw_server(server: Option<i32>) {
    let Some(server) = server else {
        return;
    };
    let mut compiles = COMPILES.lock().unwrap();
    let Compiles {
        live,
        refused,
        server: last,
        ..
    } = &mut *compiles;
    if last.replace(server).is_none_or(|last| last == server) {
        return;
    }
    for digest in refused.drain(..) {
        if matches!(live.get(&digest), Some(Live::Done(None, _))) {
            live.remove(&digest);
        }
    }
}

/// A refusal that says why (`oncc.py serve`): these bytes, then the reason in UTF-8 on one line.
/// Any other reply a caller does not take is a refusal too, saying nothing.
const REFUSAL: &[u8] = b"AGXR";

/// The most of a reason kept: the server sends at most 1024 bytes of it.
const REASON_MAX: usize = 1024;

/// Reasons kept, the oldest dropped first: as many as the server remembers refusals.
const KEEP_REASONS: usize = 4096;

/// Why the compiler refused each of the last [`KEEP_REASONS`] requests it refused saying why, by
/// request digest, oldest first.
#[derive(Default)]
struct Reasons {
    by_digest: HashMap<[u8; 32], Arc<str>>,
    order: VecDeque<[u8; 32]>,
}

static REASONS: LazyLock<Mutex<Reasons>> = LazyLock::new(Default::default);

/// Keeps why the compiler refused `request` (`why`: what followed [`REFUSAL`]), and forgets an
/// older reason for it when it answered otherwise.
pub(crate) fn keep_reason(request: &[u8], why: Option<&[u8]>) {
    let why = why
        .map(|why| {
            let text = String::from_utf8_lossy(&why[..why.len().min(REASON_MAX)]);
            text.split_whitespace().collect::<Vec<_>>().join(" ")
        })
        .filter(|why| !why.is_empty());
    // Nothing to forget: no digest of a request that may be megabytes.
    if why.is_none() && REASONS.lock().unwrap().by_digest.is_empty() {
        return;
    }
    let digest: [u8; 32] = Sha256::digest(request).into();
    let mut reasons = REASONS.lock().unwrap();
    let Reasons { by_digest, order } = &mut *reasons;
    match why {
        None => {
            if by_digest.remove(&digest).is_some() {
                order.retain(|d| *d != digest);
            }
        }
        Some(why) => {
            if by_digest.insert(digest, why.into()).is_none() {
                order.push_back(digest);
            }
            while order.len() > KEEP_REASONS {
                let old = order.pop_front().unwrap();
                by_digest.remove(&old);
            }
        }
    }
}

/// Why the compiler refused `request` (as [`ask`] sent it), if its last answer to it was a
/// refusal that said why, among the last [`KEEP_REASONS`]: a diagnostic for the program's log
/// and the pipeline's error, which nothing decides by.
pub(crate) fn refusal(request: &[u8]) -> Option<Arc<str>> {
    let digest: [u8; 32] = Sha256::digest(request).into();
    REASONS.lock().unwrap().by_digest.get(&digest).cloned()
}

/// Whether the selected driver's accept record names `form`.
pub(crate) fn takes(form: &str) -> bool {
    accepted().is_some_and(|forms| forms.split(|&b| b == b' ').any(|f| f == form.as_bytes()))
}

/// The longest list of recipe forms a driver may state, in bytes. iSim's worker and its server
/// take as much (`ACCEPT_LIMIT` in `tests/metal/native/worker.py`).
pub(crate) const ACCEPT_LIMIT: usize = 1024;

/// What is wrong with a driver's list of recipe forms, if anything is.
pub(crate) fn complaint(forms: &[u8]) -> Option<String> {
    let formats: [&[u8]; 3] = [b"ISR1", b"ISR2", b"ISC1"];
    match forms.len() {
        0 => Some("is empty".into()),
        n if n > ACCEPT_LIMIT => Some(format!(
            "has {n} bytes and may have {ACCEPT_LIMIT}, so it is left out"
        )),
        _ if forms.split(|&b| b == b' ').all(|f| formats.contains(&f)) => {
            Some("names formats and no feature".into())
        }
        _ => None,
    }
}

/// A driver's list of recipe forms, as a request may carry it. Without the list a request means a
/// driver that takes ISR1 alone, and most pipelines are refused, so the log says once what is
/// wrong with a list.
pub(crate) fn usable(forms: Vec<u8>) -> Option<Vec<u8>> {
    static SAID: std::sync::Once = std::sync::Once::new();
    if let Some(why) = complaint(&forms) {
        SAID.call_once(|| {
            eprintln!(
                "mtlvk: the driver's list of native forms {why}: expect native pipelines to be refused"
            );
        });
    }
    (1..=ACCEPT_LIMIT).contains(&forms.len()).then_some(forms)
}

/// The recipe forms the selected driver takes (`isim_recipe_accept`), read once.
/// A driver without the symbol takes ISR1 alone, which a request without the
/// record means.
pub(crate) fn accepted() -> Option<&'static [u8]> {
    static ACCEPT: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    ACCEPT
        .get_or_init(|| {
            let icd = std::ffi::CString::new(std::env::var_os("ISIM_AGX_ICD")?.as_bytes()).ok()?;
            // SAFETY: NOLOAD only finds the ICD the Vulkan instance already holds;
            // the symbol, where present, returns a static NUL-terminated string.
            unsafe {
                let handle = libc::dlopen(icd.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
                if handle.is_null() {
                    return None;
                }
                let symbol = libc::dlsym(handle, c"isim_recipe_accept".as_ptr());
                let text = (!symbol.is_null())
                    .then(|| {
                        let f: unsafe extern "C" fn() -> *const libc::c_char =
                            std::mem::transmute(symbol);
                        let p = f();
                        (!p.is_null()).then(|| std::ffi::CStr::from_ptr(p).to_bytes().to_vec())
                    })
                    .flatten();
                libc::dlclose(handle);
                text.and_then(usable)
            }
        })
        .as_deref()
}

/// A prefetch message (`tests/metal/native/oncc.py`): `PFT1`, flags (none: no
/// answer is awaited), the driver's accept record, the SHA-256 of each library.
pub(crate) fn prefetch_message(accept: Option<&[u8]>, libraries: &[[u8; 32]]) -> Vec<u8> {
    let accept = accept.unwrap_or_default();
    let mut message = Vec::with_capacity(12 + accept.len() + 32 * libraries.len());
    message.extend_from_slice(b"PFT1");
    message.extend_from_slice(&0u32.to_le_bytes());
    message.extend_from_slice(&(accept.len() as u32).to_le_bytes());
    message.extend_from_slice(accept);
    for library in libraries {
        message.extend_from_slice(library);
    }
    message
}

/// The app loaded `library` (LIB_NEW): let the live compiler's server compile
/// ahead the pipelines it has seen use it. A pipeline's reply is the same bytes
/// whether its request finds it cached, joins that compile or compiles itself;
/// this only moves the work off the app's critical path. Returns at once: the
/// digest and the message are made on a thread of their own, and a missing
/// server, or one that does not know the message, changes nothing.
pub fn prefetch(library: &[u8]) {
    let Some(socket) = std::env::var_os("ISIM_AGX_SOCKET")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    else {
        return;
    };
    let library = library.to_vec();
    let _ = std::thread::Builder::new()
        .name("agx-prefetch".into())
        .spawn(move || prefetch_to(&socket, accepted(), &library));
}

pub(crate) fn prefetch_to(socket: &Path, accept: Option<&[u8]>, library: &[u8]) {
    let message = prefetch_message(accept, &[Sha256::digest(library).into()]);
    let Ok(mut conn) = UnixStream::connect(socket) else {
        return;
    };
    saw_server(peer(&conn));
    let limit = Some(Duration::from_secs(10));
    if conn.set_write_timeout(limit).is_ok()
        && conn.set_read_timeout(limit).is_ok()
        && conn.write_all(&message).is_ok()
        && conn.shutdown(std::net::Shutdown::Write).is_ok()
    {
        // The answer only says how many pipelines were known: drain it.
        let _ = conn.read_to_end(&mut Vec::new());
    }
}

/// Called, from the thread that compiled it, for each caller that deferred a
/// pipeline to a live compile ([`deferring`]).
pub type Waker = Arc<dyn Fn() + Send + Sync>;

/// A compile running on a thread of its own.
struct Run {
    /// The callers that deferred to it.
    wakers: Vec<Waker>,
    /// Whether a pipeline waits for it: it then takes its turn to ask as a pipeline's
    /// compile, before any compile ahead ([`Asking`]).
    wanted: Arc<AtomicBool>,
    /// When [`ahead`] started it, until a pipeline asks for it.
    ahead: Option<Instant>,
}

/// A request's compile: running, done with its reply (`None`: refused) and, for a
/// compile ahead that no pipeline has asked for yet, when it was done, or failed
/// ([`Asked::failed`]) at that instant.
enum Live {
    Running(Run),
    Done(Option<Arc<Vec<u8>>>, Option<Instant>),
    Failed(Instant),
}

#[derive(Default)]
struct Compiles {
    live: HashMap<[u8; 32], Live>,
    /// Answered compiles, oldest first. Their callers come back as soon as they are
    /// woken, and an app keeps the pipelines it made, so only the last [`KEEP`]
    /// replies stay.
    answered: VecDeque<[u8; 32]>,
    /// Refused compiles, oldest first. An app may make a refused pipeline again
    /// every frame (Godot does), so a refusal stays far longer: the last
    /// [`KEEP_REFUSED`], about 3 MB, and none of them asks the same server again.
    refused: VecDeque<[u8; 32]>,
    /// Failed compiles and when, oldest first: each is dropped once [`FAILED_HOLD`] is over.
    failed: VecDeque<([u8; 32], Instant)>,
    /// The server process that answered last ([`saw_server`]).
    server: Option<i32>,
}

const KEEP: usize = 256;
const KEEP_REFUSED: usize = 1 << 16;

/// How long a failed compile ([`Asked::failed`]) answers its request with no reply before the
/// compiler is asked again. mtlvk handles a deferred message again as soon as its compile is
/// done (isim `linux/mtlvk/src/conn.rs`), so with no hold a server that is down would be asked
/// in a loop until it is back.
const FAILED_HOLD: Duration = if cfg!(test) {
    Duration::from_millis(50)
} else {
    Duration::from_secs(5)
};

/// The fewest compiles a process asks for at a time.
const ASKING_FLOOR: usize = 4;

/// Compiles a process asks for at a time: one per CPU it may use, and at least
/// [`ASKING_FLOOR`]. A burst of misses (a cold boot) waits its turn here instead of
/// opening a connection each; the live compiler (oncc.py) runs on this machine with
/// a job per CPU.
pub(crate) fn asking() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::thread::available_parallelism().map_or(ASKING_FLOOR, |n| n.get().max(ASKING_FLOOR))
    })
}

/// The places compiles ahead may hold at once: half of them, so that a pipeline's
/// compile always finds the compiler with jobs to spare.
pub(crate) fn ahead_places() -> usize {
    (asking() / 2).max(1)
}

struct Places {
    busy: usize,
    /// Of those, held by compiles ahead.
    ahead: usize,
    /// Compiles a pipeline waits for that wait for a place.
    wanted: usize,
}

static ASKS: (Mutex<Places>, Condvar) = (
    Mutex::new(Places {
        busy: 0,
        ahead: 0,
        wanted: 0,
    }),
    Condvar::new(),
);

/// One of the [`asking`] places, held while a compile asks. A compile a pipeline
/// waits for takes the next free place; a compile ahead takes one only when no such
/// compile waits, and holds at most [`ahead_places`], so a pipeline's compile never
/// queues behind a library's worth of compiles ahead.
struct Asking {
    ahead: bool,
}

impl Asking {
    fn wait(wanted: &AtomicBool) -> Self {
        let (places, turn) = &ASKS;
        let mut p = places.lock().unwrap();
        let mut counted = false;
        loop {
            let live = wanted.load(Ordering::Acquire);
            if live && !counted {
                p.wanted += 1;
                counted = true;
            }
            if p.busy < asking() && (live || (p.wanted == 0 && p.ahead < ahead_places())) {
                if counted {
                    p.wanted -= 1;
                }
                p.busy += 1;
                p.ahead += usize::from(!live);
                return Asking { ahead: !live };
            }
            p = turn.wait(p).unwrap();
        }
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let (places, turn) = &ASKS;
        let mut p = places.lock().unwrap();
        p.busy -= 1;
        p.ahead -= usize::from(self.ahead);
        drop(p);
        turn.notify_all();
    }
}

/// A pipeline waits for `run`: from now on it asks as a pipeline's compile.
fn want(run: &Run) {
    if !run.wanted.swap(true, Ordering::AcqRel) {
        let (places, turn) = &ASKS;
        // A compile that read `wanted` before the swap waits on `turn` by the time the
        // lock is free.
        drop(places.lock().unwrap());
        turn.notify_all();
    }
}

static COMPILES: LazyLock<Mutex<Compiles>> = LazyLock::new(Default::default);

/// Signalled whenever a compile is over, for callers that wait for one outside
/// [`deferring`].
static DONE: Condvar = Condvar::new();

thread_local! {
    static WAKE: RefCell<Option<Waker>> = const { RefCell::new(None) };
    static DEFERRED: Cell<Option<[u8; 32]>> = const { Cell::new(None) };
}

/// Runs `f` so that a request only the live compiler can answer does not hold up
/// this thread: `answer` starts its compile on a thread of its own, or joins one
/// under way, the pipeline fails for now, and `wake` is called once the compile
/// is done. Returns `f`'s result and, when a compile was deferred, the digest of
/// its request. Once it is [`ready`], running `f` again gives the same request
/// the reply: the same bytes a caller that waits gets.
pub fn deferring<R>(wake: Waker, f: impl FnOnce() -> R) -> (R, Option<[u8; 32]>) {
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            WAKE.with(|w| w.borrow_mut().take());
        }
    }
    WAKE.with(|w| *w.borrow_mut() = Some(wake));
    DEFERRED.with(|d| d.set(None));
    let scope = Scope;
    let result = f();
    drop(scope);
    (result, DEFERRED.with(Cell::take))
}

/// Whether this thread deferred a compile in the current [`deferring`].
pub fn deferred() -> bool {
    DEFERRED.with(Cell::get).is_some()
}

/// Whether the deferred compile of a request digest is over: its reply (or
/// refusal) is waiting, or was dropped and a caller that runs again starts it anew.
pub fn ready(digest: &[u8; 32]) -> bool {
    !matches!(
        COMPILES.lock().unwrap().live.get(digest),
        Some(Live::Running(_))
    )
}

/// How the live compiler answers a request the cache does not have.
pub(crate) enum Answer {
    /// No thread could be started for the compile: the caller asks the compiler
    /// itself and waits.
    Wait,
    /// Its compile runs on a thread of its own; the caller fails for now.
    Deferred,
    /// The compile's reply; `None` for a refusal.
    Reply(Option<Arc<Vec<u8>>>),
}

/// The live compiler's answer to `request`, which missed the cache. `ask` gets the
/// reply, `check` must accept it (anything else is a refusal), and `log` reports it
/// with its cost before any caller sees it. A compile of the same request that is
/// done answers at once; one under way, started by another caller or [`ahead`], is
/// joined. Otherwise, inside [`deferring`] the compile runs on a thread of its own,
/// at most [`asking`] at a time; outside, on this thread, and the callers of the
/// same request that come meanwhile wait for it.
pub(crate) fn answer(
    request: &[u8],
    ask: impl FnOnce(&[u8]) -> Option<Vec<u8>> + Send + 'static,
    check: fn(&[u8], &[u8]) -> bool,
    log: fn(&[u8], bool, Duration),
) -> Answer {
    let digest: [u8; 32] = Sha256::digest(request).into();
    let wake = WAKE.with(|w| w.borrow().clone());
    let mut compiles = COMPILES.lock().unwrap();
    loop {
        match compiles.live.get_mut(&digest) {
            Some(Live::Failed(at)) if at.elapsed() < FAILED_HOLD => return Answer::Reply(None),
            Some(Live::Failed(_)) | None => break,
            Some(Live::Done(reply, ahead)) => {
                if let Some(done) = ahead.take() {
                    claimed(&digest, "answered by the compile ahead", done.elapsed());
                }
                return Answer::Reply(reply.clone());
            }
            Some(Live::Running(run)) => {
                if let Some(started) = run.ahead.take() {
                    claimed(
                        &digest,
                        "joined the compile ahead, started",
                        started.elapsed(),
                    );
                }
                want(run);
                let Some(wake) = &wake else {
                    compiles = DONE.wait(compiles).unwrap();
                    continue;
                };
                run.wakers.push(wake.clone());
                DEFERRED.with(|d| d.set(Some(digest)));
                return Answer::Deferred;
            }
        }
    }
    let wanted = Arc::new(AtomicBool::new(true));
    let run = Run {
        wakers: wake.iter().cloned().collect(),
        wanted: wanted.clone(),
        ahead: None,
    };
    compiles.live.insert(digest, Live::Running(run));
    drop(compiles);
    if wake.is_none() {
        let start = Instant::now();
        let (reply, met) = asked(request, ask, check);
        log(request, reply.is_some(), start.elapsed());
        return Answer::Reply(finish(digest, reply, met));
    }
    if !compile_on(digest, request.to_vec(), wanted, ask, check, log) {
        abandon(digest);
        return Answer::Wait;
    }
    DEFERRED.with(|d| d.set(Some(digest)));
    Answer::Deferred
}

/// Starts the compile of `request` before any pipeline asks for it (mtlvk: a kernel
/// at LIB_NEW), on a thread of its own, unless that request is already compiling or
/// answered: [`answer`] then joins it or takes its reply. It asks after every
/// pipeline's compile that waits for a place. A refusal that no pipeline waited for
/// is not kept: a pipeline that asks later asks again. `log` reports the compile.
/// Returns whether a compile started.
pub(crate) fn ahead(
    request: &[u8],
    ask: impl FnOnce(&[u8]) -> Option<Vec<u8>> + Send + 'static,
    check: fn(&[u8], &[u8]) -> bool,
    log: fn(&[u8], bool, Duration),
) -> bool {
    if request.is_empty() {
        return false;
    }
    let digest: [u8; 32] = Sha256::digest(request).into();
    let mut compiles = COMPILES.lock().unwrap();
    match compiles.live.get(&digest) {
        Some(Live::Failed(at)) if at.elapsed() >= FAILED_HOLD => {}
        Some(_) => return false,
        None => {}
    }
    let wanted = Arc::new(AtomicBool::new(false));
    let run = Run {
        wakers: Vec::new(),
        wanted: wanted.clone(),
        ahead: Some(Instant::now()),
    };
    compiles.live.insert(digest, Live::Running(run));
    drop(compiles);
    if compile_on(digest, request.to_vec(), wanted, ask, check, log) {
        return true;
    }
    abandon(digest);
    false
}

/// Says that a pipeline found its request compiled, or compiling, ahead: a miss of
/// the ahead-of-time cache, as every compile it asks for, that cost it no compile
/// of its own.
fn claimed(digest: &[u8; 32], how: &str, ago: Duration) {
    let id: String = digest[..6].iter().map(|b| format!("{b:02x}")).collect();
    eprintln!(
        "mtlvk: native AOT miss {id}: {how} {:.0} ms before",
        ago.as_secs_f64() * 1e3
    );
}

/// Compiles `request` on a thread of its own once it has a place ([`Asking`]);
/// whether the thread started.
fn compile_on(
    digest: [u8; 32],
    request: Vec<u8>,
    wanted: Arc<AtomicBool>,
    ask: impl FnOnce(&[u8]) -> Option<Vec<u8>> + Send + 'static,
    check: fn(&[u8], &[u8]) -> bool,
    log: fn(&[u8], bool, Duration),
) -> bool {
    std::thread::Builder::new()
        .name("agx-miss".into())
        .spawn(move || {
            let asking = Asking::wait(&wanted);
            let start = Instant::now();
            let (reply, met) = asked(&request, ask, check);
            drop(asking);
            log(&request, reply.is_some(), start.elapsed());
            finish(digest, reply, met);
        })
        .is_ok()
}

/// `ask`'s reply to `request` if `check` takes it, and what the asking met ([`Asked`]; nothing
/// for an `ask` that is not [`ask_with`]).
fn asked(
    request: &[u8],
    ask: impl FnOnce(&[u8]) -> Option<Vec<u8>>,
    check: fn(&[u8], &[u8]) -> bool,
) -> (Option<Vec<u8>>, Asked) {
    ASKED.with(|a| a.set(Asked::default()));
    let reply = ask(request).filter(|reply| check(request, reply));
    (reply, ASKED.with(Cell::get))
}

/// A compile that could not start: its entry goes, and the callers that joined it
/// come back to start it again.
fn abandon(digest: [u8; 32]) {
    let wakers = match COMPILES.lock().unwrap().live.remove(&digest) {
        Some(Live::Running(run)) => run.wakers,
        _ => Vec::new(),
    };
    DONE.notify_all();
    for wake in wakers {
        wake();
    }
}

fn finish(digest: [u8; 32], reply: Option<Vec<u8>>, met: Asked) -> Option<Arc<Vec<u8>>> {
    let reply = reply.map(Arc::new);
    let wakers = {
        let mut compiles = COMPILES.lock().unwrap();
        let Compiles {
            live,
            answered,
            refused,
            failed,
            server,
        } = &mut *compiles;
        let (wakers, ahead) = match live.remove(&digest) {
            Some(Live::Running(run)) => (run.wakers, run.ahead.is_some()),
            _ => (Vec::new(), false),
        };
        // A refusal from a server since replaced is the new one's to make.
        let failed_now =
            reply.is_none() && (met.failed || met.server.is_some_and(|by| *server != Some(by)));
        // A failure is held; one ahead that no pipeline waited for is dropped, as a refusal is.
        if failed_now && !ahead {
            let now = Instant::now();
            live.insert(digest, Live::Failed(now));
            failed.push_back((digest, now));
            while let Some(&(old, at)) = failed.front() {
                if at.elapsed() < FAILED_HOLD {
                    break;
                }
                failed.pop_front();
                if matches!(live.get(&old), Some(Live::Failed(t)) if *t == at) {
                    live.remove(&old);
                }
            }
        } else if !failed_now && (reply.is_some() || !ahead) {
            live.insert(digest, Live::Done(reply.clone(), ahead.then(Instant::now)));
            let answers = reply.is_some();
            let (kept, keep) = if answers {
                (answered, KEEP)
            } else {
                (refused, KEEP_REFUSED)
            };
            kept.push_back(digest);
            while kept.len() > keep {
                let old = kept.pop_front().unwrap();
                if old != digest
                    && matches!(live.get(&old), Some(Live::Done(r, _)) if r.is_some() == answers)
                {
                    live.remove(&old);
                }
            }
        }
        wakers
    };
    DONE.notify_all();
    for wake in wakers {
        wake();
    }
    reply
}

/// Runs the compiler `tool` on `request`. It exits 0 with the reply, or 1 for a refusal, whose
/// reason is its last line on stderr (`oncc.py`'s client prints `native compiler refused request:`
/// and the server's reason); any other exit says nothing about the request ([`Asked::failed`]).
/// Its stderr still reaches this process's.
fn run(tool: &Path, request: &[u8], max: usize) -> Option<Vec<u8>> {
    let Ok(mut child) = Command::new(tool)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return failed();
    };
    let said = child.stderr.take().and_then(|from| {
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("agx-compiler-said".into())
            .spawn(move || {
                let _ = tell.send(last_line(from));
            })
            .ok()
            .map(|_| told)
    });
    let sent = child
        .stdin
        .take()
        .map_or(Ok(()), |mut to| to.write_all(request));
    let mut result = Vec::new();
    let read = child.stdout.take().map_or(Ok(0), |from| {
        from.take(max as u64 + 1).read_to_end(&mut result)
    });
    let whole = sent.is_ok() && read.is_ok();
    if !whole || result.len() > max {
        let _ = child.kill();
    }
    let status = child.wait();
    // A process the compiler left behind may hold its stderr open: its reason waits no longer.
    let why = said
        .and_then(|told| told.recv_timeout(Duration::from_secs(1)).ok())
        .unwrap_or_default();
    let Ok(status) = status else {
        return failed();
    };
    if !whole {
        return failed();
    }
    if result.len() > max {
        return None;
    }
    match status.code() {
        Some(0) => Some(result),
        Some(1) => {
            let why = Some(&why[..]).filter(|why| !why.is_empty());
            keep_reason(request, why);
            if why.is_some_and(exhausted) {
                return failed();
            }
            None
        }
        _ => failed(),
    }
}

/// Copies `from` (a compiler's stderr) to this process's stderr as it comes, and returns its last
/// line that says anything, at most [`REASON_MAX`] bytes of it.
fn last_line(mut from: impl Read) -> Vec<u8> {
    let (mut line, mut last) = (Vec::new(), Vec::new());
    let mut chunk = [0; 4096];
    loop {
        let n = match from.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        let _ = std::io::stderr().write_all(&chunk[..n]);
        for &byte in &chunk[..n] {
            if byte != b'\n' {
                if line.len() < REASON_MAX {
                    line.push(byte);
                }
            } else if line.trim_ascii().is_empty() {
                line.clear();
            } else {
                last = std::mem::take(&mut line);
            }
        }
    }
    if line.trim_ascii().is_empty() {
        last
    } else {
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`over`] a connection whose server reads the request whole, then answers `reply`.
    fn answered(request: &[u8], reply: &[u8]) -> Option<Vec<u8>> {
        let (client, mut server) = UnixStream::pair().unwrap();
        let reply = reply.to_vec();
        let serving = std::thread::spawn(move || {
            let mut got = Vec::new();
            server.read_to_end(&mut got).unwrap();
            server.write_all(&reply).unwrap();
            got
        });
        let result = over(client, request, 1 << 20);
        assert_eq!(serving.join().unwrap(), request);
        result
    }

    #[test]
    fn a_refusal_that_says_why_is_kept_by_request() {
        let (request, other) = (b"agxr request".as_slice(), b"agxr other".as_slice());
        let mut answer = b"AGX1".to_vec();
        answer.extend_from_slice(&Sha256::digest(request));
        answer.extend_from_slice(b"parts");
        // Refused, saying why: no reply, and the reason, on one line.
        let why = b"AGXRValueError: driver lacks the literal address range (CL)\n";
        assert_eq!(answered(request, why), None);
        assert_eq!(
            refusal(request).as_deref(),
            Some("ValueError: driver lacks the literal address range (CL)")
        );
        assert_eq!(answered(other, b"AGXRValueError: two\nlines"), None);
        assert_eq!(refusal(other).as_deref(), Some("ValueError: two lines"));
        // Refused saying nothing: the reason it gave last time goes.
        assert_eq!(answered(other, b""), None);
        assert_eq!(refusal(other), None);
        // Answered: the reply, and no reason any more.
        assert_eq!(answered(request, &answer), Some(answer));
        assert_eq!(refusal(request), None);
    }
}
