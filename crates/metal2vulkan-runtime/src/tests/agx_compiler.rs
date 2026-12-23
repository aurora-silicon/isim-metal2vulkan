//! The live AGX compiler's transports (`crate::agx_compiler`): a server's socket, then a process;
//! and its table of compiles: deferred, waited for, or started ahead, each request asked once.
use crate::agx_compiler::{
    ahead, ahead_places, answer, ask_with, asking, complaint, deferred, deferring,
    prefetch_message, prefetch_to, ready, refusal, usable, Answer, Waker, ACCEPT_LIMIT,
};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn private_dir() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mtlvk-agx-compiler-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    dir
}

/// A server for one connection that answers `prefix` + the request.
fn serve(dir: &Path, prefix: &'static [u8]) -> (PathBuf, std::thread::JoinHandle<()>) {
    let path = dir.join("s.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let thread = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        conn.read_to_end(&mut request).unwrap();
        if !prefix.is_empty() {
            conn.write_all(prefix).unwrap();
            conn.write_all(&request).unwrap();
        }
    });
    (path, thread)
}

#[test]
fn a_server_answers_without_a_process() {
    let dir = private_dir();
    let (path, thread) = serve(&dir, b"AGX1:");
    let reply = ask_with(b"request", 64, Some(&path), None);
    thread.join().unwrap();
    assert_eq!(reply.as_deref(), Some(&b"AGX1:request"[..]));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_closed_connection_is_a_refusal_and_replies_are_bounded() {
    let dir = private_dir();
    let (path, thread) = serve(&dir, b"");
    assert_eq!(
        ask_with(b"request", 64, Some(&path), Some(Path::new("/bin/cat"))),
        None
    );
    thread.join().unwrap();
    std::fs::remove_file(&path).unwrap();
    let (path, thread) = serve(&dir, b"AGX1:");
    assert_eq!(ask_with(b"request", 8, Some(&path), None), None);
    thread.join().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn without_a_server_the_compiler_runs() {
    let dir = private_dir();
    // /bin/cat answers with the request itself.
    let gone = dir.join("gone.sock");
    assert_eq!(
        ask_with(b"request", 64, Some(&gone), Some(Path::new("/bin/cat"))).as_deref(),
        Some(&b"request"[..])
    );
    assert_eq!(
        ask_with(b"request", 64, None, Some(Path::new("/bin/cat"))).as_deref(),
        Some(&b"request"[..])
    );
    assert_eq!(
        ask_with(b"request", 4, None, Some(Path::new("/bin/cat"))),
        None
    );
    assert_eq!(
        ask_with(b"request", 64, None, Some(Path::new("/bin/false"))),
        None
    );
    // only absolute paths are used
    assert_eq!(
        ask_with(
            b"request",
            64,
            Some(Path::new("s.sock")),
            Some(Path::new("cat"))
        ),
        None
    );
    assert_eq!(ask_with(b"", 64, None, Some(Path::new("/bin/cat"))), None);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_prefetch_names_the_library_and_the_driver_s_forms() {
    let library = b"library bytes";
    let digest: [u8; 32] = Sha256::digest(library).into();
    let mut expected = b"PFT1".to_vec();
    expected.extend_from_slice(&0u32.to_le_bytes());
    expected.extend_from_slice(&9u32.to_le_bytes());
    expected.extend_from_slice(b"ISR1 ISR2");
    expected.extend_from_slice(&digest);
    assert_eq!(prefetch_message(Some(b"ISR1 ISR2"), &[digest]), expected);
    assert_eq!(
        prefetch_message(None, &[]),
        b"PFT1\0\0\0\0\0\0\0\0".to_vec()
    );
    // the server gets it whole; one that answers nothing is no error
    let dir = private_dir();
    let (path, thread) = serve(&dir, b"");
    prefetch_to(&path, Some(b"ISR1 ISR2"), library);
    thread.join().unwrap();
    std::fs::remove_file(&path).unwrap();
    let listener = UnixListener::bind(&path).unwrap();
    let reader = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut message = Vec::new();
        conn.read_to_end(&mut message).unwrap();
        message
    });
    prefetch_to(&path, Some(b"ISR1 ISR2"), library);
    assert_eq!(reader.join().unwrap(), expected);
    // no server: nothing happens
    prefetch_to(&dir.join("gone.sock"), None, library);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_long_list_of_forms_is_kept_and_a_bad_one_is_named() {
    // more than 256 bytes, which was once the limit: the list of a driver of December 2026
    let long = [&b"ISR1 ISR2"[..], &b" MP512".repeat(60)].concat();
    assert!(long.len() > 256 && long.len() <= ACCEPT_LIMIT);
    assert_eq!(complaint(&long), None);
    assert_eq!(usable(long.clone()), Some(long.clone()));
    let message = prefetch_message(Some(&long), &[]);
    assert_eq!(message[8..12], (long.len() as u32).to_le_bytes());
    assert_eq!(message[12..], long[..]);
    // too long, empty, or without a feature: each is named, and only the last one is sent
    let over = vec![b'A'; ACCEPT_LIMIT + 1];
    assert!(complaint(&over).unwrap().contains("1025 bytes"));
    assert_eq!(usable(over), None);
    assert!(complaint(b"").is_some());
    assert_eq!(usable(Vec::new()), None);
    assert!(complaint(b"ISR1 ISR2").is_some());
    assert_eq!(usable(b"ISR1 ISR2".to_vec()), Some(b"ISR1 ISR2".to_vec()));
}

fn take(request: &[u8], reply: &[u8]) -> bool {
    reply.ends_with(request)
}

fn quiet(_: &[u8], _: bool, _: std::time::Duration) {}

fn until(what: impl Fn() -> bool) {
    for _ in 0..500 {
        if what() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("timed out");
}

#[test]
fn a_deferred_compile_answers_its_callers_with_the_reply_a_waiting_caller_gets() {
    let _alone = alone();
    let request = b"a deferred request".to_vec();
    let digest: [u8; 32] = Sha256::digest(&request).into();
    let woken = Arc::new(AtomicUsize::new(0));
    let waker = {
        let woken = woken.clone();
        Arc::new(move || {
            woken.fetch_add(1, Ordering::SeqCst);
        }) as Waker
    };
    let (go, gate) = std::sync::mpsc::channel::<()>();
    let slow = move |r: &[u8]| {
        gate.recv().unwrap();
        Some([&b"AGX1:"[..], r].concat())
    };
    let (first, deferred) = deferring(waker.clone(), || {
        let answer = answer(&request, slow, take, quiet);
        assert!(deferred());
        answer
    });
    assert!(matches!(first, Answer::Deferred));
    assert_eq!(deferred, Some(digest));
    assert!(!ready(&digest));
    // A second caller of the same request joins the compile: it asks nothing.
    let (second, joined) = deferring(waker.clone(), || {
        answer(&request, |_| unreachable!(), take, quiet)
    });
    assert!(matches!(second, Answer::Deferred));
    assert_eq!(joined, Some(digest));
    go.send(()).unwrap();
    until(|| woken.load(Ordering::SeqCst) == 2);
    assert!(ready(&digest));
    let (again, none) = deferring(waker, || answer(&request, |_| unreachable!(), take, quiet));
    assert_eq!(none, None);
    let Answer::Reply(Some(reply)) = again else {
        panic!("no reply")
    };
    assert_eq!(&reply[..], &[&b"AGX1:"[..], &request].concat()[..]);
    // A caller that waits gets the same reply, without asking again.
    let Answer::Reply(Some(same)) = answer(&request, |_| unreachable!(), take, quiet) else {
        panic!("no reply")
    };
    assert_eq!(same, reply);
}

#[test]
fn outside_deferring_the_caller_compiles_and_a_rejected_reply_is_a_refusal() {
    let _alone = alone();
    // A caller that waits compiles on its own thread, and the reply stays for the next caller.
    let request = b"a waiting request".to_vec();
    let Answer::Reply(Some(reply)) = answer(
        &request,
        |r: &[u8]| Some([&b"AGX1:"[..], r].concat()),
        take,
        quiet,
    ) else {
        panic!("no reply")
    };
    assert!(!deferred());
    let Answer::Reply(Some(again)) = answer(&request, |_| unreachable!(), take, quiet) else {
        panic!("no reply")
    };
    assert_eq!(again, reply);
    let request = b"a refused request".to_vec();
    let digest: [u8; 32] = Sha256::digest(&request).into();
    let (first, _) = deferring(Arc::new(|| {}), || {
        answer(&request, |_| Some(b"not a reply".to_vec()), take, quiet)
    });
    assert!(matches!(first, Answer::Deferred));
    until(|| ready(&digest));
    let (again, _) = deferring(Arc::new(|| {}), || {
        answer(&request, |_| unreachable!(), take, quiet)
    });
    assert!(matches!(again, Answer::Reply(None)));
}

/// An ask that waits until `open` is set, counting itself in `asked`.
fn gated(
    open: &Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    asked: &Arc<AtomicUsize>,
    reply: bool,
) -> impl FnOnce(&[u8]) -> Option<Vec<u8>> + Send + 'static {
    let (open, asked) = (open.clone(), asked.clone());
    move |r: &[u8]| {
        asked.fetch_add(1, Ordering::SeqCst);
        let (lock, turn) = &*open;
        let mut go = lock.lock().unwrap();
        while !*go {
            go = turn.wait(go).unwrap();
        }
        reply.then(|| [&b"AGX1:"[..], r].concat())
    }
}

/// The tests that compile run one at a time: the compiles kept and the compiler's places are the process's (one
/// that keeps 300 replies evicts another's).
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ALONE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn gate() -> Arc<(std::sync::Mutex<bool>, std::sync::Condvar)> {
    Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()))
}

fn release(open: &Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>) {
    *open.0.lock().unwrap() = true;
    open.1.notify_all();
}

#[test]
fn a_compile_ahead_is_joined_by_every_caller_and_asked_once() {
    let _alone = alone();
    let request = b"a kernel at LIB_NEW".to_vec();
    let digest: [u8; 32] = Sha256::digest(&request).into();
    let (open, asked) = (gate(), Arc::new(AtomicUsize::new(0)));
    assert!(ahead(&request, gated(&open, &asked, true), take, quiet));
    // Once started, it is not started again.
    assert!(!ahead(&request, |_| unreachable!(), take, quiet));
    until(|| asked.load(Ordering::SeqCst) == 1);
    assert!(!ready(&digest));
    // A deferring caller joins it.
    let woken = Arc::new(AtomicUsize::new(0));
    let waker = {
        let woken = woken.clone();
        Arc::new(move || {
            woken.fetch_add(1, Ordering::SeqCst);
        }) as Waker
    };
    let (first, joined) = deferring(waker, || answer(&request, |_| unreachable!(), take, quiet));
    assert!(matches!(first, Answer::Deferred));
    assert_eq!(joined, Some(digest));
    // A waiting caller joins it too: it returns once the compile is over.
    let waiter = {
        let request = request.clone();
        std::thread::spawn(
            move || match answer(&request, |_| unreachable!(), take, quiet) {
                Answer::Reply(Some(reply)) => reply,
                _ => panic!("no reply"),
            },
        )
    };
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(!waiter.is_finished());
    release(&open);
    let reply = waiter.join().unwrap();
    until(|| woken.load(Ordering::SeqCst) == 1);
    assert!(ready(&digest));
    assert_eq!(&reply[..], &[&b"AGX1:"[..], &request].concat()[..]);
    let (again, none) = deferring(Arc::new(|| {}), || {
        answer(&request, |_| unreachable!(), take, quiet)
    });
    assert_eq!(none, None);
    let Answer::Reply(Some(same)) = again else {
        panic!("no reply")
    };
    assert_eq!(same, reply);
    assert_eq!(asked.load(Ordering::SeqCst), 1);
}

#[test]
fn a_finished_compile_ahead_answers_a_later_pipeline() {
    let _alone = alone();
    let request = b"a kernel compiled before its pipeline".to_vec();
    let digest: [u8; 32] = Sha256::digest(&request).into();
    assert!(ahead(
        &request,
        |r: &[u8]| Some([&b"AGX1:"[..], r].concat()),
        take,
        quiet
    ));
    until(|| ready(&digest));
    let (answer, deferred) = deferring(Arc::new(|| {}), || {
        answer(&request, |_| unreachable!(), take, quiet)
    });
    assert_eq!(deferred, None);
    assert!(matches!(answer, Answer::Reply(Some(_))));
}

#[test]
fn a_refusal_ahead_is_kept_only_if_a_pipeline_waited_for_it() {
    let _alone = alone();
    // Nobody asked: a pipeline that asks later asks the compiler itself.
    let request = b"a kernel refused ahead".to_vec();
    let digest: [u8; 32] = Sha256::digest(&request).into();
    assert!(ahead(&request, |_| None, take, quiet));
    until(|| ready(&digest));
    let asked = Arc::new(AtomicUsize::new(0));
    let counted = {
        let asked = asked.clone();
        move |r: &[u8]| {
            asked.fetch_add(1, Ordering::SeqCst);
            Some([&b"AGX1:"[..], r].concat())
        }
    };
    assert!(matches!(
        answer(&request, counted, take, quiet),
        Answer::Reply(Some(_))
    ));
    assert_eq!(asked.load(Ordering::SeqCst), 1);
    // A pipeline joined it: its refusal is that pipeline's answer, and it stays.
    let request = b"a kernel refused ahead while its pipeline waited".to_vec();
    let digest: [u8; 32] = Sha256::digest(&request).into();
    let (open, asked) = (gate(), Arc::new(AtomicUsize::new(0)));
    assert!(ahead(&request, gated(&open, &asked, false), take, quiet));
    let (first, _) = deferring(Arc::new(|| {}), || {
        answer(&request, |_| unreachable!(), take, quiet)
    });
    assert!(matches!(first, Answer::Deferred));
    release(&open);
    until(|| ready(&digest));
    assert!(matches!(
        answer(&request, |_| unreachable!(), take, quiet),
        Answer::Reply(None)
    ));
}

#[test]
fn refusals_outlive_the_replies_kept() {
    let _alone = alone();
    let refused = b"a pipeline the app makes again every frame".to_vec();
    assert!(matches!(
        answer(&refused, |_| None, take, quiet),
        Answer::Reply(None)
    ));
    let first = b"answered 0".to_vec();
    for i in 0..300 {
        let request = format!("answered {i}").into_bytes();
        assert!(matches!(
            answer(
                &request,
                |r: &[u8]| Some([&b"AGX1:"[..], r].concat()),
                take,
                quiet
            ),
            Answer::Reply(Some(_))
        ));
    }
    // The refusal is still known: the compiler is not asked again.
    assert!(matches!(
        answer(&refused, |_| unreachable!(), take, quiet),
        Answer::Reply(None)
    ));
    // The oldest replies went: asking for one again asks the compiler.
    let asked = Arc::new(AtomicUsize::new(0));
    let counted = {
        let asked = asked.clone();
        move |r: &[u8]| {
            asked.fetch_add(1, Ordering::SeqCst);
            Some([&b"AGX1:"[..], r].concat())
        }
    };
    assert!(matches!(
        answer(&first, counted, take, quiet),
        Answer::Reply(Some(_))
    ));
    assert_eq!(asked.load(Ordering::SeqCst), 1);
}

#[test]
fn a_pipeline_s_compile_asks_before_compiles_ahead() {
    let _alone = alone();
    // Compiles ahead hold at most half the places, so a pipeline's compile finds one.
    let (open, asked) = (gate(), Arc::new(AtomicUsize::new(0)));
    let many = asking() + 2;
    let requests: Vec<Vec<u8>> = (0..many)
        .map(|i| format!("ahead {i}").into_bytes())
        .collect();
    for request in &requests {
        assert!(ahead(request, gated(&open, &asked, true), take, quiet));
    }
    until(|| asked.load(Ordering::SeqCst) == ahead_places());
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(asked.load(Ordering::SeqCst), ahead_places());
    let (live, live_asked) = (gate(), Arc::new(AtomicUsize::new(0)));
    let request = b"a pipeline's own compile".to_vec();
    let (first, _) = deferring(Arc::new(|| {}), || {
        answer(&request, gated(&live, &live_asked, true), take, quiet)
    });
    assert!(matches!(first, Answer::Deferred));
    until(|| live_asked.load(Ordering::SeqCst) == 1);
    // A compile ahead still waiting for a place that a pipeline joins asks as the pipeline's.
    let last = requests.last().unwrap();
    let (joined, _) = deferring(Arc::new(|| {}), || {
        answer(last, |_| unreachable!(), take, quiet)
    });
    assert!(matches!(joined, Answer::Deferred));
    until(|| asked.load(Ordering::SeqCst) == ahead_places() + 1);
    release(&live);
    release(&open);
    for request in requests.iter().chain([&request]) {
        let digest: [u8; 32] = Sha256::digest(request).into();
        until(|| ready(&digest));
    }
    assert_eq!(asked.load(Ordering::SeqCst), many);
}

#[test]
fn a_burst_of_deferred_compiles_asks_a_few_at_a_time() {
    let _alone = alone();
    static NOW: AtomicUsize = AtomicUsize::new(0);
    static MOST: AtomicUsize = AtomicUsize::new(0);
    let requests: Vec<Vec<u8>> = (0..3 * asking())
        .map(|i| format!("burst {i}").into_bytes())
        .collect();
    for request in &requests {
        let (first, _) = deferring(Arc::new(|| {}), || {
            answer(
                request,
                |r: &[u8]| {
                    let now = NOW.fetch_add(1, Ordering::SeqCst) + 1;
                    MOST.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    NOW.fetch_sub(1, Ordering::SeqCst);
                    Some([&b"AGX1:"[..], r].concat())
                },
                take,
                quiet,
            )
        });
        assert!(matches!(first, Answer::Deferred));
    }
    for request in &requests {
        let digest: [u8; 32] = Sha256::digest(request).into();
        until(|| ready(&digest));
        assert!(matches!(
            answer(request, |_| unreachable!(), take, quiet),
            Answer::Reply(Some(_))
        ));
    }
    assert!(MOST.load(Ordering::SeqCst) <= asking());
}

/// A server for one connection that reads the request and answers `reply`, whatever it was.
fn serve_reply(dir: &Path, reply: &'static [u8]) -> (PathBuf, std::thread::JoinHandle<()>) {
    let path = dir.join("s.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let thread = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        conn.read_to_end(&mut Vec::new()).unwrap();
        conn.write_all(reply).unwrap();
    });
    (path, thread)
}

/// An ask of the server at `path` alone, as mtlvk's with no compiler to run.
fn over_socket(path: &Path) -> impl Fn(&[u8]) -> Option<Vec<u8>> + Send + 'static {
    let path = path.to_path_buf();
    move |r: &[u8]| ask_with(r, 1 << 20, Some(&path), None)
}

/// Longer than the compiler's failures are held: a request still refused after it is kept.
const PAST_A_HOLD: std::time::Duration = std::time::Duration::from_millis(300);

#[test]
fn a_server_out_of_reach_is_asked_again_once_it_is_back() {
    let _alone = alone();
    let dir = private_dir();
    let path = dir.join("s.sock");
    let request = b"a request while the server is down".to_vec();
    // No server: no reply, and nothing about the request to keep.
    assert!(matches!(
        answer(&request, over_socket(&path), take, quiet),
        Answer::Reply(None)
    ));
    let (_, thread) = serve(&dir, b"AGX1:");
    until(|| {
        matches!(
            answer(&request, over_socket(&path), take, quiet),
            Answer::Reply(Some(_))
        )
    });
    thread.join().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_server_that_gave_up_on_a_temporary_failure_is_asked_again() {
    let _alone = alone();
    let dir = private_dir();
    let request = b"a request the server could not compile under load".to_vec();
    // oncc.py's Exhausted: a temporary failure that lasted through every retry.
    let (path, thread) = serve_reply(
        &dir,
        b"AGXRExhausted: temporary failure 5 times: Temporary: Apple compiler timed out after 90 s",
    );
    assert!(matches!(
        answer(&request, over_socket(&path), take, quiet),
        Answer::Reply(None)
    ));
    thread.join().unwrap();
    // The pipeline's error still says why.
    assert_eq!(
        refusal(&request).as_deref(),
        Some(
            "Exhausted: temporary failure 5 times: Temporary: Apple compiler timed out after 90 s"
        )
    );
    std::fs::remove_file(&path).unwrap();
    let (_, thread) = serve(&dir, b"AGX1:");
    until(|| {
        matches!(
            answer(&request, over_socket(&path), take, quiet),
            Answer::Reply(Some(_))
        )
    });
    thread.join().unwrap();
    assert_eq!(refusal(&request), None);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_refusal_and_a_reply_that_does_not_parse_are_kept() {
    let _alone = alone();
    let dir = private_dir();
    let refused = b"a request the server refused".to_vec();
    let (path, thread) = serve_reply(
        &dir,
        b"AGXRValueError: driver lacks the literal address range (CL)",
    );
    assert!(matches!(
        answer(&refused, over_socket(&path), take, quiet),
        Answer::Reply(None)
    ));
    thread.join().unwrap();
    std::fs::remove_file(&path).unwrap();
    let garbled = b"a request whose reply does not parse".to_vec();
    let (_, thread) = serve_reply(&dir, b"AGX1 for another request");
    assert!(matches!(
        answer(&garbled, over_socket(&path), take, quiet),
        Answer::Reply(None)
    ));
    thread.join().unwrap();
    std::thread::sleep(PAST_A_HOLD);
    for request in [&refused, &garbled] {
        assert!(matches!(
            answer(request, |_| unreachable!(), take, quiet),
            Answer::Reply(None)
        ));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The socket [`agx_server_child`] serves at, named by its parent.
const CHILD_SERVER: &str = "M2V_RT_AGX_CHILD_SERVER";

/// A child of the new-server-process test: a server in a process of its own that answers one
/// request as [`serve`] with `AGX1:`. Does nothing when run alone.
#[test]
#[ignore = "a child of the new-server-process test"]
fn agx_server_child() {
    let Some(path) = std::env::var_os(CHILD_SERVER).map(PathBuf::from) else {
        return;
    };
    // Bound and listening before its parent sees the name.
    let bound = path.with_extension("bound");
    let listener = UnixListener::bind(&bound).unwrap();
    std::fs::rename(&bound, &path).unwrap();
    let (mut conn, _) = listener.accept().unwrap();
    let mut request = Vec::new();
    conn.read_to_end(&mut request).unwrap();
    conn.write_all(b"AGX1:").unwrap();
    conn.write_all(&request).unwrap();
}

/// A child process, killed if it still runs when dropped.
struct Reaped(std::process::Child);

impl Drop for Reaped {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn a_new_server_process_answers_what_the_last_one_refused() {
    let _alone = alone();
    let dir = private_dir();
    let request = b"a request refused by a server that is then replaced".to_vec();
    let (path, thread) = serve_reply(&dir, b"AGXRValueError: refused by this process's server");
    assert!(matches!(
        answer(&request, over_socket(&path), take, quiet),
        Answer::Reply(None)
    ));
    thread.join().unwrap();
    std::fs::remove_file(&path).unwrap();
    // While the same server process runs, the refusal stands.
    std::thread::sleep(PAST_A_HOLD);
    assert!(matches!(
        answer(&request, |_| unreachable!(), take, quiet),
        Answer::Reply(None)
    ));
    // A server in another process answers: the request is asked again.
    let other = dir.join("child.sock");
    let child = Reaped(
        std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args([
                "tests::agx_compiler::agx_server_child",
                "--exact",
                "--ignored",
            ])
            .env(CHILD_SERVER, &other)
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("a child"),
    );
    let start = std::time::Instant::now();
    while !other.exists() {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(120),
            "the child served"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        ask_with(b"another request", 64, Some(&other), None).as_deref(),
        Some(&b"AGX1:another request"[..])
    );
    drop(child);
    let Answer::Reply(Some(reply)) = answer(
        &request,
        |r: &[u8]| Some([&b"AGX1:"[..], r].concat()),
        take,
        quiet,
    ) else {
        panic!("the last server's refusal stood")
    };
    assert_eq!(&reply[..], &[&b"AGX1:"[..], &request].concat()[..]);
    // This process's server again, as the other tests' servers are.
    let (path, thread) = serve(&dir, b"");
    prefetch_to(&path, None, b"library");
    thread.join().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_compiler_s_exit_says_whether_it_refused() {
    let _alone = alone();
    // /bin/sh runs the request: each one here is the compiler's script.
    let sh = |r: &[u8]| ask_with(r, 1 << 20, None, Some(Path::new("/bin/sh")));
    // Exit 1 is a refusal: kept, with the compiler's last line on stderr as its reason.
    let refused =
        b"echo 'native compiler refused request: ValueError: no kernel named main' >&2; exit 1"
            .to_vec();
    assert!(matches!(
        answer(&refused, sh, take, quiet),
        Answer::Reply(None)
    ));
    assert_eq!(
        refusal(&refused).as_deref(),
        Some("native compiler refused request: ValueError: no kernel named main")
    );
    // Any other exit (75 for a timeout, 255 when ssh cannot reach the compile host), or a
    // temporary failure that outlasted the server's retries, says nothing about the request.
    let unreachable_host =
        b"echo 'ssh: connect to host: Connection refused' >&2; exit 255".to_vec();
    let exhausted =
        b"echo 'native compiler refused request: Exhausted: temporary failure 5 times: \
        Temporary: Apple compiler timed out after 90 s' >&2; exit 1"
            .to_vec();
    for request in [&unreachable_host, &exhausted] {
        assert!(matches!(
            answer(request, sh, take, quiet),
            Answer::Reply(None)
        ));
    }
    std::thread::sleep(PAST_A_HOLD);
    assert!(matches!(
        answer(&refused, |_| unreachable!(), take, quiet),
        Answer::Reply(None)
    ));
    // /bin/cat answers with the request itself.
    let cat = |r: &[u8]| ask_with(r, 1 << 20, None, Some(Path::new("/bin/cat")));
    for request in [&unreachable_host, &exhausted] {
        assert!(matches!(
            answer(request, cat, take, quiet),
            Answer::Reply(Some(_))
        ));
    }
}
