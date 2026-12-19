//! The completion thread: it retires command buffers and uploads as the GPU completes them, runs
//! their completed handlers, follows the event signals it submitted and runs listeners, and ends
//! the work in flight at a loss.
//!
//! **What a value seen on the host means.** A retirement, a host read of bytes the GPU wrote, a
//! value the guest sees that a GPU signal raised, and a free are gated by a host wait on the
//! semaphore's value (`vkWaitSemaphores`, a timeout of 0 allowed), never by a counter read
//! (`vkGetSemaphoreCounterValue`) alone; the counter read may find which value to confirm. The
//! Vulkan specification states an execution dependency for waiting on a fence, by
//! `vkWaitForFences` or by polling `vkGetFenceStatus` (Fences, 7.3), and for a semaphore names
//! the host's wait alone: the semaphores' overview (7.4) has them "insert a dependency ... between
//! a queue operation and the host", and the memory model's System-Synchronizes-With note lists
//! "signal operations happening before host operations that wait on them". Host Operations on
//! Semaphores (7.4.4) carries no "defines an execution dependency" sentence. Once a wait has seen
//! a value, the Queue Operation section (3.2.1) gives what came before its signal: "Before a
//! fence or semaphore is signaled, it is guaranteed that any previously submitted queue
//! operations have completed execution, and that memory writes from those queue operations are
//! available to future queue operations."
//!
//! Host visibility does not come from the semaphore: it comes from the barrier `record::end`
//! records at the end of each segment that writes Shared memory or signals an event
//! (`Reach::Host`, whose second scope is `ALL_COMMANDS | HOST` with `HOST_READ` among its
//! accesses). After it, host-coherent memory holds the writes for the host, and where the Shared
//! memory type is not host-coherent, the flush then invalidate of `crate::coherence` makes them
//! visible.

use crate::capture::CopyIn;
use crate::command::{self, CbInner, CommandBufferError, DeviceLoss, Gpu, Handlers, Pending};
use crate::counters::{Gauge, Metric, HANDLER_STEPS};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::event::{self, EventInner, Listener};
use crate::fault::{self, FaultRange, LossTiming, Timed};
use crate::queue::QueueInner;
use crate::record::Recorder;
use crate::submit::{Ended, Finished, Upload};
use crate::times::{self, Calibration, OwnEnd, Spans, Spent};
use ash::vk;
use std::collections::VecDeque;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How long [`Done::wait`] waits on the GPU at a time before it checks for a loss, how long
/// [`wait_through`] pauses after a failed call before it calls again, and how long a submission
/// or a recording that failed for want of memory waits for the block-maker thread's frees before
/// its retry (`crate::submit`, `crate::record`).
pub(crate) const LOSS_POLL: Duration = Duration::from_millis(100);

/// Calls `wait`, a host wait on what the GPU has pending, again until it succeeds or the driver
/// answers it `VK_ERROR_DEVICE_LOST`, after which nothing is pending (Lost Device: "a return value
/// of VK_ERROR_DEVICE_LOST is equivalent to VK_SUCCESS"). A failure for want of memory, or
/// `VK_ERROR_UNKNOWN`, says nothing of what is pending, whatever loss the runtime has met: a loss
/// it only learned of (a submission's failure for want of memory, the consumer's report) leaves
/// the driver running what it was given. So the next call comes [`LOSS_POLL`] later. A failure
/// that lasts on a live device waits as long as it lasts; on a lost device, the driver answers
/// each wait with success or `VK_ERROR_DEVICE_LOST` in finite time (Lost Device).
pub(crate) fn wait_through(core: &Core, mut wait: impl FnMut() -> Result<(), vk::Result>) {
    loop {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let failed = (core.fail_waits)
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        let failed = false;
        let _ = core;
        let result = match failed {
            true => Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            false => wait(),
        };
        match result {
            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => return,
            Err(_) => std::thread::sleep(LOSS_POLL),
        }
    }
}

/// The completion side: what the completion thread has to do, and its two timeline semaphores.
pub(crate) struct Done {
    state: Mutex<DoneState>,
    /// Wakes the completion thread while it waits on the host.
    changed: Condvar,
    /// Each batch signals its value when it completes.
    pub(crate) progress: vk::Semaphore,
    /// The host signals it to wake the completion thread from a GPU wait.
    wake: vk::Semaphore,
    /// Optional `SYNC_FD` + `eventfd` waiter used on Linux/Android to avoid busy-spinning inside
    /// Mesa's `VK_SEMAPHORE_WAIT_ANY_BIT` fallback across timeline semaphores.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    sync_wait: std::sync::OnceLock<SyncWait>,
    /// The highest progress value the completion thread has seen reached, or, at a loss, that
    /// the lost device's idle wait covered.
    completed: AtomicU64,
    /// For the device tests: the step of its round the completion thread last entered
    /// ([`Done::enter`], [`Done::stall`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    step: Mutex<String>,
}

struct DoneState {
    /// Work submitted, by progress value: each retires once the progress semaphore reaches it.
    flight: VecDeque<Retiree>,
    /// Exported `SYNC_FD` fences keyed by their submission's progress value (`Sent::value`), kept
    /// until retired or consumed.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    syncs: VecDeque<(u64, Arc<OwnedFd>)>,
    /// Command buffers that ended without anything in flight: they retire at once.
    ended: Vec<Retiree>,
    /// Events with submitted signals the completion thread has not yet seen.
    watched: Vec<Arc<EventInner>>,
    /// Events whose listeners a host value may reach.
    fire: Vec<Arc<EventInner>>,
    waiting: Waiting,
    /// The wake semaphore's last value.
    woken: u64,
    /// A wake whose signal failed, which the next wake delivers ([`Done::wake`]); cleared as the
    /// thread next reads the state.
    owed: bool,
    stop: bool,
    lost: bool,
    /// The command buffers in flight: submitted, whole or in part, and not yet seen complete, each
    /// an [`Item::Command`] of `flight`. One per command buffer, whatever its parts.
    cbs_in_flight: u64,
    /// The host time of the last round that saw work complete, the round's `seen_at`, with the
    /// command buffers in flight once it took what completed from `flight`
    /// ([`Done::loss_timing`]).
    last_reached: Option<(u64, u64)>,
    /// What the completion side read as it learned of the device's first loss
    /// ([`Done::loss_timing`]), read once.
    loss: Option<AtLoss>,
    /// For the device tests: the values the completion thread's last GPU wait waits for, in its
    /// order: the progress semaphore's where it waits for it, each watched event's next pending
    /// signal's count, then the wake semaphore's ([`Done::stall`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    waits_for: Vec<u64>,
}

/// Where the completion thread waits.
#[derive(Clone, Copy)]
enum Waiting {
    /// It does not: it reads the state before it next waits.
    Not,
    /// On the host, for a change of the state.
    Host,
    /// On the GPU; `progress` where it waits for the progress semaphore too, so that more work in
    /// flight needs no wake.
    Gpu { progress: bool },
}

struct Retiree {
    value: u64,
    /// Of a held group's submission ([`Sent::held`]): its last progress value, which its members
    /// share where it goes member by member, each with a value of its own.
    held: Option<u64>,
    /// Its submission's progress value. A member of a group sent member by member that retires
    /// before it, at a value of its own, feeds its queue's expected run only as that value
    /// retires, as it would with one signal for the group ([`Completion::expects`]).
    last: u64,
    /// In flight at a loss ([`Retiree::lost`]): nothing of it is read.
    lost: bool,
    item: Item,
}

/// A submission passed to `vkQueueSubmit2`: its progress value, and whether it is a group its
/// queue held without room that goes because a completion left room (`Metrics::held_starts`).
pub(crate) struct Sent {
    pub(crate) value: u64,
    pub(crate) held: bool,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) sync_fd: Option<OwnedFd>,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
struct SyncWait {
    loader: ash::khr::external_fence_fd::Device,
    // Queue submissions use this fence under core.queue. Teardown waits for the device.
    fence: vk::Fence,
    fence_pending: AtomicBool,
    wake_fd: OwnedFd,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn drain_eventfd(fd: &OwnedFd) {
    let mut buf = 0u64;
    loop {
        // SAFETY: `buf` points to 8 writable bytes; `fd` is a non-blocking eventfd.
        let n = unsafe {
            libc::read(
                fd.as_raw_fd(),
                (&raw mut buf).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error().raw_os_error();
            if err == Some(libc::EINTR) {
                continue;
            }
            break;
        }
        if n == 0 {
            break;
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn signal_eventfd(fd: &OwnedFd) {
    let val = 1u64;
    loop {
        // SAFETY: `val` points to 8 readable bytes; `fd` is an eventfd.
        let n = unsafe {
            libc::write(
                fd.as_raw_fd(),
                (&raw const val).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
        if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        break;
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn poll_sync_or_wake(sync_fd: &OwnedFd, wake_fd: &OwnedFd) -> bool {
    let mut fds = [
        libc::pollfd {
            fd: sync_fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: wake_fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    loop {
        // SAFETY: `fds` points to 2 valid `pollfd` entries.
        let ret = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
        if ret < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return true;
        }
        return (fds[0].revents & (libc::POLLIN | libc::POLLERR | libc::POLLHUP | libc::POLLNVAL))
            != 0;
    }
}

enum Item {
    Command {
        cb: Arc<CbInner>,
        gpu: Gpu,
        handlers: Handlers,
        error: Option<CommandBufferError>,
        /// How many of its two queries a submission wrote.
        written: u32,
    },
    Upload(Upload),
    /// A Managed buffer's copy-in the submission took (`crate::capture`).
    CopyIn(CopyIn),
    /// A submission with nothing else that retires: a part of a command buffer that goes at an
    /// event's signal before its last part (`crate::submit`). Its queue counts it in flight, so
    /// its completion can leave the room the rest of that command buffer waits for
    /// (`crate::submit::room`), which the submit thread learns only from a completion this thread
    /// sees ([`Work::completed`](crate::submit::Work::completed)).
    Part,
}

impl Done {
    /// Waits until the progress semaphore reaches `value`, a value [`Work::flush`] gave: once
    /// what that batch carries has completed.
    ///
    /// `vkWaitSemaphores` fails for want of memory or with `VK_ERROR_UNKNOWN`, which say nothing
    /// of the batch: it stays pending, and what it carries may still write after the call
    /// returns. Such a call is made again ([`wait_through`]) until it succeeds or the driver
    /// answers `VK_ERROR_DEVICE_LOST`, so no caller returns while that batch may still run on a
    /// live device: a restoring make's write-back of the host's bytes among them
    /// (`crate::texture`), and a read's copy into its staging span. A lasting failure on a live
    /// device so waits.
    ///
    /// After a loss the batch's signal may never come: its submission may have failed, or never
    /// been made. A loss the runtime only learned of (a submission's failure for want of memory,
    /// the consumer's report) leaves the driver running what it was given, so the loss alone ends
    /// no wait. Once the submit thread has ended its work at the loss
    /// ([`WorkState::ended_at_loss`]), nothing more is submitted, and once the device's idle wait
    /// returns as its driver answers it ([`Core::wait_idle`], at once on a lost device), nothing
    /// of the batch runs: the wait ends then, as the batch's completion where the semaphore
    /// reached `value`, else as the loss.
    ///
    /// Err: [`Error::Vulkan`] (`VK_ERROR_DEVICE_LOST`) where the device is lost first.
    ///
    /// [`Work::flush`]: crate::submit::Work::flush
    /// [`WorkState::ended_at_loss`]: crate::submit::WorkState::ended_at_loss
    pub(crate) fn wait(&self, core: &Core, value: u64) -> Result<(), Error> {
        let semaphores = [self.progress];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let mut reached = false;
        wait_through(core, || loop {
            // SAFETY: the progress semaphore is the device's, live while the core is.
            match unsafe {
                core.device
                    .wait_semaphores(&wait, LOSS_POLL.as_nanos() as u64)
            } {
                Ok(()) => {
                    reached = true;
                    return Ok(());
                }
                // Past a loss, once nothing more is submitted and the device is idle as its
                // driver answers, nothing of the batch runs.
                Err(vk::Result::TIMEOUT) if core.work.lock().ended_at_loss() => {
                    core.wait_idle();
                    reached = matches!(
                        reached_by_wait(&core.device, self.progress, value),
                        Ok(true)
                    );
                    return match reached {
                        true => Ok(()),
                        false => Err(vk::Result::ERROR_DEVICE_LOST),
                    };
                }
                Err(vk::Result::TIMEOUT) => {}
                Err(result) => return Err(result),
            }
        });
        match reached {
            true => Ok(()),
            false => Err(Error::Vulkan {
                call: "vkWaitSemaphores",
                result: vk::Result::ERROR_DEVICE_LOST,
            }),
        }
    }

    /// Makes the two semaphores.
    ///
    /// # Safety
    ///
    /// `device` is live.
    pub(crate) unsafe fn new(device: &ash::Device) -> Result<Done, Error> {
        let progress = event::timeline(device)?;
        let wake = event::timeline(device).inspect_err(|_| {
            // SAFETY: the semaphore is unused.
            unsafe { device.destroy_semaphore(progress, None) };
        })?;
        Ok(Done {
            state: Mutex::new(DoneState {
                flight: VecDeque::new(),
                #[cfg(any(target_os = "linux", target_os = "android"))]
                syncs: VecDeque::new(),
                ended: Vec::new(),
                watched: Vec::new(),
                fire: Vec::new(),
                waiting: Waiting::Not,
                woken: 0,
                owed: false,
                stop: false,
                lost: false,
                cbs_in_flight: 0,
                last_reached: None,
                loss: None,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                waits_for: Vec::new(),
            }),
            changed: Condvar::new(),
            progress,
            wake,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            sync_wait: std::sync::OnceLock::new(),
            completed: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            step: Mutex::new("none yet".to_owned()),
        })
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn init_sync_wait(
        &self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
        extensions: &[&'static std::ffi::CStr],
    ) {
        if !extensions.contains(&ash::khr::external_fence_fd::NAME) {
            return;
        }
        let info = vk::PhysicalDeviceExternalFenceInfo::default()
            .handle_type(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
        let mut props = vk::ExternalFenceProperties::default();
        // SAFETY: physical device is valid and Vulkan 1.1+ provides this call.
        unsafe {
            instance.get_physical_device_external_fence_properties(physical, &info, &mut props)
        };
        if !props
            .external_fence_features
            .contains(vk::ExternalFenceFeatureFlags::EXPORTABLE)
        {
            return;
        }
        // Only pay per-submit SYNC_FD export/close overhead when the driver's timeline
        // `vkWaitSemaphores(WAIT_ANY)` actually busy-spins on CPU (e.g. Mesa Turnip KGSL
        // with `wait_many == NULL`).
        if !wait_any_spins(device, self.progress, self.wake) {
            return;
        }
        // SAFETY: `eventfd` creates a new non-blocking cloexec fd.
        let wake_raw = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if wake_raw < 0 {
            return;
        }
        // SAFETY: `wake_raw` is a freshly opened valid fd.
        let wake_fd = unsafe { OwnedFd::from_raw_fd(wake_raw) };
        let mut export = vk::ExportFenceCreateInfo::default()
            .handle_types(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
        let fence_info = vk::FenceCreateInfo::default().push_next(&mut export);
        // SAFETY: `device` is live and `export` lives through the call.
        let Ok(fence) = (unsafe { device.create_fence(&fence_info, None) }) else {
            return;
        };
        let loader = ash::khr::external_fence_fd::Device::new(instance, device);
        if self
            .sync_wait
            .set(SyncWait {
                loader,
                fence,
                fence_pending: AtomicBool::new(false),
                wake_fd,
            })
            .is_err()
        {
            // SAFETY: `fence` was just created and never submitted.
            unsafe { device.destroy_fence(fence, None) };
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn sync_fence(&self, device: &ash::Device) -> Option<vk::Fence> {
        let sync = self.sync_wait.get()?;
        if sync.fence_pending.load(Ordering::Acquire) {
            // Previous `get_fence_fd` failed, so `fence` stayed attached to that submission.
            // Reset only once Vulkan reports it signaled (VUID-vkResetFences-pFences-01123).
            // SAFETY: `sync.fence` is held exclusively under the queue lock.
            match unsafe { device.get_fence_status(sync.fence) } {
                Ok(true) => {
                    // SAFETY: `sync.fence` just returned signaled and is not in any pending submit.
                    if unsafe { device.reset_fences(&[sync.fence]) }.is_err() {
                        return None;
                    }
                    sync.fence_pending.store(false, Ordering::Release);
                }
                Ok(false) | Err(_) => return None,
            }
        }
        Some(sync.fence)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn export_sync_fd(&self) -> Option<OwnedFd> {
        let sync = self.sync_wait.get()?;
        let info = vk::FenceGetFdInfoKHR::default()
            .fence(sync.fence)
            .handle_type(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
        // SAFETY: `sync.fence` was just submitted in `queue_submit2` under the queue lock.
        match unsafe { sync.loader.get_fence_fd(&info) } {
            Ok(fd) if fd >= 0 => {
                // SAFETY: Vulkan transferred ownership of `fd` to us and reset `sync.fence`.
                Some(unsafe { OwnedFd::from_raw_fd(fd) })
            }
            Ok(_) => None,
            Err(_) => {
                // `sync.fence` remains attached to the in-flight submission until signaled; defer
                // resetting until `sync_fence()` observes `get_fence_status() == Ok(true)`.
                sync.fence_pending.store(true, Ordering::Release);
                None
            }
        }
    }

    /// Destroys the semaphores.
    ///
    /// # Safety
    ///
    /// No pending work names them.
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: the caller's contract.
        unsafe {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            if let Some(sync) = self.sync_wait.take() {
                device.destroy_fence(sync.fence, None);
            }
            device.destroy_semaphore(self.progress, None);
            device.destroy_semaphore(self.wake, None);
        }
    }

    fn lock(&self) -> MutexGuard<'_, DoneState> {
        lock(&self.state)
    }

    /// The highest progress value the completion thread has seen reached, or, at a loss, that
    /// the lost device's idle wait covered.
    pub(crate) fn completed(&self) -> u64 {
        self.completed.load(Ordering::SeqCst)
    }

    /// When the device's first loss came, against the completion thread's last completion before
    /// it; None while the completion side has not learned of a loss
    /// ([`Device::loss_timing`](crate::Device::loss_timing)).
    pub(crate) fn loss_timing(&self) -> Option<LossTiming> {
        let state = self.lock();
        let loss = state.loss.as_ref()?;
        let (last_completion, in_flight) = match state.last_reached {
            Some((seen, in_flight)) => (Some(seen), in_flight),
            None => (None, 0),
        };
        Some(LossTiming {
            at: loss.at,
            last_completion,
            in_flight,
            call_nanos: loss.call.map(|call| call.nanos),
            call_met_free: loss.call.and_then(|call| call.met_free),
            frees_in_flight: loss.frees_in_flight,
            freed: loss.freed.clone(),
        })
    }

    /// For the device tests: the completion thread enters `step` of its round, which a timed-out
    /// wait names ([`Done::stall`]) where the thread is not in a wait of its own.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn enter(&self, step: String) {
        *lock(&self.step) = step;
    }

    /// For the device tests: the values of the completion thread's GPU wait, where it waits on the
    /// GPU (the progress semaphore's first, then the watched events', the wake semaphore's last).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gpu_wait(&self) -> Option<Vec<u64>> {
        let state = self.lock();
        matches!(state.waiting, Waiting::Gpu { .. }).then(|| state.waits_for.clone())
    }

    /// For the device tests: what the completion side holds, read at once, for a wait that timed
    /// out. The command buffers in flight (submitted and not retired) among its retirees; the
    /// oldest retiree's progress value, the progress semaphore's counter, and whether a wait of
    /// timeout 0 on that value reports it reached (the oldest's fence: signalled or not); and
    /// where the completion thread waits, with the values of its GPU wait and the wake
    /// semaphore's counter, or, in no wait of its own, the step of its round it last entered
    /// ([`Done::enter`]). Its lock is tried for a second: one held longer is named, not waited
    /// for.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stall(&self, device: &ash::Device) -> String {
        use std::sync::TryLockError;
        let deadline = Instant::now() + Duration::from_secs(1);
        let state = loop {
            match self.state.try_lock() {
                Ok(state) => break state,
                Err(TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(TryLockError::WouldBlock) => {
                    return "the completion side's lock held by another thread for a second"
                        .to_owned();
                }
            }
        };
        // SAFETY: both are timeline semaphores of the device.
        let counter = |semaphore: vk::Semaphore| match unsafe {
            device.get_semaphore_counter_value(semaphore)
        } {
            Ok(value) => value.to_string(),
            Err(result) => format!("unread ({result:?})"),
        };
        let commands = (state.flight.iter())
            .filter(|retiree| matches!(retiree.item, Item::Command { .. }))
            .count();
        let oldest = match state.flight.front() {
            None => "nothing in flight".to_owned(),
            Some(oldest) => {
                let kind = match oldest.item {
                    Item::Command { .. } => "a command buffer",
                    Item::Upload(_) => "an upload",
                    Item::CopyIn(_) => "a copy-in",
                    Item::Part => "a command buffer's part",
                };
                let reached = match reached_by_wait(device, self.progress, oldest.value) {
                    Ok(reached) => reached.to_string(),
                    Err(_) => "no: the wait failed, a loss".to_owned(),
                };
                format!(
                    "the oldest, {kind}, at progress {}: the progress semaphore's counter {}, a \
                     wait of timeout 0 reports it reached: {reached}",
                    oldest.value,
                    counter(self.progress)
                )
            }
        };
        let waiting = match state.waiting {
            Waiting::Not => format!(
                "in no wait of its own: in a round, its step last entered {}",
                lock(&self.step)
            ),
            Waiting::Host => "on the host, for a change of the completion side's state".to_owned(),
            Waiting::Gpu { progress } => format!(
                "on the GPU, for any of the values {:?} ({} the progress semaphore's first, then \
                 the watched events', the wake semaphore's last), the wake semaphore's counter {}",
                state.waits_for,
                match progress {
                    true => "with",
                    false => "without",
                },
                counter(self.wake)
            ),
        };
        format!(
            "in flight {commands} command buffers among {} retirees, {} ended with nothing in \
             flight; {oldest}; the completion thread, which saw progress {} reached, waits \
             {waiting}; watched events {}, lost {}, stopping {}",
            state.flight.len(),
            state.ended.len(),
            self.completed(),
            state.watched.len(),
            state.lost,
            state.stop
        )
    }

    /// Wakes the completion thread where it waits. With `flight_only` (the change is only more
    /// work in flight), a thread that already waits for the progress semaphore is left to wait,
    /// unless a wake is owed.
    ///
    /// `vkSignalSemaphore` fails only for want of memory or with `VK_ERROR_UNKNOWN`, never with a
    /// loss. A wake whose signal fails leaves the thread in its wait and is owed: the thread stays
    /// marked waiting on the GPU, so the next wake from any thread, flight-only ones included,
    /// signals again at a higher value, which the thread's wait also meets. The limit: a failed
    /// wake that no later wake follows waits for the wait's other semaphores. Where nothing is in
    /// flight, those are signals of batches that completed; where something is, a listener or an
    /// end waits for the front batch, a deadlock only where that batch waits on a host signal the
    /// listener or the end's handlers would give.
    fn wake(&self, state: &mut DoneState, core: &Core, flight_only: bool) {
        match state.waiting {
            Waiting::Not => return,
            Waiting::Gpu { progress: true } if flight_only && !state.owed => return,
            Waiting::Host => self.changed.notify_one(),
            Waiting::Gpu { .. } => {
                state.woken += 1;
                state.owed = self.signal_wake(core, state.woken).is_err();
                if state.owed {
                    return;
                }
                #[cfg(any(target_os = "linux", target_os = "android"))]
                if let Some(sync) = self.sync_wait.get() {
                    signal_eventfd(&sync.wake_fd);
                }
            }
        }
        state.waiting = Waiting::Not;
    }

    /// Signals the wake semaphore to `value`, above every value it was given.
    fn signal_wake(&self, core: &Core, value: u64) -> Result<(), vk::Result> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (core.fail_wakes)
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok()
        {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        }
        let signal = vk::SemaphoreSignalInfo::default()
            .semaphore(self.wake)
            .value(value);
        // SAFETY: only the host signals the semaphore, under the completion side's lock, each
        // time higher.
        unsafe { core.device.signal_semaphore(&signal) }
    }

    /// From the submit thread: a submission passed to `vkQueueSubmit2` (`sent`). Its command
    /// buffers retire in order, each once its own progress value is reached (the submission's,
    /// or where it goes member by member its part's), each ended one with its error; its uploads
    /// and the copy-ins it took once the submission completes. One with none of these, a command
    /// buffer's part, is still seen complete ([`Item::Part`]).
    pub(crate) fn submitted(
        &self,
        core: &Core,
        sent: Sent,
        uploads: Vec<Upload>,
        copy_ins: Vec<CopyIn>,
        finished: Vec<Finished>,
        watch: Vec<Arc<EventInner>>,
    ) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let Sent {
            value,
            held,
            sync_fd,
        } = sent;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let Sent { value, held } = sent;
        let (held, last) = (held.then_some(value), value);
        let part = uploads.is_empty() && copy_ins.is_empty() && finished.is_empty();
        let mut state = self.lock();
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(fd) = sync_fd {
            state.syncs.push_back((value, Arc::new(fd)));
        }
        let flight_only = watch.is_empty();
        state.cbs_in_flight += finished.len() as u64;
        if part {
            state.flight.push_back(Retiree {
                value,
                held,
                last,
                lost: false,
                item: Item::Part,
            });
        }
        for upload in uploads {
            state.flight.push_back(Retiree {
                value,
                held,
                last,
                lost: false,
                item: Item::Upload(upload),
            });
        }
        for copy_in in copy_ins {
            state.flight.push_back(Retiree {
                value,
                held,
                last,
                lost: false,
                item: Item::CopyIn(copy_in),
            });
        }
        for (cb, pending, error) in finished {
            let written = pending.stamps_written();
            // Its segments never submitted owe nothing for their writes.
            command::unpend(&pending.gpu.segments[pending.next..]);
            let Pending {
                value,
                gpu,
                handlers,
                ..
            } = pending;
            let at = state.flight.partition_point(|other| other.value <= value);
            state.flight.insert(
                at,
                Retiree {
                    value,
                    held,
                    last,
                    lost: false,
                    item: Item::Command {
                        cb,
                        gpu,
                        handlers,
                        error,
                        written,
                    },
                },
            );
        }
        state.watched.extend(watch);
        self.wake(&mut state, core, flight_only);
    }

    /// Command buffers that retire with no submission of their own, each with its error where
    /// it ended: each retires once what it had in flight completes, at once where it had nothing
    /// in flight.
    pub(crate) fn end_all(&self, core: &Core, ended: Vec<Ended>) {
        if ended.is_empty() {
            return;
        }
        let mut state = self.lock();
        for (cb, pending, error) in ended {
            let written = pending.stamps_written();
            // Its segments never submitted owe nothing for their writes.
            command::unpend(&pending.gpu.segments[pending.next..]);
            let Pending {
                value,
                gpu,
                handlers,
                ..
            } = pending;
            let retiree = Retiree {
                value,
                held: None,
                last: value,
                lost: false,
                item: Item::Command {
                    cb,
                    gpu,
                    handlers,
                    error,
                    written,
                },
            };
            if value == 0 {
                state.ended.push(retiree);
            } else {
                state.cbs_in_flight += 1;
                let at = state.flight.partition_point(|other| other.value <= value);
                state.flight.insert(at, retiree);
            }
        }
        self.wake(&mut state, core, false);
    }

    /// A host value of `event` may reach some of its listeners.
    pub(crate) fn fire(&self, core: &Core, event: Arc<EventInner>) {
        let mut state = self.lock();
        state.fire.push(event);
        self.wake(&mut state, core, false);
    }

    /// Tells the completion thread to end once nothing is in flight. The submit thread tells it
    /// as it ends, after the last command buffers it ended came here, so none comes after the
    /// thread. The thread ends then whatever a stop's deadline was: one past a quiesce's deadline
    /// ends alone, once the GPU completed what was in flight and it retired that, so nothing in
    /// flight is left holding what it used, the core among it; the teardown joins it.
    pub(crate) fn stop(&self, core: &Core) {
        let mut state = self.lock();
        state.stop = true;
        self.wake(&mut state, core, false);
    }
}

/// The device is lost, or a submission failed, from `loss`, whose failing call the runtime timed
/// as `call` where it did: the submit thread ends what it holds and every later commit, and the
/// completion thread ends what is in flight once the device is idle, without waiting on the GPU
/// again. The loss's time and what is read with it are kept first, so they are set before
/// [`Device::loss`](crate::Device::loss) answers the loss and before any command buffer ends with
/// it ([`Done::loss_timing`]).
pub(crate) fn lose(core: &Core, loss: DeviceLoss, call: Option<Timed>) {
    core.done.lock().loss_seen(core, call);
    core.work.lose(loss);
    let mut state = core.done.lock();
    state.lost = true;
    core.done.wake(&mut state, core, false);
}

/// What the completion side reads once, as it learns of the device's first loss
/// ([`Done::loss_timing`]).
struct AtLoss {
    /// The host time it learned of the loss.
    at: u64,
    /// The failing call, where the runtime timed it.
    call: Option<Timed>,
    /// `Gauges::frees_in_flight` then.
    frees_in_flight: u64,
    /// The ranges freed in the [`fault::TRAIL`] before it, oldest first.
    freed: Vec<FaultRange>,
}

impl DoneState {
    /// A loss came, its failing call timed as `call` where the runtime timed it: for the first,
    /// its host time is read once, with the frees in flight and the ranges freed in the
    /// [`fault::TRAIL`] before it. The device's book of ranges takes its own lock under this
    /// one, as nothing that holds that lock takes this one.
    fn loss_seen(&mut self, core: &Core, call: Option<Timed>) {
        if self.loss.is_none() {
            let at = times::host_time();
            self.loss = Some(AtLoss {
                at,
                call,
                frees_in_flight: core.counters.live(Gauge::FreesInFlight),
                freed: core.spans.freed_since(at.saturating_sub(fault::TRAIL)),
            });
        }
    }

    /// The device is lost, as the completion thread finds it, at a call it timed as `call`
    /// where it did.
    fn lose(&mut self, core: &Core, call: Option<Timed>) {
        self.lost = true;
        self.loss_seen(core, call);
    }
}

/// What an upload's or a copy-in's retirement gives back once its round's handlers and listeners
/// returned ([`run`](Self::run)), so no handler waits for it: its recorder, whose command pool is
/// reset (`vkResetCommandPool`), and its pair of timestamp queries, the queries its submission
/// wrote reset first (`vkResetQueryPool`). A command buffer gives back what it used once its own
/// handlers returned, before its wait returns (`command::retire`).
#[derive(Default)]
pub(crate) struct Recycle {
    pub(crate) recorder: Option<Recorder>,
    /// The pair, with how many of its queries are reset ([`times::recycle`]).
    pub(crate) stamps: Option<Spent>,
    /// An upload's semaphores of release points, whose waits completed or were never submitted
    /// (`crate::release`), destroyed.
    pub(crate) semaphores: Vec<vk::Semaphore>,
}

impl Recycle {
    /// Gives it all back, the recorder first.
    pub(crate) fn run(self, core: &Core) {
        if let Some(recorder) = self.recorder {
            core.recorders.give_back(core, recorder);
        }
        if let Some((pair, count)) = self.stamps {
            times::recycle(core, pair, count);
        }
        for semaphore in self.semaphores {
            // SAFETY: the upload that waited for it retired: its wait completed, or its
            // submission never went.
            unsafe { core.device.destroy_semaphore(semaphore, None) };
        }
    }
}

impl Retiree {
    /// Retires it, a command buffer by its `completion`; an upload or a copy-in with its
    /// timestamps read where it completed (`times::read_own`), which it answers where both
    /// read. Answers too what it gives back once the round's handlers returned.
    fn retire(self, core: &Core, completion: Completion<'_>) -> (Option<(u64, u64)>, Recycle) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.done.enter(format!(
            "retiring {} of progress {}{}",
            match self.item {
                Item::Command { .. } => "a command buffer",
                Item::Upload(_) => "an upload",
                Item::CopyIn(_) => "a copy-in",
                Item::Part => "a command buffer's part",
            },
            self.value,
            if self.lost { ", lost" } else { "" }
        ));
        let end = match self.lost {
            true => OwnEnd::Lost,
            false => OwnEnd::Completed,
        };
        match self.item {
            Item::Command {
                cb,
                gpu,
                handlers,
                error,
                written,
            } => {
                command::retire(core, cb, gpu, handlers, error, written, completion);
                (None, Recycle::default())
            }
            Item::Upload(upload) => upload.answer(core, end),
            Item::CopyIn(copy_in) => copy_in.answer(core, end),
            Item::Part => (None, Recycle::default()),
        }
    }

    /// A completed command buffer's two timestamps, where it recorded both: the read does not
    /// wait (`readback::timestamps`), so a pair a cancelled submission never wrote reads as none.
    fn stamps(&self, core: &Core) -> Option<((u64, u64), u64)> {
        match &self.item {
            Item::Command {
                cb,
                error: None,
                written: 2,
                ..
            } => cb.stamps(core),
            _ => None,
        }
    }

    /// A command buffer's kernel start ([`CbInner::kernel_start`]), no later than its GPU start
    /// (`Calibration::place`); 0 for anything else.
    fn kernel_start(&self) -> u64 {
        match &self.item {
            Item::Command { cb, .. } => cb.kernel_start(),
            _ => 0,
        }
    }

    /// In flight at a loss.
    fn lost(mut self) -> Retiree {
        self.lost = true;
        if let Item::Command { error, .. } = &mut self.item {
            error.get_or_insert(CommandBufferError::DeviceLost { in_flight: true });
        }
        self
    }
}

/// The host times of a round of the completion thread's steps, which split each of its command
/// buffers' spans from their GPU end to their handlers (`Metrics::gpu_end_to_handler_steps_nanos`).
pub(crate) struct Round {
    /// The thread saw the round's completions.
    seen: u64,
    /// Its read of the round's timestamps began.
    read: u64,
    /// That read ended.
    stamped: u64,
    /// Its calibration ended, where the round read one; else the read's end.
    calibrated: u64,
}

impl Round {
    /// A round that saw its completions at `seen`, read its timestamps from `read` to `stamped`,
    /// and ended its calibration at `calibrated` (`stamped` where it read none).
    pub(crate) fn at(seen: u64, read: u64, stamped: u64, calibrated: u64) -> Round {
        Round {
            seen,
            read,
            stamped,
            calibrated,
        }
    }

    /// The steps of a command buffer's span from its GPU end, `end`, to its handlers, which
    /// begin at `handled`, its retirement having begun at `retiring`: each from the earlier of
    /// its two host times, 0 where the later comes first.
    pub(crate) fn steps(&self, end: u64, retiring: u64, handled: u64) -> [u64; HANDLER_STEPS] {
        [
            self.seen.saturating_sub(end),
            self.read.saturating_sub(self.seen),
            self.stamped.saturating_sub(self.read),
            self.calibrated.saturating_sub(self.stamped),
            retiring.saturating_sub(self.calibrated),
            handled.saturating_sub(retiring),
        ]
    }
}

/// What the completion thread knows of a command buffer's completion as it retires it: its GPU
/// times where they were read, its round, and the GPU spans retired before it.
pub(crate) struct Completion<'a> {
    pub(crate) gpu_times: Option<(u64, u64)>,
    /// Its GPU run, by its two timestamps' own span (`Ticks::span`), where
    /// both were read.
    pub(crate) gpu_run: Option<u64>,
    pub(crate) round: &'a Round,
    pub(crate) spans: &'a Spans,
    /// Whether its GPU run feeds its queue's expected run as it retires (`QueueInner::ran`): not
    /// for a member that completes before its submission's last, whose run the completion thread
    /// feeds as the last retires. So the join, the unseen joins and the parting of the groups
    /// the submit thread forms read the same runs, at the same points, as with one signal.
    pub(crate) expects: bool,
}

/// What a round of the completion thread saw of the progress semaphore.
enum Seen {
    /// A host wait reported this value reached (0: nothing new).
    Reached(u64),
    /// The counter read this value, which a host wait then reported not reached.
    Behind(u64),
}

/// Whether a host wait on `semaphore` for `value`, with a timeout of 0, reports it reached.
///
/// Err: the loss a failed wait names.
pub(crate) fn reached_by_wait(
    device: &ash::Device,
    semaphore: vk::Semaphore,
    value: u64,
) -> Result<bool, DeviceLoss> {
    let semaphores = [semaphore];
    let values = [value];
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(&semaphores)
        .values(&values);
    // SAFETY: the semaphore is a timeline semaphore of the device.
    match unsafe { device.wait_semaphores(&wait, 0) } {
        Ok(()) => Ok(true),
        Err(vk::Result::TIMEOUT) => Ok(false),
        Err(result) => Err(DeviceLoss::of("vkWaitSemaphores")(result)),
    }
}

/// The completion thread, until it is stopped.
pub(crate) fn run(core: Arc<Core>) {
    let done = &core.done;
    let device = &core.device;
    // The pairing of the GPU's clock with the host's (`Calibration`): on a device with clock
    // calibration, read as the device starts and again at a completion once the period has
    // passed since the last; on one without, taken at its first completion and again at a
    // completion once the period has passed.
    let mut calibration = Calibration::read(&core);
    let mut check_reading = calibration.is_some();
    // The latest end timestamp of a command buffer retired, and the value of the last held
    // group's submission whose gap was counted (`Metrics::held_start_gap_nanos`).
    let mut last_end: Option<u64> = None;
    let mut gapped = 0;
    // The GPU runs of the members of a group sent member by member that retired before its last,
    // in their order, with their queues: each feeds its queue's expected run as the last retires
    // (`Completion::expects`). No other submission's retirees come between, its values being
    // consecutive.
    let mut deferred: Vec<(Arc<QueueInner>, u64)> = Vec::new();
    // The latest GPU spans retired, on the host clock, under which a command buffer's span from
    // its scheduling to its GPU start may lie (`Metrics::scheduled_to_gpu_start_behind_nanos`).
    let mut spans = Spans::new();
    // A value the counter read and the host wait then reported not reached: the next wait is for
    // it, so the thread sleeps until the wait agrees rather than reading the counter again.
    let mut behind: Option<u64> = None;
    let mut state = done.lock();
    loop {
        let mut retire = std::mem::take(&mut state.ended);
        let fired = std::mem::take(&mut state.fire);
        let mut fire: Vec<(Listener, u64)> = Vec::new();
        let mut newly_lost = None;
        // The host time the thread saw this round's completions, which no GPU time of theirs
        // passes (`Calibration::place`).
        let mut seen_at = None;
        if state.lost {
            // The signals pending never come: the host waits for them end first.
            for event in state.watched.drain(..) {
                event.lose();
            }
            if let Some(last) = state.flight.back().map(|retiree| retiree.value) {
                // Nothing is pending once the device is idle, which a lost device reaches at once:
                // what was in flight before the idle wait no longer uses what it held, a lost
                // device's wait answering as its success does for that. Its values are marked
                // completed before it retires, as the GPU's are, so what waits for them goes
                // (`memory::Wait`). One submitted during the wait stays in flight for the next
                // round's own idle wait.
                state.waiting = Waiting::Not;
                drop(state);
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                done.enter("the lost device's idle wait (vkDeviceWaitIdle)".to_owned());
                core.wait_idle();
                state = done.lock();
                done.completed.fetch_max(last, Ordering::SeqCst);
                let idle = state
                    .flight
                    .partition_point(|retiree| retiree.value <= last);
                let commands = (state.flight.range(..idle))
                    .filter(|retiree| matches!(retiree.item, Item::Command { .. }))
                    .count();
                state.cbs_in_flight -= commands as u64;
                retire.extend(state.flight.drain(..idle).map(Retiree::lost));
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            state.syncs.clear();
        } else {
            if let (Some(front), Some(back)) = (state.flight.front(), state.flight.back()) {
                // A retirement tells the guest its command buffer completed and lets it read
                // what the GPU wrote, which Vulkan orders after the signal only through a host
                // wait on it ("signal operations happening before host operations that wait on
                // them"); the counter read states no such order. So nothing retires until a wait
                // on its value, with a timeout of 0, says it is reached. With one value pending,
                // that wait is the one call; with more, the counter read finds the highest value
                // reached and the wait confirms it.
                let (front, back) = (front.value, back.value);
                let seen = match front == back {
                    true => reached_by_wait(device, done.progress, front)
                        .map(|by| Seen::Reached(if by { front } else { 0 })),
                    // SAFETY: the progress semaphore is the device's.
                    false => unsafe { device.get_semaphore_counter_value(done.progress) }
                        .map_err(DeviceLoss::of("vkGetSemaphoreCounterValue"))
                        .and_then(|read| match read >= front {
                            true => reached_by_wait(device, done.progress, read).map(|by| {
                                if by {
                                    Seen::Reached(read)
                                } else {
                                    Seen::Behind(read)
                                }
                            }),
                            false => Ok(Seen::Reached(read)),
                        }),
                };
                match seen {
                    Ok(Seen::Reached(reached)) => {
                        let seen = times::host_time();
                        seen_at = Some(seen);
                        behind = None;
                        // Before the submit thread's mark is read (`Work::completed`).
                        done.completed.fetch_max(reached, Ordering::SeqCst);
                        let before = retire.len();
                        while state
                            .flight
                            .front()
                            .is_some_and(|retiree| retiree.value <= reached)
                        {
                            retire.extend(state.flight.pop_front());
                        }
                        #[cfg(any(target_os = "linux", target_os = "android"))]
                        while state
                            .syncs
                            .front()
                            .is_some_and(|(value, _)| *value <= reached)
                        {
                            state.syncs.pop_front();
                        }
                        // A round that took work: its time, with the command buffers still in
                        // flight, for a loss's timing (`Done::loss_timing`).
                        if retire.len() > before {
                            let commands = (retire[before..].iter())
                                .filter(|retiree| matches!(retiree.item, Item::Command { .. }))
                                .count();
                            state.cbs_in_flight -= commands as u64;
                            state.last_reached = Some((seen, state.cbs_in_flight));
                        }
                    }
                    Ok(Seen::Behind(read)) => {
                        // Nothing retires this round: the thread waits for the value again.
                        behind = Some(read);
                        core.counters.count(Metric::WaitsBehindCounter);
                    }
                    Err(loss) => {
                        state.lose(&core, None);
                        newly_lost = Some(loss);
                    }
                }
            }
            let mut index = 0;
            while index < state.watched.len() {
                // Only a count a host wait confirmed is the event's (`EventInner::take_in`); a
                // count read that none confirmed leaves the event watched, and the round's GPU
                // wait below blocks on its next pending signal.
                if state.watched[index].take_in(&mut fire) {
                    index += 1;
                } else {
                    state.watched.swap_remove(index);
                }
            }
        }
        for event in &fired {
            event.observe(None, &mut fire);
        }
        if newly_lost.is_some() || !retire.is_empty() || !fire.is_empty() {
            state.waiting = Waiting::Not;
            drop(state);
            // A round that fired events or found the device lost wakes held work whatever it
            // reached (`Work::completed`).
            let reached = (newly_lost.is_none() && fire.is_empty()).then(|| done.completed());
            if let Some(loss) = newly_lost {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                done.enter(format!("the loss's fault report and work.lose ({loss:?})"));
                core.work.lose(fault::report(&core, loss));
            }
            // `completed` was raised before the submit thread's mark is read (`Work::completed`):
            // what it holds goes as the completion left room. The round sees no completion until
            // it ends, so held work waits for its end.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("work.completed".to_owned());
            core.work.completed(reached);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("pool.retired".to_owned());
            core.pool.retired();
            // Handlers and listeners run with no lock held.
            // Each completed command buffer's timestamps are placed on the host clock by the
            // last pairing, taken again first where the period has passed since it, moved
            // earlier where it would place an end after the host time the thread saw it complete,
            // and later where it would place a start before the command buffer's kernel start.
            // A device with clock calibration reads both clocks; one without pairs the round's
            // latest end with that host time, so the round's own command buffers are placed by
            // it, the device's first included. The round's steps are timed by clock reads around
            // them (`Round`): two, and a third where it reads a calibration.
            let seen = seen_at.unwrap_or_else(times::host_time);
            let read = times::host_time();
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter(format!("reading {} retirees' timestamps", retire.len()));
            // Take a lower bound with the queries under the same state lock. No extra
            // timestamp read, lock or per-command allocation on the completion path.
            let mut sample = None;
            let stamps: Vec<_> = retire
                .iter()
                .map(|retiree| {
                    let (pair, earliest) = retiree.stamps(&core)?;
                    sample = Some((pair.1, earliest));
                    Some(pair)
                })
                .collect();
            let stamped = times::host_time();
            let mut calibrated = stamped;
            if sample.is_some()
                && calibration.is_none_or(|last| {
                    stamped.saturating_sub(last.host()) >= times::CALIBRATION_PERIOD
                })
            {
                let taken = match core.calibrated {
                    Some(_) => {
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        done.enter("reading the GPU clock's calibration".to_owned());
                        let read = Calibration::read(&core);
                        check_reading |= read.is_some();
                        calibrated = times::host_time();
                        read
                    }
                    None => Calibration::seen(&core, stamps.iter().flatten().map(|s| s.1), seen),
                };
                calibration = taken.or(calibration);
            }
            if check_reading {
                if let (Some(pair), Some((end, earliest))) = (&mut calibration, sample) {
                    pair.check_end(
                        &core.ticks,
                        end,
                        earliest,
                        seen,
                        stamps.iter().flatten().map(|s| s.1),
                    );
                    check_reading = false;
                }
            }
            let round = Round::at(seen, read, stamped, calibrated);
            let mut recycles = Vec::with_capacity(retire.len());
            for (retiree, stamps) in retire.into_iter().zip(stamps) {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                if let Some((start, end)) = stamps {
                    let own = false;
                    lock(&core.stamped).push(times::Stamped { own, start, end });
                }
                if let Some((start, end)) = stamps {
                    // Retirees come in submission order: the first of a held group's command
                    // buffers with both timestamps starts the GPU's time behind it, from the
                    // latest end before it where the start is the later.
                    if let Some(group) = retiree.held.filter(|&group| group != gapped) {
                        gapped = group;
                        if let Some(last) = last_end {
                            core.counters.held_start_gap(core.ticks.span(last, start));
                        }
                    }
                    if last_end.is_none_or(|last| core.ticks.span(last, end) > 0) {
                        last_end = Some(end);
                    }
                }
                let times = stamps
                    .zip(calibration.as_mut())
                    .map(|(stamps, calibration)| {
                        let within = (retiree.kernel_start(), seen);
                        calibration.place(&core.ticks, stamps, within)
                    });
                let gpu_run = stamps.map(|(start, end)| core.ticks.span(start, end));
                let early = retiree.value < retiree.last;
                if !early {
                    for (queue, run) in deferred.drain(..) {
                        queue.ran(run);
                    }
                } else if let (Item::Command { cb, .. }, Some(run)) = (&retiree.item, gpu_run) {
                    deferred.push((cb.queue.clone(), run));
                }
                let completion = Completion {
                    gpu_times: times,
                    gpu_run,
                    round: &round,
                    spans: &spans,
                    expects: !early,
                };
                // Its GPU span joins those the later ones' spans lie under: a command buffer's as
                // placed, an upload's or a copy-in's by the calibration as it stands.
                let (own, recycle) = retiree.retire(&core, completion);
                recycles.push(recycle);
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                if let Some((start, end)) = own {
                    lock(&core.stamped).push(times::Stamped {
                        own: true,
                        start,
                        end,
                    });
                }
                let own = own
                    .zip(calibration.as_ref())
                    .map(|((start, end), calibration)| {
                        (
                            calibration.at(&core.ticks, start),
                            calibration.at(&core.ticks, end),
                        )
                    });
                if let Some(span) = own.or(times) {
                    spans.push(span);
                }
            }
            // The GPU's writes before the signals the listeners see are the host's first: the
            // Shared memory the command buffers in flight may write is settled
            // (`crate::coherence`).
            if let Some(coherence) = &core.coherence {
                if !fire.is_empty() {
                    coherence.signal_seen(&core);
                }
            }
            for (listener, value) in fire {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                done.enter(format!("a listener of the value {value}"));
                listener(value);
            }
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("dropping the round's fired events".to_owned());
            drop(fired);
            // What the round's uploads and copy-ins used goes back once its handlers and listeners
            // returned, so none of them waited for it: their command pools and timestamp queries
            // reset.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter(format!("recycling {} retirees", recycles.len()));
            for recycle in recycles {
                recycle.run(&core);
            }
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("taking the completion side's lock at the round's end".to_owned());
            state = done.lock();
            continue;
        }
        drop(fired);
        if state.stop && state.flight.is_empty() {
            break;
        }
        if state.lost || (state.flight.is_empty() && state.watched.is_empty()) {
            state.waiting = Waiting::Host;
            state = done
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.waiting = Waiting::Not;
            continue;
        }
        let mut semaphores = Vec::new();
        let mut values = Vec::new();
        let target = (state.flight.front()).map(|retiree| retiree.value.max(behind.unwrap_or(0)));
        if let Some(value) = target {
            semaphores.push(done.progress);
            values.push(value);
        }
        for event in &state.watched {
            if let Some(count) = event.next_pending() {
                semaphores.push(event.semaphore);
                values.push(count);
            }
        }
        semaphores.push(done.wake);
        values.push(state.woken + 1);
        state.waiting = Waiting::Gpu {
            progress: target.is_some(),
        };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        state.waits_for.clone_from(&values);
        // The oldest batch in flight's SYNC_FD stands for the watched events too. Each pending
        // event signal was staged in a submission still in flight (`stage`, `sent`), at or after
        // that batch on the one queue, so the poll ends by the time the submission that signals the
        // event has finished, and the next round confirms the event itself. That can be later than
        // the signal, by the rest of its submission, but it is not a spin (Turnip's KGSL timeline
        // `WAIT_ANY` polls in userspace). An event with no batch in flight keeps the timeline wait.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let sync_target = target
            .and_then(|t| {
                let sync = done.sync_wait.get()?;
                let (_, fd) = state.syncs.iter().find(|(v, _)| *v == t)?;
                drain_eventfd(&sync.wake_fd);
                Some((sync, Arc::clone(fd)))
            });
        drop(state);
        let wait_timelines = || {
            let wait = vk::SemaphoreWaitInfo::default()
                .flags(vk::SemaphoreWaitFlags::ANY)
                .semaphores(&semaphores)
                .values(&values);
            // SAFETY: each timeline semaphore belongs to the device and stays live
            // while the state holds its event or the core lives.
            unsafe { device.wait_semaphores(&wait, u64::MAX) }
        };
        let began = times::host_time();
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let (result, consumed_fd) = if let Some((sync, sync_fd)) = sync_target {
            let sync_ready = poll_sync_or_wake(&sync_fd, &sync.wake_fd);
            (Ok(()), sync_ready.then_some(sync_fd))
        } else {
            (wait_timelines(), None)
        };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let result = wait_timelines();
        // Apply the device tests' failure after either wait returns.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let result =
            match (core.fail_gpu_waits).try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            }) {
                Ok(_) => Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                Err(_) => result,
            };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.counters.event_read(crate::counters::event_step::WAKE);
        state = done.lock();
        state.waiting = Waiting::Not;
        // The round reads every change, an owed wake's among them.
        state.owed = false;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(sync_fd) = consumed_fd {
            if let Some(pos) = state
                .syncs
                .iter()
                .position(|(_, fd)| Arc::ptr_eq(fd, &sync_fd))
            {
                state.syncs.remove(pos);
            }
        }
        match result {
            Err(vk::Result::TIMEOUT) | Ok(()) => {}
            Err(result) => {
                let nanos = times::host_time().saturating_sub(began);
                let met_free = None;
                state.lose(&core, Some(Timed { nanos, met_free }));
                drop(state);
                core.work.lose(fault::report(
                    &core,
                    DeviceLoss::of("vkWaitSemaphores")(result),
                ));
                state = done.lock();
            }
        }
    }
    let watched = std::mem::take(&mut state.watched);
    let fired = std::mem::take(&mut state.fire);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    state.syncs.clear();
    drop(state);
    drop((watched, fired));
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(any(test, target_os = "linux", target_os = "android"))]
const WAIT_ANY_PROBE_NS: u64 = 3_000_000;
#[cfg(any(test, target_os = "linux", target_os = "android"))]
const WAIT_ANY_SPIN_CPU_NS: u64 = 500_000;

/// Returns `true` when a `WAIT_ANY` timeout probe appears to have busy-spun on CPU rather than
/// sleeping in the kernel.
#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn wait_any_probe_spun(wall_ns: u64, cpu_ns: u64) -> bool {
    if wall_ns < WAIT_ANY_PROBE_NS / 3 {
        return true;
    }
    cpu_ns >= WAIT_ANY_SPIN_CPU_NS || cpu_ns.saturating_mul(4) >= wall_ns
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn clock_ns(clock: libc::clockid_t) -> Option<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid writable `timespec` for `clock_gettime`.
    if unsafe { libc::clock_gettime(clock, &raw mut ts) } != 0 {
        return None;
    }
    let sec = u64::try_from(ts.tv_sec).ok()?;
    let nsec = u64::try_from(ts.tv_nsec).ok()?;
    sec.checked_mul(1_000_000_000)?.checked_add(nsec)
}

/// Probes once at device creation whether `vkWaitSemaphores(WAIT_ANY)` over `[progress, wake]`
/// busy-spins on CPU versus sleeping in the kernel.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn wait_any_spins(device: &ash::Device, progress: vk::Semaphore, wake: vk::Semaphore) -> bool {
    let semaphores = [progress, wake];
    let values = [1u64, 1u64];
    let wait = vk::SemaphoreWaitInfo::default()
        .flags(vk::SemaphoreWaitFlags::ANY)
        .semaphores(&semaphores)
        .values(&values);
    let (Some(wall_start), Some(cpu_start)) = (
        clock_ns(libc::CLOCK_MONOTONIC),
        clock_ns(libc::CLOCK_THREAD_CPUTIME_ID),
    ) else {
        return true;
    };
    // SAFETY: `progress` and `wake` are live timeline semaphores on `device` at initial value 0.
    let result = unsafe { device.wait_semaphores(&wait, WAIT_ANY_PROBE_NS) };
    let (Some(wall_end), Some(cpu_end)) = (
        clock_ns(libc::CLOCK_MONOTONIC),
        clock_ns(libc::CLOCK_THREAD_CPUTIME_ID),
    ) else {
        return true;
    };
    let wall_ns = wall_end.saturating_sub(wall_start);
    let cpu_ns = cpu_end.saturating_sub(cpu_start);
    result != Err(vk::Result::TIMEOUT) || wait_any_probe_spun(wall_ns, cpu_ns)
}

impl Core {
    /// Waits, up to `deadline`, for the batch of progress `value` and every one before it. True
    /// once they completed, or the device is lost and runs nothing more; false at the deadline.
    pub(crate) fn wait_progress(&self, value: u64, deadline: Option<Instant>) -> bool {
        let semaphores = [self.done.progress];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let nanos = deadline.map_or(u64::MAX, |deadline| {
            nanos(deadline.saturating_duration_since(Instant::now()))
        });
        // SAFETY: the progress semaphore is the device's.
        let result = unsafe { self.device.wait_semaphores(&wait, nanos) };
        result != Err(vk::Result::TIMEOUT)
    }
}

#[cfg(test)]
mod spin_probe_tests {
    use super::*;

    #[test]
    fn wait_any_probe_distinguishes_kernel_sleep_from_cpu_spin() {
        // Clean kernel sleep (~3 ms wall, 20 us thread CPU).
        assert!(!wait_any_probe_spun(3_050_000, 20_000));
        // Clean kernel sleep preempted for 10 ms still has low thread CPU.
        assert!(!wait_any_probe_spun(13_000_000, 40_000));
        // Tight userspace spin (~3 ms wall, 2.9 ms thread CPU).
        assert!(wait_any_probe_spun(3_050_000, 2_900_000));
        // Short-sleep polling (~3 ms wall, 900 us thread CPU).
        assert!(wait_any_probe_spun(3_050_000, 900_000));
        // Spin preempted for 10 ms still trips the absolute CPU budget.
        assert!(wait_any_probe_spun(13_000_000, 2_800_000));
        // Suspiciously early return falls back conservatively to SYNC_FD.
        assert!(wait_any_probe_spun(100_000, 10_000));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "android")))]
mod tests {
    use super::*;

    fn pipe_fds() -> (OwnedFd, OwnedFd) {
        let mut fds = [-1; 2];
        // SAFETY: `fds` points to 2 writable `c_int` entries.
        assert_eq!(
            unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) },
            0
        );
        // SAFETY: `pipe2` returned 0, yielding two valid open file descriptors.
        unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
    }

    fn nonblocking_eventfd() -> OwnedFd {
        // SAFETY: valid flags for `eventfd`.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        assert!(fd >= 0);
        // SAFETY: `fd >= 0` is a freshly created eventfd.
        unsafe { OwnedFd::from_raw_fd(fd) }
    }

    #[test]
    fn poll_sync_or_wake_prefers_ready_sync_fd() {
        let (sync_read, sync_write) = pipe_fds();
        let wake_fd = nonblocking_eventfd();
        let byte = 1u8;
        // SAFETY: `byte` is 1 readable byte and `sync_write` is an open pipe write end.
        assert_eq!(
            unsafe { libc::write(sync_write.as_raw_fd(), (&raw const byte).cast(), 1) },
            1
        );
        assert!(poll_sync_or_wake(&sync_read, &wake_fd));
    }

    #[test]
    fn poll_sync_or_wake_returns_false_on_wake_eventfd_and_drains() {
        let (sync_read, _sync_write) = pipe_fds();
        let wake_fd = nonblocking_eventfd();
        signal_eventfd(&wake_fd);
        assert!(!poll_sync_or_wake(&sync_read, &wake_fd));
        drain_eventfd(&wake_fd);
        let mut buf = 0u64;
        // SAFETY: `buf` is 8 writable bytes and `wake_fd` is non-blocking.
        let n = unsafe {
            libc::read(
                wake_fd.as_raw_fd(),
                (&raw mut buf).cast(),
                std::mem::size_of::<u64>(),
            )
        };
        assert_eq!(n, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EAGAIN)
        );
    }
}
