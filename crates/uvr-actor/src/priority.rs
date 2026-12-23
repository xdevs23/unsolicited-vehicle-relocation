// SPDX-License-Identifier: MIT

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

pub const LOWEST_LINUX_NICE: i32 = 19;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadSchedulingClass {
    Realtime,
    Normal,
    Idle,
}

static SCHEDULING_REFUSAL_LOGGED: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::{c_int, c_long, c_ulong};
    use std::io;

    use super::ThreadSchedulingClass;

    const CALLING_THREAD: c_int = 0;
    const SCHED_NORMAL: c_int = 0;
    const SCHED_RR: c_int = 2;
    const SCHED_IDLE: c_int = 5;
    const SCHED_RESET_ON_FORK: c_int = 0x4000_0000;
    const RLIMIT_RTPRIO: c_int = 14;
    const IOPRIO_WHO_PROCESS: c_int = 1;
    const IOPRIO_CLASS_NONE: c_int = 0;
    const IOPRIO_CLASS_IDLE: c_int = 3;
    const IOPRIO_CLASS_SHIFT: u32 = 13;

    #[cfg(target_arch = "x86_64")]
    const SYS_IOPRIO_SET: c_long = 251;
    #[cfg(target_arch = "aarch64")]
    const SYS_IOPRIO_SET: c_long = 30;

    #[repr(C)]
    struct SchedParam {
        sched_priority: c_int,
    }

    #[repr(C)]
    struct ResourceLimit {
        soft: c_ulong,
        hard: c_ulong,
    }

    // SAFETY: Standard Linux libc symbols linked by std; no safe std API changes a thread's
    // Linux scheduling policy (`SCHED_RR`/`SCHED_IDLE`/`SCHED_OTHER`), reads its limits, or sets
    // its I/O scheduling class (`ioprio_set`).
    unsafe extern "C" {
        fn sched_setscheduler(pid: c_int, policy: c_int, param: *const SchedParam) -> c_int;
        fn sched_getscheduler(pid: c_int) -> c_int;
        fn sched_get_priority_min(policy: c_int) -> c_int;
        fn sched_get_priority_max(policy: c_int) -> c_int;
        fn getrlimit(resource: c_int, limit: *mut ResourceLimit) -> c_int;
        fn syscall(num: c_long, ...) -> c_long;
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn set_thread_ioprio(tid: c_int, class: ThreadSchedulingClass) {
        let ioprio = match class {
            ThreadSchedulingClass::Realtime | ThreadSchedulingClass::Normal => {
                IOPRIO_CLASS_NONE << IOPRIO_CLASS_SHIFT
            }
            ThreadSchedulingClass::Idle => IOPRIO_CLASS_IDLE << IOPRIO_CLASS_SHIFT,
        };
        // SAFETY: `SYS_IOPRIO_SET` takes three `c_int` arguments (`which`, `who` naming a
        // thread, `ioprio`) with no pointer dereferences; the kernel rejects unknown thread IDs.
        let rc = unsafe { syscall(SYS_IOPRIO_SET, IOPRIO_WHO_PROCESS, tid, ioprio) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::PermissionDenied {
                eprintln!("uvr-actor: ioprio_set failed for {class:?}: {err}");
            }
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn set_thread_ioprio(_tid: c_int, _class: ThreadSchedulingClass) {}

    fn thread_policy(tid: c_int) -> io::Result<c_int> {
        // SAFETY: `sched_getscheduler` takes a thread ID by value without pointer dereferences.
        let policy = unsafe { sched_getscheduler(tid) };
        if policy < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(policy)
    }

    fn inherited_reset_on_fork(tid: c_int) -> io::Result<c_int> {
        Ok(thread_policy(tid)? & SCHED_RESET_ON_FORK)
    }

    fn realtime_priority() -> io::Result<c_int> {
        // SAFETY: `sched_get_priority_min` takes the policy by value and dereferences no pointers.
        let lowest = unsafe { sched_get_priority_min(SCHED_RR) };
        // SAFETY: `sched_get_priority_max` takes the policy by value and dereferences no pointers.
        let highest = unsafe { sched_get_priority_max(SCHED_RR) };
        if lowest < 0 || highest < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut limit = ResourceLimit { soft: 0, hard: 0 };
        // SAFETY: `limit` is a writable `struct rlimit` with the glibc layout of two `unsigned long`.
        if unsafe { getrlimit(RLIMIT_RTPRIO, &raw mut limit) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let permitted = c_int::try_from(limit.soft).map_or(highest, |soft| soft.min(highest));
        Ok(lowest + (permitted - lowest).max(0) / 2)
    }

    pub(super) fn set_current_thread_scheduling(class: ThreadSchedulingClass) -> io::Result<()> {
        set_thread_scheduling(CALLING_THREAD, class)
    }

    pub(super) fn set_thread_scheduling(
        tid: c_int,
        class: ThreadSchedulingClass,
    ) -> io::Result<()> {
        let (policy, sched_priority) = match class {
            ThreadSchedulingClass::Realtime => {
                (SCHED_RR | SCHED_RESET_ON_FORK, realtime_priority()?)
            }
            ThreadSchedulingClass::Normal => (SCHED_NORMAL | inherited_reset_on_fork(tid)?, 0),
            ThreadSchedulingClass::Idle => (SCHED_IDLE | inherited_reset_on_fork(tid)?, 0),
        };
        let param = SchedParam { sched_priority };
        // SAFETY: `param` is an initialized `SchedParam` outliving the call, and the kernel rejects
        // thread IDs that do not exist.
        let rc = unsafe { sched_setscheduler(tid, policy, &raw const param) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        set_thread_ioprio(tid, class);
        Ok(())
    }

    pub(super) fn current_thread_scheduling() -> io::Result<ThreadSchedulingClass> {
        match thread_policy(CALLING_THREAD)? & !SCHED_RESET_ON_FORK {
            SCHED_RR => Ok(ThreadSchedulingClass::Realtime),
            SCHED_IDLE => Ok(ThreadSchedulingClass::Idle),
            _ => Ok(ThreadSchedulingClass::Normal),
        }
    }

    pub(super) fn current_thread_nice() -> io::Result<i32> {
        rustix::process::getpriority_process(None).map_err(io::Error::from)
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::io;

    use super::ThreadSchedulingClass;

    pub(super) fn set_current_thread_scheduling(_class: ThreadSchedulingClass) -> io::Result<()> {
        Ok(())
    }

    pub(super) fn set_thread_scheduling(
        _tid: i32,
        _class: ThreadSchedulingClass,
    ) -> io::Result<()> {
        Ok(())
    }

    pub(super) fn current_thread_scheduling() -> io::Result<ThreadSchedulingClass> {
        Ok(ThreadSchedulingClass::Normal)
    }

    pub(super) fn current_thread_nice() -> io::Result<i32> {
        Ok(0)
    }
}

pub fn set_current_thread_scheduling(class: ThreadSchedulingClass) -> io::Result<()> {
    imp::set_current_thread_scheduling(class)
}

pub fn set_thread_scheduling(tid: i32, class: ThreadSchedulingClass) -> io::Result<()> {
    imp::set_thread_scheduling(tid, class)
}

pub fn current_thread_scheduling() -> io::Result<ThreadSchedulingClass> {
    imp::current_thread_scheduling()
}

pub(crate) fn current_thread_nice() -> io::Result<i32> {
    imp::current_thread_nice()
}

pub fn enter_scheduling_class(class: ThreadSchedulingClass) {
    if class != ThreadSchedulingClass::Normal
        && let Err(err) = set_current_thread_scheduling(class)
        && !SCHEDULING_REFUSAL_LOGGED.swap(true, Ordering::Relaxed)
    {
        eprintln!(
            "uvr-actor: {class:?} thread scheduling refused ({err}); continuing with normal scheduling"
        );
    }
}
