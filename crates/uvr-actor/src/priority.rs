// SPDX-License-Identifier: MIT

use std::io;

pub const LOWEST_LINUX_NICE: i32 = 19;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadSchedulingClass {
    Normal,
    Idle,
}

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::{c_int, c_long};
    use std::io;

    use super::ThreadSchedulingClass;

    const SCHED_NORMAL: c_int = 0;
    const SCHED_IDLE: c_int = 5;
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

    // SAFETY: Standard Linux libc symbols linked by std; no safe std API changes a thread's
    // Linux scheduling policy (`SCHED_IDLE`/`SCHED_OTHER`) or I/O scheduling class (`ioprio_set`).
    unsafe extern "C" {
        fn sched_setscheduler(pid: c_int, policy: c_int, param: *const SchedParam) -> c_int;
        fn sched_getscheduler(pid: c_int) -> c_int;
        fn syscall(num: c_long, ...) -> c_long;
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn set_current_thread_ioprio(class: ThreadSchedulingClass) {
        let ioprio = match class {
            ThreadSchedulingClass::Normal => IOPRIO_CLASS_NONE << IOPRIO_CLASS_SHIFT,
            ThreadSchedulingClass::Idle => IOPRIO_CLASS_IDLE << IOPRIO_CLASS_SHIFT,
        };
        // SAFETY: `SYS_IOPRIO_SET` takes three `c_int` arguments (`which`, `who = 0` for the
        // calling thread, `ioprio`) with no pointer dereferences.
        let rc = unsafe { syscall(SYS_IOPRIO_SET, IOPRIO_WHO_PROCESS, 0 as c_int, ioprio) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::PermissionDenied {
                eprintln!("uvr-actor: ioprio_set failed for {class:?}: {err}");
            }
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn set_current_thread_ioprio(_class: ThreadSchedulingClass) {}

    pub(super) fn set_current_thread_scheduling(class: ThreadSchedulingClass) -> io::Result<()> {
        let policy = match class {
            ThreadSchedulingClass::Normal => SCHED_NORMAL,
            ThreadSchedulingClass::Idle => SCHED_IDLE,
        };
        let param = SchedParam { sched_priority: 0 };
        // SAFETY: `pid = 0` targets the calling thread and `param` is an initialized `SchedParam`.
        let rc = unsafe { sched_setscheduler(0, policy, &raw const param) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        set_current_thread_ioprio(class);
        Ok(())
    }

    pub(super) fn current_thread_scheduling() -> io::Result<ThreadSchedulingClass> {
        // SAFETY: `pid = 0` queries the calling thread's scheduling policy without pointers.
        let policy = unsafe { sched_getscheduler(0) };
        if policy < 0 {
            return Err(io::Error::last_os_error());
        }
        if policy == SCHED_IDLE {
            Ok(ThreadSchedulingClass::Idle)
        } else {
            Ok(ThreadSchedulingClass::Normal)
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::io;

    use super::ThreadSchedulingClass;

    pub(super) fn set_current_thread_scheduling(_class: ThreadSchedulingClass) -> io::Result<()> {
        Ok(())
    }

    pub(super) fn current_thread_scheduling() -> io::Result<ThreadSchedulingClass> {
        Ok(ThreadSchedulingClass::Normal)
    }
}

pub fn set_current_thread_scheduling(class: ThreadSchedulingClass) -> io::Result<()> {
    imp::set_current_thread_scheduling(class)
}

pub fn current_thread_scheduling() -> io::Result<ThreadSchedulingClass> {
    imp::current_thread_scheduling()
}
