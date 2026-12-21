// SPDX-License-Identifier: MIT
use std::ffi::OsString;
use std::io;
use std::mem::size_of;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStringExt;
use std::path::Path;
use std::ptr;

use super::{
    EAGAIN, EINTR, IN_CLOEXEC, IN_IGNORED, IN_NONBLOCK, IN_Q_OVERFLOW, IN_UNMOUNT, SFD_CLOEXEC,
    SFD_NONBLOCK, SIG_BLOCK, SIG_SETMASK, SIGINT, SIGTERM, owned_fd_from_raw, path_to_cstring,
    read_fd,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct SigSet {
    val: [u64; 16],
}

const _: () = assert!(size_of::<SigSet>() == 128);

#[repr(C)]
#[derive(Clone, Copy)]
struct InotifyEventHeader {
    wd: i32,
    mask: u32,
    cookie: u32,
    len: u32,
}

const _: () = assert!(size_of::<InotifyEventHeader>() == 16);

// SAFETY: Standard Linux x86_64 libc inotify and signalfd wrappers linked by std; no safe std equivalents exist.
unsafe extern "C" {
    fn inotify_init1(flags: i32) -> i32;
    fn inotify_add_watch(fd: i32, pathname: *const i8, mask: u32) -> i32;
    fn sigemptyset(set: *mut SigSet) -> i32;
    fn sigaddset(set: *mut SigSet, signum: i32) -> i32;
    fn sigprocmask(how: i32, set: *const SigSet, oldset: *mut SigSet) -> i32;
    fn signalfd(fd: i32, mask: *const SigSet, flags: i32) -> i32;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InotifyEvent {
    pub wd: i32,
    pub mask: u32,
    pub name: OsString,
}

impl InotifyEvent {
    #[must_use]
    pub fn overflow(&self) -> bool {
        (self.mask & IN_Q_OVERFLOW) != 0
    }

    #[must_use]
    pub fn watch_ended(&self) -> bool {
        (self.mask & (IN_UNMOUNT | IN_IGNORED)) != 0
    }
}

pub struct InotifyWatcher {
    fd: OwnedFd,
}

impl InotifyWatcher {
    pub fn new() -> io::Result<Self> {
        // SAFETY: inotify_init1 takes valid IN_NONBLOCK | IN_CLOEXEC flags; std does not wrap inotify.
        let fd = owned_fd_from_raw(unsafe { inotify_init1(IN_NONBLOCK | IN_CLOEXEC) })?;
        Ok(Self { fd })
    }

    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    pub fn add_watch(&self, path: &Path, mask: u32) -> io::Result<i32> {
        let cpath = path_to_cstring(path)?;
        // SAFETY: fd is an open inotify descriptor owned by self and cpath is NUL-terminated.
        let wd = unsafe { inotify_add_watch(self.fd.as_raw_fd(), cpath.as_ptr(), mask) };
        if wd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(wd)
    }

    pub fn read_events(&self) -> io::Result<Vec<InotifyEvent>> {
        let mut events = Vec::new();
        let mut buf = [0u8; 4096];
        let header_size = size_of::<InotifyEventHeader>();
        loop {
            let count = match read_fd(self.fd.as_raw_fd(), &mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(err),
            };
            let mut offset = 0usize;
            while offset + header_size <= count {
                let wd = i32::from_ne_bytes([
                    buf[offset],
                    buf[offset + 1],
                    buf[offset + 2],
                    buf[offset + 3],
                ]);
                let mask = u32::from_ne_bytes([
                    buf[offset + 4],
                    buf[offset + 5],
                    buf[offset + 6],
                    buf[offset + 7],
                ]);
                let name_len = usize::try_from(u32::from_ne_bytes([
                    buf[offset + 12],
                    buf[offset + 13],
                    buf[offset + 14],
                    buf[offset + 15],
                ]))
                .unwrap_or(0);
                offset += header_size;
                if offset + name_len > count {
                    break;
                }
                let raw_name = &buf[offset..offset + name_len];
                offset += name_len;
                let end = raw_name
                    .iter()
                    .position(|&byte| byte == 0)
                    .unwrap_or(raw_name.len());
                events.push(InotifyEvent {
                    wd,
                    mask,
                    name: OsString::from_vec(raw_name[..end].to_vec()),
                });
            }
        }
        Ok(events)
    }
}

pub struct SignalWatcher {
    fd: OwnedFd,
    prev_mask: SigSet,
}

impl SignalWatcher {
    pub fn new() -> io::Result<Self> {
        let mut mask = SigSet { val: [0u64; 16] };
        let mut prev_mask = SigSet { val: [0u64; 16] };
        // SAFETY: mask is valid initialized SigSet storage for libc sigemptyset; std has no signalfd API.
        if unsafe { sigemptyset(&raw mut mask) } < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: mask is initialized and SIGINT is a valid Linux signal number.
        if unsafe { sigaddset(&raw mut mask, SIGINT) } < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: mask is initialized and SIGTERM is a valid Linux signal number.
        if unsafe { sigaddset(&raw mut mask, SIGTERM) } < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: mask and prev_mask are valid SigSet buffers for libc sigprocmask.
        if unsafe { sigprocmask(SIG_BLOCK, &raw const mask, &raw mut prev_mask) } < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: mask is initialized; signalfd creates a fresh descriptor with SFD_NONBLOCK | SFD_CLOEXEC.
        let fd = match owned_fd_from_raw(unsafe {
            signalfd(-1, &raw const mask, SFD_NONBLOCK | SFD_CLOEXEC)
        }) {
            Ok(fd) => fd,
            Err(err) => {
                // SAFETY: prev_mask was populated by sigprocmask above and is valid for restoration.
                let restore_rc =
                    unsafe { sigprocmask(SIG_SETMASK, &raw const prev_mask, ptr::null_mut()) };
                if restore_rc < 0 {
                    eprintln!(
                        "controller-core: failed to restore signal mask: {}",
                        io::Error::last_os_error()
                    );
                }
                return Err(err);
            }
        };
        Ok(Self { fd, prev_mask })
    }

    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    pub fn drain(&self) {
        let mut buf = [0u8; 128];
        loop {
            match read_fd(self.fd.as_raw_fd(), &mut buf) {
                Ok(0) => break,
                Ok(_) => {}
                Err(err)
                    if err.kind() == io::ErrorKind::WouldBlock
                        || matches!(err.raw_os_error(), Some(EAGAIN | EINTR)) =>
                {
                    break;
                }
                Err(err) => {
                    eprintln!("controller-core: signalfd read failed: {err}");
                    break;
                }
            }
        }
    }
}

impl Drop for SignalWatcher {
    fn drop(&mut self) {
        // SAFETY: prev_mask was saved by sigprocmask when SignalWatcher was created.
        let restore_rc =
            unsafe { sigprocmask(SIG_SETMASK, &raw const self.prev_mask, ptr::null_mut()) };
        if restore_rc < 0 {
            eprintln!(
                "controller-core: failed to restore signal mask: {}",
                io::Error::last_os_error()
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod test_signals {
    use std::io;

    // SAFETY: Standard Linux pthread_self and pthread_kill libc symbols linked by std.
    unsafe extern "C" {
        fn pthread_self() -> u64;
        fn pthread_kill(thread: u64, sig: i32) -> i32;
    }

    pub(crate) fn send_to_current_thread(sig: i32) -> io::Result<()> {
        // SAFETY: pthread_self returns the valid pthread handle of the calling thread; pthread_kill targets only this thread where SignalWatcher has blocked sig.
        let rc = unsafe { pthread_kill(pthread_self(), sig) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        Ok(())
    }
}
