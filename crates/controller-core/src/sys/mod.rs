// SPDX-License-Identifier: MIT
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("controller bridge requires x86_64 Linux");

mod net;
mod watch;

use std::ffi::{CString, c_ulong, c_void};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

pub use net::{
    PollFd, SockAddrVm, accept_nonblocking, poll_fds, recv_nonblocking, send_nonblocking,
    vsock_connect, vsock_listen,
};
#[cfg(test)]
pub(crate) use watch::test_signals;
pub use watch::{InotifyEvent, InotifyWatcher, SignalWatcher};

pub const AF_VSOCK: i32 = 40;
pub const SOCK_STREAM: i32 = 1;
pub const SOCK_NONBLOCK: i32 = 0x0000_0800;
pub const SOCK_CLOEXEC: i32 = 0x0008_0000;

pub const VMADDR_CID_ANY: u32 = 0xFFFF_FFFF;
pub const VMADDR_CID_HOST: u32 = 2;
pub const VMADDR_PORT_ANY: u32 = 0xFFFF_FFFF;

pub const SOL_SOCKET: i32 = 1;
pub const SO_ERROR: i32 = 4;
pub const MSG_NOSIGNAL: i32 = 0x4000;

pub const POLLIN: i16 = 0x0001;
pub const POLLOUT: i16 = 0x0004;
pub const POLLERR: i16 = 0x0008;
pub const POLLHUP: i16 = 0x0010;
pub const POLLNVAL: i16 = 0x0020;

pub const IN_ATTRIB: u32 = 0x0000_0004;
pub const IN_MOVED_FROM: u32 = 0x0000_0040;
pub const IN_MOVED_TO: u32 = 0x0000_0080;
pub const IN_CREATE: u32 = 0x0000_0100;
pub const IN_DELETE: u32 = 0x0000_0200;
pub const IN_DELETE_SELF: u32 = 0x0000_0400;
pub const IN_MOVE_SELF: u32 = 0x0000_0800;
pub const IN_UNMOUNT: u32 = 0x0000_2000;
pub const IN_Q_OVERFLOW: u32 = 0x0000_4000;
pub const IN_IGNORED: u32 = 0x0000_8000;
pub const IN_NONBLOCK: i32 = 0x0000_0800;
pub const IN_CLOEXEC: i32 = 0x0008_0000;

pub const SFD_NONBLOCK: i32 = 0x0000_0800;
pub const SFD_CLOEXEC: i32 = 0x0008_0000;
pub const SIGINT: i32 = 2;
pub const SIGTERM: i32 = 15;
pub const SIG_BLOCK: i32 = 0;
pub const SIG_SETMASK: i32 = 2;

pub const O_RDONLY: i32 = 0x0000_0000;
pub const O_WRONLY: i32 = 0x0000_0001;
pub const O_RDWR: i32 = 0x0000_0002;
pub const O_CREAT: i32 = 0x0000_0040;
pub const O_EXCL: i32 = 0x0000_0080;
pub const O_NONBLOCK: i32 = 0x0000_0800;
pub const O_NOFOLLOW: i32 = 0x0002_0000;
pub const O_CLOEXEC: i32 = 0x0008_0000;

pub const F_GETFD: i32 = 1;
pub const F_GETFL: i32 = 3;
pub const F_SETFL: i32 = 4;

pub const ENOENT: i32 = 2;
pub const EINTR: i32 = 4;
pub const EIO: i32 = 5;
pub const EIO_U16: u16 = 5;
pub const EAGAIN: i32 = 11;
pub const ENODEV: i32 = 19;
pub const ENOTDIR: i32 = 20;
pub const EINVAL: i32 = 22;
pub const ENFILE: i32 = 23;
pub const EMFILE: i32 = 24;
pub const EPIPE: i32 = 32;
pub const EOPNOTSUPP: i32 = 95;
pub const EOPNOTSUPP_U16: u16 = 95;
pub const ECONNABORTED: i32 = 103;
pub const ECONNRESET: i32 = 104;
pub const ENOTCONN: i32 = 107;
pub const ESHUTDOWN: i32 = 108;
pub const EINPROGRESS: i32 = 115;

const _: () = assert!(EIO == 5 && EIO_U16 == 5);
const _: () = assert!(EOPNOTSUPP == 95 && EOPNOTSUPP_U16 == 95);

pub const IOC_NONE: u32 = 0;
pub const IOC_WRITE: u32 = 1;
pub const IOC_READ: u32 = 2;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = 8;
const IOC_SIZESHIFT: u32 = 16;
const IOC_DIRSHIFT: u32 = 30;

#[must_use]
pub const fn linux_ioc(dir: u32, ioc_type: u8, nr: u8, size: u32) -> u64 {
    ((dir as u64) << IOC_DIRSHIFT)
        | ((ioc_type as u64) << IOC_TYPESHIFT)
        | ((nr as u64) << IOC_NRSHIFT)
        | ((size as u64) << IOC_SIZESHIFT)
}

#[must_use]
pub const fn linux_io(ioc_type: u8, nr: u8) -> u64 {
    linux_ioc(IOC_NONE, ioc_type, nr, 0)
}

#[must_use]
pub const fn linux_ior(ioc_type: u8, nr: u8, size: u32) -> u64 {
    linux_ioc(IOC_READ, ioc_type, nr, size)
}

#[must_use]
pub const fn linux_iow(ioc_type: u8, nr: u8, size: u32) -> u64 {
    linux_ioc(IOC_WRITE, ioc_type, nr, size)
}

#[must_use]
pub const fn linux_iowr(ioc_type: u8, nr: u8, size: u32) -> u64 {
    linux_ioc(IOC_WRITE | IOC_READ, ioc_type, nr, size)
}

#[must_use]
pub fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

// SAFETY: Standard Linux x86_64 libc syscall wrappers linked by std; no safe std equivalents exist for raw fd flags, open flags, getrandom, and ioctl.
unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn ioctl(fd: i32, request: c_ulong, ...) -> i32;
    fn open(path: *const i8, oflag: i32, ...) -> i32;
    fn fchmod(fd: i32, mode: u32) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
    fn getrandom(buf: *mut u8, buflen: usize, flags: u32) -> isize;
}

pub(crate) fn path_to_cstring(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))
}

pub(crate) fn owned_fd_from_raw(raw: i32) -> io::Result<OwnedFd> {
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: Syscall just returned a fresh owned descriptor >= 0; OwnedFd::from_raw_fd is required to attach RAII closing.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

#[must_use]
pub fn is_disconnect_error(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(EPIPE | ECONNRESET | ECONNABORTED | ESHUTDOWN | ENOTCONN)
    )
}

#[must_use]
pub fn is_device_gone_error(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(ENODEV | EIO))
}

#[must_use]
pub fn is_fd_exhausted_error(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(EMFILE | ENFILE))
}

#[must_use]
pub fn is_open_fd(fd: RawFd) -> bool {
    if fd < 0 {
        return false;
    }
    // SAFETY: F_GETFD takes no extra arguments and never closes or mutates fd; libc fcntl is unavoidable to probe descriptor validity.
    unsafe { fcntl(fd, F_GETFD) >= 0 }
}

/// # Safety
/// `fd` must be a valid open descriptor for which `request` takes no pointer argument.
pub unsafe fn ioctl_none(fd: RawFd, request: u64) -> io::Result<()> {
    loop {
        // SAFETY: Caller guarantees `fd` and `request` are valid for a zero-argument Linux ioctl; raw libc ioctl is unavoidable.
        let rc = unsafe { ioctl(fd, request) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(());
    }
}

/// # Safety
/// `fd` must be a valid open descriptor for which `request` expects a single `core::ffi::c_ulong` argument.
pub unsafe fn ioctl_int(fd: RawFd, request: u64, value: c_ulong) -> io::Result<()> {
    loop {
        // SAFETY: Caller guarantees `fd` and `request` expect a single `c_ulong` argument; raw libc ioctl is unavoidable.
        let rc = unsafe { ioctl(fd, request, value) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(());
    }
}

/// # Safety
/// `fd` must be a valid open descriptor and `ptr` must point to valid memory of the exact Linux UAPI type expected by `request`.
pub unsafe fn ioctl_ptr_len(fd: RawFd, request: u64, ptr: *mut u8) -> io::Result<usize> {
    loop {
        // SAFETY: Caller guarantees `fd`, `request`, and `ptr` satisfy the Linux UAPI ioctl contract; raw libc ioctl is unavoidable.
        let rc = unsafe { ioctl(fd, request, ptr) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return usize::try_from(rc)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative ioctl result"));
    }
}

/// # Safety
/// `fd` must be a valid open descriptor and `ptr` must point to valid memory of the exact Linux UAPI type expected by `request`.
pub unsafe fn ioctl_ptr(fd: RawFd, request: u64, ptr: *mut u8) -> io::Result<()> {
    // SAFETY: Caller upholds the Linux UAPI ioctl contract required by ioctl_ptr_len.
    unsafe { ioctl_ptr_len(fd, request, ptr) }.map(|_| ())
}

pub fn open_fd(path: &Path, flags: i32, mode: u32) -> io::Result<OwnedFd> {
    let cpath = path_to_cstring(path)?;
    // SAFETY: cpath is a valid NUL-terminated string; raw open is required for O_NOFOLLOW/O_NONBLOCK/O_CLOEXEC flags not exposed together by std::fs::OpenOptions.
    let raw = unsafe { open(cpath.as_ptr(), flags, mode) };
    owned_fd_from_raw(raw)
}

pub fn fchmod_fd(fd: RawFd, mode: u32) -> io::Result<()> {
    // SAFETY: fchmod operates on an integer descriptor and returns EBADF on invalid fd; raw syscall is required to chmod an already-open descriptor without path races.
    if unsafe { fchmod(fd, mode) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn read_fd(fd: RawFd, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        // SAFETY: buf points to valid writable memory of length buf.len(); raw read is required for non-blocking RawFd polling without taking ownership.
        let n = unsafe { read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return usize::try_from(n)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative read count"));
    }
}

pub fn write_fd(fd: RawFd, buf: &[u8]) -> io::Result<usize> {
    loop {
        // SAFETY: buf points to valid readable memory of length buf.len(); raw write is required for non-blocking RawFd I/O without taking ownership.
        let n = unsafe { write(fd, buf.as_ptr().cast::<c_void>(), buf.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return usize::try_from(n)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative write count"));
    }
}

pub fn write_all_fd(fd: RawFd, data: &[u8]) -> io::Result<()> {
    let mut offset = 0usize;
    while offset < data.len() {
        let written = write_fd(fd, &data[offset..])?;
        if written == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short write to file descriptor",
            ));
        }
        offset += written;
    }
    Ok(())
}

pub fn write_and_close_fd(fd: OwnedFd, data: &[u8]) -> io::Result<()> {
    let result = write_all_fd(fd.as_raw_fd(), data);
    drop(fd);
    result
}

pub fn fill_random(buf: &mut [u8]) -> io::Result<()> {
    let mut offset = 0usize;
    while offset < buf.len() {
        // SAFETY: Slice subrange is valid writable memory of length buf.len() - offset; std does not provide CSPRNG without external crates.
        let n = unsafe { getrandom(buf[offset..].as_mut_ptr(), buf.len() - offset, 0) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        let count = usize::try_from(n)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative getrandom count"))?;
        if count == 0 {
            return Err(io::Error::other("getrandom returned zero bytes"));
        }
        offset += count;
    }
    Ok(())
}

pub fn set_nonblocking(fd: RawFd, nonblocking: bool) -> io::Result<()> {
    // SAFETY: F_GETFL takes no extra arguments and queries descriptor flags via libc fcntl.
    let flags = unsafe { fcntl(fd, F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    let next = if nonblocking {
        flags | O_NONBLOCK
    } else {
        flags & !O_NONBLOCK
    };
    let next_arg = c_ulong::try_from(next)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative file status flags"))?;
    // SAFETY: F_SETFL takes a single c_ulong flag mask via variadic libc fcntl.
    if unsafe { fcntl(fd, F_SETFL, next_arg) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
