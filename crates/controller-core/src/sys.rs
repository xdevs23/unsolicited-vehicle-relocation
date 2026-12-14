// SPDX-License-Identifier: MIT
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("controller bridge requires x86_64 Linux");

use std::ffi::{CString, OsString, c_ulong, c_void};
use std::io;
use std::mem::size_of;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::Path;
use std::ptr;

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

pub const EINTR: i32 = 4;
pub const EIO: i32 = 5;
pub const EIO_U16: u16 = 5;
pub const EAGAIN: i32 = 11;
pub const ENODEV: i32 = 19;
pub const ENOTDIR: i32 = 20;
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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SockAddrVm {
    pub svm_family: u16,
    pub svm_reserved1: u16,
    pub svm_port: u32,
    pub svm_cid: u32,
    pub svm_flags: u8,
    pub svm_zero: [u8; 3],
}

const _: () = assert!(size_of::<SockAddrVm>() == 16);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PollFd {
    pub fd: RawFd,
    pub events: i16,
    pub revents: i16,
}

const _: () = assert!(size_of::<PollFd>() == 8);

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

// SAFETY: Standard Linux x86_64 libc syscall wrappers linked by std; no safe std equivalents exist for vsock, signalfd, inotify, poll, getrandom, and ioctl.
unsafe extern "C" {
    fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
    fn bind(fd: i32, addr: *const u8, addrlen: u32) -> i32;
    fn listen(fd: i32, backlog: i32) -> i32;
    fn accept4(fd: i32, addr: *mut u8, addrlen: *mut u32, flags: i32) -> i32;
    fn connect(fd: i32, addr: *const u8, addrlen: u32) -> i32;
    fn getsockname(fd: i32, addr: *mut u8, addrlen: *mut u32) -> i32;
    fn getsockopt(fd: i32, level: i32, optname: i32, optval: *mut u8, optlen: *mut u32) -> i32;
    fn recv(fd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    fn send(fd: i32, buf: *const u8, len: usize, flags: i32) -> isize;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn ioctl(fd: i32, request: c_ulong, ...) -> i32;
    fn open(path: *const i8, oflag: i32, ...) -> i32;
    fn fchmod(fd: i32, mode: u32) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
    fn inotify_init1(flags: i32) -> i32;
    fn inotify_add_watch(fd: i32, pathname: *const i8, mask: u32) -> i32;
    fn sigemptyset(set: *mut SigSet) -> i32;
    fn sigaddset(set: *mut SigSet, signum: i32) -> i32;
    fn sigprocmask(how: i32, set: *const SigSet, oldset: *mut SigSet) -> i32;
    fn signalfd(fd: i32, mask: *const SigSet, flags: i32) -> i32;
    fn getrandom(buf: *mut u8, buflen: usize, flags: u32) -> isize;
}

fn path_to_cstring(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))
}

fn owned_fd_from_raw(raw: i32) -> io::Result<OwnedFd> {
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

pub fn poll_fds(fds: &mut [PollFd], timeout_ms: i32) -> io::Result<usize> {
    loop {
        let Ok(nfds) = u64::try_from(fds.len()) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "poll fd list too large",
            ));
        };
        // SAFETY: fds points to nfds initialized repr(C) PollFd structs matching libc struct pollfd; std has no poll wrapper.
        let rc = unsafe { poll(fds.as_mut_ptr(), nfds, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return usize::try_from(rc)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative poll count"));
    }
}

pub fn vsock_listen() -> io::Result<(OwnedFd, u32)> {
    // SAFETY: Standard AF_VSOCK socket creation; std does not support AF_VSOCK.
    let fd = owned_fd_from_raw(unsafe {
        socket(AF_VSOCK, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)
    })?;
    let addr = SockAddrVm {
        svm_family: u16::try_from(AF_VSOCK)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid AF_VSOCK"))?,
        svm_reserved1: 0,
        svm_port: VMADDR_PORT_ANY,
        svm_cid: VMADDR_CID_ANY,
        svm_flags: 0,
        svm_zero: [0u8; 3],
    };
    let addr_len = u32::try_from(size_of::<SockAddrVm>())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid sockaddr_vm size"))?;
    // SAFETY: addr is an initialized repr(C) SockAddrVm with matching addr_len.
    if unsafe { bind(fd.as_raw_fd(), (&raw const addr).cast::<u8>(), addr_len) } < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd is a bound AF_VSOCK stream socket.
    if unsafe { listen(fd.as_raw_fd(), 4) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut bound = SockAddrVm {
        svm_family: 0,
        svm_reserved1: 0,
        svm_port: 0,
        svm_cid: 0,
        svm_flags: 0,
        svm_zero: [0u8; 3],
    };
    let mut out_len = addr_len;
    // SAFETY: bound is valid writable memory of size out_len matching sockaddr_vm.
    if unsafe {
        getsockname(
            fd.as_raw_fd(),
            (&raw mut bound).cast::<u8>(),
            &raw mut out_len,
        )
    } < 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok((fd, bound.svm_port))
}

pub fn vsock_connect(
    cid: u32,
    port: u32,
    stop_signal: Option<&SignalWatcher>,
) -> io::Result<Option<OwnedFd>> {
    // SAFETY: Standard AF_VSOCK socket creation; std does not support AF_VSOCK.
    let fd = owned_fd_from_raw(unsafe {
        socket(AF_VSOCK, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)
    })?;
    let addr = SockAddrVm {
        svm_family: u16::try_from(AF_VSOCK)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid AF_VSOCK"))?,
        svm_reserved1: 0,
        svm_port: port,
        svm_cid: cid,
        svm_flags: 0,
        svm_zero: [0u8; 3],
    };
    let addr_len = u32::try_from(size_of::<SockAddrVm>())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid sockaddr_vm size"))?;
    // SAFETY: addr is an initialized repr(C) SockAddrVm with matching addr_len.
    let rc = unsafe { connect(fd.as_raw_fd(), (&raw const addr).cast::<u8>(), addr_len) };
    if rc == 0 {
        return Ok(Some(fd));
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() != Some(EINPROGRESS) {
        return Err(err);
    }

    let mut fds = Vec::with_capacity(2);
    fds.push(PollFd {
        fd: fd.as_raw_fd(),
        events: POLLOUT,
        revents: 0,
    });
    if let Some(sig) = stop_signal {
        fds.push(PollFd {
            fd: sig.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        });
    }
    loop {
        let ready = poll_fds(&mut fds, -1)?;
        if ready == 0 {
            continue;
        }
        if let Some(sig) = stop_signal
            && fds[1].revents != 0
        {
            sig.drain();
            return Ok(None);
        }
        if fds[0].revents != 0 {
            let mut so_err: i32 = 0;
            let mut opt_len = u32::try_from(size_of::<i32>())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid i32 size"))?;
            // SAFETY: so_err is valid writable i32 storage with matching opt_len for SO_ERROR.
            if unsafe {
                getsockopt(
                    fd.as_raw_fd(),
                    SOL_SOCKET,
                    SO_ERROR,
                    (&raw mut so_err).cast::<u8>(),
                    &raw mut opt_len,
                )
            } < 0
            {
                return Err(io::Error::last_os_error());
            }
            if so_err != 0 {
                return Err(io::Error::from_raw_os_error(so_err));
            }
            return Ok(Some(fd));
        }
    }
}

pub fn accept_nonblocking(server_fd: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: Null peer address pointers are permitted by accept4; raw syscall is required for atomic SOCK_NONBLOCK | SOCK_CLOEXEC on AF_VSOCK/AF_UNIX.
    let raw = unsafe {
        accept4(
            server_fd,
            ptr::null_mut(),
            ptr::null_mut(),
            SOCK_NONBLOCK | SOCK_CLOEXEC,
        )
    };
    owned_fd_from_raw(raw)
}

pub fn recv_nonblocking(fd: RawFd, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        // SAFETY: buf points to valid writable memory of length buf.len(); raw recv is required for non-blocking RawFd sockets.
        let n = unsafe { recv(fd, buf.as_mut_ptr(), buf.len(), 0) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return usize::try_from(n)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative recv count"));
    }
}

pub fn send_nonblocking(fd: RawFd, buf: &[u8]) -> io::Result<usize> {
    loop {
        // SAFETY: buf points to valid readable memory of length buf.len(); raw send is required for MSG_NOSIGNAL on RawFd sockets.
        let n = unsafe { send(fd, buf.as_ptr(), buf.len(), MSG_NOSIGNAL) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return usize::try_from(n)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative send count"));
    }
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
