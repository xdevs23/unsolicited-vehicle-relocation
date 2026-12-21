// SPDX-License-Identifier: MIT
use std::io;
use std::mem::size_of;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::ptr;

use super::{
    AF_VSOCK, EINPROGRESS, EINTR, MSG_NOSIGNAL, POLLIN, POLLOUT, SO_ERROR, SOCK_CLOEXEC,
    SOCK_NONBLOCK, SOCK_STREAM, SOL_SOCKET, SignalWatcher, VMADDR_CID_ANY, VMADDR_PORT_ANY,
    owned_fd_from_raw,
};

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

// SAFETY: Standard Linux x86_64 libc socket and poll wrappers linked by std; no safe std equivalents exist for AF_VSOCK and raw poll.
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
