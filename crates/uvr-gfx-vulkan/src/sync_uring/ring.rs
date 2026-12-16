// SPDX-License-Identifier: MIT

use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};

use io_uring::IoUring;
use rustix::event::{EventfdFlags, PollFlags, eventfd};
use rustix::io::{Errno, read, write};
use uvr_gfx_core::GfxOperation;

use crate::error::VulkanError;

#[must_use]
pub(super) fn poll_in_mask() -> u32 {
    u32::from(PollFlags::IN.bits())
}

#[must_use]
pub(super) fn is_ring_limit_error(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(code) if code == Errno::INVAL.raw_os_error() || code == Errno::NOMEM.raw_os_error()
    )
}

#[must_use]
pub(super) fn initial_sq_entries(active_queues: usize) -> u32 {
    let demand = active_queues.max(1).saturating_add(1);
    u32::try_from(demand)
        .ok()
        .and_then(u32::checked_next_power_of_two)
        .unwrap_or(1u32 << 31)
}

pub(super) fn create_ring_probing(requested_sq_entries: u32) -> io::Result<(IoUring, u32)> {
    let mut entries = requested_sq_entries
        .max(1)
        .checked_next_power_of_two()
        .unwrap_or(1u32 << 31);
    loop {
        match IoUring::new(entries) {
            Ok(mut ring) => {
                let actual_sq = u32::try_from(ring.submission().capacity()).unwrap_or(entries);
                return Ok((ring, actual_sq));
            }
            Err(err) if entries > 1 && is_ring_limit_error(&err) => {
                entries /= 2;
            }
            Err(err) => return Err(err),
        }
    }
}

pub(super) fn submit_ring(ring: &mut IoUring) -> io::Result<()> {
    loop {
        match ring.submit() {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

pub(super) fn submit_and_wait_one(ring: &mut IoUring) -> io::Result<()> {
    loop {
        match ring.submit_and_wait(1) {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

pub(super) fn collect_cqes(ring: &mut IoUring, cqe_buf: &mut Vec<(u64, i32)>) {
    cqe_buf.clear();
    for cqe in ring.completion() {
        cqe_buf.push((cqe.user_data(), cqe.result()));
    }
}

pub struct EventFd {
    fd: OwnedFd,
}

impl EventFd {
    pub fn new() -> Result<Self, VulkanError> {
        let fd = eventfd(0, EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC).map_err(|err| {
            VulkanError::Io {
                operation: GfxOperation::InitCompletionDriver,
                source: io::Error::from(err),
            }
        })?;
        Ok(Self { fd })
    }

    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    pub fn signal(&self) -> Result<(), VulkanError> {
        let value = 1u64.to_ne_bytes();
        loop {
            match write(&self.fd, &value) {
                Ok(_) | Err(Errno::AGAIN) => return Ok(()),
                Err(Errno::INTR) => {}
                Err(err) => {
                    return Err(VulkanError::Io {
                        operation: GfxOperation::WakeCompletionDriver,
                        source: io::Error::from(err),
                    });
                }
            }
        }
    }

    pub fn drain(&self) -> Result<(), io::Error> {
        let mut buf = [0u8; 8];
        loop {
            match read(&self.fd, &mut buf) {
                Ok(0) | Err(Errno::AGAIN) => return Ok(()),
                Ok(_) | Err(Errno::INTR) => {}
                Err(err) => return Err(io::Error::from(err)),
            }
        }
    }
}
