// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::event::{EventfdFlags, PollFd, PollFlags, Timespec, eventfd, poll};
use rustix::io::{Errno, read, write};
use uvr_actor::ReactorWaker;

pub(crate) fn timespec_until(deadline: Instant) -> Timespec {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let clamped = if i32::try_from(remaining.as_millis()).is_ok() {
        remaining
    } else {
        eprintln!(
            "uvr-runtime: poll timeout {}ms exceeds i32::MAX ms, clamping",
            remaining.as_millis()
        );
        Duration::from_millis(u64::from(i32::MAX.cast_unsigned()))
    };
    let tv_sec = match i64::try_from(clamped.as_secs()) {
        Ok(secs) => secs,
        Err(_) => i64::from(i32::MAX),
    };
    Timespec {
        tv_sec,
        tv_nsec: i64::from(clamped.subsec_nanos()),
    }
}

#[derive(Clone)]
pub(crate) struct EventFdWaker {
    fd: Arc<OwnedFd>,
}

impl AsFd for EventFdWaker {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

impl EventFdWaker {
    pub(crate) fn new() -> Result<Self, io::Error> {
        let fd =
            eventfd(0, EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC).map_err(io::Error::from)?;
        Ok(Self { fd: Arc::new(fd) })
    }

    pub(crate) fn drain(&self) -> Result<(), io::Error> {
        let mut buf = [0u8; 8];
        loop {
            match read(&self.fd, &mut buf) {
                Ok(0) | Err(Errno::AGAIN) => return Ok(()),
                Ok(_) | Err(Errno::INTR) => {}
                Err(err) => return Err(io::Error::from(err)),
            }
        }
    }

    pub(crate) fn signal(&self) -> Result<(), io::Error> {
        let val = 1u64.to_ne_bytes();
        loop {
            match write(&self.fd, &val) {
                Ok(_) | Err(Errno::AGAIN) => return Ok(()),
                Err(Errno::INTR) => {}
                Err(err) => return Err(io::Error::from(err)),
            }
        }
    }

    pub(crate) fn wait_until(&self, deadline: Option<Instant>) -> Result<bool, io::Error> {
        loop {
            let ts = deadline.map(timespec_until);
            let mut fds = [PollFd::new(&self.fd, PollFlags::IN)];
            match poll(&mut fds, ts.as_ref()) {
                Ok(ready) if ready > 0 => {
                    self.drain()?;
                    return Ok(true);
                }
                Ok(_) => return Ok(false),
                Err(Errno::INTR) => {
                    if let Some(target) = deadline
                        && Instant::now() >= target
                    {
                        return Ok(false);
                    }
                }
                Err(err) => return Err(io::Error::from(err)),
            }
        }
    }
}

impl ReactorWaker for EventFdWaker {
    fn wake(&self) {
        if let Err(err) = self.signal() {
            eprintln!("uvr-runtime: eventfd wake failed: {err}");
        }
    }
}
