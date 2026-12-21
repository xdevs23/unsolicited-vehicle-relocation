// SPDX-License-Identifier: MIT

use std::io;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::event::{EventfdFlags, PollFd, PollFlags, Timespec, eventfd, poll};
use rustix::io::{Errno, read, write};
use uvr_actor::ReactorWaker;

pub(crate) fn drain_with<F>(mut read_op: F) -> Result<(), io::Error>
where
    F: FnMut(&mut [u8; 8]) -> Result<usize, Errno>,
{
    let mut buf = [0u8; 8];
    loop {
        match read_op(&mut buf) {
            Ok(0) | Err(Errno::AGAIN) => return Ok(()),
            Ok(_) | Err(Errno::INTR) => {}
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

pub(crate) fn signal_with<F>(mut write_op: F) -> Result<(), io::Error>
where
    F: FnMut(&[u8; 8]) -> Result<usize, Errno>,
{
    let val = 1u64.to_ne_bytes();
    loop {
        match write_op(&val) {
            Ok(_) | Err(Errno::AGAIN) => return Ok(()),
            Err(Errno::INTR) => {}
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

pub(crate) fn wait_until_with<P, D>(
    deadline: Option<Instant>,
    mut poll_op: P,
    mut drain_op: D,
) -> Result<bool, io::Error>
where
    P: FnMut(Option<&Timespec>) -> Result<usize, Errno>,
    D: FnMut() -> Result<(), io::Error>,
{
    loop {
        let ts = deadline.map(|target| {
            let remaining = target.saturating_duration_since(Instant::now());
            Timespec {
                tv_sec: i64::try_from(remaining.as_secs()).unwrap_or(i64::MAX),
                tv_nsec: i64::from(remaining.subsec_nanos()),
            }
        });
        match poll_op(ts.as_ref()) {
            Ok(ready) if ready > 0 => {
                drain_op()?;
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

#[derive(Clone)]
pub(crate) struct EventFdWaker {
    fd: Arc<OwnedFd>,
}

impl EventFdWaker {
    pub(crate) fn new() -> Result<Self, io::Error> {
        let fd =
            eventfd(0, EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC).map_err(io::Error::from)?;
        Ok(Self { fd: Arc::new(fd) })
    }

    pub(crate) fn drain(&self) -> Result<(), io::Error> {
        drain_with(|buf| read(&self.fd, buf))
    }

    pub(crate) fn signal(&self) -> Result<(), io::Error> {
        signal_with(|val| write(&self.fd, val))
    }

    pub(crate) fn wait_until(&self, deadline: Option<Instant>) -> Result<bool, io::Error> {
        wait_until_with(
            deadline,
            |ts| {
                let mut fds = [PollFd::new(&self.fd, PollFlags::IN)];
                poll(&mut fds, ts)
            },
            || self.drain(),
        )
    }

    pub(crate) fn poll_wait(&self, timeout: Option<Duration>) -> Result<bool, io::Error> {
        let deadline = timeout.and_then(|dur| Instant::now().checked_add(dur));
        self.wait_until(deadline)
    }
}

impl ReactorWaker for EventFdWaker {
    fn wake(&self) {
        if let Err(err) = self.signal() {
            eprintln!("uvr-hle-audio: eventfd wake failed: {err}");
        }
    }
}
