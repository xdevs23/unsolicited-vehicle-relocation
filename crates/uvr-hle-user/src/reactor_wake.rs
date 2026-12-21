// SPDX-License-Identifier: MIT

use std::io;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::time::Instant;

use rustix::event::{EventfdFlags, PollFd, PollFlags, Timespec, eventfd, poll};
use rustix::io::{Errno, read, write};
use uvr_actor::ReactorWaker;

#[derive(Clone)]
pub(crate) struct EventFdWaker {
    fd: Arc<OwnedFd>,
}

impl EventFdWaker {
    pub(crate) fn new() -> Result<Self, io::Error> {
        let fd =
            eventfd(0, EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC).map_err(io::Error::from)?;
        Ok(Self::from_fd(fd))
    }

    pub(crate) fn from_fd(fd: OwnedFd) -> Self {
        Self { fd: Arc::new(fd) }
    }

    fn drain(&self) -> Result<(), io::Error> {
        let mut buf = [0u8; 8];
        loop {
            match read(&self.fd, &mut buf) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "eventfd returned EOF",
                    ));
                }
                Err(Errno::AGAIN) => return Ok(()),
                Ok(_) | Err(Errno::INTR) => {}
                Err(err) => return Err(io::Error::from(err)),
            }
        }
    }

    fn signal(&self) -> Result<(), io::Error> {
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
            let ts = deadline.map(|target| {
                let remaining = target.saturating_duration_since(Instant::now());
                Timespec {
                    tv_sec: i64::try_from(remaining.as_secs()).unwrap_or(i64::MAX),
                    tv_nsec: i64::from(remaining.subsec_nanos()),
                }
            });
            let mut fds = [PollFd::new(&self.fd, PollFlags::IN)];
            match poll(&mut fds, ts.as_ref()) {
                Ok(ready) if ready > 0 => {
                    let revents = fds[0].revents();
                    if revents.intersects(PollFlags::ERR | PollFlags::NVAL | PollFlags::HUP) {
                        return Err(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "eventfd poll returned error or hangup",
                        ));
                    }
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
            eprintln!("uvr-hle-user: xasync eventfd wake failed: {err}");
        }
    }
}
