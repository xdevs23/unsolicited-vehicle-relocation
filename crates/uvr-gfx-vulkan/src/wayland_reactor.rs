// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::io;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::io::Errno;
use uvr_actor::{Flow, ReactorBackend, ReactorWaker};
use wayland_client::backend::WaylandError;
use wayland_client::{DispatchError, EventQueue, QueueHandle};

use crate::wayland_events::WaylandState;

const HUD_REFRESH_INTERVAL: Duration = Duration::from_millis(250);

pub(crate) struct WaylandWaker {
    wakeup_fd: Arc<OwnedFd>,
}

impl ReactorWaker for WaylandWaker {
    fn wake(&self) {
        if let Err(err) = rustix::io::write(&self.wakeup_fd, &1u64.to_ne_bytes())
            && err != Errno::AGAIN
        {
            eprintln!("uvr-gfx-vulkan: wayland wakeup signal failed: {err}");
        }
    }
}

#[derive(Debug)]
pub(crate) enum WaylandLoopError {
    Flush(WaylandError),
    Read(WaylandError),
    Poll(Errno),
    Dispatch(DispatchError),
}

impl fmt::Display for WaylandLoopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flush(err) => write!(f, "wayland event loop flush failed: {err}"),
            Self::Read(err) => write!(f, "wayland event loop read failed: {err}"),
            Self::Poll(err) => write!(f, "wayland event loop poll failed: {err}"),
            Self::Dispatch(err) => write!(f, "wayland event loop dispatch failed: {err}"),
        }
    }
}

impl Error for WaylandLoopError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Flush(err) | Self::Read(err) => Some(err),
            Self::Poll(err) => Some(err),
            Self::Dispatch(err) => Some(err),
        }
    }
}

fn step_hud_overlay(
    state: &mut WaylandState,
    qh: &QueueHandle<WaylandState>,
    next_refresh: &mut Instant,
) {
    let toggled = state.take_hud_toggle();
    let Some(provider) = state.hud_provider.as_ref().map(Arc::clone) else {
        return;
    };
    if toggled {
        let next_visible = !provider.is_visible();
        provider.set_visible(next_visible);
        if let Some(hud) = state.hud.as_mut() {
            if next_visible {
                if let Some(snapshot) = provider.poll_snapshot() {
                    hud.update(&snapshot, qh);
                }
                *next_refresh = Instant::now() + HUD_REFRESH_INTERVAL;
            } else {
                hud.hide();
            }
        }
        return;
    }
    let Some(hud) = state.hud.as_mut() else {
        return;
    };
    if !provider.is_visible() {
        hud.hide();
        return;
    }
    let now = Instant::now();
    if now >= *next_refresh {
        if let Some(snapshot) = provider.poll_snapshot() {
            hud.update(&snapshot, qh);
        }
        *next_refresh = now + HUD_REFRESH_INTERVAL;
    }
}

fn is_transient_wayland_error(err: &WaylandError) -> bool {
    matches!(
        err,
        WaylandError::Io(io_err)
            if io_err.kind() == io::ErrorKind::WouldBlock
                || io_err.kind() == io::ErrorKind::Interrupted
    )
}

fn poll_timeout_until(next_refresh: Instant) -> Timespec {
    let remaining = next_refresh
        .saturating_duration_since(Instant::now())
        .min(HUD_REFRESH_INTERVAL);
    Timespec {
        tv_sec: i64::try_from(remaining.as_secs()).unwrap_or(0),
        tv_nsec: i64::from(remaining.subsec_nanos()),
    }
}

fn drain_wakeup_fd(wakeup_fd: &OwnedFd) {
    let mut buf = [0u8; 8];
    if let Err(err) = rustix::io::read(wakeup_fd, &mut buf)
        && err != Errno::AGAIN
        && err != Errno::INTR
    {
        eprintln!("uvr-gfx-vulkan: wayland wakeup fd read failed: {err}");
    }
}

pub(crate) struct WaylandReactor {
    queue: EventQueue<WaylandState>,
    qh: QueueHandle<WaylandState>,
    state: WaylandState,
    wakeup_fd: Arc<OwnedFd>,
    next_hud_refresh: Instant,
}

impl WaylandReactor {
    #[must_use]
    pub(crate) fn new(
        queue: EventQueue<WaylandState>,
        state: WaylandState,
        wakeup_fd: Arc<OwnedFd>,
    ) -> Self {
        let qh = queue.handle();
        Self {
            queue,
            qh,
            state,
            wakeup_fd,
            next_hud_refresh: Instant::now(),
        }
    }
}

impl ReactorBackend for WaylandReactor {
    type Command = ();
    type Event = ();
    type Error = WaylandLoopError;
    type Waker = WaylandWaker;

    fn waker(&self) -> Self::Waker {
        WaylandWaker {
            wakeup_fd: Arc::clone(&self.wakeup_fd),
        }
    }

    fn handle_command(&mut self, (): Self::Command) -> Flow {
        Flow::Continue
    }

    fn wait_events(&mut self, _events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        step_hud_overlay(&mut self.state, &self.qh, &mut self.next_hud_refresh);
        let flush_blocked = match self.queue.flush() {
            Ok(()) => false,
            Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => true,
            Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::Interrupted => false,
            Err(err) => return Err(WaylandLoopError::Flush(err)),
        };
        if let Some(read_guard) = self.queue.prepare_read() {
            let wl_fd = read_guard.connection_fd();
            let wl_flags = if flush_blocked {
                PollFlags::IN | PollFlags::OUT
            } else {
                PollFlags::IN
            };
            let mut fds = [
                PollFd::new(&wl_fd, wl_flags),
                PollFd::new(&self.wakeup_fd, PollFlags::IN),
            ];
            let hud_visible = self.state.hud.is_some()
                && self
                    .state
                    .hud_provider
                    .as_ref()
                    .is_some_and(|provider| provider.is_visible());
            let timeout_spec = hud_visible.then(|| poll_timeout_until(self.next_hud_refresh));
            match poll(&mut fds, timeout_spec.as_ref()) {
                Ok(ready) if ready > 0 => {
                    if fds[1].revents().contains(PollFlags::IN) {
                        drain_wakeup_fd(&self.wakeup_fd);
                    }
                    let wl_revents = fds[0].revents();
                    if wl_revents.intersects(PollFlags::IN | PollFlags::ERR | PollFlags::HUP) {
                        match read_guard.read() {
                            Ok(_) => {}
                            Err(err) if is_transient_wayland_error(&err) => {}
                            Err(err) => return Err(WaylandLoopError::Read(err)),
                        }
                    } else {
                        drop(read_guard);
                    }
                }
                Ok(_) | Err(Errno::INTR) => drop(read_guard),
                Err(err) => {
                    drop(read_guard);
                    return Err(WaylandLoopError::Poll(err));
                }
            }
        }
        if let Err(err) = self.queue.dispatch_pending(&mut self.state) {
            return Err(WaylandLoopError::Dispatch(err));
        }
        Ok(())
    }

    fn handle_event(&mut self, (): Self::Event) -> Flow {
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        eprintln!("uvr-gfx-vulkan: {error}");
        Flow::Stop
    }

    fn on_stop(&mut self) {
        self.state.cleanup();
        if let Err(err) = self.queue.flush() {
            eprintln!("uvr-gfx-vulkan: wayland event loop shutdown flush failed: {err}");
        }
    }
}
