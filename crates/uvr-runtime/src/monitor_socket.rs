// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;
use uvr_actor::{Flow, Intake, ReactorBackend, ReactorHandle, spawn_reactor};

use crate::monitor_client::MonitorClientHandle;
use crate::monitor_socket_client::{CLIENT_WRITE_TIMEOUT, MonitorClient, SNAPSHOT_INTERVAL};
use crate::reactor_wake::{EventFdWaker, timespec_until};

const MAX_MONITOR_CLIENTS: usize = 16;

enum SocketCommand {}

enum SocketEvent {
    DrainTraces,
    Accept,
    ClientIo {
        client_id: u64,
        readable: bool,
        writable: bool,
        closed: bool,
    },
    Tick,
}

struct MonitorSocketReactor {
    waker: EventFdWaker,
    listener: UnixListener,
    socket_path: PathBuf,
    socket_identity: (u64, u64),
    monitor: MonitorClientHandle,
    next_client_id: u64,
    clients: Vec<MonitorClient>,
    accept_paused: bool,
    accept_resume_at: Option<Instant>,
}

impl MonitorSocketReactor {
    fn nearest_deadline(&self) -> Option<Instant> {
        let mut nearest: Option<Instant> = self.accept_resume_at;
        for client in &self.clients {
            nearest = Some(match nearest {
                Some(cur) => cur.min(client.next_tick()),
                None => client.next_tick(),
            });
            if let Some(stalled_since) = client.write_stalled_since() {
                let stall_deadline = stalled_since + CLIENT_WRITE_TIMEOUT;
                nearest = Some(match nearest {
                    Some(cur) => cur.min(stall_deadline),
                    None => stall_deadline,
                });
            }
        }
        nearest
    }

    fn accept_pending(&mut self) {
        loop {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    if self.clients.len() >= MAX_MONITOR_CLIENTS {
                        eprintln!(
                            "uvr-runtime: rejecting monitor socket client: max clients ({MAX_MONITOR_CLIENTS}) reached"
                        );
                        drop(stream);
                        continue;
                    }
                    if let Err(err) = stream.set_nonblocking(true) {
                        eprintln!(
                            "uvr-runtime: dropping monitor socket client: failed setting nonblocking: {err}"
                        );
                        drop(stream);
                        continue;
                    }
                    let id = self.next_client_id;
                    self.next_client_id = self.next_client_id.wrapping_add(1);
                    let mut client = MonitorClient::new(id, &self.monitor, stream);
                    if let Err(err) = client.queue_metrics_snapshot() {
                        eprintln!(
                            "uvr-runtime: dropping monitor socket client {id}: initial snapshot failed: {err}"
                        );
                        continue;
                    }
                    if client.flush_writes() {
                        self.clients.push(client);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => {
                    if matches!(
                        Errno::from_io_error(&err),
                        Some(Errno::MFILE | Errno::NFILE | Errno::NOBUFS | Errno::NOMEM)
                    ) {
                        eprintln!(
                            "uvr-runtime: monitor socket accept paused due to resource exhaustion: {err}"
                        );
                        self.accept_paused = true;
                        self.accept_resume_at = Some(Instant::now() + SNAPSHOT_INTERVAL);
                    } else {
                        eprintln!("uvr-runtime: monitor socket accept error: {err}");
                    }
                    break;
                }
            }
        }
    }

    fn handle_client_io(&mut self, client_id: u64, readable: bool, writable: bool, closed: bool) {
        let Some(pos) = self.clients.iter().position(|c| c.id() == client_id) else {
            return;
        };
        let keep = if closed {
            false
        } else {
            let client = &mut self.clients[pos];
            let mut alive = true;
            if writable {
                alive = client.flush_writes();
                if alive {
                    alive = client.drain_dx_trace();
                }
            }
            if alive && readable {
                alive = client.read_and_process(&self.waker);
            }
            if alive {
                alive = client.drain_dx_trace();
            }
            alive
        };
        if !keep {
            drop(self.clients.swap_remove(pos));
        }
    }

    fn handle_drain_traces(&mut self) {
        let mut idx = 0;
        while idx < self.clients.len() {
            if self.clients[idx].drain_dx_trace() {
                idx += 1;
            } else {
                drop(self.clients.swap_remove(idx));
            }
        }
    }

    fn handle_tick(&mut self) {
        let now = Instant::now();
        if self.accept_paused && self.accept_resume_at.is_none_or(|at| now >= at) {
            self.accept_paused = false;
            self.accept_resume_at = None;
        }
        let mut idx = 0;
        while idx < self.clients.len() {
            let client = &mut self.clients[idx];
            let stalled = client
                .write_stalled_since()
                .is_some_and(|since| now.saturating_duration_since(since) >= CLIENT_WRITE_TIMEOUT);
            if stalled {
                eprintln!(
                    "uvr-runtime: evicting stalled monitor socket client {}",
                    client.id()
                );
                drop(self.clients.swap_remove(idx));
                continue;
            }
            if !client.has_pending_write() && now >= client.next_tick() {
                client.set_next_tick(now + SNAPSHOT_INTERVAL);
                if let Err(err) = client.queue_metrics_snapshot() {
                    eprintln!(
                        "uvr-runtime: dropping monitor socket client {}: snapshot failed: {err}",
                        client.id()
                    );
                    drop(self.clients.swap_remove(idx));
                    continue;
                }
                if !client.flush_writes() {
                    drop(self.clients.swap_remove(idx));
                    continue;
                }
            }
            idx += 1;
        }
    }
}

impl ReactorBackend for MonitorSocketReactor {
    type Command = SocketCommand;
    type Event = SocketEvent;
    type Error = io::Error;
    type Waker = EventFdWaker;

    fn waker(&self) -> Self::Waker {
        self.waker.clone()
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        match command {}
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        let mut has_buffered = false;
        for client in &self.clients {
            if client.has_buffered_command() {
                has_buffered = true;
                events.push(SocketEvent::ClientIo {
                    client_id: client.id(),
                    readable: true,
                    writable: false,
                    closed: false,
                });
            }
        }
        if has_buffered {
            return Ok(());
        }

        let nearest = self.nearest_deadline();
        let mut poll_fds = Vec::with_capacity(2 + self.clients.len());
        poll_fds.push(PollFd::new(&self.waker, PollFlags::IN));
        let listener_idx = if self.accept_paused {
            None
        } else {
            let idx = poll_fds.len();
            poll_fds.push(PollFd::new(&self.listener, PollFlags::IN));
            Some(idx)
        };
        let clients_start = poll_fds.len();
        for client in &self.clients {
            poll_fds.push(PollFd::new(client.stream(), client.poll_flags()));
        }

        let ts = nearest.map(timespec_until);
        match poll(&mut poll_fds, ts.as_ref()) {
            Ok(_) => {}
            Err(Errno::INTR) => return Ok(()),
            Err(err) => return Err(io::Error::from(err)),
        }

        if poll_fds[0].revents().contains(PollFlags::IN) {
            self.waker.drain()?;
            events.push(SocketEvent::DrainTraces);
        }
        if let Some(idx) = listener_idx
            && poll_fds[idx].revents().contains(PollFlags::IN)
        {
            events.push(SocketEvent::Accept);
        }
        for (client, pfd) in self.clients.iter().zip(poll_fds.iter().skip(clients_start)) {
            let revents = pfd.revents();
            if revents.is_empty() {
                continue;
            }
            events.push(SocketEvent::ClientIo {
                client_id: client.id(),
                readable: revents.intersects(PollFlags::IN | PollFlags::HUP),
                writable: revents.contains(PollFlags::OUT),
                closed: revents.intersects(PollFlags::ERR | PollFlags::NVAL),
            });
        }
        if nearest.is_some_and(|deadline| Instant::now() >= deadline) {
            events.push(SocketEvent::Tick);
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match event {
            SocketEvent::DrainTraces => self.handle_drain_traces(),
            SocketEvent::Accept => self.accept_pending(),
            SocketEvent::ClientIo {
                client_id,
                readable,
                writable,
                closed,
            } => self.handle_client_io(client_id, readable, writable, closed),
            SocketEvent::Tick => self.handle_tick(),
        }
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        eprintln!("uvr-runtime: monitor socket reactor error: {error}");
        Flow::Stop
    }

    fn on_stop(&mut self) {
        self.clients.clear();
        remove_owned_socket(&self.socket_path, self.socket_identity);
    }
}

pub(crate) struct MonitorSocketServer {
    handle: ReactorHandle<SocketCommand>,
}

impl MonitorSocketServer {
    pub(crate) fn spawn(monitor: MonitorClientHandle, socket_path: PathBuf) -> io::Result<Self> {
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        remove_stale_socket(&socket_path)?;
        let listener = UnixListener::bind(&socket_path)?;
        if let Err(err) = listener.set_nonblocking(true) {
            drop(listener);
            remove_unbound_socket(&socket_path);
            return Err(err);
        }
        let socket_identity = match capture_socket_identity(&socket_path) {
            Ok(identity) => identity,
            Err(err) => {
                drop(listener);
                remove_unbound_socket(&socket_path);
                return Err(err);
            }
        };
        let waker = match EventFdWaker::new() {
            Ok(waker) => waker,
            Err(err) => {
                drop(listener);
                remove_owned_socket(&socket_path, socket_identity);
                return Err(err);
            }
        };
        let cleanup_path = socket_path.clone();
        let backend = MonitorSocketReactor {
            waker,
            listener,
            socket_path,
            socket_identity,
            monitor,
            next_client_id: 1,
            clients: Vec::new(),
            accept_paused: false,
            accept_resume_at: None,
        };
        let handle = match spawn_reactor("uvr-monitor-sock", Intake::unbounded(), backend) {
            Ok(handle) => handle,
            Err(err) => {
                remove_owned_socket(&cleanup_path, socket_identity);
                return Err(io::Error::other(err));
            }
        };
        Ok(Self { handle })
    }

    pub(crate) fn shutdown(&self) {
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-runtime: failed stopping monitor socket reactor: {err}");
        }
    }
}

impl Drop for MonitorSocketServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn remove_stale_socket(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "monitor socket path exists and is not a Unix socket",
                ));
            }
            if let Err(err) = fs::remove_file(path)
                && err.kind() != io::ErrorKind::NotFound
            {
                return Err(err);
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn capture_socket_identity(path: &Path) -> io::Result<(u64, u64)> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_socket() {
        return Err(io::Error::other(
            "bound monitor socket path is not a socket",
        ));
    }
    Ok((meta.dev(), meta.ino()))
}

fn remove_unbound_socket(path: &Path) {
    if let Err(err) = fs::remove_file(path)
        && err.kind() != io::ErrorKind::NotFound
    {
        eprintln!(
            "uvr-runtime: failed removing unbound monitor socket {}: {err}",
            path.display()
        );
    }
}

fn socket_matches_identity(path: &Path, expected: (u64, u64)) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    meta.file_type().is_socket() && (meta.dev(), meta.ino()) == expected
}

fn remove_owned_socket(path: &Path, expected_identity: (u64, u64)) {
    if !socket_matches_identity(path, expected_identity) {
        return;
    }
    if let Err(err) = fs::remove_file(path)
        && err.kind() != io::ErrorKind::NotFound
    {
        eprintln!(
            "uvr-runtime: failed removing monitor socket {}: {err}",
            path.display()
        );
    }
}
