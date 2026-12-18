// SPDX-License-Identifier: MIT

use std::io;
use std::os::unix::io::AsFd;
use std::process::Child;
use std::sync::Arc;

use rustix::buffer::spare_capacity;
use rustix::event::epoll;
use rustix::io::Errno;
use rustix::process::{Pid, PidfdFlags, pidfd_open};
use wayland_server::{Display, ListeningSocket};

use crate::error::SupervisorError;
use crate::server::WineWindowServer;

const CLIENT_REQUESTS: u64 = 0;
const NEW_CONNECTIONS: u64 = 1;
const COMMAND_EXITED: u64 = 2;

const READY_EVENTS: usize = 3;

pub fn serve_until_exit(
    display: &mut Display<WineWindowServer>,
    server: &mut WineWindowServer,
    socket: &ListeningSocket,
    command: &Child,
) -> Result<(), SupervisorError> {
    let command_pidfd = pidfd_open(Pid::from_child(command), PidfdFlags::empty())
        .map_err(|err| SupervisorError::WatchCommand { source: err.into() })?;
    let events = epoll::create(epoll::CreateFlags::CLOEXEC)
        .map_err(|err| SupervisorError::RegisterEventSource { source: err.into() })?;
    for (source, token) in [
        (socket.as_fd(), NEW_CONNECTIONS),
        (display.as_fd(), CLIENT_REQUESTS),
        (command_pidfd.as_fd(), COMMAND_EXITED),
    ] {
        epoll::add(
            &events,
            source,
            epoll::EventData::new_u64(token),
            epoll::EventFlags::IN,
        )
        .map_err(|err| SupervisorError::RegisterEventSource { source: err.into() })?;
    }

    let mut ready = Vec::with_capacity(READY_EVENTS);
    loop {
        ready.clear();
        let count = wait_for_events(&events, &mut ready)?;
        for event in &ready[..count] {
            match event.data.u64() {
                CLIENT_REQUESTS => dispatch_client_requests(display, server)?,
                NEW_CONNECTIONS => accept_clients(display, socket)?,
                COMMAND_EXITED => return Ok(()),
                _ => {}
            }
        }
        flush_clients(display)?;
    }
}

fn wait_for_events(
    events: &std::os::fd::OwnedFd,
    ready: &mut Vec<epoll::Event>,
) -> Result<usize, SupervisorError> {
    loop {
        match epoll::wait(events, spare_capacity(ready), None) {
            Ok(count) => return Ok(count),
            Err(Errno::INTR) => {
                ready.clear();
            }
            Err(err) => {
                return Err(SupervisorError::WaitForEvents {
                    source: io::Error::from(err),
                });
            }
        }
    }
}

fn dispatch_client_requests(
    display: &mut Display<WineWindowServer>,
    server: &mut WineWindowServer,
) -> Result<(), SupervisorError> {
    loop {
        match display.dispatch_clients(server) {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(source) => return Err(SupervisorError::DispatchClients { source }),
        }
    }
}

fn flush_clients(display: &mut Display<WineWindowServer>) -> Result<(), SupervisorError> {
    loop {
        match display.flush_clients() {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(()),
            Err(source) => return Err(SupervisorError::FlushClients { source }),
        }
    }
}

fn accept_clients(
    display: &mut Display<WineWindowServer>,
    socket: &ListeningSocket,
) -> Result<(), SupervisorError> {
    let mut handle = display.handle();
    loop {
        match socket.accept() {
            Ok(Some(stream)) => {
                let client = handle
                    .insert_client(stream, Arc::new(()))
                    .map_err(|source| SupervisorError::AcceptClients { source })?;
                if let Err(err) = display.backend().handle().flush(Some(client.id()))
                    && err.kind() != io::ErrorKind::WouldBlock
                {
                    eprintln!("uvr-wine-wayland: initial flush for new client failed: {err}");
                }
            }
            Ok(None) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(()),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
                ) => {}
            Err(source) => return Err(SupervisorError::AcceptClients { source }),
        }
    }
}
