// SPDX-License-Identifier: MIT

use std::ffi::OsString;
use std::io;
use std::path::PathBuf;

use wayland_server::BindError;
use wayland_server::backend::InitError;

#[derive(Debug)]
pub enum SupervisorError {
    CreateSocketDir {
        path: PathBuf,
        source: io::Error,
    },
    BindSocket {
        path: PathBuf,
        source: BindError,
    },
    CreateDisplay {
        source: InitError,
    },
    WatchSignals {
        source: io::Error,
    },
    SpawnCommand {
        program: OsString,
        source: io::Error,
    },
    SpawnSignalForwarder {
        source: io::Error,
    },
    SignalForwarderPanicked,
    WatchCommand {
        source: io::Error,
    },
    RegisterEventSource {
        source: io::Error,
    },
    WaitForEvents {
        source: io::Error,
    },
    AcceptClients {
        source: io::Error,
    },
    DispatchClients {
        source: io::Error,
    },
    FlushClients {
        source: io::Error,
    },
    WaitForCommand {
        source: io::Error,
    },
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CreateSocketDir { path, source } => {
                write!(
                    f,
                    "failed to create socket directory {}: {source}",
                    path.display()
                )
            }
            Self::BindSocket { path, source } => {
                write!(f, "failed to bind socket {}: {source}", path.display())
            }
            Self::CreateDisplay { source } => {
                write!(f, "failed to create the Wayland display: {source}")
            }
            Self::WatchSignals { source } => {
                write!(f, "failed to watch termination signals: {source}")
            }
            Self::SpawnCommand { program, source } => {
                write!(
                    f,
                    "failed to spawn {}: {source}",
                    PathBuf::from(program).display()
                )
            }
            Self::SpawnSignalForwarder { source } => {
                write!(f, "failed to spawn the signal forwarder: {source}")
            }
            Self::SignalForwarderPanicked => f.write_str("the signal forwarder panicked"),
            Self::WatchCommand { source } => {
                write!(f, "failed to watch the command process: {source}")
            }
            Self::RegisterEventSource { source } => {
                write!(f, "failed to register an event source: {source}")
            }
            Self::WaitForEvents { source } => {
                write!(f, "failed to wait for events: {source}")
            }
            Self::AcceptClients { source } => {
                write!(f, "failed to accept a Wayland client: {source}")
            }
            Self::DispatchClients { source } => {
                write!(f, "failed to dispatch Wayland client requests: {source}")
            }
            Self::FlushClients { source } => {
                write!(f, "failed to flush Wayland client events: {source}")
            }
            Self::WaitForCommand { source } => {
                write!(f, "failed to wait for the command process: {source}")
            }
        }
    }
}

impl std::error::Error for SupervisorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CreateSocketDir { source, .. }
            | Self::WatchSignals { source }
            | Self::SpawnCommand { source, .. }
            | Self::SpawnSignalForwarder { source }
            | Self::WatchCommand { source }
            | Self::RegisterEventSource { source }
            | Self::WaitForEvents { source }
            | Self::AcceptClients { source }
            | Self::DispatchClients { source }
            | Self::FlushClients { source }
            | Self::WaitForCommand { source } => Some(source),
            Self::BindSocket { source, .. } => Some(source),
            Self::CreateDisplay { source } => Some(source),
            Self::SignalForwarderPanicked => None,
        }
    }
}
