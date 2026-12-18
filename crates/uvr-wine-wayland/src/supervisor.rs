// SPDX-License-Identifier: MIT

use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::thread;

use rustix::io::Errno;
use rustix::process::{Pid, Signal, kill_process};
use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::{Handle, Signals};
use wayland_server::{Display, ListeningSocket};

use crate::cli::Invocation;
use crate::error::SupervisorError;
use crate::serve;
use crate::server::WineWindowServer;

pub const SOCKET_NAME: &str = "uvr-wine-wayland";

const SOCKET_DIR_MODE: u32 = 0o700;

struct SocketFileGuard {
    socket_path: PathBuf,
    armed: bool,
}

impl SocketFileGuard {
    const fn new(socket_path: PathBuf) -> Self {
        Self {
            socket_path,
            armed: false,
        }
    }

    fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    const fn arm(&mut self) {
        self.armed = true;
    }
}

impl Drop for SocketFileGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let lock_path = self.socket_path.with_extension("lock");
        for path in [self.socket_path.as_path(), lock_path.as_path()] {
            if let Err(err) = fs::remove_file(path)
                && err.kind() != io::ErrorKind::NotFound
            {
                eprintln!(
                    "uvr-wine-wayland: removing {} failed: {err}",
                    path.display()
                );
            }
        }
    }
}

pub fn run(invocation: &Invocation) -> Result<ExitStatus, SupervisorError> {
    let mut socket_guard = SocketFileGuard::new(invocation.socket_dir.join(SOCKET_NAME));
    create_socket_dir(&invocation.socket_dir)?;
    let socket = ListeningSocket::bind_absolute(socket_guard.socket_path().to_path_buf()).map_err(
        |source| SupervisorError::BindSocket {
            path: socket_guard.socket_path().to_path_buf(),
            source,
        },
    )?;
    socket_guard.arm();

    let mut display = Display::<WineWindowServer>::new()
        .map_err(|source| SupervisorError::CreateDisplay { source })?;

    let signals = Signals::new([SIGINT, SIGTERM, SIGHUP])
        .map_err(|source| SupervisorError::WatchSignals { source })?;
    let signal_handle = signals.handle();

    let mut command = spawn_command(invocation)?;
    let outcome = supervise(
        signals,
        &signal_handle,
        Pid::from_child(&command),
        &mut display,
        &socket,
        &mut command,
    );
    if outcome.is_err() {
        stop(&mut command);
    }
    outcome
}

pub fn exit_code(status: ExitStatus) -> u8 {
    use std::os::unix::process::ExitStatusExt;

    let code = match status.code() {
        Some(code) => code,
        None => status.signal().map_or(1, |signal| 128 + signal),
    };
    u8::try_from(code).unwrap_or(u8::MAX)
}

fn create_socket_dir(socket_dir: &Path) -> Result<(), SupervisorError> {
    let failed = |source| SupervisorError::CreateSocketDir {
        path: socket_dir.to_path_buf(),
        source,
    };
    fs::create_dir_all(socket_dir).map_err(failed)?;
    fs::set_permissions(socket_dir, fs::Permissions::from_mode(SOCKET_DIR_MODE)).map_err(failed)
}

fn spawn_command(invocation: &Invocation) -> Result<Child, SupervisorError> {
    Command::new(&invocation.command)
        .args(&invocation.arguments)
        .env("XDG_RUNTIME_DIR", &invocation.socket_dir)
        .env("WAYLAND_DISPLAY", SOCKET_NAME)
        .env_remove("DISPLAY")
        .spawn()
        .map_err(|source| SupervisorError::SpawnCommand {
            program: invocation.command.clone(),
            source,
        })
}

fn supervise(
    signals: Signals,
    signal_handle: &Handle,
    command_pid: Pid,
    display: &mut Display<WineWindowServer>,
    socket: &ListeningSocket,
    command: &mut Child,
) -> Result<ExitStatus, SupervisorError> {
    let forwarder = thread::Builder::new()
        .name(String::from("uvr-wine-wayland-signals"))
        .spawn(move || forward_signals(signals, command_pid))
        .map_err(|source| SupervisorError::SpawnSignalForwarder { source })?;
    let mut server = WineWindowServer::new(&display.handle());
    let loop_result = serve::serve_until_exit(display, &mut server, socket, command);
    server.shutdown(&display.handle());
    signal_handle.close();
    let joined = forwarder.join();
    loop_result?;
    joined.map_err(|_| SupervisorError::SignalForwarderPanicked)?;
    command
        .wait()
        .map_err(|source| SupervisorError::WaitForCommand { source })
}

fn forward_signals(mut signals: Signals, command_pid: Pid) {
    for received in signals.forever() {
        let signal = match received {
            SIGINT => Signal::INT,
            SIGTERM => Signal::TERM,
            SIGHUP => Signal::HUP,
            _ => continue,
        };
        if let Err(err) = kill_process(command_pid, signal)
            && err != Errno::SRCH
        {
            eprintln!("uvr-wine-wayland: forwarding signal {received} failed: {err}");
        }
    }
}

fn stop(command: &mut Child) {
    if let Err(err) = command.kill()
        && err.kind() != io::ErrorKind::InvalidInput
    {
        eprintln!("uvr-wine-wayland: stopping the command process failed: {err}");
    }
    if let Err(err) = command.wait() {
        eprintln!("uvr-wine-wayland: reaping the command process failed: {err}");
    }
}
