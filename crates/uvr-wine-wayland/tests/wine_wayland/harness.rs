// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::io::{self, BufRead, BufReader, Read};
use std::num::TryFromIntError;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::string::FromUtf8Error;
use std::sync::atomic::{AtomicU32, Ordering};

use rustix::io::Errno;
use rustix::process::Pid;
use wayland_client::Connection;

pub const SOCKET_NAME: &str = "uvr-wine-wayland";

static NEXT_DIRECTORY: AtomicU32 = AtomicU32::new(0);

#[derive(Debug)]
pub enum TestError {
    Io(io::Error),
    Connect(wayland_client::ConnectError),
    Dispatch(wayland_client::DispatchError),
    Errno(Errno),
    IntConversion(TryFromIntError),
    Utf8(FromUtf8Error),
    MissingPipe(&'static str),
    SupervisorExitedEarly,
    UnexpectedReadiness(String),
    UnexpectedOutput(String),
    ServerStopped,
    ExpectedStateNotReached,
    MissingGlobal(&'static str),
    MissingConfigure,
    MissingOutputMode,
}

impl fmt::Display for TestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "i/o error: {err}"),
            Self::Connect(err) => write!(f, "wayland connect error: {err}"),
            Self::Dispatch(err) => write!(f, "wayland dispatch error: {err}"),
            Self::Errno(err) => write!(f, "os error: {err}"),
            Self::IntConversion(err) => write!(f, "integer conversion error: {err}"),
            Self::Utf8(err) => write!(f, "utf-8 error: {err}"),
            Self::MissingPipe(pipe) => write!(f, "supervisor {pipe} was not piped"),
            Self::SupervisorExitedEarly => {
                f.write_str("the supervisor exited before the command started")
            }
            Self::UnexpectedReadiness(line) => {
                write!(f, "command did not report readiness: {line:?}")
            }
            Self::UnexpectedOutput(output) => {
                write!(f, "command produced unexpected stdout: {output:?}")
            }
            Self::ServerStopped => f.write_str("the Wayland server stopped sending events"),
            Self::ExpectedStateNotReached => {
                f.write_str("the Wayland server did not reach the expected state")
            }
            Self::MissingGlobal(interface) => {
                write!(f, "the Wayland server does not advertise {interface}")
            }
            Self::MissingConfigure => f.write_str("the xdg_surface was not configured"),
            Self::MissingOutputMode => f.write_str("the output has no mode"),
        }
    }
}

impl std::error::Error for TestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Connect(err) => Some(err),
            Self::Dispatch(err) => Some(err),
            Self::Errno(err) => Some(err),
            Self::IntConversion(err) => Some(err),
            Self::Utf8(err) => Some(err),
            Self::MissingPipe(_)
            | Self::SupervisorExitedEarly
            | Self::UnexpectedReadiness(_)
            | Self::UnexpectedOutput(_)
            | Self::ServerStopped
            | Self::ExpectedStateNotReached
            | Self::MissingGlobal(_)
            | Self::MissingConfigure
            | Self::MissingOutputMode => None,
        }
    }
}

impl From<io::Error> for TestError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<wayland_client::ConnectError> for TestError {
    fn from(err: wayland_client::ConnectError) -> Self {
        Self::Connect(err)
    }
}

impl From<wayland_client::DispatchError> for TestError {
    fn from(err: wayland_client::DispatchError) -> Self {
        Self::Dispatch(err)
    }
}

impl From<Errno> for TestError {
    fn from(err: Errno) -> Self {
        Self::Errno(err)
    }
}

impl From<TryFromIntError> for TestError {
    fn from(err: TryFromIntError) -> Self {
        Self::IntConversion(err)
    }
}

impl From<FromUtf8Error> for TestError {
    fn from(err: FromUtf8Error) -> Self {
        Self::Utf8(err)
    }
}

pub type TestResult<T = ()> = Result<T, TestError>;

pub struct ScratchDir(PathBuf);

impl ScratchDir {
    pub fn new(name: &str) -> TestResult<Self> {
        let unique = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "uvr-wine-wayland-{name}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }

    pub fn socket_dir(&self) -> PathBuf {
        self.0.join("wayland")
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0)
            && err.kind() != io::ErrorKind::NotFound
        {
            eprintln!("failed to remove scratch dir {}: {err}", self.0.display());
        }
    }
}

pub struct SupervisedCommand {
    process: Child,
    command_stdin: Option<ChildStdin>,
    command_stdout: BufReader<ChildStdout>,
}

impl SupervisedCommand {
    pub fn pid(&self) -> Pid {
        Pid::from_child(&self.process)
    }

    pub fn finish(mut self) -> TestResult<ExitStatus> {
        self.command_stdin = None;
        let status = self.process.wait()?;
        let mut trailing = String::new();
        if self.command_stdout.read_to_string(&mut trailing)? > 0 {
            return Err(TestError::UnexpectedOutput(trailing));
        }
        Ok(status)
    }

    pub fn wait_without_closing_stdin(mut self) -> TestResult<ExitStatus> {
        let status = self.process.wait()?;
        let mut trailing = String::new();
        if self.command_stdout.read_to_string(&mut trailing)? > 0 {
            return Err(TestError::UnexpectedOutput(trailing));
        }
        Ok(status)
    }
}

pub fn supervisor_arguments<'a>(socket_dir: &'a Path, script: &'a str) -> [&'a OsStr; 6] {
    [
        "--socket-dir".as_ref(),
        socket_dir.as_os_str(),
        "--".as_ref(),
        "sh".as_ref(),
        "-c".as_ref(),
        script.as_ref(),
    ]
}

pub fn start_supervisor(socket_dir: &Path, script: &str) -> TestResult<SupervisedCommand> {
    let mut process = Command::new(env!("CARGO_BIN_EXE_uvr-wine-wayland"))
        .args(supervisor_arguments(socket_dir, script))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let command_stdin = process
        .stdin
        .take()
        .ok_or(TestError::MissingPipe("stdin"))?;
    let command_stdout = process
        .stdout
        .take()
        .ok_or(TestError::MissingPipe("stdout"))?;
    let mut command_stdout = BufReader::new(command_stdout);
    let mut ready = String::new();
    if command_stdout.read_line(&mut ready)? == 0 {
        return Err(TestError::SupervisorExitedEarly);
    }
    if ready != "ready\n" {
        return Err(TestError::UnexpectedReadiness(ready));
    }
    Ok(SupervisedCommand {
        process,
        command_stdin: Some(command_stdin),
        command_stdout,
    })
}

pub fn connect_to_supervisor(socket_dir: &Path) -> TestResult<Connection> {
    let stream = UnixStream::connect(socket_dir.join(SOCKET_NAME))?;
    Ok(Connection::from_socket(stream)?)
}
