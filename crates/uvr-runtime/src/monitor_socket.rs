// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::monitor::{DxTraceGuard, LiveMonitor, join_if_other_thread};
use crate::monitor_metrics::{MissingApiEntryJson, RateBaseline};

const SNAPSHOT_INTERVAL: Duration = Duration::from_secs(1);
const CLIENT_POLL_TIMEOUT: Duration = Duration::from_millis(20);
const CLIENT_WRITE_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_COMMAND_LINE_BYTES: usize = 1024;
const MAX_MONITOR_CLIENTS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClientCommand {
    TraceDx,
    TraceOff,
    Missing,
    Snapshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnknownClientCommand;

impl FromStr for ClientCommand {
    type Err = UnknownClientCommand;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "trace dx" => Ok(Self::TraceDx),
            "trace off" => Ok(Self::TraceOff),
            "missing" => Ok(Self::Missing),
            "snapshot" => Ok(Self::Snapshot),
            _ => Err(UnknownClientCommand),
        }
    }
}

#[derive(Serialize)]
struct MissingApisMessage<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    entries: &'a [MissingApiEntryJson],
}

#[derive(Default)]
struct CommandLineBuffer {
    bytes: Vec<u8>,
    discarding_overlong: bool,
}

pub(crate) struct MonitorSocketServer {
    socket_path: PathBuf,
    socket_identity: (u64, u64),
    shutdown_flag: Arc<AtomicBool>,
    stopped: AtomicBool,
    acceptor: Option<JoinHandle<()>>,
    clients: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl MonitorSocketServer {
    pub(crate) fn spawn(
        monitor: Weak<LiveMonitor>,
        shutdown_flag: Arc<AtomicBool>,
        socket_path: PathBuf,
    ) -> io::Result<Self> {
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        remove_stale_socket(&socket_path)?;
        let listener = UnixListener::bind(&socket_path)?;
        let socket_identity = match capture_socket_identity(&socket_path) {
            Ok(identity) => identity,
            Err(err) => {
                drop(listener);
                remove_unbound_socket(&socket_path);
                return Err(err);
            }
        };
        let clients = Arc::new(Mutex::new(Vec::new()));
        let accept_clients = Arc::clone(&clients);
        let accept_shutdown = Arc::clone(&shutdown_flag);
        let acceptor = match thread::Builder::new()
            .name(String::from("uvr-monitor-sock"))
            .spawn(move || {
                run_accept_loop(&listener, &monitor, &accept_shutdown, &accept_clients);
            }) {
            Ok(handle) => handle,
            Err(err) => {
                remove_owned_socket(&socket_path, socket_identity);
                return Err(err);
            }
        };
        Ok(Self {
            socket_path,
            socket_identity,
            shutdown_flag,
            stopped: AtomicBool::new(false),
            acceptor: Some(acceptor),
            clients,
        })
    }

    pub(crate) fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        self.shutdown_flag.store(true, Ordering::Release);
        if socket_matches_identity(&self.socket_path, self.socket_identity)
            && let Ok(stream) = UnixStream::connect(&self.socket_path)
        {
            drop(stream);
        }
        if let Some(handle) = self.acceptor.take() {
            join_if_other_thread(handle, "monitor socket acceptor");
        }
        let client_handles = self
            .clients
            .lock()
            .map_or_else(|_| Vec::new(), |mut guard| std::mem::take(&mut *guard));
        for handle in client_handles {
            join_if_other_thread(handle, "monitor socket client");
        }
        remove_owned_socket(&self.socket_path, self.socket_identity);
    }
}

impl Drop for MonitorSocketServer {
    fn drop(&mut self) {
        self.stop_inner();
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

fn run_accept_loop(
    listener: &UnixListener,
    weak_monitor: &Weak<LiveMonitor>,
    shutdown_flag: &Arc<AtomicBool>,
    clients: &Arc<Mutex<Vec<JoinHandle<()>>>>,
) {
    loop {
        match listener.accept().map(|pair| pair.0) {
            Ok(stream) => {
                if shutdown_flag.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                let Some(monitor) = weak_monitor.upgrade() else {
                    drop(stream);
                    break;
                };
                let at_capacity = clients.lock().is_ok_and(|mut guard| {
                    guard.retain(|existing| !existing.is_finished());
                    guard.len() >= MAX_MONITOR_CLIENTS
                });
                if at_capacity {
                    drop(stream);
                    continue;
                }
                let client_shutdown = Arc::clone(shutdown_flag);
                let spawned = thread::Builder::new()
                    .name(String::from("uvr-monitor-cli"))
                    .spawn(move || handle_client(stream, &monitor, &client_shutdown));
                match spawned {
                    Ok(handle) => {
                        if let Ok(mut guard) = clients.lock() {
                            guard.retain(|existing| !existing.is_finished());
                            guard.push(handle);
                        }
                    }
                    Err(err) => {
                        eprintln!("uvr-runtime: failed spawning monitor client thread: {err}");
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                if shutdown_flag.load(Ordering::Acquire) {
                    break;
                }
            }
            Err(err) => {
                if !shutdown_flag.load(Ordering::Acquire) {
                    eprintln!("uvr-runtime: monitor socket accept error: {err}");
                }
                break;
            }
        }
    }
}

fn write_ndjson_line(stream: &mut UnixStream, json: &str) -> io::Result<()> {
    stream.write_all(json.as_bytes())?;
    stream.write_all(b"\n")
}

fn send_metrics_snapshot(
    stream: &mut UnixStream,
    monitor: &LiveMonitor,
    baseline: &mut Option<RateBaseline>,
) -> io::Result<()> {
    let snapshot = monitor.build_metrics_snapshot(baseline);
    let json = serde_json::to_string(&snapshot)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    write_ndjson_line(stream, &json)
}

fn send_missing_apis(stream: &mut UnixStream, monitor: &LiveMonitor) -> io::Result<()> {
    let entries = monitor.missing_apis_snapshot();
    let msg = MissingApisMessage {
        msg_type: "missing_apis",
        entries: &entries,
    };
    let json = serde_json::to_string(&msg)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    write_ndjson_line(stream, &json)
}

fn drain_dx_trace(
    stream: &mut UnixStream,
    sub: &mut Option<(DxTraceGuard, Receiver<Arc<str>>)>,
    shutdown_flag: &AtomicBool,
) -> io::Result<()> {
    let mut disconnected = false;
    if let Some((_, rx)) = sub.as_ref() {
        while !shutdown_flag.load(Ordering::Acquire) {
            match rx.try_recv() {
                Ok(line) => write_ndjson_line(stream, &line)?,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
    }
    if disconnected {
        *sub = None;
    }
    Ok(())
}

fn process_command_line(
    line: &str,
    stream: &mut UnixStream,
    monitor: &Arc<LiveMonitor>,
    baseline: &mut Option<RateBaseline>,
    trace_sub: &mut Option<(DxTraceGuard, Receiver<Arc<str>>)>,
) -> io::Result<()> {
    let Ok(cmd) = ClientCommand::from_str(line) else {
        return Ok(());
    };
    match cmd {
        ClientCommand::TraceDx => {
            if trace_sub.is_none() {
                *trace_sub = Some(monitor.subscribe_dx_trace());
            }
            Ok(())
        }
        ClientCommand::TraceOff => {
            *trace_sub = None;
            Ok(())
        }
        ClientCommand::Missing => send_missing_apis(stream, monitor),
        ClientCommand::Snapshot => send_metrics_snapshot(stream, monitor, baseline),
    }
}

fn drain_command_lines(
    line_buf: &mut CommandLineBuffer,
    stream: &mut UnixStream,
    monitor: &Arc<LiveMonitor>,
    baseline: &mut Option<RateBaseline>,
    trace_sub: &mut Option<(DxTraceGuard, Receiver<Arc<str>>)>,
) -> io::Result<()> {
    loop {
        if line_buf.discarding_overlong {
            if let Some(pos) = line_buf.bytes.iter().position(|&b| b == b'\n') {
                drop(line_buf.bytes.drain(..=pos));
                line_buf.discarding_overlong = false;
                continue;
            }
            line_buf.bytes.clear();
            return Ok(());
        }
        let Some(pos) = line_buf.bytes.iter().position(|&b| b == b'\n') else {
            if line_buf.bytes.len() > MAX_COMMAND_LINE_BYTES {
                line_buf.bytes.clear();
                line_buf.discarding_overlong = true;
            }
            return Ok(());
        };
        if pos > MAX_COMMAND_LINE_BYTES {
            drop(line_buf.bytes.drain(..=pos));
            continue;
        }
        let raw_line: Vec<u8> = line_buf.bytes.drain(..=pos).collect();
        if let Ok(text) = std::str::from_utf8(&raw_line) {
            process_command_line(text, stream, monitor, baseline, trace_sub)?;
        }
    }
}

struct SocketClientGuard {
    monitor: Arc<LiveMonitor>,
}

impl SocketClientGuard {
    fn enter(monitor: &Arc<LiveMonitor>) -> Self {
        monitor.add_socket_client();
        Self {
            monitor: Arc::clone(monitor),
        }
    }
}

impl Drop for SocketClientGuard {
    fn drop(&mut self) {
        self.monitor.remove_socket_client();
    }
}

fn handle_client(
    mut stream: UnixStream,
    monitor: &Arc<LiveMonitor>,
    shutdown_flag: &Arc<AtomicBool>,
) {
    let client_guard = SocketClientGuard::enter(monitor);
    if stream.set_read_timeout(Some(CLIENT_POLL_TIMEOUT)).is_err() {
        return;
    }
    if stream
        .set_write_timeout(Some(CLIENT_WRITE_TIMEOUT))
        .is_err()
    {
        return;
    }
    let mut baseline: Option<RateBaseline> = None;
    let mut trace_sub: Option<(DxTraceGuard, Receiver<Arc<str>>)> = None;
    let mut line_buf = CommandLineBuffer::default();
    let mut read_chunk = [0u8; 256];

    if send_metrics_snapshot(&mut stream, &client_guard.monitor, &mut baseline).is_err() {
        return;
    }
    let mut next_tick = Instant::now() + SNAPSHOT_INTERVAL;

    while !shutdown_flag.load(Ordering::Acquire) {
        if drain_dx_trace(&mut stream, &mut trace_sub, shutdown_flag).is_err() {
            break;
        }
        if Instant::now() >= next_tick {
            if send_metrics_snapshot(&mut stream, &client_guard.monitor, &mut baseline).is_err() {
                break;
            }
            next_tick = Instant::now() + SNAPSHOT_INTERVAL;
        }
        match stream.read(&mut read_chunk) {
            Ok(0) => break,
            Ok(n) => {
                line_buf.bytes.extend_from_slice(&read_chunk[..n]);
                if drain_command_lines(
                    &mut line_buf,
                    &mut stream,
                    &client_guard.monitor,
                    &mut baseline,
                    &mut trace_sub,
                )
                .is_err()
                {
                    break;
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(_) => break,
        }
    }
}
