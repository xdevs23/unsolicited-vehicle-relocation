// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::event::PollFlags;
use serde::Serialize;
use uvr_actor::DrainReceiver;

use crate::monitor_client::{DxTraceGuard, MonitorClientHandle};
use crate::monitor_metrics::{MissingApiEntryJson, RateBaseline};
use crate::reactor_wake::EventFdWaker;

pub(crate) const SNAPSHOT_INTERVAL: Duration = Duration::from_secs(1);
pub(crate) const CLIENT_WRITE_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_COMMAND_LINE_BYTES: usize = 1024;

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

pub(crate) struct MonitorClient {
    id: u64,
    monitor: MonitorClientHandle,
    trace_sub: Option<(DxTraceGuard, DrainReceiver<Arc<str>>)>,
    stream: UnixStream,
    write_buf: Vec<u8>,
    write_offset: usize,
    write_stalled_since: Option<Instant>,
    line_buf: CommandLineBuffer,
    baseline: Option<RateBaseline>,
    next_tick: Instant,
}

impl Drop for MonitorClient {
    fn drop(&mut self) {
        drop(self.trace_sub.take());
        self.monitor.remove_socket_client();
    }
}

impl MonitorClient {
    pub(crate) fn new(id: u64, monitor: &MonitorClientHandle, stream: UnixStream) -> Self {
        monitor.add_socket_client();
        Self {
            id,
            monitor: monitor.clone(),
            trace_sub: None,
            stream,
            write_buf: Vec::new(),
            write_offset: 0,
            write_stalled_since: None,
            line_buf: CommandLineBuffer::default(),
            baseline: None,
            next_tick: Instant::now() + SNAPSHOT_INTERVAL,
        }
    }

    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn stream(&self) -> &UnixStream {
        &self.stream
    }

    pub(crate) const fn next_tick(&self) -> Instant {
        self.next_tick
    }

    pub(crate) fn set_next_tick(&mut self, next: Instant) {
        self.next_tick = next;
    }

    pub(crate) const fn write_stalled_since(&self) -> Option<Instant> {
        self.write_stalled_since
    }

    pub(crate) fn has_pending_write(&self) -> bool {
        self.write_offset < self.write_buf.len()
    }

    pub(crate) fn poll_flags(&self) -> PollFlags {
        if self.has_pending_write() {
            PollFlags::OUT
        } else {
            PollFlags::IN
        }
    }

    pub(crate) fn has_buffered_command(&self) -> bool {
        !self.has_pending_write() && self.line_buf.bytes.contains(&b'\n')
    }

    fn queue_ndjson_line(&mut self, json: &str) {
        self.write_buf.extend_from_slice(json.as_bytes());
        self.write_buf.push(b'\n');
    }

    pub(crate) fn queue_metrics_snapshot(&mut self) -> io::Result<()> {
        let snapshot = self
            .monitor
            .build_metrics_snapshot(&mut self.baseline)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::BrokenPipe, "monitor actor unavailable")
            })?;
        let json = serde_json::to_string(&snapshot)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        self.queue_ndjson_line(&json);
        Ok(())
    }

    fn queue_missing_apis(&mut self) -> io::Result<()> {
        let entries = self.monitor.missing_apis_snapshot().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "monitor actor unavailable")
        })?;
        let msg = MissingApisMessage {
            msg_type: "missing_apis",
            entries: &entries,
        };
        let json = serde_json::to_string(&msg)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        self.queue_ndjson_line(&json);
        Ok(())
    }

    pub(crate) fn flush_writes(&mut self) -> bool {
        while self.write_offset < self.write_buf.len() {
            match self.stream.write(&self.write_buf[self.write_offset..]) {
                Ok(0) => {
                    eprintln!(
                        "uvr-runtime: monitor socket client {} write closed",
                        self.id
                    );
                    return false;
                }
                Ok(written) => {
                    self.write_offset += written;
                    self.write_stalled_since = None;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    if self.write_stalled_since.is_none() {
                        self.write_stalled_since = Some(Instant::now());
                    }
                    return true;
                }
                Err(err) => {
                    eprintln!(
                        "uvr-runtime: monitor socket client {} write error: {err}",
                        self.id
                    );
                    return false;
                }
            }
        }
        self.write_buf.clear();
        self.write_offset = 0;
        self.write_stalled_since = None;
        true
    }

    pub(crate) fn drain_dx_trace(&mut self) -> bool {
        if self.has_pending_write() {
            return true;
        }
        if let Some((_, rx)) = self.trace_sub.as_mut() {
            let mut drained = Vec::new();
            let count = rx.drain(|line| drained.push(line));
            if count > 0 {
                for line in drained {
                    self.queue_ndjson_line(&line);
                }
                return self.flush_writes();
            }
        }
        true
    }

    fn process_command_line(&mut self, line: &str, waker: &EventFdWaker) -> io::Result<()> {
        let Ok(cmd) = ClientCommand::from_str(line) else {
            return Ok(());
        };
        match cmd {
            ClientCommand::TraceDx => {
                if self.trace_sub.is_none() {
                    self.trace_sub = self.monitor.subscribe_dx_trace(waker.clone());
                }
                Ok(())
            }
            ClientCommand::TraceOff => {
                self.trace_sub = None;
                Ok(())
            }
            ClientCommand::Missing => self.queue_missing_apis(),
            ClientCommand::Snapshot => self.queue_metrics_snapshot(),
        }
    }

    fn drain_command_lines(&mut self, waker: &EventFdWaker) -> io::Result<()> {
        while !self.has_pending_write() {
            if self.line_buf.discarding_overlong {
                if let Some(pos) = self.line_buf.bytes.iter().position(|&b| b == b'\n') {
                    drop(self.line_buf.bytes.drain(..=pos));
                    self.line_buf.discarding_overlong = false;
                    continue;
                }
                self.line_buf.bytes.clear();
                return Ok(());
            }
            let Some(pos) = self.line_buf.bytes.iter().position(|&b| b == b'\n') else {
                if self.line_buf.bytes.len() > MAX_COMMAND_LINE_BYTES {
                    self.line_buf.bytes.clear();
                    self.line_buf.discarding_overlong = true;
                }
                return Ok(());
            };
            if pos > MAX_COMMAND_LINE_BYTES {
                drop(self.line_buf.bytes.drain(..=pos));
                continue;
            }
            let raw_line: Vec<u8> = self.line_buf.bytes.drain(..=pos).collect();
            if let Ok(text) = std::str::from_utf8(&raw_line) {
                self.process_command_line(text, waker)?;
            }
        }
        Ok(())
    }

    pub(crate) fn read_and_process(&mut self, waker: &EventFdWaker) -> bool {
        if !self.has_pending_write()
            && let Err(err) = self.drain_command_lines(waker)
        {
            eprintln!(
                "uvr-runtime: monitor socket client {} command error: {err}",
                self.id
            );
            return false;
        }
        let mut chunk = [0u8; 256];
        let mut eof = false;
        while !self.has_pending_write() {
            match self.stream.read(&mut chunk) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => {
                    self.line_buf.bytes.extend_from_slice(&chunk[..n]);
                    if let Err(err) = self.drain_command_lines(waker) {
                        eprintln!(
                            "uvr-runtime: monitor socket client {} command error: {err}",
                            self.id
                        );
                        return false;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => {
                    eprintln!(
                        "uvr-runtime: monitor socket client {} read error: {err}",
                        self.id
                    );
                    return false;
                }
            }
        }
        if !self.flush_writes() {
            return false;
        }
        !eof
    }
}
