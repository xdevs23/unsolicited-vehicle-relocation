// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, HashSet};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};

use crate::error::{CoreError, ProtocolError};
use crate::module::{HostEvent, HostModule};
use crate::protocol::{
    Frame, FrameDecoder, HELLO_FRAME_BYTES, PROTOCOL_VERSION, TOKEN_LENGTH, constant_time_eq,
    decode_hello_frame, encode_frame,
};
use crate::sys::{
    IN_ATTRIB, IN_CREATE, IN_DELETE, IN_MOVED_TO, InotifyWatcher, POLLERR, POLLHUP, POLLIN,
    POLLNVAL, POLLOUT, PollFd, SignalWatcher, accept_nonblocking, is_disconnect_error,
    is_fd_exhausted_error, poll_fds, recv_nonblocking, send_nonblocking, set_nonblocking,
};
use crate::vm_dir::VmDirWatch;

pub const MAX_PENDING_CLIENTS: usize = 16;
pub const MAX_OUTBOUND_BYTES: usize = 256 * 1024;
const DEVICE_WATCH_MASK: u32 = IN_CREATE | IN_ATTRIB | IN_MOVED_TO | IN_DELETE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlushOutcome {
    Open,
    PeerClosed,
}

pub(crate) struct OutboundBuffer {
    buf: Vec<u8>,
    offset: usize,
    max_bytes: usize,
}

impl OutboundBuffer {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            offset: 0,
            max_bytes,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.offset >= self.buf.len()
    }

    pub(crate) fn enqueue_frame(
        &mut self,
        frame: &Frame,
        fd: RawFd,
    ) -> Result<FlushOutcome, CoreError> {
        let encoded = encode_frame(frame)?;
        let pending = self.buf.len() - self.offset;
        if pending.saturating_add(encoded.len()) > self.max_bytes {
            return Err(CoreError::OutboundBufferFull);
        }
        let was_empty = self.is_empty();
        self.buf.extend_from_slice(&encoded);
        if was_empty {
            self.flush(fd)
        } else {
            Ok(FlushOutcome::Open)
        }
    }

    pub(crate) fn flush(&mut self, fd: RawFd) -> Result<FlushOutcome, CoreError> {
        while self.offset < self.buf.len() {
            match send_nonblocking(fd, &self.buf[self.offset..]) {
                Ok(0) => return Ok(FlushOutcome::PeerClosed),
                Ok(sent) => {
                    self.offset += sent;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    break;
                }
                Err(err) if is_disconnect_error(&err) => return Ok(FlushOutcome::PeerClosed),
                Err(err) => return Err(CoreError::io("send frame", err)),
            }
        }
        if self.offset >= self.buf.len() {
            self.buf.clear();
            self.offset = 0;
        } else if self.offset >= 4096 && self.offset * 2 >= self.buf.len() {
            let remaining = self.buf.len() - self.offset;
            self.buf.copy_within(self.offset.., 0);
            self.buf.truncate(remaining);
            self.offset = 0;
        }
        Ok(FlushOutcome::Open)
    }
}

pub(crate) fn verify_hello_frame(
    frame: &[u8],
    expected_token: &[u8; TOKEN_LENGTH],
) -> Result<bool, ProtocolError> {
    let (version, token) = decode_hello_frame(frame)?;
    if version != PROTOCOL_VERSION {
        return Err(ProtocolError::UnsupportedVersion(version));
    }
    Ok(constant_time_eq(&token, expected_token))
}

fn process_ready_pending(
    pending: &mut Vec<(OwnedFd, Vec<u8>)>,
    ready_fds: &[PollFd],
    expected_token: &[u8; TOKEN_LENGTH],
) -> Option<OwnedFd> {
    for pfd in ready_fds {
        if pfd.revents == 0 {
            continue;
        }
        let Some(pos) = pending.iter().position(|(fd, _)| fd.as_raw_fd() == pfd.fd) else {
            continue;
        };
        let remaining = HELLO_FRAME_BYTES - pending[pos].1.len();
        let mut chunk = [0u8; HELLO_FRAME_BYTES];
        match recv_nonblocking(pfd.fd, &mut chunk[..remaining]) {
            Ok(0) => {
                let dropped = pending.remove(pos);
                drop(dropped);
            }
            Ok(count) => {
                pending[pos].1.extend_from_slice(&chunk[..count]);
                if pending[pos].1.len() < HELLO_FRAME_BYTES {
                    continue;
                }
                match verify_hello_frame(&pending[pos].1, expected_token) {
                    Ok(true) => {
                        let (authed_fd, _) = pending.remove(pos);
                        return Some(authed_fd);
                    }
                    Ok(false) => {
                        eprintln!(
                            "controller-core: rejected client with invalid authentication token"
                        );
                        let dropped = pending.remove(pos);
                        drop(dropped);
                    }
                    Err(err) => {
                        eprintln!("controller-core: rejected client handshake: {err}");
                        let dropped = pending.remove(pos);
                        drop(dropped);
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
            Err(_) => {
                let dropped = pending.remove(pos);
                drop(dropped);
            }
        }
    }
    None
}

fn accept_pending_client(
    server_fd: RawFd,
    pending: &mut Vec<(OwnedFd, Vec<u8>)>,
    effective_max: usize,
) -> Result<(), CoreError> {
    match accept_nonblocking(server_fd) {
        Ok(conn) => {
            if pending.len() >= effective_max {
                let dropped = pending.remove(0);
                drop(dropped);
            }
            pending.push((conn, Vec::with_capacity(HELLO_FRAME_BYTES)));
            Ok(())
        }
        Err(err)
            if err.kind() == io::ErrorKind::WouldBlock
                || err.raw_os_error() == Some(crate::sys::ECONNABORTED) =>
        {
            Ok(())
        }
        Err(err) if is_fd_exhausted_error(&err) => {
            if !pending.is_empty() {
                let dropped = pending.remove(0);
                drop(dropped);
            }
            eprintln!("controller-core: accept deferred: {err}");
            Ok(())
        }
        Err(err) => Err(CoreError::io("accept client", err)),
    }
}

pub fn accept_authenticated_client(
    server_fd: RawFd,
    expected_token: &[u8; TOKEN_LENGTH],
    vm_dir_watch: Option<&VmDirWatch>,
    stop_signal: Option<&SignalWatcher>,
    max_pending: usize,
) -> Result<Option<OwnedFd>, CoreError> {
    set_nonblocking(server_fd, true).map_err(|err| CoreError::io("set server nonblocking", err))?;
    let mut pending: Vec<(OwnedFd, Vec<u8>)> = Vec::new();
    let effective_max = max_pending.max(1);

    loop {
        let mut poll_list = Vec::with_capacity(3 + pending.len());
        poll_list.push(PollFd {
            fd: server_fd,
            events: POLLIN,
            revents: 0,
        });
        let vm_dir_slot = vm_dir_watch.map(|watch| {
            let idx = poll_list.len();
            poll_list.push(PollFd {
                fd: watch.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
            idx
        });
        let signal_slot = stop_signal.map(|sig| {
            let idx = poll_list.len();
            poll_list.push(PollFd {
                fd: sig.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
            idx
        });
        let pending_start = poll_list.len();
        for (fd, _) in &pending {
            poll_list.push(PollFd {
                fd: fd.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
        }

        if poll_fds(&mut poll_list, -1).map_err(|err| CoreError::io("poll accept", err))? == 0 {
            continue;
        }
        if let Some(idx) = signal_slot
            && poll_list[idx].revents != 0
        {
            if let Some(sig) = stop_signal {
                sig.drain();
            }
            return Ok(None);
        }
        if let Some(idx) = vm_dir_slot
            && poll_list[idx].revents != 0
            && let Some(watch) = vm_dir_watch
            && watch
                .poll_gone()
                .map_err(|err| CoreError::io("read vm_dir inotify events", err))?
        {
            return Ok(None);
        }
        if let Some(authed) =
            process_ready_pending(&mut pending, &poll_list[pending_start..], expected_token)
        {
            return Ok(Some(authed));
        }
        if poll_list[0].revents != 0 {
            accept_pending_client(server_fd, &mut pending, effective_max)?;
        }
    }
}

struct TrackedHostDevice {
    module_idx: usize,
    fd: RawFd,
    physical_key: Option<String>,
}

struct HostSessionState {
    conn: OwnedFd,
    outbound: OutboundBuffer,
    inbound: FrameDecoder,
    devices: BTreeMap<u32, TrackedHostDevice>,
    rejected_claims: BTreeMap<(&'static str, String), bool>,
    next_device_id: u32,
}

impl HostSessionState {
    fn new(conn: OwnedFd, max_outbound_bytes: usize) -> Self {
        Self {
            conn,
            outbound: OutboundBuffer::new(max_outbound_bytes),
            inbound: FrameDecoder::new(),
            devices: BTreeMap::new(),
            rejected_claims: BTreeMap::new(),
            next_device_id: 1,
        }
    }

    fn remove_tracked(
        &mut self,
        device_id: u32,
        modules: &mut [Box<dyn HostModule>],
        notify: bool,
    ) -> Result<FlushOutcome, CoreError> {
        let Some(tracked) = self.devices.remove(&device_id) else {
            return Ok(FlushOutcome::Open);
        };
        modules[tracked.module_idx].remove_device(device_id);
        if notify {
            self.outbound.enqueue_frame(
                &Frame::DeviceRemove { device_id },
                self.conn.as_raw_fd(),
            )
        } else {
            Ok(FlushOutcome::Open)
        }
    }

    fn apply_events(
        &mut self,
        module_idx: usize,
        events: Vec<HostEvent>,
        modules: &mut [Box<dyn HostModule>],
    ) -> Result<(FlushOutcome, bool), CoreError> {
        let mut any_removed = false;
        for event in events {
            match event {
                HostEvent::DeviceAdded {
                    device_id,
                    fd,
                    physical_key,
                    descriptor,
                } => {
                    if let Some(ref key) = physical_key {
                        let preempt_ids: Vec<u32> = self
                            .devices
                            .iter()
                            .filter(|(_, tracked)| {
                                tracked.module_idx != module_idx
                                    && tracked.physical_key.as_deref() == Some(key.as_str())
                            })
                            .map(|(&id, _)| id)
                            .collect();
                        for preempt_id in preempt_ids {
                            if self.remove_tracked(preempt_id, modules, true)?
                                == FlushOutcome::PeerClosed
                            {
                                return Ok((FlushOutcome::PeerClosed, true));
                            }
                        }
                    }
                    if self.devices.contains_key(&device_id)
                        && self.remove_tracked(device_id, modules, true)?
                            == FlushOutcome::PeerClosed
                    {
                        return Ok((FlushOutcome::PeerClosed, true));
                    }
                    let previous = self.devices.insert(
                        device_id,
                        TrackedHostDevice {
                            module_idx,
                            fd,
                            physical_key,
                        },
                    );
                    drop(previous);
                    let frame = Frame::DeviceAdd {
                        device_id,
                        module_id: modules[module_idx].id().to_owned(),
                        descriptor,
                    };
                    if self.outbound.enqueue_frame(&frame, self.conn.as_raw_fd())?
                        == FlushOutcome::PeerClosed
                    {
                        return Ok((FlushOutcome::PeerClosed, any_removed));
                    }
                }
                HostEvent::DeviceRemoved { device_id } => {
                    any_removed = true;
                    if let Some(key) = self
                        .devices
                        .get(&device_id)
                        .and_then(|tracked| tracked.physical_key.clone())
                    {
                        self.rejected_claims.retain(|(_, k), _| k != &key);
                    }
                    if self.devices.contains_key(&device_id) {
                        if self.remove_tracked(device_id, modules, true)?
                            == FlushOutcome::PeerClosed
                        {
                            return Ok((FlushOutcome::PeerClosed, true));
                        }
                    } else {
                        modules[module_idx].remove_device(device_id);
                    }
                }
                HostEvent::Payload { device_id, payload } => {
                    let frame = Frame::HostToGuest { device_id, payload };
                    if self.outbound.enqueue_frame(&frame, self.conn.as_raw_fd())?
                        == FlushOutcome::PeerClosed
                    {
                        return Ok((FlushOutcome::PeerClosed, any_removed));
                    }
                }
            }
        }
        Ok((FlushOutcome::Open, any_removed))
    }

    fn sync_all_modules(
        &mut self,
        order: &[usize],
        modules: &mut [Box<dyn HostModule>],
    ) -> Result<FlushOutcome, CoreError> {
        self.rejected_claims
            .retain(|(_, key), had_path| !*had_path || Path::new(key).exists());
        let mut claimed_keys: HashSet<String> = HashSet::new();
        for &module_idx in order {
            let module_id = modules[module_idx].id();
            let mut module_excluded: Option<HashSet<String>> = None;
            for (rejected_mod, key) in self.rejected_claims.keys() {
                if *rejected_mod == module_id && !claimed_keys.contains(key) {
                    module_excluded
                        .get_or_insert_with(|| claimed_keys.clone())
                        .extend(std::iter::once(key.clone()));
                }
            }
            let excluded = module_excluded.as_ref().unwrap_or(&claimed_keys);

            let mut next_id = self.next_device_id;
            let events = modules[module_idx].sync_devices(excluded, &mut || {
                let id = next_id;
                next_id = next_id.wrapping_add(1).max(1);
                id
            });
            self.next_device_id = next_id;

            let (outcome, _) = self.apply_events(module_idx, events, modules)?;
            if outcome == FlushOutcome::PeerClosed {
                return Ok(FlushOutcome::PeerClosed);
            }

            for tracked in self.devices.values() {
                if tracked.module_idx == module_idx
                    && let Some(ref key) = tracked.physical_key
                {
                    claimed_keys.extend(std::iter::once(key.clone()));
                }
            }
        }
        Ok(FlushOutcome::Open)
    }

    fn handle_guest_frames(
        &mut self,
        frames: Vec<Frame>,
        modules: &mut [Box<dyn HostModule>],
    ) -> Result<(FlushOutcome, bool), CoreError> {
        let mut need_resync = false;
        for frame in frames {
            match frame {
                Frame::GuestToHost { device_id, payload } => {
                    if let Some(module_idx) = self.devices.get(&device_id).map(|t| t.module_idx) {
                        let events = modules[module_idx].on_guest_payload(device_id, &payload);
                        let (outcome, removed) = self.apply_events(module_idx, events, modules)?;
                        if outcome == FlushOutcome::PeerClosed {
                            return Ok((FlushOutcome::PeerClosed, need_resync));
                        }
                        if removed {
                            need_resync = true;
                        }
                    }
                }
                Frame::DeviceRejected { device_id } => {
                    let rejected = self.devices.get(&device_id).and_then(|tracked| {
                        tracked
                            .physical_key
                            .as_ref()
                            .map(|key| (modules[tracked.module_idx].id(), key.clone()))
                    });
                    if self.remove_tracked(device_id, modules, false)? == FlushOutcome::PeerClosed {
                        return Ok((FlushOutcome::PeerClosed, need_resync));
                    }
                    if let Some((module_id, key)) = rejected {
                        let had_path = Path::new(&key).exists();
                        self.rejected_claims
                            .extend(std::iter::once(((module_id, key), had_path)));
                        need_resync = true;
                    }
                }
                other => {
                    return Err(CoreError::Protocol(ProtocolError::UnexpectedMessage(
                        other.message_type() as u8,
                    )));
                }
            }
        }
        Ok((FlushOutcome::Open, need_resync))
    }

    fn cleanup(&mut self, modules: &mut [Box<dyn HostModule>]) {
        let ids: Vec<u32> = self.devices.keys().copied().collect();
        for device_id in ids {
            if let Some(tracked) = self.devices.remove(&device_id) {
                modules[tracked.module_idx].remove_device(device_id);
            }
        }
    }
}

struct GuestCapabilities {
    module_ids: HashSet<String>,
    trailing_frames: Vec<Frame>,
}

fn receive_guest_capabilities(
    state: &mut HostSessionState,
    vm_dir_watch: Option<&VmDirWatch>,
    stop_signal: Option<&SignalWatcher>,
) -> Result<Option<GuestCapabilities>, CoreError> {
    let mut recv_buf = [0u8; 4096];
    loop {
        let mut poll_list = Vec::with_capacity(3);
        poll_list.push(PollFd {
            fd: state.conn.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        });
        let signal_slot = if let Some(sig) = stop_signal {
            let idx = poll_list.len();
            poll_list.push(PollFd {
                fd: sig.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
            Some(idx)
        } else {
            None
        };
        let vm_dir_slot = if let Some(watch) = vm_dir_watch {
            let idx = poll_list.len();
            poll_list.push(PollFd {
                fd: watch.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
            Some(idx)
        } else {
            None
        };

        let ready = poll_fds(&mut poll_list, -1)
            .map_err(|err| CoreError::io("poll guest capabilities", err))?;
        if ready == 0 {
            continue;
        }

        if let Some(idx) = signal_slot
            && poll_list[idx].revents != 0
        {
            if let Some(sig) = stop_signal {
                sig.drain();
            }
            return Ok(None);
        }

        if let Some(idx) = vm_dir_slot
            && poll_list[idx].revents != 0
            && let Some(watch) = vm_dir_watch
            && watch
                .poll_gone()
                .map_err(|err| CoreError::io("read vm_dir inotify events", err))?
        {
            return Ok(None);
        }

        if (poll_list[0].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0 {
            match recv_nonblocking(state.conn.as_raw_fd(), &mut recv_buf) {
                Ok(0) => return Ok(None),
                Ok(count) => {
                    let mut frames = state.inbound.feed(&recv_buf[..count])?;
                    if frames.is_empty() {
                        continue;
                    }
                    let first = frames.remove(0);
                    return match first {
                        Frame::Capabilities { module_ids } => Ok(Some(GuestCapabilities {
                            module_ids: module_ids.into_iter().collect(),
                            trailing_frames: frames,
                        })),
                        other => Err(CoreError::Protocol(ProtocolError::UnexpectedMessage(
                            other.message_type() as u8,
                        ))),
                    };
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
                Err(err) if is_disconnect_error(&err) => return Ok(None),
                Err(err) => return Err(CoreError::io("recv capabilities from guest", err)),
            }
        }
    }
}

struct HostWatchers<'a> {
    device: Option<&'a InotifyWatcher>,
    vm_dir: Option<&'a VmDirWatch>,
    stop_signal: Option<&'a SignalWatcher>,
}

pub fn serve_host_session(
    conn: OwnedFd,
    modules: &mut [Box<dyn HostModule>],
    device_watcher: Option<&InotifyWatcher>,
    vm_dir_watch: Option<&VmDirWatch>,
    stop_signal: Option<&SignalWatcher>,
    max_outbound_bytes: usize,
) -> Result<(), CoreError> {
    set_nonblocking(conn.as_raw_fd(), true)
        .map_err(|err| CoreError::io("set host conn nonblocking", err))?;

    let mut state = HostSessionState::new(conn, max_outbound_bytes);
    let Some(caps) = receive_guest_capabilities(&mut state, vm_dir_watch, stop_signal)? else {
        return Ok(());
    };
    let guest_capabilities = caps.module_ids;
    let initial_frames = caps.trailing_frames;

    let mut order: Vec<usize> = (0..modules.len())
        .filter(|&idx| guest_capabilities.contains(modules[idx].id()))
        .collect();
    order.sort_by(|&a, &b| {
        modules[b]
            .priority()
            .cmp(&modules[a].priority())
            .then_with(|| modules[a].id().cmp(modules[b].id()))
    });

    let mut module_watch_wds: HashSet<i32> = HashSet::new();
    if let Some(w) = device_watcher {
        let mut unique_dirs: Vec<PathBuf> = Vec::new();
        for &idx in &order {
            for dir in modules[idx].watch_dirs() {
                if !unique_dirs.contains(&dir) {
                    unique_dirs.push(dir);
                }
            }
        }
        for dir in unique_dirs {
            match w.add_watch(&dir, DEVICE_WATCH_MASK) {
                Ok(wd) => {
                    if !module_watch_wds.insert(wd) {
                        eprintln!(
                            "controller-core: duplicate inotify watch descriptor for {}",
                            dir.display()
                        );
                    }
                }
                Err(err) => {
                    eprintln!("controller-core: unable to watch {}: {err}", dir.display());
                }
            }
        }
    }

    let watchers = HostWatchers {
        device: device_watcher,
        vm_dir: vm_dir_watch,
        stop_signal,
    };
    let result = run_host_loop(
        &mut state,
        &order,
        modules,
        initial_frames,
        &mut module_watch_wds,
        &watchers,
    );
    state.cleanup(modules);
    result
}

fn handle_host_conn_ready(
    state: &mut HostSessionState,
    order: &[usize],
    modules: &mut [Box<dyn HostModule>],
    ready_flags: i16,
    recv_buf: &mut [u8],
) -> Result<FlushOutcome, CoreError> {
    if (ready_flags & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0 {
        match recv_nonblocking(state.conn.as_raw_fd(), recv_buf) {
            Ok(0) => return Ok(FlushOutcome::PeerClosed),
            Ok(count) => {
                let frames = state.inbound.feed(&recv_buf[..count])?;
                let (outcome, need_resync) = state.handle_guest_frames(frames, modules)?;
                if outcome == FlushOutcome::PeerClosed {
                    return Ok(FlushOutcome::PeerClosed);
                }
                if need_resync && state.sync_all_modules(order, modules)? == FlushOutcome::PeerClosed
                {
                    return Ok(FlushOutcome::PeerClosed);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
            Err(err) if is_disconnect_error(&err) => return Ok(FlushOutcome::PeerClosed),
            Err(err) => return Err(CoreError::io("recv from guest", err)),
        }
    }
    if (ready_flags & POLLOUT) != 0 {
        return state.outbound.flush(state.conn.as_raw_fd());
    }
    Ok(FlushOutcome::Open)
}

fn handle_device_watch_events(
    state: &mut HostSessionState,
    order: &[usize],
    modules: &mut [Box<dyn HostModule>],
    watcher: &InotifyWatcher,
    module_watch_wds: &mut HashSet<i32>,
) -> Result<FlushOutcome, CoreError> {
    let events = watcher
        .read_events()
        .map_err(|err| CoreError::io("read inotify events", err))?;
    let mut need_sync = false;
    for ev in &events {
        if ev.overflow() {
            need_sync = true;
        } else if module_watch_wds.contains(&ev.wd) {
            if ev.watch_ended() {
                if module_watch_wds.remove(&ev.wd) {
                    eprintln!("controller-core: watch ended for descriptor {}", ev.wd);
                }
            } else {
                need_sync = true;
            }
        }
    }
    if need_sync {
        return state.sync_all_modules(order, modules);
    }
    Ok(FlushOutcome::Open)
}

fn handle_host_devices_ready(
    state: &mut HostSessionState,
    order: &[usize],
    modules: &mut [Box<dyn HostModule>],
    ready_fds: &[PollFd],
    polled_devices: &[(u32, usize)],
) -> Result<FlushOutcome, CoreError> {
    let mut need_resync = false;
    for (offset, &(device_id, module_idx)) in polled_devices.iter().enumerate() {
        if ready_fds[offset].revents == 0 || !state.devices.contains_key(&device_id) {
            continue;
        }
        let events = modules[module_idx].on_readable(device_id);
        let (outcome, removed) = state.apply_events(module_idx, events, modules)?;
        if outcome == FlushOutcome::PeerClosed {
            return Ok(FlushOutcome::PeerClosed);
        }
        if removed {
            need_resync = true;
        }
    }
    if need_resync {
        return state.sync_all_modules(order, modules);
    }
    Ok(FlushOutcome::Open)
}

struct HostPollSlots {
    list: Vec<PollFd>,
    signal_slot: Option<usize>,
    vm_dir_slot: Option<usize>,
    dev_watcher_slot: Option<usize>,
    dev_start: usize,
    polled_devices: Vec<(u32, usize)>,
}

fn build_host_poll_list(
    state: &HostSessionState,
    module_watch_wds: &HashSet<i32>,
    watchers: &HostWatchers<'_>,
) -> HostPollSlots {
    let mut list = Vec::with_capacity(4 + state.devices.len());
    let conn_interest = if state.outbound.is_empty() {
        POLLIN
    } else {
        POLLIN | POLLOUT
    };
    list.push(PollFd {
        fd: state.conn.as_raw_fd(),
        events: conn_interest,
        revents: 0,
    });
    let signal_slot = watchers.stop_signal.map(|sig| {
        let idx = list.len();
        list.push(PollFd {
            fd: sig.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        });
        idx
    });
    let vm_dir_slot = watchers.vm_dir.map(|watch| {
        let idx = list.len();
        list.push(PollFd {
            fd: watch.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        });
        idx
    });
    let dev_watcher_slot = if !module_watch_wds.is_empty()
        && let Some(w) = watchers.device
    {
        let idx = list.len();
        list.push(PollFd {
            fd: w.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        });
        Some(idx)
    } else {
        None
    };
    let dev_start = list.len();
    let polled_devices = state
        .devices
        .iter()
        .map(|(&device_id, tracked)| {
            list.push(PollFd {
                fd: tracked.fd,
                events: POLLIN,
                revents: 0,
            });
            (device_id, tracked.module_idx)
        })
        .collect();
    HostPollSlots {
        list,
        signal_slot,
        vm_dir_slot,
        dev_watcher_slot,
        dev_start,
        polled_devices,
    }
}

fn run_host_loop(
    state: &mut HostSessionState,
    order: &[usize],
    modules: &mut [Box<dyn HostModule>],
    initial_frames: Vec<Frame>,
    module_watch_wds: &mut HashSet<i32>,
    watchers: &HostWatchers<'_>,
) -> Result<(), CoreError> {
    if state.sync_all_modules(order, modules)? == FlushOutcome::PeerClosed {
        return Ok(());
    }
    if !initial_frames.is_empty() {
        let (outcome, need_resync) = state.handle_guest_frames(initial_frames, modules)?;
        if outcome == FlushOutcome::PeerClosed {
            return Ok(());
        }
        if need_resync && state.sync_all_modules(order, modules)? == FlushOutcome::PeerClosed {
            return Ok(());
        }
    }

    let mut recv_buf = [0u8; 4096];
    loop {
        let mut slots = build_host_poll_list(state, module_watch_wds, watchers);
        if poll_fds(&mut slots.list, -1).map_err(|err| CoreError::io("poll host session", err))?
            == 0
        {
            continue;
        }
        if let Some(idx) = slots.signal_slot
            && slots.list[idx].revents != 0
        {
            if let Some(sig) = watchers.stop_signal {
                sig.drain();
            }
            return Ok(());
        }
        if let Some(idx) = slots.vm_dir_slot
            && slots.list[idx].revents != 0
            && let Some(watch) = watchers.vm_dir
            && watch
                .poll_gone()
                .map_err(|err| CoreError::io("read vm_dir inotify events", err))?
        {
            return Ok(());
        }
        if handle_host_conn_ready(state, order, modules, slots.list[0].revents, &mut recv_buf)?
            == FlushOutcome::PeerClosed
        {
            return Ok(());
        }
        if let Some(idx) = slots.dev_watcher_slot
            && slots.list[idx].revents != 0
            && let Some(w) = watchers.device
            && handle_device_watch_events(state, order, modules, w, module_watch_wds)?
                == FlushOutcome::PeerClosed
        {
            return Ok(());
        }
        if handle_host_devices_ready(
            state,
            order,
            modules,
            &slots.list[slots.dev_start..],
            &slots.polled_devices,
        )? == FlushOutcome::PeerClosed
        {
            return Ok(());
        }
    }
}
