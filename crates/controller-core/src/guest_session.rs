// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};

use crate::error::{CoreError, ProtocolError};
use crate::host_session::{FlushOutcome, OutboundBuffer};
use crate::module::GuestModule;
use crate::protocol::{Frame, FrameDecoder, PROTOCOL_VERSION, TOKEN_LENGTH};
use crate::sys::{
    POLLERR, POLLHUP, POLLIN, POLLNVAL, POLLOUT, PollFd, SignalWatcher, is_disconnect_error,
    poll_fds, recv_nonblocking, set_nonblocking,
};

struct TrackedGuestDevice {
    module_idx: usize,
    fd: Option<RawFd>,
}

fn cleanup_guest_devices(
    devices: &mut BTreeMap<u32, TrackedGuestDevice>,
    modules: &mut [Box<dyn GuestModule>],
) {
    let ids: Vec<u32> = devices.keys().copied().collect();
    for device_id in ids {
        if let Some(tracked) = devices.remove(&device_id) {
            modules[tracked.module_idx].remove_device(device_id);
        }
    }
}

pub fn serve_guest_session(
    conn: &OwnedFd,
    token: &[u8; TOKEN_LENGTH],
    modules: &mut [Box<dyn GuestModule>],
    stop_signal: Option<&SignalWatcher>,
    max_outbound_bytes: usize,
) -> Result<(), CoreError> {
    set_nonblocking(conn.as_raw_fd(), true)
        .map_err(|err| CoreError::io("set guest conn nonblocking", err))?;

    let mut available: HashMap<&'static str, usize> = HashMap::new();
    let mut available_ids: Vec<String> = Vec::new();
    for (idx, module) in modules.iter().enumerate() {
        if module.is_available() {
            if available.insert(module.id(), idx).is_some() {
                eprintln!("controller-core: duplicate guest module '{}'", module.id());
            } else {
                available_ids.push(module.id().to_owned());
            }
        }
    }

    let mut outbound = OutboundBuffer::new(max_outbound_bytes);
    let mut decoder = FrameDecoder::new();
    let mut devices: BTreeMap<u32, TrackedGuestDevice> = BTreeMap::new();

    let hello = Frame::Hello {
        version: PROTOCOL_VERSION,
        token: *token,
    };
    if outbound.enqueue_frame(&hello, conn.as_raw_fd())? == FlushOutcome::PeerClosed {
        return Ok(());
    }
    let caps = Frame::Capabilities {
        module_ids: available_ids,
    };
    if outbound.enqueue_frame(&caps, conn.as_raw_fd())? == FlushOutcome::PeerClosed {
        return Ok(());
    }

    let result = run_guest_loop(
        conn,
        &available,
        modules,
        &mut outbound,
        &mut decoder,
        &mut devices,
        stop_signal,
    );
    cleanup_guest_devices(&mut devices, modules);
    result
}

fn handle_host_frames(
    conn_fd: RawFd,
    frames: Vec<Frame>,
    available: &HashMap<&'static str, usize>,
    modules: &mut [Box<dyn GuestModule>],
    outbound: &mut OutboundBuffer,
    devices: &mut BTreeMap<u32, TrackedGuestDevice>,
    backpressured: &mut HashSet<u32>,
) -> Result<FlushOutcome, CoreError> {
    for frame in frames {
        match frame {
            Frame::DeviceAdd {
                device_id,
                module_id,
                descriptor,
            } => {
                if let Some(previous) = devices.remove(&device_id) {
                    modules[previous.module_idx].remove_device(device_id);
                    backpressured.retain(|&id| id != device_id);
                }
                let Some(&module_idx) = available.get(module_id.as_str()) else {
                    eprintln!(
                        "controller-core: guest module '{module_id}' unavailable; rejecting device {device_id}"
                    );
                    if outbound.enqueue_frame(&Frame::DeviceRejected { device_id }, conn_fd)?
                        == FlushOutcome::PeerClosed
                    {
                        return Ok(FlushOutcome::PeerClosed);
                    }
                    continue;
                };
                match modules[module_idx].add_device(device_id, &descriptor) {
                    Ok(fd) => {
                        devices.extend(std::iter::once((
                            device_id,
                            TrackedGuestDevice { module_idx, fd },
                        )));
                    }
                    Err(err) => {
                        eprintln!(
                            "controller-core: failed to add device {device_id} via '{module_id}': {err}"
                        );
                        if outbound.enqueue_frame(&Frame::DeviceRejected { device_id }, conn_fd)?
                            == FlushOutcome::PeerClosed
                        {
                            return Ok(FlushOutcome::PeerClosed);
                        }
                    }
                }
            }
            Frame::HostToGuest { device_id, payload } => {
                if let Some(module_idx) = devices.get(&device_id).map(|t| t.module_idx)
                    && let Err(err) = modules[module_idx].on_host_payload(device_id, &payload)
                {
                    eprintln!("controller-core: host payload failed for device {device_id}: {err}");
                    if let Some(removed) = devices.remove(&device_id) {
                        modules[removed.module_idx].remove_device(device_id);
                        backpressured.retain(|&id| id != device_id);
                    }
                    if outbound.enqueue_frame(&Frame::DeviceRejected { device_id }, conn_fd)?
                        == FlushOutcome::PeerClosed
                    {
                        return Ok(FlushOutcome::PeerClosed);
                    }
                }
            }
            Frame::DeviceRemove { device_id } => {
                if let Some(removed) = devices.remove(&device_id) {
                    modules[removed.module_idx].remove_device(device_id);
                    backpressured.retain(|&id| id != device_id);
                }
            }
            other => {
                return Err(CoreError::Protocol(ProtocolError::UnexpectedMessage(
                    other.message_type() as u8,
                )));
            }
        }
    }
    Ok(FlushOutcome::Open)
}

fn handle_guest_devices_ready(
    conn_fd: RawFd,
    ready_fds: &[PollFd],
    polled_devices: &[(u32, usize)],
    modules: &mut [Box<dyn GuestModule>],
    outbound: &mut OutboundBuffer,
    devices: &mut BTreeMap<u32, TrackedGuestDevice>,
    backpressured: &mut HashSet<u32>,
) -> Result<FlushOutcome, CoreError> {
    for (offset, &(device_id, module_idx)) in polled_devices.iter().enumerate() {
        if ready_fds[offset].revents == 0 || !devices.contains_key(&device_id) {
            continue;
        }
        match modules[module_idx].on_readable(device_id) {
            Ok(payloads) => {
                for payload in payloads {
                    let frame = Frame::GuestToHost { device_id, payload };
                    match outbound.enqueue_frame(&frame, conn_fd) {
                        Ok(FlushOutcome::PeerClosed) => return Ok(FlushOutcome::PeerClosed),
                        Ok(FlushOutcome::Open) => {
                            backpressured.retain(|&id| id != device_id);
                        }
                        Err(CoreError::OutboundBufferFull) => {
                            if backpressured.insert(device_id) {
                                eprintln!(
                                    "controller-core: outbound buffer full; dropping guest notification for device {device_id}"
                                );
                            }
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            Err(err) => {
                eprintln!("controller-core: guest device {device_id} failed: {err}");
                if let Some(removed) = devices.remove(&device_id) {
                    modules[removed.module_idx].remove_device(device_id);
                    backpressured.retain(|&id| id != device_id);
                }
                if outbound.enqueue_frame(&Frame::DeviceRejected { device_id }, conn_fd)?
                    == FlushOutcome::PeerClosed
                {
                    return Ok(FlushOutcome::PeerClosed);
                }
            }
        }
    }
    Ok(FlushOutcome::Open)
}

fn run_guest_loop(
    conn: &OwnedFd,
    available: &HashMap<&'static str, usize>,
    modules: &mut [Box<dyn GuestModule>],
    outbound: &mut OutboundBuffer,
    decoder: &mut FrameDecoder,
    devices: &mut BTreeMap<u32, TrackedGuestDevice>,
    stop_signal: Option<&SignalWatcher>,
) -> Result<(), CoreError> {
    let mut recv_buf = [0u8; 4096];
    let mut backpressured: HashSet<u32> = HashSet::new();

    loop {
        let mut poll_list = Vec::with_capacity(2 + devices.len());
        let conn_interest = if outbound.is_empty() {
            POLLIN
        } else {
            POLLIN | POLLOUT
        };
        poll_list.push(PollFd {
            fd: conn.as_raw_fd(),
            events: conn_interest,
            revents: 0,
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
        let dev_start = poll_list.len();
        let mut polled_devices: Vec<(u32, usize)> = Vec::new();
        for (&device_id, tracked) in devices.iter() {
            if let Some(fd) = tracked.fd {
                poll_list.push(PollFd {
                    fd,
                    events: POLLIN,
                    revents: 0,
                });
                polled_devices.push((device_id, tracked.module_idx));
            }
        }

        if poll_fds(&mut poll_list, -1).map_err(|err| CoreError::io("poll guest session", err))?
            == 0
        {
            continue;
        }
        if let Some(idx) = signal_slot
            && poll_list[idx].revents != 0
        {
            if let Some(sig) = stop_signal {
                sig.drain();
            }
            return Ok(());
        }

        let ready_flags = poll_list[0].revents;
        if (ready_flags & POLLOUT) != 0
            && outbound.flush(conn.as_raw_fd())? == FlushOutcome::PeerClosed
        {
            return Ok(());
        }
        if (ready_flags & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0 {
            match recv_nonblocking(conn.as_raw_fd(), &mut recv_buf) {
                Ok(0) => {
                    if decoder.has_partial_frame() {
                        return Err(CoreError::Protocol(ProtocolError::UnexpectedEof));
                    }
                    return Ok(());
                }
                Ok(count) => {
                    let frames = decoder.feed(&recv_buf[..count])?;
                    if handle_host_frames(
                        conn.as_raw_fd(),
                        frames,
                        available,
                        modules,
                        outbound,
                        devices,
                        &mut backpressured,
                    )? == FlushOutcome::PeerClosed
                    {
                        return Ok(());
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
                Err(err) if is_disconnect_error(&err) => return Ok(()),
                Err(err) => return Err(CoreError::io("recv from host", err)),
            }
        }

        if handle_guest_devices_ready(
            conn.as_raw_fd(),
            &poll_list[dev_start..],
            &polled_devices,
            modules,
            outbound,
            devices,
            &mut backpressured,
        )? == FlushOutcome::PeerClosed
        {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};
    use std::os::fd::{AsRawFd, OwnedFd, RawFd};
    use std::os::unix::net::UnixStream;

    use super::{TrackedGuestDevice, handle_guest_devices_ready};
    use crate::error::ModuleError;
    use crate::host_session::{FlushOutcome, OutboundBuffer};
    use crate::module::GuestModule;
    use crate::sys::{POLLIN, PollFd, set_nonblocking};

    struct FloodGuestModule {
        payload_size: usize,
    }

    impl GuestModule for FloodGuestModule {
        fn id(&self) -> &'static str {
            "flood"
        }

        fn is_available(&self) -> bool {
            true
        }

        fn add_device(
            &mut self,
            _device_id: u32,
            _descriptor: &[u8],
        ) -> Result<Option<RawFd>, ModuleError> {
            Ok(None)
        }

        fn on_host_payload(&mut self, _device_id: u32, _payload: &[u8]) -> Result<(), ModuleError> {
            Ok(())
        }

        fn on_readable(&mut self, _device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError> {
            Ok(vec![vec![0xAA; self.payload_size]])
        }

        fn remove_device(&mut self, _device_id: u32) {}
    }

    #[test]
    fn outbound_buffer_full_drops_guest_notification_without_closing_session() {
        let Ok((left, right)) = UnixStream::pair() else {
            panic!("socketpair failed");
        };
        let conn = OwnedFd::from(left);
        let peer = OwnedFd::from(right);
        assert!(set_nonblocking(conn.as_raw_fd(), true).is_ok());

        let mut modules: Vec<Box<dyn GuestModule>> =
            vec![Box::new(FloodGuestModule { payload_size: 128 })];
        let mut outbound = OutboundBuffer::new(32);
        let mut devices = BTreeMap::from([(
            1,
            TrackedGuestDevice {
                module_idx: 0,
                fd: None,
            },
        )]);
        let mut backpressured = HashSet::new();
        let ready = [PollFd {
            fd: -1,
            events: POLLIN,
            revents: POLLIN,
        }];
        let polled = [(1u32, 0usize)];

        let outcome = handle_guest_devices_ready(
            conn.as_raw_fd(),
            &ready,
            &polled,
            &mut modules,
            &mut outbound,
            &mut devices,
            &mut backpressured,
        );
        assert!(matches!(outcome, Ok(FlushOutcome::Open)));
        assert!(devices.contains_key(&1));
        assert!(backpressured.contains(&1));
        drop(peer);
    }
}
