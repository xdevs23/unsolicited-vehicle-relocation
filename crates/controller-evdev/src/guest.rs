// SPDX-License-Identifier: MIT
use std::collections::BTreeMap;
use std::io;
use std::num::NonZeroU32;
use std::os::fd::{AsFd, AsRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};

use controller_core::sys::{O_CLOEXEC, O_NONBLOCK, O_RDWR, O_WRONLY, open_fd, read_fd};
use controller_core::{GuestConfig, GuestModule, ModuleError};

use crate::ff_guest::{FdUinputFfIo, handle_uinput_event, uinput_set_ffbit};
use crate::host::MODULE_ID;
use crate::protocol::{
    EvdevDescriptor, decode_descriptor, decode_events, encode_guest_msg, validate_descriptor,
};
use crate::uapi::{
    EV_ABS, EV_FF, EV_KEY, EV_SYN, FF_RUMBLE, INPUT_EVENT_SIZE, InputAbsInfo, InputId,
    UINPUT_MAX_NAME_SIZE, UinputAbsSetup, UinputSetup, decode_input_event_bytes, setup_uinput_abs,
    setup_uinput_dev, uinput_dev_create, uinput_dev_destroy, uinput_set_absbit, uinput_set_evbit,
    uinput_set_keybit, write_input_event,
};

const UINPUT_READ_MAX_EVENTS: usize = 16;
const UINPUT_READ_BATCH: usize = INPUT_EVENT_SIZE * UINPUT_READ_MAX_EVENTS;

struct VirtualUinputDevice {
    fd: OwnedFd,
    ff_effects_max: Option<NonZeroU32>,
}

fn configure_base_uinput(raw_fd: RawFd, desc: &EvdevDescriptor) -> Result<(), ModuleError> {
    for ev_type in [EV_SYN, EV_KEY, EV_ABS] {
        uinput_set_evbit(raw_fd, ev_type).map_err(|err| ModuleError::io("UI_SET_EVBIT", err))?;
    }
    for &key_code in &desc.key_codes {
        uinput_set_keybit(raw_fd, key_code).map_err(|err| ModuleError::io("UI_SET_KEYBIT", err))?;
    }
    for axis in &desc.abs_axes {
        uinput_set_absbit(raw_fd, axis.code)
            .map_err(|err| ModuleError::io("UI_SET_ABSBIT", err))?;
        let mut setup = UinputAbsSetup {
            code: axis.code,
            absinfo: InputAbsInfo {
                value: axis.value,
                minimum: axis.minimum,
                maximum: axis.maximum,
                fuzz: axis.fuzz,
                flat: axis.flat,
                resolution: axis.resolution,
            },
        };
        setup_uinput_abs(raw_fd, &mut setup).map_err(|err| ModuleError::io("UI_ABS_SETUP", err))?;
    }
    Ok(())
}

fn finalize_uinput_device(
    fd: OwnedFd,
    desc: &EvdevDescriptor,
    ff_effects_max: Option<NonZeroU32>,
) -> Result<VirtualUinputDevice, ModuleError> {
    let raw_fd = fd.as_raw_fd();
    let mut name_buf = [0u8; UINPUT_MAX_NAME_SIZE];
    let name_bytes = desc.name.as_bytes();
    name_buf[..name_bytes.len()].copy_from_slice(name_bytes);
    let mut dev_setup = UinputSetup {
        id: InputId {
            bustype: desc.bustype,
            vendor: desc.vendor,
            product: desc.product,
            version: desc.version,
        },
        name: name_buf,
        ff_effects_max: ff_effects_max.map_or(0, NonZeroU32::get),
    };
    setup_uinput_dev(raw_fd, &mut dev_setup).map_err(|err| ModuleError::io("UI_DEV_SETUP", err))?;
    uinput_dev_create(raw_fd).map_err(|err| ModuleError::io("UI_DEV_CREATE", err))?;
    Ok(VirtualUinputDevice { fd, ff_effects_max })
}

impl VirtualUinputDevice {
    fn open_and_create(uinput_path: &Path, desc: &EvdevDescriptor) -> Result<Self, ModuleError> {
        validate_descriptor(desc)?;
        let (fd, requested_ff) = if desc.ff_effects_max.is_some() {
            match open_fd(uinput_path, O_RDWR | O_NONBLOCK | O_CLOEXEC, 0) {
                Ok(fd) => (fd, desc.ff_effects_max),
                Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
                    eprintln!(
                        "evdev: unable to open {} read-write ({err}); continuing without force feedback",
                        uinput_path.display()
                    );
                    let fd = open_fd(uinput_path, O_WRONLY | O_NONBLOCK | O_CLOEXEC, 0)
                        .map_err(|open_err| ModuleError::io("open uinput", open_err))?;
                    (fd, None)
                }
                Err(err) => return Err(ModuleError::io("open uinput", err)),
            }
        } else {
            let fd = open_fd(uinput_path, O_WRONLY | O_NONBLOCK | O_CLOEXEC, 0)
                .map_err(|err| ModuleError::io("open uinput", err))?;
            (fd, None)
        };

        configure_base_uinput(fd.as_raw_fd(), desc)?;
        if let Some(max) = requested_ff {
            let ff_result = uinput_set_evbit(fd.as_raw_fd(), EV_FF)
                .and_then(|()| uinput_set_ffbit(fd.as_fd(), FF_RUMBLE));
            if let Err(err) = ff_result {
                eprintln!(
                    "evdev: uinput force feedback setup failed ({err}); continuing without force feedback"
                );
                drop(fd);
                let fallback_fd = open_fd(uinput_path, O_WRONLY | O_NONBLOCK | O_CLOEXEC, 0)
                    .map_err(|open_err| ModuleError::io("open uinput", open_err))?;
                configure_base_uinput(fallback_fd.as_raw_fd(), desc)?;
                return finalize_uinput_device(fallback_fd, desc, None);
            }
            return finalize_uinput_device(fd, desc, Some(max));
        }

        finalize_uinput_device(fd, desc, None)
    }

    fn emit(&self, ev_type: u16, code: u16, value: i32) -> Result<(), ModuleError> {
        write_input_event(self.fd.as_fd(), ev_type, code, value)
            .map_err(|err| ModuleError::io("write uinput event", err))
    }
}

impl Drop for VirtualUinputDevice {
    fn drop(&mut self) {
        if let Err(err) = uinput_dev_destroy(self.fd.as_raw_fd()) {
            eprintln!("evdev: UI_DEV_DESTROY failed: {err}");
        }
    }
}

pub struct EvdevGuestModule {
    uinput_path: PathBuf,
    devices: BTreeMap<u32, VirtualUinputDevice>,
}

impl EvdevGuestModule {
    #[must_use]
    pub fn new(cfg: &GuestConfig) -> Self {
        Self {
            uinput_path: cfg.dev_root.join("uinput"),
            devices: BTreeMap::new(),
        }
    }
}

impl GuestModule for EvdevGuestModule {
    fn id(&self) -> &'static str {
        MODULE_ID
    }

    fn is_available(&self) -> bool {
        open_fd(&self.uinput_path, O_WRONLY | O_NONBLOCK | O_CLOEXEC, 0).is_ok()
    }

    fn add_device(
        &mut self,
        device_id: u32,
        descriptor: &[u8],
    ) -> Result<Option<RawFd>, ModuleError> {
        let desc = decode_descriptor(descriptor)?;
        let device = VirtualUinputDevice::open_and_create(&self.uinput_path, &desc)?;
        let poll_fd = device.ff_effects_max.map(|_| device.fd.as_raw_fd());
        if let Some(previous) = self.devices.insert(device_id, device) {
            drop(previous);
        }
        Ok(poll_fd)
    }

    fn on_host_payload(&mut self, device_id: u32, payload: &[u8]) -> Result<(), ModuleError> {
        let Some(device) = self.devices.get(&device_id) else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        let events = decode_events(payload)?;
        for event in events {
            device.emit(event.ev_type, event.code, event.value)?;
        }
        Ok(())
    }

    fn on_readable(&mut self, device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError> {
        let Some(device) = self.devices.get(&device_id) else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        let Some(ff_effects_max) = device.ff_effects_max else {
            return Err(ModuleError::UnsupportedDevice);
        };
        let mut buf = [0u8; UINPUT_READ_BATCH];
        let count = match read_fd(device.fd.as_raw_fd(), &mut buf) {
            Ok(0) => {
                return Err(ModuleError::io(
                    "read uinput",
                    io::Error::from(io::ErrorKind::UnexpectedEof),
                ));
            }
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(Vec::new()),
            Err(err) => return Err(ModuleError::io("read uinput", err)),
        };
        if !count.is_multiple_of(INPUT_EVENT_SIZE) {
            return Err(ModuleError::InvalidPayload("truncated uinput event"));
        }
        let mut ff_io = FdUinputFfIo(device.fd.as_fd());
        let mut payloads = Vec::new();
        for chunk in buf[..count].as_chunks::<INPUT_EVENT_SIZE>().0 {
            let (ev_type, code, value) = decode_input_event_bytes(chunk);
            if let Some(msg) =
                handle_uinput_event(&mut ff_io, ff_effects_max, ev_type, code, value)?
            {
                payloads.push(encode_guest_msg(msg));
            }
        }
        Ok(payloads)
    }

    fn remove_device(&mut self, device_id: u32) {
        if let Some(removed) = self.devices.remove(&device_id) {
            drop(removed);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::num::NonZeroU32;
    use std::os::fd::{AsRawFd, OwnedFd};

    use controller_core::sys::{read_fd, set_nonblocking, write_all_fd};
    use controller_core::{GuestConfig, GuestModule, ModuleError};

    use super::{EvdevGuestModule, VirtualUinputDevice};
    use crate::protocol::{EffectId, EvdevEvent, EvdevGuestMsg, decode_guest_msg, encode_events};
    use crate::uapi::{
        ABS_X, BTN_EAST, BTN_SOUTH, EV_ABS, EV_FF, EV_KEY, EV_SYN, INPUT_EVENT_SIZE, SYN_REPORT,
        decode_input_event_bytes, encode_input_event_bytes,
    };

    fn pipe_nonblocking() -> io::Result<(OwnedFd, OwnedFd)> {
        let (read_end, write_end) = io::pipe()?;
        let read_fd = OwnedFd::from(read_end);
        let write_fd = OwnedFd::from(write_end);
        set_nonblocking(read_fd.as_raw_fd(), true)?;
        set_nonblocking(write_fd.as_raw_fd(), true)?;
        Ok((read_fd, write_fd))
    }

    #[test]
    fn guest_emits_encoded_input_events_to_uinput_fd() {
        let pipe = pipe_nonblocking();
        assert!(pipe.is_ok());
        let Ok((read_end, write_end)) = pipe else {
            return;
        };

        let mut guest = EvdevGuestModule::new(&GuestConfig::default());
        if let Some(replaced) = guest.devices.insert(
            7,
            VirtualUinputDevice {
                fd: write_end,
                ff_effects_max: None,
            },
        ) {
            drop(replaced);
        }

        let batch = vec![
            EvdevEvent {
                ev_type: EV_KEY,
                code: BTN_SOUTH,
                value: 0,
            },
            EvdevEvent {
                ev_type: EV_KEY,
                code: BTN_EAST,
                value: 1,
            },
            EvdevEvent {
                ev_type: EV_ABS,
                code: ABS_X,
                value: -500,
            },
            EvdevEvent {
                ev_type: EV_SYN,
                code: SYN_REPORT,
                value: 0,
            },
        ];
        let encoded = encode_events(&batch);
        assert!(encoded.is_ok());
        if let Ok(bytes) = encoded {
            assert!(guest.on_host_payload(7, &bytes).is_ok());
        }

        let mut raw_out = [0u8; INPUT_EVENT_SIZE * 4];
        assert_eq!(
            read_fd(read_end.as_raw_fd(), &mut raw_out).ok(),
            Some(INPUT_EVENT_SIZE * 4)
        );
        for (idx, expected) in batch.iter().enumerate() {
            let chunk = <[u8; INPUT_EVENT_SIZE]>::try_from(
                &raw_out[idx * INPUT_EVENT_SIZE..(idx + 1) * INPUT_EVENT_SIZE],
            );
            assert!(chunk.is_ok());
            if let Ok(bytes) = chunk {
                assert_eq!(
                    decode_input_event_bytes(&bytes),
                    (expected.ev_type, expected.code, expected.value)
                );
            }
        }
        guest.remove_device(7);
    }

    #[test]
    fn guest_on_readable_decodes_bounded_batch_and_rejects_truncation() {
        let pipe = pipe_nonblocking();
        assert!(pipe.is_ok());
        let Ok((read_end, write_end)) = pipe else {
            return;
        };

        let mut guest = EvdevGuestModule::new(&GuestConfig::default());
        let max_effects = NonZeroU32::new(8);
        assert!(max_effects.is_some());
        if let Some(replaced) = guest.devices.insert(
            9,
            VirtualUinputDevice {
                fd: read_end,
                ff_effects_max: max_effects,
            },
        ) {
            drop(replaced);
        }

        let mut raw = Vec::new();
        for idx in 0u16..20 {
            raw.extend_from_slice(&encode_input_event_bytes(EV_FF, idx % 4, 2));
        }
        assert!(write_all_fd(write_end.as_raw_fd(), &raw).is_ok());

        let first = guest.on_readable(9);
        assert!(first.is_ok());
        if let Ok(payloads) = first {
            assert_eq!(payloads.len(), super::UINPUT_READ_MAX_EVENTS);
            let id = EffectId::new(0);
            assert!(id.is_some());
            if let Some(effect_id) = id {
                assert_eq!(
                    decode_guest_msg(&payloads[0]).ok(),
                    Some(EvdevGuestMsg::Play {
                        guest_effect_id: effect_id,
                        repeat: 2,
                    })
                );
            }
        }

        let second = guest.on_readable(9);
        assert!(second.is_ok());
        if let Ok(payloads) = second {
            assert_eq!(payloads.len(), 4);
        }

        assert!(write_all_fd(write_end.as_raw_fd(), &[0u8; 7]).is_ok());
        assert!(matches!(
            guest.on_readable(9),
            Err(ModuleError::InvalidPayload("truncated uinput event"))
        ));
        guest.remove_device(9);
    }
}
