// SPDX-License-Identifier: MIT
use std::collections::BTreeMap;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};

use controller_core::sys::{O_CLOEXEC, O_NONBLOCK, O_WRONLY, open_fd, write_fd};
use controller_core::{GuestConfig, GuestModule, ModuleError};

use crate::host::MODULE_ID;
use crate::protocol::{EvdevDescriptor, decode_descriptor, decode_events, validate_descriptor};
use crate::uapi::{
    EV_ABS, EV_KEY, EV_SYN, InputAbsInfo, InputId, UINPUT_MAX_NAME_SIZE, UinputAbsSetup,
    UinputSetup, encode_input_event_bytes, setup_uinput_abs, setup_uinput_dev, uinput_dev_create,
    uinput_dev_destroy, uinput_set_absbit, uinput_set_evbit, uinput_set_keybit,
};

struct VirtualUinputDevice {
    fd: OwnedFd,
}

impl VirtualUinputDevice {
    fn open_and_create(uinput_path: &Path, desc: &EvdevDescriptor) -> Result<Self, ModuleError> {
        validate_descriptor(desc)?;
        let fd = open_fd(uinput_path, O_WRONLY | O_NONBLOCK | O_CLOEXEC, 0)
            .map_err(|err| ModuleError::io("open uinput", err))?;
        let raw_fd = fd.as_raw_fd();

        for ev_type in [EV_SYN, EV_KEY, EV_ABS] {
            uinput_set_evbit(raw_fd, ev_type)
                .map_err(|err| ModuleError::io("UI_SET_EVBIT", err))?;
        }
        for &key_code in &desc.key_codes {
            uinput_set_keybit(raw_fd, key_code)
                .map_err(|err| ModuleError::io("UI_SET_KEYBIT", err))?;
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
            setup_uinput_abs(raw_fd, &mut setup)
                .map_err(|err| ModuleError::io("UI_ABS_SETUP", err))?;
        }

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
            ff_effects_max: 0,
        };
        setup_uinput_dev(raw_fd, &mut dev_setup)
            .map_err(|err| ModuleError::io("UI_DEV_SETUP", err))?;
        uinput_dev_create(raw_fd).map_err(|err| ModuleError::io("UI_DEV_CREATE", err))?;
        Ok(Self { fd })
    }

    fn emit(&self, ev_type: u16, code: u16, value: i32) -> Result<(), ModuleError> {
        let bytes = encode_input_event_bytes(ev_type, code, value);
        let written = write_fd(self.fd.as_raw_fd(), &bytes)
            .map_err(|err| ModuleError::io("write uinput event", err))?;
        if written != bytes.len() {
            return Err(ModuleError::io(
                "write uinput event",
                io::Error::new(io::ErrorKind::WriteZero, "short write to uinput"),
            ));
        }
        Ok(())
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
        let replaced = self.devices.insert(device_id, device);
        drop(replaced);
        Ok(None)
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

    fn on_readable(&mut self, _device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError> {
        Ok(Vec::new())
    }

    fn remove_device(&mut self, device_id: u32) {
        let removed = self.devices.remove(&device_id);
        drop(removed);
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::os::fd::{AsRawFd, OwnedFd};

    use controller_core::sys::{read_fd, set_nonblocking};
    use controller_core::{GuestConfig, GuestModule};

    use super::{EvdevGuestModule, VirtualUinputDevice};
    use crate::protocol::{EvdevEvent, encode_events};
    use crate::uapi::{
        ABS_X, BTN_EAST, BTN_SOUTH, EV_ABS, EV_KEY, EV_SYN, SYN_REPORT, decode_input_event_bytes,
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
        let replaced = guest
            .devices
            .insert(7, VirtualUinputDevice { fd: write_end });
        drop(replaced);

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

        let mut raw_out = [0u8; 24 * 4];
        assert_eq!(
            read_fd(read_end.as_raw_fd(), &mut raw_out).ok(),
            Some(24 * 4)
        );
        for (idx, expected) in batch.iter().enumerate() {
            let chunk = <[u8; 24]>::try_from(&raw_out[idx * 24..(idx + 1) * 24]);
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
}
