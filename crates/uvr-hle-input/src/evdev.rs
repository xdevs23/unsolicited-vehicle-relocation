// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::error::InputError;
use crate::evdev_ioctl::{query_abs_info, query_device_id, query_key_state};
use crate::evdev_map::{
    ABS_X, ABS_Y, BTN_SOUTH, BTN_TOUCH, FaceButtonLayout, GamepadAxisBounds, INPUT_EVENT_BYTES,
    SYNCED_ABS_CODES, apply_abs_event, apply_key_bitmask, apply_raw_evdev_bytes,
};
pub(crate) use crate::evdev_map::{InputState, gamepad_state_from_input};

const O_NONBLOCK_LINUX: i32 = 0x0800;

pub(crate) fn sysfs_bitmask_has_bit(hex_words: &str, bit: usize) -> bool {
    let word_bits = usize::BITS as usize;
    let target_word = bit / word_bits;
    let target_offset = bit % word_bits;
    let words: Vec<&str> = hex_words.split_whitespace().collect();
    if target_word >= words.len() {
        return false;
    }
    let idx = words.len() - 1 - target_word;
    let Ok(val) = usize::from_str_radix(words[idx], 16) else {
        return false;
    };
    (val & (1usize << target_offset)) != 0
}

fn is_gamepad_sysfs_node(sysfs_root: &Path, event_name: &str) -> bool {
    let caps_dir = sysfs_root
        .join(event_name)
        .join("device")
        .join("capabilities");
    let Ok(key_mask) = fs::read_to_string(caps_dir.join("key")) else {
        return false;
    };
    let Ok(abs_mask) = fs::read_to_string(caps_dir.join("abs")) else {
        return false;
    };
    sysfs_bitmask_has_bit(&key_mask, usize::from(BTN_SOUTH))
        && !sysfs_bitmask_has_bit(&key_mask, usize::from(BTN_TOUCH))
        && sysfs_bitmask_has_bit(&abs_mask, usize::from(ABS_X))
        && sysfs_bitmask_has_bit(&abs_mask, usize::from(ABS_Y))
}

fn parse_event_index(name: &str) -> Option<u32> {
    let suffix = name.strip_prefix("event")?;
    if suffix.is_empty() {
        return None;
    }
    suffix.parse::<u32>().ok()
}

fn discover_gamepad_paths(dev_input: &Path, sysfs_input: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dev_input) else {
        return Vec::new();
    };
    let mut candidates: Vec<(u32, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(idx) = parse_event_index(&name) {
            candidates.push((idx, name, entry.path()));
        }
    }
    candidates.sort_by_key(|(idx, _, _)| *idx);
    candidates
        .into_iter()
        .filter_map(|(_, name, path)| is_gamepad_sysfs_node(sysfs_input, &name).then_some(path))
        .collect()
}

fn sync_device_state(
    fd: RawFd,
    layout: FaceButtonLayout,
    bounds: &mut GamepadAxisBounds,
    state: &mut InputState,
) {
    if let Ok(key_bits) = query_key_state(fd) {
        apply_key_bitmask(state, layout, &key_bits);
    }
    for code in SYNCED_ABS_CODES {
        if let Ok(info) = query_abs_info(fd, code) {
            bounds.update_axis(code, info.minimum, info.maximum);
            apply_abs_event(state, bounds, code, info.value);
        }
    }
}

struct EvdevSlotState {
    device: Option<File>,
    layout: FaceButtonLayout,
    bounds: GamepadAxisBounds,
    cached: InputState,
    reported_open_failures: HashSet<PathBuf>,
}

pub(crate) struct EvdevInputBackend {
    dev_input_dir: PathBuf,
    sysfs_input_dir: PathBuf,
    slot0: Mutex<EvdevSlotState>,
}

impl EvdevInputBackend {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_paths(
            PathBuf::from("/dev/input"),
            PathBuf::from("/sys/class/input"),
        )
    }

    #[must_use]
    pub(crate) fn with_paths(dev_input_dir: PathBuf, sysfs_input_dir: PathBuf) -> Self {
        Self {
            dev_input_dir,
            sysfs_input_dir,
            slot0: Mutex::new(EvdevSlotState {
                device: None,
                layout: FaceButtonLayout::Standard,
                bounds: GamepadAxisBounds::default(),
                cached: InputState::default(),
                reported_open_failures: HashSet::new(),
            }),
        }
    }

    fn ensure_open(&self, slot: &mut EvdevSlotState) {
        if slot.device.is_some() {
            return;
        }
        let paths = discover_gamepad_paths(&self.dev_input_dir, &self.sysfs_input_dir);
        slot.reported_open_failures
            .retain(|failed| paths.iter().any(|candidate| candidate == failed));
        for path in paths {
            match OpenOptions::new()
                .read(true)
                .custom_flags(O_NONBLOCK_LINUX)
                .open(&path)
            {
                Ok(file) => {
                    slot.reported_open_failures.retain(|failed| failed != &path);
                    slot.layout = query_device_id(file.as_raw_fd())
                        .map_or(FaceButtonLayout::Standard, |id| {
                            FaceButtonLayout::from_vendor_id(id.vendor)
                        });
                    slot.bounds = GamepadAxisBounds::default();
                    slot.cached = InputState::default();
                    sync_device_state(
                        file.as_raw_fd(),
                        slot.layout,
                        &mut slot.bounds,
                        &mut slot.cached,
                    );
                    slot.device = Some(file);
                    return;
                }
                Err(err) => {
                    if slot.reported_open_failures.insert(path.clone()) {
                        eprintln!("uvr-hle-input: failed to open {}: {err}", path.display());
                    }
                }
            }
        }
    }

    pub(crate) fn poll_state(&self, slot_index: u8) -> Result<Option<InputState>, InputError> {
        if slot_index != 0 {
            return Ok(None);
        }
        let Ok(mut slot) = self.slot0.lock() else {
            return Err(InputError::StatePoisoned);
        };
        self.ensure_open(&mut slot);
        let mut disconnect = false;
        let mut dropped = false;
        let EvdevSlotState {
            device,
            layout,
            bounds,
            cached,
            ..
        } = &mut *slot;
        if let Some(file) = device.as_mut() {
            let mut buf = [0u8; INPUT_EVENT_BYTES * 16];
            loop {
                match file.read(&mut buf) {
                    Ok(0) => {
                        disconnect = true;
                        break;
                    }
                    Ok(n) => {
                        if apply_raw_evdev_bytes(cached, bounds, *layout, &buf[..n]) {
                            dropped = true;
                        }
                        if n < buf.len() {
                            break;
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => {
                        disconnect = true;
                        break;
                    }
                }
            }
            if !disconnect && dropped {
                sync_device_state(file.as_raw_fd(), *layout, bounds, cached);
            }
        }
        if disconnect {
            slot.device = None;
            slot.layout = FaceButtonLayout::Standard;
            slot.bounds = GamepadAxisBounds::default();
            slot.cached = InputState::default();
            return Ok(None);
        }
        if slot.device.is_some() {
            Ok(Some(slot.cached))
        } else {
            Ok(None)
        }
    }
}
