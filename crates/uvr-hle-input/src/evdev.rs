// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::evdev_ff::{FfRumbleState, RumbleState};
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
    ff: FfRumbleState,
    reported_open_failures: HashSet<PathBuf>,
}

impl Drop for EvdevSlotState {
    fn drop(&mut self) {
        if let Some(file) = self.device.as_ref() {
            self.ff.remove(file.as_raw_fd());
        }
    }
}

fn is_device_gone_error(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(5 | 6 | 19))
}

fn open_evdev_device(path: &Path) -> io::Result<(File, bool)> {
    match OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(O_NONBLOCK_LINUX)
        .open(path)
    {
        Ok(file) => Ok((file, true)),
        Err(err) if err.kind() == io::ErrorKind::PermissionDenied => OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK_LINUX)
            .open(path)
            .map(|file| (file, false)),
        Err(err) => Err(err),
    }
}

type DirNodeStamp = Option<(u64, i64, i64)>;
type InputDirStamp = (DirNodeStamp, DirNodeStamp);

fn dir_node_stamp(path: &Path) -> DirNodeStamp {
    let meta = fs::metadata(path).ok()?;
    Some((meta.ino(), meta.mtime(), meta.mtime_nsec()))
}

pub(crate) struct EvdevInputBackend {
    dev_input_dir: PathBuf,
    sysfs_input_dir: PathBuf,
    last_scan_stamp: Option<InputDirStamp>,
    slot0: EvdevSlotState,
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
            last_scan_stamp: None,
            slot0: EvdevSlotState {
                device: None,
                layout: FaceButtonLayout::Standard,
                bounds: GamepadAxisBounds::default(),
                cached: InputState::default(),
                ff: FfRumbleState::default(),
                reported_open_failures: HashSet::new(),
            },
        }
    }

    pub(crate) fn paths(&self) -> (PathBuf, PathBuf) {
        (self.dev_input_dir.clone(), self.sysfs_input_dir.clone())
    }

    fn current_dir_stamp(&self) -> InputDirStamp {
        (
            dir_node_stamp(&self.dev_input_dir),
            dir_node_stamp(&self.sysfs_input_dir),
        )
    }

    fn ensure_open(&mut self) {
        if self.slot0.device.is_some() {
            return;
        }
        let stamp = self.current_dir_stamp();
        if self.last_scan_stamp == Some(stamp) {
            return;
        }
        self.last_scan_stamp = Some(stamp);
        let paths = discover_gamepad_paths(&self.dev_input_dir, &self.sysfs_input_dir);
        self.slot0
            .reported_open_failures
            .retain(|failed| paths.iter().any(|candidate| candidate == failed));
        for path in paths {
            match open_evdev_device(&path) {
                Ok((file, writable)) => {
                    self.slot0
                        .reported_open_failures
                        .retain(|failed| failed != &path);
                    self.slot0.layout = query_device_id(file.as_raw_fd())
                        .map_or(FaceButtonLayout::Standard, |id| {
                            FaceButtonLayout::from_vendor_id(id.vendor)
                        });
                    self.slot0.bounds = GamepadAxisBounds::default();
                    self.slot0.cached = InputState::default();
                    self.slot0.ff.on_open(file.as_raw_fd(), writable);
                    sync_device_state(
                        file.as_raw_fd(),
                        self.slot0.layout,
                        &mut self.slot0.bounds,
                        &mut self.slot0.cached,
                    );
                    self.slot0.device = Some(file);
                    return;
                }
                Err(err) => {
                    if self.slot0.reported_open_failures.insert(path.clone()) {
                        eprintln!("uvr-hle-input: failed to open {}: {err}", path.display());
                    }
                }
            }
        }
    }

    fn reset_disconnected_slot(&mut self) {
        if let Some(fd) = self.slot0.device.as_ref().map(AsRawFd::as_raw_fd) {
            self.slot0.ff.remove(fd);
        }
        self.slot0.device = None;
        self.slot0.layout = FaceButtonLayout::Standard;
        self.slot0.bounds = GamepadAxisBounds::default();
        self.slot0.cached = InputState::default();
        self.last_scan_stamp = None;
    }

    pub(crate) fn supports_rumble(&mut self) -> bool {
        self.ensure_open();
        self.slot0.ff.supports_rumble()
    }

    pub(crate) fn set_rumble(&mut self, state: RumbleState) {
        self.ensure_open();
        let gone = {
            let EvdevSlotState { device, ff, .. } = &mut self.slot0;
            match ff.apply(device.as_mut(), state) {
                Ok(()) => false,
                Err(err) if is_device_gone_error(&err) => true,
                Err(err) => {
                    eprintln!("uvr-hle-input: rumble update failed: {err}");
                    false
                }
            }
        };
        if gone {
            self.reset_disconnected_slot();
        }
    }

    pub(crate) fn last_rumble(&self) -> RumbleState {
        self.slot0.ff.last_state()
    }

    pub(crate) fn poll_state(&mut self, slot_index: u8) -> Option<InputState> {
        if slot_index != 0 {
            return None;
        }
        self.ensure_open();
        self.poll_open_state(slot_index)
    }

    pub(crate) fn poll_open_state(&mut self, slot_index: u8) -> Option<InputState> {
        if slot_index != 0 {
            return None;
        }
        let mut disconnect = false;
        let mut dropped = false;
        let EvdevSlotState {
            device,
            layout,
            bounds,
            cached,
            ..
        } = &mut self.slot0;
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
            self.reset_disconnected_slot();
            return None;
        }
        self.slot0.device.is_some().then_some(self.slot0.cached)
    }
}
