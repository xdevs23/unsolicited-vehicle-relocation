// SPDX-License-Identifier: MIT
use std::collections::HashSet;
use std::fs;
use std::io;
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::path::Path;

use controller_core::sys::{
    ENOTDIR, O_CLOEXEC, O_NONBLOCK, O_RDONLY, O_RDWR, is_device_gone_error, open_fd, truncate_utf8,
};

use crate::ff_host::query_ff_capability;
use crate::protocol::{AbsAxisSpec, EvdevDescriptor, is_gamepad_device};
use crate::uapi::{
    ALLOWED_ABS_CODES, ALLOWED_KEY_CODES, EV_ABS, EV_FF, EV_KEY, MAX_DEVICE_NAME_BYTES,
    query_abs_bits, query_abs_state, query_ev_bits, query_input_id, query_key_bits, query_name,
};

pub(crate) enum EvdevAccess {
    ReadWrite(OwnedFd),
    ReadOnly(OwnedFd),
}

pub(crate) fn is_missing_path_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::NotFound || err.raw_os_error() == Some(ENOTDIR)
}

pub(crate) fn upgrade_to_rw_for_ff<F>(ro_fd: OwnedFd, reopen_rw: F) -> io::Result<EvdevAccess>
where
    F: FnOnce() -> io::Result<OwnedFd>,
{
    match reopen_rw() {
        Ok(writable_fd) => Ok(EvdevAccess::ReadWrite(writable_fd)),
        Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
            Ok(EvdevAccess::ReadOnly(ro_fd))
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn log_probe_error(
    logged_probe_errors: &mut HashSet<String>,
    node: &str,
    path: &Path,
    err: &io::Error,
) {
    if !is_missing_path_error(err) && logged_probe_errors.insert(node.to_owned()) {
        eprintln!("evdev: unable to probe {}: {err}", path.display());
    }
}

fn resolve_ff_access(
    ro_fd: OwnedFd,
    ev_bits: &std::collections::BTreeSet<u16>,
    node: &str,
    path: &Path,
    logged_probe_errors: &mut HashSet<String>,
) -> Option<(OwnedFd, Option<std::num::NonZeroU32>, bool)> {
    if !ev_bits.contains(&EV_FF) {
        return Some((ro_fd, None, false));
    }
    match query_ff_capability(ro_fd.as_fd()) {
        Ok(Some(max_effects)) => {
            match upgrade_to_rw_for_ff(ro_fd, || open_fd(path, O_RDWR | O_NONBLOCK | O_CLOEXEC, 0))
            {
                Ok(EvdevAccess::ReadWrite(writable_fd)) => {
                    Some((writable_fd, Some(max_effects), false))
                }
                Ok(EvdevAccess::ReadOnly(fallback_fd)) => Some((fallback_fd, None, false)),
                Err(err) => {
                    log_probe_error(logged_probe_errors, node, path, &err);
                    None
                }
            }
        }
        Ok(None) => Some((ro_fd, None, false)),
        Err(err) if is_device_gone_error(&err) => {
            log_probe_error(logged_probe_errors, node, path, &err);
            None
        }
        Err(err) => {
            log_probe_error(logged_probe_errors, node, path, &err);
            Some((ro_fd, None, true))
        }
    }
}

pub(crate) fn probe_evdev_node(
    input_dir: &Path,
    node: &str,
    logged_probe_errors: &mut HashSet<String>,
) -> Option<(OwnedFd, EvdevDescriptor)> {
    let path = input_dir.join(node);
    let ro_fd = match open_fd(&path, O_RDONLY | O_NONBLOCK | O_CLOEXEC, 0) {
        Ok(fd) => fd,
        Err(err) => {
            log_probe_error(logged_probe_errors, node, &path, &err);
            return None;
        }
    };
    let ev_bits = match query_ev_bits(ro_fd.as_raw_fd()) {
        Ok(bits) => bits,
        Err(err) => {
            log_probe_error(logged_probe_errors, node, &path, &err);
            return None;
        }
    };
    if !ev_bits.contains(&EV_KEY) || !ev_bits.contains(&EV_ABS) {
        return None;
    }
    let key_bits = match query_key_bits(ro_fd.as_raw_fd()) {
        Ok(bits) => bits,
        Err(err) => {
            log_probe_error(logged_probe_errors, node, &path, &err);
            return None;
        }
    };
    let abs_bits = match query_abs_bits(ro_fd.as_raw_fd()) {
        Ok(bits) => bits,
        Err(err) => {
            log_probe_error(logged_probe_errors, node, &path, &err);
            return None;
        }
    };
    if !is_gamepad_device(&key_bits, &abs_bits) {
        return None;
    }
    let input_id = match query_input_id(ro_fd.as_raw_fd()) {
        Ok(id) => id,
        Err(err) => {
            log_probe_error(logged_probe_errors, node, &path, &err);
            return None;
        }
    };
    let name = match query_name(ro_fd.as_raw_fd()) {
        Ok(name) if !name.is_empty() => name,
        Ok(_) => truncate_utf8(node, MAX_DEVICE_NAME_BYTES),
        Err(err) => {
            if !is_missing_path_error(&err) {
                eprintln!("evdev: failed to query name for {node}: {err}");
            }
            truncate_utf8(node, MAX_DEVICE_NAME_BYTES)
        }
    };
    let key_codes: Vec<u16> = ALLOWED_KEY_CODES
        .iter()
        .copied()
        .filter(|code| key_bits.contains(code))
        .collect();
    let mut abs_axes = Vec::new();
    for &code in &ALLOWED_ABS_CODES {
        if abs_bits.contains(&code) {
            let info = match query_abs_state(ro_fd.as_raw_fd(), code) {
                Ok(info) => info,
                Err(err) => {
                    log_probe_error(logged_probe_errors, node, &path, &err);
                    return None;
                }
            };
            abs_axes.push(AbsAxisSpec {
                code,
                value: info.value,
                minimum: info.minimum,
                maximum: info.maximum,
                fuzz: info.fuzz,
                flat: info.flat,
                resolution: info.resolution,
            });
        }
    }

    let (fd, ff_effects_max, ff_probe_failed) =
        resolve_ff_access(ro_fd, &ev_bits, node, &path, logged_probe_errors)?;
    if !ff_probe_failed {
        logged_probe_errors.retain(|n| n != node);
    }
    let descriptor = EvdevDescriptor {
        bustype: input_id.bustype,
        vendor: input_id.vendor,
        product: input_id.product,
        version: input_id.version,
        name,
        key_codes,
        abs_axes,
        ff_effects_max,
    };
    Some((fd, descriptor))
}

#[must_use]
pub(crate) fn parse_event_node_index(name: &str) -> Option<u32> {
    let suffix = name.strip_prefix("event")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    suffix.parse::<u32>().ok()
}

#[must_use]
pub(crate) fn resolve_physical_key(sys_root: &Path, node: &str) -> Option<String> {
    let base = sys_root.join("class/input").join(node);
    let parent_link = base.join("device/device");
    match fs::canonicalize(&parent_link) {
        Ok(path) => return Some(path.to_string_lossy().into_owned()),
        Err(err) if !is_missing_path_error(&err) => {
            eprintln!(
                "evdev: failed to resolve physical key {}: {err}",
                parent_link.display()
            );
        }
        Err(_) => {}
    }
    let device_link = base.join("device");
    match fs::canonicalize(&device_link) {
        Ok(path) => Some(path.to_string_lossy().into_owned()),
        Err(err) => {
            if !is_missing_path_error(&err) {
                eprintln!(
                    "evdev: failed to resolve physical key {}: {err}",
                    device_link.display()
                );
            }
            None
        }
    }
}
