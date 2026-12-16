// SPDX-License-Identifier: MIT
use std::collections::BTreeSet;

use controller_core::ModuleError;

use crate::uapi::{
    ABS_X, ABS_Y, ALLOWED_ABS_CODES, ALLOWED_KEY_CODES, BTN_SOUTH, BTN_TOOL_PEN, BTN_TOUCH, EV_ABS,
    EV_KEY, EV_SYN, MAX_DEVICE_NAME_BYTES, SYN_REPORT,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsAxisSpec {
    pub code: u16,
    pub value: i32,
    pub minimum: i32,
    pub maximum: i32,
    pub fuzz: i32,
    pub flat: i32,
    pub resolution: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvdevDescriptor {
    pub bustype: u16,
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
    pub name: String,
    pub key_codes: Vec<u16>,
    pub abs_axes: Vec<AbsAxisSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvdevEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

#[must_use]
pub fn is_gamepad_device(key_codes: &BTreeSet<u16>, abs_codes: &BTreeSet<u16>) -> bool {
    key_codes.contains(&BTN_SOUTH)
        && abs_codes.contains(&ABS_X)
        && abs_codes.contains(&ABS_Y)
        && !key_codes.contains(&BTN_TOOL_PEN)
        && !key_codes.contains(&BTN_TOUCH)
}

#[must_use]
pub fn is_allowed_event(ev_type: u16, code: u16) -> bool {
    match ev_type {
        EV_SYN => code == SYN_REPORT,
        EV_KEY => ALLOWED_KEY_CODES.contains(&code),
        EV_ABS => ALLOWED_ABS_CODES.contains(&code),
        _ => false,
    }
}

pub fn validate_descriptor(desc: &EvdevDescriptor) -> Result<(), ModuleError> {
    if desc.name.len() > MAX_DEVICE_NAME_BYTES {
        return Err(ModuleError::InvalidDescriptor("name exceeds 79 bytes"));
    }

    let mut seen_keys = BTreeSet::new();
    for &code in &desc.key_codes {
        if !ALLOWED_KEY_CODES.contains(&code) {
            return Err(ModuleError::InvalidDescriptor("disallowed key code"));
        }
        if !seen_keys.insert(code) {
            return Err(ModuleError::InvalidDescriptor("duplicate key code"));
        }
    }

    let mut seen_axes = BTreeSet::new();
    for axis in &desc.abs_axes {
        if !ALLOWED_ABS_CODES.contains(&axis.code) {
            return Err(ModuleError::InvalidDescriptor("disallowed abs code"));
        }
        if !seen_axes.insert(axis.code) {
            return Err(ModuleError::InvalidDescriptor("duplicate abs code"));
        }
    }

    if !is_gamepad_device(&seen_keys, &seen_axes) {
        return Err(ModuleError::UnsupportedDevice);
    }
    Ok(())
}

pub fn encode_descriptor(desc: &EvdevDescriptor) -> Result<Vec<u8>, ModuleError> {
    validate_descriptor(desc)?;
    let name_len = u8::try_from(desc.name.len())
        .map_err(|_| ModuleError::InvalidDescriptor("name length overflow"))?;
    let key_count = u16::try_from(desc.key_codes.len())
        .map_err(|_| ModuleError::InvalidDescriptor("key count overflow"))?;
    let abs_count = u16::try_from(desc.abs_axes.len())
        .map_err(|_| ModuleError::InvalidDescriptor("abs count overflow"))?;

    let cap = 9 + desc.name.len() + 2 + desc.key_codes.len() * 2 + 2 + desc.abs_axes.len() * 26;
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&desc.bustype.to_be_bytes());
    out.extend_from_slice(&desc.vendor.to_be_bytes());
    out.extend_from_slice(&desc.product.to_be_bytes());
    out.extend_from_slice(&desc.version.to_be_bytes());
    out.push(name_len);
    out.extend_from_slice(desc.name.as_bytes());
    out.extend_from_slice(&key_count.to_be_bytes());
    for &code in &desc.key_codes {
        out.extend_from_slice(&code.to_be_bytes());
    }
    out.extend_from_slice(&abs_count.to_be_bytes());
    for axis in &desc.abs_axes {
        out.extend_from_slice(&axis.code.to_be_bytes());
        out.extend_from_slice(&axis.value.to_be_bytes());
        out.extend_from_slice(&axis.minimum.to_be_bytes());
        out.extend_from_slice(&axis.maximum.to_be_bytes());
        out.extend_from_slice(&axis.fuzz.to_be_bytes());
        out.extend_from_slice(&axis.flat.to_be_bytes());
        out.extend_from_slice(&axis.resolution.to_be_bytes());
    }
    Ok(out)
}

pub fn decode_descriptor(raw: &[u8]) -> Result<EvdevDescriptor, ModuleError> {
    if raw.len() < 9 {
        return Err(ModuleError::InvalidDescriptor("truncated evdev header"));
    }
    let bustype = u16::from_be_bytes([raw[0], raw[1]]);
    let vendor = u16::from_be_bytes([raw[2], raw[3]]);
    let product = u16::from_be_bytes([raw[4], raw[5]]);
    let version = u16::from_be_bytes([raw[6], raw[7]]);
    let name_len = usize::from(raw[8]);
    let mut offset = 9usize;

    if name_len > MAX_DEVICE_NAME_BYTES || offset + name_len > raw.len() {
        return Err(ModuleError::InvalidDescriptor("invalid evdev name length"));
    }
    let name = std::str::from_utf8(&raw[offset..offset + name_len])
        .map_err(|_| ModuleError::InvalidDescriptor("invalid UTF-8 name"))?
        .to_owned();
    offset += name_len;

    if offset + 2 > raw.len() {
        return Err(ModuleError::InvalidDescriptor("truncated key count"));
    }
    let key_count = usize::from(u16::from_be_bytes([raw[offset], raw[offset + 1]]));
    offset += 2;
    if key_count > ALLOWED_KEY_CODES.len() || offset + key_count * 2 > raw.len() {
        return Err(ModuleError::InvalidDescriptor("invalid key list"));
    }
    let mut key_codes = Vec::with_capacity(key_count);
    for _ in 0..key_count {
        key_codes.push(u16::from_be_bytes([raw[offset], raw[offset + 1]]));
        offset += 2;
    }

    if offset + 2 > raw.len() {
        return Err(ModuleError::InvalidDescriptor("truncated abs count"));
    }
    let abs_count = usize::from(u16::from_be_bytes([raw[offset], raw[offset + 1]]));
    offset += 2;
    if abs_count > ALLOWED_ABS_CODES.len() || offset + abs_count * 26 != raw.len() {
        return Err(ModuleError::InvalidDescriptor("invalid abs list"));
    }
    let mut abs_axes = Vec::with_capacity(abs_count);
    for _ in 0..abs_count {
        let code = u16::from_be_bytes([raw[offset], raw[offset + 1]]);
        let value = i32::from_be_bytes([
            raw[offset + 2],
            raw[offset + 3],
            raw[offset + 4],
            raw[offset + 5],
        ]);
        let minimum = i32::from_be_bytes([
            raw[offset + 6],
            raw[offset + 7],
            raw[offset + 8],
            raw[offset + 9],
        ]);
        let maximum = i32::from_be_bytes([
            raw[offset + 10],
            raw[offset + 11],
            raw[offset + 12],
            raw[offset + 13],
        ]);
        let fuzz = i32::from_be_bytes([
            raw[offset + 14],
            raw[offset + 15],
            raw[offset + 16],
            raw[offset + 17],
        ]);
        let flat = i32::from_be_bytes([
            raw[offset + 18],
            raw[offset + 19],
            raw[offset + 20],
            raw[offset + 21],
        ]);
        let resolution = i32::from_be_bytes([
            raw[offset + 22],
            raw[offset + 23],
            raw[offset + 24],
            raw[offset + 25],
        ]);
        offset += 26;
        abs_axes.push(AbsAxisSpec {
            code,
            value,
            minimum,
            maximum,
            fuzz,
            flat,
            resolution,
        });
    }

    let desc = EvdevDescriptor {
        bustype,
        vendor,
        product,
        version,
        name,
        key_codes,
        abs_axes,
    };
    validate_descriptor(&desc)?;
    Ok(desc)
}

pub fn encode_events(events: &[EvdevEvent]) -> Result<Vec<u8>, ModuleError> {
    if events.is_empty() {
        return Err(ModuleError::InvalidPayload("empty event batch"));
    }
    let mut out = Vec::with_capacity(events.len() * 8);
    for event in events {
        if !is_allowed_event(event.ev_type, event.code) {
            return Err(ModuleError::InvalidPayload("disallowed evdev event"));
        }
        out.extend_from_slice(&event.ev_type.to_be_bytes());
        out.extend_from_slice(&event.code.to_be_bytes());
        out.extend_from_slice(&event.value.to_be_bytes());
    }
    Ok(out)
}

pub fn decode_events(raw: &[u8]) -> Result<Vec<EvdevEvent>, ModuleError> {
    if raw.is_empty() || !raw.len().is_multiple_of(8) {
        return Err(ModuleError::InvalidPayload("malformed event batch length"));
    }
    let mut events = Vec::with_capacity(raw.len() / 8);
    for chunk in raw.as_chunks::<8>().0 {
        let ev_type = u16::from_be_bytes([chunk[0], chunk[1]]);
        let code = u16::from_be_bytes([chunk[2], chunk[3]]);
        let value = i32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if !is_allowed_event(ev_type, code) {
            return Err(ModuleError::InvalidPayload("disallowed evdev event"));
        }
        events.push(EvdevEvent {
            ev_type,
            code,
            value,
        });
    }
    Ok(events)
}
