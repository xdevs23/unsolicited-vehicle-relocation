// SPDX-License-Identifier: MIT
use std::collections::BTreeSet;
use std::mem::size_of;
use std::num::NonZeroU32;

use controller_core::ModuleError;

use crate::uapi::{
    ABS_X, ABS_Y, ALLOWED_ABS_CODES, ALLOWED_KEY_CODES, BTN_SOUTH, BTN_TOOL_PEN, BTN_TOUCH, EV_ABS,
    EV_KEY, EV_SYN, FF_MAX_EFFECTS, MAX_DEVICE_NAME_BYTES, SYN_REPORT,
};

const DESC_HEADER_WIRE_BYTES: usize = 9;
const DESC_COUNT_WIRE_BYTES: usize = size_of::<u16>();
const KEY_CODE_WIRE_BYTES: usize = size_of::<u16>();
const ABS_AXIS_WIRE_BYTES: usize = size_of::<u16>() + size_of::<i32>() * 6;
const DESC_FF_EFFECTS_WIRE_BYTES: usize = size_of::<u32>();
const EVENT_WIRE_BYTES: usize = size_of::<u16>() * 2 + size_of::<i32>();

const MSG_TAG_WIRE_BYTES: usize = size_of::<u8>();
const EFFECT_ID_WIRE_BYTES: usize = size_of::<u8>();
const MSG_UPLOAD_RUMBLE_WIRE_BYTES: usize =
    MSG_TAG_WIRE_BYTES + EFFECT_ID_WIRE_BYTES + size_of::<u16>() * 4;
const MSG_ERASE_WIRE_BYTES: usize = MSG_TAG_WIRE_BYTES + EFFECT_ID_WIRE_BYTES;
const MSG_PLAY_WIRE_BYTES: usize = MSG_TAG_WIRE_BYTES + EFFECT_ID_WIRE_BYTES + size_of::<u16>();

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EffectId(u8);

impl EffectId {
    #[must_use]
    pub fn new(raw: u8) -> Option<Self> {
        (u16::from(raw) < FF_MAX_EFFECTS).then_some(Self(raw))
    }

    #[must_use]
    pub fn from_i16(raw: i16) -> Option<Self> {
        u8::try_from(raw).ok().and_then(Self::new)
    }

    #[must_use]
    pub fn from_u16(raw: u16) -> Option<Self> {
        u8::try_from(raw).ok().and_then(Self::new)
    }

    #[must_use]
    pub fn from_u32(raw: u32) -> Option<Self> {
        u8::try_from(raw).ok().and_then(Self::new)
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    #[must_use]
    pub fn as_u16(self) -> u16 {
        u16::from(self.0)
    }

    #[must_use]
    pub fn as_i16(self) -> i16 {
        i16::from(self.0)
    }

    #[must_use]
    pub fn as_u32(self) -> u32 {
        u32::from(self.0)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuestMsgTag {
    UploadRumble = 1,
    Erase = 2,
    Play = 3,
}

impl GuestMsgTag {
    const fn from_byte(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::UploadRumble),
            2 => Some(Self::Erase),
            3 => Some(Self::Play),
            _ => None,
        }
    }

    const fn as_byte(self) -> u8 {
        self as u8
    }
}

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
    pub ff_effects_max: Option<NonZeroU32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvdevEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvdevGuestMsg {
    UploadRumble {
        guest_effect_id: EffectId,
        strong_magnitude: u16,
        weak_magnitude: u16,
        length_ms: u16,
        delay_ms: u16,
    },
    Erase {
        guest_effect_id: EffectId,
    },
    Play {
        guest_effect_id: EffectId,
        repeat: u16,
    },
}

impl EvdevGuestMsg {
    const fn tag(self) -> GuestMsgTag {
        match self {
            Self::UploadRumble { .. } => GuestMsgTag::UploadRumble,
            Self::Erase { .. } => GuestMsgTag::Erase,
            Self::Play { .. } => GuestMsgTag::Play,
        }
    }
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
    if let Some(max) = desc.ff_effects_max
        && max.get() > u32::from(FF_MAX_EFFECTS)
    {
        return Err(ModuleError::InvalidDescriptor(
            "ff_effects_max exceeds FF_MAX_EFFECTS",
        ));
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

    let cap = DESC_HEADER_WIRE_BYTES
        + desc.name.len()
        + DESC_COUNT_WIRE_BYTES
        + desc.key_codes.len() * KEY_CODE_WIRE_BYTES
        + DESC_COUNT_WIRE_BYTES
        + desc.abs_axes.len() * ABS_AXIS_WIRE_BYTES
        + DESC_FF_EFFECTS_WIRE_BYTES;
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
    let ff_raw = desc.ff_effects_max.map_or(0, NonZeroU32::get);
    out.extend_from_slice(&ff_raw.to_be_bytes());
    Ok(out)
}

fn decode_abs_axes(raw: &[u8], offset: &mut usize) -> Result<Vec<AbsAxisSpec>, ModuleError> {
    if *offset + DESC_COUNT_WIRE_BYTES > raw.len() {
        return Err(ModuleError::InvalidDescriptor("truncated abs count"));
    }
    let abs_count = usize::from(u16::from_be_bytes([raw[*offset], raw[*offset + 1]]));
    *offset += DESC_COUNT_WIRE_BYTES;
    if abs_count > ALLOWED_ABS_CODES.len()
        || *offset + abs_count * ABS_AXIS_WIRE_BYTES + DESC_FF_EFFECTS_WIRE_BYTES != raw.len()
    {
        return Err(ModuleError::InvalidDescriptor("invalid abs list"));
    }
    let mut abs_axes = Vec::with_capacity(abs_count);
    for _ in 0..abs_count {
        let code = u16::from_be_bytes([raw[*offset], raw[*offset + 1]]);
        let value = i32::from_be_bytes([
            raw[*offset + 2],
            raw[*offset + 3],
            raw[*offset + 4],
            raw[*offset + 5],
        ]);
        let minimum = i32::from_be_bytes([
            raw[*offset + 6],
            raw[*offset + 7],
            raw[*offset + 8],
            raw[*offset + 9],
        ]);
        let maximum = i32::from_be_bytes([
            raw[*offset + 10],
            raw[*offset + 11],
            raw[*offset + 12],
            raw[*offset + 13],
        ]);
        let fuzz = i32::from_be_bytes([
            raw[*offset + 14],
            raw[*offset + 15],
            raw[*offset + 16],
            raw[*offset + 17],
        ]);
        let flat = i32::from_be_bytes([
            raw[*offset + 18],
            raw[*offset + 19],
            raw[*offset + 20],
            raw[*offset + 21],
        ]);
        let resolution = i32::from_be_bytes([
            raw[*offset + 22],
            raw[*offset + 23],
            raw[*offset + 24],
            raw[*offset + 25],
        ]);
        *offset += ABS_AXIS_WIRE_BYTES;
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
    Ok(abs_axes)
}

pub fn decode_descriptor(raw: &[u8]) -> Result<EvdevDescriptor, ModuleError> {
    if raw.len() < DESC_HEADER_WIRE_BYTES {
        return Err(ModuleError::InvalidDescriptor("truncated evdev header"));
    }
    let bustype = u16::from_be_bytes([raw[0], raw[1]]);
    let vendor = u16::from_be_bytes([raw[2], raw[3]]);
    let product = u16::from_be_bytes([raw[4], raw[5]]);
    let version = u16::from_be_bytes([raw[6], raw[7]]);
    let name_len = usize::from(raw[8]);
    let mut offset = DESC_HEADER_WIRE_BYTES;

    if name_len > MAX_DEVICE_NAME_BYTES || offset + name_len > raw.len() {
        return Err(ModuleError::InvalidDescriptor("invalid evdev name length"));
    }
    let name = std::str::from_utf8(&raw[offset..offset + name_len])
        .map_err(|_| ModuleError::InvalidDescriptor("invalid UTF-8 name"))?
        .to_owned();
    offset += name_len;

    if offset + DESC_COUNT_WIRE_BYTES > raw.len() {
        return Err(ModuleError::InvalidDescriptor("truncated key count"));
    }
    let key_count = usize::from(u16::from_be_bytes([raw[offset], raw[offset + 1]]));
    offset += DESC_COUNT_WIRE_BYTES;
    if key_count > ALLOWED_KEY_CODES.len() || offset + key_count * KEY_CODE_WIRE_BYTES > raw.len() {
        return Err(ModuleError::InvalidDescriptor("invalid key list"));
    }
    let mut key_codes = Vec::with_capacity(key_count);
    for _ in 0..key_count {
        key_codes.push(u16::from_be_bytes([raw[offset], raw[offset + 1]]));
        offset += KEY_CODE_WIRE_BYTES;
    }

    let abs_axes = decode_abs_axes(raw, &mut offset)?;
    let ff_effects_max = NonZeroU32::new(u32::from_be_bytes([
        raw[offset],
        raw[offset + 1],
        raw[offset + 2],
        raw[offset + 3],
    ]));

    let desc = EvdevDescriptor {
        bustype,
        vendor,
        product,
        version,
        name,
        key_codes,
        abs_axes,
        ff_effects_max,
    };
    validate_descriptor(&desc)?;
    Ok(desc)
}

pub fn encode_events(events: &[EvdevEvent]) -> Result<Vec<u8>, ModuleError> {
    if events.is_empty() {
        return Err(ModuleError::InvalidPayload("empty event batch"));
    }
    let mut out = Vec::with_capacity(events.len() * EVENT_WIRE_BYTES);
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
    if raw.is_empty() || !raw.len().is_multiple_of(EVENT_WIRE_BYTES) {
        return Err(ModuleError::InvalidPayload("malformed event batch length"));
    }
    let mut events = Vec::with_capacity(raw.len() / EVENT_WIRE_BYTES);
    for chunk in raw.as_chunks::<EVENT_WIRE_BYTES>().0 {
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

#[must_use]
pub fn encode_guest_msg(msg: EvdevGuestMsg) -> Vec<u8> {
    match msg {
        EvdevGuestMsg::UploadRumble {
            guest_effect_id,
            strong_magnitude,
            weak_magnitude,
            length_ms,
            delay_ms,
        } => {
            let mut out = Vec::with_capacity(MSG_UPLOAD_RUMBLE_WIRE_BYTES);
            out.push(msg.tag().as_byte());
            out.push(guest_effect_id.as_u8());
            out.extend_from_slice(&strong_magnitude.to_be_bytes());
            out.extend_from_slice(&weak_magnitude.to_be_bytes());
            out.extend_from_slice(&length_ms.to_be_bytes());
            out.extend_from_slice(&delay_ms.to_be_bytes());
            out
        }
        EvdevGuestMsg::Erase { guest_effect_id } => {
            let mut out = Vec::with_capacity(MSG_ERASE_WIRE_BYTES);
            out.push(msg.tag().as_byte());
            out.push(guest_effect_id.as_u8());
            out
        }
        EvdevGuestMsg::Play {
            guest_effect_id,
            repeat,
        } => {
            let mut out = Vec::with_capacity(MSG_PLAY_WIRE_BYTES);
            out.push(msg.tag().as_byte());
            out.push(guest_effect_id.as_u8());
            out.extend_from_slice(&repeat.to_be_bytes());
            out
        }
    }
}

pub fn decode_guest_msg(raw: &[u8]) -> Result<EvdevGuestMsg, ModuleError> {
    let Some((&tag_byte, body)) = raw.split_first() else {
        return Err(ModuleError::InvalidPayload("empty evdev guest message"));
    };
    let Some(tag) = GuestMsgTag::from_byte(tag_byte) else {
        return Err(ModuleError::InvalidPayload(
            "unknown evdev guest message tag",
        ));
    };
    match (tag, body) {
        (GuestMsgTag::UploadRumble, &[id, s0, s1, w0, w1, l0, l1, d0, d1]) => {
            let Some(guest_effect_id) = EffectId::new(id) else {
                return Err(ModuleError::InvalidPayload(
                    "guest ff effect id out of range",
                ));
            };
            Ok(EvdevGuestMsg::UploadRumble {
                guest_effect_id,
                strong_magnitude: u16::from_be_bytes([s0, s1]),
                weak_magnitude: u16::from_be_bytes([w0, w1]),
                length_ms: u16::from_be_bytes([l0, l1]),
                delay_ms: u16::from_be_bytes([d0, d1]),
            })
        }
        (GuestMsgTag::Erase, &[id]) => {
            let Some(guest_effect_id) = EffectId::new(id) else {
                return Err(ModuleError::InvalidPayload(
                    "guest ff effect id out of range",
                ));
            };
            Ok(EvdevGuestMsg::Erase { guest_effect_id })
        }
        (GuestMsgTag::Play, &[id, r0, r1]) => {
            let Some(guest_effect_id) = EffectId::new(id) else {
                return Err(ModuleError::InvalidPayload(
                    "guest ff effect id out of range",
                ));
            };
            Ok(EvdevGuestMsg::Play {
                guest_effect_id,
                repeat: u16::from_be_bytes([r0, r1]),
            })
        }
        _ => Err(ModuleError::InvalidPayload("malformed evdev guest message")),
    }
}
