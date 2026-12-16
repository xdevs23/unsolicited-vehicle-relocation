// SPDX-License-Identifier: MIT
use controller_core::ModuleError;

use crate::uapi::{
    HID_MAX_DESCRIPTOR_SIZE, UHID_DATA_MAX, UHID_NAME_MAX, UHID_PHYS_MAX, UHID_UNIQ_MAX,
    is_supported_device,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HidDescriptor {
    pub bustype: u16,
    pub vendor: u16,
    pub product: u16,
    pub version: u32,
    pub country: u32,
    pub name: String,
    pub phys: String,
    pub uniq: String,
    pub report_descriptor: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HidHostMsg {
    Input(Vec<u8>),
    GetReportReply { id: u32, err: u16, data: Vec<u8> },
    SetReportReply { id: u32, err: u16 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HidGuestMsg {
    Output {
        rtype: u8,
        data: Vec<u8>,
    },
    GetReport {
        id: u32,
        rnum: u8,
        rtype: u8,
    },
    SetReport {
        id: u32,
        rnum: u8,
        rtype: u8,
        data: Vec<u8>,
    },
}

pub fn validate_descriptor(desc: &HidDescriptor) -> Result<(), ModuleError> {
    if !is_supported_device(desc.bustype, desc.vendor, desc.product) {
        return Err(ModuleError::UnsupportedDevice);
    }
    if desc.name.len() >= UHID_NAME_MAX {
        return Err(ModuleError::InvalidDescriptor("name exceeds 127 bytes"));
    }
    if desc.phys.len() >= UHID_PHYS_MAX {
        return Err(ModuleError::InvalidDescriptor("phys exceeds 63 bytes"));
    }
    if desc.uniq.len() >= UHID_UNIQ_MAX {
        return Err(ModuleError::InvalidDescriptor("uniq exceeds 63 bytes"));
    }
    if desc.report_descriptor.is_empty() || desc.report_descriptor.len() > HID_MAX_DESCRIPTOR_SIZE {
        return Err(ModuleError::InvalidDescriptor(
            "report descriptor length out of range",
        ));
    }
    Ok(())
}

pub fn encode_descriptor(desc: &HidDescriptor) -> Result<Vec<u8>, ModuleError> {
    validate_descriptor(desc)?;
    let name_len = u8::try_from(desc.name.len())
        .map_err(|_| ModuleError::InvalidDescriptor("name length overflow"))?;
    let phys_len = u8::try_from(desc.phys.len())
        .map_err(|_| ModuleError::InvalidDescriptor("phys length overflow"))?;
    let uniq_len = u8::try_from(desc.uniq.len())
        .map_err(|_| ModuleError::InvalidDescriptor("uniq length overflow"))?;
    let rd_len = u16::try_from(desc.report_descriptor.len())
        .map_err(|_| ModuleError::InvalidDescriptor("report descriptor length overflow"))?;

    let cap = 14
        + 3
        + desc.name.len()
        + desc.phys.len()
        + desc.uniq.len()
        + 2
        + desc.report_descriptor.len();
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&desc.bustype.to_be_bytes());
    out.extend_from_slice(&desc.vendor.to_be_bytes());
    out.extend_from_slice(&desc.product.to_be_bytes());
    out.extend_from_slice(&desc.version.to_be_bytes());
    out.extend_from_slice(&desc.country.to_be_bytes());
    out.push(name_len);
    out.extend_from_slice(desc.name.as_bytes());
    out.push(phys_len);
    out.extend_from_slice(desc.phys.as_bytes());
    out.push(uniq_len);
    out.extend_from_slice(desc.uniq.as_bytes());
    out.extend_from_slice(&rd_len.to_be_bytes());
    out.extend_from_slice(&desc.report_descriptor);
    Ok(out)
}

fn read_str_field(raw: &[u8], offset: &mut usize, max_len: usize) -> Result<String, ModuleError> {
    if *offset >= raw.len() {
        return Err(ModuleError::InvalidDescriptor("truncated string length"));
    }
    let len = usize::from(raw[*offset]);
    *offset += 1;
    if len > max_len || *offset + len > raw.len() {
        return Err(ModuleError::InvalidDescriptor("invalid string length"));
    }
    let text = std::str::from_utf8(&raw[*offset..*offset + len])
        .map_err(|_| ModuleError::InvalidDescriptor("invalid UTF-8 string"))?
        .to_owned();
    *offset += len;
    Ok(text)
}

pub fn decode_descriptor(raw: &[u8]) -> Result<HidDescriptor, ModuleError> {
    if raw.len() < 14 {
        return Err(ModuleError::InvalidDescriptor(
            "truncated descriptor header",
        ));
    }
    let bustype = u16::from_be_bytes([raw[0], raw[1]]);
    let vendor = u16::from_be_bytes([raw[2], raw[3]]);
    let product = u16::from_be_bytes([raw[4], raw[5]]);
    let version = u32::from_be_bytes([raw[6], raw[7], raw[8], raw[9]]);
    let country = u32::from_be_bytes([raw[10], raw[11], raw[12], raw[13]]);
    let mut offset = 14usize;

    let name = read_str_field(raw, &mut offset, UHID_NAME_MAX - 1)?;
    let phys = read_str_field(raw, &mut offset, UHID_PHYS_MAX - 1)?;
    let uniq = read_str_field(raw, &mut offset, UHID_UNIQ_MAX - 1)?;

    if offset + 2 > raw.len() {
        return Err(ModuleError::InvalidDescriptor("truncated rd length"));
    }
    let rd_len = usize::from(u16::from_be_bytes([raw[offset], raw[offset + 1]]));
    offset += 2;
    if rd_len == 0 || rd_len > HID_MAX_DESCRIPTOR_SIZE || offset + rd_len != raw.len() {
        return Err(ModuleError::InvalidDescriptor(
            "invalid report descriptor length",
        ));
    }
    let desc = HidDescriptor {
        bustype,
        vendor,
        product,
        version,
        country,
        name,
        phys,
        uniq,
        report_descriptor: raw[offset..].to_vec(),
    };
    validate_descriptor(&desc)?;
    Ok(desc)
}

pub fn encode_host_msg(msg: &HidHostMsg) -> Result<Vec<u8>, ModuleError> {
    match msg {
        HidHostMsg::Input(data) => {
            if data.is_empty() || data.len() > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload(
                    "input report size out of range",
                ));
            }
            let mut out = Vec::with_capacity(1 + data.len());
            out.push(1);
            out.extend_from_slice(data);
            Ok(out)
        }
        HidHostMsg::GetReportReply { id, err, data } => {
            if data.len() > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload(
                    "get_report_reply data exceeds limit",
                ));
            }
            let mut out = Vec::with_capacity(7 + data.len());
            out.push(2);
            out.extend_from_slice(&id.to_be_bytes());
            out.extend_from_slice(&err.to_be_bytes());
            out.extend_from_slice(data);
            Ok(out)
        }
        HidHostMsg::SetReportReply { id, err } => {
            let mut out = Vec::with_capacity(7);
            out.push(3);
            out.extend_from_slice(&id.to_be_bytes());
            out.extend_from_slice(&err.to_be_bytes());
            Ok(out)
        }
    }
}

pub fn decode_host_msg(raw: &[u8]) -> Result<HidHostMsg, ModuleError> {
    let Some(&tag) = raw.first() else {
        return Err(ModuleError::InvalidPayload("empty host payload"));
    };
    match tag {
        1 => {
            let data = &raw[1..];
            if data.is_empty() || data.len() > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload(
                    "input report size out of range",
                ));
            }
            Ok(HidHostMsg::Input(data.to_vec()))
        }
        2 => {
            if raw.len() < 7 || raw.len() - 7 > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload(
                    "invalid get_report_reply length",
                ));
            }
            let id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
            let err = u16::from_be_bytes([raw[5], raw[6]]);
            Ok(HidHostMsg::GetReportReply {
                id,
                err,
                data: raw[7..].to_vec(),
            })
        }
        3 => {
            if raw.len() != 7 {
                return Err(ModuleError::InvalidPayload(
                    "invalid set_report_reply length",
                ));
            }
            let id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
            let err = u16::from_be_bytes([raw[5], raw[6]]);
            Ok(HidHostMsg::SetReportReply { id, err })
        }
        _ => Err(ModuleError::InvalidPayload("unknown host message tag")),
    }
}

pub fn encode_guest_msg(msg: &HidGuestMsg) -> Result<Vec<u8>, ModuleError> {
    match msg {
        HidGuestMsg::Output { rtype, data } => {
            if data.len() > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload("output report exceeds limit"));
            }
            let mut out = Vec::with_capacity(2 + data.len());
            out.push(1);
            out.push(*rtype);
            out.extend_from_slice(data);
            Ok(out)
        }
        HidGuestMsg::GetReport { id, rnum, rtype } => {
            let mut out = Vec::with_capacity(7);
            out.push(2);
            out.extend_from_slice(&id.to_be_bytes());
            out.push(*rnum);
            out.push(*rtype);
            Ok(out)
        }
        HidGuestMsg::SetReport {
            id,
            rnum,
            rtype,
            data,
        } => {
            if data.len() > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload("set_report exceeds limit"));
            }
            let mut out = Vec::with_capacity(7 + data.len());
            out.push(3);
            out.extend_from_slice(&id.to_be_bytes());
            out.push(*rnum);
            out.push(*rtype);
            out.extend_from_slice(data);
            Ok(out)
        }
    }
}

pub fn decode_guest_msg(raw: &[u8]) -> Result<HidGuestMsg, ModuleError> {
    let Some(&tag) = raw.first() else {
        return Err(ModuleError::InvalidPayload("empty guest payload"));
    };
    match tag {
        1 => {
            if raw.len() < 2 || raw.len() - 2 > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload("invalid output length"));
            }
            Ok(HidGuestMsg::Output {
                rtype: raw[1],
                data: raw[2..].to_vec(),
            })
        }
        2 => {
            if raw.len() != 7 {
                return Err(ModuleError::InvalidPayload("invalid get_report length"));
            }
            let id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
            Ok(HidGuestMsg::GetReport {
                id,
                rnum: raw[5],
                rtype: raw[6],
            })
        }
        3 => {
            if raw.len() < 7 || raw.len() - 7 > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload("invalid set_report length"));
            }
            let id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
            Ok(HidGuestMsg::SetReport {
                id,
                rnum: raw[5],
                rtype: raw[6],
                data: raw[7..].to_vec(),
            })
        }
        _ => Err(ModuleError::InvalidPayload("unknown guest message tag")),
    }
}
