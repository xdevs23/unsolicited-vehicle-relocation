// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

pub use uvr_guest_mem::Guid;
use uvr_runtime_core::{BcPackFormat, DecompressionCodec};

use crate::error::XcrdError;

pub const DSTORAGE_MIN_QUEUE_CAPACITY: u16 = 128;
pub const DSTORAGE_MAX_QUEUE_CAPACITY: u16 = 0x2000;
pub const DSTORAGE_DEFAULT_STAGING_BUFFER_SIZE: u32 = 32 * 1024 * 1024;

pub const DSTORAGE_COMPRESSION_FORMAT_NONE: u8 = 0;
pub const DSTORAGE_COMPRESSION_FORMAT_BLOCK_COMPRESSED: u8 = 1;
pub const DSTORAGE_COMPRESSION_FORMAT_ZLIB: u8 = 2;

pub const DSTORAGE_X_ZLIB_BIT: u64 = 1 << 0;
pub const DSTORAGE_X_BCPACK_SHIFT: u32 = 1;
pub const DSTORAGE_X_BCPACK_MASK: u64 = 0xF;
pub const DSTORAGE_X_SWIZZLE_SHIFT: u32 = 5;
pub const DSTORAGE_X_SWIZZLE_MASK: u64 = 0xFFFF;
pub const DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT: u64 = 1 << 21;
pub const DSTORAGE_X_SOURCE_TYPE_SHIFT: u32 = 22;
pub const DSTORAGE_X_SOURCE_TYPE_MASK: u64 = 0x1;
pub const DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT: u64 = 1 << 23;

pub const DSTORAGE_COMPRESSION_SUPPORT_NONE: u32 = 0x0;
pub const DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK: u32 = 0x4;

pub const DSTORAGE_SOURCE_FILE: u8 = 0;
pub const DSTORAGE_SOURCE_MEMORY: u8 = 1;

pub const DSTORAGE_DEST_MEMORY: u8 = 0;

pub const DSTORAGE_COMMAND_TYPE_REQUEST: u32 = 0;
pub const DSTORAGE_COMMAND_TYPE_STATUS: u32 = 1;
pub const DSTORAGE_COMMAND_TYPE_SIGNAL: u32 = 2;
pub const DSTORAGE_COMMAND_TYPE_EVENT: u32 = 3;

pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

const WINDOWS_EPOCH_OFFSET_SECS: u64 = 11_644_473_600;
const TICKS_PER_SECOND: u64 = 10_000_000;
const NANOS_PER_TICK: u64 = 100;

pub const IID_IUNKNOWN: Guid = Guid {
    data1: 0x0000_0000,
    data2: 0x0000,
    data3: 0x0000,
    data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};

pub const IID_IDSTORAGE_FACTORY: Guid = Guid {
    data1: 0x6924_EA0C,
    data2: 0xC3CD,
    data3: 0x4826,
    data4: [0xB1, 0x0A, 0xF6, 0x4F, 0x4E, 0xD9, 0x27, 0xC1],
};

pub const IID_IDSTORAGE_FACTORY_X2: Guid = Guid {
    data1: 0x6295_9D11,
    data2: 0xD45F,
    data3: 0x4884,
    data4: [0xA0, 0xA3, 0xF7, 0x86, 0x2E, 0xA2, 0x43, 0xAE],
};

pub const IID_IDSTORAGE_QUEUE: Guid = Guid {
    data1: 0xCFDB_D83F,
    data2: 0x9E06,
    data3: 0x4FDA,
    data4: [0x8E, 0xA5, 0x69, 0x04, 0x21, 0x37, 0xF4, 0x9B],
};

pub const IID_IDSTORAGE_QUEUE1: Guid = Guid {
    data1: 0xDD2F_482C,
    data2: 0x5EFF,
    data3: 0x41E8,
    data4: [0x9C, 0x9E, 0xD2, 0x37, 0x4B, 0x27, 0x81, 0x28],
};

pub const IID_IDSTORAGE_QUEUE2: Guid = Guid {
    data1: 0xB1C9_D643,
    data2: 0x3A49,
    data3: 0x44A2,
    data4: [0xB4, 0x6F, 0x65, 0x36, 0x49, 0x47, 0x0D, 0x18],
};

pub const IID_IDSTORAGE_QUEUE_X2: Guid = Guid {
    data1: 0x3C02_CB0C,
    data2: 0xC050,
    data3: 0x4195,
    data4: [0x99, 0xA1, 0xA1, 0xCE, 0x94, 0xBA, 0x33, 0xC5],
};

pub const IID_IDSTORAGE_FILE: Guid = Guid {
    data1: 0x5DE9_5E7B,
    data2: 0x955A,
    data3: 0x4868,
    data4: [0xA7, 0x3C, 0x24, 0x3B, 0x29, 0xF4, 0xB8, 0xDA],
};

pub const IID_IDSTORAGE_FILE_X: Guid = Guid {
    data1: 0x4370_4F9F,
    data2: 0x27C6,
    data3: 0x4A9F,
    data4: [0x88, 0x15, 0xD1, 0x65, 0x27, 0x89, 0x4D, 0xF4],
};

pub const IID_IDSTORAGE_STATUS_ARRAY: Guid = Guid {
    data1: 0x8239_7587,
    data2: 0x7CD5,
    data3: 0x453B,
    data4: [0xA0, 0x2E, 0x31, 0x37, 0x9B, 0xD6, 0x46, 0x56],
};

pub const IID_IDSTORAGE_STATUS_ARRAY_X: Guid = Guid {
    data1: 0xCD66_D752,
    data2: 0x2786,
    data3: 0x44F7,
    data4: [0x90, 0x70, 0xE2, 0xA6, 0xFD, 0xAD, 0x3F, 0x1B],
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DStorageQueueDesc {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub pad0: u8,
    pub pad1: u32,
    pub name_ptr: u64,
    pub device_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DStorageRequest {
    pub options: u64,
    pub source_file_or_ptr: u64,
    pub source_offset_or_size: u64,
    pub source_size: u32,
    pub source_pad: u32,
    pub dest_buffer: u64,
    pub dest_size: u32,
    pub dest_reserved: [u32; 7],
    pub uncompressed_size: u32,
    pub uncompressed_pad: u32,
    pub cancellation_tag: u64,
    pub name_ptr: u64,
}

impl DStorageRequest {
    #[must_use]
    pub const fn compression_format(self) -> u8 {
        let [fmt_byte, ..] = self.options.to_le_bytes();
        fmt_byte
    }

    #[must_use]
    pub const fn source_type(self) -> u8 {
        let [_, flags_byte, ..] = self.options.to_le_bytes();
        flags_byte & 0x01
    }

    #[must_use]
    pub const fn destination_type(self) -> u8 {
        let [_, flags_byte, ..] = self.options.to_le_bytes();
        (flags_byte >> 1) & 0x7F
    }

    #[must_use]
    pub const fn memory_source_size(self) -> u32 {
        let [b0, b1, b2, b3, ..] = self.source_offset_or_size.to_le_bytes();
        u32::from_le_bytes([b0, b1, b2, b3])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DStorageRequestX {
    pub options: u64,
    pub destination: u64,
    pub destination_reserved: u64,
    pub destination_size: u32,
    pub destination_pad: u32,
    pub source_file_or_ptr: u64,
    pub source_offset: u64,
    pub source_size: u32,
    pub intermediate_size: u32,
    pub cancellation_tag: u64,
    pub name_ptr: u64,
}

const _: () = {
    assert!(size_of::<DStorageRequestX>() == 72);
    assert!(align_of::<DStorageRequestX>() == 8);
    assert!(offset_of!(DStorageRequestX, options) == 0x00);
    assert!(offset_of!(DStorageRequestX, destination) == 0x08);
    assert!(offset_of!(DStorageRequestX, destination_size) == 0x18);
    assert!(offset_of!(DStorageRequestX, source_file_or_ptr) == 0x20);
    assert!(offset_of!(DStorageRequestX, source_offset) == 0x28);
    assert!(offset_of!(DStorageRequestX, source_size) == 0x30);
    assert!(offset_of!(DStorageRequestX, intermediate_size) == 0x34);
    assert!(offset_of!(DStorageRequestX, cancellation_tag) == 0x38);
    assert!(offset_of!(DStorageRequestX, name_ptr) == 0x40);
};

impl DStorageRequestX {
    #[must_use]
    pub const fn zlib_decompress(self) -> bool {
        (self.options & DSTORAGE_X_ZLIB_BIT) != 0
    }

    #[must_use]
    pub const fn bcpack_mode(self) -> u8 {
        let raw = (self.options >> DSTORAGE_X_BCPACK_SHIFT) & DSTORAGE_X_BCPACK_MASK;
        let [mode, ..] = raw.to_le_bytes();
        mode
    }

    #[must_use]
    pub const fn swizzle_mode(self) -> u16 {
        let raw = (self.options >> DSTORAGE_X_SWIZZLE_SHIFT) & DSTORAGE_X_SWIZZLE_MASK;
        let [b0, b1, ..] = raw.to_le_bytes();
        u16::from_le_bytes([b0, b1])
    }

    #[must_use]
    pub const fn destination_is_physical_pages(self) -> bool {
        (self.options & DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT) != 0
    }

    #[must_use]
    pub const fn destination_page_offset(self) -> usize {
        let [b0, b1, ..] = self.destination_reserved.to_le_bytes();
        u16::from_le_bytes([b0, b1]) as usize
    }

    #[must_use]
    pub const fn source_type(self) -> u8 {
        let raw = (self.options >> DSTORAGE_X_SOURCE_TYPE_SHIFT) & DSTORAGE_X_SOURCE_TYPE_MASK;
        let [src_byte, ..] = raw.to_le_bytes();
        src_byte
    }

    #[must_use]
    pub const fn source_is_physical_pages(self) -> bool {
        (self.options & DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT) != 0
    }

    #[must_use]
    pub const fn source_page_offset(self) -> usize {
        let [b0, b1, ..] = self.source_offset.to_le_bytes();
        u16::from_le_bytes([b0, b1]) as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ByHandleFileInformation {
    pub file_attributes: u32,
    pub creation_time_low: u32,
    pub creation_time_high: u32,
    pub last_access_time_low: u32,
    pub last_access_time_high: u32,
    pub last_write_time_low: u32,
    pub last_write_time_high: u32,
    pub volume_serial_number: u32,
    pub file_size_high: u32,
    pub file_size_low: u32,
    pub number_of_links: u32,
    pub file_index_high: u32,
    pub file_index_low: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct DStorageErrorRecord {
    pub failure_count: u32,
    pub pad0: u32,
    pub first_failure_hresult: i32,
    pub first_failure_command_type: u32,
}

const _: () = {
    assert!(size_of::<DStorageErrorRecord>() == 16);
    assert!(align_of::<DStorageErrorRecord>() == 8);
    assert!(offset_of!(DStorageErrorRecord, failure_count) == 0);
    assert!(offset_of!(DStorageErrorRecord, pad0) == 4);
    assert!(offset_of!(DStorageErrorRecord, first_failure_hresult) == 8);
    assert!(offset_of!(DStorageErrorRecord, first_failure_command_type) == 12);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DStorageQueueInfo {
    pub desc: DStorageQueueDesc,
    pub empty_slot_count: u16,
    pub request_count_until_auto_submit: u16,
    pub reserved: u32,
}

#[must_use]
pub const fn decode_compression_format(raw: u8) -> Option<DecompressionCodec> {
    match raw {
        DSTORAGE_COMPRESSION_FORMAT_NONE => Some(DecompressionCodec::None),
        DSTORAGE_COMPRESSION_FORMAT_BLOCK_COMPRESSED => Some(DecompressionCodec::BlockCompressed),
        DSTORAGE_COMPRESSION_FORMAT_ZLIB => Some(DecompressionCodec::Zlib),
        _ => None,
    }
}

#[must_use]
pub const fn decode_bcpack_format(mode: u8) -> Option<BcPackFormat> {
    match mode {
        1 => Some(BcPackFormat::Bc1),
        3 => Some(BcPackFormat::Bc3),
        4 => Some(BcPackFormat::Bc4),
        5 => Some(BcPackFormat::Bc5),
        6 => Some(BcPackFormat::Bc6h),
        7 => Some(BcPackFormat::Bc7),
        _ => None,
    }
}

#[must_use]
pub fn decode_console_x_options(
    options: u64,
    intermediate_size: u32,
) -> Option<DecompressionCodec> {
    let zlib = (options & DSTORAGE_X_ZLIB_BIT) != 0;
    let raw_mode = (options >> DSTORAGE_X_BCPACK_SHIFT) & DSTORAGE_X_BCPACK_MASK;
    let [mode, ..] = raw_mode.to_le_bytes();
    match (zlib, mode) {
        (false, 0) => Some(DecompressionCodec::None),
        (true, 0) => Some(DecompressionCodec::Zlib),
        (false, mode) => decode_bcpack_format(mode).map(DecompressionCodec::BcPack),
        (true, mode) => decode_bcpack_format(mode).and_then(|format| {
            (intermediate_size > 0).then_some(DecompressionCodec::ZlibThenBcPack {
                format,
                intermediate_len: intermediate_size,
            })
        }),
    }
}

#[must_use]
pub const fn compression_support_flags(raw: u8) -> u32 {
    if decode_compression_format(raw).is_some() {
        DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK
    } else {
        DSTORAGE_COMPRESSION_SUPPORT_NONE
    }
}

#[must_use]
pub fn system_time_to_filetime(time: Option<SystemTime>) -> (u32, u32) {
    let Some(ts) = time else {
        return (0, 0);
    };
    let Ok(duration) = ts.duration_since(UNIX_EPOCH) else {
        return (0, 0);
    };
    let total_secs = duration.as_secs().saturating_add(WINDOWS_EPOCH_OFFSET_SECS);
    let ticks = total_secs
        .saturating_mul(TICKS_PER_SECOND)
        .saturating_add(u64::from(duration.subsec_nanos()) / NANOS_PER_TICK);
    let [b0, b1, b2, b3, b4, b5, b6, b7] = ticks.to_le_bytes();
    (
        u32::from_le_bytes([b0, b1, b2, b3]),
        u32::from_le_bytes([b4, b5, b6, b7]),
    )
}

pub fn translate_win32_path(decoded: &str) -> Result<PathBuf, XcrdError> {
    if decoded.is_empty() || decoded.contains('\0') {
        return Err(XcrdError::InvalidPath);
    }
    let stripped = decoded
        .strip_prefix(r"\\?\")
        .or_else(|| decoded.strip_prefix(r"\??\"))
        .unwrap_or(decoded);
    let normalized = stripped.replace('\\', "/");
    if normalized.is_empty() {
        return Err(XcrdError::InvalidPath);
    }

    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = bytes[0].to_ascii_lowercase();
        let rest = &normalized[2..];
        let trimmed = rest.trim_start_matches('/');
        if drive == b'z' {
            return Ok(PathBuf::from(format!("/{trimmed}")));
        }
        if let Some(prefix) = env::var_os("WINEPREFIX")
            && !prefix.is_empty()
        {
            let mut base = PathBuf::from(prefix);
            base.push("dosdevices");
            base.push(format!("{}:", char::from(drive)));
            if !trimmed.is_empty() {
                base.push(trimmed);
            }
            return Ok(base);
        }
        if rest.starts_with('/') {
            return Ok(PathBuf::from(format!("/{trimmed}")));
        }
        return Ok(PathBuf::from(trimmed));
    }

    Ok(PathBuf::from(normalized))
}
