// SPDX-License-Identifier: MIT

use std::io::Read;

use flate2::read::ZlibDecoder;
use uvr_shader_core::{ContainerErrorKind, ShaderError};

use crate::io::{invalid, read_u32, read_u64, read_usize_u32};

const XBCH_MAGIC: &[u8; 4] = b"XBCH";
const INNER_XDAT_OFFSET: usize = 24;
const INNER_XDAT_HEADER_LEN: usize = 12;
const INNER_XDAT_ENTRIES_OFFSET: usize = INNER_XDAT_OFFSET + INNER_XDAT_HEADER_LEN;
const INNER_XDAT_ENTRY_LEN: usize = 12;

const XDAT_TAG_FSSM: u32 = 0x0C;
const XDAT_TAG_XBCH: u32 = 0x0D;

const XBCH_HEADER_LEN: usize = 24;
const XBCH_SUPPORTED_VERSION: u32 = 3;

pub(crate) enum InnerBinary<'a> {
    CompressedXbch(&'a [u8], usize),
    UncompressedFssm(&'a [u8], usize),
}

pub(crate) fn locate_inner_binary(
    data: &[u8],
    base_offset: usize,
) -> Result<InnerBinary<'_>, ShaderError> {
    if data.len() < INNER_XDAT_ENTRIES_OFFSET {
        return Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    let entry_count = read_usize_u32(data, INNER_XDAT_OFFSET + 4, base_offset)?;
    let table_offset = read_usize_u32(data, INNER_XDAT_OFFSET + 8, base_offset)?;
    let table_bytes = entry_count
        .checked_mul(INNER_XDAT_ENTRY_LEN)
        .ok_or_else(|| {
            invalid(
                base_offset.saturating_add(INNER_XDAT_OFFSET + 4),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
    if table_offset < INNER_XDAT_ENTRIES_OFFSET {
        return Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET + 8),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    let table_end = table_offset.checked_add(table_bytes).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET + 8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if table_end > data.len() {
        return Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET + 8),
            ContainerErrorKind::TruncatedHeader,
        ));
    }

    let mut xbch: Option<(&[u8], usize)> = None;
    let mut fssm: Option<(&[u8], usize)> = None;
    for idx in 0..entry_count {
        let entry_pos = table_offset + idx * INNER_XDAT_ENTRY_LEN;
        let tag = read_u32(data, entry_pos, base_offset)?;
        let entry_offset = read_usize_u32(data, entry_pos + 4, base_offset)?;
        let entry_size = read_usize_u32(data, entry_pos + 8, base_offset)?;
        let entry_end = entry_offset.checked_add(entry_size).ok_or_else(|| {
            invalid(
                base_offset.saturating_add(entry_pos + 4),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
        if entry_end > data.len() {
            return Err(invalid(
                base_offset.saturating_add(entry_pos + 4),
                ContainerErrorKind::TruncatedHeader,
            ));
        }
        let slice = &data[entry_offset..entry_end];
        let abs_offset = base_offset.saturating_add(entry_offset);
        match tag {
            XDAT_TAG_XBCH => {
                if xbch.is_some() {
                    return Err(invalid(
                        base_offset.saturating_add(entry_pos),
                        ContainerErrorKind::MalformedHeader,
                    ));
                }
                xbch = Some((slice, abs_offset));
            }
            XDAT_TAG_FSSM => {
                if fssm.is_some() {
                    return Err(invalid(
                        base_offset.saturating_add(entry_pos),
                        ContainerErrorKind::MalformedHeader,
                    ));
                }
                fssm = Some((slice, abs_offset));
            }
            _ => {}
        }
    }

    if let Some((slice, off)) = xbch {
        Ok(InnerBinary::CompressedXbch(slice, off))
    } else if let Some((slice, off)) = fssm {
        Ok(InnerBinary::UncompressedFssm(slice, off))
    } else {
        Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET),
            ContainerErrorKind::UnsupportedChunk,
        ))
    }
}

pub(crate) fn read_xbch_uncompressed_len(
    xbch: &[u8],
    base_offset: usize,
) -> Result<u64, ShaderError> {
    if xbch.len() < XBCH_HEADER_LEN {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }
    if &xbch[0..4] != XBCH_MAGIC {
        return Err(invalid(base_offset, ContainerErrorKind::InvalidMagic));
    }
    let version = read_u32(xbch, 4, base_offset)?;
    if version != XBCH_SUPPORTED_VERSION {
        return Err(invalid(
            base_offset.saturating_add(4),
            ContainerErrorKind::UnsupportedVersion { version },
        ));
    }
    let compressed_size = usize::try_from(read_u64(xbch, 8, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if compressed_size != xbch.len() - XBCH_HEADER_LEN {
        return Err(invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    read_u64(xbch, 16, base_offset)
}

pub(crate) fn inflate_xbch(xbch: &[u8], base_offset: usize) -> Result<Vec<u8>, ShaderError> {
    let uncompressed_u64 = read_xbch_uncompressed_len(xbch, base_offset)?;
    let expected_len = usize::try_from(uncompressed_u64).map_err(|_| {
        invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let limit = uncompressed_u64.checked_add(1).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        )
    })?;

    let mut limited = ZlibDecoder::new(&xbch[XBCH_HEADER_LEN..]).take(limit);
    let mut inflated = Vec::new();
    let read_len = limited.read_to_end(&mut inflated).map_err(|_| {
        invalid(
            base_offset.saturating_add(XBCH_HEADER_LEN),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if read_len != expected_len {
        return Err(invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    Ok(inflated)
}
