// SPDX-License-Identifier: MIT

use uvr_shader_core::{BindingCount, ContainerErrorKind, ShaderError};

pub const XDAT_MAGIC: &[u8; 4] = b"XDAT";

#[must_use]
pub const fn invalid(offset: usize, reason: ContainerErrorKind) -> ShaderError {
    ShaderError::InvalidContainer { offset, reason }
}

pub fn read_u16(data: &[u8], offset: usize, base: usize) -> Result<u16, ShaderError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| invalid(base, ContainerErrorKind::MalformedHeader))?;
    let bytes = data.get(offset..end).ok_or_else(|| {
        invalid(
            base.saturating_add(offset),
            ContainerErrorKind::TruncatedHeader,
        )
    })?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub fn read_u32(data: &[u8], offset: usize, base: usize) -> Result<u32, ShaderError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| invalid(base, ContainerErrorKind::MalformedHeader))?;
    let bytes = data.get(offset..end).ok_or_else(|| {
        invalid(
            base.saturating_add(offset),
            ContainerErrorKind::TruncatedHeader,
        )
    })?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub fn read_u64(data: &[u8], offset: usize, base: usize) -> Result<u64, ShaderError> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| invalid(base, ContainerErrorKind::MalformedHeader))?;
    let bytes = data.get(offset..end).ok_or_else(|| {
        invalid(
            base.saturating_add(offset),
            ContainerErrorKind::TruncatedHeader,
        )
    })?;
    Ok(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

pub fn read_usize_u32(data: &[u8], offset: usize, base: usize) -> Result<usize, ShaderError> {
    usize::try_from(read_u32(data, offset, base)?).map_err(|_| {
        invalid(
            base.saturating_add(offset),
            ContainerErrorKind::MalformedHeader,
        )
    })
}

pub fn parse_binding_count(raw: u32, offset: usize) -> Result<BindingCount, ShaderError> {
    match raw {
        0 => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
        u32::MAX => Ok(BindingCount::Unbounded),
        count => Ok(BindingCount::Fixed(count)),
    }
}
