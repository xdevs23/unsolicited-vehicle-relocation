// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use crate::global_va_table::GLOBAL_VA_TABLE_DESCRIPTOR_SET;

pub const BUFFER_STRIDE_TABLE_DESCRIPTOR_SET: u32 = GLOBAL_VA_TABLE_DESCRIPTOR_SET;
pub const BUFFER_STRIDE_TABLE_BINDING: u32 = 1;

pub const BUFFER_STRIDE_TABLE_HEADER_BYTES: usize = 4;
pub const BUFFER_STRIDE_TABLE_ENTRY_BYTES: usize = 8;
pub const BUFFER_STRIDE_TABLE_HEADER_DWORDS: u32 = 1;
pub const BUFFER_STRIDE_TABLE_ENTRY_DWORDS: u32 = 2;

pub const BUFFER_STRIDE_TABLE_HEADER_ENTRY_COUNT_DWORD: u32 = 0;
pub const BUFFER_STRIDE_TABLE_ENTRY_BINDING_DWORD: u32 = 0;
pub const BUFFER_STRIDE_TABLE_ENTRY_STRIDE_DWORD: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BufferStrideTableEntry {
    pub binding: u32,
    pub stride_bytes: u32,
}

impl BufferStrideTableEntry {
    #[must_use]
    pub const fn new(binding: u32, stride_bytes: u32) -> Self {
        Self {
            binding,
            stride_bytes,
        }
    }

    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; BUFFER_STRIDE_TABLE_ENTRY_BYTES] {
        let b = self.binding.to_le_bytes();
        let s = self.stride_bytes.to_le_bytes();
        [b[0], b[1], b[2], b[3], s[0], s[1], s[2], s[3]]
    }
}

#[must_use]
pub fn pack_buffer_stride_table(entries: &[BufferStrideTableEntry]) -> Option<Vec<u8>> {
    let count = u32::try_from(entries.len()).ok()?;
    let entries_bytes = entries.len().checked_mul(BUFFER_STRIDE_TABLE_ENTRY_BYTES)?;
    let total_bytes = BUFFER_STRIDE_TABLE_HEADER_BYTES.checked_add(entries_bytes)?;
    let mut bytes = Vec::new();
    bytes.try_reserve(total_bytes).ok()?;
    bytes.extend_from_slice(&count.to_le_bytes());
    for entry in entries {
        bytes.extend_from_slice(&entry.to_le_bytes());
    }
    Some(bytes)
}

const _: () = {
    assert!(size_of::<BufferStrideTableEntry>() == BUFFER_STRIDE_TABLE_ENTRY_BYTES);
    assert!(BUFFER_STRIDE_TABLE_HEADER_BYTES == 4);
    assert!(BUFFER_STRIDE_TABLE_HEADER_DWORDS == 1);
    assert!(BUFFER_STRIDE_TABLE_ENTRY_DWORDS == 2);
    assert!(offset_of!(BufferStrideTableEntry, binding) == 0);
    assert!(offset_of!(BufferStrideTableEntry, stride_bytes) == 4);
    assert!(BUFFER_STRIDE_TABLE_HEADER_ENTRY_COUNT_DWORD * 4 == 0);
    assert!(BUFFER_STRIDE_TABLE_ENTRY_BINDING_DWORD * 4 == 0);
    assert!(BUFFER_STRIDE_TABLE_ENTRY_STRIDE_DWORD * 4 == 4);
};
