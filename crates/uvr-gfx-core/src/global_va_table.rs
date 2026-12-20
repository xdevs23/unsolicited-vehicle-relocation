// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

pub const GLOBAL_VA_TABLE_DESCRIPTOR_SET: u32 = 5;
pub const GLOBAL_VA_TABLE_BINDING: u32 = 0;

pub const GLOBAL_VA_TABLE_HEADER_BYTES: usize = 16;
pub const GLOBAL_VA_TABLE_ENTRY_BYTES: usize = 32;
pub const GLOBAL_VA_TABLE_HEADER_DWORDS: u32 = 4;
pub const GLOBAL_VA_TABLE_ENTRY_DWORDS: u32 = 8;

pub const GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD: u32 = 0;
pub const GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD: u32 = 0;
pub const GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD: u32 = 2;
pub const GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD: u32 = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GlobalVaTableHeader {
    pub entry_count: u32,
    pub reserved: [u32; 3],
}

impl GlobalVaTableHeader {
    #[must_use]
    pub const fn new(entry_count: u32) -> Self {
        Self {
            entry_count,
            reserved: [0; 3],
        }
    }

    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; GLOBAL_VA_TABLE_HEADER_BYTES] {
        let count = self.entry_count.to_le_bytes();
        let r0 = self.reserved[0].to_le_bytes();
        let r1 = self.reserved[1].to_le_bytes();
        let r2 = self.reserved[2].to_le_bytes();
        [
            count[0], count[1], count[2], count[3], r0[0], r0[1], r0[2], r0[3], r1[0], r1[1],
            r1[2], r1[3], r2[0], r2[1], r2[2], r2[3],
        ]
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GlobalVaTableEntry {
    pub guest_start: u64,
    pub guest_end: u64,
    pub host_delta: u64,
    pub reserved: u64,
}

impl GlobalVaTableEntry {
    #[must_use]
    pub const fn new(guest_start: u64, guest_end: u64, host_delta: u64) -> Self {
        Self {
            guest_start,
            guest_end,
            host_delta,
            reserved: 0,
        }
    }

    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; GLOBAL_VA_TABLE_ENTRY_BYTES] {
        let s = self.guest_start.to_le_bytes();
        let e = self.guest_end.to_le_bytes();
        let d = self.host_delta.to_le_bytes();
        let r = self.reserved.to_le_bytes();
        [
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], e[0], e[1], e[2], e[3], e[4], e[5],
            e[6], e[7], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], r[0], r[1], r[2], r[3],
            r[4], r[5], r[6], r[7],
        ]
    }
}

const _: () = {
    assert!(size_of::<GlobalVaTableHeader>() == GLOBAL_VA_TABLE_HEADER_BYTES);
    assert!(size_of::<GlobalVaTableEntry>() == GLOBAL_VA_TABLE_ENTRY_BYTES);
    assert!(GLOBAL_VA_TABLE_HEADER_DWORDS == 4);
    assert!(GLOBAL_VA_TABLE_ENTRY_DWORDS == 8);
    assert!(offset_of!(GlobalVaTableHeader, entry_count) == 0);
    assert!(offset_of!(GlobalVaTableEntry, guest_start) == 0);
    assert!(offset_of!(GlobalVaTableEntry, guest_end) == 8);
    assert!(offset_of!(GlobalVaTableEntry, host_delta) == 16);
    assert!(GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD * 4 == 0);
    assert!(GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD * 4 == 0);
    assert!(GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD * 4 == 8);
    assert!(GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD * 4 == 16);
};
