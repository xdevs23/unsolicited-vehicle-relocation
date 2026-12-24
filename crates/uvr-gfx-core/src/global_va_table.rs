// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

pub const GLOBAL_VA_TABLE_DESCRIPTOR_SET: u32 = 5;
pub const GLOBAL_VA_TABLE_BINDING: u32 = 0;

pub const GLOBAL_VA_TABLE_HEADER_BYTES: usize = 16;
pub const GLOBAL_VA_TABLE_ENTRY_BYTES: usize = 32;
pub const GLOBAL_VA_TABLE_HEADER_DWORDS: u32 = 4;
pub const GLOBAL_VA_TABLE_ENTRY_DWORDS: u32 = 8;

pub const GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD: u32 = 0;
pub const GLOBAL_VA_TABLE_HEADER_HEAP_SLOT_COUNT_DWORD: u32 = 1;
pub const GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD: u32 = 0;
pub const GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD: u32 = 2;
pub const GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD: u32 = 4;

pub const HEAP_SLOT_KEY_BASE: u64 = 1 << 63;
pub const HEAP_SLOT_KEY_STRIDE: u64 = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GlobalVaTableHeader {
    pub entry_count: u32,
    pub heap_slot_count: u32,
    pub reserved: [u32; 2],
}

impl GlobalVaTableHeader {
    #[must_use]
    pub const fn new(entry_count: u32, heap_slot_count: u32) -> Self {
        Self {
            entry_count,
            heap_slot_count,
            reserved: [0; 2],
        }
    }

    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; GLOBAL_VA_TABLE_HEADER_BYTES] {
        let count = self.entry_count.to_le_bytes();
        let slots = self.heap_slot_count.to_le_bytes();
        let r0 = self.reserved[0].to_le_bytes();
        let r1 = self.reserved[1].to_le_bytes();
        [
            count[0], count[1], count[2], count[3], slots[0], slots[1], slots[2], slots[3], r0[0],
            r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3],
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
    pub const fn heap_slot(slot: u32, guest_address: u64) -> Self {
        let key = HEAP_SLOT_KEY_BASE + slot as u64 * HEAP_SLOT_KEY_STRIDE;
        Self::new(
            key,
            key + HEAP_SLOT_KEY_STRIDE,
            guest_address.wrapping_sub(key),
        )
    }

    #[must_use]
    pub const fn is_heap_slot(self) -> bool {
        self.guest_start >= HEAP_SLOT_KEY_BASE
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
    assert!(offset_of!(GlobalVaTableHeader, heap_slot_count) == 4);
    assert!(GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD * 4 == 0);
    assert!(GLOBAL_VA_TABLE_HEADER_HEAP_SLOT_COUNT_DWORD * 4 == 4);
    assert!(GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD * 4 == 0);
    assert!(GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD * 4 == 8);
    assert!(GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD * 4 == 16);
};
