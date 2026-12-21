// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use uvr_runtime_core::MemoryProtect;

use crate::sys::{PROT_EXEC, PROT_NONE, PROT_READ, PROT_WRITE};

pub const MEM_COMMIT: u32 = 0x0000_1000;
pub const MEM_RESERVE: u32 = 0x0000_2000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
pub const MEM_RELEASE: u32 = 0x0000_8000;
pub const MEM_FREE: u32 = 0x0001_0000;
pub const MEM_PRIVATE: u32 = 0x0002_0000;
pub const MEM_MAPPED: u32 = 0x0004_0000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
pub const MEM_RESET: u32 = 0x0008_0000;
pub const MEM_PHYSICAL: u32 = 0x0040_0000;
pub const MEM_RESET_UNDO: u32 = 0x0100_0000;
pub const MEM_2MB_PAGES: u32 = 0x4000_0000;
pub const MEM_4MB_PAGES: u32 = 0x8000_0000;

pub const HOST_4K_PAGE_BYTES: u64 = 4096;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;
pub const PAGE_NOCACHE: u32 = 0x200;
pub const PAGE_WRITECOMBINE: u32 = 0x400;
pub const PAGE_GRAPHICS_NOACCESS: u32 = 0x0000_0800;
pub const PAGE_GRAPHICS_READONLY: u32 = 0x0000_1000;
pub const PAGE_GRAPHICS_READWRITE: u32 = 0x0000_2000;
pub const PAGE_GRAPHICS_EXECUTE: u32 = 0x0000_4000;
pub const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x0000_8000;
pub const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x0001_0000;
pub const PAGE_GRAPHICS_COHERENT: u32 = 0x0002_0000;
pub const PAGE_GRAPHICS_NOCACHE: u32 = 0x0004_0000;

const PAGE_BASE_MASK: u32 = 0xFF;
const PAGE_CPU_MODIFIER_MASK: u32 = PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE;
const PAGE_GRAPHICS_MASK: u32 = PAGE_GRAPHICS_NOACCESS
    | PAGE_GRAPHICS_READONLY
    | PAGE_GRAPHICS_READWRITE
    | PAGE_GRAPHICS_EXECUTE
    | PAGE_GRAPHICS_EXECUTE_READ
    | PAGE_GRAPHICS_EXECUTE_READWRITE
    | PAGE_GRAPHICS_COHERENT
    | PAGE_GRAPHICS_NOCACHE;
const PAGE_MODIFIER_MASK: u32 = PAGE_CPU_MODIFIER_MASK | PAGE_GRAPHICS_MASK;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageGranule {
    Size64KiB,
    Size2MiB,
    Size4MiB,
}

impl PageGranule {
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Size64KiB => 64 * 1024,
            Self::Size2MiB => 2 * 1024 * 1024,
            Self::Size4MiB => 4 * 1024 * 1024,
        }
    }

    #[must_use]
    pub const fn pfn_4k_stride(self) -> u64 {
        self.bytes() / HOST_4K_PAGE_BYTES
    }

    #[must_use]
    pub const fn from_flags(flags: u32) -> Self {
        if (flags & MEM_4MB_PAGES) != 0 {
            Self::Size4MiB
        } else if (flags & MEM_2MB_PAGES) != 0 {
            Self::Size2MiB
        } else {
            Self::Size64KiB
        }
    }
}

#[must_use]
pub const fn win32_to_memory_protect(raw: u32) -> Option<MemoryProtect> {
    let modifiers = raw & !PAGE_BASE_MASK;
    if (modifiers & !PAGE_MODIFIER_MASK) != 0 {
        return None;
    }
    let cpu_modifiers = modifiers & PAGE_CPU_MODIFIER_MASK;
    if (cpu_modifiers & PAGE_NOCACHE) != 0 && (cpu_modifiers & PAGE_WRITECOMBINE) != 0 {
        return None;
    }
    let base = raw & PAGE_BASE_MASK;
    if base == PAGE_NOACCESS && cpu_modifiers != 0 {
        return None;
    }
    match base {
        0 => {
            if (modifiers & PAGE_GRAPHICS_EXECUTE_READWRITE) != 0 {
                Some(MemoryProtect::ExecuteReadWrite)
            } else if (modifiers & PAGE_GRAPHICS_EXECUTE_READ) != 0 {
                Some(MemoryProtect::ExecuteRead)
            } else if (modifiers & PAGE_GRAPHICS_EXECUTE) != 0 {
                Some(MemoryProtect::Execute)
            } else if (modifiers & PAGE_GRAPHICS_READWRITE) != 0 {
                Some(MemoryProtect::ReadWrite)
            } else if (modifiers & PAGE_GRAPHICS_READONLY) != 0 {
                Some(MemoryProtect::ReadOnly)
            } else if (modifiers & PAGE_GRAPHICS_NOACCESS) != 0 {
                Some(MemoryProtect::NoAccess)
            } else {
                None
            }
        }
        PAGE_NOACCESS => Some(MemoryProtect::NoAccess),
        PAGE_READONLY => Some(MemoryProtect::ReadOnly),
        PAGE_READWRITE | PAGE_WRITECOPY => Some(MemoryProtect::ReadWrite),
        PAGE_EXECUTE => Some(MemoryProtect::Execute),
        PAGE_EXECUTE_READ => Some(MemoryProtect::ExecuteRead),
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => Some(MemoryProtect::ExecuteReadWrite),
        _ => None,
    }
}

#[must_use]
pub const fn memory_protect_to_win32(prot: MemoryProtect) -> u32 {
    match prot {
        MemoryProtect::NoAccess => PAGE_NOACCESS,
        MemoryProtect::ReadOnly => PAGE_READONLY,
        MemoryProtect::ReadWrite => PAGE_READWRITE,
        MemoryProtect::Execute => PAGE_EXECUTE,
        MemoryProtect::ExecuteRead => PAGE_EXECUTE_READ,
        MemoryProtect::ExecuteReadWrite => PAGE_EXECUTE_READWRITE,
    }
}

#[must_use]
pub const fn memory_protect_to_linux_prot(prot: MemoryProtect, raw_protect: u32) -> i32 {
    if (raw_protect & PAGE_GUARD) != 0 {
        return PROT_NONE;
    }
    match prot {
        MemoryProtect::NoAccess => PROT_NONE,
        MemoryProtect::ReadOnly => PROT_READ,
        MemoryProtect::ReadWrite => PROT_READ | PROT_WRITE,
        MemoryProtect::Execute => PROT_EXEC,
        MemoryProtect::ExecuteRead => PROT_READ | PROT_EXEC,
        MemoryProtect::ExecuteReadWrite => PROT_READ | PROT_WRITE | PROT_EXEC,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XAllocAttributes {
    pub alignment: u64,
    pub zero_init: bool,
}

impl XAllocAttributes {
    #[must_use]
    pub const fn decode(raw: u64) -> Self {
        let align_code = ((raw >> 24) & 0xF) as u32;
        let alignment = if align_code == 0 {
            16
        } else {
            1u64 << (align_code + 1)
        };
        let zero_init = (raw & (1u64 << 28)) != 0;
        Self {
            alignment,
            zero_init,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBasicInformation {
    pub base_address: u64,
    pub allocation_base: u64,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub reserved_pad: u16,
    pub region_size: u64,
    pub state: u32,
    pub protect: u32,
    pub mem_type: u32,
    pub tail_pad: u32,
}

const _: () = {
    assert!(size_of::<MemoryBasicInformation>() == 48);
    assert!(offset_of!(MemoryBasicInformation, base_address) == 0);
    assert!(offset_of!(MemoryBasicInformation, allocation_base) == 8);
    assert!(offset_of!(MemoryBasicInformation, allocation_protect) == 16);
    assert!(offset_of!(MemoryBasicInformation, partition_id) == 20);
    assert!(offset_of!(MemoryBasicInformation, region_size) == 24);
    assert!(offset_of!(MemoryBasicInformation, state) == 32);
    assert!(offset_of!(MemoryBasicInformation, protect) == 36);
    assert!(offset_of!(MemoryBasicInformation, mem_type) == 40);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkingSetStatistics {
    pub flags: u64,
    pub reserved_virtual_bytes: u64,
    pub total_physical_bytes: u64,
    pub committed_physical_bytes: u64,
    pub available_physical_bytes: u64,
    pub allocated_physical_bytes: u64,
    pub committed_virtual_bytes: u64,
    pub active_mappings: u64,
    pub reserved_pool_bytes: u64,
    pub reserved0: u32,
    pub reserved1: u32,
    pub reserved_tail: [u64; 5],
}

const _: () = {
    assert!(size_of::<WorkingSetStatistics>() == 120);
    assert!(offset_of!(WorkingSetStatistics, flags) == 0x00);
    assert!(offset_of!(WorkingSetStatistics, reserved_virtual_bytes) == 0x08);
    assert!(offset_of!(WorkingSetStatistics, total_physical_bytes) == 0x10);
    assert!(offset_of!(WorkingSetStatistics, committed_physical_bytes) == 0x18);
    assert!(offset_of!(WorkingSetStatistics, available_physical_bytes) == 0x20);
    assert!(offset_of!(WorkingSetStatistics, allocated_physical_bytes) == 0x28);
    assert!(offset_of!(WorkingSetStatistics, committed_virtual_bytes) == 0x30);
    assert!(offset_of!(WorkingSetStatistics, active_mappings) == 0x38);
    assert!(offset_of!(WorkingSetStatistics, reserved_pool_bytes) == 0x40);
    assert!(offset_of!(WorkingSetStatistics, reserved0) == 0x48);
    assert!(offset_of!(WorkingSetStatistics, reserved1) == 0x4c);
    assert!(offset_of!(WorkingSetStatistics, reserved_tail) == 0x50);
};

#[must_use]
pub const fn align_down(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

#[must_use]
pub const fn align_up(value: u64, align: u64) -> Option<u64> {
    let Some(sum) = value.checked_add(align - 1) else {
        return None;
    };
    Some(sum & !(align - 1))
}
