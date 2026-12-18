// SPDX-License-Identifier: MIT

use uvr_bridge_abi::{
    ComInterfaceId, ComProxyHeader, ComVtblEntry, clear_com_vtables, register_com_vtables,
};

use crate::{
    GuestBuffer, GuestMemError, Guid, arg_u32, arg_u32_at, copy_nonoverlapping, format_guid_bytes,
    read_aligned, read_bytes, read_com_proxy_handle, read_cstr_ascii, read_f32, read_f32_slice,
    read_slice, read_u32, read_u64, read_u64_slice, read_unaligned, read_utf16_nul, try_read_into,
    try_read_into_partial, try_read_slice, try_write_bytes, validate_ptr_alignment, validate_range,
    write_aligned, write_bytes, write_f32, write_f32_slice, write_slice, write_u32, write_u64,
    write_u64_slice, write_unaligned,
};

fn ptr_u64<T>(p: *const T) -> u64 {
    u64::try_from(p.addr()).unwrap_or(0)
}

#[test]
fn validates_pointers_ranges_and_arg_truncation() {
    assert_eq!(arg_u32(0x1234_5678_9ABC_DEF0), 0x9ABC_DEF0);
    assert_eq!(arg_u32_at(&[0xDEAD_BEEF_0000_002Au64], 0), Some(0x2A));
    assert_eq!(arg_u32_at(&[], 0), None);

    assert_eq!(
        validate_ptr_alignment::<u64>(0),
        Err(GuestMemError::NullPointer)
    );
    assert_eq!(
        validate_ptr_alignment::<u64>(12),
        Err(GuestMemError::UnalignedPointer { alignment: 8 })
    );
    assert_eq!(
        validate_ptr_alignment::<u64>(u64::MAX - 3),
        Err(GuestMemError::UnalignedPointer { alignment: 8 })
    );
    assert_eq!(validate_range(0, 0), Ok(0));
    assert_eq!(validate_range(0, 4), Err(GuestMemError::NullPointer));
    assert_eq!(
        validate_range(0x1000, usize::MAX),
        Err(GuestMemError::BufferTooLarge)
    );
    assert_eq!(
        validate_range(u64::MAX, 4),
        Err(GuestMemError::AddressOverflow)
    );
}

#[test]
fn reads_and_writes_scalars_slices_and_copies() {
    let mut word = 0u32;
    let mut quad = 0u64;
    let mut scalar = 0.0f32;
    let word_addr = ptr_u64(&raw mut word);
    let quad_addr = ptr_u64(&raw mut quad);
    let scalar_addr = ptr_u64(&raw mut scalar);

    // SAFETY: Stack locals are valid writable/readable storage for these calls.
    unsafe {
        assert_eq!(write_u32(word_addr, 0xCAFE_BABE), Ok(()));
        assert_eq!(read_u32(word_addr), Ok(0xCAFE_BABE));
        assert_eq!(write_u64(quad_addr, 0x1122_3344_5566_7788), Ok(()));
        assert_eq!(read_u64(quad_addr), Ok(0x1122_3344_5566_7788));
        assert_eq!(write_f32(scalar_addr, 3.25), Ok(()));
        assert_eq!(read_f32(scalar_addr), Ok(3.25));
        assert_eq!(write_aligned(quad_addr, 99u64), Ok(()));
        assert_eq!(read_aligned::<u64>(quad_addr), Ok(99u64));
        assert_eq!(write_unaligned(word_addr, 77u32), Ok(()));
        assert_eq!(read_unaligned::<u32>(word_addr), Ok(77u32));
    }

    let mut raw = [0u8; 8];
    let pr = ptr_u64(raw.as_mut_ptr());
    // SAFETY: `raw` is a valid 8-byte stack array.
    unsafe {
        assert_eq!(write_bytes(pr, &[1, 2, 3, 4]), Ok(()));
        assert_eq!(read_bytes::<4>(pr), Ok([1, 2, 3, 4]));
        assert_eq!(write_slice(pr, &[5, 6, 7, 8, 9]), Ok(()));
        assert_eq!(read_slice(pr, 5), Ok(vec![5, 6, 7, 8, 9]));
        assert_eq!(
            copy_nonoverlapping(pr + 1, pr, 4),
            Err(GuestMemError::AddressOverflow)
        );
        assert_eq!(copy_nonoverlapping(pr + 4, pr, 4), Ok(()));
        assert_eq!(&raw[4..8], &[5, 6, 7, 8]);
    }

    let mut u64s = [0u64; 3];
    let mut f32s = [0.0f32; 3];
    let pu = ptr_u64(u64s.as_mut_ptr());
    let pf = ptr_u64(f32s.as_mut_ptr());
    // SAFETY: Stack arrays hold 3 valid elements each.
    unsafe {
        assert_eq!(write_u64_slice(pu, &[10, 20, 30]), Ok(()));
        assert_eq!(read_u64_slice(pu, 3), Ok(vec![10, 20, 30]));
        assert_eq!(write_f32_slice(pf, &[0.5, 1.5, 2.5]), Ok(()));
        assert_eq!(read_f32_slice(pf, 3), Ok(vec![0.5, 1.5, 2.5]));
    }
}

#[test]
fn reads_utf16_ascii_guest_buffer_and_com_proxy() {
    let mut wide: Vec<u16> = "Hello_UVR".encode_utf16().collect();
    wide.push(0);
    let bad_wide: [u16; 2] = [0xD800, 0];
    let ascii = b"POSITION\0";
    let bad_ascii = [0x80u8, 0];

    // SAFETY: All test string arrays are NUL-terminated and live for these calls.
    unsafe {
        assert_eq!(
            read_utf16_nul(ptr_u64(wide.as_ptr())),
            Ok(String::from("Hello_UVR"))
        );
        assert_eq!(
            read_utf16_nul(ptr_u64(bad_wide.as_ptr())),
            Err(GuestMemError::InvalidUtf16)
        );
        assert_eq!(
            read_cstr_ascii(ptr_u64(ascii.as_ptr())),
            Ok(String::from("POSITION"))
        );
        assert_eq!(
            read_cstr_ascii(ptr_u64(bad_ascii.as_ptr())),
            Err(GuestMemError::InvalidAscii)
        );
    }

    let buf = match GuestBuffer::from_bytes(b"abcdef") {
        Ok(b) => b,
        Err(err) => panic!("GuestBuffer::from_bytes failed: {err}"),
    };
    assert_eq!(buf.len(), 6);
    assert!(!buf.is_empty());
    assert_ne!(buf.addr(), 0);
    assert_eq!(buf.read_at(1, 3), Some(b"bcd".to_vec()));
    assert!(buf.write_at(2, b"XY"));
    assert_eq!(buf.read_at(0, 6), Some(b"abXYef".to_vec()));

    clear_com_vtables();
    assert!(register_com_vtables(&[ComVtblEntry {
        iface_id: ComInterfaceId::D3D12Resource.as_u32(),
        reserved: 0,
        vtbl: 0x4000,
    }]));
    let good = ComProxyHeader {
        vtbl: 0x4000,
        refs: 1,
        iface_id: ComInterfaceId::D3D12Resource.as_u32(),
        handle: 42,
    };
    let bad = ComProxyHeader {
        vtbl: 0x9999,
        refs: 1,
        iface_id: ComInterfaceId::D3D12Resource.as_u32(),
        handle: 42,
    };
    // SAFETY: Stack proxy headers are 8-byte aligned and live for these calls.
    unsafe {
        assert_eq!(
            read_com_proxy_handle(ptr_u64(&raw const good), ComInterfaceId::D3D12Resource),
            Ok(42)
        );
        assert_eq!(
            read_com_proxy_handle(ptr_u64(&raw const bad), ComInterfaceId::D3D12Resource),
            Err(GuestMemError::InvalidComProxy)
        );
    }
    clear_com_vtables();
}

#[test]
fn formats_and_round_trips_guids() {
    let raw: [u8; 16] = [
        0xF1, 0x19, 0x98, 0x18, 0xB6, 0x1D, 0x57, 0x4B, 0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85,
        0xF7,
    ];
    let guid = Guid::new(
        0x1898_19F1,
        0x1DB6,
        0x4B57,
        [0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85, 0xF7],
    );
    assert_eq!(Guid::from_le_bytes(&raw), guid);
    assert_eq!(guid.to_string(), "{189819F1-1DB6-4B57-BE54-1821339B85F7}");
    assert_eq!(
        format!("{guid:X}"),
        "{189819F1-1DB6-4B57-BE54-1821339B85F7}"
    );
    assert_eq!(
        format!("{guid:x}"),
        "{189819f1-1db6-4b57-be54-1821339b85f7}"
    );
    assert_eq!(
        format_guid_bytes(&raw, true),
        "{189819F1-1DB6-4B57-BE54-1821339B85F7}"
    );
    assert_eq!(
        format_guid_bytes(&raw, false),
        "{189819f1-1db6-4b57-be54-1821339b85f7}"
    );
}

#[test]
fn try_read_slice_reads_valid_memory_and_rejects_unmapped_without_faulting() {
    let stack_data = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66];
    let heap_data = vec![0xA5u8; 4096];
    let mut dst = [0u8; 6];

    // SAFETY: `try_read_slice` and `try_read_into` use kernel-validated reads on Linux.
    unsafe {
        assert_eq!(try_read_slice(0, 0), Ok(Vec::new()));
        assert_eq!(try_read_slice(0, 16), Err(GuestMemError::NullPointer));
        assert_eq!(
            try_read_slice(ptr_u64(stack_data.as_ptr()), stack_data.len()),
            Ok(stack_data.to_vec())
        );
        assert_eq!(
            try_read_into(ptr_u64(stack_data.as_ptr()), &mut dst),
            Ok(())
        );
        assert_eq!(dst, stack_data);
        assert_eq!(
            try_read_slice(ptr_u64(heap_data.as_ptr()), heap_data.len()),
            Ok(heap_data)
        );
        assert_eq!(
            try_read_slice(0x1000, 64),
            Err(GuestMemError::UnreadableMemory)
        );
    }
}

#[cfg(target_os = "linux")]
mod linux_pages {
    use std::ffi::c_void;
    use std::ptr;

    use super::ptr_u64;

    const SC_PAGESIZE: i32 = 30;
    pub(super) const PROT_NONE: i32 = 0x0;
    pub(super) const PROT_READ: i32 = 0x1;
    pub(super) const PROT_WRITE: i32 = 0x2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;

    unsafe extern "C" {
        fn sysconf(name: i32) -> i64;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    pub(super) struct MappedPages {
        base: *mut c_void,
        page_size: usize,
        total_len: usize,
    }

    impl MappedPages {
        pub(super) fn new(page_count: usize, prot: i32) -> Self {
            // SAFETY: `sysconf(_SC_PAGESIZE)` takes a valid POSIX constant.
            let raw_page_size = unsafe { sysconf(SC_PAGESIZE) };
            assert!(
                raw_page_size > 0,
                "sysconf(_SC_PAGESIZE) failed with {raw_page_size}"
            );
            let Ok(page_size) = usize::try_from(raw_page_size) else {
                panic!("sysconf(_SC_PAGESIZE) out of usize range: {raw_page_size}");
            };
            let total_len = page_size * page_count;
            // SAFETY: Anonymous private mapping of `page_count` pages for test isolation.
            let base = unsafe {
                mmap(
                    ptr::null_mut(),
                    total_len,
                    prot,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(base, ptr::without_provenance_mut(usize::MAX));
            Self {
                base,
                page_size,
                total_len,
            }
        }

        pub(super) fn addr(&self) -> u64 {
            ptr_u64(self.base)
        }

        pub(super) const fn page_size(&self) -> usize {
            self.page_size
        }

        pub(super) fn protect_page(&self, page_index: usize, prot: i32) {
            let offset = page_index * self.page_size;
            assert!(offset + self.page_size <= self.total_len);
            // SAFETY: `offset + page_size <= total_len` stays inside the mapping owned by `self`.
            let rc = unsafe { mprotect(self.base.byte_add(offset), self.page_size, prot) };
            assert_eq!(rc, 0);
        }
    }

    impl Drop for MappedPages {
        fn drop(&mut self) {
            // SAFETY: Unmaps the exact region allocated in `MappedPages::new`.
            let rc = unsafe { munmap(self.base, self.total_len) };
            assert_eq!(rc, 0);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn try_read_into_partial_preserves_readable_prefix_before_prot_none_page() {
    use linux_pages::{MappedPages, PROT_NONE, PROT_READ, PROT_WRITE};

    let pages = MappedPages::new(2, PROT_READ | PROT_WRITE);
    let page_size = pages.page_size();
    let base_addr = pages.addr();
    let offset = 123usize;
    let prefix_len = page_size - offset;
    let pattern: Vec<u8> = (0..prefix_len)
        .map(|i| u8::try_from((i * 13 + 5) & 0xFF).unwrap_or(0))
        .collect();
    let start_va = base_addr + u64::try_from(offset).unwrap_or(0);
    // SAFETY: First page is mapped `PROT_READ | PROT_WRITE` and `offset + prefix_len == page_size`.
    unsafe {
        assert_eq!(write_slice(start_va, &pattern), Ok(()));
    }
    pages.protect_page(1, PROT_NONE);

    let mut partial_dst = vec![0xEEu8; prefix_len + 256];
    // SAFETY: `try_read_into_partial` probes via `process_vm_readv` without faulting on `PROT_NONE`.
    let partial = unsafe { try_read_into_partial(start_va, &mut partial_dst) };
    assert_eq!(partial, Ok(prefix_len));
    assert_eq!(&partial_dst[..prefix_len], pattern.as_slice());

    let mut strict_dst = vec![0xCCu8; prefix_len + 256];
    // SAFETY: `try_read_into` probes via `process_vm_readv` without faulting on `PROT_NONE`.
    let strict = unsafe { try_read_into(start_va, &mut strict_dst) };
    assert_eq!(strict, Err(GuestMemError::UnreadableMemory));

    let mut none_dst = vec![0xBBu8; 64];
    let page1_va = base_addr + u64::try_from(page_size).unwrap_or(0);
    // SAFETY: `try_read_into_partial` probes `PROT_NONE` page safely.
    let unreadable = unsafe { try_read_into_partial(page1_va, &mut none_dst) };
    assert_eq!(unreadable, Err(GuestMemError::UnreadableMemory));
}

#[cfg(target_os = "linux")]
#[test]
fn process_vm_readv_errno_distinguishes_unreadable_from_syscall_errors() {
    use crate::vm_io::map_process_vm_readv_errno;

    assert_eq!(
        map_process_vm_readv_errno(14),
        GuestMemError::UnreadableMemory
    );
    assert_eq!(
        map_process_vm_readv_errno(22),
        GuestMemError::UnreadableMemory
    );
    for errno in [1, 3, 12, 38] {
        assert_eq!(
            map_process_vm_readv_errno(errno),
            GuestMemError::SyscallFailed { errno }
        );
    }
}

#[test]
fn try_write_bytes_writes_valid_memory_and_rejects_null_and_unmapped_without_faulting() {
    let mut stack_u32 = 0u32;
    let mut stack_u64 = 0u64;
    let mut heap_buf = vec![0u8; 8];
    let val32 = 0x1234_5678u32;
    let val64 = 0xDEAD_BEEF_CAFE_BABEu64;

    // SAFETY: `try_write_bytes` uses kernel-validated writes on Linux and targets live stack/heap buffers or an unmapped low address.
    unsafe {
        assert_eq!(try_write_bytes(0, &[]), Ok(()));
        assert_eq!(
            try_write_bytes(0, &val32.to_le_bytes()),
            Err(GuestMemError::NullPointer)
        );
        assert_eq!(
            try_write_bytes(ptr_u64(&raw mut stack_u32), &val32.to_le_bytes()),
            Ok(())
        );
        assert_eq!(stack_u32, val32);
        assert_eq!(
            try_write_bytes(ptr_u64(&raw mut stack_u64), &val64.to_le_bytes()),
            Ok(())
        );
        assert_eq!(stack_u64, val64);
        assert_eq!(
            try_write_bytes(ptr_u64(heap_buf.as_mut_ptr()), &val64.to_le_bytes()),
            Ok(())
        );
        assert_eq!(heap_buf, val64.to_le_bytes());
        assert_eq!(
            try_write_bytes(0x1000, &val32.to_le_bytes()),
            Err(GuestMemError::UnwritableMemory)
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn try_write_bytes_rejects_prot_none_read_only_and_cross_page_unwritable_without_faulting() {
    use linux_pages::{MappedPages, PROT_NONE, PROT_READ, PROT_WRITE};

    let single = MappedPages::new(1, PROT_NONE);
    let addr = single.addr();
    // SAFETY: `try_write_bytes` probes `PROT_NONE` via `process_vm_writev` without faulting.
    let prot_none_res = unsafe { try_write_bytes(addr, &0xA5A5_5A5Au32.to_le_bytes()) };
    assert_eq!(prot_none_res, Err(GuestMemError::UnwritableMemory));
    single.protect_page(0, PROT_READ);
    // SAFETY: `try_write_bytes` probes `PROT_READ` via `process_vm_writev` without faulting.
    let prot_read_res = unsafe { try_write_bytes(addr, &0x1122_3344_5566_7788u64.to_le_bytes()) };
    assert_eq!(prot_read_res, Err(GuestMemError::UnwritableMemory));

    let pair = MappedPages::new(2, PROT_READ | PROT_WRITE);
    pair.protect_page(1, PROT_NONE);
    let cross_va = pair.addr() + u64::try_from(pair.page_size() - 3).unwrap_or(0);
    // SAFETY: `try_write_bytes` crosses from a writable page into `PROT_NONE` via `process_vm_writev` without faulting.
    let cross_res = unsafe { try_write_bytes(cross_va, &0x0102_0304_0506_0708u64.to_le_bytes()) };
    assert_eq!(cross_res, Err(GuestMemError::UnwritableMemory));
}

#[cfg(target_os = "linux")]
#[test]
fn process_vm_writev_errno_distinguishes_unwritable_from_syscall_errors() {
    use crate::vm_io::map_process_vm_writev_errno;

    assert_eq!(
        map_process_vm_writev_errno(14),
        GuestMemError::UnwritableMemory
    );
    for errno in [1, 3, 12, 22, 38] {
        assert_eq!(
            map_process_vm_writev_errno(errno),
            GuestMemError::SyscallFailed { errno }
        );
    }
}
