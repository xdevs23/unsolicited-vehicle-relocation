// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_void};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::ptr;

#[cfg(target_os = "linux")]
use rustix::fs::{MemfdFlags, ftruncate, memfd_create};

#[cfg(target_os = "linux")]
use crate::{GuestBuffer, PageDirtyTracker, os_page_size};

#[cfg(target_os = "linux")]
const PROT_READ: c_int = 1;
#[cfg(target_os = "linux")]
const PROT_WRITE: c_int = 2;
#[cfg(target_os = "linux")]
const MAP_SHARED: c_int = 0x01;
#[cfg(target_os = "linux")]
const MAP_PRIVATE: c_int = 0x02;
#[cfg(target_os = "linux")]
const MAP_FIXED: c_int = 0x10;
#[cfg(target_os = "linux")]
const MAP_ANONYMOUS: c_int = 0x20;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

#[cfg(target_os = "linux")]
struct OwnedMmap {
    ptr: *mut u8,
    len: usize,
}

#[cfg(target_os = "linux")]
impl OwnedMmap {
    fn new_anon(len: usize) -> Self {
        // SAFETY: Mapping anonymous private pages in test helper; returned pointer is checked against `MAP_FAILED`.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(raw, ptr::without_provenance_mut::<c_void>(usize::MAX));
        Self {
            ptr: raw.cast::<u8>(),
            len,
        }
    }

    fn new_shared_memfd(len: usize) -> Self {
        let fd = memfd_create(c"uvr-dirty-track-test", MemfdFlags::CLOEXEC)
            .unwrap_or_else(|err| panic!("memfd_create failed: {err}"));
        let len_u64 = u64::try_from(len).unwrap_or_else(|err| panic!("len overflow: {err}"));
        ftruncate(&fd, len_u64).unwrap_or_else(|err| panic!("ftruncate failed: {err}"));
        // SAFETY: Mapping shared memfd of `len` bytes in test helper; returned pointer is checked against `MAP_FAILED`.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        assert_ne!(raw, ptr::without_provenance_mut::<c_void>(usize::MAX));
        Self {
            ptr: raw.cast::<u8>(),
            len,
        }
    }

    fn addr(&self) -> u64 {
        u64::try_from(self.ptr.addr()).unwrap_or(0)
    }

    fn write_byte(&self, offset: usize, val: u8) {
        assert!(offset < self.len);
        // SAFETY: `offset < self.len` inside live read-write mapping owned by `self`.
        unsafe {
            self.ptr.add(offset).write_volatile(val);
        }
    }

    fn remap_page_fixed(&self, page_offset: usize, page_size: usize) {
        assert!(page_offset + page_size <= self.len);
        // SAFETY: Replacing one page inside our own test mapping with a fresh anonymous VMA via `MAP_FIXED`.
        let raw = unsafe {
            mmap(
                self.ptr.add(page_offset).cast::<c_void>(),
                page_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                -1,
                0,
            )
        };
        assert_eq!(raw.cast::<u8>(), self.ptr.wrapping_add(page_offset));
    }
}

#[cfg(target_os = "linux")]
impl Drop for OwnedMmap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came from `mmap` and are unmapped once on drop.
        let rc = unsafe { munmap(self.ptr.cast::<c_void>(), self.len) };
        assert_eq!(rc, 0);
    }
}

#[cfg(target_os = "linux")]
fn assert_send_sync<T: Send + Sync>() {}

#[cfg(target_os = "linux")]
fn u64_from_usize(v: usize) -> u64 {
    u64::try_from(v).unwrap_or_else(|err| panic!("usize {v} out of u64 range: {err}"))
}

#[cfg(target_os = "linux")]
#[test]
fn page_dirty_tracker_is_send_and_sync() {
    assert_send_sync::<PageDirtyTracker>();
}

#[cfg(target_os = "linux")]
#[test]
fn anon_mapping_clean_single_multi_rearm_and_map_fixed_remap() {
    let Some(tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let page = os_page_size();
    let page_u64 = u64_from_usize(page);
    let total_pages = 8usize;
    let total_len = page * total_pages;
    let mapping = OwnedMmap::new_anon(total_len);
    for p in 0..total_pages {
        mapping.write_byte(p * page, 0x11);
    }

    let base = mapping.addr();
    let total_u64 = u64_from_usize(total_len);
    assert!(tracker.track_and_arm_range(base, total_u64));

    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));

    mapping.write_byte(3 * page + 77, 0x42);
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, total_u64),
        Some(vec![(base + 3 * page_u64, base + 4 * page_u64)])
    );
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));

    mapping.write_byte(page + 1, 0x55);
    mapping.write_byte(2 * page + 2, 0x66);
    mapping.write_byte(6 * page + 3, 0x77);
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, total_u64),
        Some(vec![
            (base + page_u64, base + 3 * page_u64),
            (base + 6 * page_u64, base + 7 * page_u64),
        ])
    );
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));

    mapping.remap_page_fixed(4 * page, page);
    mapping.write_byte(4 * page + 5, 0x99);
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), None);

    assert!(tracker.track_and_arm_range(base, total_u64));
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));
    mapping.write_byte(4 * page + 9, 0xAA);
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, total_u64),
        Some(vec![(base + 4 * page_u64, base + 5 * page_u64)])
    );
}

#[cfg(target_os = "linux")]
#[test]
fn guest_buffer_and_large_multi_batch_dirty_scan_track_exact_pages() {
    let Some(tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let page = os_page_size();
    let page_u64 = u64_from_usize(page);
    let total_pages = 400usize;
    let total_bytes = page * total_pages;
    let buf = GuestBuffer::new_zeroed(total_bytes)
        .unwrap_or_else(|err| panic!("GuestBuffer::new_zeroed failed: {err}"));
    let base = buf.addr();
    let total_u64 = u64_from_usize(total_bytes);
    let Some((aligned_start, _)) = PageDirtyTracker::align_page_range(base, total_u64) else {
        panic!("align_page_range failed");
    };
    assert!(tracker.track_and_arm_range(base, total_u64));
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));

    let mut expected = Vec::new();
    for p in (2..total_pages - 2).step_by(2) {
        let off = p * page;
        assert!(buf.write_at(off, &[0xCC]));
        let va = (base + u64_from_usize(off)) & !(page_u64 - 1);
        expected.push((va, va + page_u64));
    }
    let dirty = tracker
        .scan_dirty_and_rearm(base, total_u64)
        .unwrap_or_else(|| panic!("expected dirty intervals"));
    assert_eq!(dirty, expected);
    assert!(dirty.first().is_some_and(|&(s, _)| s >= aligned_start));
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));
}

#[cfg(target_os = "linux")]
#[test]
fn shared_memfd_mapping_clean_dirty_rearm_and_map_fixed_remap() {
    let Some(tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let page = os_page_size();
    let page_u64 = u64_from_usize(page);
    let total_pages = 6usize;
    let total_len = page * total_pages;
    let mapping = OwnedMmap::new_shared_memfd(total_len);
    for p in 0..total_pages {
        mapping.write_byte(p * page, 0x22);
    }

    let base = mapping.addr();
    let total_u64 = u64_from_usize(total_len);
    assert!(tracker.track_and_arm_range(base, total_u64));
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));

    mapping.write_byte(2 * page + 123, 0x88);
    mapping.write_byte(5 * page + 7, 0x99);
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, total_u64),
        Some(vec![
            (base + 2 * page_u64, base + 3 * page_u64),
            (base + 5 * page_u64, base + 6 * page_u64),
        ])
    );
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));

    mapping.remap_page_fixed(page, page);
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), None);

    assert!(tracker.track_and_arm_range(base, total_u64));
    assert_eq!(tracker.scan_dirty_and_rearm(base, total_u64), Some(vec![]));
}

#[cfg(target_os = "linux")]
#[test]
fn invalid_and_unmapped_ranges_fail_gracefully() {
    let Some(tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let page = os_page_size();
    let page_u64 = u64_from_usize(page);
    let temp = OwnedMmap::new_anon(page);
    let unmapped_va = temp.addr();
    drop(temp);

    assert!(!tracker.track_and_arm_range(0, page_u64));
    assert!(!tracker.track_and_arm_range(unmapped_va, 0));
    assert!(!tracker.track_and_arm_range(unmapped_va, page_u64));
    assert_eq!(tracker.scan_dirty_and_rearm(0, page_u64), None);
    assert_eq!(tracker.scan_dirty_and_rearm(unmapped_va, 0), None);
}

#[cfg(target_os = "linux")]
#[test]
fn partial_scan_preserves_dirty_pages_before_unarmed_and_remapped_regions() {
    let Some(tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let page = os_page_size();
    let page_u64 = u64_from_usize(page);
    let total_pages = 8usize;
    let total_len = page * total_pages;
    let mapping = OwnedMmap::new_anon(total_len);
    for p in 0..total_pages {
        mapping.write_byte(p * page, 0x10);
    }

    let base = mapping.addr();
    assert!(tracker.track_and_arm_range(base, 4 * page_u64));
    assert!(tracker.track_and_arm_range(base + 5 * page_u64, 3 * page_u64));
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, 4 * page_u64),
        Some(vec![])
    );
    assert_eq!(
        tracker.scan_dirty_and_rearm(base + 5 * page_u64, 3 * page_u64),
        Some(vec![])
    );

    mapping.write_byte(page + 3, 0xA1);
    mapping.write_byte(3 * page + 7, 0xA2);
    mapping.write_byte(6 * page + 9, 0xA3);

    let (partial_dirty, ok) = tracker.scan_dirty_and_rearm_partial(base, u64_from_usize(total_len));
    assert!(!ok);
    assert_eq!(
        partial_dirty,
        vec![
            (base + page_u64, base + 2 * page_u64),
            (base + 3 * page_u64, base + 4 * page_u64),
        ]
    );
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, 4 * page_u64),
        Some(vec![])
    );
    assert_eq!(
        tracker.scan_dirty_and_rearm(base + 5 * page_u64, 3 * page_u64),
        Some(vec![(base + 6 * page_u64, base + 7 * page_u64)])
    );

    mapping.remap_page_fixed(2 * page, page);
    mapping.write_byte(5, 0xB1);
    let (remap_dirty, remap_ok) = tracker.scan_dirty_and_rearm_partial(base, 4 * page_u64);
    assert!(!remap_ok);
    assert_eq!(remap_dirty, vec![(base, base + page_u64)]);
}

#[cfg(target_os = "linux")]
#[test]
fn partial_scan_preserves_multi_batch_dirty_pages_before_unarmed_tail() {
    let Some(tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let page = os_page_size();
    let page_u64 = u64_from_usize(page);
    let armed_pages = 400usize;
    let total_pages = 420usize;
    let mapping = OwnedMmap::new_anon(total_pages * page);
    for p in 0..total_pages {
        mapping.write_byte(p * page, 0x33);
    }

    let base = mapping.addr();
    let armed_bytes = u64_from_usize(armed_pages * page);
    let total_bytes = u64_from_usize(total_pages * page);
    assert!(tracker.track_and_arm_range(base, armed_bytes));
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, armed_bytes),
        Some(vec![])
    );

    let mut expected = Vec::new();
    for p in (0..armed_pages).step_by(2) {
        mapping.write_byte(p * page + 11, 0xDD);
        let va = base + u64_from_usize(p) * page_u64;
        expected.push((va, va + page_u64));
    }

    let (dirty, ok) = tracker.scan_dirty_and_rearm_partial(base, total_bytes);
    assert!(!ok);
    assert_eq!(dirty, expected);
    assert_eq!(
        tracker.scan_dirty_and_rearm(base, armed_bytes),
        Some(vec![])
    );
}
