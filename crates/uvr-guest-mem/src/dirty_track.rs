// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_long, c_ulong};
#[cfg(target_os = "linux")]
use std::io;
#[cfg(target_os = "linux")]
use std::mem::{offset_of, size_of};
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

#[cfg(target_os = "linux")]
use rustix::fs::{Mode, OFlags, open};

#[cfg(target_os = "linux")]
use crate::vm_io::os_page_size;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_USERFAULTFD: c_long = 323;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const SYS_USERFAULTFD: c_long = 282;

#[cfg(target_os = "linux")]
const UFFD_USER_MODE_ONLY: c_long = 1;
#[cfg(target_os = "linux")]
const UFFD_API: u64 = 0xAA;
#[cfg(target_os = "linux")]
const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;
#[cfg(target_os = "linux")]
const UFFDIO_API: c_ulong = 0xC018_AA3F;
#[cfg(target_os = "linux")]
const UFFDIO_REGISTER: c_ulong = 0xC020_AA00;
#[cfg(target_os = "linux")]
const UFFDIO_WRITEPROTECT: c_ulong = 0xC018_AA06;
#[cfg(target_os = "linux")]
const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
#[cfg(target_os = "linux")]
const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1 << 0;

#[cfg(target_os = "linux")]
const PAGEMAP_SCAN: c_ulong = 0xC060_6610;
#[cfg(target_os = "linux")]
const PM_SCAN_WP_MATCHING: u64 = 1 << 0;
#[cfg(target_os = "linux")]
const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;
#[cfg(target_os = "linux")]
const PAGE_IS_WPALLOWED: u64 = 1 << 0;
#[cfg(target_os = "linux")]
const PAGE_IS_WRITTEN: u64 = 1 << 1;

#[cfg(target_os = "linux")]
const EINTR: i32 = 4;
#[cfg(target_os = "linux")]
const EEXIST: i32 = 17;
#[cfg(target_os = "linux")]
const EINVAL: i32 = 22;

#[cfg(target_os = "linux")]
const SCAN_REGION_BATCH: usize = 4096 / size_of::<PageRegion>();

#[cfg(target_os = "linux")]
#[repr(C)]
struct UffdioApi {
    api: u64,
    features: u64,
    ioctls: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct UffdioRange {
    start: u64,
    len: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct UffdioRegister {
    range: UffdioRange,
    mode: u64,
    ioctls: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct UffdioWriteprotect {
    range: UffdioRange,
    mode: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct PmScanArg {
    size: u64,
    flags: u64,
    start: u64,
    end: u64,
    walk_end: u64,
    vec: u64,
    vec_len: u64,
    max_pages: u64,
    category_inverted: u64,
    category_mask: u64,
    category_anyof_mask: u64,
    return_mask: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct PageRegion {
    start: u64,
    end: u64,
    categories: u64,
}

#[cfg(target_os = "linux")]
const _: () = {
    assert!(size_of::<UffdioApi>() == 24);
    assert!(size_of::<UffdioRange>() == 16);
    assert!(size_of::<UffdioRegister>() == 32);
    assert!(size_of::<UffdioWriteprotect>() == 24);
    assert!(size_of::<PmScanArg>() == 96);
    assert!(size_of::<PageRegion>() == 24);
    assert!(offset_of!(PmScanArg, size) == 0);
    assert!(offset_of!(PmScanArg, flags) == 8);
    assert!(offset_of!(PmScanArg, start) == 16);
    assert!(offset_of!(PmScanArg, end) == 24);
    assert!(offset_of!(PmScanArg, walk_end) == 32);
    assert!(offset_of!(PmScanArg, vec) == 40);
    assert!(offset_of!(PmScanArg, vec_len) == 48);
    assert!(offset_of!(PmScanArg, max_pages) == 56);
    assert!(offset_of!(PmScanArg, category_inverted) == 64);
    assert!(offset_of!(PmScanArg, category_mask) == 72);
    assert!(offset_of!(PmScanArg, category_anyof_mask) == 80);
    assert!(offset_of!(PmScanArg, return_mask) == 88);
    assert!(offset_of!(PageRegion, start) == 0);
    assert!(offset_of!(PageRegion, end) == 8);
    assert!(offset_of!(PageRegion, categories) == 16);
};

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

#[cfg(target_os = "linux")]
fn align_va_range(start_va: u64, byte_len: u64) -> Option<(u64, u64)> {
    if start_va == 0 || byte_len == 0 {
        return None;
    }
    let page_size = u64::try_from(os_page_size()).ok()?;
    if !page_size.is_power_of_two() {
        return None;
    }
    let aligned_start = start_va & !(page_size - 1);
    if aligned_start == 0 {
        return None;
    }
    let raw_end = start_va.checked_add(byte_len)?;
    let aligned_end = raw_end.checked_next_multiple_of(page_size)?;
    (aligned_end > aligned_start).then_some((aligned_start, aligned_end))
}

#[cfg(target_os = "linux")]
fn push_merged_interval(out: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if end <= start {
        return;
    }
    if let Some(last) = out.last_mut()
        && start <= last.1
    {
        last.1 = last.1.max(end);
        return;
    }
    out.push((start, end));
}

#[cfg(target_os = "linux")]
fn harvest_partial_regions(
    regions: &[PageRegion],
    cursor: u64,
    aligned_end: u64,
    dirty: &mut Vec<(u64, u64)>,
) {
    for region in regions {
        if region.start == 0 && region.end == 0 && region.categories == 0 {
            break;
        }
        if (region.categories & PAGE_IS_WPALLOWED) == 0 {
            break;
        }
        if region.start >= cursor
            && region.end <= aligned_end
            && region.end > region.start
            && (region.categories & PAGE_IS_WRITTEN) != 0
        {
            push_merged_interval(dirty, region.start, region.end);
        }
    }
}

#[cfg(target_os = "linux")]
unsafe fn ioctl_retry_eintr<T>(fd: c_int, request: c_ulong, arg: &mut T) -> Result<c_int, i32> {
    loop {
        // SAFETY: Caller guarantees `fd` is a valid owned descriptor, `request` matches `T`, and any indirect pointers inside `arg` (such as `PmScanArg::vec`) point to valid live buffers for the duration of the ioctl.
        let ret = unsafe { ioctl(fd, request, std::ptr::from_mut(arg)) };
        if ret >= 0 {
            return Ok(ret);
        }
        let errno = io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if errno == EINTR {
            continue;
        }
        return Err(errno);
    }
}

#[cfg(target_os = "linux")]
pub struct PageDirtyTracker {
    uffd: OwnedFd,
    pagemap: OwnedFd,
}

#[cfg(target_os = "linux")]
impl PageDirtyTracker {
    #[must_use]
    pub fn new() -> Option<Self> {
        let base_flags = c_long::from((OFlags::CLOEXEC | OFlags::NONBLOCK).bits());
        // SAFETY: Unavoidable because `userfaultfd` has no glibc wrapper; `SYS_USERFAULTFD` takes a single flags argument and returns a new file descriptor or -1 on error.
        let mut raw_fd = unsafe { syscall(SYS_USERFAULTFD, base_flags | UFFD_USER_MODE_ONLY) };
        if raw_fd < 0 && io::Error::last_os_error().raw_os_error() == Some(EINVAL) {
            // SAFETY: Unavoidable because `userfaultfd` has no glibc wrapper; retrying `SYS_USERFAULTFD` without `UFFD_USER_MODE_ONLY` on older kernels that reject it with `EINVAL`.
            raw_fd = unsafe { syscall(SYS_USERFAULTFD, base_flags) };
        }
        let fd_int = c_int::try_from(raw_fd).ok()?;
        if fd_int < 0 {
            return None;
        }
        // SAFETY: `raw_fd >= 0` is a freshly created, uniquely owned `userfaultfd` descriptor returned by the kernel.
        let uffd = unsafe { OwnedFd::from_raw_fd(fd_int) };

        let mut api = UffdioApi {
            api: UFFD_API,
            features: UFFD_FEATURE_WP_ASYNC,
            ioctls: 0,
        };
        // SAFETY: `uffd` is a valid owned descriptor and `api` is an initialized `UffdioApi` UAPI struct with no indirect pointers.
        if unsafe { ioctl_retry_eintr(uffd.as_raw_fd(), UFFDIO_API, &mut api) }.is_err() {
            return None;
        }
        if (api.features & UFFD_FEATURE_WP_ASYNC) == 0 {
            return None;
        }

        let pagemap = open(
            c"/proc/self/pagemap",
            OFlags::RDONLY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .ok()?;

        let mut probe = PmScanArg {
            size: u64::try_from(size_of::<PmScanArg>()).ok()?,
            flags: PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC,
            start: 0,
            end: 0,
            walk_end: 0,
            vec: 0,
            vec_len: 0,
            max_pages: 0,
            category_inverted: PAGE_IS_WPALLOWED,
            category_mask: 0,
            category_anyof_mask: PAGE_IS_WRITTEN | PAGE_IS_WPALLOWED,
            return_mask: PAGE_IS_WRITTEN | PAGE_IS_WPALLOWED,
        };
        // SAFETY: `pagemap` is a valid owned `/proc/self/pagemap` descriptor and `probe` is an initialized `PmScanArg` with `start == end == 0` and `vec_len == 0`, so the kernel reads no indirect output buffer.
        if unsafe { ioctl_retry_eintr(pagemap.as_raw_fd(), PAGEMAP_SCAN, &mut probe) }.is_err() {
            return None;
        }

        Some(Self { uffd, pagemap })
    }

    #[must_use]
    pub fn align_page_range(start_va: u64, byte_len: u64) -> Option<(u64, u64)> {
        align_va_range(start_va, byte_len)
    }

    #[must_use]
    pub fn track_and_arm_range(&self, start_va: u64, byte_len: u64) -> bool {
        let Some((aligned_start, aligned_end)) = align_va_range(start_va, byte_len) else {
            return false;
        };
        let aligned_len = aligned_end - aligned_start;
        let range = UffdioRange {
            start: aligned_start,
            len: aligned_len,
        };
        let mut reg = UffdioRegister {
            range,
            mode: UFFDIO_REGISTER_MODE_WP,
            ioctls: 0,
        };
        // SAFETY: `self.uffd` is a valid owned descriptor and `reg` is an initialized `UffdioRegister` UAPI struct with no indirect pointers.
        match unsafe { ioctl_retry_eintr(self.uffd.as_raw_fd(), UFFDIO_REGISTER, &mut reg) } {
            Ok(_) | Err(EEXIST) => {}
            Err(_) => return false,
        }
        let mut wp = UffdioWriteprotect {
            range,
            mode: UFFDIO_WRITEPROTECT_MODE_WP,
        };
        // SAFETY: `self.uffd` is a valid owned descriptor and `wp` is an initialized `UffdioWriteprotect` UAPI struct with no indirect pointers.
        unsafe { ioctl_retry_eintr(self.uffd.as_raw_fd(), UFFDIO_WRITEPROTECT, &mut wp) }.is_ok()
    }

    #[must_use]
    pub fn scan_dirty_and_rearm_partial(
        &self,
        start_va: u64,
        byte_len: u64,
    ) -> (Vec<(u64, u64)>, bool) {
        let Some((aligned_start, aligned_end)) = align_va_range(start_va, byte_len) else {
            return (Vec::new(), false);
        };
        let Ok(arg_size) = u64::try_from(size_of::<PmScanArg>()) else {
            return (Vec::new(), false);
        };
        let zero_region = PageRegion {
            start: 0,
            end: 0,
            categories: 0,
        };
        let mut regions = [zero_region; SCAN_REGION_BATCH];
        let Ok(vec_addr) = u64::try_from(regions.as_mut_ptr().expose_provenance()) else {
            return (Vec::new(), false);
        };
        let Ok(vec_len) = u64::try_from(regions.len()) else {
            return (Vec::new(), false);
        };
        let mut dirty = Vec::new();
        let mut cursor = aligned_start;

        while cursor < aligned_end {
            let mut arg = PmScanArg {
                size: arg_size,
                flags: PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC,
                start: cursor,
                end: aligned_end,
                walk_end: 0,
                vec: vec_addr,
                vec_len,
                max_pages: 0,
                category_inverted: PAGE_IS_WPALLOWED,
                category_mask: 0,
                category_anyof_mask: PAGE_IS_WRITTEN | PAGE_IS_WPALLOWED,
                return_mask: PAGE_IS_WRITTEN | PAGE_IS_WPALLOWED,
            };
            // SAFETY: `self.pagemap` is a valid owned descriptor, `arg` is an initialized `PmScanArg`, and `arg.vec` carries the exposed provenance of the live, exclusively accessed stack buffer `regions` of `vec_len` initialized `#[repr(C)]` `PageRegion` elements into which the kernel writes at most `vec_len` entries.
            let ioctl_res =
                unsafe { ioctl_retry_eintr(self.pagemap.as_raw_fd(), PAGEMAP_SCAN, &mut arg) };
            let Ok(ret) = ioctl_res else {
                harvest_partial_regions(&regions, cursor, aligned_end, &mut dirty);
                return (dirty, false);
            };
            let Ok(count) = usize::try_from(ret) else {
                return (dirty, false);
            };
            if count > regions.len() {
                return (dirty, false);
            }
            for region in &regions[..count] {
                if (region.categories & PAGE_IS_WPALLOWED) == 0 {
                    return (dirty, false);
                }
                if (region.categories & PAGE_IS_WRITTEN) != 0 {
                    push_merged_interval(&mut dirty, region.start, region.end);
                }
            }
            if arg.walk_end >= aligned_end {
                break;
            }
            if arg.walk_end <= cursor {
                return (dirty, false);
            }
            regions[..count].fill(zero_region);
            cursor = arg.walk_end;
        }
        (dirty, true)
    }

    #[must_use]
    pub fn scan_dirty_and_rearm(&self, start_va: u64, byte_len: u64) -> Option<Vec<(u64, u64)>> {
        let (dirty, ok) = self.scan_dirty_and_rearm_partial(start_va, byte_len);
        ok.then_some(dirty)
    }
}

#[cfg(not(target_os = "linux"))]
pub struct PageDirtyTracker;

#[cfg(not(target_os = "linux"))]
impl PageDirtyTracker {
    #[must_use]
    pub fn new() -> Option<Self> {
        None
    }

    #[must_use]
    pub fn align_page_range(_start_va: u64, _byte_len: u64) -> Option<(u64, u64)> {
        None
    }

    #[must_use]
    pub fn track_and_arm_range(&self, _start_va: u64, _byte_len: u64) -> bool {
        false
    }

    #[must_use]
    pub fn scan_dirty_and_rearm_partial(
        &self,
        _start_va: u64,
        _byte_len: u64,
    ) -> (Vec<(u64, u64)>, bool) {
        (Vec::new(), false)
    }

    #[must_use]
    pub fn scan_dirty_and_rearm(&self, _start_va: u64, _byte_len: u64) -> Option<Vec<(u64, u64)>> {
        None
    }
}
