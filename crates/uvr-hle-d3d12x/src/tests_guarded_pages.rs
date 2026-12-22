// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{c_char, c_int, c_uint, c_void};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::ptr;

    use uvr_guest_mem::os_page_size;

    const PROT_NONE: i32 = 0x0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_FIXED: i32 = 0x10;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MFD_CLOEXEC: c_uint = 0x0001;

    unsafe extern "C" {
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn ftruncate(fd: c_int, length: i64) -> c_int;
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

    pub(crate) struct GuardedPages {
        base: *mut c_void,
        page_size: usize,
        total_len: usize,
        mapped: Vec<bool>,
    }

    impl GuardedPages {
        pub(crate) fn new(page_count: usize) -> Self {
            let page_size = os_page_size();
            assert!(page_size > 0, "os_page_size returned zero");
            let Some(total_len) = page_size.checked_mul(page_count) else {
                panic!("page_count overflowed total mapping length");
            };
            assert!(total_len > 0);
            // SAFETY: Unavoidable because safe heap buffers cannot have interior `PROT_NONE` holes; anonymous private mapping with `fd = -1` and `offset = 0` allocates fresh owned pages.
            let base = unsafe {
                mmap(
                    ptr::null_mut(),
                    total_len,
                    PROT_READ | PROT_WRITE,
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
                mapped: vec![true; page_count],
            }
        }

        pub(crate) fn addr(&self) -> u64 {
            match u64::try_from(self.base.addr()) {
                Ok(va) => va,
                Err(err) => panic!("mapped address out of u64 range: {err}"),
            }
        }

        pub(crate) const fn page_size(&self) -> usize {
            self.page_size
        }

        pub(crate) fn write_page(&self, page_index: usize, data: &[u8]) {
            assert_eq!(data.len(), self.page_size);
            let Some(offset) = page_index.checked_mul(self.page_size) else {
                panic!("page_index overflow");
            };
            assert!(offset + self.page_size <= self.total_len);
            // SAFETY: Unavoidable because `GuardedPages` owns raw `mmap` memory without creating overlapping Rust references; destination `[offset, offset + page_size)` is writable and disjoint from `data`.
            unsafe {
                ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.base.cast::<u8>().add(offset),
                    self.page_size,
                );
            }
        }

        pub(crate) fn protect_none(&self, page_index: usize) {
            let Some(offset) = page_index.checked_mul(self.page_size) else {
                panic!("page_index overflow");
            };
            assert!(offset + self.page_size <= self.total_len);
            // SAFETY: Unavoidable because Rust std has no safe `mprotect` wrapper; `[offset, offset + page_size)` is page-aligned and lies strictly inside the mapping owned by `self`.
            let rc = unsafe { mprotect(self.base.byte_add(offset), self.page_size, PROT_NONE) };
            assert_eq!(rc, 0);
        }

        pub(crate) fn protect_rw(&self, page_index: usize) {
            let Some(offset) = page_index.checked_mul(self.page_size) else {
                panic!("page_index overflow");
            };
            assert!(offset + self.page_size <= self.total_len);
            // SAFETY: Unavoidable because Rust std has no safe `mprotect` wrapper; `[offset, offset + page_size)` is page-aligned and lies strictly inside the mapping owned by `self`.
            let rc = unsafe {
                mprotect(
                    self.base.byte_add(offset),
                    self.page_size,
                    PROT_READ | PROT_WRITE,
                )
            };
            assert_eq!(rc, 0);
        }

        pub(crate) fn map_ro_file_page(&self, page_index: usize) {
            let Some(offset) = page_index.checked_mul(self.page_size) else {
                panic!("page_index overflow");
            };
            assert!(offset + self.page_size <= self.total_len);
            let file = std::fs::File::open("/proc/self/exe")
                .unwrap_or_else(|err| panic!("open /proc/self/exe failed: {err}"));
            // SAFETY: Replacing one page inside the mapping owned by `self` with a read-only shared file mapping via `MAP_FIXED` so `UFFDIO_REGISTER` fails deterministically on that page.
            let remapped = unsafe {
                mmap(
                    self.base.byte_add(offset),
                    self.page_size,
                    PROT_READ,
                    MAP_SHARED | MAP_FIXED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_eq!(remapped, self.base.wrapping_byte_add(offset));
        }

        pub(crate) fn remap_page_fixed(&self, page_index: usize) {
            let Some(offset) = page_index.checked_mul(self.page_size) else {
                panic!("page_index overflow");
            };
            assert!(offset + self.page_size <= self.total_len);
            // SAFETY: Replacing one page inside the anonymous mapping owned by `self` with a fresh anonymous VMA via `MAP_FIXED`.
            let remapped = unsafe {
                mmap(
                    self.base.byte_add(offset),
                    self.page_size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                    -1,
                    0,
                )
            };
            assert_eq!(remapped, self.base.wrapping_byte_add(offset));
        }

        pub(crate) fn unmap_page(&mut self, page_index: usize) {
            assert!(self.mapped.get(page_index).copied().unwrap_or(false));
            let Some(offset) = page_index.checked_mul(self.page_size) else {
                panic!("page_index overflow");
            };
            assert!(offset + self.page_size <= self.total_len);
            self.mapped[page_index] = false;
            // SAFETY: Unmapping one owned interior page of `self`; `self.mapped[page_index]` is cleared so `Drop` will not unmap this address again if another thread later reuses it.
            let rc = unsafe { munmap(self.base.byte_add(offset), self.page_size) };
            assert_eq!(rc, 0);
        }
    }

    impl Drop for GuardedPages {
        fn drop(&mut self) {
            let mut idx = 0usize;
            while idx < self.mapped.len() {
                if !self.mapped[idx] {
                    idx += 1;
                    continue;
                }
                let run_start = idx;
                while idx < self.mapped.len() && self.mapped[idx] {
                    idx += 1;
                }
                let offset = run_start * self.page_size;
                let len = (idx - run_start) * self.page_size;
                // SAFETY: Unavoidable to release only the still-owned contiguous runs of `self`'s `mmap` allocation without touching interior holes already returned to the kernel via `unmap_page`.
                let rc = unsafe { munmap(self.base.byte_add(offset), len) };
                assert_eq!(rc, 0);
            }
        }
    }

    pub(crate) struct SharedMemfdAlias {
        _fd: OwnedFd,
        base_a: *mut c_void,
        base_b: *mut c_void,
        page_size: usize,
        total_len: usize,
    }

    impl SharedMemfdAlias {
        pub(crate) fn new(page_count: usize) -> Self {
            let page_size = os_page_size();
            assert!(page_size > 0);
            let Some(total_len) = page_size.checked_mul(page_count) else {
                panic!("page_count overflow");
            };
            assert!(total_len > 0);
            let Ok(len_i64) = i64::try_from(total_len) else {
                panic!("total_len exceeds i64");
            };
            // SAFETY: Creating a private anonymous memfd in test helper; returned fd is checked >= 0.
            let raw_fd = unsafe { memfd_create(c"uvr-d3d12x-alias-test".as_ptr(), MFD_CLOEXEC) };
            assert!(raw_fd >= 0);
            // SAFETY: `raw_fd >= 0` is a freshly created uniquely owned file descriptor.
            let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            // SAFETY: Sizing the freshly created memfd owned by `fd` to `len_i64`.
            assert_eq!(unsafe { ftruncate(fd.as_raw_fd(), len_i64) }, 0);
            // SAFETY: Mapping the owned memfd at two independent shared virtual addresses; returned pointers are checked against `MAP_FAILED`.
            let base_a = unsafe {
                mmap(
                    ptr::null_mut(),
                    total_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    fd.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(base_a, ptr::without_provenance_mut(usize::MAX));
            // SAFETY: Mapping the same owned memfd a second time at an independent virtual address to exercise physical aliasing.
            let base_b = unsafe {
                mmap(
                    ptr::null_mut(),
                    total_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    fd.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(base_b, ptr::without_provenance_mut(usize::MAX));
            assert_ne!(base_a, base_b);
            Self {
                _fd: fd,
                base_a,
                base_b,
                page_size,
                total_len,
            }
        }

        pub(crate) fn addr_a(&self) -> u64 {
            u64::try_from(self.base_a.addr())
                .unwrap_or_else(|err| panic!("addr_a out of u64 range: {err}"))
        }

        pub(crate) const fn page_size(&self) -> usize {
            self.page_size
        }

        pub(crate) fn write_via_a(&self, offset: usize, data: &[u8]) {
            assert!(offset + data.len() <= self.total_len);
            // SAFETY: `[offset, offset + data.len())` lies strictly inside writable mapping `base_a`.
            unsafe {
                ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.base_a.cast::<u8>().add(offset),
                    data.len(),
                );
            }
        }

        pub(crate) fn write_via_b(&self, offset: usize, data: &[u8]) {
            assert!(offset + data.len() <= self.total_len);
            // SAFETY: `[offset, offset + data.len())` lies strictly inside writable mapping `base_b`.
            unsafe {
                ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.base_b.cast::<u8>().add(offset),
                    data.len(),
                );
            }
        }
    }

    impl Drop for SharedMemfdAlias {
        fn drop(&mut self) {
            // SAFETY: Unmapping both shared mappings created by `SharedMemfdAlias::new`.
            assert_eq!(unsafe { munmap(self.base_a, self.total_len) }, 0);
            // SAFETY: Unmapping the second shared mapping created by `SharedMemfdAlias::new`.
            assert_eq!(unsafe { munmap(self.base_b, self.total_len) }, 0);
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux::{GuardedPages, SharedMemfdAlias};
