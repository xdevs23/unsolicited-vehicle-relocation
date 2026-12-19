// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::c_void;
    use std::ptr;

    const SC_PAGESIZE: i32 = 30;
    const PROT_NONE: i32 = 0x0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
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

    pub(crate) struct GuardedPages {
        base: *mut c_void,
        page_size: usize,
        total_len: usize,
    }

    impl GuardedPages {
        pub(crate) fn new(page_count: usize) -> Self {
            // SAFETY: Unavoidable because Rust std has no safe API for `PROT_NONE` interior pages; `sysconf(_SC_PAGESIZE)` takes a valid POSIX constant.
            let raw_page_size = unsafe { sysconf(SC_PAGESIZE) };
            assert!(
                raw_page_size > 0,
                "sysconf(_SC_PAGESIZE) failed with {raw_page_size}"
            );
            let Ok(page_size) = usize::try_from(raw_page_size) else {
                panic!("sysconf(_SC_PAGESIZE) out of usize range: {raw_page_size}");
            };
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
    }

    impl Drop for GuardedPages {
        fn drop(&mut self) {
            // SAFETY: Unavoidable to release the anonymous `mmap` allocation owned by `self`; `base` and `total_len` match the exact region returned by `mmap`.
            let rc = unsafe { munmap(self.base, self.total_len) };
            assert_eq!(rc, 0);
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux::GuardedPages;
