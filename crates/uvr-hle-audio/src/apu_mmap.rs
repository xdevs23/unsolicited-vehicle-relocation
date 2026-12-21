// SPDX-License-Identifier: MIT

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("uvr-hle-audio requires x86_64 Linux");

use std::ffi::c_void;
use std::io;
use std::num::NonZeroU64;
use std::ptr;
use std::sync::OnceLock;

use crate::error::AudioError;

const SC_PAGESIZE: i32 = 30;
const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_32BIT: i32 = 0x40;

static HOST_PAGE_SIZE: OnceLock<u64> = OnceLock::new();

// SAFETY: Standard Linux x86_64 libc symbols linked by std; no safe std equivalents exist for
// page-aligned anonymous memory mappings (`mmap`, `munmap`, `sysconf`).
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
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

fn map_failed_ptr() -> *mut c_void {
    ptr::without_provenance_mut(usize::MAX)
}

pub(crate) fn host_page_size() -> Result<u64, AudioError> {
    if let Some(&cached) = HOST_PAGE_SIZE.get() {
        return Ok(cached);
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` takes a valid POSIX constant and dereferences no pointers.
    let raw = unsafe { sysconf(SC_PAGESIZE) };
    let size = u64::try_from(raw)
        .ok()
        .filter(|&page| page > 0 && page.is_power_of_two())
        .ok_or(AudioError::SystemPageSizeUnavailable)?;
    if HOST_PAGE_SIZE.set(size).is_err()
        && let Some(&existing) = HOST_PAGE_SIZE.get()
    {
        return Ok(existing);
    }
    Ok(size)
}

pub(crate) struct MappedApuRegion {
    base: u64,
    size: u64,
}

impl MappedApuRegion {
    pub(crate) fn allocate(requested_bytes: u64) -> Result<Self, AudioError> {
        let page = host_page_size()?;
        let rounded = requested_bytes
            .max(page)
            .checked_add(page - 1)
            .map(|sum| sum & !(page - 1))
            .ok_or(AudioError::Overflow)?;
        let len = usize::try_from(rounded).map_err(|_| AudioError::Overflow)?;

        let prot = PROT_READ | PROT_WRITE;
        // SAFETY: Anonymous private `mmap` with `addr = NULL` and `fd = -1` creates a fresh
        // OS-owned zero-initialized mapping; no safe std API exposes `MAP_32BIT` page mappings.
        let mut raw = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                prot,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                -1,
                0,
            )
        };
        if raw == map_failed_ptr() {
            // SAFETY: Anonymous private `mmap` fallback with `addr = NULL` and `fd = -1` creates
            // a fresh OS-owned zero-initialized mapping when low 2 GiB VA is unavailable.
            raw = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    prot,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
        }
        if raw == map_failed_ptr() || raw.is_null() {
            return Err(AudioError::MmapFailed {
                source: io::Error::last_os_error(),
            });
        }
        let base = u64::try_from(raw.expose_provenance()).map_err(|_| AudioError::Overflow)?;
        Ok(Self {
            base,
            size: rounded,
        })
    }

    #[must_use]
    pub(crate) const fn base(&self) -> u64 {
        self.base
    }

    #[must_use]
    pub(crate) const fn size(&self) -> u64 {
        self.size
    }

    #[must_use]
    pub(crate) fn contains_range(&self, addr: u64, len: u64) -> bool {
        let Some(end) = self.base.checked_add(self.size) else {
            return false;
        };
        let Some(req_end) = addr.checked_add(len) else {
            return false;
        };
        addr >= self.base && req_end <= end && (len > 0 || addr < end)
    }
}

impl Drop for MappedApuRegion {
    fn drop(&mut self) {
        if let (Ok(addr), Ok(len)) = (usize::try_from(self.base), usize::try_from(self.size))
            && addr != 0
            && len != 0
        {
            let ptr = ptr::with_exposed_provenance_mut::<c_void>(addr);
            // SAFETY: `self.base` and `self.size` were returned by `mmap` in `Self::allocate` and
            // are unmapped exactly once when `MappedApuRegion` drops.
            let rc = unsafe { munmap(ptr, len) };
            if rc != 0 {
                eprintln!(
                    "uvr-hle-audio: munmap failed: {}",
                    io::Error::last_os_error()
                );
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FreeRange {
    pub(crate) start: u64,
    pub(crate) size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PowerOfTwoAlignment(u64);

impl PowerOfTwoAlignment {
    pub(crate) const fn new(value: u64) -> Option<Self> {
        if value.is_power_of_two() {
            Some(Self(value))
        } else {
            None
        }
    }

    pub(crate) const fn mask(self) -> u64 {
        self.0 - 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ApuBlock {
    pub(crate) heap_index: usize,
    pub(crate) raw_start: u64,
    pub(crate) raw_size: NonZeroU64,
}

pub(crate) struct ShapeRegionEntry {
    pub(crate) region: MappedApuRegion,
    pub(crate) apu_base: u32,
}

impl ShapeRegionEntry {
    pub(crate) fn va_to_apu(&self, va: u64) -> Option<u32> {
        if !self.region.contains_range(va, 0) {
            return None;
        }
        let offset = u32::try_from(va.checked_sub(self.region.base())?).ok()?;
        self.apu_base.checked_add(offset)
    }

    pub(crate) fn apu_to_va(&self, apu_addr: u32) -> Option<u64> {
        let size_u32 = u32::try_from(self.region.size()).ok()?;
        let end = self.apu_base.checked_add(size_u32)?;
        if apu_addr < self.apu_base || apu_addr >= end {
            return None;
        }
        let offset = u64::from(apu_addr - self.apu_base);
        self.region.base().checked_add(offset)
    }
}

pub(crate) struct ApuHeap {
    pub(crate) region: MappedApuRegion,
    pub(crate) apu_base: u32,
    free_ranges: Vec<FreeRange>,
}

impl ApuHeap {
    pub(crate) fn new(region: MappedApuRegion, apu_base: u32) -> Self {
        let initial = FreeRange {
            start: region.base(),
            size: region.size(),
        };
        Self {
            region,
            apu_base,
            free_ranges: vec![initial],
        }
    }

    pub(crate) fn va_to_apu(&self, va: u64) -> Option<u32> {
        if !self.region.contains_range(va, 0) {
            return None;
        }
        let offset = u32::try_from(va.checked_sub(self.region.base())?).ok()?;
        self.apu_base.checked_add(offset)
    }

    pub(crate) fn apu_to_va(&self, apu_addr: u32) -> Option<u64> {
        let size_u32 = u32::try_from(self.region.size()).ok()?;
        let end = self.apu_base.checked_add(size_u32)?;
        if apu_addr < self.apu_base || apu_addr >= end {
            return None;
        }
        let offset = u64::from(apu_addr - self.apu_base);
        self.region.base().checked_add(offset)
    }

    pub(crate) fn allocate(
        &mut self,
        size: NonZeroU64,
        alignment: PowerOfTwoAlignment,
    ) -> Option<(u64, u32)> {
        let size = size.get();
        let mask = alignment.mask();
        for idx in 0..self.free_ranges.len() {
            let range = self.free_ranges[idx];
            let aligned = range.start.checked_add(mask)? & !mask;
            let end = aligned.checked_add(size)?;
            let range_end = range.start.checked_add(range.size)?;
            if end <= range_end {
                let apu_addr = self.va_to_apu(aligned)?;
                let removed = self.free_ranges.remove(idx);
                let tail_size = range_end - end;
                if tail_size > 0 {
                    self.free_ranges.insert(
                        idx,
                        FreeRange {
                            start: end,
                            size: tail_size,
                        },
                    );
                }
                let head_size = aligned - removed.start;
                if head_size > 0 {
                    self.free_ranges.insert(
                        idx,
                        FreeRange {
                            start: removed.start,
                            size: head_size,
                        },
                    );
                }
                return Some((aligned, apu_addr));
            }
        }
        None
    }

    pub(crate) fn release(&mut self, start: u64, size: NonZeroU64) {
        let size = size.get();
        let insert_pos = self
            .free_ranges
            .partition_point(|range| range.start < start);
        self.free_ranges
            .insert(insert_pos, FreeRange { start, size });
        let mut merged: Vec<FreeRange> = Vec::with_capacity(self.free_ranges.len());
        for range in self.free_ranges.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.start.checked_add(last.size) == Some(range.start)
            {
                last.size = last.size.saturating_add(range.size);
                continue;
            }
            merged.push(range);
        }
        self.free_ranges = merged;
    }
}
