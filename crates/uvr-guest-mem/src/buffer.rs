// SPDX-License-Identifier: MIT

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::{self, NonNull};

use crate::error::GuestMemError;

const GUEST_BUFFER_ALIGN: usize = 64;

pub struct GuestBuffer {
    ptr: NonNull<u8>,
    len: usize,
    layout: Option<Layout>,
}

// SAFETY: `GuestBuffer` exclusively owns its heap allocation and all concurrent guest accesses are synchronized by caller API contracts and Rust mutexes.
unsafe impl Send for GuestBuffer {}
// SAFETY: Shared references to `GuestBuffer` only expose its address or copy bounded slices under caller synchronization.
unsafe impl Sync for GuestBuffer {}

impl GuestBuffer {
    pub fn new_zeroed(len: usize) -> Result<Self, GuestMemError> {
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
                layout: None,
            });
        }
        let layout = Layout::from_size_align(len, GUEST_BUFFER_ALIGN)
            .map_err(|_| GuestMemError::AllocationFailed)?;
        // SAFETY: `layout.size() > 0` and alignment is a valid power of two; std provides no `noalias`-free raw aligned buffer type for guest pointers.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(GuestMemError::AllocationFailed);
        };
        Ok(Self {
            ptr,
            len,
            layout: Some(layout),
        })
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, GuestMemError> {
        let buf = Self::new_zeroed(data.len())?;
        if !buf.is_empty() && !buf.write_at(0, data) {
            return Err(GuestMemError::AllocationFailed);
        }
        Ok(buf)
    }

    #[must_use]
    pub fn addr(&self) -> u64 {
        u64::try_from(self.ptr.as_ptr().addr()).unwrap_or(0)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn read_at(&self, offset: usize, len: usize) -> Option<Vec<u8>> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        out.resize(len, 0);
        if len > 0 {
            // SAFETY: Unavoidable because `GuestBuffer` intentionally avoids creating `&[u8]` over guest-visible memory; `[offset, offset + len)` lies inside the live allocation owned by `self` and does not overlap `out`.
            unsafe {
                ptr::copy_nonoverlapping(self.ptr.as_ptr().add(offset), out.as_mut_ptr(), len);
            }
        }
        Some(out)
    }

    #[must_use]
    pub fn write_at(&self, offset: usize, data: &[u8]) -> bool {
        let Some(end) = offset.checked_add(data.len()) else {
            return false;
        };
        if end > self.len {
            return false;
        }
        if !data.is_empty() {
            // SAFETY: Unavoidable because `GuestBuffer` intentionally avoids creating `&mut [u8]` over guest-visible memory; `[offset, offset + data.len())` lies inside the live allocation owned by `self` and does not overlap `data`.
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.as_ptr().add(offset), data.len());
            }
        }
        true
    }
}

impl Drop for GuestBuffer {
    fn drop(&mut self) {
        if let Some(layout) = self.layout {
            // SAFETY: `self.ptr` was allocated with `alloc_zeroed(layout)` and is freed exactly once on drop.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}
