// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use uvr_gfx_core::BufferHandle;

use crate::abi::align_up_u64;
use crate::error::D3D12XError;

const INITIAL_GPU_VA: u64 = 0x0000_0100_0000_0000;
const GPU_VA_DEFAULT_ALIGN: u64 = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuVaEntry {
    pub resource_handle: u64,
    pub buffer: Option<BufferHandle>,
    pub base_va: u64,
    pub size: u64,
}

#[derive(Debug)]
pub struct GpuVaMap {
    reserved: BTreeMap<u64, u64>,
    entries: BTreeMap<u64, GpuVaEntry>,
    placed: BTreeMap<(u64, u64), GpuVaEntry>,
}

impl Default for GpuVaMap {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuVaMap {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reserved: BTreeMap::new(),
            entries: BTreeMap::new(),
            placed: BTreeMap::new(),
        }
    }

    pub fn allocate_va(&mut self, size: u64, align: u64) -> Result<u64, D3D12XError> {
        if size == 0 || align == 0 || !align.is_power_of_two() {
            return Err(D3D12XError::InvalidArgument);
        }
        let effective_align = align.max(GPU_VA_DEFAULT_ALIGN);
        let reserved_span =
            align_up_u64(size, GPU_VA_DEFAULT_ALIGN).ok_or(D3D12XError::VaSpaceExhausted)?;

        let mut cursor = INITIAL_GPU_VA;
        let mut chosen = None;
        for (&base, &span) in &self.reserved {
            let candidate =
                align_up_u64(cursor, effective_align).ok_or(D3D12XError::VaSpaceExhausted)?;
            let candidate_end = candidate
                .checked_add(reserved_span)
                .ok_or(D3D12XError::VaSpaceExhausted)?;
            if candidate_end <= base {
                chosen = Some(candidate);
                break;
            }
            let block_end = base
                .checked_add(span)
                .ok_or(D3D12XError::VaSpaceExhausted)?;
            if block_end > cursor {
                cursor = block_end;
            }
        }

        let aligned_start = if let Some(va) = chosen {
            va
        } else {
            let candidate =
                align_up_u64(cursor, effective_align).ok_or(D3D12XError::VaSpaceExhausted)?;
            if candidate.checked_add(reserved_span).is_none() {
                return Err(D3D12XError::VaSpaceExhausted);
            }
            candidate
        };

        match self.reserved.entry(aligned_start) {
            Entry::Vacant(slot) => {
                if *slot.insert(reserved_span) != reserved_span {
                    return Err(D3D12XError::VaRangeOverlap {
                        base_va: aligned_start,
                        size: reserved_span,
                    });
                }
            }
            Entry::Occupied(_) => {
                return Err(D3D12XError::VaRangeOverlap {
                    base_va: aligned_start,
                    size: reserved_span,
                });
            }
        }
        Ok(aligned_start)
    }

    pub fn release_va(&mut self, base_va: u64) -> Option<u64> {
        self.reserved.remove(&base_va)
    }

    pub fn insert(&mut self, entry: GpuVaEntry) -> Result<(), D3D12XError> {
        if entry.size == 0 || entry.base_va == 0 {
            return Err(D3D12XError::InvalidArgument);
        }
        let end = entry
            .base_va
            .checked_add(entry.size)
            .ok_or(D3D12XError::VaSpaceExhausted)?;

        if let Some((&prev_base, prev)) = self.entries.range(..=entry.base_va).next_back() {
            let prev_end = prev_base
                .checked_add(prev.size)
                .ok_or(D3D12XError::VaSpaceExhausted)?;
            if prev_end > entry.base_va {
                return Err(D3D12XError::VaRangeOverlap {
                    base_va: entry.base_va,
                    size: entry.size,
                });
            }
        }
        if let Some((&next_base, _)) = self.entries.range(entry.base_va..).next()
            && next_base < end
        {
            return Err(D3D12XError::VaRangeOverlap {
                base_va: entry.base_va,
                size: entry.size,
            });
        }

        match self.entries.entry(entry.base_va) {
            Entry::Vacant(slot) => {
                if slot.insert(entry).base_va != entry.base_va {
                    return Err(D3D12XError::VaRangeOverlap {
                        base_va: entry.base_va,
                        size: entry.size,
                    });
                }
            }
            Entry::Occupied(_) => {
                return Err(D3D12XError::VaRangeOverlap {
                    base_va: entry.base_va,
                    size: entry.size,
                });
            }
        }
        if let Entry::Vacant(slot) = self.reserved.entry(entry.base_va) {
            let span = align_up_u64(entry.size, GPU_VA_DEFAULT_ALIGN).unwrap_or(entry.size);
            if *slot.insert(span) != span {
                return Err(D3D12XError::VaSpaceExhausted);
            }
        }
        Ok(())
    }

    pub fn insert_placed(&mut self, entry: GpuVaEntry) -> Result<(), D3D12XError> {
        if entry.size == 0 || entry.base_va == 0 {
            return Err(D3D12XError::InvalidArgument);
        }
        if entry.base_va.checked_add(entry.size).is_none() {
            return Err(D3D12XError::VaSpaceExhausted);
        }
        match self.placed.entry((entry.base_va, entry.resource_handle)) {
            Entry::Vacant(slot) => {
                if slot.insert(entry).resource_handle != entry.resource_handle {
                    return Err(D3D12XError::HandleSpaceExhausted);
                }
                Ok(())
            }
            Entry::Occupied(_) => Err(D3D12XError::HandleSpaceExhausted),
        }
    }

    pub fn remove(&mut self, base_va: u64) -> Option<GpuVaEntry> {
        let removed = self.entries.remove(&base_va);
        if removed.is_some() && self.reserved.remove(&base_va).is_none() {
            return removed;
        }
        removed
    }

    pub fn remove_placed(&mut self, base_va: u64, resource_handle: u64) -> Option<GpuVaEntry> {
        self.placed.remove(&(base_va, resource_handle))
    }

    pub fn set_buffer(
        &mut self,
        base_va: u64,
        resource_handle: u64,
        is_placed: bool,
        buffer: BufferHandle,
    ) {
        if is_placed {
            if let Some(entry) = self.placed.get_mut(&(base_va, resource_handle)) {
                entry.buffer = Some(buffer);
            }
        } else if let Some(entry) = self.entries.get_mut(&base_va)
            && entry.resource_handle == resource_handle
        {
            entry.buffer = Some(buffer);
        }
    }

    #[must_use]
    pub fn resolve(&self, gpu_va: u64) -> Option<(&GpuVaEntry, u64)> {
        if let Some((&base, entry)) = self.entries.range(..=gpu_va).next_back()
            && let Some(offset) = gpu_va.checked_sub(base)
            && offset < entry.size
        {
            return Some((entry, offset));
        }
        for (&(base, _), entry) in self.placed.range(..=(gpu_va, u64::MAX)).rev() {
            if let Some(offset) = gpu_va.checked_sub(base)
                && offset < entry.size
            {
                return Some((entry, offset));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_gfx_core::BufferHandle;

    use crate::error::D3D12XError;
    use crate::va_map::{GpuVaEntry, GpuVaMap};

    #[test]
    fn gpu_va_map_allocates_reclaims_aliases_placed_and_rejects_invalid() {
        let mut map = GpuVaMap::new();
        assert_eq!(
            map.allocate_va(0, 65_536),
            Err(D3D12XError::InvalidArgument)
        );
        assert_eq!(map.allocate_va(4096, 0), Err(D3D12XError::InvalidArgument));
        assert_eq!(
            map.allocate_va(4096, 300),
            Err(D3D12XError::InvalidArgument)
        );

        let va1 = match map.allocate_va(4096, 256) {
            Ok(va) => va,
            Err(err) => panic!("va1 allocation failed: {err}"),
        };
        let va2 = match map.allocate_va(8192, 65_536) {
            Ok(va) => va,
            Err(err) => panic!("va2 allocation failed: {err}"),
        };
        assert!(va2 >= va1 + 4096);

        let buf1 = BufferHandle::new(NonZeroU64::MIN);
        assert_eq!(
            map.insert(GpuVaEntry {
                resource_handle: 10,
                buffer: Some(buf1),
                base_va: va1,
                size: 4096,
            }),
            Ok(())
        );
        assert_eq!(
            map.insert(GpuVaEntry {
                resource_handle: 20,
                buffer: None,
                base_va: va2,
                size: 8192,
            }),
            Ok(())
        );
        assert_eq!(
            map.insert(GpuVaEntry {
                resource_handle: 30,
                buffer: None,
                base_va: va1,
                size: 4096,
            }),
            Err(D3D12XError::VaRangeOverlap {
                base_va: va1,
                size: 4096,
            })
        );
        assert_eq!(
            map.resolve(va1).map(|(e, off)| (e.resource_handle, off)),
            Some((10, 0))
        );

        assert!(map.remove(va1).is_some());
        assert_eq!(map.resolve(va1), None);
        let va_reclaimed = match map.allocate_va(4096, 256) {
            Ok(va) => va,
            Err(err) => panic!("reclaimed allocation failed: {err}"),
        };
        assert_eq!(va_reclaimed, va1);

        assert_eq!(
            map.insert_placed(GpuVaEntry {
                resource_handle: 40,
                buffer: None,
                base_va: va_reclaimed,
                size: 4096,
            }),
            Ok(())
        );
        assert_eq!(
            map.insert_placed(GpuVaEntry {
                resource_handle: 41,
                buffer: None,
                base_va: va_reclaimed + 512,
                size: 4096,
            }),
            Ok(())
        );
        assert!(map.resolve(va_reclaimed + 1024).is_some());
        assert!(map.remove_placed(va_reclaimed, 40).is_some());
        assert_eq!(
            map.resolve(va_reclaimed + 1024)
                .map(|(e, off)| (e.resource_handle, off)),
            Some((41, 512))
        );
        assert!(map.remove_placed(va_reclaimed + 512, 41).is_some());
        assert!(map.release_va(va_reclaimed).is_some());
    }
}
