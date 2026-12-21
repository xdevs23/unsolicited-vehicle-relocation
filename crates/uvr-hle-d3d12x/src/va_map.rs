// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::iter::Peekable;

use uvr_gfx_core::BufferHandle;
use uvr_runtime_core::{GPU_VA_40BIT_LIMIT, UMA_VA_LIMIT};

use crate::abi::align_up_u64;
use crate::error::D3D12XError;

const INITIAL_GPU_VA: u64 = UMA_VA_LIMIT;
const GPU_VA_LIMIT: u64 = GPU_VA_40BIT_LIMIT;
const GPU_VA_DEFAULT_ALIGN: u64 = 65_536;

fn next_occupied_span<I, J>(
    reserved: &mut Peekable<I>,
    placed: &mut Peekable<J>,
) -> Option<(u64, u64)>
where
    I: Iterator<Item = (u64, u64)>,
    J: Iterator<Item = (u64, u64)>,
{
    match (reserved.peek(), placed.peek()) {
        (Some(&(r_base, _)), Some(&(p_base, _))) if r_base <= p_base => reserved.next(),
        (_, Some(_)) => placed.next(),
        (Some(_), None) => reserved.next(),
        (None, None) => None,
    }
}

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
    generation: u64,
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
            generation: 0,
        }
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn allocate_va(&mut self, size: u64, align: u64) -> Result<u64, D3D12XError> {
        if size == 0 || align == 0 || !align.is_power_of_two() {
            return Err(D3D12XError::InvalidArgument);
        }
        let effective_align = align.max(GPU_VA_DEFAULT_ALIGN);
        let reserved_span =
            align_up_u64(size, GPU_VA_DEFAULT_ALIGN).ok_or(D3D12XError::VaSpaceExhausted)?;

        let mut cursor = INITIAL_GPU_VA;
        let mut reserved_iter = self
            .reserved
            .iter()
            .map(|(&base, &span)| (base, span))
            .peekable();
        let mut placed_iter = self
            .placed
            .iter()
            .map(|(&(base, _), entry)| (base, entry.size))
            .peekable();
        let mut chosen = None;
        while let Some((base, span)) = next_occupied_span(&mut reserved_iter, &mut placed_iter) {
            let candidate =
                align_up_u64(cursor, effective_align).ok_or(D3D12XError::VaSpaceExhausted)?;
            let candidate_end = candidate
                .checked_add(reserved_span)
                .ok_or(D3D12XError::VaSpaceExhausted)?;
            if candidate_end > GPU_VA_LIMIT {
                return Err(D3D12XError::VaSpaceExhausted);
            }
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
            let candidate_end = candidate
                .checked_add(reserved_span)
                .ok_or(D3D12XError::VaSpaceExhausted)?;
            if candidate_end > GPU_VA_LIMIT {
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
        self.bump_generation();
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
                self.bump_generation();
                Ok(())
            }
            Entry::Occupied(_) => Err(D3D12XError::HandleSpaceExhausted),
        }
    }

    pub fn remove(&mut self, base_va: u64) -> Option<GpuVaEntry> {
        let removed = self.entries.remove(&base_va);
        if removed.is_some() {
            self.bump_generation();
            if self.reserved.remove(&base_va).is_none() {
                return removed;
            }
        }
        removed
    }

    pub fn remove_placed(&mut self, base_va: u64, resource_handle: u64) -> Option<GpuVaEntry> {
        let removed = self.placed.remove(&(base_va, resource_handle));
        if removed.is_some() {
            self.bump_generation();
        }
        removed
    }

    pub fn set_buffer(
        &mut self,
        base_va: u64,
        resource_handle: u64,
        is_placed: bool,
        buffer: BufferHandle,
    ) {
        let entry = if is_placed {
            self.placed.get_mut(&(base_va, resource_handle))
        } else {
            self.entries
                .get_mut(&base_va)
                .filter(|entry| entry.resource_handle == resource_handle)
        };
        if let Some(entry) = entry
            && entry.buffer != Some(buffer)
        {
            entry.buffer = Some(buffer);
            self.bump_generation();
        }
    }

    pub fn all_entries(&self) -> impl Iterator<Item = (&GpuVaEntry, bool)> {
        self.entries
            .values()
            .map(|entry| (entry, true))
            .chain(self.placed.values().map(|entry| (entry, false)))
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
    use uvr_runtime_core::{GPU_VA_40BIT_LIMIT, UMA_VA_LIMIT};

    use crate::error::D3D12XError;
    use crate::va_map::{GpuVaEntry, GpuVaMap};

    #[test]
    fn gpu_va_map_allocates_reclaims_aliases_placed_and_rejects_invalid() {
        let mut map = GpuVaMap::new();
        assert!(matches!(
            map.allocate_va(0, 65_536),
            Err(D3D12XError::InvalidArgument)
        ));
        assert!(matches!(
            map.allocate_va(4096, 0),
            Err(D3D12XError::InvalidArgument)
        ));
        assert!(matches!(
            map.allocate_va(4096, 300),
            Err(D3D12XError::InvalidArgument)
        ));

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
        assert!(
            map.insert(GpuVaEntry {
                resource_handle: 10,
                buffer: Some(buf1),
                base_va: va1,
                size: 4096,
            })
            .is_ok()
        );
        assert!(
            map.insert(GpuVaEntry {
                resource_handle: 20,
                buffer: None,
                base_va: va2,
                size: 8192,
            })
            .is_ok()
        );
        assert!(matches!(
            map.insert(GpuVaEntry {
                resource_handle: 30,
                buffer: None,
                base_va: va1,
                size: 4096,
            }),
            Err(D3D12XError::VaRangeOverlap { base_va, size })
                if base_va == va1 && size == 4096
        ));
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

        assert!(
            map.insert_placed(GpuVaEntry {
                resource_handle: 40,
                buffer: None,
                base_va: va_reclaimed,
                size: 4096,
            })
            .is_ok()
        );
        assert!(
            map.insert_placed(GpuVaEntry {
                resource_handle: 41,
                buffer: None,
                base_va: va_reclaimed + 512,
                size: 4096,
            })
            .is_ok()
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

    #[test]
    fn gpu_va_map_stays_within_40_bit_partition_and_exhausts_at_limit() {
        let mut map = GpuVaMap::new();
        let va = match map.allocate_va(4096, 65_536) {
            Ok(va) => va,
            Err(err) => panic!("initial allocation failed: {err}"),
        };
        assert_eq!(va, UMA_VA_LIMIT);
        assert!((UMA_VA_LIMIT..GPU_VA_40BIT_LIMIT).contains(&va));
        assert_eq!(va >> 40, 0);
        assert!(map.release_va(va).is_some());

        let total_span = GPU_VA_40BIT_LIMIT - UMA_VA_LIMIT;
        assert!(matches!(
            map.allocate_va(total_span + 65_536, 65_536),
            Err(D3D12XError::VaSpaceExhausted)
        ));
        let full = match map.allocate_va(total_span, 65_536) {
            Ok(va) => va,
            Err(err) => panic!("full 40-bit partition allocation failed: {err}"),
        };
        assert_eq!(full, UMA_VA_LIMIT);
        assert!(matches!(
            map.allocate_va(65_536, 65_536),
            Err(D3D12XError::VaSpaceExhausted)
        ));
        assert!(
            map.insert(GpuVaEntry {
                resource_handle: 99,
                buffer: None,
                base_va: 0x0000_7000_0000_0000,
                size: 65_536,
            })
            .is_ok()
        );
        assert!(matches!(
            map.allocate_va(65_536, 65_536),
            Err(D3D12XError::VaSpaceExhausted)
        ));
        assert!(map.release_va(full).is_some());
        let after_release = match map.allocate_va(65_536, 65_536) {
            Ok(va) => va,
            Err(err) => panic!("allocation with high inserted entry failed: {err}"),
        };
        assert_eq!(after_release, UMA_VA_LIMIT);
        assert!(after_release + 65_536 <= GPU_VA_40BIT_LIMIT);
    }

    #[test]
    fn gpu_va_map_allocate_skips_ranges_occupied_by_placed_entries() {
        let mut map = GpuVaMap::new();
        assert!(
            map.insert_placed(GpuVaEntry {
                resource_handle: 70,
                buffer: None,
                base_va: UMA_VA_LIMIT,
                size: 0x2_0000,
            })
            .is_ok()
        );
        assert!(
            map.insert_placed(GpuVaEntry {
                resource_handle: 71,
                buffer: None,
                base_va: UMA_VA_LIMIT + 0x1_0000,
                size: 0x1_0000,
            })
            .is_ok()
        );
        assert!(
            map.insert_placed(GpuVaEntry {
                resource_handle: 72,
                buffer: None,
                base_va: UMA_VA_LIMIT + 0x3_0000,
                size: 4096,
            })
            .is_ok()
        );

        let first = match map.allocate_va(65_536, 65_536) {
            Ok(va) => va,
            Err(err) => panic!("allocation after initial placed span failed: {err}"),
        };
        assert_eq!(first, UMA_VA_LIMIT + 0x2_0000);

        let second = match map.allocate_va(65_536, 65_536) {
            Ok(va) => va,
            Err(err) => panic!("allocation skipping second placed span failed: {err}"),
        };
        assert_eq!(second, UMA_VA_LIMIT + 0x4_0000);
        assert!(second + 65_536 <= GPU_VA_40BIT_LIMIT);
    }
}
