// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::iter::Peekable;
use std::ops::Bound;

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

const PLACED_SIZE_BUCKETS: usize = 64;

const fn placed_bucket_index(size: u64) -> u32 {
    size.ilog2()
}

const fn placed_bucket_max_offset(bucket: u32) -> u64 {
    (u64::MAX >> (u64::BITS - 1 - bucket)).saturating_sub(1)
}

#[derive(Debug)]
pub struct GpuVaMap {
    reserved: BTreeMap<u64, u64>,
    entries: BTreeMap<u64, GpuVaEntry>,
    placed: BTreeMap<(u64, u64), GpuVaEntry>,
    placed_buckets: [BTreeMap<(u64, u64), u64>; PLACED_SIZE_BUCKETS],
    placed_bucket_mask: u64,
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
            placed_buckets: [const { BTreeMap::new() }; PLACED_SIZE_BUCKETS],
            placed_bucket_mask: 0,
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
                let bucket = placed_bucket_index(entry.size);
                if let Ok(bucket_idx) = usize::try_from(bucket) {
                    self.placed_buckets[bucket_idx]
                        .extend([((entry.base_va, entry.resource_handle), entry.size)]);
                    self.placed_bucket_mask |= 1u64 << bucket;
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
            self.reserved.retain(|&key, _| key != base_va);
        }
        removed
    }

    pub fn remove_placed(&mut self, base_va: u64, resource_handle: u64) -> Option<GpuVaEntry> {
        let removed = self.placed.remove(&(base_va, resource_handle));
        if let Some(entry) = removed {
            let bucket = placed_bucket_index(entry.size);
            if let Ok(bucket_idx) = usize::try_from(bucket) {
                let bucket_map = &mut self.placed_buckets[bucket_idx];
                bucket_map.retain(|&key, _| key != (base_va, resource_handle));
                if bucket_map.is_empty() {
                    self.placed_bucket_mask &= !(1u64 << bucket);
                }
            }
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

    pub(crate) fn entries_at(&self, base_va: u64) -> impl Iterator<Item = (&GpuVaEntry, bool)> {
        self.entries
            .get(&base_va)
            .map(|entry| (entry, true))
            .into_iter()
            .chain(
                self.placed
                    .range((base_va, 0)..=(base_va, u64::MAX))
                    .map(|(_, entry)| (entry, false)),
            )
    }

    #[must_use]
    pub(crate) fn next_base_after(&self, gpu_va: u64, limit: u64) -> Option<u64> {
        if gpu_va >= limit {
            return None;
        }
        let committed = self
            .entries
            .range((Bound::Excluded(gpu_va), Bound::Excluded(limit)))
            .next()
            .map(|(&base, _)| base);
        let placed = self
            .placed
            .range((
                Bound::Excluded((gpu_va, u64::MAX)),
                Bound::Excluded((limit, 0)),
            ))
            .next()
            .map(|(&(base, _), _)| base);
        match (committed, placed) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    #[must_use]
    pub(crate) fn has_overlap(&self, start: u64, end: u64) -> bool {
        let mut found = false;
        self.for_each_overlapping(start, end, |_| found = true);
        found
    }

    pub fn for_each_overlapping(&self, start: u64, end: u64, mut visit: impl FnMut(&GpuVaEntry)) {
        if start >= end {
            return;
        }
        if let Some((_, entry)) = self.entries.range(..start).next_back()
            && entry.base_va.saturating_add(entry.size) > start
        {
            visit(entry);
        }
        for (_, entry) in self.entries.range(start..end) {
            visit(entry);
        }
        let mut mask = self.placed_bucket_mask;
        while mask != 0 {
            let bucket = mask.trailing_zeros();
            mask &= mask - 1;
            let min_base = start.saturating_sub(placed_bucket_max_offset(bucket));
            if min_base >= end {
                continue;
            }
            let Ok(bucket_idx) = usize::try_from(bucket) else {
                continue;
            };
            for (&key, &size) in self.placed_buckets[bucket_idx].range((min_base, 0)..(end, 0)) {
                if key.0.saturating_add(size) > start
                    && let Some(entry) = self.placed.get(&key)
                {
                    visit(entry);
                }
            }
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
        if let Some((&(base, _), entry)) = self.placed.range(..=(gpu_va, u64::MAX)).next_back()
            && let Some(offset) = gpu_va.checked_sub(base)
            && offset < entry.size
        {
            return Some((entry, offset));
        }
        let mut best_key: Option<(u64, u64)> = None;
        let mut mask = self.placed_bucket_mask;
        while mask != 0 {
            let bucket = mask.trailing_zeros();
            mask &= mask - 1;
            let min_base = gpu_va.saturating_sub(placed_bucket_max_offset(bucket));
            let lower_bound = match best_key {
                Some((best_base, best_handle)) if best_base >= min_base => (best_base, best_handle),
                _ => (min_base, 0),
            };
            if lower_bound > (gpu_va, u64::MAX) {
                continue;
            }
            let Ok(bucket_idx) = usize::try_from(bucket) else {
                continue;
            };
            for (&key, &size) in self.placed_buckets[bucket_idx]
                .range(lower_bound..=(gpu_va, u64::MAX))
                .rev()
            {
                if let Some(prev) = best_key
                    && key <= prev
                {
                    break;
                }
                if let Some(offset) = gpu_va.checked_sub(key.0)
                    && offset < size
                {
                    best_key = Some(key);
                    break;
                }
            }
        }
        let key = best_key?;
        let entry = self.placed.get(&key)?;
        let offset = gpu_va.checked_sub(key.0)?;
        Some((entry, offset))
    }
}

#[cfg(test)]
#[path = "va_map_tests.rs"]
mod tests;
