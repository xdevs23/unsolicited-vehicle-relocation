// SPDX-License-Identifier: MIT

#[path = "resource_heap_tracked_views.rs"]
mod tracked_views;

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::ImageHandle;
use uvr_runtime_core::PhysicalPageStore;

pub(super) use self::tracked_views::refresh_tracked_views_heap;
use super::retire::{
    clear_all_decoded_slots, clear_slot_secondary_indices, remove_resource_reverse_ref,
};
use crate::abi::{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, descriptor_increment_size};
use crate::descriptor_mem::{
    DescriptorSlotState, DescriptorVaResolver, decode_raw_descriptor_bytes_with_va, read_heap_page,
    read_heap_slot_raw_bytes,
};
use crate::error::D3D12XError;
use crate::raw_uma_heap_buffers::RawUmaHeapBufferPool;
use crate::resource_image_upgrade::resource_needs_image_upgrade;
use crate::state::{
    CbvSrvUavDescriptor, DescriptorHeapState, DeviceState, ImageDescriptorAccess, ImageSyncState,
    ResourceState, StorageCompanionMap, evict_map_key, evict_set_key,
};
use crate::storage_companion::is_uav_only_raw_storage_resource;
use crate::uma_image_sync::{is_cpu_dirty_image_resource, is_pending_uma_image_resource};
use crate::va_map::GpuVaMap;

pub(super) const RESOURCE_SLOT_BYTES: usize = 32;
const SHADOW_PAGE_BYTES: usize = 4096;

pub(super) const fn descriptor_resource_handle(desc: CbvSrvUavDescriptor) -> Option<u64> {
    match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle, ..
        }
        | CbvSrvUavDescriptor::Image {
            resource_handle, ..
        } => Some(resource_handle),
        CbvSrvUavDescriptor::RawUmaBuffer { .. } => None,
    }
}

pub(super) fn resource_needs_materialization(res: &ResourceState) -> bool {
    res.gpu_device.is_some()
        && !res.backing_flags.backing_failed()
        && ((res.gpu_buffer.is_none() && res.gpu_image.is_none())
            || resource_needs_image_upgrade(res))
}

struct SlotScanCtx<'a> {
    heap_handle: u64,
    heap: &'a mut DescriptorHeapState,
    va_map: &'a GpuVaMap,
    reverse: &'a mut HashMap<u64, HashSet<(u64, u32)>>,
    resources: &'a HashMap<u64, ResourceState>,
    raw_uma_pool: &'a mut RawUmaHeapBufferPool,
    image_sync: &'a HashMap<ImageHandle, ImageSyncState>,
    companions: &'a StorageCompanionMap,
    heap_topology_epoch: &'a mut u64,
}

impl SlotScanCtx<'_> {
    fn track_image_slot(
        &mut self,
        slot_idx: u32,
        resource_handle: u64,
        access: ImageDescriptorAccess,
        view: Option<uvr_gfx_core::ImageViewSpec>,
    ) {
        let res = self.resources.get(&resource_handle);
        let binds_storage = match access {
            ImageDescriptorAccess::Srv => false,
            ImageDescriptorAccess::Uav => true,
            ImageDescriptorAccess::RawTSharp => res.is_some_and(is_uav_only_raw_storage_resource),
        };
        if binds_storage {
            let is_stencil = view.is_some_and(|spec| {
                spec.format == uvr_gfx_core::PixelFormat::R8Uint
                    || spec.format.is_stencil_plane_view()
            });
            self.heap
                .uav_image_slots
                .extend([(slot_idx, resource_handle)]);
            if is_stencil {
                self.heap.uav_image_stencil_slots.extend([slot_idx]);
            }
            *self
                .heap
                .uav_image_target_counts
                .entry((resource_handle, is_stencil))
                .or_insert(0) += 1;
            self.heap.pending_storage_companion_slots.extend([slot_idx]);
        }
        let queue_uma = match access {
            ImageDescriptorAccess::Srv | ImageDescriptorAccess::RawTSharp => {
                res.is_some_and(|r| is_pending_uma_image_resource(r, self.image_sync))
            }
            ImageDescriptorAccess::Uav => {
                res.is_some_and(|r| is_cpu_dirty_image_resource(r, self.image_sync))
            }
        };
        if queue_uma {
            self.heap
                .pending_uma_image_resources
                .extend([resource_handle]);
        }
    }

    fn set_decoded_slot(&mut self, slot_idx: u32, desc: CbvSrvUavDescriptor) {
        evict_set_key(&mut self.heap.explicit_null_slots, &slot_idx);
        evict_set_key(&mut self.heap.unresolved_guest_slots, &slot_idx);
        if let Some(prev) = self.heap.decoded_guest_slots.insert(slot_idx, desc) {
            if prev == desc {
                if descriptor_resource_handle(desc)
                    .and_then(|res_h| self.resources.get(&res_h))
                    .is_some_and(resource_needs_materialization)
                {
                    self.heap.pending_unmaterialized_slots.extend([slot_idx]);
                }
                return;
            }
            if let Some(prev_res) = descriptor_resource_handle(prev)
                && Some(prev_res) != descriptor_resource_handle(desc)
            {
                remove_resource_reverse_ref(self.reverse, prev_res, self.heap_handle, slot_idx);
            }
        }
        self.heap.note_decoded_guest_slots_changed();
        clear_slot_secondary_indices(self.heap, slot_idx);
        *self.heap_topology_epoch = self.heap_topology_epoch.wrapping_add(1);
        if let CbvSrvUavDescriptor::Buffer { is_uav: true, .. }
        | CbvSrvUavDescriptor::RawUmaBuffer { is_uav: true, .. } = desc
        {
            self.heap.uav_buffer_slots.extend([slot_idx]);
        }
        match desc {
            CbvSrvUavDescriptor::Buffer {
                resource_handle,
                offset,
                size,
                ..
            } => {
                self.heap
                    .buffer_slots
                    .extend([(slot_idx, (resource_handle, offset, size))]);
            }
            CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. } => {
                if self
                    .raw_uma_pool
                    .mark_in_resource_heap(gpu_va, size)
                    .is_none()
                {
                    self.heap.uncovered_raw_uma_slots.extend([slot_idx]);
                }
            }
            CbvSrvUavDescriptor::Image {
                resource_handle,
                access,
                view,
            } => self.track_image_slot(slot_idx, resource_handle, access, view),
        }
        if let Some(res_h) = descriptor_resource_handle(desc) {
            self.reverse
                .entry(res_h)
                .or_default()
                .extend([(self.heap_handle, slot_idx)]);
            if self
                .resources
                .get(&res_h)
                .is_some_and(resource_needs_materialization)
            {
                self.heap.pending_unmaterialized_slots.extend([slot_idx]);
            }
        }
        self.heap.dirty_resource_slots.extend([slot_idx]);
    }

    fn clear_decoded_slot(&mut self, slot_idx: u32, explicit_null: bool, unresolved: bool) {
        let removed_desc = self.heap.decoded_guest_slots.remove(&slot_idx);
        if let Some(prev) = removed_desc {
            self.heap.note_decoded_guest_slots_changed();
            if let Some(res_h) = descriptor_resource_handle(prev) {
                remove_resource_reverse_ref(self.reverse, res_h, self.heap_handle, slot_idx);
            }
            clear_slot_secondary_indices(self.heap, slot_idx);
            *self.heap_topology_epoch = self.heap_topology_epoch.wrapping_add(1);
        }
        let null_changed = if explicit_null {
            self.heap.explicit_null_slots.insert(slot_idx)
        } else {
            self.heap.explicit_null_slots.remove(&slot_idx)
        };
        if unresolved {
            self.heap.unresolved_guest_slots.extend([slot_idx]);
        } else {
            evict_set_key(&mut self.heap.unresolved_guest_slots, &slot_idx);
        }
        if removed_desc.is_some() || null_changed || explicit_null {
            self.heap.dirty_resource_slots.extend([slot_idx]);
        }
    }

    fn apply_raw_slot(&mut self, slot_idx: u32, raw: [u8; RESOURCE_SLOT_BYTES]) {
        if raw == [0u8; RESOURCE_SLOT_BYTES] {
            self.clear_decoded_slot(slot_idx, false, false);
            return;
        }
        let va_resolver = DescriptorVaResolver {
            va_map: self.va_map,
            resources: self.resources,
            companions: self.companions,
        };
        let mut imperfect_va = None;
        let decoded = decode_raw_descriptor_bytes_with_va(raw, |query| {
            let (target, exact) = va_resolver.resolve_with_exactness(query)?;
            if query.image_shape.is_some() && !exact {
                imperfect_va = Some(query.gpu_va);
            }
            Some(target)
        });
        match decoded {
            Some(DescriptorSlotState::Valid(desc)) => {
                self.set_decoded_slot(slot_idx, desc);
                if let Some(gpu_va) = imperfect_va {
                    self.heap
                        .imperfect_tsharp_slots
                        .extend([(slot_idx, gpu_va)]);
                } else {
                    evict_map_key(&mut self.heap.imperfect_tsharp_slots, &slot_idx);
                }
            }
            other => {
                let (explicit_null, unresolved) = match other {
                    Some(DescriptorSlotState::Null) => (true, false),
                    Some(DescriptorSlotState::Zeroed) => (false, false),
                    _ => (false, true),
                };
                self.clear_decoded_slot(slot_idx, explicit_null, unresolved);
            }
        }
    }

    fn shadow_slot_bytes(
        &self,
        slot_idx: u32,
        slot_limit: u32,
    ) -> Option<[u8; RESOURCE_SLOT_BYTES]> {
        (slot_idx < slot_limit)
            .then(|| {
                usize::try_from(slot_idx)
                    .ok()?
                    .checked_mul(RESOURCE_SLOT_BYTES)
            })
            .flatten()
            .and_then(|off| {
                self.heap
                    .raw_heap_shadow
                    .get(off..off + RESOURCE_SLOT_BYTES)
            })
            .and_then(|slice| <[u8; RESOURCE_SLOT_BYTES]>::try_from(slice).ok())
    }

    fn retry_unresolved(&mut self, slot_limit: u32) {
        if self.heap.unresolved_guest_slots.is_empty() {
            return;
        }
        let pending: Vec<u32> = self.heap.unresolved_guest_slots.iter().copied().collect();
        for slot_idx in pending {
            if let Some(raw) = self.shadow_slot_bytes(slot_idx, slot_limit) {
                self.apply_raw_slot(slot_idx, raw);
            } else {
                evict_set_key(&mut self.heap.unresolved_guest_slots, &slot_idx);
            }
        }
    }

    fn retry_imperfect_tsharps(&mut self, slot_limit: u32) {
        if self.heap.imperfect_tsharp_slots.is_empty() {
            return;
        }
        let pending: Vec<(u32, u64)> = self
            .heap
            .imperfect_tsharp_slots
            .iter()
            .map(|(&slot, &va)| (slot, va))
            .collect();
        for (slot_idx, gpu_va) in pending {
            if !self.va_map.entries_at(gpu_va).any(|_| true) {
                continue;
            }
            if let Some(raw) = self.shadow_slot_bytes(slot_idx, slot_limit) {
                self.apply_raw_slot(slot_idx, raw);
            } else {
                evict_map_key(&mut self.heap.imperfect_tsharp_slots, &slot_idx);
            }
        }
    }

    fn diff_shadow_page(&mut self, page_off: usize, page_bytes: &[u8; SHADOW_PAGE_BYTES]) {
        let mut sub = 0usize;
        while sub < SHADOW_PAGE_BYTES {
            let abs_off = page_off + sub;
            let slot_slice = &page_bytes[sub..sub + RESOURCE_SLOT_BYTES];
            let shadow_slot =
                &mut self.heap.raw_heap_shadow[abs_off..abs_off + RESOURCE_SLOT_BYTES];
            if slot_slice != shadow_slot {
                shadow_slot.copy_from_slice(slot_slice);
                if let (Ok(slot_idx), Ok(raw)) = (
                    u32::try_from(abs_off / RESOURCE_SLOT_BYTES),
                    <[u8; RESOURCE_SLOT_BYTES]>::try_from(slot_slice),
                ) {
                    self.apply_raw_slot(slot_idx, raw);
                }
            }
            sub += RESOURCE_SLOT_BYTES;
        }
    }

    fn diff_shadow_tail(
        &mut self,
        start_off: usize,
        total_bytes: usize,
    ) -> Result<(), D3D12XError> {
        let mut off = start_off;
        while off + RESOURCE_SLOT_BYTES <= total_bytes {
            let off_u64 = u64::try_from(off).map_err(|_| D3D12XError::InvalidArgument)?;
            let slot_addr = self
                .heap
                .cpu_start
                .checked_add(off_u64)
                .ok_or(D3D12XError::InvalidArgument)?;
            let Some(slot_bytes) = read_heap_slot_raw_bytes(self.heap, slot_addr, true) else {
                eprintln!(
                    "uvr-hle-d3d12x: failed reading live resource heap slot at 0x{slot_addr:x}"
                );
                return Err(D3D12XError::RuntimeFault);
            };
            let shadow_slot = &mut self.heap.raw_heap_shadow[off..off + RESOURCE_SLOT_BYTES];
            if slot_bytes.as_slice() != shadow_slot {
                shadow_slot.copy_from_slice(&slot_bytes);
                if let Ok(slot_idx) = u32::try_from(off / RESOURCE_SLOT_BYTES) {
                    self.apply_raw_slot(slot_idx, slot_bytes);
                }
            }
            off += RESOURCE_SLOT_BYTES;
        }
        Ok(())
    }

    fn scan_shadow_va_ranges(
        &mut self,
        total_bytes: usize,
        ranges: &[(u64, u64)],
    ) -> Result<(), D3D12XError> {
        let heap_start = self.heap.cpu_start;
        let total_u64 = u64::try_from(total_bytes).map_err(|_| D3D12XError::InvalidArgument)?;
        let heap_end = heap_start
            .checked_add(total_u64)
            .ok_or(D3D12XError::InvalidArgument)?;
        let mut scanned_until = 0usize;
        for &(dirty_start, dirty_end) in ranges {
            let clamped_start = dirty_start.max(heap_start);
            let clamped_end = dirty_end.min(heap_end);
            if clamped_end <= clamped_start {
                continue;
            }
            let rel_start = usize::try_from(clamped_start - heap_start)
                .map_err(|_| D3D12XError::InvalidArgument)?;
            let rel_end = usize::try_from(clamped_end - heap_start)
                .map_err(|_| D3D12XError::InvalidArgument)?;
            let mut page_off =
                ((rel_start / SHADOW_PAGE_BYTES) * SHADOW_PAGE_BYTES).max(scanned_until);
            while page_off < rel_end {
                if total_bytes - page_off >= SHADOW_PAGE_BYTES {
                    let page_off_u64 =
                        u64::try_from(page_off).map_err(|_| D3D12XError::InvalidArgument)?;
                    let page_addr = heap_start
                        .checked_add(page_off_u64)
                        .ok_or(D3D12XError::InvalidArgument)?;
                    let Some(page_bytes) = read_heap_page(self.heap, page_addr, true) else {
                        eprintln!(
                            "uvr-hle-d3d12x: failed reading live resource heap page at 0x{page_addr:x}"
                        );
                        return Err(D3D12XError::RuntimeFault);
                    };
                    if page_bytes.as_slice()
                        != &self.heap.raw_heap_shadow[page_off..page_off + SHADOW_PAGE_BYTES]
                    {
                        self.diff_shadow_page(page_off, &page_bytes);
                    }
                } else {
                    self.diff_shadow_tail(page_off, total_bytes)?;
                }
                page_off = page_off.saturating_add(SHADOW_PAGE_BYTES);
            }
            scanned_until = scanned_until.max(page_off);
        }
        Ok(())
    }
}

pub(super) fn refresh_live_guest_heap(
    heap_handle: u64,
    heap: &mut DescriptorHeapState,
    dev: &mut DeviceState,
    resources: &HashMap<u64, ResourceState>,
    slot_limit: u32,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<(), D3D12XError> {
    let slot_bytes_u64 = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    if slot_bytes_u64 != 32 {
        return Ok(());
    }
    let DeviceState {
        va_map,
        resource_to_heap_slots,
        raw_uma_heap_buffers,
        image_sync,
        uma_dirty_tracker,
        storage_companions,
        heap_topology_epoch,
        ..
    } = dev;
    let max_span = heap.cpu_end.saturating_sub(heap.cpu_start);
    let desc_span = u64::from(slot_limit).saturating_mul(slot_bytes_u64);
    let total_bytes_u64 = desc_span.min(max_span) & !31u64;
    let total_bytes = usize::try_from(total_bytes_u64).map_err(|_| D3D12XError::OutOfMemory)?;
    if total_bytes == 0 {
        clear_all_decoded_slots(
            heap_handle,
            heap,
            resource_to_heap_slots,
            heap_topology_epoch,
        );
        return Ok(());
    }
    if !heap.raw_heap_shadow_initialized || heap.raw_heap_shadow.len() != total_bytes {
        heap.raw_heap_shadow.clear();
        heap.raw_heap_shadow
            .try_reserve_exact(total_bytes)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        heap.raw_heap_shadow.resize(total_bytes, 0);
        clear_all_decoded_slots(
            heap_handle,
            heap,
            resource_to_heap_slots,
            heap_topology_epoch,
        );
        heap.raw_heap_shadow_initialized = true;
    }

    let heap_start = heap.cpu_start;
    let heap_end = heap_start
        .checked_add(total_bytes_u64)
        .ok_or(D3D12XError::InvalidArgument)?;
    let dirty_scan = match heap.raw_heap_wp_epoch {
        Some(since_epoch) => uma_dirty_tracker.scan_va_range_since(
            heap_start,
            total_bytes_u64,
            since_epoch,
            page_store,
        )?,
        None => None,
    };
    let (next_epoch, scan_ranges) = if let Some((new_epoch, dirty_ranges)) = dirty_scan {
        (Some(new_epoch), dirty_ranges)
    } else {
        heap.raw_heap_wp_epoch = None;
        let armed = uma_dirty_tracker.arm_va_range(heap_start, total_bytes_u64);
        (armed, vec![(heap_start, heap_end)])
    };

    let mut ctx = SlotScanCtx {
        heap_handle,
        heap,
        va_map,
        reverse: resource_to_heap_slots,
        resources,
        raw_uma_pool: raw_uma_heap_buffers,
        image_sync,
        companions: storage_companions,
        heap_topology_epoch,
    };
    ctx.scan_shadow_va_ranges(total_bytes, &scan_ranges)?;
    ctx.heap.raw_heap_wp_epoch = next_epoch;
    let va_gen = ctx.va_map.generation();
    if va_gen != ctx.heap.last_unresolved_retry_va_gen {
        ctx.retry_unresolved(slot_limit);
        ctx.retry_imperfect_tsharps(slot_limit);
        ctx.heap.last_unresolved_retry_va_gen = va_gen;
    }
    Ok(())
}
