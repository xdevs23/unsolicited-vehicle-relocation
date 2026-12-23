// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GpuFeatureFlags, GraphicsDevice, MemoryRole,
    SubmissionTicket,
};

use crate::buffer_stride_table::destroy_buffer_stride_table_buffer;
use crate::error::D3D12XError;
use crate::global_va_table::destroy_global_va_table_buffers;
use crate::queue_flush::PersistentFlushJob;
use crate::raw_uma_heap_buffers::destroy_raw_uma_heap_buffer;
use crate::state::{
    D3D12XInner, DeviceState, ObjectTables, UmaStagingSlot, UmaStagingSlotState, evict_map_key,
};
use crate::uma_image_sync::{ImageDigestCommit, ImageUnreadableCommit};
use crate::uma_mirror::UmaStagingPrep;
use crate::uma_upload_metrics::FlushAttribution;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UmaChunkStagingSlot {
    pub buffer: BufferHandle,
    pub capacity: u64,
    pub in_flight: Option<SubmissionTicket>,
}

pub(crate) fn take_uma_chunk_staging_slots(
    tables: &mut ObjectTables,
    dev_handle: u64,
) -> [Option<UmaChunkStagingSlot>; 2] {
    tables
        .devices
        .get_mut(&dev_handle)
        .map_or([None, None], |dev| {
            let slots = std::mem::take(&mut dev.uma_chunk_staging_slots);
            for slot in slots.iter().flatten() {
                dev.evict_buffer_bda(slot.buffer);
            }
            slots
        })
}

pub(crate) fn drain_uma_chunk_staging_slots_on_device(
    dev: &mut DeviceState,
) -> Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)> {
    if !dev.uma_chunk_staging_slots.iter().any(Option::is_some) {
        return None;
    }
    let slots = std::mem::take(&mut dev.uma_chunk_staging_slots);
    let mut buffers = Vec::with_capacity(slots.len());
    for slot in slots.into_iter().flatten() {
        dev.evict_buffer_bda(slot.buffer);
        buffers.push(slot.buffer);
    }
    dev.gpu_device
        .as_ref()
        .map(|gpu_dev| (Arc::clone(gpu_dev), buffers))
}

pub(crate) fn return_uma_chunk_staging_slots(
    tables: &mut ObjectTables,
    dev_handle: u64,
    slots: [Option<UmaChunkStagingSlot>; 2],
    uploaded_any: bool,
) -> Vec<BufferHandle> {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return slots
            .into_iter()
            .flatten()
            .map(|slot| slot.buffer)
            .collect();
    };
    if uploaded_any {
        dev.chunk_staging_used_since_present = true;
        dev.quiet_presents_without_chunk_staging = 0;
    }
    let mut displaced = Vec::new();
    for (dst, incoming) in dev.uma_chunk_staging_slots.iter_mut().zip(slots) {
        if let Some(new_slot) = incoming
            && let Some(old_slot) = dst.replace(new_slot)
        {
            displaced.push(old_slot.buffer);
        }
    }
    for &buf in &displaced {
        dev.evict_buffer_bda(buf);
    }
    displaced
}

fn is_slot_idle(
    gpu_device: &dyn GraphicsDevice,
    slot: &UmaStagingSlot,
) -> Result<bool, D3D12XError> {
    match slot.state {
        UmaStagingSlotState::Idle => Ok(true),
        UmaStagingSlotState::Reserved => Ok(false),
        UmaStagingSlotState::InFlight(ticket) => gpu_device
            .is_ticket_completed(ticket)
            .map_err(D3D12XError::from),
    }
}

fn refresh_completed_slots(
    gpu_device: &dyn GraphicsDevice,
    slots: &mut [UmaStagingSlot],
) -> Result<(), D3D12XError> {
    for slot in slots {
        if let UmaStagingSlotState::InFlight(ticket) = slot.state
            && gpu_device
                .is_ticket_completed(ticket)
                .map_err(D3D12XError::from)?
        {
            slot.state = UmaStagingSlotState::Idle;
        }
    }
    Ok(())
}

pub(crate) fn has_idle_slot_with_capacity(
    gpu_device: &dyn GraphicsDevice,
    slots: &[UmaStagingSlot],
    required_size: u64,
) -> Result<bool, D3D12XError> {
    for slot in slots {
        if slot.capacity >= required_size && is_slot_idle(gpu_device, slot)? {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn select_uma_staging_alloc_size(
    gpu_device: &dyn GraphicsDevice,
    slots: &[UmaStagingSlot],
    required_size: u64,
) -> Result<Option<u64>, D3D12XError> {
    if required_size == 0 {
        return Ok(None);
    }
    if has_idle_slot_with_capacity(gpu_device, slots, required_size)? {
        Ok(None)
    } else {
        Ok(Some(required_size))
    }
}

pub(crate) fn create_uma_staging_buffer(
    gpu_device: &dyn GraphicsDevice,
    byte_size: u64,
) -> Result<BufferHandle, D3D12XError> {
    let size = NonZeroU64::new(byte_size).ok_or(D3D12XError::InvalidArgument)?;
    let mut usage = BufferUsageFlags::VERTEX
        | BufferUsageFlags::INDEX
        | BufferUsageFlags::UNIFORM
        | BufferUsageFlags::STORAGE
        | BufferUsageFlags::TRANSFER_SRC
        | BufferUsageFlags::TRANSFER_DST;
    if gpu_device
        .capabilities()
        .features
        .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
    {
        usage |= BufferUsageFlags::DEVICE_ADDRESS;
    }
    let desc = BufferDesc {
        size,
        usage,
        role: MemoryRole::Upload,
    };
    gpu_device.create_buffer(&desc).map_err(D3D12XError::from)
}

pub(crate) fn install_uma_staging_buffer(
    tables: &mut ObjectTables,
    dev_handle: u64,
    gpu_device: &dyn GraphicsDevice,
    required_size: u64,
    new_staging: Option<(BufferHandle, u64)>,
) -> Result<(Option<BufferHandle>, Option<BufferHandle>), D3D12XError> {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return Ok((None, new_staging.map(|(buf, _)| buf)));
    };
    refresh_completed_slots(gpu_device, &mut dev.uma_staging_slots)?;
    if let Some(slot) = dev
        .uma_staging_slots
        .iter_mut()
        .find(|slot| slot.state == UmaStagingSlotState::Idle && slot.capacity >= required_size)
    {
        slot.state = UmaStagingSlotState::Reserved;
        return Ok((Some(slot.buffer), new_staging.map(|(buf, _)| buf)));
    }
    let Some((new_buf, new_cap)) = new_staging else {
        return Ok((None, None));
    };
    let idle_replace_idx = dev
        .uma_staging_slots
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.state == UmaStagingSlotState::Idle)
        .min_by_key(|&(idx, slot)| (slot.capacity, idx))
        .map(|(idx, _)| idx);
    if let Some(idx) = idle_replace_idx {
        let old_buf = dev.uma_staging_slots[idx].buffer;
        dev.evict_buffer_bda(old_buf);
        dev.uma_staging_slots[idx] = UmaStagingSlot {
            buffer: new_buf,
            capacity: new_cap,
            state: UmaStagingSlotState::Reserved,
        };
        Ok((Some(new_buf), Some(old_buf)))
    } else {
        dev.uma_staging_slots.push(UmaStagingSlot {
            buffer: new_buf,
            capacity: new_cap,
            state: UmaStagingSlotState::Reserved,
        });
        Ok((Some(new_buf), None))
    }
}

pub(crate) fn release_reserved_uma_staging(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buffer: BufferHandle,
) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle)
        && let Some(slot) = dev
            .uma_staging_slots
            .iter_mut()
            .find(|slot| slot.buffer == buffer && slot.state == UmaStagingSlotState::Reserved)
    {
        slot.state = UmaStagingSlotState::Idle;
    }
}

pub(crate) fn mark_uma_staging_in_flight(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buffer: BufferHandle,
    ticket: SubmissionTicket,
) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle)
        && let Some(slot) = dev
            .uma_staging_slots
            .iter_mut()
            .find(|slot| slot.buffer == buffer && slot.state == UmaStagingSlotState::Reserved)
    {
        slot.state = UmaStagingSlotState::InFlight(ticket);
    }
}

pub(crate) struct UmaStagingReservationGuard<'a> {
    inner: &'a D3D12XInner,
    dev_handle: u64,
    buffer: Option<BufferHandle>,
}

impl<'a> UmaStagingReservationGuard<'a> {
    pub(crate) const fn new(
        inner: &'a D3D12XInner,
        dev_handle: u64,
        buffer: Option<BufferHandle>,
    ) -> Self {
        Self {
            inner,
            dev_handle,
            buffer,
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.buffer = None;
    }
}

impl Drop for UmaStagingReservationGuard<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && let Err(err) = self
                .inner
                .tables
                .release_reserved_uma_staging(self.dev_handle, buffer)
        {
            eprintln!("uvr-hle-d3d12x: failed releasing reserved UMA staging buffer: {err}");
        }
    }
}

pub(crate) fn destroy_uma_staging_buffer(gpu_device: &dyn GraphicsDevice, buffer: BufferHandle) {
    if let Err(err) = gpu_device.destroy_buffer(buffer) {
        eprintln!("uvr-hle-d3d12x: destroy UMA staging buffer failed: {err}");
    }
}

pub(crate) fn destroy_device_uma_staging(dev: &mut DeviceState) {
    let slots = std::mem::take(&mut dev.uma_staging_slots);
    for slot in &slots {
        dev.evict_buffer_bda(slot.buffer);
    }
    let chunk_slots = std::mem::take(&mut dev.uma_chunk_staging_slots);
    for slot in chunk_slots.iter().flatten() {
        dev.evict_buffer_bda(slot.buffer);
    }
    let raw_uma_heap_bufs = dev.raw_uma_heap_buffers.take_all_buffers();
    for &buf in &raw_uma_heap_bufs {
        dev.evict_buffer_bda(buf);
        evict_map_key(&mut dev.buffer_refcounts, &buf);
        evict_map_key(&mut dev.buffer_sync, &buf);
    }
    let va_table_bufs = dev.global_va_table.take_all_buffers();
    let stride_table_bufs = dev.buffer_stride_table.take_all_buffers();
    if let Some(gpu_dev) = dev.gpu_device.as_ref() {
        for slot in slots {
            destroy_uma_staging_buffer(gpu_dev.as_ref(), slot.buffer);
        }
        for slot in chunk_slots.into_iter().flatten() {
            destroy_uma_staging_buffer(gpu_dev.as_ref(), slot.buffer);
        }
        for buf in raw_uma_heap_bufs {
            destroy_raw_uma_heap_buffer(gpu_dev.as_ref(), buf);
        }
        destroy_global_va_table_buffers(gpu_dev.as_ref(), &va_table_bufs);
        for buf in stride_table_bufs {
            destroy_buffer_stride_table_buffer(gpu_dev.as_ref(), buf);
        }
    }
}

pub(crate) fn uma_prep_staging_bytes(uma_prep: Option<&UmaStagingPrep>) -> Option<u64> {
    let prep = uma_prep?;
    let has_upload_refs = !prep.packed.offsets.is_empty()
        || !prep.packed.root_view_offsets.is_empty()
        || !prep.packed.global_va_raw_offsets.is_empty()
        || !prep.packed.rectlist_draws.is_empty()
        || !prep.packed.query_resolves.is_empty()
        || !prep.packed.image_uploads.is_empty();
    let upload_end = if has_upload_refs && !prep.packed.bytes.is_empty() {
        u64::try_from(prep.packed.bytes.len()).ok()?
    } else {
        0
    };
    let scratch_end = prep
        .packed
        .copy_scratch
        .and_then(|(offset, size)| offset.checked_add(size))
        .unwrap_or(0);
    let total = upload_end.max(scratch_end);
    (total > 0).then_some(total)
}

pub(crate) fn finalize_uma_staging_commits(
    uma_prep: Option<UmaStagingPrep>,
    active_staging: Option<BufferHandle>,
    flushes: &mut Vec<PersistentFlushJob>,
) -> (Vec<ImageDigestCommit>, Vec<ImageUnreadableCommit>) {
    uma_prep.map_or_else(
        || (Vec::new(), Vec::new()),
        |prep| {
            let commits = if prep.packed.image_uploads.is_empty() || active_staging.is_some() {
                prep.packed.image_digest_commits
            } else {
                Vec::new()
            };
            let unreadable = prep.packed.image_unreadable_commits;
            if let Some(buf) = active_staging
                && !prep.packed.bytes.is_empty()
            {
                flushes.push((
                    prep.gpu_device,
                    buf,
                    0,
                    prep.packed.bytes,
                    FlushAttribution::SubmitStaging(prep.packed.source_bytes),
                ));
            }
            (commits, unreadable)
        },
    )
}

pub(crate) struct InstalledSubmitStaging {
    pub active: Option<BufferHandle>,
    pub obsolete: Option<(Arc<dyn GraphicsDevice>, BufferHandle)>,
}

pub(crate) fn install_submit_uma_staging(
    tables: &mut ObjectTables,
    dev_handle: u64,
    uma_prep: Option<&UmaStagingPrep>,
    new_uma_staging: Option<(BufferHandle, u64)>,
) -> Result<InstalledSubmitStaging, D3D12XError> {
    let (active, old_staging) = if let (Some(prep), Some(required_size)) =
        (uma_prep, uma_prep_staging_bytes(uma_prep))
    {
        let (active, old) = install_uma_staging_buffer(
            tables,
            dev_handle,
            prep.gpu_device.as_ref(),
            required_size,
            new_uma_staging,
        )?;
        if active.is_none() && new_uma_staging.is_none() && tables.devices.contains_key(&dev_handle)
        {
            let fallback = create_uma_staging_buffer(prep.gpu_device.as_ref(), required_size)?;
            let (retry_active, retry_old) = install_uma_staging_buffer(
                tables,
                dev_handle,
                prep.gpu_device.as_ref(),
                required_size,
                Some((fallback, required_size)),
            )?;
            if retry_active.is_none() {
                destroy_uma_staging_buffer(prep.gpu_device.as_ref(), fallback);
                return Err(D3D12XError::OutOfMemory);
            }
            (retry_active, retry_old.or(old))
        } else {
            (active, old)
        }
    } else {
        (None, new_uma_staging.map(|(buf, _)| buf))
    };
    let obsolete = uma_prep
        .zip(old_staging)
        .map(|(prep, buf)| (Arc::clone(&prep.gpu_device), buf));
    Ok(InstalledSubmitStaging { active, obsolete })
}

#[cfg(test)]
#[path = "tests_uma_staging_pool.rs"]
mod tests;
