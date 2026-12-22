// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GpuFeatureFlags, GraphicsDevice, MemoryRole,
    SubmissionTicket,
};

use crate::buffer_stride_table::destroy_buffer_stride_table_buffer;
use crate::error::D3D12XError;
use crate::global_va_table::destroy_global_va_table_buffers;
use crate::raw_uma_heap_buffers::destroy_raw_uma_heap_buffer;
use crate::state::{
    D3D12XInner, DeviceState, ObjectTables, UmaStagingSlot, UmaStagingSlotState, evict_map_key,
};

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
        for buf in raw_uma_heap_bufs {
            destroy_raw_uma_heap_buffer(gpu_dev.as_ref(), buf);
        }
        destroy_global_va_table_buffers(gpu_dev.as_ref(), &va_table_bufs);
        for buf in stride_table_bufs {
            destroy_buffer_stride_table_buffer(gpu_dev.as_ref(), buf);
        }
    }
}

#[cfg(test)]
#[path = "tests_uma_staging_pool.rs"]
mod tests;
