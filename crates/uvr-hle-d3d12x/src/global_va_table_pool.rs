// SPDX-License-Identifier: MIT

use std::borrow::Cow;
use std::num::NonZeroU64;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GLOBAL_VA_TABLE_HEADER_BYTES, GlobalVaTableEntry,
    GraphicsDevice, MemoryRole, SubmissionTicket,
};

use crate::error::D3D12XError;
use crate::fence_cascade::dedup_tickets_by_role;
use crate::state::D3D12XInner;

pub(crate) const MIN_GLOBAL_VA_TABLE_BYTES: u64 = GLOBAL_VA_TABLE_HEADER_BYTES as u64;

const fn next_table_capacity_bytes(required_bytes: u64) -> u64 {
    let min_bytes = if required_bytes < MIN_GLOBAL_VA_TABLE_BYTES {
        MIN_GLOBAL_VA_TABLE_BYTES
    } else {
        required_bytes
    };
    if let Some(pow2) = min_bytes.checked_next_power_of_two() {
        pow2
    } else {
        min_bytes
    }
}

fn create_global_va_table_buffer(
    gpu_dev: &dyn GraphicsDevice,
    byte_size: u64,
) -> Result<BufferHandle, D3D12XError> {
    let size = NonZeroU64::new(byte_size).ok_or(D3D12XError::InvalidArgument)?;
    let desc = BufferDesc {
        size,
        usage: BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
        role: MemoryRole::Upload,
    };
    gpu_dev.create_buffer(&desc).map_err(D3D12XError::from)
}

fn retain_incomplete_tickets(
    gpu_dev: &dyn GraphicsDevice,
    tickets: &mut Vec<SubmissionTicket>,
) -> Result<(), D3D12XError> {
    let mut remaining = Vec::with_capacity(tickets.len());
    for &ticket in tickets.iter() {
        if !gpu_dev
            .is_ticket_completed(ticket)
            .map_err(D3D12XError::from)?
        {
            remaining.push(ticket);
        }
    }
    *tickets = remaining;
    Ok(())
}

struct GlobalVaTableSlot {
    buffer: BufferHandle,
    capacity_bytes: u64,
    active_byte_len: u64,
    reserved: bool,
    in_flight_tickets: Vec<SubmissionTicket>,
    last_entries: Option<Vec<GlobalVaTableEntry>>,
}

pub(crate) struct GlobalVaTableReservation {
    pub slot_idx: usize,
    pub buffer: BufferHandle,
    pub active_byte_len: u64,
    pub uploaded_entries: Option<Vec<GlobalVaTableEntry>>,
}

impl GlobalVaTableReservation {
    #[must_use]
    pub(crate) const fn binding(&self) -> (BufferHandle, u64) {
        (self.buffer, self.active_byte_len)
    }

    #[must_use]
    pub(crate) const fn release_token(&self) -> GlobalVaTableReleaseToken {
        GlobalVaTableReleaseToken {
            slot_idx: self.slot_idx,
            had_upload: self.uploaded_entries.is_some(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GlobalVaTableReleaseToken {
    slot_idx: usize,
    had_upload: bool,
}

#[derive(Default)]
pub(crate) struct GlobalVaTableState {
    slots: Vec<GlobalVaTableSlot>,
    active_global_va_tickets: Vec<SubmissionTicket>,
    deferred_destroys: Vec<(Vec<SubmissionTicket>, BufferHandle)>,
    cached_base: Option<(u64, Vec<GlobalVaTableEntry>)>,
}

fn reserve_slot_in(
    slots: &mut Vec<GlobalVaTableSlot>,
    gpu_dev: &dyn GraphicsDevice,
    entries: Cow<'_, [GlobalVaTableEntry]>,
    required_bytes: u64,
) -> Result<(GlobalVaTableReservation, Option<BufferHandle>), D3D12XError> {
    for slot in slots.iter_mut() {
        retain_incomplete_tickets(gpu_dev, &mut slot.in_flight_tickets)?;
    }
    let effective_len = required_bytes.max(MIN_GLOBAL_VA_TABLE_BYTES);

    if let Some((slot_idx, slot)) = slots
        .iter_mut()
        .enumerate()
        .find(|(_, slot)| !slot.reserved && slot.last_entries.as_deref() == Some(entries.as_ref()))
    {
        slot.reserved = true;
        slot.active_byte_len = effective_len;
        return Ok((
            GlobalVaTableReservation {
                slot_idx,
                buffer: slot.buffer,
                active_byte_len: effective_len,
                uploaded_entries: None,
            },
            None,
        ));
    }

    if let Some((slot_idx, slot)) = slots
        .iter_mut()
        .enumerate()
        .filter(|(_, slot)| {
            !slot.reserved
                && slot.in_flight_tickets.is_empty()
                && slot.capacity_bytes >= effective_len
        })
        .min_by_key(|(idx, slot)| (slot.capacity_bytes, *idx))
    {
        slot.reserved = true;
        slot.active_byte_len = effective_len;
        slot.last_entries = None;
        return Ok((
            GlobalVaTableReservation {
                slot_idx,
                buffer: slot.buffer,
                active_byte_len: effective_len,
                uploaded_entries: Some(entries.into_owned()),
            },
            None,
        ));
    }

    let alloc_bytes = next_table_capacity_bytes(effective_len);
    let new_buf = create_global_va_table_buffer(gpu_dev, alloc_bytes)?;

    if let Some((slot_idx, slot)) = slots
        .iter_mut()
        .enumerate()
        .filter(|(_, slot)| !slot.reserved && slot.in_flight_tickets.is_empty())
        .min_by_key(|(idx, slot)| (slot.capacity_bytes, *idx))
    {
        let old_buf = std::mem::replace(&mut slot.buffer, new_buf);
        slot.capacity_bytes = alloc_bytes;
        slot.active_byte_len = effective_len;
        slot.reserved = true;
        slot.last_entries = None;
        return Ok((
            GlobalVaTableReservation {
                slot_idx,
                buffer: new_buf,
                active_byte_len: effective_len,
                uploaded_entries: Some(entries.into_owned()),
            },
            Some(old_buf),
        ));
    }

    let slot_idx = slots.len();
    slots.push(GlobalVaTableSlot {
        buffer: new_buf,
        capacity_bytes: alloc_bytes,
        active_byte_len: effective_len,
        reserved: true,
        in_flight_tickets: Vec::new(),
        last_entries: None,
    });
    Ok((
        GlobalVaTableReservation {
            slot_idx,
            buffer: new_buf,
            active_byte_len: effective_len,
            uploaded_entries: Some(entries.into_owned()),
        },
        None,
    ))
}

impl GlobalVaTableState {
    #[must_use]
    pub(crate) fn cached_base_entries(&self, generation: u64) -> Option<&[GlobalVaTableEntry]> {
        self.cached_base
            .as_ref()
            .filter(|(cached_gen, _)| *cached_gen == generation)
            .map(|(_, entries)| entries.as_slice())
    }

    pub(crate) fn set_cached_base_entries(
        &mut self,
        generation: u64,
        entries: Vec<GlobalVaTableEntry>,
    ) {
        self.cached_base = Some((generation, entries));
    }

    pub(crate) fn drain_completed_deferred_destroys(
        &mut self,
        gpu_dev: &dyn GraphicsDevice,
    ) -> Result<Vec<BufferHandle>, D3D12XError> {
        retain_incomplete_tickets(gpu_dev, &mut self.active_global_va_tickets)?;
        let mut ready = Vec::new();
        let mut idx = 0usize;
        while idx < self.deferred_destroys.len() {
            retain_incomplete_tickets(gpu_dev, &mut self.deferred_destroys[idx].0)?;
            if self.deferred_destroys[idx].0.is_empty() {
                let (_, buf) = self.deferred_destroys.swap_remove(idx);
                ready.push(buf);
            } else {
                idx += 1;
            }
        }
        Ok(ready)
    }

    pub(crate) fn maybe_defer_destroy(
        &mut self,
        gpu_dev: &dyn GraphicsDevice,
        buf: BufferHandle,
    ) -> bool {
        self.active_global_va_tickets
            .retain(|ticket| !matches!(gpu_dev.is_ticket_completed(*ticket), Ok(true)));
        if self.active_global_va_tickets.is_empty() {
            return false;
        }
        self.deferred_destroys
            .push((self.active_global_va_tickets.clone(), buf));
        true
    }

    pub(crate) fn reserve_slot(
        &mut self,
        gpu_dev: &dyn GraphicsDevice,
        expected_base_gen: u64,
        override_entries: Option<Vec<GlobalVaTableEntry>>,
        required_bytes: u64,
    ) -> Result<(GlobalVaTableReservation, Option<BufferHandle>), D3D12XError> {
        let entries = if let Some(owned) = override_entries {
            Cow::Owned(owned)
        } else {
            let Some((_, base)) = self
                .cached_base
                .as_ref()
                .filter(|(cached_gen, _)| *cached_gen == expected_base_gen)
            else {
                return Err(D3D12XError::RuntimeFault);
            };
            Cow::Borrowed(base.as_slice())
        };
        reserve_slot_in(&mut self.slots, gpu_dev, entries, required_bytes)
    }

    pub(crate) fn commit_reservation(
        &mut self,
        reservation: &GlobalVaTableReservation,
        ticket: SubmissionTicket,
    ) {
        if let Some(slot) = self.slots.get_mut(reservation.slot_idx) {
            slot.reserved = false;
            slot.in_flight_tickets =
                dedup_tickets_by_role(slot.in_flight_tickets.iter().copied().chain([ticket]));
            if let Some(entries) = &reservation.uploaded_entries {
                slot.last_entries = Some(entries.clone());
            }
        }
        self.active_global_va_tickets = dedup_tickets_by_role(
            self.active_global_va_tickets
                .iter()
                .copied()
                .chain([ticket]),
        );
    }

    pub(crate) fn release_reservation(&mut self, token: GlobalVaTableReleaseToken) {
        if let Some(slot) = self.slots.get_mut(token.slot_idx) {
            slot.reserved = false;
            if token.had_upload {
                slot.last_entries = None;
            }
        }
    }

    pub(crate) fn take_all_buffers(&mut self) -> Vec<BufferHandle> {
        let slots = std::mem::take(&mut self.slots);
        self.active_global_va_tickets.clear();
        self.cached_base = None;
        let deferred = std::mem::take(&mut self.deferred_destroys);
        let mut buffers = Vec::with_capacity(slots.len() + deferred.len());
        buffers.extend(slots.into_iter().map(|slot| slot.buffer));
        buffers.extend(deferred.into_iter().map(|(_, buf)| buf));
        buffers
    }
}

pub(crate) struct GlobalVaTableReservationGuard<'a> {
    inner: &'a D3D12XInner,
    dev_handle: u64,
    tokens: Vec<GlobalVaTableReleaseToken>,
}

impl<'a> GlobalVaTableReservationGuard<'a> {
    pub(crate) const fn new(
        inner: &'a D3D12XInner,
        dev_handle: u64,
        tokens: Vec<GlobalVaTableReleaseToken>,
    ) -> Self {
        Self {
            inner,
            dev_handle,
            tokens,
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.tokens.clear();
    }
}

impl Drop for GlobalVaTableReservationGuard<'_> {
    fn drop(&mut self) {
        let tokens = std::mem::take(&mut self.tokens);
        if !tokens.is_empty()
            && let Err(err) = self
                .inner
                .tables
                .release_global_va_table_reservations(self.dev_handle, tokens)
        {
            eprintln!("uvr-hle-d3d12x: failed releasing global VA table reservations: {err}");
        }
    }
}

pub(crate) fn destroy_global_va_table_buffers(
    gpu_dev: &dyn GraphicsDevice,
    buffers: &[BufferHandle],
) {
    for &buf in buffers {
        if let Err(err) = gpu_dev.destroy_buffer(buf) {
            eprintln!("uvr-hle-d3d12x: failed destroying global VA table buffer: {err}");
        }
    }
}
