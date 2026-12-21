// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_HEADER_BYTES, BufferDesc, BufferHandle, BufferUsageFlags, GraphicsDevice,
    MemoryRole, SubmissionTicket,
};

use crate::error::D3D12XError;
use crate::fence_cascade::dedup_tickets_by_role;
use crate::state::D3D12XInner;

const MIN_BUFFER_STRIDE_TABLE_BYTES: u64 = BUFFER_STRIDE_TABLE_HEADER_BYTES as u64;

const fn next_table_capacity_bytes(required_bytes: u64) -> u64 {
    let min_bytes = if required_bytes < MIN_BUFFER_STRIDE_TABLE_BYTES {
        MIN_BUFFER_STRIDE_TABLE_BYTES
    } else {
        required_bytes
    };
    match min_bytes.checked_next_power_of_two() {
        Some(pow2) => pow2,
        None => min_bytes,
    }
}

fn create_stride_buffer(
    gpu_dev: &dyn GraphicsDevice,
    byte_size: u64,
) -> Result<BufferHandle, D3D12XError> {
    let size = NonZeroU64::new(byte_size).ok_or(D3D12XError::InvalidArgument)?;
    gpu_dev
        .create_buffer(&BufferDesc {
            size,
            usage: BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
            role: MemoryRole::Upload,
        })
        .map_err(D3D12XError::from)
}

struct BufferStrideTableSlot {
    buffer: BufferHandle,
    capacity_bytes: u64,
    reserved: bool,
    in_flight_tickets: Vec<SubmissionTicket>,
    last_bytes: Option<Vec<u8>>,
}

pub(crate) struct BufferStrideTableReservation {
    pub slot_idx: usize,
    pub buffer: BufferHandle,
    pub uploaded_bytes: Option<Vec<u8>>,
}

impl BufferStrideTableReservation {
    #[must_use]
    pub(crate) const fn release_token(&self) -> BufferStrideTableReleaseToken {
        BufferStrideTableReleaseToken {
            slot_idx: self.slot_idx,
            had_upload: self.uploaded_bytes.is_some(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BufferStrideTableReleaseToken {
    slot_idx: usize,
    had_upload: bool,
}

#[derive(Default)]
pub(crate) struct BufferStrideTableState {
    slots: Vec<BufferStrideTableSlot>,
}

impl BufferStrideTableState {
    fn prune_completed_tickets(&mut self, gpu_dev: &dyn GraphicsDevice) -> Result<(), D3D12XError> {
        for slot in &mut self.slots {
            let mut remaining = Vec::with_capacity(slot.in_flight_tickets.len());
            for &ticket in &slot.in_flight_tickets {
                if !gpu_dev.is_ticket_completed(ticket)? {
                    remaining.push(ticket);
                }
            }
            slot.in_flight_tickets = remaining;
        }
        Ok(())
    }

    pub(crate) fn reserve_slot(
        &mut self,
        gpu_dev: &dyn GraphicsDevice,
        bytes: Vec<u8>,
    ) -> Result<(BufferStrideTableReservation, Option<BufferHandle>), D3D12XError> {
        self.prune_completed_tickets(gpu_dev)?;
        let required_bytes = u64::try_from(bytes.len())
            .map_err(|_| D3D12XError::OutOfMemory)?
            .max(MIN_BUFFER_STRIDE_TABLE_BYTES);

        if let Some((slot_idx, slot)) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| !s.reserved && s.last_bytes.as_deref() == Some(bytes.as_slice()))
        {
            slot.reserved = true;
            return Ok((
                BufferStrideTableReservation {
                    slot_idx,
                    buffer: slot.buffer,
                    uploaded_bytes: None,
                },
                None,
            ));
        }
        if let Some((slot_idx, slot)) = self
            .slots
            .iter_mut()
            .enumerate()
            .filter(|(_, s)| {
                !s.reserved && s.in_flight_tickets.is_empty() && s.capacity_bytes >= required_bytes
            })
            .min_by_key(|(idx, s)| (s.capacity_bytes, *idx))
        {
            slot.reserved = true;
            slot.last_bytes = None;
            return Ok((
                BufferStrideTableReservation {
                    slot_idx,
                    buffer: slot.buffer,
                    uploaded_bytes: Some(bytes),
                },
                None,
            ));
        }

        let alloc_bytes = next_table_capacity_bytes(required_bytes);
        let new_buf = create_stride_buffer(gpu_dev, alloc_bytes)?;
        let (slot_idx, replaced) = if let Some((idx, slot)) = self
            .slots
            .iter_mut()
            .enumerate()
            .filter(|(_, s)| !s.reserved && s.in_flight_tickets.is_empty())
            .min_by_key(|(idx, s)| (s.capacity_bytes, *idx))
        {
            let old = std::mem::replace(&mut slot.buffer, new_buf);
            slot.capacity_bytes = alloc_bytes;
            slot.reserved = true;
            slot.last_bytes = None;
            (idx, Some(old))
        } else {
            let idx = self.slots.len();
            self.slots.push(BufferStrideTableSlot {
                buffer: new_buf,
                capacity_bytes: alloc_bytes,
                reserved: true,
                in_flight_tickets: Vec::new(),
                last_bytes: None,
            });
            (idx, None)
        };
        Ok((
            BufferStrideTableReservation {
                slot_idx,
                buffer: new_buf,
                uploaded_bytes: Some(bytes),
            },
            replaced,
        ))
    }

    pub(crate) fn commit_reservation(
        &mut self,
        reservation: &BufferStrideTableReservation,
        ticket: SubmissionTicket,
    ) {
        if let Some(slot) = self.slots.get_mut(reservation.slot_idx) {
            slot.reserved = false;
            slot.in_flight_tickets =
                dedup_tickets_by_role(slot.in_flight_tickets.iter().copied().chain([ticket]));
            if let Some(bytes) = &reservation.uploaded_bytes {
                slot.last_bytes = Some(bytes.clone());
            }
        }
    }

    pub(crate) fn release_reservation(&mut self, token: BufferStrideTableReleaseToken) {
        if let Some(slot) = self.slots.get_mut(token.slot_idx) {
            slot.reserved = false;
            if token.had_upload {
                slot.last_bytes = None;
            }
        }
    }

    pub(crate) fn take_all_buffers(&mut self) -> Vec<BufferHandle> {
        std::mem::take(&mut self.slots)
            .into_iter()
            .map(|s| s.buffer)
            .collect()
    }
}

pub(crate) struct BufferStrideTableReservationGuard<'a> {
    inner: &'a D3D12XInner,
    dev_handle: u64,
    token: Option<BufferStrideTableReleaseToken>,
}

impl<'a> BufferStrideTableReservationGuard<'a> {
    pub(crate) const fn new(
        inner: &'a D3D12XInner,
        dev_handle: u64,
        token: Option<BufferStrideTableReleaseToken>,
    ) -> Self {
        Self {
            inner,
            dev_handle,
            token,
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.token = None;
    }
}

impl Drop for BufferStrideTableReservationGuard<'_> {
    fn drop(&mut self) {
        if let Some(token) = self.token.take()
            && let Err(err) = self
                .inner
                .tables
                .release_buffer_stride_table_reservation(self.dev_handle, token)
        {
            eprintln!("uvr-hle-d3d12x: failed releasing buffer stride table reservation: {err}");
        }
    }
}

pub(crate) fn destroy_buffer_stride_table_buffer(gpu_dev: &dyn GraphicsDevice, buf: BufferHandle) {
    if let Err(err) = gpu_dev.destroy_buffer(buf) {
        eprintln!("uvr-hle-d3d12x: failed destroying buffer stride table buffer: {err}");
    }
}
