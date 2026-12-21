// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, VecDeque};
use std::mem::{align_of, offset_of, size_of};
use std::time::Instant;

use uvr_guest_mem::{read_aligned, write_aligned};

use crate::apu_mmap::{MappedApuRegion, ShapeRegionEntry};
use crate::error::AudioError;
use crate::shape_xma::ShapeXmaTable;

const SHAPE_KIND_COUNT: usize = 6;
const SHAPE_XMA_KIND_INDEX: usize = 4;
pub(crate) const SHAPE_CONTEXT_STRIDES: [u64; SHAPE_KIND_COUNT] = [32, 256, 256, 16, 64, 256];
pub(crate) const ACP_HAL_COMMAND_QUEUE_CAPACITY: u32 = 4096;

pub(crate) const ACP_CMD_LOAD_FLOWGRAPH: u32 = 1;
pub(crate) const ACP_CMD_REGISTER_MESSAGES: u32 = 2;
pub(crate) const ACP_CMD_UNREGISTER_MESSAGES: u32 = 3;
pub(crate) const ACP_CMD_ENABLE_XMA: u32 = 5;
pub(crate) const ACP_CMD_ENABLE_XMAS: u32 = 6;
pub(crate) const ACP_CMD_DISABLE_XMA: u32 = 7;
pub(crate) const ACP_CMD_DISABLE_XMAS: u32 = 8;
pub(crate) const ACP_CMD_ADVANCE_XMA_READ: u32 = 18;

pub(crate) const ACP_MSG_FLOWGRAPH_COMPLETED: u32 = 0x02;
pub(crate) const ACP_MSG_COMMAND_COMPLETED: u32 = 0x10;
pub(crate) const ACP_MSG_DISCONNECTED: u32 = 0x80;
pub(crate) const ACP_MESSAGE_WIRE_SIZE: usize = 28;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct ShapeContextsAbi {
    pub(crate) counts: [u32; SHAPE_KIND_COUNT],
    pub(crate) virtual_ptrs: [u64; SHAPE_KIND_COUNT],
    pub(crate) apu_addrs: [u32; SHAPE_KIND_COUNT],
}

const _: () = {
    assert!(size_of::<ShapeContextsAbi>() == 96);
    assert!(align_of::<ShapeContextsAbi>() == 8);
    assert!(offset_of!(ShapeContextsAbi, counts) == 0x00);
    assert!(offset_of!(ShapeContextsAbi, virtual_ptrs) == 0x18);
    assert!(offset_of!(ShapeContextsAbi, apu_addrs) == 0x48);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AcpMessage {
    pub(crate) kind: u32,
    pub(crate) dropped: u32,
    pub(crate) usec: u32,
    pub(crate) data: [u8; 16],
}

impl AcpMessage {
    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; ACP_MESSAGE_WIRE_SIZE] {
        let mut out = [0u8; ACP_MESSAGE_WIRE_SIZE];
        out[0..4].copy_from_slice(&self.kind.to_le_bytes());
        out[4..8].copy_from_slice(&self.dropped.to_le_bytes());
        out[8..12].copy_from_slice(&self.usec.to_le_bytes());
        out[12..28].copy_from_slice(&self.data);
        out
    }
}

pub(crate) struct AcpHalSession {
    pub(crate) connected: bool,
    pub(crate) message_mask: u32,
    pub(crate) message_capacity: usize,
    dropped: u32,
    pub(crate) frame_counter: u32,
    pub(crate) messages: VecDeque<AcpMessage>,
    since: Instant,
}

impl AcpHalSession {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            connected: false,
            message_mask: 0,
            message_capacity: 256,
            dropped: 0,
            frame_counter: 0,
            messages: VecDeque::new(),
            since: Instant::now(),
        }
    }

    pub(crate) fn post_message(&mut self, kind: u32, payload: &[u8]) {
        if (self.message_mask & kind) == 0 {
            return;
        }
        if self.message_capacity == 0 || self.messages.len() >= self.message_capacity {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        let elapsed_us = u32::try_from(self.since.elapsed().as_micros().min(u128::from(u32::MAX)))
            .unwrap_or(u32::MAX);
        let mut data = [0u8; 16];
        let copy_len = payload.len().min(data.len());
        data[..copy_len].copy_from_slice(&payload[..copy_len]);
        self.messages.push_back(AcpMessage {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: elapsed_us,
            data,
        });
    }
}

pub(crate) struct AllocatedShapeBlock {
    pub(crate) region: Option<MappedApuRegion>,
    pub(crate) next_apu_base: u32,
    pub(crate) xma_table: Option<ShapeXmaTable>,
}

pub(crate) fn allocate_shape_context_block(
    desc_ptr: u64,
    apu_base: u32,
) -> Result<AllocatedShapeBlock, AudioError> {
    // SAFETY: Caller passes a writable `SHAPE_CONTEXTS *` struct per `AcpHalAllocateShapeContexts` ABI.
    let mut desc = unsafe { read_aligned::<ShapeContextsAbi>(desc_ptr) }?;
    let mut total_bytes = 0u64;
    for (idx, &count) in desc.counts.iter().enumerate() {
        let block = u64::from(count)
            .checked_mul(SHAPE_CONTEXT_STRIDES[idx])
            .ok_or(AudioError::Overflow)?;
        total_bytes = total_bytes.checked_add(block).ok_or(AudioError::Overflow)?;
    }

    desc.virtual_ptrs = [0; SHAPE_KIND_COUNT];
    desc.apu_addrs = [0; SHAPE_KIND_COUNT];

    if total_bytes == 0 {
        // SAFETY: Validated writable `SHAPE_CONTEXTS *` above.
        unsafe { write_aligned::<ShapeContextsAbi>(desc_ptr, desc) }?;
        return Ok(AllocatedShapeBlock {
            region: None,
            next_apu_base: apu_base,
            xma_table: None,
        });
    }

    let region = MappedApuRegion::allocate(total_bytes)?;
    let region_size_u32 = u32::try_from(region.size()).map_err(|_| AudioError::Overflow)?;
    let next_apu_base = apu_base
        .checked_add(region_size_u32)
        .ok_or(AudioError::OutOfMemory)?;

    let mut offset = 0u64;
    for (idx, &stride) in SHAPE_CONTEXT_STRIDES.iter().enumerate() {
        let count = desc.counts[idx];
        if count == 0 {
            continue;
        }
        let va = region
            .base()
            .checked_add(offset)
            .ok_or(AudioError::Overflow)?;
        let offset_u32 = u32::try_from(offset).map_err(|_| AudioError::Overflow)?;
        let apu = apu_base
            .checked_add(offset_u32)
            .ok_or(AudioError::Overflow)?;
        desc.virtual_ptrs[idx] = va;
        desc.apu_addrs[idx] = apu;
        let block = u64::from(count)
            .checked_mul(stride)
            .ok_or(AudioError::Overflow)?;
        offset = offset.checked_add(block).ok_or(AudioError::Overflow)?;
    }

    let xma_table = if desc.counts[SHAPE_XMA_KIND_INDEX] > 0
        && let Ok(xma_count) = usize::try_from(desc.counts[SHAPE_XMA_KIND_INDEX])
    {
        Some(ShapeXmaTable::new(
            desc.virtual_ptrs[SHAPE_XMA_KIND_INDEX],
            xma_count,
        ))
    } else {
        None
    };

    // SAFETY: Validated writable `SHAPE_CONTEXTS *` above.
    unsafe { write_aligned::<ShapeContextsAbi>(desc_ptr, desc) }?;
    Ok(AllocatedShapeBlock {
        region: Some(region),
        next_apu_base,
        xma_table,
    })
}

pub(crate) fn release_shape_context_block(
    contexts_ptr: u64,
    shape_regions: &mut BTreeMap<u64, ShapeRegionEntry>,
    xma_table: &mut Option<ShapeXmaTable>,
) -> Result<(), AudioError> {
    // SAFETY: Caller passes a writable `SHAPE_CONTEXTS *` struct per `AcpHalReleaseShapeContexts` ABI.
    let mut desc = unsafe { read_aligned::<ShapeContextsAbi>(contexts_ptr) }?;
    let has_nonzero_va = desc.virtual_ptrs.iter().any(|&va| va != 0);
    let matched_base = desc
        .virtual_ptrs
        .iter()
        .copied()
        .filter(|&va| va != 0)
        .find_map(|va| {
            if shape_regions.contains_key(&va) {
                Some(va)
            } else {
                shape_regions
                    .iter()
                    .find(|(_, entry)| entry.region.contains_range(va, 1))
                    .map(|(&base, _)| base)
            }
        });
    if has_nonzero_va && matched_base.is_none() {
        return Err(AudioError::InvalidHandle);
    }
    desc.virtual_ptrs = [0; SHAPE_KIND_COUNT];
    desc.apu_addrs = [0; SHAPE_KIND_COUNT];
    // SAFETY: Validated writable `SHAPE_CONTEXTS *` above.
    unsafe { write_aligned::<ShapeContextsAbi>(contexts_ptr, desc) }?;
    if let Some(base) = matched_base
        && let Some(removed) = shape_regions.remove(&base)
    {
        if xma_table
            .as_ref()
            .is_some_and(|table| removed.region.contains_range(table.array_va(), 1))
        {
            *xma_table = None;
        }
        drop(removed);
    }
    Ok(())
}
