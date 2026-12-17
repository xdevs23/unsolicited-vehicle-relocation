// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, VecDeque};
use std::mem::{align_of, offset_of, size_of};
use std::time::Instant;

use uvr_guest_mem::{arg_u32_at, read_aligned, read_bytes, write_aligned, write_bytes};
use uvr_runtime_core::{ApiStatus, ComCallOutcome};

use crate::acphal::{AcpHalInner, AcpHalState};
use crate::apu_mmap::{MappedApuRegion, ShapeRegionEntry};
use crate::error::{
    AudioError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK,
};
use crate::shape_xma::ShapeXmaTable;

const SHAPE_KIND_COUNT: usize = 6;
const SHAPE_XMA_KIND_INDEX: usize = 4;
pub(crate) const SHAPE_CONTEXT_STRIDES: [u64; SHAPE_KIND_COUNT] = [32, 256, 256, 16, 64, 256];
const ACP_HAL_COMMAND_QUEUE_CAPACITY: u32 = 4096;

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
    connected: bool,
    message_mask: u32,
    message_capacity: usize,
    dropped: u32,
    frame_counter: u32,
    messages: VecDeque<AcpMessage>,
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

    fn post_message(&mut self, kind: u32, payload: &[u8]) {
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

const fn acp_com_hresult(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

fn read_cmd_word(data_ptr: u64, word_index: usize) -> Option<u32> {
    if data_ptr == 0 {
        return None;
    }
    let off = u64::try_from(word_index.checked_mul(4)?).ok()?;
    let addr = data_ptr.checked_add(off)?;
    // SAFETY: `read_bytes::<4>` checks non-null and non-overflowing bounds; caller owns command payload.
    let bytes = unsafe { read_bytes::<4>(addr) }.ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn write_apu_notification(state: &AcpHalState, notification_apu: u32) {
    if notification_apu == 0 || !notification_apu.is_multiple_of(4) {
        return;
    }
    let Some(va) = state.resolve_apu_va_range(notification_apu, 4) else {
        return;
    };
    // SAFETY: `va` is verified inside a live writable APU heap `MappedApuRegion` with 4-byte alignment.
    if unsafe { write_aligned::<u32>(va, 1) }.is_err() {
        eprintln!("uvr-hle-audio: failed to write ACP command notification word");
    }
}

fn encode_command_completed_payload(command: u32, id: u64, frame: u32) -> [u8; 16] {
    let mut payload = [0u8; 16];
    payload[0..4].copy_from_slice(&command.to_le_bytes());
    payload[4..12].copy_from_slice(&id.to_le_bytes());
    payload[12..16].copy_from_slice(&frame.to_le_bytes());
    payload
}

fn handle_submit_command(state: &mut AcpHalState, handle: u64, args: &[u64]) -> ComCallOutcome {
    let Some(command) = arg_u32_at(args, 0) else {
        return acp_com_hresult(HRESULT_E_INVALIDARG);
    };
    let command_id = args.get(1).copied().unwrap_or(0);
    let data_ptr = args.get(3).copied().unwrap_or(0);
    let notification_apu = arg_u32_at(args, 4).unwrap_or(0);

    match command {
        ACP_CMD_REGISTER_MESSAGES => {
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.message_mask |= read_cmd_word(data_ptr, 0).unwrap_or(0);
            }
        }
        ACP_CMD_UNREGISTER_MESSAGES => {
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.message_mask &= !read_cmd_word(data_ptr, 0).unwrap_or(0);
            }
        }
        ACP_CMD_LOAD_FLOWGRAPH => {
            let fg_id = read_cmd_word(data_ptr, 1).unwrap_or(0);
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.post_message(ACP_MSG_FLOWGRAPH_COMPLETED, &fg_id.to_le_bytes());
            }
        }
        ACP_CMD_ENABLE_XMA => {
            if let Some(idx) = read_cmd_word(data_ptr, 0)
                && let Some(xma) = state.xma_table.as_mut()
            {
                xma.enable(idx, &state.heaps);
            }
        }
        ACP_CMD_DISABLE_XMA => {
            if let Some(idx) = read_cmd_word(data_ptr, 0)
                && let Some(xma) = state.xma_table.as_mut()
            {
                xma.disable(idx);
            }
        }
        ACP_CMD_ENABLE_XMAS | ACP_CMD_DISABLE_XMAS => {
            if let Some(xma) = state.xma_table.as_mut() {
                let count = xma.slot_count();
                for idx in 0..count {
                    let word = read_cmd_word(data_ptr, idx / 32).unwrap_or(0);
                    if (word & (1u32 << (idx % 32))) != 0
                        && let Ok(idx_u32) = u32::try_from(idx)
                    {
                        if command == ACP_CMD_ENABLE_XMAS {
                            xma.enable(idx_u32, &state.heaps);
                        } else {
                            xma.disable(idx_u32);
                        }
                    }
                }
            }
        }
        ACP_CMD_ADVANCE_XMA_READ => {
            let idx = read_cmd_word(data_ptr, 0).unwrap_or(u32::MAX);
            let blocks = read_cmd_word(data_ptr, 1).unwrap_or(0);
            if let Some(xma) = state.xma_table.as_mut() {
                xma.advance_read(idx, blocks, &state.heaps);
            }
        }
        _ => {}
    }

    if command_id != 0
        && let Some(session) = state.hal_sessions.get_mut(&handle)
    {
        session.frame_counter = session.frame_counter.wrapping_add(1);
        let payload = encode_command_completed_payload(command, command_id, session.frame_counter);
        session.post_message(ACP_MSG_COMMAND_COMPLETED, &payload);
    }
    write_apu_notification(state, notification_apu);
    acp_com_hresult(HRESULT_S_OK)
}

pub(crate) fn dispatch_acphal_com(
    inner: &AcpHalInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Ok(mut state) = inner.lock_state() else {
        return acp_com_hresult(HRESULT_E_FAIL);
    };
    if !state.hal_sessions.contains_key(&handle) {
        return acp_com_hresult(HRESULT_E_INVALIDARG);
    }
    match slot {
        0 => {
            let (Some(cmd_len), Some(msg_len)) = (arg_u32_at(args, 0), arg_u32_at(args, 1)) else {
                return acp_com_hresult(HRESULT_E_INVALIDARG);
            };
            if cmd_len == 0 || msg_len == 0 {
                return acp_com_hresult(HRESULT_E_INVALIDARG);
            }
            let Ok(capacity) = usize::try_from(msg_len) else {
                return acp_com_hresult(HRESULT_E_INVALIDARG);
            };
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.connected = true;
                session.message_capacity = capacity;
            }
            acp_com_hresult(HRESULT_S_OK)
        }
        1 => {
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                if !session.connected {
                    return acp_com_hresult(HRESULT_E_FAIL);
                }
                session.post_message(ACP_MSG_DISCONNECTED, &[]);
                session.connected = false;
            }
            acp_com_hresult(HRESULT_S_OK)
        }
        2 => handle_submit_command(&mut state, handle, args),
        3 => {
            let Some(&out_ptr) = args.first() else {
                return acp_com_hresult(0);
            };
            if out_ptr == 0 {
                return acp_com_hresult(0);
            }
            let next_msg = state
                .hal_sessions
                .get_mut(&handle)
                .and_then(|session| session.messages.pop_front());
            let Some(msg) = next_msg else {
                return acp_com_hresult(0);
            };
            let bytes = msg.to_le_bytes();
            // SAFETY: `out_ptr` is non-null; `write_bytes::<28>` checks non-null and
            // non-overflowing bounds, and the caller guarantees writable `AcpMessage` storage.
            if unsafe { write_bytes(out_ptr, &bytes) }.is_err() {
                if let Some(session) = state.hal_sessions.get_mut(&handle) {
                    session.messages.push_front(msg);
                }
                return acp_com_hresult(0);
            }
            acp_com_hresult(1)
        }
        4 => {
            let count = state
                .hal_sessions
                .get(&handle)
                .and_then(|session| u64::try_from(session.messages.len()).ok())
                .unwrap_or(0);
            acp_com_hresult(count)
        }
        5 => {
            drop(state.hal_sessions.remove(&handle));
            acp_com_hresult(0)
        }
        6 => {
            if let Some(&out_ptr) = args.first()
                && out_ptr != 0
            {
                // SAFETY: Caller passes a writable `UINT32 *` out pointer for `IAcpHal` queue capacity query.
                if unsafe { write_aligned::<u32>(out_ptr, ACP_HAL_COMMAND_QUEUE_CAPACITY) }.is_err()
                {
                    return acp_com_hresult(HRESULT_E_INVALIDARG);
                }
            }
            acp_com_hresult(HRESULT_S_OK)
        }
        7..=10 => acp_com_hresult(HRESULT_S_OK),
        _ => acp_com_hresult(HRESULT_E_NOTIMPL),
    }
}
