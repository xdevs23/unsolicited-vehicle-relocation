// SPDX-License-Identifier: MIT

use uvr_guest_mem::{arg_u32_at, read_bytes, write_aligned, write_bytes};
use uvr_runtime_core::{ApiStatus, ComCallOutcome};

use crate::acphal::{AcpHalInner, AcpHalState};
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK};
use crate::shape::{
    ACP_CMD_ADVANCE_XMA_READ, ACP_CMD_DISABLE_XMA, ACP_CMD_DISABLE_XMAS, ACP_CMD_ENABLE_XMA,
    ACP_CMD_ENABLE_XMAS, ACP_CMD_LOAD_FLOWGRAPH, ACP_CMD_REGISTER_MESSAGES,
    ACP_CMD_UNREGISTER_MESSAGES, ACP_HAL_COMMAND_QUEUE_CAPACITY, ACP_MSG_COMMAND_COMPLETED,
    ACP_MSG_DISCONNECTED, ACP_MSG_FLOWGRAPH_COMPLETED,
};

const fn acp_com_hresult(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

fn read_cmd_word(data_ptr: u64, data_len: u64, word_index: usize) -> Result<u32, u64> {
    if data_ptr == 0 {
        return Err(HRESULT_E_INVALIDARG);
    }
    let off = word_index
        .checked_mul(4)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or(HRESULT_E_INVALIDARG)?;
    let end_off = off.checked_add(4).ok_or(HRESULT_E_INVALIDARG)?;
    if end_off > data_len {
        return Err(HRESULT_E_INVALIDARG);
    }
    let addr = data_ptr.checked_add(off).ok_or(HRESULT_E_INVALIDARG)?;
    // SAFETY: `read_bytes::<4>` checks non-null and non-overflowing bounds; caller owns command payload.
    let bytes = unsafe { read_bytes::<4>(addr) }.map_err(|_| HRESULT_E_INVALIDARG)?;
    Ok(u32::from_le_bytes(bytes))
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

#[derive(Clone, Copy)]
enum XmaSlotAction {
    Enable,
    Disable,
}

fn apply_xma_slot_mask(
    state: &mut AcpHalState,
    data_ptr: u64,
    data_len: u64,
    action: XmaSlotAction,
) -> Result<(), u64> {
    let Some(xma) = state.xma_table.as_mut() else {
        return Ok(());
    };
    let count = xma.slot_count();
    let words = count.div_ceil(32);
    let required = words
        .checked_mul(4)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or(HRESULT_E_INVALIDARG)?;
    if data_ptr == 0 || data_len < required {
        return Err(HRESULT_E_INVALIDARG);
    }
    let mut masks = Vec::with_capacity(words);
    for word_idx in 0..words {
        masks.push(read_cmd_word(data_ptr, data_len, word_idx)?);
    }
    for (word_idx, mask) in masks.into_iter().enumerate() {
        if mask == 0 {
            continue;
        }
        for bit in 0..32usize {
            let idx = word_idx * 32 + bit;
            if idx >= count {
                break;
            }
            if (mask & (1u32 << bit)) != 0
                && let Ok(idx_u32) = u32::try_from(idx)
            {
                match action {
                    XmaSlotAction::Enable => xma.enable(idx_u32, &state.heaps),
                    XmaSlotAction::Disable => xma.disable(idx_u32),
                }
            }
        }
    }
    Ok(())
}

fn run_submit_command(
    state: &mut AcpHalState,
    handle: u64,
    command: u32,
    data_ptr: u64,
    data_len: u64,
) -> Result<(), u64> {
    match command {
        ACP_CMD_REGISTER_MESSAGES => {
            let mask = read_cmd_word(data_ptr, data_len, 0)?;
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.message_mask |= mask;
            }
        }
        ACP_CMD_UNREGISTER_MESSAGES => {
            let mask = read_cmd_word(data_ptr, data_len, 0)?;
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.message_mask &= !mask;
            }
        }
        ACP_CMD_LOAD_FLOWGRAPH => {
            let fg_id = read_cmd_word(data_ptr, data_len, 1)?;
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.post_message(ACP_MSG_FLOWGRAPH_COMPLETED, &fg_id.to_le_bytes());
            }
        }
        ACP_CMD_ENABLE_XMA => {
            let idx = read_cmd_word(data_ptr, data_len, 0)?;
            if let Some(xma) = state.xma_table.as_mut() {
                xma.enable(idx, &state.heaps);
            }
        }
        ACP_CMD_DISABLE_XMA => {
            let idx = read_cmd_word(data_ptr, data_len, 0)?;
            if let Some(xma) = state.xma_table.as_mut() {
                xma.disable(idx);
            }
        }
        ACP_CMD_ENABLE_XMAS => {
            apply_xma_slot_mask(state, data_ptr, data_len, XmaSlotAction::Enable)?;
        }
        ACP_CMD_DISABLE_XMAS => {
            apply_xma_slot_mask(state, data_ptr, data_len, XmaSlotAction::Disable)?;
        }
        ACP_CMD_ADVANCE_XMA_READ => {
            let idx = read_cmd_word(data_ptr, data_len, 0)?;
            let blocks = read_cmd_word(data_ptr, data_len, 1)?;
            if let Some(xma) = state.xma_table.as_mut() {
                xma.advance_read(idx, blocks, &state.heaps);
            }
        }
        _ => {}
    }
    Ok(())
}

fn handle_submit_command(state: &mut AcpHalState, handle: u64, args: &[u64]) -> ComCallOutcome {
    if !state
        .hal_sessions
        .get(&handle)
        .is_some_and(|session| session.connected)
    {
        return acp_com_hresult(HRESULT_E_FAIL);
    }
    let (Some(command), Some(data_len_u32)) = (arg_u32_at(args, 0), arg_u32_at(args, 2)) else {
        return acp_com_hresult(HRESULT_E_INVALIDARG);
    };
    let command_id = args.get(1).copied().unwrap_or(0);
    let data_ptr = args.get(3).copied().unwrap_or(0);
    let notification_apu = arg_u32_at(args, 4).unwrap_or(0);

    if let Err(hr) = run_submit_command(state, handle, command, data_ptr, u64::from(data_len_u32)) {
        return acp_com_hresult(hr);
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
