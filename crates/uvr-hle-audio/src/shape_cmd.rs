// SPDX-License-Identifier: MIT

use uvr_actor::ReplySender;
use uvr_guest_mem::{arg_u32_at, read_bytes, write_aligned, write_bytes};
use uvr_runtime_core::{ApiStatus, ComCallOutcome};

use crate::acphal_actor::{AcpHalCommand, AcpHalInner, AcpHalState};
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK};
use crate::shape::{
    ACP_CMD_ADVANCE_XMA_READ, ACP_CMD_DISABLE_XMA, ACP_CMD_DISABLE_XMAS, ACP_CMD_ENABLE_XMA,
    ACP_CMD_ENABLE_XMAS, ACP_CMD_LOAD_FLOWGRAPH, ACP_CMD_REGISTER_MESSAGES,
    ACP_CMD_UNREGISTER_MESSAGES, ACP_HAL_COMMAND_QUEUE_CAPACITY, ACP_MSG_COMMAND_COMPLETED,
    ACP_MSG_DISCONNECTED, ACP_MSG_FLOWGRAPH_COMPLETED, AcpMessage,
};

pub(crate) enum AcpHalComCommand {
    Connect {
        handle: u64,
        capacity: usize,
        reply: ReplySender<u64>,
    },
    Disconnect {
        handle: u64,
        reply: ReplySender<u64>,
    },
    SubmitCommand {
        handle: u64,
        command: u32,
        command_id: u64,
        data_len: u64,
        data_ptr: u64,
        notification_apu: u32,
        reply: ReplySender<u64>,
    },
    PopMessage {
        handle: u64,
        reply: ReplySender<Result<Option<AcpMessage>, u64>>,
    },
    RestoreMessage {
        handle: u64,
        message: AcpMessage,
    },
    MessageCount {
        handle: u64,
        reply: ReplySender<u64>,
    },
    DestroySession {
        handle: u64,
        reply: ReplySender<u64>,
    },
    SessionExists {
        handle: u64,
        reply: ReplySender<bool>,
    },
}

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

pub(crate) fn handle_acphal_com_command(state: &mut AcpHalState, cmd: AcpHalComCommand) {
    match cmd {
        AcpHalComCommand::Connect {
            handle,
            capacity,
            reply,
        } => {
            let hr = if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.connected = true;
                session.message_capacity = capacity;
                HRESULT_S_OK
            } else {
                HRESULT_E_INVALIDARG
            };
            reply.send(hr);
        }
        AcpHalComCommand::Disconnect { handle, reply } => {
            let hr = match state.hal_sessions.get_mut(&handle) {
                Some(session) if !session.connected => HRESULT_E_FAIL,
                Some(session) => {
                    session.post_message(ACP_MSG_DISCONNECTED, &[]);
                    session.connected = false;
                    HRESULT_S_OK
                }
                None => HRESULT_E_INVALIDARG,
            };
            reply.send(hr);
        }
        AcpHalComCommand::SubmitCommand {
            handle,
            command,
            command_id,
            data_len,
            data_ptr,
            notification_apu,
            reply,
        } => {
            let hr = match state.hal_sessions.get(&handle) {
                None => HRESULT_E_INVALIDARG,
                Some(session) if !session.connected => HRESULT_E_FAIL,
                Some(_) => match run_submit_command(state, handle, command, data_ptr, data_len) {
                    Ok(()) => {
                        if command_id != 0
                            && let Some(session) = state.hal_sessions.get_mut(&handle)
                        {
                            session.frame_counter = session.frame_counter.wrapping_add(1);
                            let payload = encode_command_completed_payload(
                                command,
                                command_id,
                                session.frame_counter,
                            );
                            session.post_message(ACP_MSG_COMMAND_COMPLETED, &payload);
                        }
                        write_apu_notification(state, notification_apu);
                        HRESULT_S_OK
                    }
                    Err(hr) => hr,
                },
            };
            reply.send(hr);
        }
        AcpHalComCommand::PopMessage { handle, reply } => {
            let res = match state.hal_sessions.get_mut(&handle) {
                Some(session) => Ok(session.messages.pop_front()),
                None => Err(HRESULT_E_INVALIDARG),
            };
            reply.send(res);
        }
        AcpHalComCommand::RestoreMessage { handle, message } => {
            if let Some(session) = state.hal_sessions.get_mut(&handle) {
                session.messages.push_front(message);
            }
        }
        AcpHalComCommand::MessageCount { handle, reply } => {
            let count = match state.hal_sessions.get(&handle) {
                Some(session) => u64::try_from(session.messages.len()).unwrap_or(0),
                None => HRESULT_E_INVALIDARG,
            };
            reply.send(count);
        }
        AcpHalComCommand::DestroySession { handle, reply } => {
            let hr = if state.hal_sessions.remove(&handle).is_some() {
                0
            } else {
                HRESULT_E_INVALIDARG
            };
            reply.send(hr);
        }
        AcpHalComCommand::SessionExists { handle, reply } => {
            reply.send(state.hal_sessions.contains_key(&handle));
        }
    }
}

fn dispatch_acphal_connect(inner: &AcpHalInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let (Some(cmd_len), Some(msg_len)) = (arg_u32_at(args, 0), arg_u32_at(args, 1)) else {
        return check_session_or_hresult(inner, handle, HRESULT_E_INVALIDARG);
    };
    if cmd_len == 0 || msg_len == 0 {
        return check_session_or_hresult(inner, handle, HRESULT_E_INVALIDARG);
    }
    let Ok(capacity) = usize::try_from(msg_len) else {
        return check_session_or_hresult(inner, handle, HRESULT_E_INVALIDARG);
    };
    let hr = inner
        .ask(|reply| {
            AcpHalCommand::Com(AcpHalComCommand::Connect {
                handle,
                capacity,
                reply,
            })
        })
        .unwrap_or(HRESULT_E_FAIL);
    acp_com_hresult(hr)
}

fn dispatch_acphal_pop_message(inner: &AcpHalInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let Some(&out_ptr) = args.first() else {
        return check_session_or_hresult(inner, handle, 0);
    };
    if out_ptr == 0 {
        return check_session_or_hresult(inner, handle, 0);
    }
    let popped = match inner
        .ask(|reply| AcpHalCommand::Com(AcpHalComCommand::PopMessage { handle, reply }))
    {
        Ok(Ok(Some(msg))) => msg,
        Ok(Ok(None)) => return acp_com_hresult(0),
        Ok(Err(hr)) => return acp_com_hresult(hr),
        Err(_) => return acp_com_hresult(HRESULT_E_FAIL),
    };
    let bytes = popped.to_le_bytes();
    // SAFETY: `out_ptr` is non-null; `write_bytes::<28>` checks non-null and
    // non-overflowing bounds, and the caller guarantees writable `AcpMessage` storage.
    if unsafe { write_bytes(out_ptr, &bytes) }.is_err() {
        inner.tell(AcpHalCommand::Com(AcpHalComCommand::RestoreMessage {
            handle,
            message: popped,
        }));
        return acp_com_hresult(0);
    }
    acp_com_hresult(1)
}

pub(crate) fn dispatch_acphal_com(
    inner: &AcpHalInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    match slot {
        0 => dispatch_acphal_connect(inner, handle, args),
        1 => {
            let hr = inner
                .ask(|reply| AcpHalCommand::Com(AcpHalComCommand::Disconnect { handle, reply }))
                .unwrap_or(HRESULT_E_FAIL);
            acp_com_hresult(hr)
        }
        2 => {
            let (Some(command), Some(data_len_u32)) = (arg_u32_at(args, 0), arg_u32_at(args, 2))
            else {
                return check_session_or_hresult(inner, handle, HRESULT_E_INVALIDARG);
            };
            let command_id = args.get(1).copied().unwrap_or(0);
            let data_ptr = args.get(3).copied().unwrap_or(0);
            let notification_apu = arg_u32_at(args, 4).unwrap_or(0);
            let hr = inner
                .ask(|reply| {
                    AcpHalCommand::Com(AcpHalComCommand::SubmitCommand {
                        handle,
                        command,
                        command_id,
                        data_len: u64::from(data_len_u32),
                        data_ptr,
                        notification_apu,
                        reply,
                    })
                })
                .unwrap_or(HRESULT_E_FAIL);
            acp_com_hresult(hr)
        }
        3 => dispatch_acphal_pop_message(inner, handle, args),
        4 => {
            let count = inner
                .ask(|reply| AcpHalCommand::Com(AcpHalComCommand::MessageCount { handle, reply }))
                .unwrap_or(HRESULT_E_FAIL);
            acp_com_hresult(count)
        }
        5 => {
            let hr = inner
                .ask(|reply| AcpHalCommand::Com(AcpHalComCommand::DestroySession { handle, reply }))
                .unwrap_or(HRESULT_E_FAIL);
            acp_com_hresult(hr)
        }
        6 => {
            match inner
                .ask(|reply| AcpHalCommand::Com(AcpHalComCommand::SessionExists { handle, reply }))
            {
                Ok(true) => {}
                Ok(false) => return acp_com_hresult(HRESULT_E_INVALIDARG),
                Err(_) => return acp_com_hresult(HRESULT_E_FAIL),
            }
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
        7..=10 => check_session_or_hresult(inner, handle, HRESULT_S_OK),
        _ => check_session_or_hresult(inner, handle, HRESULT_E_NOTIMPL),
    }
}

fn check_session_or_hresult(inner: &AcpHalInner, handle: u64, hr: u64) -> ComCallOutcome {
    match inner.ask(|reply| AcpHalCommand::Com(AcpHalComCommand::SessionExists { handle, reply })) {
        Ok(true) => acp_com_hresult(hr),
        Ok(false) => acp_com_hresult(HRESULT_E_INVALIDARG),
        Err(_) => acp_com_hresult(HRESULT_E_FAIL),
    }
}
