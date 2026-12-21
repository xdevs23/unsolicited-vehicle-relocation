// SPDX-License-Identifier: MIT

use std::ptr;

use uvr_audio_codec::{XMA2_FRAME_END_SENTINEL, XMA2_PACKET_BYTES, XMA2_PACKET_HEADER_BITS};
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, SymbolKey};

use crate::acphal::AcpHalModule;
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::shape::{
    ACP_CMD_ADVANCE_XMA_READ, ACP_CMD_DISABLE_XMA, ACP_CMD_DISABLE_XMAS, ACP_CMD_ENABLE_XMA,
    ACP_CMD_ENABLE_XMAS, ACP_CMD_REGISTER_MESSAGES, ACP_MESSAGE_WIRE_SIZE,
    ACP_MSG_COMMAND_COMPLETED, SHAPE_CONTEXT_STRIDES, ShapeContextsAbi,
};
use crate::shape_xma::SHAPE_XMA_OUTPUT_BLOCK_BYTES;
use crate::tests::{guest_addr_usize, ptr_u64};

pub(crate) const XMA_CTX_COUNT: usize = 4;
pub(crate) const XMA_CTX_WORDS: usize = 16;

fn alloc_apu_block(acphal: &AcpHalModule, size: u64, align: u64) -> (u64, u32) {
    let mut va: u64 = 0;
    let mut apu: u32 = 0;
    assert_eq!(
        acphal
            .invoke(
                &SymbolKey::Name(String::from("ApuAlloc")),
                &[ptr_u64(&raw mut va), ptr_u64(&raw mut apu), size, align],
            )
            .return_value,
        HRESULT_S_OK
    );
    (va, apu)
}

fn write_bits(pkt: &mut [u8], bit_pos: usize, value: u32, width: usize) {
    for i in 0..width {
        if ((value >> (width - 1 - i)) & 1) != 0 {
            let pos = bit_pos + i;
            pkt[pos / 8] |= 1u8 << (7 - (pos % 8));
        }
    }
}

fn build_xma2_packet(frame_count: usize) -> [u8; XMA2_PACKET_BYTES] {
    let mut pkt = [0u8; XMA2_PACKET_BYTES];
    let frame_count_u32 = u32::try_from(frame_count).unwrap_or(1);
    let pkt_hdr = frame_count_u32 << 26;
    pkt[0..4].copy_from_slice(&pkt_hdr.to_be_bytes());
    let frame_bits = 64usize;
    let frame_bits_u32 = u32::try_from(frame_bits).unwrap_or(64);
    let mut bit_pos = XMA2_PACKET_HEADER_BITS;
    for _ in 0..frame_count {
        write_bits(&mut pkt, bit_pos, frame_bits_u32, 15);
        bit_pos += frame_bits;
    }
    write_bits(&mut pkt, bit_pos, u32::from(XMA2_FRAME_END_SENTINEL), 15);
    pkt
}

pub(crate) fn create_connected_acphal(acphal: &AcpHalModule) -> Result<(u32, u64), &'static str> {
    let mut hal_out: u64 = 0;
    let create = acphal.invoke(
        &SymbolKey::Name(String::from("AcpHalCreate")),
        &[ptr_u64(&raw mut hal_out)],
    );
    assert_eq!(create.return_value, HRESULT_S_OK);
    let created = create.created_object.ok_or("expected IAcpHal object")?;
    let (iface, hal) = (created.iface_id, created.handle);
    assert_eq!(
        acphal.invoke_com(iface, hal, 1, &[]).return_value,
        HRESULT_E_FAIL
    );
    assert_eq!(
        acphal.invoke_com(iface, hal, 0, &[64]).return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        acphal.invoke_com(iface, hal, 0, &[64, 64]).return_value,
        HRESULT_S_OK
    );
    let reg_mask = ACP_MSG_COMMAND_COMPLETED;
    assert_eq!(
        acphal
            .invoke_com(
                iface,
                hal,
                2,
                &[
                    u64::from(ACP_CMD_REGISTER_MESSAGES),
                    0,
                    u64::try_from(size_of_val(&reg_mask)).unwrap_or(4),
                    ptr_u64(&raw const reg_mask),
                    0,
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    Ok((iface, hal))
}

pub(crate) fn submit_acp_cmd(
    acphal: &AcpHalModule,
    iface: u32,
    hal: u64,
    cmd: u32,
    cmd_id: u64,
    payload: &[u32],
    notify_apu: u32,
) {
    let data_len = u64::try_from(size_of_val(payload)).unwrap_or(0);
    assert_eq!(
        acphal
            .invoke_com(
                iface,
                hal,
                2,
                &[
                    u64::from(cmd),
                    cmd_id,
                    data_len,
                    ptr_u64(payload.as_ptr()),
                    u64::from(notify_apu),
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
}

fn pop_acp_message(acphal: &AcpHalModule, iface: u32, hal: u64) -> Option<(u32, u32, u64, u32)> {
    let mut msg_bytes = [0u8; ACP_MESSAGE_WIRE_SIZE];
    let res = acphal.invoke_com(iface, hal, 3, &[ptr_u64(msg_bytes.as_mut_ptr())]);
    assert_eq!(res.status, ApiStatus::Ok);
    if res.return_value == 0 {
        return None;
    }
    assert_eq!(res.return_value, 1);
    let msg_kind = u32::from_le_bytes([msg_bytes[0], msg_bytes[1], msg_bytes[2], msg_bytes[3]]);
    let cmd = u32::from_le_bytes([msg_bytes[12], msg_bytes[13], msg_bytes[14], msg_bytes[15]]);
    let cmd_id = u64::from_le_bytes([
        msg_bytes[16],
        msg_bytes[17],
        msg_bytes[18],
        msg_bytes[19],
        msg_bytes[20],
        msg_bytes[21],
        msg_bytes[22],
        msg_bytes[23],
    ]);
    let frame = u32::from_le_bytes([msg_bytes[24], msg_bytes[25], msg_bytes[26], msg_bytes[27]]);
    Some((msg_kind, cmd, cmd_id, frame))
}

fn alloc_and_verify_shape_contexts(acphal: &AcpHalModule) -> ShapeContextsAbi {
    let mut shape_desc = ShapeContextsAbi {
        counts: [2, 1, 1, 4, u32::try_from(XMA_CTX_COUNT).unwrap_or(4), 1],
        ..ShapeContextsAbi::default()
    };
    assert_eq!(
        acphal
            .invoke(
                &SymbolKey::Name(String::from("AcpHalAllocateShapeContexts")),
                &[ptr_u64(&raw mut shape_desc)],
            )
            .return_value,
        HRESULT_S_OK
    );
    let mut expected_offset = 0u64;
    for (kind, &stride) in SHAPE_CONTEXT_STRIDES.iter().enumerate() {
        assert_eq!(
            shape_desc.virtual_ptrs[kind] - shape_desc.virtual_ptrs[0],
            expected_offset
        );
        expected_offset += u64::from(shape_desc.counts[kind]) * stride;
    }
    shape_desc
}

pub(crate) fn setup_xma_test_env(
    acphal: &AcpHalModule,
    frame_count: usize,
) -> Result<(u32, u64, ShapeContextsAbi, u32, u32), &'static str> {
    let (iface, hal) = create_connected_acphal(acphal)?;
    assert_eq!(
        acphal
            .invoke(
                &SymbolKey::Name(String::from("ApuCreateHeap")),
                &[131_072, 65_536],
            )
            .return_value,
        HRESULT_S_OK
    );
    let (in_va, in_apu) = alloc_apu_block(
        acphal,
        u64::try_from(XMA2_PACKET_BYTES).unwrap_or(2048),
        2048,
    );
    let (_out_va, out_apu) = alloc_apu_block(
        acphal,
        u64::try_from(SHAPE_XMA_OUTPUT_BLOCK_BYTES * 24).unwrap_or(6144),
        256,
    );
    let pkt = build_xma2_packet(frame_count);
    let in_addr = guest_addr_usize(in_va);
    // SAFETY: `in_va` is a valid `XMA2_PACKET_BYTES` allocation from `ApuAlloc`.
    let in_slice = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(in_addr),
            XMA2_PACKET_BYTES,
        )
    };
    in_slice.copy_from_slice(&pkt);
    let shape_desc = alloc_and_verify_shape_contexts(acphal);
    Ok((iface, hal, shape_desc, in_apu, out_apu))
}

pub(crate) fn release_shape_contexts(acphal: &AcpHalModule, shape_desc: &mut ShapeContextsAbi) {
    assert_eq!(
        acphal
            .invoke(
                &SymbolKey::Name(String::from("AcpHalReleaseShapeContexts")),
                &[ptr_u64(&raw mut *shape_desc)],
            )
            .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn acphal_shape_xma_commands_decode_packets_and_report_messages_accurately()
-> Result<(), &'static str> {
    let acphal = AcpHalModule::new();
    let (iface, hal, mut shape_desc, in_apu, out_apu) = setup_xma_test_env(&acphal, 1)?;
    let (notify_va, notify_apu) = alloc_apu_block(&acphal, 64, 64);

    let ctx_addr = guest_addr_usize(shape_desc.virtual_ptrs[4]);
    // SAFETY: `shape_desc.virtual_ptrs[4]` points to `XMA_CTX_COUNT * XMA_CTX_WORDS` `u32` words.
    let ctx_words = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u32>(ctx_addr),
            XMA_CTX_WORDS,
        )
    };
    ctx_words[0] = 1 | (1 << 20) | (8 << 22);
    ctx_words[1] = (3 << 27) | (1 << 31);
    ctx_words[5] = in_apu;
    ctx_words[7] = out_apu;

    let cmd_id: u64 = 0x1234_5678_9ABC_DEF0;
    submit_acp_cmd(
        &acphal,
        iface,
        hal,
        ACP_CMD_ENABLE_XMA,
        cmd_id,
        &[0],
        notify_apu,
    );

    let notify_ptr = ptr::with_exposed_provenance::<u32>(guest_addr_usize(notify_va));
    // SAFETY: `notify_va` is a valid 64-byte APU allocation.
    assert_eq!(unsafe { ptr::read(notify_ptr) }, 1);
    let write_block = (ctx_words[0] >> 27) & 0x1F;
    assert!(write_block >= 4);

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[0, 2], 0);
    assert_eq!(ctx_words[9] & 0x1F, 2);

    assert_eq!(acphal.invoke_com(iface, hal, 4, &[]).return_value, 1);
    assert_eq!(
        pop_acp_message(&acphal, iface, hal),
        Some((ACP_MSG_COMMAND_COMPLETED, ACP_CMD_ENABLE_XMA, cmd_id, 1))
    );
    assert_eq!(acphal.invoke_com(iface, hal, 4, &[]).return_value, 0);
    assert_eq!(pop_acp_message(&acphal, iface, hal), None);

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_DISABLE_XMA, 0, &[0], 0);
    assert_eq!(
        acphal.invoke_com(iface, hal, 1, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        acphal.invoke_com(iface, hal, 1, &[]).return_value,
        HRESULT_E_FAIL
    );
    assert_eq!(acphal.invoke_com(iface, hal, 5, &[]).return_value, 0);
    assert_eq!(
        acphal.invoke_com(iface, hal, 4, &[]).return_value,
        HRESULT_E_INVALIDARG
    );
    release_shape_contexts(&acphal, &mut shape_desc);
    Ok(())
}

#[test]
fn shape_xma_stereo_loop_to_zero_decrements_and_hits_eof() -> Result<(), &'static str> {
    let acphal = AcpHalModule::new();
    let (iface, hal, mut shape_desc, in_apu, out_apu) = setup_xma_test_env(&acphal, 1)?;
    let ctx_addr = guest_addr_usize(shape_desc.virtual_ptrs[4]);
    // SAFETY: `shape_desc.virtual_ptrs[4]` points to `XMA_CTX_COUNT * XMA_CTX_WORDS` `u32` words.
    let ctx = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u32>(ctx_addr),
            XMA_CTX_WORDS,
        )
    };
    ctx[0] = 1 | (1 << 12) | (1 << 20) | (16 << 22);
    ctx[1] = (3 << 27) | (1 << 29) | (1 << 31);
    ctx[3] = 0;
    ctx[4] = u32::try_from(XMA2_PACKET_HEADER_BITS).unwrap_or(32);
    ctx[5] = in_apu;
    ctx[7] = out_apu;

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ENABLE_XMAS, 0, &[1], 0);
    assert_eq!((ctx[0] >> 27) & 0x1F, 12);
    assert_eq!((ctx[0] >> 12) & 0xFF, 0);
    assert_eq!((ctx[0] >> 20) & 1, 0);
    assert_eq!((ctx[2] >> 26) & 0x1F, 4);
    assert_eq!((ctx[2] >> 31) & 1, 1);

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_DISABLE_XMAS, 0, &[1], 0);
    release_shape_contexts(&acphal, &mut shape_desc);
    Ok(())
}

#[test]
fn shape_xma_ring_wraparound_and_advance_read_guards() -> Result<(), &'static str> {
    let acphal = AcpHalModule::new();
    let (iface, hal, mut shape_desc, in_apu, out_apu) = setup_xma_test_env(&acphal, 1)?;
    let ctx_addr = guest_addr_usize(shape_desc.virtual_ptrs[4]);
    // SAFETY: `shape_desc.virtual_ptrs[4]` points to `XMA_CTX_COUNT * XMA_CTX_WORDS` `u32` words.
    let all = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u32>(ctx_addr),
            XMA_CTX_COUNT * XMA_CTX_WORDS,
        )
    };
    let ctx0 = &mut all[0..16];
    ctx0[0] = 1 | (1 << 20) | (4 << 22);
    ctx0[1] = (3 << 27) | (1 << 29) | (1 << 31);
    ctx0[5] = in_apu;
    ctx0[7] = out_apu;

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ENABLE_XMA, 0, &[0], 0);
    assert_eq!((ctx0[1] >> 31) & 1, 0);
    assert_eq!((ctx0[0] >> 27) & 0x1F, 0);

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[0, 4], 0);
    assert_eq!(ctx0[9] & 0x1F, 0);
    assert_eq!((ctx0[1] >> 31) & 1, 0);

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[0, 3], 0);
    assert_eq!(ctx0[9] & 0x1F, 3);
    assert_eq!((ctx0[1] >> 31) & 1, 0);
    assert_eq!((ctx0[0] >> 27) & 0x1F, 3);

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[0, 2], 0);
    assert_eq!(ctx0[9] & 0x1F, 1);
    assert_eq!((ctx0[1] >> 31) & 1, 0);
    assert_eq!((ctx0[0] >> 27) & 0x1F, 1);
    assert_eq!((ctx0[2] >> 26) & 0x1F, 4);

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[0, 2], 0);
    assert_eq!(ctx0[9] & 0x1F, 3);
    assert_eq!((ctx0[1] >> 31) & 1, 1);
    assert_eq!((ctx0[0] >> 27) & 0x1F, 2);
    assert_eq!((ctx0[2] >> 26) & 0x1F, 4);

    let ctx1 = &mut all[16..32];
    ctx1[0] = 1 | (1 << 20) | (4 << 22);
    ctx1[1] = (3 << 27) | (1 << 31);
    ctx1[5] = 0x7FFF_F000;
    ctx1[7] = out_apu;
    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ENABLE_XMA, 0, &[1], 0);
    assert_eq!((ctx1[0] >> 20) & 1, 0);
    assert_eq!((ctx1[2] >> 26) & 0x1F, 4);

    let ctx2 = &mut all[32..48];
    ctx2[0] = 4 << 22;
    ctx2[1] = 1 << 31;
    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[2, 1], 0);
    assert_eq!(ctx2[9] & 0x1F, 0);
    assert_eq!((ctx2[1] >> 31) & 1, 1);

    let ctx3 = &mut all[48..64];
    ctx3[0] = 0;
    ctx3[1] = 0;
    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[3, 3], 0);
    assert_eq!(ctx3[9] & 0x1F, 0);
    assert_eq!((ctx3[1] >> 31) & 1, 0);
    release_shape_contexts(&acphal, &mut shape_desc);
    Ok(())
}
