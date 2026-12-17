// SPDX-License-Identifier: MIT

use std::ptr;

use uvr_audio_codec::{XMA2_FRAME_END_SENTINEL, XMA2_PACKET_BYTES, XMA2_PACKET_HEADER_BITS};
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, SymbolKey};

use crate::acphal::AcpHalModule;
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::shape::{
    ACP_CMD_ADVANCE_XMA_READ, ACP_CMD_DISABLE_XMA, ACP_CMD_ENABLE_XMA, ACP_CMD_REGISTER_MESSAGES,
    ACP_MESSAGE_WIRE_SIZE, ACP_MSG_COMMAND_COMPLETED, SHAPE_CONTEXT_STRIDES, ShapeContextsAbi,
};
use crate::shape_xma::SHAPE_XMA_OUTPUT_BLOCK_BYTES;
use crate::tests::ptr_u64;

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

fn build_valid_xma2_packet() -> [u8; XMA2_PACKET_BYTES] {
    let mut pkt = [0u8; XMA2_PACKET_BYTES];
    let pkt_hdr: u32 = 1 << 26;
    pkt[0..4].copy_from_slice(&pkt_hdr.to_be_bytes());
    let frame_bits = 64usize;
    let frame_len_u32 = u32::try_from(frame_bits).unwrap_or(64);
    let mut bit_pos = XMA2_PACKET_HEADER_BITS;
    for s in (0..15).rev() {
        if ((frame_len_u32 >> s) & 1) != 0 {
            pkt[bit_pos / 8] |= 1u8 << (7 - (bit_pos % 8));
        }
        bit_pos += 1;
    }
    bit_pos = XMA2_PACKET_HEADER_BITS + frame_bits;
    for s in (0..15).rev() {
        if ((u32::from(XMA2_FRAME_END_SENTINEL) >> s) & 1) != 0 {
            pkt[bit_pos / 8] |= 1u8 << (7 - (bit_pos % 8));
        }
        bit_pos += 1;
    }
    pkt
}

fn create_connected_acphal(acphal: &AcpHalModule) -> (u32, u64) {
    let mut hal_out: u64 = 0;
    let create = acphal.invoke(
        &SymbolKey::Name(String::from("AcpHalCreate")),
        &[ptr_u64(&raw mut hal_out)],
    );
    assert_eq!(create.return_value, HRESULT_S_OK);
    let Some(created) = create.created_object else {
        panic!("expected IAcpHal object");
    };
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
                    0,
                    ptr_u64(&raw const reg_mask),
                    0,
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    (iface, hal)
}

fn submit_acp_cmd(
    acphal: &AcpHalModule,
    iface: u32,
    hal: u64,
    cmd: u32,
    cmd_id: u64,
    payload: &[u32],
    notify_apu: u32,
) {
    assert_eq!(
        acphal
            .invoke_com(
                iface,
                hal,
                2,
                &[
                    u64::from(cmd),
                    cmd_id,
                    0,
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
        counts: [2, 1, 1, 4, 4, 1],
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

#[test]
fn acphal_shape_xma_commands_decode_packets_and_report_messages_accurately() {
    let acphal = AcpHalModule::new();
    let (iface, hal) = create_connected_acphal(&acphal);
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
        &acphal,
        u64::try_from(XMA2_PACKET_BYTES).unwrap_or(2048),
        2048,
    );
    let (_out_va, out_apu) = alloc_apu_block(
        &acphal,
        u64::try_from(SHAPE_XMA_OUTPUT_BLOCK_BYTES * 8).unwrap_or(2048),
        256,
    );
    let (notify_va, notify_apu) = alloc_apu_block(&acphal, 64, 64);

    let pkt = build_valid_xma2_packet();
    let in_addr = usize::try_from(in_va).unwrap_or(0);
    // SAFETY: `in_va` is a valid `XMA2_PACKET_BYTES` allocation from `ApuAlloc`.
    let in_slice = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(in_addr),
            XMA2_PACKET_BYTES,
        )
    };
    in_slice.copy_from_slice(&pkt);

    let mut shape_desc = alloc_and_verify_shape_contexts(&acphal);

    let ctx_addr = usize::try_from(shape_desc.virtual_ptrs[4]).unwrap_or(0);
    // SAFETY: `shape_desc.virtual_ptrs[4]` points to 4 * 16 `u32` context words.
    let ctx_words = unsafe {
        std::slice::from_raw_parts_mut(ptr::with_exposed_provenance_mut::<u32>(ctx_addr), 16)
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

    let notify_ptr = ptr::with_exposed_provenance::<u32>(usize::try_from(notify_va).unwrap_or(0));
    // SAFETY: `notify_va` is a valid 64-byte APU allocation.
    assert_eq!(unsafe { ptr::read(notify_ptr) }, 1);
    let write_block = (ctx_words[0] >> 27) & 0x1F;
    assert!(
        write_block >= 4,
        "expected >= 4 decoded blocks, got {write_block}"
    );

    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ADVANCE_XMA_READ, 0, &[0, 2], 0);
    assert_eq!(ctx_words[9] & 0x1F, 2);

    assert_eq!(acphal.invoke_com(iface, hal, 4, &[]).return_value, 1);
    let popped = pop_acp_message(&acphal, iface, hal);
    assert_eq!(
        popped,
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

    assert_eq!(
        acphal
            .invoke(
                &SymbolKey::Name(String::from("AcpHalReleaseShapeContexts")),
                &[ptr_u64(&raw mut shape_desc)],
            )
            .return_value,
        HRESULT_S_OK
    );
}
