// SPDX-License-Identifier: MIT

use std::ptr;

use uvr_audio_codec::{XMA2_PACKET_BYTES, XMA2_PACKET_HEADER_BITS};
use uvr_runtime_core::{ApiModule, ComDispatcher, SymbolKey};

use crate::acphal::AcpHalModule;
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG};
use crate::shape::{ACP_CMD_ADVANCE_XMA_READ, ACP_CMD_ENABLE_XMA};
use crate::tests::{guest_addr_usize, ptr_u64};
use crate::tests_shape_xma::{
    XMA_CTX_COUNT, XMA_CTX_WORDS, create_connected_acphal, release_shape_contexts,
    setup_xma_test_env, submit_acp_cmd,
};

#[test]
fn shape_xma_nonzero_loop_start_infinite_loop_and_oob_loop_end() -> Result<(), &'static str> {
    let acphal = AcpHalModule::new();
    let (iface, hal, mut shape_desc, in_apu, out_apu) = setup_xma_test_env(&acphal, 2)?;
    let ctx_addr = guest_addr_usize(shape_desc.virtual_ptrs[4]);
    // SAFETY: `shape_desc.virtual_ptrs[4]` points to `XMA_CTX_COUNT * XMA_CTX_WORDS` `u32` words.
    let all = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u32>(ctx_addr),
            XMA_CTX_COUNT * XMA_CTX_WORDS,
        )
    };
    let frame1_bit = u32::try_from(XMA2_PACKET_HEADER_BITS + 64).unwrap_or(96);

    let ctx0 = &mut all[0..16];
    ctx0[0] = 1 | (1 << 12) | (1 << 20) | (24 << 22);
    ctx0[1] = (3 << 27) | (1 << 29) | (1 << 31);
    ctx0[3] = frame1_bit;
    ctx0[4] = frame1_bit;
    ctx0[5] = in_apu;
    ctx0[7] = out_apu;
    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ENABLE_XMA, 0, &[0], 0);
    assert_eq!((ctx0[0] >> 27) & 0x1F, 20);
    assert_eq!((ctx0[0] >> 12) & 0xFF, 0);
    assert_eq!((ctx0[0] >> 20) & 1, 0);

    let ctx1 = &mut all[16..32];
    ctx1[0] = 1 | (255 << 12) | (1 << 20) | (16 << 22);
    ctx1[1] = (3 << 27) | (1 << 29) | (1 << 31);
    ctx1[3] = frame1_bit;
    ctx1[4] = frame1_bit;
    ctx1[5] = in_apu;
    ctx1[7] = out_apu;
    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ENABLE_XMA, 0, &[1], 0);
    assert_eq!((ctx1[0] >> 12) & 0xFF, 255);
    assert_eq!((ctx1[0] >> 20) & 1, 1);

    let ctx2 = &mut all[32..48];
    ctx2[0] = 1 | (3 << 12) | (1 << 20) | (24 << 22);
    ctx2[1] = (3 << 27) | (1 << 29) | (1 << 31);
    ctx2[3] = 0;
    ctx2[4] = u32::try_from(XMA2_PACKET_BYTES * 8 + 100).unwrap_or(20_000);
    ctx2[5] = in_apu;
    ctx2[7] = out_apu;
    submit_acp_cmd(&acphal, iface, hal, ACP_CMD_ENABLE_XMA, 0, &[2], 0);
    assert_eq!((ctx2[0] >> 12) & 0xFF, 3);
    assert_eq!((ctx2[0] >> 27) & 0x1F, 18);
    assert_eq!((ctx2[0] >> 20) & 1, 0);
    release_shape_contexts(&acphal, &mut shape_desc);
    Ok(())
}

#[test]
fn acphal_rejects_empty_heap_unconnected_and_short_payloads() -> Result<(), &'static str> {
    let acphal = AcpHalModule::new();
    assert_eq!(
        acphal
            .invoke(&SymbolKey::Name(String::from("ApuCreateHeap")), &[0, 0])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    let mut hal_out: u64 = 0;
    let create = acphal.invoke(
        &SymbolKey::Name(String::from("AcpHalCreate")),
        &[ptr_u64(&raw mut hal_out)],
    );
    let created = create.created_object.ok_or("expected IAcpHal object")?;
    assert_eq!(
        acphal
            .invoke_com(
                created.iface_id,
                created.handle,
                2,
                &[u64::from(ACP_CMD_ENABLE_XMA), 0, 4, 0, 0],
            )
            .return_value,
        HRESULT_E_FAIL
    );

    let (iface, hal) = create_connected_acphal(&acphal)?;
    let word: u32 = 0;
    assert_eq!(
        acphal
            .invoke_com(
                iface,
                hal,
                2,
                &[
                    u64::from(ACP_CMD_ENABLE_XMA),
                    99,
                    0,
                    ptr_u64(&raw const word),
                    0,
                ],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        acphal
            .invoke_com(iface, hal, 2, &[u64::from(ACP_CMD_ENABLE_XMA), 99])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        acphal
            .invoke_com(
                iface,
                hal,
                2,
                &[
                    u64::from(ACP_CMD_ADVANCE_XMA_READ),
                    99,
                    4,
                    ptr_u64(&raw const word),
                    0,
                ],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(acphal.invoke_com(iface, hal, 4, &[]).return_value, 0);
    Ok(())
}
