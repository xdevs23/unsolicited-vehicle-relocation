// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12VertexBufferView, descriptor_increment_size,
};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_raw_uma_bound_fixture::uploaded_vertex_bytes;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};

#[test]
fn bogus_huge_raw_uma_vsharp_is_skipped_without_aborting_execute_command_lists() {
    let h = DrawHarness::new(b"bogus_uma_vs");
    let inc_usize = usize::try_from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ))
    .unwrap_or(32);
    let Ok(heap_mem) = GuestBuffer::new_zeroed(2 * inc_usize) else {
        panic!("guest buf failed");
    };
    let (cbv_heap, _, cbv_shader) = create_live_cbv_heap(&h.module, h.dev, 2, &heap_mem);

    let valid_vb_bytes: Vec<u8> = (0u8..48).map(|i| i.wrapping_add(0x41)).collect();
    let Ok(valid_vb) = GuestBuffer::new_zeroed(valid_vb_bytes.len()) else {
        panic!("vb alloc failed");
    };
    assert!(valid_vb.write_at(0, &valid_vb_bytes));

    let bogus_va = 0x0000_7F00_0000_0000u64;
    let w0 = u32::try_from(bogus_va & 0xFFFF_FFFF).unwrap_or(0);
    let w1 = u32::try_from((bogus_va >> 32) & 0xFFFF).unwrap_or(0) | (0x3FFFu32 << 16);
    let mut bogus_vsharp = [0u8; 32];
    bogus_vsharp[0..4].copy_from_slice(&w0.to_le_bytes());
    bogus_vsharp[4..8].copy_from_slice(&w1.to_le_bytes());
    bogus_vsharp[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    bogus_vsharp[12..16].copy_from_slice(&0x0002_403Cu32.to_le_bytes());
    assert!(heap_mem.write_at(0, &bogus_vsharp));

    let vbv = D3D12VertexBufferView {
        buffer_location: valid_vb.addr(),
        size_in_bytes: 48,
        stride_in_bytes: 16,
    };
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 36, &[0, cbv_shader]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let snap = h.mock.snapshot();
    assert_eq!(snap.uploads.len(), 1);
    assert_eq!(
        uploaded_vertex_bytes(&snap, valid_vb_bytes.len()),
        vec![valid_vb_bytes]
    );

    h.module.release_com(cbv_heap.iface_id, cbv_heap.handle);
    h.release();
}
