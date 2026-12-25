// SPDX-License-Identifier: MIT

#[path = "tests_vsharp_garbage.rs"]
mod vsharp_garbage_tests;
#[path = "tests_vsharp_validation.rs"]
mod vsharp_validation_tests;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12VertexBufferView, descriptor_increment_size,
};
use crate::descriptor_mem::va_target::ResolvedVaTarget;
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::state::CbvSrvUavDescriptor;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_buffer_element::packed_float_element;
use crate::tests_raw_uma_bound_fixture::uploaded_vertex_bytes;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};
use crate::uma_read::read_live_uma_bytes;

fn encode_vsharp_bytes(gpu_va: u64, stride: u32, num_records: u32, word3: u32) -> [u8; 32] {
    let Ok(lo) = u32::try_from(gpu_va & 0xFFFF_FFFF) else {
        panic!("low 32-bit mask must fit in u32");
    };
    let Ok(hi) = u32::try_from((gpu_va >> 32) & 0xFFFF) else {
        panic!("high 16-bit mask must fit in u32");
    };
    let w1 = hi | ((stride & 0x3FFF) << 16);
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&lo.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out[8..12].copy_from_slice(&num_records.to_le_bytes());
    out[12..16].copy_from_slice(&word3.to_le_bytes());
    out
}

#[test]
fn decode_gfx10_buffer_descriptor_honors_oob_select_resource_level_and_add_tid() {
    let va = 0x0000_3456_789A_0000u64;
    let base_w3 = 0x0002_4FACu32 | (1u32 << 24) | (1u32 << 23);

    let oob0 = encode_vsharp_bytes(va, 16, 10, base_w3);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(oob0, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: 160,
                is_uav: false,
                element: packed_float_element(16),
            }
        ))
    );
    let oob1 = encode_vsharp_bytes(va, 32, 12, base_w3 | (1u32 << 28));
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(oob1, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: 384,
                is_uav: false,
                element: packed_float_element(32),
            }
        ))
    );
    let oob2 = encode_vsharp_bytes(va, 64, u32::MAX, base_w3 | (2u32 << 28));
    assert_eq!(decode_raw_descriptor_bytes_with_va(oob2, |_| None), None);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(oob2, |_| Some(ResolvedVaTarget {
            resource_handle: 42,
            offset: 256,
            byte_size: 4096,
            is_image: false,
            resource_format: uvr_gfx_core::PixelFormat::Unknown,
        })),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: 42,
            offset: 256,
            size: 3840,
            is_uav: false,
            element: packed_float_element(64),
        }))
    );
    let oob3 = encode_vsharp_bytes(va, 64, 512, base_w3 | (3u32 << 28));
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(oob3, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: 512,
                is_uav: false,
                element: packed_float_element(64),
            }
        ))
    );
}

#[test]
fn mapped_start_with_huge_unmapped_tail_returns_none_without_oom() {
    let Ok(mapped_head) = GuestBuffer::new_zeroed(4096) else {
        panic!("guest buffer alloc failed");
    };
    let Ok(huge_len) = usize::try_from(u64::from(u32::MAX) * 64) else {
        panic!("256 GiB length must fit in 64-bit usize");
    };
    assert!(matches!(
        read_live_uma_bytes(mapped_head.addr(), huge_len, None),
        Ok(None)
    ));

    let h = DrawHarness::new(b"mapped_head_huge_tail_vs");
    let Ok(inc_usize) = usize::try_from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    )) else {
        panic!("descriptor increment must fit in usize");
    };
    let Ok(heap_mem) = GuestBuffer::new_zeroed(2 * inc_usize) else {
        panic!("descriptor heap alloc failed");
    };
    let (cbv_heap, _, cbv_shader) = create_live_cbv_heap(&h.module, h.dev, 2, &heap_mem);
    let huge_vsharp = encode_vsharp_bytes(
        mapped_head.addr(),
        64,
        u32::MAX,
        0x0002_4FACu32 | (1u32 << 24) | (1u32 << 28),
    );
    assert!(heap_mem.write_at(0, &huge_vsharp));

    let valid_vb_bytes: Vec<u8> = (0u8..48).map(|i| i.wrapping_add(0x31)).collect();
    let Ok(valid_vb) = GuestBuffer::new_zeroed(valid_vb_bytes.len()) else {
        panic!("vb alloc failed");
    };
    assert!(valid_vb.write_at(0, &valid_vb_bytes));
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
