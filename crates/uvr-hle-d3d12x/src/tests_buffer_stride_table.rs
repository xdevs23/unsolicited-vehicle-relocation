// SPDX-License-Identifier: MIT

#[path = "tests_buffer_stride_table_fixture.rs"]
mod fixture;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BUFFER_STRIDE_TABLE_HEADER_BYTES, QueueRole, lookup_packed_buffer_stride};
use uvr_guest_mem::GuestBuffer;

use self::fixture::{create_committed_buffer, find_stride_bindings, setup_stride_dispatch_fixture};
use crate::D3D12XModule;
use crate::descriptor_mem::{
    DescriptorSlotState, ResolvedVaTarget, decode_raw_descriptor_bytes_with_va,
};
use crate::device_descriptors::handle_create_srv_or_uav;
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::queue_submit_prepare::{ExecutionContext, prepare_execution_submission};
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12ShaderResourceViewDescRaw, D3D12UnorderedAccessViewDescRaw,
};
use crate::state::CbvSrvUavDescriptor;
use crate::tests::{create_device_with_iid, make_proxy, ptr_u64};

fn make_vsharp_bytes(gpu_va: u64, stride: u32, num_records: u32, oob_select: u32) -> [u8; 32] {
    let w0 = u32::try_from(gpu_va & 0xFFFF_FFFF).unwrap_or(0);
    let va_hi = u32::try_from((gpu_va >> 32) & 0xFFFF).unwrap_or(0);
    let w1 = va_hi | ((stride & 0x3FFF) << 16);
    let w3 = (oob_select << 28) | (1 << 12) | (4 | (5 << 3) | (6 << 6) | (7 << 9));
    let mut bytes = [0u8; 32];
    bytes[0..4].copy_from_slice(&w0.to_le_bytes());
    bytes[4..8].copy_from_slice(&w1.to_le_bytes());
    bytes[8..12].copy_from_slice(&num_records.to_le_bytes());
    bytes[12..16].copy_from_slice(&w3.to_le_bytes());
    bytes
}

fn decode_stride_slice(bytes: &[u8], offset: u64, range: u64) -> Vec<u32> {
    let Ok(start) = usize::try_from(offset) else {
        panic!("offset overflow");
    };
    let Ok(len) = usize::try_from(range) else {
        panic!("range overflow");
    };
    let slice = &bytes[start..start + len];
    assert_eq!(slice.len() % 4, 0);
    let (chunks, remainder) = slice.as_chunks::<4>();
    assert_eq!(remainder, []);
    chunks.iter().copied().map(u32::from_le_bytes).collect()
}

fn read_tagged_32(buf: &GuestBuffer, offset: usize) -> [u8; 32] {
    let Some(bytes) = buf.read_at(offset, 32) else {
        panic!("failed reading 32 descriptor bytes at {offset}");
    };
    let Ok(arr): Result<[u8; 32], _> = bytes.try_into() else {
        panic!("expected 32 descriptor bytes");
    };
    arr
}

#[test]
fn srv_and_uav_preserve_structure_byte_stride_through_tagged_descriptor_round_trip() {
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let buf = create_committed_buffer(&module, dev, 256);
    let res_proxy = make_proxy(ComInterfaceId::D3D12Resource, buf.handle);

    let srv_desc = D3D12ShaderResourceViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        payload_u64: 2,
        payload_w2: 10,
        payload_w3: 8,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let uav_desc = D3D12UnorderedAccessViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        payload_u64: 1,
        payload_w2: 4,
        payload_w3: 16,
        ..D3D12UnorderedAccessViewDescRaw::default()
    };
    let Ok(storage) = GuestBuffer::new_zeroed(64) else {
        panic!("guest buffer alloc failed");
    };
    let srv_cpu = storage.addr();
    let uav_cpu = srv_cpu + 32;

    assert_eq!(
        handle_create_srv_or_uav(
            &module.inner,
            dev.handle,
            &[
                ptr_u64(&raw const res_proxy),
                ptr_u64(&raw const srv_desc),
                srv_cpu,
            ],
            false,
            true,
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        handle_create_srv_or_uav(
            &module.inner,
            dev.handle,
            &[
                ptr_u64(&raw const res_proxy),
                0,
                ptr_u64(&raw const uav_desc),
                uav_cpu,
            ],
            true,
            true,
        )
        .return_value,
        HRESULT_S_OK
    );

    assert_eq!(
        decode_raw_descriptor_bytes_with_va(read_tagged_32(&storage, 0), |_| None),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: buf.handle,
            offset: 16,
            size: 80,
            is_uav: false,
            stride: 8,
        }))
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(read_tagged_32(&storage, 32), |_| None),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: buf.handle,
            offset: 16,
            size: 64,
            is_uav: true,
            stride: 16,
        }))
    );
}

#[test]
fn decode_gfx10_vsharp_extracts_stride_for_all_oob_select_modes() {
    let va = 0x0000_0001_0000_2000u64;
    let target = ResolvedVaTarget {
        resource_handle: 77,
        offset: 64,
        byte_size: 1024,
        is_image: false,
        is_uav: false,
    };
    let expected_buf = |size, stride| {
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: 77,
            offset: 64,
            size,
            is_uav: false,
            stride,
        }))
    };

    let bytes_oob0 = make_vsharp_bytes(va, 8, 16, 0);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(bytes_oob0, |_| Some(target)),
        expected_buf(128, 8)
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(bytes_oob0, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: 128,
                stride: 8,
            }
        ))
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(make_vsharp_bytes(va, 32, 0, 2), |_| Some(target)),
        expected_buf(960, 32)
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(make_vsharp_bytes(va, 12, 240, 3), |_| Some(target)),
        expected_buf(240, 12)
    );
}

#[test]
fn dispatch_submission_binds_sorted_deduped_stride_table_only_when_pipeline_uses_it() {
    let fx = setup_stride_dispatch_fixture();
    let ops = vec![
        fx.make_dispatch(fx.stride_digest, fx.heap_gpu_a),
        fx.make_dispatch(fx.stride_digest, fx.heap_gpu_a),
        fx.make_dispatch(fx.stride_digest, fx.heap_gpu_b),
        fx.make_dispatch(fx.plain_digest, fx.heap_gpu_a),
    ];
    let exec_ctx = ExecutionContext {
        queue_handle: fx.queue_handle,
        dev_handle: fx.dev_handle,
        role: QueueRole::Compute,
        recorded_ops: &ops,
        live_guest_mem: false,
    };
    let Ok(prepared) = prepare_execution_submission(&fx.module.inner, &exec_ctx) else {
        panic!("prepare_execution_submission must succeed");
    };
    let Some(sub) = prepared.submission.as_ref() else {
        panic!("submission expected");
    };
    let bindings = find_stride_bindings(&sub.gpu_ops);
    assert_eq!(bindings.len(), 4);
    let Some((buf0, off0, len0)) = bindings[0] else {
        panic!("dispatch 0 must bind set 5 binding 1");
    };
    assert_eq!(bindings[1], Some((buf0, off0, len0)));
    let Some((buf2, off2, len2)) = bindings[2] else {
        panic!("dispatch 2 with empty strides must still bind set 5 binding 1");
    };
    assert_eq!(buf2, buf0);
    assert!(off2 > off0);
    assert_eq!(len2, BUFFER_STRIDE_TABLE_HEADER_BYTES as u64);
    assert_eq!(bindings[3], None);

    let Some((_, _, _, packed)) = prepared
        .flushes
        .iter()
        .find(|(_, b, off, _)| *b == buf0 && *off == 0)
    else {
        panic!("stride table flush missing");
    };
    let (Some(b0), Some(b1), Some(b2)) = (
        fx.root_layout.table_binding(0, 0),
        fx.root_layout.table_binding(0, 1),
        fx.root_layout.table_binding(0, 2),
    ) else {
        panic!("table bindings must resolve");
    };
    let words0 = decode_stride_slice(packed, off0, len0);
    assert_eq!(lookup_packed_buffer_stride(&words0, b0), 8);
    assert_eq!(lookup_packed_buffer_stride(&words0, b1), 0);
    assert_eq!(lookup_packed_buffer_stride(&words0, b2), 32);
    assert_eq!(decode_stride_slice(packed, off2, len2), vec![0, 0]);

    if let Some(reservation) = prepared.buffer_stride_table_reservation
        && let Ok(mut tables) = fx.module.inner.lock_tables()
        && let Some(d) = tables.devices.get_mut(&fx.dev_handle)
    {
        d.buffer_stride_table
            .release_reservation(reservation.release_token());
    }
}
