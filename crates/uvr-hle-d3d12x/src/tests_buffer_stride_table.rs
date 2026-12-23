// SPDX-License-Identifier: MIT

#[path = "tests_buffer_stride_table_fixture.rs"]
mod fixture;

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_HEADER_BYTES, BUFFER_STRIDE_TABLE_HEADER_DWORDS,
    BUFFER_STRIDE_TABLE_LANE_BASE_DWORD, BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD,
    BUFFER_STRIDE_TABLE_LANE_DWORDS, BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD,
    BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD, BufferElement, BufferFormatLayout,
    BufferNumericFormat, BufferStrideTableEntry, DESCRIPTOR_BINDING_PARAM_STRIDE, QueueRole,
    RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;

use self::fixture::{find_stride_bindings, setup_stride_dispatch_fixture};
use super::{BufferStrideBatch, sync_buffer_stride_table};
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::descriptor_mem::va_target::ResolvedVaTarget;
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::device_descriptors::handle_create_srv_or_uav;
use crate::device_placed_srv::handle_create_placed_srv_x;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::queue_submit_stages::{SubmitRequest, prepare_execution_submission};
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12PlacementSrvDescRaw, D3D12ShaderResourceViewDescRaw,
    D3D12UnorderedAccessViewDescRaw,
};
use crate::state::CbvSrvUavDescriptor;
use crate::submit_profile::SubmitProfile;
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_buffer_element::{raw_element, typed_element};

fn lookup_packed_buffer_element(words: &[u32], binding: u32) -> Option<BufferElement> {
    let Some(&lane_count) = words.get(BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD as usize) else {
        return BufferElement::unpack(0);
    };
    let lane = binding % DESCRIPTOR_BINDING_PARAM_STRIDE;
    let group = binding / DESCRIPTOR_BINDING_PARAM_STRIDE;
    if lane >= lane_count {
        return BufferElement::unpack(0);
    }
    let dir_off = BUFFER_STRIDE_TABLE_HEADER_DWORDS + lane * BUFFER_STRIDE_TABLE_LANE_DWORDS;
    let base = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_BASE_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let min_group = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let group_len = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let rel_group = group.wrapping_sub(min_group);
    let word = if group < min_group || rel_group >= group_len {
        0
    } else {
        words
            .get(base.wrapping_add(rel_group) as usize)
            .copied()
            .unwrap_or(0)
    };
    BufferElement::unpack(word)
}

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

fn byte_unorm_element(stride: u32) -> BufferElement {
    typed_element(stride, BufferFormatLayout::R8, BufferNumericFormat::Unorm)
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
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let buf = dt.committed_resource(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc);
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
            &mut dt.tables,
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
            &mut dt.tables,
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
            element: raw_element(8),
        }))
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(read_tagged_32(&storage, 32), |_| None),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: buf.handle,
            offset: 16,
            size: 64,
            is_uav: true,
            element: raw_element(16),
        }))
    );

    dt.release_com(buf.iface_id, buf.handle);
    dt.release_com(dev.iface_id, dev.handle);
}

#[test]
fn tagged_descriptor_rejects_stride_overflow_and_stray_high_bits_on_non_buffer_kinds() {
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 1 << 25,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let buf = dt.committed_resource(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc);
    let res_proxy = make_proxy(ComInterfaceId::D3D12Resource, buf.handle);
    let Ok(storage) = GuestBuffer::new_zeroed(32) else {
        panic!("guest buffer alloc failed");
    };
    let overflow_srv = D3D12ShaderResourceViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        payload_u64: 0,
        payload_w2: 1,
        payload_w3: 1 << 24,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    assert_eq!(
        handle_create_srv_or_uav(
            &mut dt.tables,
            dev.handle,
            &[
                ptr_u64(&raw const res_proxy),
                ptr_u64(&raw const overflow_srv),
                storage.addr(),
            ],
            false,
            true,
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );

    let overflow_placed = D3D12PlacementSrvDescRaw {
        srv: overflow_srv,
        gpu_va: 0x0000_0700_0000_1000,
    };
    assert_eq!(
        handle_create_placed_srv_x(
            &dt.services,
            &mut dt.tables,
            dev.handle,
            &[
                ptr_u64(&raw const buf_desc),
                ptr_u64(&raw const overflow_placed),
                storage.addr(),
            ],
            true,
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );

    let mut corrupt_image = [0u8; 32];
    corrupt_image[0..4].copy_from_slice(&0x5556_5244u32.to_ne_bytes());
    corrupt_image[4..8].copy_from_slice(&((1u32 << 4) | 3u32).to_ne_bytes());
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(corrupt_image, |_| None),
        None
    );

    let mut corrupt_null = [0u8; 32];
    corrupt_null[0..4].copy_from_slice(&0x5556_5244u32.to_ne_bytes());
    corrupt_null[4..8].copy_from_slice(&((2u32 << 4) | 5u32).to_ne_bytes());
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(corrupt_null, |_| None),
        None
    );
    dt.release_com(buf.iface_id, buf.handle);
    dt.release_com(dev.iface_id, dev.handle);
}

#[test]
fn sync_buffer_stride_table_rejects_non_bind_op_index() {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let mut batch = BufferStrideBatch::new(4);
    batch.record_bind(
        0,
        &[BufferStrideTableEntry {
            binding: 0,
            element: raw_element(16),
        }],
    );
    let mut ops = vec![RecordedGpuOp::EndRendering];
    let mut flushes = Vec::new();
    let res = sync_buffer_stride_table(&mut dt.tables, dev.handle, batch, &mut ops, &mut flushes);
    assert!(matches!(res, Err(D3D12XError::RuntimeFault)));
    dt.release_com(dev.iface_id, dev.handle);
}

#[test]
fn decode_gfx10_vsharp_extracts_stride_for_all_oob_select_modes() {
    let va = 0x0000_0001_0000_2000u64;
    let target = ResolvedVaTarget {
        resource_handle: 77,
        offset: 64,
        byte_size: 1024,
        is_image: false,
        resource_format: uvr_gfx_core::PixelFormat::Unknown,
    };
    let expected_buf = |size, stride| {
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: 77,
            offset: 64,
            size,
            is_uav: false,
            element: byte_unorm_element(stride),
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
                is_uav: false,
                element: byte_unorm_element(8),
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
    let ops: Arc<[crate::state::RecordedCmdOp]> = Arc::from(vec![
        fx.make_dispatch(fx.stride_digest, fx.heap_gpu_a),
        fx.make_dispatch(fx.stride_digest, fx.heap_gpu_a),
        fx.make_dispatch(fx.stride_digest, fx.heap_gpu_b),
        fx.make_dispatch(fx.plain_digest, fx.heap_gpu_a),
    ]);
    let Ok(prepared) = prepare_execution_submission(
        &fx.module.inner,
        SubmitRequest {
            queue_handle: fx.queue.handle,
            dev_handle: fx.dev.handle,
            role: QueueRole::Compute,
            recorded_ops: ops,
            live_guest_mem: false,
            pending_async: crate::pso_resolve::PendingAsyncPipelines::new(),
        },
        &SubmitProfile::default(),
    ) else {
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

    let Some((_, _, _, packed, _)) = prepared
        .flushes
        .iter()
        .find(|(_, b, off, ..)| *b == buf0 && *off == 0)
    else {
        panic!("stride table flush missing");
    };
    let [Some(b0), Some(b1), Some(b2), Some(b3)] =
        [0, 1, 2, 3].map(|slot| fx.root_layout.table_binding(0, slot))
    else {
        panic!("table bindings must resolve");
    };
    let words0 = decode_stride_slice(packed, off0, len0);
    assert_eq!(
        lookup_packed_buffer_element(&words0, b0),
        Some(raw_element(8))
    );
    assert_eq!(
        lookup_packed_buffer_element(&words0, b1),
        Some(typed_element(
            4,
            BufferFormatLayout::Rg16,
            BufferNumericFormat::Uint
        ))
    );
    assert_eq!(
        lookup_packed_buffer_element(&words0, b2),
        Some(raw_element(32))
    );
    assert_eq!(
        lookup_packed_buffer_element(&words0, b3),
        Some(typed_element(
            4,
            BufferFormatLayout::Rgba8,
            BufferNumericFormat::Unorm
        ))
    );
    assert_eq!(decode_stride_slice(packed, off2, len2), vec![0, 0]);

    if let Some(reservation) = prepared.buffer_stride_table_reservation {
        assert!(
            fx.module
                .inner
                .tables
                .release_buffer_stride_table_reservation(fx.dev.handle, reservation.release_token())
                .is_ok()
        );
    }
    fx.release_all();
}
