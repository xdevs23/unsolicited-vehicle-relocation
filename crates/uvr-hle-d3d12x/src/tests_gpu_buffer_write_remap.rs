// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ComDispatcher, CreatedComObject, PhysicalPageStore, PhysicalPageStoreConsumer,
};

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12PlacedSubresourceFootprint, D3D12ResourceDesc,
    D3D12SubresourceFootprint, D3D12TextureCopyLocationRaw, D3D12VertexBufferView, DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::srv_decode::{D3D12_SRV_DIMENSION_BUFFER, D3D12UnorderedAccessViewDescRaw};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer;
use crate::tests_root_uma_and_upgrade::create_heap;
use crate::tests_srv_views::{DrawHarness, ok_live};

const PAGE_BYTES: usize = 4096;
const PAGE_BYTES_U64: u64 = 4096;

#[derive(Clone, Copy)]
enum GpuBufferWriteOp {
    CopyBufferRegion,
    CopyResource,
    CopyImageToBuffer,
    FillBuffer,
}

fn create_uma_buffer(h: &DrawHarness, va: u64, size: u64, flags: u32) -> CreatedComObject {
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        pad0: 0,
        alignment: 0,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags,
        pad1: 0,
    };
    let mut out = 0u64;
    create_com_obj(
        &h.module,
        h.dev,
        133,
        &[va, ptr_u64(&raw const desc), 0, 0, 0, ptr_u64(&raw mut out)],
    )
}

fn create_cmd(h: &DrawHarness) -> CreatedComObject {
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, h.alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, h.pso.handle);
    let mut out = 0u64;
    create_com_obj(
        &h.module,
        h.dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

fn submit_cmd(h: &DrawHarness, cmd: CreatedComObject) {
    ok_slot(&h.module, cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
}

fn draw_using_vb(h: &DrawHarness, va: u64) {
    let cmd = create_cmd(h);
    let vbv = D3D12VertexBufferView {
        buffer_location: va,
        size_in_bytes: 4096,
        stride_in_bytes: 16,
    };
    let rtv = [1, ptr_u64(&raw const h.rtv_cpu), 1, 0];
    ok_slot(&h.module, cmd, 50, &rtv);
    ok_slot(&h.module, cmd, 20, &[4]);
    ok_slot(&h.module, cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, cmd, 12, &[3, 1, 0, 0]);
    submit_cmd(h, cmd);
    h.module.release_com(cmd.iface_id, cmd.handle);
}

fn remap_tile(h: &DrawHarness, va: u64) {
    let copy_one_page = D3D12PageMappingRangeRaw {
        range_type: 0,
        pool_page_start: 0,
        page_count: 1,
    };
    let batch = D3D12PageMappingBatchRaw {
        destination: va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(&raw const copy_one_page),
    };
    let remap = [1, ptr_u64(&raw const batch), 0x0000_7000_0000_0000, 1];
    assert_eq!(
        h.module
            .invoke_com(h.queue.iface_id, h.queue.handle, 31, &remap)
            .return_value,
        HRESULT_S_OK
    );
}

fn record_copy_image_to_buffer(
    h: &DrawHarness,
    cmd: CreatedComObject,
    dst_ptr: u64,
    extras: &mut Vec<CreatedComObject>,
) {
    let tex_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        pad0: 0,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0,
        pad1: 0,
    };
    let tex = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &tex_desc);
    extras.push(tex);
    let tex_p = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    let dst_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: dst_ptr,
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: 0,
            footprint: D3D12SubresourceFootprint {
                format: 28,
                width: 32,
                height: 32,
                depth: 1,
                row_pitch: 128,
            },
            pad0: 0,
        },
    };
    let src_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const tex_p),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: 0,
            footprint: D3D12SubresourceFootprint {
                format: 0,
                width: 0,
                height: 0,
                depth: 0,
                row_pitch: 0,
            },
            pad0: 0,
        },
    };
    ok_slot(
        &h.module,
        cmd,
        16,
        &[
            ptr_u64(&raw const dst_loc),
            0,
            0,
            0,
            ptr_u64(&raw const src_loc),
            0,
        ],
    );
}

fn record_fill_buffer(
    h: &DrawHarness,
    cmd: CreatedComObject,
    dst_ptr: u64,
    extras: &mut Vec<CreatedComObject>,
) {
    let (uav_heap, cpu_desc, gpu_desc) = create_heap(
        &h.module,
        h.dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        1,
    );
    extras.push(uav_heap);
    let uav_desc = D3D12UnorderedAccessViewDescRaw {
        format: 42,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        payload_u64: 0,
        payload_w2: 1024,
        payload_w3: 0,
        payload_w4: 0,
        payload_w5: 0,
        payload_w6: 0,
        pad0: 0,
    };
    ok_slot(
        &h.module,
        h.dev,
        20,
        &[dst_ptr, 0, ptr_u64(&raw const uav_desc), cpu_desc],
    );
    let values = [0x2222_2222u32; 4];
    ok_slot(
        &h.module,
        cmd,
        53,
        &[gpu_desc, cpu_desc, dst_ptr, ptr_u64(values.as_ptr()), 0, 0],
    );
}

fn run_gpu_write(
    h: &DrawHarness,
    dst_res: CreatedComObject,
    src_res: CreatedComObject,
    op: GpuBufferWriteOp,
) {
    let cmd = create_cmd(h);
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst_res.handle);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, src_res.handle);
    let mut extras = Vec::new();
    match op {
        GpuBufferWriteOp::CopyBufferRegion => {
            ok_slot(
                &h.module,
                cmd,
                15,
                &[
                    ptr_u64(&raw const dst_p),
                    0,
                    ptr_u64(&raw const src_p),
                    0,
                    PAGE_BYTES_U64,
                ],
            );
        }
        GpuBufferWriteOp::CopyResource => {
            ok_slot(
                &h.module,
                cmd,
                17,
                &[ptr_u64(&raw const dst_p), ptr_u64(&raw const src_p)],
            );
        }
        GpuBufferWriteOp::CopyImageToBuffer => {
            record_copy_image_to_buffer(h, cmd, ptr_u64(&raw const dst_p), &mut extras);
        }
        GpuBufferWriteOp::FillBuffer => {
            record_fill_buffer(h, cmd, ptr_u64(&raw const dst_p), &mut extras);
        }
    }
    submit_cmd(h, cmd);
    h.module.release_com(cmd.iface_id, cmd.handle);
    for obj in extras {
        h.module.release_com(obj.iface_id, obj.handle);
    }
}

fn assert_gpu_write_marks_buffer_for_remap_reupload(op: GpuBufferWriteOp) {
    let h = DrawHarness::new(b"gpu_buf_write_remap_vs");
    h.module
        .attach_physical_page_store(MockPageStore::new() as Arc<dyn PhysicalPageStore>);
    let mem = PageAlignedGuestBuffer::new(48);
    let dst_va = mem.va().next_multiple_of(0x1_0000);
    let src_va = dst_va + 0x1_0000;
    let dst_off = usize::try_from(dst_va - mem.va()).unwrap_or(usize::MAX);
    let src_off = usize::try_from(src_va - mem.va()).unwrap_or(usize::MAX);
    let pattern_11 = [0x11u8; PAGE_BYTES];
    let pattern_22 = [0x22u8; PAGE_BYTES];
    assert!(mem.write_at(dst_off, &pattern_11));
    assert!(mem.write_at(src_off, &pattern_22));

    let dst_res = create_uma_buffer(
        &h,
        dst_va,
        PAGE_BYTES_U64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let src_res = create_uma_buffer(&h, src_va, PAGE_BYTES_U64, 0);

    draw_using_vb(&h, dst_va);
    let Ok((_, Some(dst_gpu_buf))) = h.module.inner.tables.get_resource_buffer(dst_res.handle)
    else {
        panic!("dst buffer must be materialized");
    };
    let count_11_uploads = || {
        h.mock
            .snapshot()
            .uploads
            .iter()
            .filter(|(buf, _, bytes)| *buf == dst_gpu_buf && *bytes == pattern_11)
            .count()
    };
    assert_eq!(count_11_uploads(), 1);

    run_gpu_write(&h, dst_res, src_res, op);
    assert_eq!(count_11_uploads(), 1);

    remap_tile(&h, dst_va);
    assert!(mem.write_at(dst_off, &pattern_11));
    draw_using_vb(&h, dst_va);
    assert_eq!(count_11_uploads(), 2);

    h.module.release_com(src_res.iface_id, src_res.handle);
    h.module.release_com(dst_res.iface_id, dst_res.handle);
    h.release();
}

#[test]
fn copy_buffer_region_marks_destination_for_remap_reupload() {
    assert_gpu_write_marks_buffer_for_remap_reupload(GpuBufferWriteOp::CopyBufferRegion);
}

#[test]
fn copy_resource_buffer_marks_destination_for_remap_reupload() {
    assert_gpu_write_marks_buffer_for_remap_reupload(GpuBufferWriteOp::CopyResource);
}

#[test]
fn copy_image_to_buffer_marks_destination_for_remap_reupload() {
    assert_gpu_write_marks_buffer_for_remap_reupload(GpuBufferWriteOp::CopyImageToBuffer);
}

#[test]
fn fill_buffer_marks_destination_for_remap_reupload() {
    assert_gpu_write_marks_buffer_for_remap_reupload(GpuBufferWriteOp::FillBuffer);
}
