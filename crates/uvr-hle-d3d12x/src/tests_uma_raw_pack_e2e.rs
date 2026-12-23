// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{DescriptorResourceRef, RecordedGpuOp};
use uvr_runtime_core::ComDispatcher;

use super::tests::{aligned_base_and_pad, make_patterned_guest_buffer, read_backing};
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12ConstantBufferViewDesc, D3D12DescriptorHeapDesc, D3D12IndexBufferView,
    D3D12VertexBufferView,
};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_raw_uma_bound_fixture::uploaded_bytes_at;
use crate::tests_srv_views::{DrawHarness, ok_live};

#[test]
fn execute_command_lists_coalesces_overlapping_raw_uma_vertex_buffers() {
    let h = DrawHarness::new(b"uma_coalesce_e2e_vs");
    let backing = make_patterned_guest_buffer(8_192, 0x29);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);
    let vbvs = [
        D3D12VertexBufferView {
            buffer_location: aligned_base,
            size_in_bytes: 2_048,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: aligned_base + 256,
            size_in_bytes: 2_048,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: aligned_base + 512,
            size_in_bytes: 2_048,
            stride_in_bytes: 16,
        },
    ];

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 48, &[0, 3, ptr_u64(vbvs.as_ptr())]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let snap = h.mock.snapshot();
    assert_eq!(snap.uploads.len(), 1);
    let (span_buf, _, _) = snap.uploads[0];

    let mut bound_offsets = Vec::new();
    for op in &snap.submitted_ops {
        if let RecordedGpuOp::BindVertexBuffers { buffers, .. } = op {
            for b in buffers {
                assert_eq!(b.buffer, span_buf);
                bound_offsets.push(b.offset);
            }
        }
    }
    let first = bound_offsets[0];
    assert_eq!(bound_offsets, vec![first, first + 256, first + 512]);
    assert_eq!(
        uploaded_bytes_at(&snap, span_buf, first, 2_560),
        read_backing(&backing, head_pad, 2_560)
    );
    h.release();
}

fn create_cbv_heap_and_view(
    h: &DrawHarness,
    buffer_location: u64,
    size_in_bytes: u32,
) -> (uvr_runtime_core::CreatedComObject, u64) {
    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 2,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let heap = create_com_obj(
        &h.module,
        h.dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
    );
    let cpu_start = h
        .module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    let gpu_start = h
        .module
        .invoke_com(heap.iface_id, heap.handle, 10, &[])
        .return_value;
    let cbv_desc = D3D12ConstantBufferViewDesc {
        buffer_location,
        size_in_bytes,
        pad0: 0,
    };
    ok_slot(
        &h.module,
        h.dev,
        17,
        &[ptr_u64(&raw const cbv_desc), cpu_start],
    );
    (heap, gpu_start)
}

#[test]
fn execute_command_lists_binds_vb_ib_from_one_span_and_stages_misaligned_cbv() {
    let h = DrawHarness::new(b"uma_unaligned_vb_cbv_vs");
    let backing = make_patterned_guest_buffer(16_384, 0xA7);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);
    let (heap, gpu_start) = create_cbv_heap_and_view(&h, aligned_base + 80, 512);

    let vbvs = [
        D3D12VertexBufferView {
            buffer_location: aligned_base + 80,
            size_in_bytes: 512,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: aligned_base + 176,
            size_in_bytes: 4_000,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: aligned_base + 272,
            size_in_bytes: 3_904,
            stride_in_bytes: 16,
        },
    ];
    let ibv = D3D12IndexBufferView {
        buffer_location: aligned_base + 368,
        size_in_bytes: 128,
        format: 57,
    };

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 48, &[0, 3, ptr_u64(vbvs.as_ptr())]);
    ok_slot(&h.module, h.cmd, 47, &[ptr_u64(&raw const ibv)]);
    ok_slot(&h.module, h.cmd, 36, &[0, gpu_start]);
    ok_slot(&h.module, h.cmd, 13, &[6, 1, 0, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let snap = h.mock.snapshot();
    assert_eq!(snap.uploads.len(), 2);

    let mut vb_buffers = Vec::new();
    let mut vb_offsets = Vec::new();
    let mut ib_offset = None;
    let mut cbv_bind = None;
    for op in &snap.submitted_ops {
        match op {
            RecordedGpuOp::BindVertexBuffers { buffers, .. } => {
                vb_buffers.extend(buffers.iter().map(|b| b.buffer));
                vb_offsets.extend(buffers.iter().map(|b| b.offset));
            }
            RecordedGpuOp::BindIndexBuffer(bind) => {
                vb_buffers.push(bind.buffer);
                ib_offset = Some(bind.offset);
            }
            RecordedGpuOp::BindDescriptors(desc) => {
                for w in &desc.writes {
                    if let DescriptorResourceRef::Buffer { buffer, offset, .. } = w.resource {
                        cbv_bind = Some((buffer, offset));
                    }
                }
            }
            _ => {}
        }
    }
    assert_eq!(vb_offsets.len(), 3);
    let Some((cbv_buf, cbv_off)) = cbv_bind else {
        panic!("missing CBV bind");
    };
    let Some(ib_off) = ib_offset else {
        panic!("missing IB bind");
    };
    assert_eq!(cbv_off % 256, 0);
    let span_buf = vb_buffers[0];
    assert!(vb_buffers.iter().all(|&buf| buf == span_buf));
    assert_ne!(cbv_buf, span_buf);
    assert_eq!(
        uploaded_bytes_at(&snap, cbv_buf, cbv_off, 512),
        read_backing(&backing, head_pad + 80, 512)
    );
    assert_eq!(vb_offsets[1] % 16, 0);
    assert_eq!(vb_offsets[1] - vb_offsets[0], 96);
    assert_eq!(vb_offsets[2] - vb_offsets[1], 96);
    assert_eq!(ib_off - vb_offsets[2], 96);
    assert_eq!(
        uploaded_bytes_at(&snap, span_buf, vb_offsets[1], 4_000),
        read_backing(&backing, head_pad + 176, 4_000)
    );
    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}
