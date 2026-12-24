// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{ImageHandle, RecordedGpuOp, ResourceHeapSlot, ResourceHeapUpdate};
use uvr_runtime_core::{
    ComDispatcher, ComInvokeContext, ComInvokeOutcome, SurfaceLayoutCalculatorConsumer,
};

use super::fixture::{
    HEAP_MARKER, bind_heap_on_cmd, buf_resource_desc, create_comp_pso, create_live_resource_heap,
    encode_gfx10_vsharp, new_guest_buf, ok_live, submit_list_live, write_buf_srv_live,
    write_tex_srv_live,
};
use super::{create_queue_alloc_cmd, setup_module};
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_HEAP_TYPE_DEFAULT, D3D12DescriptorHeapDesc, D3D12Range,
};
use crate::error::HRESULT_S_OK;
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_uma_image_sync::RowReverseDetileCalculator;
use crate::tests_uma_image_sync_state::{create_placed_tex, placed_tex_desc};
use crate::uma_image_chunks::partition_prepared_image_chunks;
use crate::uma_image_layout::prepare_image_layouts;
use crate::uma_image_sync::{ImageSourceInput, UmaImageCandidate};

#[test]
fn explicit_null_descriptor_emits_empty_update_once_and_does_not_repeat() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    ok_live(&module, dev, 18, &[0, 0, heap_cpu + 3 * 32]);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let snap = mock.snapshot();
    assert_eq!(snap.resource_heap_updates.len(), 1);
    assert_eq!(
        snap.resource_heap_updates[0].1,
        vec![ResourceHeapUpdate {
            index: 3,
            slot: ResourceHeapSlot::Empty,
        }]
    );

    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().resource_heap_updates.len(), 1);

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn destroying_resource_invalidates_raw_heap_shadow_for_same_va_recreation() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, _, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let backing = new_guest_buf(256);
    let buf1 = create_placed_tex(&module, dev, backing.addr(), &buf_resource_desc(256, 0));
    let vsharp = encode_gfx10_vsharp(backing.addr(), 16, 16);
    assert!(heap_mem.write_at(32, &vsharp));

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let first_buf = match mock.snapshot().resource_heap_updates[0].1[0].slot {
        ResourceHeapSlot::Buffer { buffer, .. } => buffer,
        other => panic!("expected buffer slot, got {other:?}"),
    };

    module.release_com(buf1.iface_id, buf1.handle);
    let buf2 = create_placed_tex(&module, dev, backing.addr(), &buf_resource_desc(256, 0));

    let updates_before = mock.snapshot().resource_heap_updates.len();
    submit_list_live(&module, queue, cmd);

    let snap2 = mock.snapshot();
    assert_eq!(snap2.resource_heap_updates.len(), updates_before + 1);
    let Some(last_updates) = snap2.resource_heap_updates.last() else {
        panic!("expected re-synced resource heap update");
    };
    assert_eq!(last_updates.1.len(), 1);
    assert_eq!(last_updates.1[0].index, 1);
    let ResourceHeapSlot::Buffer {
        buffer: second_buf, ..
    } = last_updates.1[0].slot
    else {
        panic!("expected recreated buffer slot");
    };
    assert_ne!(second_buf, first_buf);

    for obj in [cmd, alloc, queue, pso, res_heap, buf2, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn oversized_resource_heap_returns_invalid_size_error_instead_of_truncating() {
    let (module, mock, dev) = setup_module();
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 2_000_000,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let res_heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    let outcome = module.invoke_com_with_context(
        queue.iface_id,
        queue.handle,
        10,
        &[1, ptr_u64(lists.as_ptr())],
        ComInvokeContext::default(),
    );
    let ComInvokeOutcome::Completed(res) = outcome else {
        panic!("ExecuteCommandLists must complete synchronously");
    };
    assert_ne!(res.return_value, HRESULT_S_OK);
    assert_eq!(mock.snapshot().created_resource_heaps, Vec::new());

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn failed_resource_heap_clear_preserves_synced_slot_and_retries_on_next_submit() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let buf = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &buf_resource_desc(256, 0),
    );
    write_buf_srv_live(&module, dev, buf, 0, 16, 16, heap_cpu);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().resource_heap_updates.len(), 1);

    mock.set_fail_next_resource_heap_update(1);
    module.release_com(buf.iface_id, buf.handle);
    assert_eq!(mock.snapshot().resource_heap_updates.len(), 1);

    assert!(heap_mem.write_at(0, &[0u8; 32]));
    submit_list_live(&module, queue, cmd);

    let snap = mock.snapshot();
    assert_eq!(snap.resource_heap_updates.len(), 2);
    assert_eq!(
        snap.resource_heap_updates[1].1,
        vec![ResourceHeapUpdate {
            index: 0,
            slot: ResourceHeapSlot::Empty,
        }]
    );

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn bindless_heap_uma_image_skips_reupload_until_marked_cpu_dirty() {
    let (module, mock, dev) = setup_module();
    module.attach_surface_layout_calculator(Arc::new(RowReverseDetileCalculator::new()));
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let tex_mem = new_guest_buf(4096);
    assert!(tex_mem.write_at(0, &[0x11u8; 1024]));
    let tex = create_placed_tex(
        &module,
        dev,
        tex_mem.addr(),
        &placed_tex_desc(4, 4, 28, 1, 0),
    );
    write_tex_srv_live(&module, dev, tex, heap_cpu);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let first_copies = mock
        .snapshot()
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
        .count();
    assert_eq!(first_copies, 1);

    mock.clear_submitted_ops();
    assert!(tex_mem.write_at(0, &[0x22u8; 1024]));
    submit_list_live(&module, queue, cmd);
    let second_copies = mock
        .snapshot()
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
        .count();
    assert_eq!(second_copies, 0);

    let mut mapped = 0u64;
    ok_slot(&module, tex, 8, &[0, 0, ptr_u64(&raw mut mapped)]);
    let dirty = D3D12Range { begin: 0, end: 64 };
    ok_slot(&module, tex, 9, &[0, ptr_u64(&raw const dirty)]);
    mock.clear_submitted_ops();
    submit_list_live(&module, queue, cmd);
    let third_copies = mock
        .snapshot()
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
        .count();
    assert_eq!(third_copies, 1);

    for obj in [cmd, alloc, queue, pso, res_heap, tex, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn uma_image_chunk_partitioning_splits_candidates_within_budget() {
    let make_cand = |id: u64, bytes: usize| {
        let Some(nz) = NonZeroU64::new(id) else {
            panic!("non-zero handle required");
        };
        UmaImageCandidate {
            resource_handle: id,
            gpu_image: ImageHandle::new(nz),
            desc: placed_tex_desc(4, 4, 28, 1, 0),
            is_depth_stencil: false,
            gpu_va: 0x1000_0000 + id * 0x1000,
            byte_size: u64::try_from(bytes).unwrap_or(0),
            cpu_image_dirty: false,
            from_resource_heap_only: true,
            budget_admitted: None,
            dirty_generation: 0,
            last_digest: None,
            last_subresource_digests: None,
            source: ImageSourceInput::PreRead(vec![0u8; bytes]),
        }
    };
    let candidates = vec![
        make_cand(1, 3000),
        make_cand(2, 3000),
        make_cand(3, 5000),
        make_cand(4, 2000),
    ];
    let Ok(layouts) = prepare_image_layouts(&candidates, None) else {
        panic!("prepare_image_layouts must succeed");
    };
    let chunks = partition_prepared_image_chunks(candidates, layouts, 6000);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].candidates.len(), 2);
    assert_eq!(chunks[1].candidates.len(), 1);
    assert_eq!(chunks[2].candidates.len(), 1);
}
