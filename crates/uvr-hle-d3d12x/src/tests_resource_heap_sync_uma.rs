// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{RecordedGpuOp, ResourceHeapSlot, ResourceHeapUpdate};
use uvr_runtime_core::{ComDispatcher, SurfaceLayoutCalculatorConsumer};

use super::fixture::{
    HEAP_MARKER, bind_heap_on_cmd, buf_resource_desc, create_comp_pso, create_live_resource_heap,
    new_guest_buf, submit_list_live, write_buf_srv_live, write_tex_srv_live, write_tex_uav_live,
};
use super::{create_queue_alloc_cmd, setup_module};
use crate::abi::{D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12Range};
use crate::tests::mock_gfx::MockResourceLifecycleEvent;
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests_uma_image_sync::RowReverseDetileCalculator;
use crate::tests_uma_image_sync_state::{create_placed_tex, placed_tex_desc};

#[test]
fn materializes_flushes_buffers_uploads_uma_images_and_tracks_uav_writes_via_resource_heap() {
    let (module, mock, dev) = setup_module();
    module.attach_surface_layout_calculator(Arc::new(RowReverseDetileCalculator::new()));
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let buf_mem = new_guest_buf(256);
    let payload = [0xABu8; 64];
    assert!(buf_mem.write_at(0, &payload));
    let uma_buf = create_placed_tex(&module, dev, buf_mem.addr(), &buf_resource_desc(256, 0));

    let srv_mem = new_guest_buf(4096);
    assert!(srv_mem.write_at(0, &[0x3Cu8; 1024]));
    let srv_tex = create_placed_tex(
        &module,
        dev,
        srv_mem.addr(),
        &placed_tex_desc(4, 4, 28, 1, 0),
    );

    let uav_mem = new_guest_buf(4096);
    assert!(uav_mem.write_at(0, &[0x77u8; 1024]));
    let uav_tex = create_placed_tex(
        &module,
        dev,
        uav_mem.addr(),
        &placed_tex_desc(4, 4, 28, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    let mut mapped = 0u64;
    ok_slot(&module, uav_tex, 8, &[0, 0, ptr_u64(&raw mut mapped)]);
    let dirty_range = D3D12Range { begin: 0, end: 64 };
    ok_slot(&module, uav_tex, 9, &[0, ptr_u64(&raw const dirty_range)]);

    write_buf_srv_live(&module, dev, uma_buf, 0, 16, 4, heap_cpu);
    write_tex_srv_live(&module, dev, srv_tex, heap_cpu + 32);
    write_tex_uav_live(&module, dev, uav_tex, heap_cpu + 2 * 32);

    let pre = mock.snapshot();
    assert_eq!(pre.created_buffers, 0);
    assert_eq!(pre.created_images, 0);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let snap = mock.snapshot();
    assert_eq!(snap.created_images, 2);
    assert!(snap.created_buffers >= 1);
    assert!(
        snap.uploads
            .iter()
            .any(|(_, _, data)| data.starts_with(&payload))
    );
    let copy_to_img_count = snap
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
        .count();
    assert_eq!(copy_to_img_count, 1);

    mock.clear_submitted_ops();
    write_tex_srv_live(&module, dev, uav_tex, heap_cpu + 3 * 32);
    submit_list_live(&module, queue, cmd);
    let second_copies = mock
        .snapshot()
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
        .count();
    assert_eq!(second_copies, 0);

    for obj in [
        cmd, alloc, queue, pso, res_heap, uma_buf, srv_tex, uav_tex, dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn clears_resource_heap_slots_before_destroying_buffer_or_image_and_destroys_heap_on_release() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let buf = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &buf_resource_desc(256, 0),
    );
    let tex = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(8, 8, 28, 0),
    );
    write_buf_srv_live(&module, dev, buf, 0, 16, 16, heap_cpu);
    write_tex_srv_live(&module, dev, tex, heap_cpu + 2 * 32);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let snap = mock.snapshot();
    let heap_set = snap.created_resource_heaps[0].0;
    let initial_updates = &snap.resource_heap_updates[0].1;
    let ResourceHeapSlot::Buffer {
        buffer: gpu_buf, ..
    } = initial_updates[0].slot
    else {
        panic!("expected buffer slot at index 0");
    };
    let ResourceHeapSlot::SampledImage { image: gpu_img, .. } = initial_updates[1].slot else {
        panic!("expected sampled image slot at index 2");
    };

    module.release_com(buf.iface_id, buf.handle);
    module.release_com(tex.iface_id, tex.handle);

    let log = mock.snapshot().lifecycle_log;
    let clear_buf_pos = log.iter().position(|ev| {
        *ev == MockResourceLifecycleEvent::UpdateResourceHeap(
            heap_set,
            vec![ResourceHeapUpdate {
                index: 0,
                slot: ResourceHeapSlot::Empty,
            }],
        )
    });
    let destroy_buf_pos = log
        .iter()
        .position(|ev| *ev == MockResourceLifecycleEvent::DestroyBuffer(gpu_buf));
    assert!(
        clear_buf_pos.is_some() && destroy_buf_pos.is_some() && clear_buf_pos < destroy_buf_pos
    );

    let clear_img_pos = log.iter().position(|ev| {
        *ev == MockResourceLifecycleEvent::UpdateResourceHeap(
            heap_set,
            vec![ResourceHeapUpdate {
                index: 2,
                slot: ResourceHeapSlot::Empty,
            }],
        )
    });
    let destroy_img_pos = log
        .iter()
        .position(|ev| *ev == MockResourceLifecycleEvent::DestroyImage(gpu_img));
    assert!(
        clear_img_pos.is_some() && destroy_img_pos.is_some() && clear_img_pos < destroy_img_pos
    );

    let updates_before = mock.snapshot().resource_heap_updates.len();
    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().resource_heap_updates.len(), updates_before);

    module.release_com(res_heap.iface_id, res_heap.handle);
    assert_eq!(mock.snapshot().destroyed_resource_heaps, vec![heap_set]);

    for obj in [cmd, alloc, queue, pso, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
