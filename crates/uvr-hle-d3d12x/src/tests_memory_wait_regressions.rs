// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;

use uvr_actor::reply_channel;
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{ContentDigest, RecordedGpuOp};
use uvr_runtime_core::{ComDispatcher, DxMetricKind};

use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12DescriptorHeapDesc, D3D12QueryHeapDesc,
};
use crate::error::HRESULT_S_OK;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tables_msg::FenceWaitStep;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_async_graphics_defer::fixture::ScriptedGraphicsMode;
use crate::tests_memory_wait_fixture::{
    GREATER_EQUAL,
    ListOp::{Dispatch, Wait32, Wait64, Write32, Write64},
    MemoryWaitRig, execute_recorded_list, guest_buf_filled, placed_buffer,
};
use crate::uma_read::read_live_uma_bytes;

#[test]
fn retire_after_apply_never_releases_self_reset_wait_across_200_rounds() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let marker = AtomicU32::new(5);
    let extras = [const { AtomicU32::new(0) }; 16];
    let addr = ptr_u64(&raw const marker);
    let queue = rig.queue(0);
    let helper = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let (f_reset, f_sync, f_done) = (rig.fence(), rig.fence(), rig.fence());

    for round in 1u64..=200 {
        marker.store(5, Ordering::Release);
        let mut reset_ops = Vec::with_capacity(18);
        reset_ops.push(Dispatch(1));
        for extra in &extras {
            reset_ops.push(Write32(ptr_u64(&raw const *extra), round));
        }
        reset_ops.push(Write32(addr, 0));

        rig.execute(queue, true, &reset_ops);
        rig.signal(queue, f_reset, round);
        rig.execute(queue, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(2)]);

        rig.mock.set_completed_point(round * 3 - 2);
        ok_slot(&rig.module, f_reset, 9, &[round, 0]);
        rig.signal(helper, f_sync, round);
        ok_slot(&rig.module, f_sync, 9, &[round, 0]);

        assert_eq!(marker.load(Ordering::Acquire), 0);
        let released = rig
            .submitted_dispatches()
            .into_iter()
            .filter(|&group| group == 2)
            .count();
        assert_eq!(released, usize::try_from(round - 1).unwrap_or(0));

        rig.execute(helper, true, &[Write32(addr, 1)]);
        rig.signal(queue, f_done, round);
        rig.mock.set_completed_point(round * 3);
        ok_slot(&rig.module, f_done, 9, &[round, 0]);
    }
    assert_eq!(
        rig.submitted_dispatches()
            .into_iter()
            .filter(|&group| group == 2)
            .count(),
        200
    );
    rig.module.shutdown();
}

#[test]
fn copy_memory_overwrite_blocks_same_queue_wait_on_stale_guest_ram() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let dst_mem = guest_buf_filled(4096, 0x11);
    let zero_src = guest_buf_filled(4096, 0x00);
    let _dst_res = placed_buffer(&rig, dst_mem.addr(), 4096);
    let queue = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let f_copy = rig.fence();

    let copy_list = rig.open_list();
    ok_slot(
        &rig.module,
        copy_list,
        62,
        &[dst_mem.addr(), zero_src.addr(), 64, 0],
    );
    execute_recorded_list(&rig, queue, copy_list, true);
    rig.signal(queue, f_copy, 1);

    rig.execute(
        queue,
        true,
        &[Wait32(dst_mem.addr(), GREATER_EQUAL, 1), Dispatch(1)],
    );
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    rig.mock.set_completed_point(1);
    ok_slot(&rig.module, f_copy, 9, &[1, 0]);
    assert_eq!(dst_mem.read_at(0, 4), Some(vec![0, 0, 0, 0]));
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    rig.execute(writer, true, &[Write32(dst_mem.addr(), 1)]);
    rig.wait_submits(3);
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    rig.mock.set_completed_point(3);
    rig.module.shutdown();
}

#[test]
fn resolve_query_data_overwrite_blocks_same_queue_wait_on_stale_guest_ram() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let uma_mem = guest_buf_filled(4096, 0xFF);
    let uma_dst = placed_buffer(&rig, uma_mem.addr(), 4096);
    let mut heap_out = 0u64;
    let heap_desc = D3D12QueryHeapDesc {
        heap_type: 0,
        count: 4,
        node_mask: 1,
    };
    let heap = create_com_obj(
        &rig.module,
        rig.dev,
        39,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut heap_out)],
    );
    let queue = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let f_query = rig.fence();

    let query_list = rig.open_list();
    let heap_p = make_proxy(ComInterfaceId::D3D12QueryHeap, heap.handle);
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, uma_dst.handle);
    ok_slot(
        &rig.module,
        query_list,
        30,
        &[
            ptr_u64(&raw const heap_p),
            0,
            0,
            1,
            ptr_u64(&raw const dst_p),
            0,
        ],
    );
    execute_recorded_list(&rig, queue, query_list, true);
    rig.signal(queue, f_query, 1);

    rig.execute(
        queue,
        true,
        &[Wait64(uma_mem.addr(), GREATER_EQUAL, 2), Dispatch(1)],
    );
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    rig.mock.set_completed_point(1);
    ok_slot(&rig.module, f_query, 9, &[1, 0]);
    assert_eq!(uma_mem.read_at(0, 8), Some(1u64.to_le_bytes().to_vec()));
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    rig.execute(writer, true, &[Write64(uma_mem.addr(), 2)]);
    rig.wait_submits(3);
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    rig.mock.set_completed_point(3);
    rig.module.shutdown();
}

#[test]
fn plain_guest_cpu_store_wakes_blocked_set_event_on_completion_without_com_calls() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let queue = rig.queue(0);
    let fence = rig.fence();

    rig.execute(queue, true, &[Wait32(addr, GREATER_EQUAL, 1)]);
    rig.signal(queue, fence, 1);
    assert_eq!(rig.fence_value(fence), 0);

    let (started_tx, started_rx) = reply_channel();
    thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            started_tx.send(());
            ok_slot(&rig.module, fence, 9, &[1, 0]);
        });
        assert_eq!(started_rx.recv(), Ok(()));
        marker.store(1, Ordering::Release);
        assert!(waiter.join().is_ok());
    });
    assert_eq!(rig.fence_value(fence), 1);
    rig.module.shutdown();
}

#[test]
fn plain_guest_cpu_store_advances_completed_value_ptr_without_com_calls() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let queue = rig.queue(0);
    let fence = rig.fence();

    rig.execute(queue, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.signal(queue, fence, 1);
    let completed_ptr = rig
        .module
        .invoke_com(fence.iface_id, fence.handle, 12, &[])
        .return_value;
    assert_ne!(completed_ptr, 0);
    assert_eq!(
        read_live_uma_bytes(completed_ptr, 8, None).ok().flatten(),
        Some(0u64.to_le_bytes().to_vec())
    );
    let notify = match rig
        .module
        .inner
        .tables
        .poll_or_register_fence_wait(fence.handle, 1)
    {
        Ok(FenceWaitStep::WaitForNotification { notify }) => notify,
        Ok(_) => panic!("expected WaitForNotification before CPU store"),
        Err(err) => panic!("poll_or_register_fence_wait failed: {err}"),
    };

    marker.store(1, Ordering::Release);
    assert_eq!(notify.recv(), Ok(()));
    assert_eq!(
        read_live_uma_bytes(completed_ptr, 8, None).ok().flatten(),
        Some(1u64.to_le_bytes().to_vec())
    );
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    rig.module.shutdown();
}

#[test]
fn failed_first_segment_aborts_remaining_segments_and_writes_no_markers() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let m1 = AtomicU32::new(0);
    let m2 = AtomicU32::new(0);
    let a1 = ptr_u64(&raw const m1);
    let a2 = ptr_u64(&raw const m2);
    let writer = rig.queue(0);
    let waiter = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);

    rig.execute(waiter, true, &[Wait32(a1, GREATER_EQUAL, 1), Dispatch(9)]);
    rig.mock.set_fail_next_submit(true);
    let hr = rig.execute_result(
        writer,
        true,
        &[
            Dispatch(1),
            Write32(a1, 1),
            Wait32(a1, GREATER_EQUAL, 1),
            Dispatch(2),
            Write32(a2, 1),
        ],
    );
    assert_ne!(hr, HRESULT_S_OK);
    rig.drain_fence(writer);
    assert_eq!(m1.load(Ordering::Acquire), 0);
    assert_eq!(m2.load(Ordering::Acquire), 0);
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());
    rig.module.shutdown();
}

#[test]
fn later_segment_reresolves_async_graphics_pso_that_finished_while_blocked() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let rt = committed_resource(
        &rig.module,
        rig.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(16, 16, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: 0,
        node_mask: 1,
    };
    let mut out = 0u64;
    let rtv_heap = create_com_obj(
        &rig.module,
        rig.dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
    );
    let rtv_h = rig
        .module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(
        &rig.module,
        rig.dev,
        20,
        &[ptr_u64(&raw const rt_p), 0, rtv_h],
    );

    let vs = make_dummy_dxbc(&[(b"SHEX", b"segment_reresolve_vs")]);
    let digest = ContentDigest::from_bytes(*blake3::hash(&vs).as_bytes());
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        num_render_targets: 1,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx_pso = create_com_obj(
        &rig.module,
        rig.dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    rig.resolver
        .set_mode(digest, ScriptedGraphicsMode::PendingAsync);

    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let gfx = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let list = rig.open_list();
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    ok_slot(&rig.module, list, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&rig.module, list, 20, &[4]);
    ok_slot(&rig.module, list, 25, &[ptr_u64(&raw const pso_p)]);
    ok_slot(&rig.module, list, 12, &[3, 1, 0, 0]);
    ok_slot(&rig.module, list, 73, &[addr, GREATER_EQUAL, 1]);
    ok_slot(&rig.module, list, 12, &[3, 1, 0, 0]);
    execute_recorded_list(&rig, gfx, list, true);

    assert_eq!(rig.sink.total(DxMetricKind::DeferredDraw), 1);
    assert_eq!(
        rig.mock
            .snapshot()
            .submitted_ops
            .iter()
            .filter(|op| matches!(op, RecordedGpuOp::Draw(_)))
            .count(),
        0
    );

    rig.resolver
        .set_mode(digest, ScriptedGraphicsMode::ReadyFirstAsyncClaim(101));
    rig.execute(writer, true, &[Write32(addr, 1)]);
    rig.drain_fence(gfx);

    assert_eq!(
        rig.mock
            .snapshot()
            .submitted_ops
            .iter()
            .filter(|op| matches!(op, RecordedGpuOp::Draw(_)))
            .count(),
        1
    );
    assert_eq!(rig.sink.total(DxMetricKind::DeferredDraw), 1);
    rig.module.shutdown();
}

#[test]
fn unreadable_wait_address_stays_blocked_without_spinning_and_releases_cleanly() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let waiter = rig.queue(0);
    let other = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);

    rig.execute(
        waiter,
        true,
        &[Wait32(0x1000, GREATER_EQUAL, 1), Dispatch(1)],
    );
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 1);
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    rig.execute(other, true, &[Dispatch(2)]);
    rig.drain_fence(other);
    assert_eq!(rig.submitted_dispatches(), vec![2]);

    rig.module.release_com(waiter.iface_id, waiter.handle);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);
    rig.module.shutdown();
}
