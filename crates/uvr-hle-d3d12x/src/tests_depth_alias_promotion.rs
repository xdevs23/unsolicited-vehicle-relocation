// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{QueueRole, SubmissionTicket};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12CommandQueueDesc, D3D12ResourceDesc,
    DxgiSampleDesc,
};
use crate::tests::mock_gfx::{MockGpuState, TicketWaitMode};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_depth_alias_fixture::{AliasScene, D16_UNORM_S8, NO_EXPORTS, R16_UNORM, exports};

const UAV: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const DSV: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

fn buffer_desc(width: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: 1,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        layout: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    }
}

fn create_copy_pipeline(
    s: &AliasScene,
) -> (
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
) {
    let mut out = 0u64;
    let copy_q_desc = D3D12CommandQueueDesc {
        queue_type: D3D12_COMMAND_LIST_TYPE_COPY,
        ..D3D12CommandQueueDesc::default()
    };
    let copy_queue = create_com_obj(
        &s.module,
        s.dev,
        8,
        &[ptr_u64(&raw const copy_q_desc), 0, ptr_u64(&raw mut out)],
    );
    let copy_alloc = create_com_obj(
        &s.module,
        s.dev,
        9,
        &[
            u64::from(D3D12_COMMAND_LIST_TYPE_COPY),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, copy_alloc.handle);
    let copy_cmd = create_com_obj(
        &s.module,
        s.dev,
        12,
        &[
            0,
            u64::from(D3D12_COMMAND_LIST_TYPE_COPY),
            ptr_u64(&raw const alloc_p),
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let fence = create_com_obj(&s.module, s.dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    (copy_queue, copy_alloc, copy_cmd, fence)
}

fn submit_copy_resource(
    s: &AliasScene,
    copy_queue: CreatedComObject,
    copy_alloc: CreatedComObject,
    copy_cmd: CreatedComObject,
    dst: CreatedComObject,
    src: CreatedComObject,
) {
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    ok_slot(
        &s.module,
        copy_cmd,
        17,
        &[ptr_u64(&raw const dst_p), ptr_u64(&raw const src_p)],
    );
    ok_slot(&s.module, copy_cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, copy_cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&s.module, copy_queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ap = make_proxy(ComInterfaceId::D3D12CommandAllocator, copy_alloc.handle);
    ok_slot(&s.module, copy_cmd, 10, &[ptr_u64(&raw const ap), 0]);
}

#[test]
fn copy_queue_promotion_and_return_chain_waits_and_preserve_fence_ordering() {
    let s = AliasScene::with_mock_state(
        Arc::new(StaticPipelineResolverFactory),
        b"classify_cs",
        MockGpuState {
            ticket_wait_mode: TicketWaitMode::Deferred,
            ..MockGpuState::new()
        },
    );
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    let depth_dst = committed_resource(
        &s.module,
        s.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 32, D16_UNORM_S8, DSV),
    );
    let buf_a = committed_resource(&s.module, s.dev, D3D12_HEAP_TYPE_DEFAULT, &buffer_desc(256));
    let buf_b = committed_resource(&s.module, s.dev, D3D12_HEAP_TYPE_DEFAULT, &buffer_desc(256));
    s.create_uav(classes, R16_UNORM);
    s.create_dsv(depth);

    let (copy_queue, copy_alloc, copy_cmd, fence) = create_copy_pipeline(&s);
    s.mock
        .set_role_completed_point(QueueRole::Graphics, u64::MAX);
    s.mock.set_role_completed_point(QueueRole::Transfer, 0);

    s.record_storage_dispatch();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    submit_copy_resource(&s, copy_queue, copy_alloc, copy_cmd, buf_b, buf_a);
    assert_eq!(exports(&s.mock.take_submitted_ops()), NO_EXPORTS);
    let transfer_point = s.mock.snapshot().next_point;
    submit_copy_resource(&s, copy_queue, copy_alloc, copy_cmd, depth_dst, depth);
    assert_eq!(exports(&s.mock.take_submitted_ops()).len(), 1);
    let waits = s.mock.snapshot().submitted_waits;
    let last_waits: &[SubmissionTicket] = waits.last().map_or(&[], Vec::as_slice);
    assert!(
        last_waits
            .iter()
            .any(|t| t.role == QueueRole::Transfer && t.point.get() == transfer_point),
        "promoted Graphics submit must wait on prior Transfer ticket {transfer_point}: {last_waits:?}"
    );

    let fence_p = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
    ok_slot(&s.module, copy_queue, 14, &[ptr_u64(&raw const fence_p), 1]);
    assert_eq!(
        s.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value,
        0
    );
    s.mock
        .set_role_completed_point(QueueRole::Transfer, transfer_point);
    assert_eq!(
        s.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value,
        1
    );

    s.record_storage_dispatch();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);
    let prev_gfx = s.mock.snapshot().next_point;
    s.mock
        .set_role_completed_point(QueueRole::Graphics, prev_gfx);
    s.mock
        .set_role_completed_point(QueueRole::Transfer, u64::MAX);

    submit_copy_resource(&s, copy_queue, copy_alloc, copy_cmd, depth_dst, depth);
    assert_eq!(exports(&s.mock.take_submitted_ops()).len(), 1);
    let promoted_point = s.mock.snapshot().next_point;
    submit_copy_resource(&s, copy_queue, copy_alloc, copy_cmd, buf_b, buf_a);
    assert_eq!(exports(&s.mock.take_submitted_ops()), NO_EXPORTS);
    let waits = s.mock.snapshot().submitted_waits;
    let last_waits: &[SubmissionTicket] = waits.last().map_or(&[], Vec::as_slice);
    assert!(
        last_waits
            .iter()
            .any(|t| t.role == QueueRole::Graphics && t.point.get() == promoted_point),
        "Transfer submit after promoted Graphics must wait on Graphics ticket {promoted_point}: {last_waits:?}"
    );

    ok_slot(&s.module, copy_queue, 14, &[ptr_u64(&raw const fence_p), 2]);
    assert_eq!(
        s.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value,
        1
    );
    s.mock
        .set_role_completed_point(QueueRole::Graphics, promoted_point);
    assert_eq!(
        s.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value,
        2
    );

    s.mock.set_completed_point(u64::MAX);
    s.mock
        .set_role_completed_point(QueueRole::Graphics, u64::MAX);
    s.mock
        .set_role_completed_point(QueueRole::Transfer, u64::MAX);
    s.release(&[
        fence, copy_cmd, copy_alloc, copy_queue, buf_b, buf_a, depth_dst, classes, depth,
    ]);
}
