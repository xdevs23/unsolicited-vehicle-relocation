// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{ExportImageOp, PixelFormat, RecordedGpuOp};
use uvr_runtime_core::ComDispatcher;

use super::super::{
    DSV, R8_UINT, R32_UINT, UAV, X16_TYPELESS_G8_UINT, color_clears, create_typed_srv, table_scene,
};
use super::{export_pairs, stencil_write_desc};
use crate::abi::{D3D12_CLEAR_FLAG_STENCIL, D3D12CommandQueueDesc};
use crate::pso_resolve::resolve_submitted_pipelines;
use crate::queue_submit_stages::{SubmitRequest, prepare_execution_submission};
use crate::submit_profile::SubmitProfile;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_depth_alias_fixture::D16_UNORM_S8;

fn submit_unrelated_dispatch_on_second_queue(
    s: &crate::tests_depth_alias_fixture::AliasScene,
    other: uvr_runtime_core::CreatedComObject,
) -> Vec<RecordedGpuOp> {
    let mut out = 0u64;
    let q2_desc = D3D12CommandQueueDesc::default();
    let queue2 = create_com_obj(
        &s.module,
        s.dev,
        8,
        &[ptr_u64(&raw const q2_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc2 = create_com_obj(&s.module, s.dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc2_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc2.handle);
    let cmd2 = create_com_obj(
        &s.module,
        s.dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc2_p),
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let other_proxy = make_proxy(ComInterfaceId::D3D12Resource, other.handle);
    ok_slot(
        &s.module,
        s.dev,
        18,
        &[ptr_u64(&raw const other_proxy), 0, s.srv_cpu],
    );
    let pso = crate::tests_resource_heap_sync::create_comp_pso(&s.module, s.dev, b"q2_unrelated");
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    ok_slot(&s.module, cmd2, 25, &[ptr_u64(&raw const pso_p)]);
    ok_slot(&s.module, cmd2, 14, &[1, 1, 1]);
    ok_slot(&s.module, cmd2, 9, &[]);
    let cmd2_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd2.handle);
    let lists = [ptr_u64(&raw const cmd2_p)];
    ok_slot(&s.module, queue2, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ops = s.mock.take_submitted_ops();
    for obj in [pso, cmd2, alloc2, queue2] {
        s.module.release_com(obj.iface_id, obj.handle);
    }
    ops
}

#[test]
fn unrelated_queue_submit_while_companion_clear_is_in_flight_emits_no_clear() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    let other = s.placed(R32_UINT, UAV);
    s.create_uav(depth, R8_UINT);
    s.record_storage_dispatch();
    s.close_and_reset_cmd();

    let collected = s
        .module
        .inner
        .tables
        .collect_execute_command_lists(s.queue_handle(), vec![s.cmd_handle()])
        .unwrap_or_else(|err| panic!("collect q1 failed: {err:?}"));
    let pending_async = match collected.pipeline_resolution {
        Some((resolver, jobs)) => resolve_submitted_pipelines(
            &s.module.inner,
            collected.dev_handle,
            resolver.as_ref(),
            &jobs,
        ),
        None => crate::pso_resolve::PendingAsyncPipelines::new(),
    };
    let profile = SubmitProfile::default();
    let prepared_q1 = prepare_execution_submission(
        &s.module.inner,
        SubmitRequest {
            queue_handle: s.queue_handle(),
            dev_handle: collected.dev_handle,
            role: collected.role,
            recorded_ops: Arc::from(collected.recorded_ops),
            live_guest_mem: false,
            pending_async,
        },
        &profile,
    )
    .unwrap_or_else(|err| panic!("prepare q1 failed: {err:?}"));
    let q1_ops = prepared_q1
        .submission
        .as_ref()
        .map(|sub| sub.gpu_ops.as_slice())
        .unwrap_or_default();
    let stencil = s.image_with_format(PixelFormat::R8Uint);
    assert_eq!(
        color_clears(q1_ops).len(),
        1,
        "queue 1 must emit the single initial companion clear"
    );
    assert_eq!(color_clears(q1_ops)[0].0, stencil);

    let q2_ops = submit_unrelated_dispatch_on_second_queue(&s, other);
    assert_eq!(
        color_clears(&q2_ops),
        [],
        "unrelated queue 2 must emit no companion clear while queue 1 is in flight"
    );

    s.module
        .inner
        .tables
        .undo_alias_plan(collected.dev_handle, prepared_q1.alias_undo);
    s.reset_cmd();
    s.record_storage_dispatch();
    let retry_ops = s.submit();
    assert_eq!(
        color_clears(&retry_ops).len(),
        1,
        "rolling back in-flight queue 1 must restore the companion clear"
    );
    s.release(&[other, depth]);
}

#[test]
fn upgrading_stencil_cleared_d16s8_preserves_initial_export_and_both_way_sync() {
    let mut s = table_scene();
    let stencil_write_pso = s.add_graphics_pso(b"upgrade_stencil_write_vs", stencil_write_desc());
    let res_a = s.placed(D16_UNORM_S8, DSV);
    s.create_dsv(res_a);
    s.record_depth_stencil_clear(D3D12_CLEAR_FLAG_STENCIL, 0x55);
    assert_ne!(s.submit(), []);

    let res_b = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(res_b, R8_UINT);
    s.record_storage_dispatch();
    let ops_uav = s.submit();
    let stencil_img = s.image_with_format(PixelFormat::R8Uint);
    assert_eq!(
        color_clears(&ops_uav),
        [],
        "upgraded D16S8 with cleared stencil 0x55 must not wipe companion with 0"
    );
    let exports_uav = export_pairs(&ops_uav);
    assert_eq!(exports_uav.len(), 1);
    let upgraded_dsv = exports_uav[0].0;
    assert_eq!(exports_uav[0].1, stencil_img);

    s.create_dsv(res_a);
    s.record_draw_with_pso(stencil_write_pso, false);
    let ops_a = s.submit();
    assert_eq!(export_pairs(&ops_a), [(stencil_img, upgraded_dsv)]);

    s.record_storage_dispatch();
    let ops_uav2 = s.submit();
    assert_eq!(export_pairs(&ops_uav2), [(upgraded_dsv, stencil_img)]);

    s.create_dsv(res_b);
    s.record_draw_with_pso(stencil_write_pso, false);
    let ops_b = s.submit();
    assert_eq!(export_pairs(&ops_b), [(stencil_img, upgraded_dsv)]);
    s.release(&[res_b, res_a]);
}

#[test]
fn upgrading_unwritten_d16s8_with_uav_written_companion_preserves_pairing() {
    let mut s = table_scene();
    let stencil_write_pso =
        s.add_graphics_pso(b"unwritten_upgrade_stencil_vs", stencil_write_desc());
    let res_a = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(res_a, R8_UINT);
    create_typed_srv(&s, res_a, X16_TYPELESS_G8_UINT, s.srv_cpu);
    s.record_storage_dispatch();
    assert_ne!(s.submit(), []);
    let stencil_img = s.image_with_format(PixelFormat::R8Uint);

    let res_b = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_dsv(res_b);
    s.record_draw_with_pso(stencil_write_pso, false);
    s.record_sampling_dispatch();
    let ops_b = s.submit();
    let pairs_b = export_pairs(&ops_b);
    assert_eq!(pairs_b.len(), 2);
    let upgraded_dsv = pairs_b[0].1;
    assert_eq!(
        pairs_b,
        [(stencil_img, upgraded_dsv), (upgraded_dsv, stencil_img)]
    );

    s.record_storage_dispatch();
    assert_ne!(s.submit(), []);
    s.create_dsv(res_a);
    s.record_draw_with_pso(stencil_write_pso, false);
    let ops_a = s.submit();
    assert_eq!(export_pairs(&ops_a), [(stencil_img, upgraded_dsv)]);
    s.release(&[res_b, res_a]);
}

#[test]
fn second_resource_sharing_existing_stencil_companion_does_not_wipe_uav_writes() {
    let s = table_scene();
    let res_a = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(res_a, R8_UINT);
    s.record_storage_dispatch();
    let ops1 = s.submit();
    let stencil_img = s.image_with_format(PixelFormat::R8Uint);
    assert_eq!(color_clears(&ops1).len(), 1);
    assert_eq!(color_clears(&ops1)[0].0, stencil_img);

    let res_b = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(res_b, R8_UINT);
    s.record_storage_dispatch();
    let ops2 = s.submit();
    assert_eq!(
        color_clears(&ops2),
        [],
        "second resource sharing existing companion image must not re-clear it"
    );
    assert_eq!(
        ops2.iter()
            .filter(|op| matches!(op, RecordedGpuOp::ExportImage(ExportImageOp { .. })))
            .count(),
        0
    );
    s.release(&[res_b, res_a]);
}
