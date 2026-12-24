// SPDX-License-Identifier: MIT

#[path = "tests_stencil_sync_extra.rs"]
mod extra_tests;

use uvr_gfx_core::{ExportImageOp, ImageHandle, PixelFormat, RecordedGpuOp};

use super::{
    DSV, R8_UINT, UAV, X16_TYPELESS_G8_UINT, bindless_scene, color_clears, create_typed_srv,
    table_scene,
};
use crate::abi::{D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL};
use crate::error::HRESULT_S_OK;
use crate::pso_abi::D3D12DepthStencilDescRaw;
use crate::tests_depth_alias_fixture::D16_UNORM_S8;
use crate::tests_resource_heap_sync::HEAP_SAMPLED_MARKER;

pub(super) fn stencil_write_desc() -> D3D12DepthStencilDescRaw {
    D3D12DepthStencilDescRaw {
        depth_enable: 1,
        depth_write_mask: 0,
        depth_func: 3,
        stencil_enable: 1,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        ..D3D12DepthStencilDescRaw::default()
    }
}

fn stencil_read_only_desc() -> D3D12DepthStencilDescRaw {
    D3D12DepthStencilDescRaw {
        depth_enable: 1,
        depth_write_mask: 0,
        depth_func: 3,
        stencil_enable: 1,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0,
        ..D3D12DepthStencilDescRaw::default()
    }
}

pub(super) fn export_pairs(ops: &[RecordedGpuOp]) -> Vec<(ImageHandle, ImageHandle)> {
    ops.iter()
        .filter_map(|op| match *op {
            RecordedGpuOp::ExportImage(ExportImageOp { src, dst, .. }) => Some((src, dst)),
            _ => None,
        })
        .collect()
}

#[test]
fn stencil_companion_preserves_prior_clear_and_syncs_both_ways_with_dsv_draws() {
    let mut s = table_scene();
    let stencil_write_pso = s.add_graphics_pso(b"stencil_write_vs", stencil_write_desc());
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_dsv(depth);
    s.record_depth_stencil_clear(D3D12_CLEAR_FLAG_STENCIL, 0x55);
    assert_ne!(s.submit(), []);
    let depth_img = s.image_with_format(PixelFormat::D16UnormS8Uint);

    s.create_uav(depth, R8_UINT);
    create_typed_srv(&s, depth, X16_TYPELESS_G8_UINT, s.srv_cpu);
    s.record_storage_dispatch();
    s.record_sampling_dispatch();
    let ops2 = s.submit();
    let stencil_img = s.image_with_format(PixelFormat::R8Uint);
    assert_eq!(
        color_clears(&ops2),
        [],
        "companion must not be wiped with 0 when D16S8 already holds stencil 0x55"
    );
    let export_pos = ops2
        .iter()
        .position(|op| {
            matches!(
                op,
                RecordedGpuOp::ExportImage(ExportImageOp { src, dst, .. })
                    if *src == depth_img && *dst == stencil_img
            )
        })
        .unwrap_or_else(|| panic!("expected D16S8 -> R8Uint stencil export before UAV dispatch"));
    let dispatch_pos = ops2
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::Dispatch(_)))
        .unwrap_or_else(|| panic!("expected UAV dispatch"));
    assert!(export_pos < dispatch_pos);

    s.record_draw_with_pso(stencil_write_pso, false);
    s.record_sampling_dispatch();
    let ops3 = s.submit();
    let to_dsv = ops3
        .iter()
        .position(|op| {
            matches!(
                op,
                RecordedGpuOp::ExportImage(ExportImageOp { src, dst, .. })
                    if *src == stencil_img && *dst == depth_img
            )
        })
        .unwrap_or_else(|| panic!("expected R8Uint -> D16S8 export before DSV draw"));
    let begin_pass = ops3
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
        .unwrap_or_else(|| panic!("expected DSV render pass"));
    let end_pass = ops3
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::EndRendering))
        .unwrap_or_else(|| panic!("expected EndRendering"));
    let to_comp = ops3
        .iter()
        .position(|op| {
            matches!(
                op,
                RecordedGpuOp::ExportImage(ExportImageOp { src, dst, .. })
                    if *src == depth_img && *dst == stencil_img
            )
        })
        .unwrap_or_else(|| panic!("expected D16S8 -> R8Uint export after DSV draw"));
    let srv_dispatch = ops3
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::Dispatch(_)))
        .unwrap_or_else(|| panic!("expected stencil SRV dispatch"));
    assert!(to_dsv < begin_pass);
    assert!(end_pass < to_comp);
    assert!(to_comp < srv_dispatch);

    s.record_storage_dispatch();
    s.record_draw_with_pso(stencil_write_pso, false);
    let ops4 = s.submit();
    assert_eq!(export_pairs(&ops4), [(stencil_img, depth_img)]);
    let uav_pos = ops4
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::Dispatch(_)))
        .unwrap_or_else(|| panic!("expected UAV dispatch"));
    let export_back = ops4
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::ExportImage(_)))
        .unwrap_or_else(|| panic!("expected R8Uint -> D16S8 export"));
    let draw_pass = ops4
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
        .unwrap_or_else(|| panic!("expected DSV render pass"));
    assert!(uav_pos < export_back && export_back < draw_pass);
    s.release(&[depth]);
}

#[test]
fn failed_submit_preserves_pending_stencil_companion_initial_clear_and_export() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R8_UINT);
    s.record_storage_dispatch();
    s.mock.set_fail_next_submit(true);
    assert_ne!(s.submit_status_with_live(false), HRESULT_S_OK);
    drop(s.mock.take_submitted_ops());

    s.record_storage_dispatch();
    let retry_ops = s.submit();
    let stencil = s.image_with_format(PixelFormat::R8Uint);
    assert!(
        matches!(&retry_ops[0], RecordedGpuOp::ClearColorSubresource(op) if op.clear.image == stencil),
        "failed first submit must not lose the companion's initial clear"
    );
    s.release(&[depth]);

    let s2 = table_scene();
    let depth2 = s2.placed(D16_UNORM_S8, DSV | UAV);
    s2.create_dsv(depth2);
    s2.record_depth_stencil_clear(D3D12_CLEAR_FLAG_STENCIL, 0x55);
    assert_ne!(s2.submit(), []);
    let depth2_img = s2.image_with_format(PixelFormat::D16UnormS8Uint);

    s2.create_uav(depth2, R8_UINT);
    s2.record_storage_dispatch();
    s2.mock.set_fail_next_submit(true);
    assert_ne!(s2.submit_status_with_live(false), HRESULT_S_OK);
    drop(s2.mock.take_submitted_ops());

    s2.record_storage_dispatch();
    let retry_ops2 = s2.submit();
    let stencil2 = s2.image_with_format(PixelFormat::R8Uint);
    assert_eq!(color_clears(&retry_ops2), []);
    assert_eq!(export_pairs(&retry_ops2), [(depth2_img, stencil2)]);
    s2.release(&[depth2]);
}

#[test]
fn depth_only_clear_and_stencil_disabled_draw_clears_first_stencil_uav_to_zero() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    let src_depth = crate::tests_image_aliasing_and_upgrade::placed_tex(
        &s.module,
        s.dev,
        0x0000_0900_0000_0000,
        &crate::tests::render_present_tests::tex2d_desc(64, 32, D16_UNORM_S8, DSV),
    );
    s.create_dsv(depth);
    s.record_depth_stencil_clear(D3D12_CLEAR_FLAG_DEPTH, 0x55);
    s.record_depth_equal_draw();
    s.record_copy_resource(depth, src_depth);
    assert_ne!(s.submit(), []);

    s.create_uav(depth, R8_UINT);
    s.record_storage_dispatch();
    let ops = s.submit();
    let stencil = s.image_with_format(PixelFormat::R8Uint);
    assert_eq!(export_pairs(&ops), []);
    assert_eq!(color_clears(&ops).len(), 1);
    assert_eq!(
        (color_clears(&ops)[0].0, color_clears(&ops)[0].1),
        (stencil, 0)
    );
    s.release(&[src_depth, depth]);
}

#[test]
fn read_only_dsv_pass_refreshes_heap_bound_stencil_srv() {
    let mut s = bindless_scene();
    let read_only_pso = s.add_graphics_pso(HEAP_SAMPLED_MARKER, stencil_read_only_desc());
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_dsv(depth);
    s.create_uav(depth, R8_UINT);
    create_typed_srv(&s, depth, X16_TYPELESS_G8_UINT, s.uav_cpu + 32);
    s.record_storage_dispatch();
    assert_ne!(s.submit(), []);
    let depth_img = s.image_with_format(PixelFormat::D16UnormS8Uint);
    let stencil_img = s.image_with_format(PixelFormat::R8Uint);

    let stencil_write_pso = s.add_graphics_pso(b"plain_stencil_write", stencil_write_desc());
    s.record_draw_with_pso(stencil_write_pso, false);
    assert_ne!(s.submit(), []);

    s.record_draw_with_pso(read_only_pso, true);
    let ops = s.submit();
    assert_eq!(
        export_pairs(&ops),
        [(depth_img, stencil_img)],
        "read-only DSV pass sampling stencil through resource heap must get refresh export"
    );
    let export_pos = ops
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::ExportImage(_)))
        .unwrap_or_else(|| panic!("expected refresh export"));
    let pass_pos = ops
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
        .unwrap_or_else(|| panic!("expected render pass"));
    assert!(export_pos < pass_pos);
    s.release(&[depth]);
}

#[test]
fn stencil_disabled_draw_and_stencil_srv_emits_zero_needless_exports() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_dsv(depth);
    s.create_uav(depth, R8_UINT);
    create_typed_srv(&s, depth, X16_TYPELESS_G8_UINT, s.srv_cpu);
    s.record_storage_dispatch();
    assert_ne!(s.submit(), []);

    s.record_depth_equal_draw();
    s.record_sampling_dispatch();
    let ops = s.submit();
    assert_eq!(
        export_pairs(&ops),
        [],
        "stencil-disabled draw followed by stencil SRV must emit zero needless exports"
    );
    s.release(&[depth]);
}
