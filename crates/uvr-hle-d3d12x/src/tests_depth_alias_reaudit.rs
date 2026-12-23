// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{PixelFormat, RecordedGpuOp};

use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
};
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::{ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests_depth_alias_fixture::{AliasScene, D16_UNORM_S8, NO_EXPORTS, R16_UNORM, exports};
use crate::tests_image_aliasing_and_upgrade::placed_tex;
use crate::tests_resource_heap_sync::{
    DualResourceHeapResolverFactory, HEAP_SAMPLED_MARKER, HEAP_STORAGE_MARKER,
};

const UAV: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const DSV: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
const D16_UNORM: u32 = 55;

fn table_scene() -> AliasScene {
    AliasScene::new(Arc::new(StaticPipelineResolverFactory), b"classify_cs")
}

fn bindless_storage_scene() -> AliasScene {
    AliasScene::new(
        Arc::new(DualResourceHeapResolverFactory),
        HEAP_STORAGE_MARKER,
    )
}

fn position(ops: &[RecordedGpuOp], wanted: impl Fn(&RecordedGpuOp) -> bool) -> usize {
    let Some(at) = ops.iter().position(wanted) else {
        panic!("expected op is missing");
    };
    at
}

#[test]
fn live_guest_rewrite_to_paired_r16_srv_uploads_both_times() {
    let s = table_scene();
    let mut backing = vec![0x11u8; 65_536];
    let shared_va = ptr_u64(backing.as_mut_ptr());
    let mut r16_desc = tex2d_desc(64, 32, R16_UNORM, 0);
    r16_desc.layout = 1;
    let mut depth_desc = tex2d_desc(64, 32, D16_UNORM_S8, DSV);
    depth_desc.layout = 1;
    let classes = placed_tex(&s.module, s.dev, shared_va, &r16_desc);
    let depth = placed_tex(&s.module, s.dev, shared_va, &depth_desc);
    s.create_srv(classes);
    s.create_dsv(depth);

    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit_live()), NO_EXPORTS);

    s.record_sampling_dispatch();
    let first_ops = s.submit_live();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    let first_uploads = first_ops
        .iter()
        .filter(
            |op| matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == color_image),
        )
        .count();
    assert_eq!(first_uploads, 1);

    backing.fill(0x55);
    s.record_sampling_dispatch();
    let second_ops = s.submit_live();
    let second_uploads = second_ops
        .iter()
        .filter(
            |op| matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == color_image),
        )
        .count();
    assert_eq!(second_uploads, 1);

    s.record_depth_equal_draw();
    let draw_ops = s.submit_live();
    assert_eq!(exports(&draw_ops), vec![(color_image, depth_image)]);
    s.release(&[classes, depth]);
    drop(backing);
}

#[test]
fn write_to_subresource_after_uav_write_uploads_before_read_only_depth_export() {
    let s = table_scene();
    let row_bytes = 64usize * 2;
    let mut backing = vec![0u8; 65_536];
    let shared_va = ptr_u64(backing.as_mut_ptr());
    let mut r16_desc = tex2d_desc(64, 32, R16_UNORM, UAV);
    r16_desc.layout = 1;
    let mut depth_desc = tex2d_desc(64, 32, D16_UNORM_S8, DSV);
    depth_desc.layout = 1;
    let classes = placed_tex(&s.module, s.dev, shared_va, &r16_desc);
    let depth = placed_tex(&s.module, s.dev, shared_va, &depth_desc);
    s.create_uav(classes, R16_UNORM);
    s.create_srv(classes);
    s.create_dsv(depth);

    s.record_storage_dispatch();
    assert_eq!(exports(&s.submit_live()), NO_EXPORTS);

    let pixels = vec![0xCDu8; row_bytes * 32];
    let pitch = u64::try_from(row_bytes).unwrap_or(0);
    ok_slot(
        &s.module,
        classes,
        12,
        &[0, 0, ptr_u64(pixels.as_ptr()), pitch, 0],
    );

    s.record_depth_equal_draw();
    let draw_ops = s.submit_live();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    let uploads = draw_ops
        .iter()
        .filter(
            |op| matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == color_image),
        )
        .count();
    assert_eq!(uploads, 1);
    assert_eq!(exports(&draw_ops), vec![(color_image, depth_image)]);
    let copy_pos = position(
        &draw_ops,
        |op| matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == color_image),
    );
    let export_pos = position(&draw_ops, |op| matches!(op, RecordedGpuOp::ExportImage(_)));
    let pass_pos = position(&draw_ops, |op| {
        matches!(op, RecordedGpuOp::BeginRendering(_))
    });
    assert!(copy_pos < export_pos && export_pos < pass_pos);

    s.record_sampling_dispatch();
    assert_eq!(exports(&s.submit_live()), NO_EXPORTS);
    s.release(&[classes, depth]);
    drop(backing);
}

#[test]
fn bindless_set8_r16_uav_write_exports_to_depth_and_survives_prior_depth_clear() {
    let s = bindless_storage_scene();
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(classes, R16_UNORM);
    s.create_dsv(depth);

    s.record_storage_dispatch();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    s.record_depth_equal_draw();
    let ops = s.submit();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert_eq!(exports(&ops), vec![(color_image, depth_image)]);
    s.release(&[classes, depth]);

    let mut s = bindless_storage_scene();
    let sampled_pso = s.add_compute_pso(HEAP_SAMPLED_MARKER);
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(classes, R16_UNORM);
    s.create_srv(classes);
    s.create_dsv(depth);

    s.record_depth_clear();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    s.record_storage_dispatch();
    let write_ops = s.submit();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert_eq!(exports(&write_ops), vec![(depth_image, color_image)]);

    s.record_sampling_dispatch_with(sampled_pso);
    assert_eq!(exports(&s.submit()), NO_EXPORTS);
    s.release(&[classes, depth]);
}

#[test]
fn bindless_set8_depth_companion_uav_write_exports_and_bounds_200_dispatches() {
    let s = bindless_storage_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R16_UNORM);
    s.create_dsv(depth);

    s.record_depth_clear();
    for _ in 0..200 {
        s.record_storage_dispatch();
    }
    let ops = s.submit();
    let companion = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert_eq!(exports(&ops), vec![(depth_image, companion)]);

    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit()), vec![(companion, depth_image)]);
    s.release(&[depth]);
}

#[test]
fn unpaired_depth_writes_export_from_newest_depth_format_writer() {
    let s = table_scene();
    let d16s8 = s.placed(D16_UNORM_S8, DSV);
    let d16 = s.placed(D16_UNORM, DSV);

    s.create_dsv(d16s8);
    s.record_depth_clear();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    s.create_dsv(d16);
    s.record_depth_clear();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    let sampled = s.placed(R16_UNORM, 0);
    s.create_srv(sampled);
    s.record_sampling_dispatch();
    let ops = s.submit();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let d16_image = s.image_with_format(PixelFormat::D16Unorm);
    assert_eq!(exports(&ops), vec![(d16_image, color_image)]);
    s.release(&[sampled, d16, d16s8]);
}
