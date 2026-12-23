// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{ImageUsageFlags, PixelFormat, RecordedGpuOp, ResourceHeapSlot};
use uvr_runtime_core::ComDispatcher;

use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
};
use crate::queue_ops_descriptors::STORAGE_IMAGE_SET;
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12PlacementUavDescRaw, D3D12UnorderedAccessViewDescRaw,
};
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::{ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests_depth_alias_fixture::{
    AliasScene, D16_UNORM_S8, NO_EXPORTS, R16_UNORM, SHARED_VA, bound_images, exports,
};
use crate::tests_image_aliasing_and_upgrade::placed_tex;
use crate::tests_resource_heap_sync::{DualResourceHeapResolverFactory, HEAP_SAMPLED_MARKER};

const UAV: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const DSV: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

fn table_scene() -> AliasScene {
    AliasScene::new(Arc::new(StaticPipelineResolverFactory), b"classify_cs")
}

fn bindless_sampled_scene() -> AliasScene {
    AliasScene::new(
        Arc::new(DualResourceHeapResolverFactory),
        HEAP_SAMPLED_MARKER,
    )
}

fn position(ops: &[RecordedGpuOp], wanted: impl Fn(&RecordedGpuOp) -> bool) -> usize {
    let Some(at) = ops.iter().position(wanted) else {
        panic!("expected op is missing");
    };
    at
}

fn assert_export_precedes_pass(ops: &[RecordedGpuOp]) {
    let export = position(ops, |op| matches!(op, RecordedGpuOp::ExportImage(_)));
    let pass = position(ops, |op| matches!(op, RecordedGpuOp::BeginRendering(_)));
    assert!(export < pass, "export {export} must precede pass {pass}");
}

#[test]
fn storage_write_reaches_the_depth_sibling_before_the_next_submit_tests_it() {
    let s = table_scene();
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
    assert_export_precedes_pass(&ops);

    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);
    s.release(&[classes, depth]);
}

#[test]
fn storage_view_synthesized_from_a_placed_descriptor_joins_the_same_alias_group() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_dsv(depth);
    let res_desc = tex2d_desc(64, 32, R16_UNORM, 0);
    let view = D3D12PlacementUavDescRaw {
        uav: D3D12UnorderedAccessViewDescRaw {
            format: R16_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            ..D3D12UnorderedAccessViewDescRaw::default()
        },
        gpu_va: SHARED_VA,
    };
    let args = [
        ptr_u64(&raw const res_desc),
        ptr_u64(&raw const view),
        s.uav_cpu,
    ];
    ok_slot(&s.module, s.dev, 71, &args);

    s.record_storage_dispatch();
    s.record_depth_equal_draw();
    let ops = s.submit();
    assert_eq!(
        exports(&ops),
        vec![(
            s.image_with_format(PixelFormat::R16Unorm),
            s.image_with_format(PixelFormat::D16UnormS8Uint)
        )]
    );
    assert_export_precedes_pass(&ops);
    s.release(&[depth]);
}

#[test]
fn storage_view_on_a_depth_resource_writes_a_companion_that_is_exported_back() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R16_UNORM);
    s.create_dsv(depth);

    s.record_storage_dispatch();
    let ops = s.submit();
    let companion = s.image_with_format(PixelFormat::R16Unorm);
    assert_eq!(bound_images(&ops), vec![(STORAGE_IMAGE_SET, companion)]);
    assert!(
        s.image_usage(companion)
            .contains(ImageUsageFlags::STORAGE | ImageUsageFlags::COLOR_ATTACHMENT)
    );

    s.record_depth_equal_draw();
    let ops = s.submit();
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert_eq!(exports(&ops), vec![(companion, depth_image)]);
    assert_export_precedes_pass(&ops);

    s.module.release_com(depth.iface_id, depth.handle);
    let mut destroyed = s.mock.snapshot().destroyed_image_handles;
    destroyed.sort_unstable_by_key(|&image| image == depth_image);
    assert_eq!(destroyed, vec![companion, depth_image]);
    s.release(&[]);
}

#[test]
fn storage_clear_on_a_depth_resource_clears_the_companion_with_normalized_values() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, 57);
    s.create_dsv(depth);
    s.record_storage_clear(depth, 0xFFFF);
    s.record_depth_equal_draw();
    let ops = s.submit();
    let companion = s.image_with_format(PixelFormat::R16Unorm);
    let Some(RecordedGpuOp::ClearColorImage(clear)) = ops
        .iter()
        .find(|op| matches!(op, RecordedGpuOp::ClearColorImage(_)))
    else {
        panic!("storage clear must record a color clear");
    };
    assert_eq!(
        (clear.image, clear.view_format),
        (companion, PixelFormat::R16Unorm)
    );
    assert_eq!(clear.color.map(f32::to_bits), [1.0f32.to_bits(); 4]);
    assert_eq!(
        exports(&ops),
        vec![(companion, s.image_with_format(PixelFormat::D16UnormS8Uint))]
    );
    s.release(&[depth]);
}

#[test]
fn depth_clear_reaches_a_color_sibling_created_after_the_write() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_dsv(depth);
    s.record_depth_clear();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    let sampled = s.placed(R16_UNORM, 0);
    s.create_srv(sampled);
    s.record_sampling_dispatch();
    let ops = s.submit();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert_eq!(exports(&ops), vec![(depth_image, color_image)]);
    let export = position(&ops, |op| matches!(op, RecordedGpuOp::ExportImage(_)));
    let bind = position(&ops, |op| {
        matches!(op, RecordedGpuOp::BindComputePipeline(_))
    });
    assert!(export < bind);
    s.release(&[sampled, depth]);
}

#[test]
fn repeated_reads_in_one_submit_export_once_per_intervening_write() {
    let s = table_scene();
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(classes, R16_UNORM);
    s.create_dsv(depth);
    for _ in 0..2 {
        s.record_storage_dispatch();
        s.record_depth_equal_draw();
        s.record_depth_clear();
        s.record_depth_equal_draw();
    }
    let ops = s.submit();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert_eq!(
        exports(&ops),
        vec![
            (color_image, depth_image),
            (depth_image, color_image),
            (color_image, depth_image),
        ]
    );
    s.release(&[classes, depth]);
}

#[test]
fn released_writer_is_never_used_as_an_export_source() {
    let s = table_scene();
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(classes, R16_UNORM);
    s.create_dsv(depth);
    s.record_storage_dispatch();
    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit()).len(), 1);
    s.record_storage_dispatch();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    s.module.release_com(classes.iface_id, classes.handle);
    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);
    s.release(&[depth]);
}

#[test]
fn failed_submit_keeps_the_depth_sibling_stale_until_an_export_really_ran() {
    let s = table_scene();
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(classes, R16_UNORM);
    s.create_dsv(depth);
    s.record_storage_dispatch();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);

    s.mock.set_fail_next_submit(true);
    s.record_depth_equal_draw();
    assert_ne!(s.submit_status(), 0);
    s.mock.clear_submitted_ops();

    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit()).len(), 1);
    s.release(&[classes, depth]);
}

#[test]
fn bindless_storage_slots_resolve_to_companion_without_speculative_depth_round_trip() {
    let s = bindless_sampled_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R16_UNORM);
    s.create_dsv(depth);
    s.record_depth_clear();
    s.record_storage_dispatch();
    let ops = s.submit();
    let companion = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert_eq!(exports(&ops), vec![(depth_image, companion)]);
    let heap_slots: Vec<ResourceHeapSlot> = s
        .mock
        .snapshot()
        .resource_heap_updates
        .into_iter()
        .flat_map(|(_, updates)| updates)
        .map(|update| update.slot)
        .collect();
    assert!(matches!(
        heap_slots.as_slice(),
        [ResourceHeapSlot::SampledAndStorageImage { image, .. }] if *image == companion
    ));

    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit()), NO_EXPORTS);
    s.release(&[depth]);
}

#[test]
fn bindless_heap_with_r16_uav_never_triggers_lossy_color_to_depth_round_trip() {
    let s = bindless_sampled_scene();
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(classes, R16_UNORM);
    s.create_dsv(depth);
    s.record_depth_clear();
    s.record_storage_dispatch();
    s.record_depth_equal_draw();
    let ops = s.submit();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert!(
        !exports(&ops).contains(&(color_image, depth_image)),
        "sampled-only bindless shader must not trigger color->depth export after depth clear"
    );
    assert_eq!(exports(&ops), vec![(depth_image, color_image)]);
    s.release(&[classes, depth]);
}

#[test]
fn two_hundred_bindless_dispatches_after_depth_clear_emit_at_most_one_export() {
    let s = bindless_sampled_scene();
    let classes = s.placed(R16_UNORM, UAV);
    let depth = s.placed(D16_UNORM_S8, DSV);
    s.create_uav(classes, R16_UNORM);
    s.create_srv_in_uav_heap_slot(classes, 1);
    s.create_dsv(depth);
    s.record_depth_clear();
    for _ in 0..200 {
        s.record_storage_dispatch();
    }
    let ops = s.submit();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    assert!(
        !exports(&ops).contains(&(color_image, depth_image)),
        "sampled-only bindless dispatches must not emit color->depth exports"
    );
    assert!(
        exports(&ops).len() <= 1,
        "expected at most 1 export across 200 bindless dispatches, got {}",
        exports(&ops).len()
    );
    s.release(&[classes, depth]);
}

#[test]
fn read_only_depth_equal_draw_preserves_pending_write_to_subresource_on_r16_sibling() {
    let s = table_scene();
    let row_bytes = 64usize * 2;
    let mut backing = vec![0u8; 65_536];
    let shared_va = ptr_u64(backing.as_mut_ptr());
    let mut r16_desc = tex2d_desc(64, 32, R16_UNORM, 0);
    r16_desc.layout = 1;
    let mut depth_desc = tex2d_desc(64, 32, D16_UNORM_S8, DSV);
    depth_desc.layout = 1;
    let classes = placed_tex(&s.module, s.dev, shared_va, &r16_desc);
    let depth = placed_tex(&s.module, s.dev, shared_va, &depth_desc);
    s.create_srv(classes);
    s.create_dsv(depth);
    let pixels = vec![0xABu8; row_bytes * 32];
    let pitch = u64::try_from(row_bytes).unwrap_or(0);
    ok_slot(
        &s.module,
        classes,
        12,
        &[0, 0, ptr_u64(pixels.as_ptr()), pitch, 0],
    );

    s.record_depth_equal_draw();
    assert_eq!(exports(&s.submit_live()), NO_EXPORTS);

    s.record_sampling_dispatch();
    let ops = s.submit_live();
    let color_image = s.image_with_format(PixelFormat::R16Unorm);
    let uploads = ops
        .iter()
        .filter(
            |op| matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == color_image),
        )
        .count();
    assert_eq!(uploads, 1);
    s.release(&[classes, depth]);
    drop(backing);
}

#[test]
fn bindless_sampled_slots_receive_newer_depth_contents() {
    let s = bindless_sampled_scene();
    let depth = s.placed(D16_UNORM_S8, DSV);
    let sampled = s.placed(R16_UNORM, 0);
    s.create_dsv(depth);
    s.create_srv(sampled);
    s.record_depth_clear();
    s.record_sampling_dispatch();
    s.record_sampling_dispatch();
    let ops = s.submit();
    assert_eq!(
        exports(&ops),
        vec![(
            s.image_with_format(PixelFormat::D16UnormS8Uint),
            s.image_with_format(PixelFormat::R16Unorm)
        )]
    );
    s.release(&[sampled, depth]);
}
