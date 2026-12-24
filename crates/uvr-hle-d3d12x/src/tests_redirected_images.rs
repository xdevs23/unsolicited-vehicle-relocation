// SPDX-License-Identifier: MIT

#[path = "tests_rgb9e5_redirect.rs"]
mod rgb9e5_tests;
#[path = "tests_stencil_sync.rs"]
mod stencil_sync_tests;

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    ComponentSwizzle, DescriptorResourceRef, ImageHandle, ImageSubresourceRange, ImageViewSpec,
    PixelFormat, RecordedGpuOp, ResourceHeapSlot, SAMPLED_IMAGE_SET, STORAGE_IMAGE_SET,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::abi::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
};
use crate::srv_decode::{D3D12_SRV_DIMENSION_TEXTURE2D, D3D12ShaderResourceViewDescRaw};
use crate::tests::render_present_tests::{ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_depth_alias_fixture::{AliasScene, D16_UNORM_S8, SHARED_VA};
use crate::tests_image_aliasing_and_upgrade::placed_tex;
use crate::tests_resource_heap_sync::{DualResourceHeapResolverFactory, HEAP_MARKER};

const UAV: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const DSV: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
const R8_UINT: u32 = 62;
const R32_UINT: u32 = 42;
const R9G9B9E5: u32 = 67;
const X16_TYPELESS_G8_UINT: u32 = 120;
const DEFAULT_MAPPING: u32 = 0x1688;
const STENCIL_IN_GREEN: [ComponentSwizzle; 4] = [
    ComponentSwizzle::Zero,
    ComponentSwizzle::R,
    ComponentSwizzle::Zero,
    ComponentSwizzle::One,
];

fn table_scene() -> AliasScene {
    AliasScene::new(Arc::new(StaticPipelineResolverFactory), b"redirect_cs")
}

fn bindless_scene() -> AliasScene {
    AliasScene::new(Arc::new(DualResourceHeapResolverFactory), HEAP_MARKER)
}

fn create_typed_srv(s: &AliasScene, resource: CreatedComObject, format: u32, cpu: u64) {
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, resource.handle);
    let desc = D3D12ShaderResourceViewDescRaw {
        format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: DEFAULT_MAPPING,
        pad0: 0,
        payload_u64: 1 << 32,
        payload_w2: 0,
        payload_w3: 0,
        payload_w4: 0,
        payload_w5: 0,
    };
    ok_slot(
        &s.module,
        s.dev,
        18,
        &[ptr_u64(&raw const proxy), ptr_u64(&raw const desc), cpu],
    );
}

fn bound_views(ops: &[RecordedGpuOp]) -> Vec<(u32, ImageHandle, Option<ImageViewSpec>)> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(bind) => Some(&bind.writes),
            _ => None,
        })
        .flatten()
        .filter_map(|write| match write.resource {
            DescriptorResourceRef::Image { image, view } => Some((write.set, image, view)),
            _ => None,
        })
        .collect()
}

fn formats_and_swizzles(
    ops: &[RecordedGpuOp],
) -> Vec<(u32, ImageHandle, PixelFormat, [ComponentSwizzle; 4])> {
    bound_views(ops)
        .into_iter()
        .map(|(set, image, view)| {
            let Some(view) = view else {
                panic!("binding must carry a typed view");
            };
            (set, image, view.format, view.swizzle)
        })
        .collect()
}

fn color_clears(ops: &[RecordedGpuOp]) -> Vec<(ImageHandle, u32, Option<ImageSubresourceRange>)> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::ClearColorImage(clear) => {
                Some((clear.image, clear.color[0].to_bits(), None))
            }
            RecordedGpuOp::ClearColorSubresource(op) => Some((
                op.clear.image,
                op.clear.color[0].to_bits(),
                Some(op.subresource),
            )),
            _ => None,
        })
        .collect()
}

fn created_formats(s: &AliasScene) -> Vec<PixelFormat> {
    let mut formats: Vec<PixelFormat> = s
        .mock
        .snapshot()
        .created_image_formats
        .iter()
        .map(|&(_, format)| format)
        .collect();
    formats.sort_unstable();
    formats
}

fn submit_work(s: &AliasScene) {
    assert_ne!(s.submit(), []);
}

fn latest_heap_slot(s: &AliasScene, index: u32) -> ResourceHeapSlot {
    let updates = s.mock.snapshot().resource_heap_updates;
    let Some(update) = updates
        .iter()
        .flat_map(|(_, updates)| updates)
        .rfind(|update| update.index == index)
    else {
        panic!("heap slot {index} was never written");
    };
    update.slot
}

#[test]
fn stencil_written_as_r8_uint_is_read_back_in_green_through_the_stencil_srv_format() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R8_UINT);
    create_typed_srv(&s, depth, X16_TYPELESS_G8_UINT, s.srv_cpu);

    s.record_storage_dispatch();
    s.record_sampling_dispatch();
    let ops = s.submit();
    assert_eq!(
        created_formats(&s),
        [PixelFormat::R8Uint, PixelFormat::D16UnormS8Uint],
        "a stencil view must not create a depth companion"
    );
    let stencil = s.image_with_format(PixelFormat::R8Uint);
    assert_eq!(
        formats_and_swizzles(&ops),
        [
            (
                STORAGE_IMAGE_SET,
                stencil,
                PixelFormat::R8Uint,
                [ComponentSwizzle::Identity; 4]
            ),
            (
                SAMPLED_IMAGE_SET,
                stencil,
                PixelFormat::R8Uint,
                STENCIL_IN_GREEN
            ),
        ]
    );
    assert!(
        matches!(&ops[0], RecordedGpuOp::ClearColorSubresource(op) if op.clear.image == stencil),
        "a new companion holds undefined texels until it is cleared"
    );

    s.record_storage_dispatch();
    assert_eq!(color_clears(&s.submit()), []);

    let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
    s.module.release_com(depth.iface_id, depth.handle);
    let mut destroyed = s.mock.snapshot().destroyed_image_handles;
    destroyed.sort_unstable_by_key(|&image| image == depth_image);
    assert_eq!(destroyed, [stencil, depth_image]);
    s.release(&[]);
}

#[test]
fn stencil_srv_without_a_storage_writer_reads_the_rasterized_stencil_aspect() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV);
    create_typed_srv(&s, depth, X16_TYPELESS_G8_UINT, s.srv_cpu);
    s.record_sampling_dispatch();
    let ops = s.submit();
    assert_eq!(
        formats_and_swizzles(&ops),
        [(
            SAMPLED_IMAGE_SET,
            s.image_with_format(PixelFormat::D16UnormS8Uint),
            PixelFormat::X16TypelessG8Uint,
            [ComponentSwizzle::Identity; 4]
        )]
    );
    assert_eq!(created_formats(&s), [PixelFormat::D16UnormS8Uint]);
    s.release(&[depth]);
}

#[test]
fn stencil_clear_resets_the_companion_and_depth_only_clear_keeps_it() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R8_UINT);
    s.create_dsv(depth);
    s.record_storage_dispatch();
    submit_work(&s);
    let stencil = s.image_with_format(PixelFormat::R8Uint);

    s.record_depth_stencil_clear(D3D12_CLEAR_FLAG_DEPTH, 9);
    assert_eq!(color_clears(&s.submit()), []);
    s.record_depth_stencil_clear(D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 9);
    assert_eq!(color_clears(&s.submit()), [(stencil, 9, None)]);
    s.release(&[depth]);
}

#[test]
fn storage_clear_through_a_stencil_view_clears_the_stencil_companion() {
    let s = table_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R8_UINT);
    s.record_storage_clear(depth, 5);
    let ops = s.submit();
    let stencil = s.image_with_format(PixelFormat::R8Uint);
    let values: Vec<(ImageHandle, u32)> = color_clears(&ops)
        .into_iter()
        .map(|(image, bits, _)| (image, bits))
        .collect();
    assert_eq!(values, [(stencil, 0), (stencil, 5)]);
    s.release(&[depth]);
}

#[test]
fn bindless_stencil_slots_share_the_companion() {
    let s = bindless_scene();
    let depth = s.placed(D16_UNORM_S8, DSV | UAV);
    s.create_uav(depth, R8_UINT);
    create_typed_srv(&s, depth, X16_TYPELESS_G8_UINT, s.uav_cpu + 32);
    s.record_storage_dispatch();
    submit_work(&s);
    let stencil = s.image_with_format(PixelFormat::R8Uint);
    let written = latest_heap_slot(&s, 0);
    assert_eq!(
        (written.storage_image(), written.sampled_image()),
        (Some(stencil), Some(stencil))
    );
    let ResourceHeapSlot::SampledImage {
        image,
        view: Some(view),
    } = latest_heap_slot(&s, 1)
    else {
        panic!("stencil SRV slot must hold a typed sampled image");
    };
    assert_eq!(
        (image, view.format, view.swizzle),
        (stencil, PixelFormat::R8Uint, STENCIL_IN_GREEN)
    );
    s.release(&[depth]);
}

#[test]
fn packed_float_table_view_reads_the_uint_image_written_at_the_same_address() {
    let s = table_scene();
    let packed = s.placed(R9G9B9E5, 0);
    create_typed_srv(&s, packed, R9G9B9E5, s.srv_cpu);
    s.record_sampling_dispatch();
    let own = bound_views(&s.submit());
    let own_image = s.image_with_format(PixelFormat::Rgb9E5Ufloat);
    assert_eq!(own.first().map(|bound| bound.1), Some(own_image));

    let words = s.placed(R32_UINT, UAV);
    s.create_uav(words, R32_UINT);
    s.record_storage_dispatch();
    s.record_sampling_dispatch();
    let ops = s.submit();
    let words_image = s.image_with_format(PixelFormat::R32Uint);
    let sampled: Vec<(ImageHandle, PixelFormat)> = formats_and_swizzles(&ops)
        .into_iter()
        .filter(|bound| bound.0 == SAMPLED_IMAGE_SET)
        .map(|bound| (bound.1, bound.2))
        .collect();
    assert_eq!(sampled, [(words_image, PixelFormat::Rgb9E5Ufloat)]);

    s.module.release_com(words.iface_id, words.handle);
    s.record_sampling_dispatch();
    let after_release = bound_views(&s.submit());
    assert_eq!(after_release.first().map(|bound| bound.1), Some(own_image));
    s.release(&[packed]);
}

#[test]
fn packed_float_view_ignores_uint_images_with_another_texel_grid() {
    let s = table_scene();
    let packed = s.placed(R9G9B9E5, 0);
    let larger = placed_tex(
        &s.module,
        s.dev,
        SHARED_VA,
        &tex2d_desc(128, 32, R32_UINT, UAV),
    );
    create_typed_srv(&s, packed, R9G9B9E5, s.srv_cpu);
    s.create_uav(larger, R32_UINT);
    s.record_storage_dispatch();
    s.record_sampling_dispatch();
    let ops = s.submit();
    let own = s.image_with_format(PixelFormat::Rgb9E5Ufloat);
    assert!(
        bound_views(&ops)
            .iter()
            .any(|&(set, image, _)| set == SAMPLED_IMAGE_SET && image == own)
    );
    s.release(&[larger, packed]);
}

#[test]
fn bindless_packed_float_slot_follows_the_uint_image_until_it_is_released() {
    let s = bindless_scene();
    let packed = s.placed(R9G9B9E5, 0);
    create_typed_srv(&s, packed, R9G9B9E5, s.uav_cpu + 32);
    s.record_storage_dispatch();
    submit_work(&s);
    let own = s.image_with_format(PixelFormat::Rgb9E5Ufloat);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(own));

    let words = s.placed(R32_UINT, UAV);
    s.create_uav(words, R32_UINT);
    s.record_storage_dispatch();
    submit_work(&s);
    let words_image = s.image_with_format(PixelFormat::R32Uint);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(words_image));

    s.module.release_com(words.iface_id, words.handle);
    s.record_storage_dispatch();
    submit_work(&s);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(own));
    s.release(&[packed]);
}
