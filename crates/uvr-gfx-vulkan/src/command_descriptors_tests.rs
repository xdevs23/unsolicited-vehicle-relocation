// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BufferHandle, DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec,
    DescriptorBindingWrite, DescriptorResourceRef, ImageComponentType, ImageHandle, ImageViewKind,
    PipelineStageMask, SamplerAddressMode, SamplerDesc, SamplerFilter,
};

use crate::command_descriptors::{ResolvedDescriptorBinding, resolve_descriptor_bindings};

fn resolve_all(
    bundle: &[DescriptorBindingSpec],
    writes: &[DescriptorBindingWrite],
) -> Vec<ResolvedDescriptorBinding> {
    resolve_descriptor_bindings(bundle, writes, |_, _, _, _, _| true)
}

fn image_handle(id: u64) -> ImageHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test image id must be non-zero");
    };
    ImageHandle::new(nz)
}

fn buffer_ref(id: u64, offset: u64, range: u64) -> DescriptorResourceRef {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test buffer id must be non-zero");
    };
    DescriptorResourceRef::Buffer {
        buffer: BufferHandle::new(nz),
        offset,
        range,
    }
}

fn image_ref(id: u64) -> DescriptorResourceRef {
    DescriptorResourceRef::Image {
        image: image_handle(id),
        view: None,
    }
}

fn default_component(kind: DescriptorBindingKind) -> Option<ImageComponentType> {
    matches!(
        kind,
        DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture
    )
    .then_some(ImageComponentType::Float)
}

fn default_view_kind(kind: DescriptorBindingKind) -> Option<ImageViewKind> {
    matches!(
        kind,
        DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture
    )
    .then_some(ImageViewKind::Dim2D)
}

fn spec(set: u32, binding: u32, kind: DescriptorBindingKind) -> DescriptorBindingSpec {
    DescriptorBindingSpec {
        set,
        binding,
        kind,
        count: 1,
        stages: PipelineStageMask::FRAGMENT,
        shape: DescriptorBindingShape::Fixed,
        image_component_type: default_component(kind),
        image_view_kind: default_view_kind(kind),
    }
}

fn write(set: u32, binding: u32, resource: DescriptorResourceRef) -> DescriptorBindingWrite {
    DescriptorBindingWrite {
        set,
        binding,
        resource,
    }
}

fn expected(
    set: u32,
    binding: u32,
    kind: DescriptorBindingKind,
    resource: DescriptorResourceRef,
) -> ResolvedDescriptorBinding {
    ResolvedDescriptorBinding {
        set,
        binding,
        kind,
        image_component_type: default_component(kind),
        image_view_kind: default_view_kind(kind),
        resource,
    }
}

#[test]
fn exact_matches_win_in_sorted_order_and_exclude_samplers() {
    let b0 = buffer_ref(1, 64, 256);
    let b1 = buffer_ref(2, 0, 1024);
    let img0 = image_ref(10);
    let img1 = image_ref(11);

    let bundle = [
        spec(2, 0, DescriptorBindingKind::Sampler),
        spec(1, 1, DescriptorBindingKind::StorageTexture),
        spec(0, 1, DescriptorBindingKind::StorageBuffer),
        spec(1, 0, DescriptorBindingKind::SampledTexture),
        spec(0, 0, DescriptorBindingKind::UniformBuffer),
    ];
    let writes = [
        write(0, 0, b0),
        write(0, 1, b1),
        write(1, 0, img0),
        write(1, 1, img1),
    ];

    assert_eq!(
        resolve_all(&bundle, &writes),
        vec![
            expected(0, 0, DescriptorBindingKind::UniformBuffer, b0),
            expected(0, 1, DescriptorBindingKind::StorageBuffer, b1),
            expected(1, 0, DescriptorBindingKind::SampledTexture, img0),
            expected(1, 1, DescriptorBindingKind::StorageTexture, img1),
        ]
    );
}

#[test]
fn unmatched_declared_slots_resolve_with_preference_and_cycling() {
    let b0 = buffer_ref(1, 0, 256);
    let b1 = buffer_ref(2, 128, 512);
    let img0 = image_ref(10);
    let img1 = image_ref(11);

    let sgpr_bundle = [
        spec(0, 2, DescriptorBindingKind::UniformBuffer),
        spec(1, 1, DescriptorBindingKind::SampledTexture),
    ];
    let sgpr_writes = [write(0, 0, b0), write(1, 0, img0)];
    assert_eq!(
        resolve_all(&sgpr_bundle, &sgpr_writes),
        vec![
            expected(0, 2, DescriptorBindingKind::UniformBuffer, b0),
            expected(1, 1, DescriptorBindingKind::SampledTexture, img0),
        ]
    );

    let cycle_bundle = [
        spec(0, 0, DescriptorBindingKind::UniformBuffer),
        spec(0, 2, DescriptorBindingKind::UniformBuffer),
        spec(0, 3, DescriptorBindingKind::StorageBuffer),
        spec(1, 1, DescriptorBindingKind::SampledTexture),
        spec(3, 0, DescriptorBindingKind::SampledTexture),
    ];
    let cycle_writes = [
        write(0, 0, b0),
        write(0, 1, b1),
        write(2, 0, img1),
        write(1, 0, img0),
    ];
    assert_eq!(
        resolve_all(&cycle_bundle, &cycle_writes),
        vec![
            expected(0, 0, DescriptorBindingKind::UniformBuffer, b0),
            expected(0, 2, DescriptorBindingKind::UniformBuffer, b1),
            expected(0, 3, DescriptorBindingKind::StorageBuffer, b0),
            expected(1, 1, DescriptorBindingKind::SampledTexture, img0),
            expected(3, 0, DescriptorBindingKind::SampledTexture, img1),
        ]
    );
}

#[test]
fn incompatible_resource_kinds_never_mismatch() {
    let b0 = buffer_ref(1, 0, 128);
    let img0 = image_ref(10);

    let texture_only_bundle = [
        spec(0, 0, DescriptorBindingKind::SampledTexture),
        spec(1, 1, DescriptorBindingKind::StorageTexture),
    ];
    assert_eq!(
        resolve_all(&texture_only_bundle, &[write(0, 0, b0)]),
        Vec::new()
    );

    let buffer_only_bundle = [
        spec(0, 0, DescriptorBindingKind::UniformBuffer),
        spec(0, 2, DescriptorBindingKind::StorageBuffer),
    ];
    assert_eq!(
        resolve_all(&buffer_only_bundle, &[write(0, 0, img0)]),
        Vec::new()
    );

    let mixed_writes = [write(0, 0, img0), write(0, 1, b0)];
    assert_eq!(
        resolve_all(&buffer_only_bundle[..1], &mixed_writes),
        vec![expected(0, 0, DescriptorBindingKind::UniformBuffer, b0)]
    );
}

fn default_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Linear,
        address_u: SamplerAddressMode::ClampToEdge,
        address_v: SamplerAddressMode::ClampToEdge,
        address_w: SamplerAddressMode::ClampToEdge,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: f32::MAX.to_bits(),
        border_color: uvr_gfx_core::SamplerBorderColor::TransparentBlack,
    }
}

#[test]
fn sampler_bindings_prefer_exact_matches_and_fall_back_to_sampler_pool() {
    let point = DescriptorResourceRef::Sampler(SamplerDesc {
        mag_filter: SamplerFilter::Nearest,
        min_filter: SamplerFilter::Nearest,
        ..default_sampler_desc()
    });
    let wrap = DescriptorResourceRef::Sampler(SamplerDesc {
        address_u: SamplerAddressMode::Repeat,
        address_v: SamplerAddressMode::Repeat,
        ..default_sampler_desc()
    });
    let bundle = [
        spec(2, 0, DescriptorBindingKind::Sampler),
        spec(2, 1, DescriptorBindingKind::Sampler),
        spec(2, 3, DescriptorBindingKind::Sampler),
    ];
    let writes = [write(2, 1, point), write(2, 0, wrap)];
    assert_eq!(
        resolve_all(&bundle, &writes),
        vec![
            expected(2, 0, DescriptorBindingKind::Sampler, wrap),
            expected(2, 1, DescriptorBindingKind::Sampler, point),
            expected(2, 3, DescriptorBindingKind::Sampler, point),
        ]
    );
    assert_eq!(
        resolve_all(&bundle[..1], &[write(2, 0, image_ref(5))]),
        Vec::new()
    );
}

#[test]
fn fallback_image_cycling_skips_incompatible_view_kinds() {
    let handle_3d = image_handle(30);
    let img_3d = image_ref(30);
    let img_2d = image_ref(20);
    let bundle = [
        spec(1, 2, DescriptorBindingKind::SampledTexture),
        spec(1, 3, DescriptorBindingKind::SampledTexture),
    ];
    let writes = [write(1, 0, img_3d), write(1, 1, img_2d)];
    let resolved = resolve_descriptor_bindings(&bundle, &writes, |handle, _, _, view_kind, _| {
        let is_3d = handle == handle_3d;
        match view_kind {
            Some(ImageViewKind::Dim3D) => is_3d,
            Some(ImageViewKind::Dim2D) => !is_3d,
            _ => true,
        }
    });
    assert_eq!(
        resolved,
        vec![
            expected(1, 2, DescriptorBindingKind::SampledTexture, img_2d),
            expected(1, 3, DescriptorBindingKind::SampledTexture, img_2d),
        ]
    );
    let only_3d = resolve_descriptor_bindings(
        &bundle[..1],
        &[write(1, 0, img_3d)],
        |handle, _, _, view_kind, _| handle != handle_3d || view_kind == Some(ImageViewKind::Dim3D),
    );
    assert_eq!(only_3d, Vec::new());
}

#[test]
fn exact_image_matches_reject_incompatible_images_and_fall_back_or_omit() {
    let handle_3d = image_handle(30);
    let img_3d = image_ref(30);
    let img_2d = image_ref(20);
    let bundle = [spec(1, 0, DescriptorBindingKind::SampledTexture)];
    let compat = |handle: ImageHandle,
                  _: Option<uvr_gfx_core::ImageViewSpec>,
                  _: DescriptorBindingKind,
                  view_kind: Option<ImageViewKind>,
                  _: Option<ImageComponentType>| {
        handle != handle_3d || view_kind == Some(ImageViewKind::Dim3D)
    };
    let with_fallback =
        resolve_descriptor_bindings(&bundle, &[write(1, 0, img_3d), write(1, 1, img_2d)], compat);
    assert_eq!(
        with_fallback,
        vec![expected(
            1,
            0,
            DescriptorBindingKind::SampledTexture,
            img_2d
        )]
    );
    let without_fallback = resolve_descriptor_bindings(&bundle, &[write(1, 0, img_3d)], compat);
    assert_eq!(without_fallback, Vec::new());
}
