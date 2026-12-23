// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BufferHandle, ComponentSwizzle, DescriptorBindingKind, DescriptorBindingShape,
    DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef, ImageComponentType,
    ImageHandle, ImageViewKind, ImageViewSpec, PipelineStageMask, PixelFormat, SamplerAddressMode,
    SamplerDesc, SamplerFilter,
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
fn unmatched_buffer_slots_cycle_while_unmatched_image_slots_stay_unbound() {
    let b0 = buffer_ref(1, 0, 256);
    let b1 = buffer_ref(2, 128, 512);
    let img0 = image_ref(10);
    let img1 = image_ref(11);

    let bundle = [
        spec(0, 0, DescriptorBindingKind::UniformBuffer),
        spec(0, 2, DescriptorBindingKind::UniformBuffer),
        spec(0, 3, DescriptorBindingKind::StorageBuffer),
        spec(1, 0, DescriptorBindingKind::SampledTexture),
        spec(1, 1, DescriptorBindingKind::SampledTexture),
        spec(3, 0, DescriptorBindingKind::StorageTexture),
        spec(3, 1, DescriptorBindingKind::StorageTexture),
    ];
    let writes = [
        write(0, 0, b0),
        write(0, 1, b1),
        write(1, 0, img0),
        write(3, 1, img1),
    ];
    assert_eq!(
        resolve_all(&bundle, &writes),
        vec![
            expected(0, 0, DescriptorBindingKind::UniformBuffer, b0),
            expected(0, 2, DescriptorBindingKind::UniformBuffer, b1),
            expected(0, 3, DescriptorBindingKind::StorageBuffer, b0),
            expected(1, 0, DescriptorBindingKind::SampledTexture, img0),
            expected(3, 1, DescriptorBindingKind::StorageTexture, img1),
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
fn incompatible_exact_image_is_omitted_even_when_a_sibling_binding_is_compatible() {
    let handle_3d = image_handle(30);
    let img_3d = image_ref(30);
    let img_2d = image_ref(20);
    for (set, kind) in [
        (1, DescriptorBindingKind::SampledTexture),
        (3, DescriptorBindingKind::StorageTexture),
    ] {
        let bundle = [spec(set, 0, kind), spec(set, 1, kind)];
        let writes = [write(set, 0, img_3d), write(set, 1, img_2d)];
        let resolved =
            resolve_descriptor_bindings(&bundle, &writes, |handle, _, _, view_kind, _| {
                handle != handle_3d || view_kind == Some(ImageViewKind::Dim3D)
            });
        assert_eq!(resolved, vec![expected(set, 1, kind, img_2d)]);
    }
}

#[test]
fn rejected_narrow_storage_view_does_not_alias_the_image_of_another_storage_binding() {
    const MATERIAL_ID_BINDING: u32 = 5;
    const REJECTED_FLAGS_BINDING: u32 = 10;
    let view_of = |format: PixelFormat| ImageViewSpec {
        format,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 0,
        view_kind: Some(ImageViewKind::Dim2D),
    };
    let outputs = [
        (MATERIAL_ID_BINDING, PixelFormat::R16Unorm),
        (6, PixelFormat::R16Uint),
        (7, PixelFormat::R16Uint),
        (8, PixelFormat::R16Uint),
        (9, PixelFormat::R16Uint),
        (REJECTED_FLAGS_BINDING, PixelFormat::R8Uint),
    ];
    let bundle = outputs.map(|(binding, _)| DescriptorBindingSpec {
        image_component_type: Some(ImageComponentType::Uint),
        ..spec(3, binding, DescriptorBindingKind::StorageTexture)
    });
    let writes = outputs.map(|(binding, format)| {
        write(
            3,
            binding,
            DescriptorResourceRef::Image {
                image: image_handle(u64::from(binding)),
                view: Some(view_of(format)),
            },
        )
    });
    let resolved = resolve_descriptor_bindings(&bundle, &writes, |_, view, _, _, _| {
        view.is_some_and(|spec| spec.format != PixelFormat::R8Uint)
    });
    let bound: Vec<(u32, DescriptorResourceRef)> = resolved
        .iter()
        .map(|entry| (entry.binding, entry.resource))
        .collect();
    let compatible: Vec<(u32, DescriptorResourceRef)> = writes
        .iter()
        .filter(|entry| entry.binding != REJECTED_FLAGS_BINDING)
        .map(|entry| (entry.binding, entry.resource))
        .collect();
    assert_eq!(bound, compatible);
}
