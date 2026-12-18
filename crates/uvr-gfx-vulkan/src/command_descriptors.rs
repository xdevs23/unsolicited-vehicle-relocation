// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    DescriptorBindingKind, DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef,
    ImageComponentType, ImageHandle,
};

use crate::command_record::RecordState;
use crate::error::VulkanError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedDescriptorBinding {
    pub set: u32,
    pub binding: u32,
    pub kind: DescriptorBindingKind,
    pub image_component_type: Option<ImageComponentType>,
    pub resource: DescriptorResourceRef,
}

const fn is_resource_compatible(
    kind: DescriptorBindingKind,
    resource: DescriptorResourceRef,
) -> bool {
    matches!(
        (kind, resource),
        (
            DescriptorBindingKind::UniformBuffer | DescriptorBindingKind::StorageBuffer,
            DescriptorResourceRef::Buffer { .. },
        ) | (
            DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture,
            DescriptorResourceRef::Image { .. },
        ) | (
            DescriptorBindingKind::Sampler,
            DescriptorResourceRef::Sampler(_),
        )
    )
}

const fn target_descriptor_image_layout(kind: DescriptorBindingKind) -> Option<vk::ImageLayout> {
    match kind {
        DescriptorBindingKind::SampledTexture => Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        DescriptorBindingKind::StorageTexture => Some(vk::ImageLayout::GENERAL),
        DescriptorBindingKind::UniformBuffer
        | DescriptorBindingKind::StorageBuffer
        | DescriptorBindingKind::Sampler => None,
    }
}

fn build_ordered_pool<F>(
    writes: &[DescriptorBindingWrite],
    claimed: &[bool],
    matches_write: F,
) -> Vec<DescriptorResourceRef>
where
    F: Fn(&DescriptorBindingWrite) -> bool,
{
    let mut unclaimed = Vec::new();
    let mut already_claimed = Vec::new();
    for (idx, write) in writes.iter().enumerate() {
        if !matches_write(write) {
            continue;
        }
        if claimed.get(idx).copied().unwrap_or(false) {
            already_claimed.push(write.resource);
        } else {
            unclaimed.push(write.resource);
        }
    }
    unclaimed.extend(already_claimed);
    unclaimed
}

fn next_cycled(
    pool: &[DescriptorResourceRef],
    cursor: &mut usize,
) -> Option<DescriptorResourceRef> {
    if pool.is_empty() {
        return None;
    }
    let idx = *cursor % pool.len();
    *cursor = cursor.wrapping_add(1);
    pool.get(idx).copied()
}

pub fn resolve_descriptor_bindings(
    bundle_bindings: &[DescriptorBindingSpec],
    writes: &[DescriptorBindingWrite],
) -> Vec<ResolvedDescriptorBinding> {
    let mut specs: Vec<DescriptorBindingSpec> = bundle_bindings.to_vec();
    specs.sort_by_key(|spec| (spec.set, spec.binding));
    specs.dedup_by_key(|spec| (spec.set, spec.binding));

    let mut claimed = vec![false; writes.len()];
    let mut assigned: Vec<Option<DescriptorResourceRef>> = vec![None; specs.len()];

    for (spec_idx, spec) in specs.iter().enumerate() {
        if let Some(write_idx) = writes.iter().rposition(|write| {
            write.set == spec.set
                && write.binding == spec.binding
                && is_resource_compatible(spec.kind, write.resource)
        }) {
            if let Some(slot) = assigned.get_mut(spec_idx) {
                *slot = Some(writes[write_idx].resource);
            }
            if let Some(flag) = claimed.get_mut(write_idx) {
                *flag = true;
            }
        }
    }

    let buffer_pool = build_ordered_pool(writes, &claimed, |write| {
        matches!(write.resource, DescriptorResourceRef::Buffer { .. })
    });
    let any_image_pool = build_ordered_pool(writes, &claimed, |write| {
        matches!(write.resource, DescriptorResourceRef::Image { .. })
    });
    let sampler_pool = build_ordered_pool(writes, &claimed, |write| {
        matches!(write.resource, DescriptorResourceRef::Sampler(_))
    });
    let mut per_set_image_pools: BTreeMap<u32, (Vec<DescriptorResourceRef>, usize)> =
        BTreeMap::new();
    let mut buffer_cursor = 0usize;
    let mut any_image_cursor = 0usize;
    let mut sampler_cursor = 0usize;

    let mut resolved = Vec::with_capacity(specs.len());
    for (spec, exact) in specs.into_iter().zip(assigned) {
        let resource = exact.or_else(|| match spec.kind {
            DescriptorBindingKind::UniformBuffer | DescriptorBindingKind::StorageBuffer => {
                next_cycled(&buffer_pool, &mut buffer_cursor)
            }
            DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture => {
                let (set_pool, set_cursor) =
                    per_set_image_pools.entry(spec.set).or_insert_with(|| {
                        (
                            build_ordered_pool(writes, &claimed, |write| {
                                write.set == spec.set
                                    && matches!(write.resource, DescriptorResourceRef::Image { .. })
                            }),
                            0,
                        )
                    });
                if set_pool.is_empty() {
                    next_cycled(&any_image_pool, &mut any_image_cursor)
                } else {
                    next_cycled(set_pool, set_cursor)
                }
            }
            DescriptorBindingKind::Sampler => next_cycled(&sampler_pool, &mut sampler_cursor),
        });
        if let Some(resource) = resource {
            resolved.push(ResolvedDescriptorBinding {
                set: spec.set,
                binding: spec.binding,
                kind: spec.kind,
                image_component_type: spec.image_component_type,
                resource,
            });
        }
    }
    resolved
}

pub fn accumulate_descriptor_image_layouts(
    resolved: &[ResolvedDescriptorBinding],
    skip_images: &[ImageHandle],
    desired: &mut Vec<(ImageHandle, vk::ImageLayout)>,
) {
    for entry in resolved {
        let DescriptorResourceRef::Image { image, .. } = entry.resource else {
            continue;
        };
        if skip_images.contains(&image) {
            continue;
        }
        let Some(layout) = target_descriptor_image_layout(entry.kind) else {
            continue;
        };
        if let Some((_, existing)) = desired.iter_mut().find(|(handle, _)| *handle == image) {
            if layout == vk::ImageLayout::GENERAL {
                *existing = vk::ImageLayout::GENERAL;
            }
        } else {
            desired.push((image, layout));
        }
    }
}

pub fn transition_resolved_descriptor_images(
    rec: &mut RecordState<'_>,
    resolved: &[ResolvedDescriptorBinding],
    skip_images: &[ImageHandle],
) -> Result<(), VulkanError> {
    let mut desired: Vec<(ImageHandle, vk::ImageLayout)> = Vec::new();
    accumulate_descriptor_image_layouts(resolved, skip_images, &mut desired);
    for (image, layout) in desired {
        rec.transition_image(image, layout)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_gfx_core::{
        BufferHandle, DescriptorBindingKind, DescriptorBindingSpec, DescriptorBindingWrite,
        DescriptorResourceRef, ImageComponentType, ImageHandle, PipelineStageMask,
        SamplerAddressMode, SamplerDesc, SamplerFilter,
    };

    use crate::command_descriptors::{ResolvedDescriptorBinding, resolve_descriptor_bindings};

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
        let Some(nz) = NonZeroU64::new(id) else {
            panic!("test image id must be non-zero");
        };
        DescriptorResourceRef::Image {
            image: ImageHandle::new(nz),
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

    fn spec(set: u32, binding: u32, kind: DescriptorBindingKind) -> DescriptorBindingSpec {
        DescriptorBindingSpec {
            set,
            binding,
            kind,
            count: 1,
            stages: PipelineStageMask::FRAGMENT,
            image_component_type: default_component(kind),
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
            resolve_descriptor_bindings(&bundle, &writes),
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
            resolve_descriptor_bindings(&sgpr_bundle, &sgpr_writes),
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
            resolve_descriptor_bindings(&cycle_bundle, &cycle_writes),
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
            resolve_descriptor_bindings(&texture_only_bundle, &[write(0, 0, b0)]),
            Vec::new()
        );

        let buffer_only_bundle = [
            spec(0, 0, DescriptorBindingKind::UniformBuffer),
            spec(0, 2, DescriptorBindingKind::StorageBuffer),
        ];
        assert_eq!(
            resolve_descriptor_bindings(&buffer_only_bundle, &[write(0, 0, img0)]),
            Vec::new()
        );

        let mixed_writes = [write(0, 0, img0), write(0, 1, b0)];
        assert_eq!(
            resolve_descriptor_bindings(&buffer_only_bundle[..1], &mixed_writes),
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
            resolve_descriptor_bindings(&bundle, &writes),
            vec![
                expected(2, 0, DescriptorBindingKind::Sampler, wrap),
                expected(2, 1, DescriptorBindingKind::Sampler, point),
                expected(2, 3, DescriptorBindingKind::Sampler, point),
            ]
        );
        assert_eq!(
            resolve_descriptor_bindings(&bundle[..1], &[write(2, 0, image_ref(5))]),
            Vec::new()
        );
    }
}
