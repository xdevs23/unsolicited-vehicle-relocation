// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite,
    DescriptorResourceRef, ImageComponentType, ImageHandle, ImageViewKind, ImageViewSpec,
};

use crate::command_record::RecordState;
use crate::error::VulkanError;
use crate::image::ImageTable;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedDescriptorBinding {
    pub set: u32,
    pub binding: u32,
    pub kind: DescriptorBindingKind,
    pub image_component_type: Option<ImageComponentType>,
    pub image_view_kind: Option<ImageViewKind>,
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

fn next_cycled_matching(
    pool: &[DescriptorResourceRef],
    cursor: &mut usize,
    mut matches: impl FnMut(DescriptorResourceRef) -> bool,
) -> Option<DescriptorResourceRef> {
    let len = pool.len();
    if len == 0 {
        return None;
    }
    for step in 0..len {
        let idx = cursor.wrapping_add(step) % len;
        if let Some(&candidate) = pool.get(idx)
            && matches(candidate)
        {
            *cursor = idx.wrapping_add(1);
            return Some(candidate);
        }
    }
    None
}

fn next_cycled(
    pool: &[DescriptorResourceRef],
    cursor: &mut usize,
) -> Option<DescriptorResourceRef> {
    next_cycled_matching(pool, cursor, |_| true)
}

#[must_use]
pub fn is_image_binding_compatible(
    images: &ImageTable,
    image: ImageHandle,
    view: Option<ImageViewSpec>,
    kind: DescriptorBindingKind,
    expected_view_kind: Option<ImageViewKind>,
    expected_component: Option<ImageComponentType>,
) -> bool {
    images.get(image).is_ok_and(|img| {
        img.supports_descriptor_view(image, kind, view, expected_view_kind, expected_component)
    })
}

pub fn resolve_descriptor_bindings_for_images(
    bundle_bindings: &[DescriptorBindingSpec],
    writes: &[DescriptorBindingWrite],
    images: &ImageTable,
) -> Vec<ResolvedDescriptorBinding> {
    resolve_descriptor_bindings(
        bundle_bindings,
        writes,
        |image, view, kind, view_kind, component| {
            is_image_binding_compatible(images, image, view, kind, view_kind, component)
        },
    )
}

pub fn resolve_descriptor_bindings_for_images_checked(
    bundle_bindings: &[DescriptorBindingSpec],
    writes: &[DescriptorBindingWrite],
    images: &mut ImageTable,
) -> Vec<ResolvedDescriptorBinding> {
    let mut storage_rejected = false;
    let resolved = resolve_descriptor_bindings(
        bundle_bindings,
        writes,
        |image, view, kind, view_kind, component| {
            let compatible =
                is_image_binding_compatible(images, image, view, kind, view_kind, component);
            if !compatible && kind == DescriptorBindingKind::StorageTexture {
                storage_rejected = true;
            }
            compatible
        },
    );
    if storage_rejected {
        images.note_dropped_storage_bindings(bundle_bindings, writes, &resolved);
    }
    resolved
}

pub fn resolve_descriptor_bindings(
    bundle_bindings: &[DescriptorBindingSpec],
    writes: &[DescriptorBindingWrite],
    mut image_compatible: impl FnMut(
        ImageHandle,
        Option<ImageViewSpec>,
        DescriptorBindingKind,
        Option<ImageViewKind>,
        Option<ImageComponentType>,
    ) -> bool,
) -> Vec<ResolvedDescriptorBinding> {
    let mut specs: Vec<DescriptorBindingSpec> = bundle_bindings
        .iter()
        .copied()
        .filter(|spec| spec.shape == DescriptorBindingShape::Fixed)
        .collect();
    specs.sort_by_key(|spec| (spec.set, spec.binding));
    specs.dedup_by_key(|spec| (spec.set, spec.binding));

    let mut claimed = vec![false; writes.len()];
    let mut assigned: Vec<Option<DescriptorResourceRef>> = vec![None; specs.len()];

    let mut resource_matches_spec =
        |spec: &DescriptorBindingSpec, resource: DescriptorResourceRef| {
            if !is_resource_compatible(spec.kind, resource) {
                return false;
            }
            match resource {
                DescriptorResourceRef::Image { image, view } => image_compatible(
                    image,
                    view,
                    spec.kind,
                    spec.image_view_kind,
                    spec.image_component_type,
                ),
                DescriptorResourceRef::Buffer { .. } | DescriptorResourceRef::Sampler(_) => true,
            }
        };

    for (spec_idx, spec) in specs.iter().enumerate() {
        if let Some(write_idx) = writes.iter().rposition(|write| {
            write.set == spec.set
                && write.binding == spec.binding
                && resource_matches_spec(spec, write.resource)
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
                let mut matches_spec =
                    |resource: DescriptorResourceRef| resource_matches_spec(&spec, resource);
                next_cycled_matching(set_pool, set_cursor, &mut matches_spec).or_else(|| {
                    next_cycled_matching(&any_image_pool, &mut any_image_cursor, matches_spec)
                })
            }
            DescriptorBindingKind::Sampler => next_cycled(&sampler_pool, &mut sampler_cursor),
        });
        if let Some(resource) = resource {
            resolved.push(ResolvedDescriptorBinding {
                set: spec.set,
                binding: spec.binding,
                kind: spec.kind,
                image_component_type: spec.image_component_type,
                image_view_kind: spec.image_view_kind,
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
#[forbid(unsafe_code)]
#[path = "command_descriptors_tests.rs"]
mod tests;
