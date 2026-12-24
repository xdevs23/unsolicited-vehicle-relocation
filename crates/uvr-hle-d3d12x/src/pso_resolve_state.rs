// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, DepthStencilFlags, DrawVariantKey, InlineSamplerBinding,
    PipelineDepthStencilSummary, PipelineHandle, PipelineResolver,
};

use crate::state::ObjectTables;

fn draw_variant_digest(pipeline_digest: ContentDigest, variant: &DrawVariantKey) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    let (topo_kind, topo_count) = variant.primitive_topology.tag();
    let mut h = hasher.update(b"uvr-pending-draw-v1");
    h = h.update(pipeline_digest.as_bytes());
    h = h.update(&[topo_kind, topo_count]);
    h = h.update(&variant.index_format.tag().to_le_bytes());
    h = h.update(&variant.bound_dsv_format.tag().to_le_bytes());
    let stride_len = u64::try_from(variant.vertex_strides.len()).unwrap_or(u64::MAX);
    h = h.update(&stride_len.to_le_bytes());
    for &stride in &variant.vertex_strides {
        h = h.update(&stride.to_le_bytes());
    }
    let rtv_len = u64::try_from(variant.bound_rtv_formats.len()).unwrap_or(u64::MAX);
    h = h.update(&rtv_len.to_le_bytes());
    for &fmt in &variant.bound_rtv_formats {
        h = h.update(&fmt.tag().to_le_bytes());
    }
    ContentDigest::from_bytes(*h.finalize().as_bytes())
}

#[derive(Clone, Default)]
pub(crate) struct PendingAsyncPipelines {
    entries: BTreeMap<ContentDigest, ContentDigest>,
}

impl PendingAsyncPipelines {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn insert(
        &mut self,
        pipeline_digest: ContentDigest,
        variant: &DrawVariantKey,
        job_key: ContentDigest,
    ) {
        let key = draw_variant_digest(pipeline_digest, variant);
        self.entries.extend([(key, job_key)]);
    }

    #[must_use]
    pub(crate) fn job_key(
        &self,
        pipeline_digest: ContentDigest,
        variant: &DrawVariantKey,
    ) -> Option<ContentDigest> {
        if self.is_empty() {
            return None;
        }
        let key = draw_variant_digest(pipeline_digest, variant);
        self.entries.get(&key).copied()
    }

    #[must_use]
    pub(crate) fn contains(
        &self,
        pipeline_digest: ContentDigest,
        variant: &DrawVariantKey,
    ) -> bool {
        self.job_key(pipeline_digest, variant).is_some()
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ResolvedPipelineUsage(u16);

impl ResolvedPipelineUsage {
    const SAMPLER_HEAP: u16 = 1 << 0;
    const RESOURCE_HEAP: u16 = 1 << 1;
    const GLOBAL_VA_TABLE: u16 = 1 << 2;
    const BUFFER_STRIDE_TABLE: u16 = 1 << 3;
    const DEPTH_WRITE: u16 = 1 << 4;
    const RESOURCE_HEAP_SAMPLED_IMAGES: u16 = 1 << 5;
    const RESOURCE_HEAP_STORAGE_IMAGES: u16 = 1 << 6;
    const STENCIL_READ: u16 = 1 << 7;
    const STENCIL_WRITE: u16 = 1 << 8;
    const HEAP_GUEST_ADDRESS: u16 = 1 << 9;

    #[must_use]
    pub(crate) fn from_resolver(resolver: &dyn PipelineResolver, handle: PipelineHandle) -> Self {
        let mut bits = 0u16;
        if resolver.pipeline_uses_sampler_heap(handle) {
            bits |= Self::SAMPLER_HEAP;
        }
        if resolver.pipeline_uses_resource_heap(handle) {
            bits |= Self::RESOURCE_HEAP;
        }
        if resolver.pipeline_uses_resource_heap_sampled_images(handle) {
            bits |= Self::RESOURCE_HEAP_SAMPLED_IMAGES;
        }
        if resolver.pipeline_uses_resource_heap_storage_images(handle) {
            bits |= Self::RESOURCE_HEAP_STORAGE_IMAGES;
        }
        if resolver.pipeline_uses_global_va_table(handle) {
            bits |= Self::GLOBAL_VA_TABLE;
        }
        if resolver.pipeline_uses_heap_guest_address(handle) {
            bits |= Self::HEAP_GUEST_ADDRESS;
        }
        if resolver.pipeline_uses_buffer_stride_table(handle) {
            bits |= Self::BUFFER_STRIDE_TABLE;
        }
        Self(bits)
    }

    #[must_use]
    pub(crate) fn with_depth_stencil_writes(self, ds: &PipelineDepthStencilSummary) -> Self {
        let mut bits = self.0;
        let depth_writing = DepthStencilFlags::DEPTH_ENABLE | DepthStencilFlags::DEPTH_WRITE_ALL;
        if ds.flags.contains(depth_writing) {
            bits |= Self::DEPTH_WRITE;
        }
        if ds.flags.contains(DepthStencilFlags::STENCIL_ENABLE) {
            bits |= Self::STENCIL_READ;
            if ds.stencil_write_mask != 0 {
                bits |= Self::STENCIL_WRITE;
            }
        }
        Self(bits)
    }

    #[must_use]
    const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }
}

pub(crate) struct ResolvedPipelineEntry {
    pub(crate) key: (ContentDigest, DrawVariantKey),
    pub(crate) handle: PipelineHandle,
    pub(crate) descriptor_slots: Option<u32>,
    pub(crate) sampler_slots: Option<u32>,
    pub(crate) table_slot_limits: Option<Vec<(u32, u32)>>,
    pub(crate) sampler_table_slot_limits: Option<Vec<(u32, u32)>>,
    pub(crate) inline_samplers: Option<Vec<InlineSamplerBinding>>,
    pub(crate) sampled_image_bindings: Vec<u32>,
    pub(crate) storage_image_bindings: Vec<u32>,
    pub(crate) usage: ResolvedPipelineUsage,
    pub(crate) workgroup_size: Option<[u32; 3]>,
}

pub(crate) fn apply_resolved_pipelines_on_tables(
    tables: &mut ObjectTables,
    dev_handle: u64,
    entries: Vec<ResolvedPipelineEntry>,
) {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    for entry in entries {
        let uses_resource_heap = entry.usage.has(ResolvedPipelineUsage::RESOURCE_HEAP);
        let (digest, variant) = entry.key;
        if uses_resource_heap {
            let variants = dev.resource_heap_variants.entry(digest).or_default();
            if !variants.iter().any(|existing| existing == &variant) {
                variants.push(variant.clone());
            }
        } else if let Some(variants) = dev.resource_heap_variants.get_mut(&digest) {
            variants.retain(|existing| existing != &variant);
            if variants.is_empty() && dev.resource_heap_variants.remove(&digest).is_some() {}
        }
        dev.resolved_pipelines
            .extend([((digest, variant), entry.handle)]);
        if let Some(descriptor_slots) = entry.descriptor_slots {
            dev.pipeline_descriptor_slots
                .extend([(entry.handle, descriptor_slots)]);
        }
        if let Some(sampler_slots) = entry.sampler_slots {
            dev.pipeline_sampler_slots
                .extend([(entry.handle, sampler_slots)]);
        }
        if let Some(table_slot_limits) = entry.table_slot_limits {
            dev.pipeline_table_slot_limits
                .extend([(entry.handle, table_slot_limits)]);
        }
        if let Some(sampler_table_slot_limits) = entry.sampler_table_slot_limits {
            dev.pipeline_sampler_table_slot_limits
                .extend([(entry.handle, sampler_table_slot_limits)]);
        }
        if let Some(inline_samplers) = entry.inline_samplers
            && !inline_samplers.is_empty()
        {
            dev.pipeline_inline_samplers
                .extend([(entry.handle, inline_samplers)]);
        }
        if !entry.sampled_image_bindings.is_empty() {
            dev.pipeline_sampled_image_bindings
                .extend([(entry.handle, Arc::from(entry.sampled_image_bindings))]);
        }
        if !entry.storage_image_bindings.is_empty() {
            dev.pipeline_storage_image_bindings
                .extend([(entry.handle, Arc::from(entry.storage_image_bindings))]);
        }
        dev.pipeline_uses_sampler_heap.extend([(
            entry.handle,
            entry.usage.has(ResolvedPipelineUsage::SAMPLER_HEAP),
        )]);
        dev.pipeline_uses_resource_heap
            .extend([(entry.handle, uses_resource_heap)]);
        dev.pipeline_uses_resource_heap_sampled_images.extend([(
            entry.handle,
            entry
                .usage
                .has(ResolvedPipelineUsage::RESOURCE_HEAP_SAMPLED_IMAGES),
        )]);
        dev.pipeline_uses_resource_heap_storage_images.extend([(
            entry.handle,
            entry
                .usage
                .has(ResolvedPipelineUsage::RESOURCE_HEAP_STORAGE_IMAGES),
        )]);
        dev.pipeline_uses_global_va_table.extend([(
            entry.handle,
            entry.usage.has(ResolvedPipelineUsage::GLOBAL_VA_TABLE),
        )]);
        dev.pipeline_uses_heap_guest_address.extend([(
            entry.handle,
            entry.usage.has(ResolvedPipelineUsage::HEAP_GUEST_ADDRESS),
        )]);
        dev.pipeline_uses_buffer_stride_table.extend([(
            entry.handle,
            entry.usage.has(ResolvedPipelineUsage::BUFFER_STRIDE_TABLE),
        )]);
        dev.pipeline_writes_depth.extend([(
            entry.handle,
            entry.usage.has(ResolvedPipelineUsage::DEPTH_WRITE),
        )]);
        dev.pipeline_reads_stencil.extend([(
            entry.handle,
            entry.usage.has(ResolvedPipelineUsage::STENCIL_READ),
        )]);
        dev.pipeline_writes_stencil.extend([(
            entry.handle,
            entry.usage.has(ResolvedPipelineUsage::STENCIL_WRITE),
        )]);
        if let Some(local_size) = entry.workgroup_size {
            dev.pipeline_workgroup_sizes
                .extend([(entry.handle, local_size)]);
        }
    }
}
