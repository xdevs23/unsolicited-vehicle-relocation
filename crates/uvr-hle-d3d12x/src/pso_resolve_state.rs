// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{ContentDigest, DrawVariantKey, InlineSamplerBinding, PipelineHandle};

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

#[derive(Default)]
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

pub(crate) struct ResolvedPipelineEntry {
    pub(crate) key: (ContentDigest, DrawVariantKey),
    pub(crate) handle: PipelineHandle,
    pub(crate) descriptor_slots: Option<u32>,
    pub(crate) sampler_slots: Option<u32>,
    pub(crate) table_slot_limits: Option<Vec<(u32, u32)>>,
    pub(crate) sampler_table_slot_limits: Option<Vec<(u32, u32)>>,
    pub(crate) inline_samplers: Option<Vec<InlineSamplerBinding>>,
    pub(crate) uses_sampler_heap: bool,
    pub(crate) uses_global_va_table: bool,
    pub(crate) uses_buffer_stride_table: bool,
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
        dev.resolved_pipelines.extend([(entry.key, entry.handle)]);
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
        dev.pipeline_uses_sampler_heap
            .extend([(entry.handle, entry.uses_sampler_heap)]);
        dev.pipeline_uses_global_va_table
            .extend([(entry.handle, entry.uses_global_va_table)]);
        dev.pipeline_uses_buffer_stride_table
            .extend([(entry.handle, entry.uses_buffer_stride_table)]);
        if let Some(local_size) = entry.workgroup_size {
            dev.pipeline_workgroup_sizes
                .extend([(entry.handle, local_size)]);
        }
    }
}
