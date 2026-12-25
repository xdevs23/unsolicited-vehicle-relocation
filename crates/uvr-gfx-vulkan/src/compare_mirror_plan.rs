// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorBindingKind, DescriptorBindingShape, DescriptorResourceRef,
    ImageComponentType, ImageHandle, ImageSubresourceRange, ImageViewSpec, PipelineHandle,
    RecordedGpuOp,
};

use crate::image::{ImageRecord, ImageTable};
use crate::image_export::{compare_mirror_pixel_format, compare_mirror_source_format};
use crate::image_views_custom::resolve_subresource_range;
use crate::pipeline_table::PipelineTable;

type BindingSlot = (u32, u32);

pub(crate) struct CompareMirrorState {
    pub(crate) mirror: ImageHandle,
    synced_subresource_versions: HashMap<(u32, u32), u64>,
}

impl CompareMirrorState {
    #[must_use]
    pub(crate) fn new(mirror: ImageHandle) -> Self {
        Self {
            mirror,
            synced_subresource_versions: HashMap::new(),
        }
    }

    #[must_use]
    pub(crate) fn synced_version(&self, mip: u32, layer: u32) -> Option<u64> {
        self.synced_subresource_versions.get(&(mip, layer)).copied()
    }

    pub(crate) fn mark_synced(&mut self, range: ImageSubresourceRange, version: u64) {
        for mip in range.base_mip..range.base_mip + range.mip_count {
            for layer in range.base_layer..range.base_layer + range.layer_count {
                self.synced_subresource_versions
                    .extend([((mip, layer), version)]);
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct CompareMirrorCommit {
    version_bumps: HashMap<ImageHandle, u64>,
    synced_ranges: Vec<(ImageHandle, ImageSubresourceRange, u64)>,
}

impl CompareMirrorCommit {
    pub(crate) fn apply(self, images: &mut ImageTable) {
        for (handle, version) in self.version_bumps {
            if let Ok(record) = images.get_mut(handle) {
                record.content_version = record.content_version.max(version);
            }
        }
        for (handle, range, version) in self.synced_ranges {
            if let Ok(record) = images.get_mut(handle)
                && let Some(state) = record.compare_mirror.as_mut()
            {
                state.mark_synced(range, version);
            }
        }
    }
}

#[derive(Default)]
struct PipelineImageSlots {
    compared: Vec<BindingSlot>,
    storage: Vec<BindingSlot>,
    heap_storage: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ComparedView {
    pub(super) write_index: usize,
    pub(super) image: ImageHandle,
    pub(super) range: ImageSubresourceRange,
}

pub(super) struct ComparedBind {
    pub(super) op_index: usize,
    pub(super) views: Vec<ComparedView>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct MirrorRefresh {
    pub(super) before_op: usize,
    pub(super) image: ImageHandle,
    pub(super) range: ImageSubresourceRange,
    pub(super) version: u64,
}

pub(super) struct MirrorPlan {
    pub(super) binds: Vec<ComparedBind>,
    pub(super) mirrored_targets: HashSet<ImageHandle>,
    pub(super) refreshes: Vec<MirrorRefresh>,
    pub(super) commit: CompareMirrorCommit,
}

fn needs_mirror(record: &ImageRecord) -> bool {
    record.aspect == vk::ImageAspectFlags::COLOR
        && record.image_type == vk::ImageType::TYPE_2D
        && record.samples == vk::SampleCountFlags::TYPE_1
        && record.usage.contains(vk::ImageUsageFlags::SAMPLED)
        && compare_mirror_source_format(record.vk_format).is_some()
        && compare_mirror_pixel_format(record.vk_format).is_some()
}

fn resolve_view_range(
    images: &ImageTable,
    image: ImageHandle,
    view: Option<ImageViewSpec>,
) -> Option<ImageSubresourceRange> {
    let record = images.get(image).ok().filter(|r| needs_mirror(r))?;
    let requested = view.map_or(
        ImageSubresourceRange {
            base_mip: 0,
            mip_count: 0,
            base_layer: 0,
            layer_count: 0,
        },
        |spec| ImageSubresourceRange {
            base_mip: spec.base_mip,
            mip_count: spec.mip_count,
            base_layer: spec.base_layer,
            layer_count: spec.layer_count,
        },
    );
    resolve_subresource_range(image, record.mip_levels, record.array_layers, requested).ok()
}

fn pipeline_image_slots(pipelines: &PipelineTable, pipeline: PipelineHandle) -> PipelineImageSlots {
    let Ok(bundle) = pipelines.lookup_pipeline_bundle(pipeline) else {
        return PipelineImageSlots::default();
    };
    let mut out = PipelineImageSlots::default();
    for spec in &bundle.bindings {
        match spec.kind {
            DescriptorBindingKind::SampledTexture
                if spec.image_component_type == Some(ImageComponentType::DepthCompare)
                    && matches!(spec.shape, DescriptorBindingShape::Fixed) =>
            {
                out.compared.push((spec.set, spec.binding));
            }
            DescriptorBindingKind::StorageTexture => match spec.shape {
                DescriptorBindingShape::Fixed => out.storage.push((spec.set, spec.binding)),
                DescriptorBindingShape::VariableUpdateAfterBind { .. } => {
                    out.heap_storage = true;
                }
            },
            _ => {}
        }
    }
    out
}

fn compared_views(
    images: &ImageTable,
    slots: &PipelineImageSlots,
    bind: &BindDescriptorsOp,
) -> Vec<ComparedView> {
    if slots.compared.is_empty() {
        return Vec::new();
    }
    bind.writes
        .iter()
        .enumerate()
        .filter(|(_, write)| slots.compared.contains(&(write.set, write.binding)))
        .filter_map(|(write_index, write)| {
            let DescriptorResourceRef::Image { image, view } = write.resource else {
                return None;
            };
            let range = resolve_view_range(images, image, view)?;
            Some(ComparedView {
                write_index,
                image,
                range,
            })
        })
        .collect()
}

struct PlanTracker<'a> {
    images: &'a ImageTable,
    tracked: HashSet<ImageHandle>,
    versions: HashMap<ImageHandle, u64>,
    pass_entry_versions: HashMap<ImageHandle, u64>,
    synced: HashMap<(ImageHandle, u32, u32), u64>,
    version_bumps: HashMap<ImageHandle, u64>,
}

impl<'a> PlanTracker<'a> {
    fn new(images: &'a ImageTable, tracked: HashSet<ImageHandle>) -> Self {
        Self {
            images,
            tracked,
            versions: HashMap::new(),
            pass_entry_versions: HashMap::new(),
            synced: HashMap::new(),
            version_bumps: HashMap::new(),
        }
    }

    fn clear_pass_entry_versions(&mut self) {
        self.pass_entry_versions.clear();
    }

    fn current_version(&mut self, image: ImageHandle) -> u64 {
        *self.versions.entry(image).or_insert_with(|| {
            self.images
                .get(image)
                .map_or(1, |record| record.content_version)
        })
    }

    fn version_for_refresh(&mut self, image: ImageHandle, before_open_pass: bool) -> u64 {
        if before_open_pass && let Some(&entry_ver) = self.pass_entry_versions.get(&image) {
            return entry_ver;
        }
        self.current_version(image)
    }

    fn bump(&mut self, image: ImageHandle, in_pass: bool) {
        if !self.tracked.contains(&image) {
            return;
        }
        let prev = self.current_version(image);
        if in_pass && !self.pass_entry_versions.contains_key(&image) {
            self.pass_entry_versions.extend([(image, prev)]);
        }
        let next = prev.saturating_add(1);
        self.versions.extend([(image, next)]);
        self.version_bumps.extend([(image, next)]);
    }

    fn is_range_fresh(
        &mut self,
        image: ImageHandle,
        range: ImageSubresourceRange,
        ver: u64,
    ) -> bool {
        let state = self
            .images
            .get(image)
            .ok()
            .and_then(|record| record.compare_mirror.as_ref());
        for mip in range.base_mip..range.base_mip + range.mip_count {
            for layer in range.base_layer..range.base_layer + range.layer_count {
                let known = *self.synced.entry((image, mip, layer)).or_insert_with(|| {
                    state
                        .and_then(|s| s.synced_version(mip, layer))
                        .unwrap_or(0)
                });
                if known != ver {
                    return false;
                }
            }
        }
        true
    }

    fn mark_range_synced(&mut self, image: ImageHandle, range: ImageSubresourceRange, ver: u64) {
        for mip in range.base_mip..range.base_mip + range.mip_count {
            for layer in range.base_layer..range.base_layer + range.layer_count {
                self.synced.extend([((image, mip, layer), ver)]);
            }
        }
    }
}

fn collect_tracked_sources(
    images: &ImageTable,
    pipelines: &PipelineTable,
    ops: &[RecordedGpuOp],
) -> (
    HashSet<ImageHandle>,
    HashMap<PipelineHandle, PipelineImageSlots>,
) {
    let mut tracked: HashSet<ImageHandle> = images.mirrored_sources().copied().collect();
    let mut slots: HashMap<PipelineHandle, PipelineImageSlots> = HashMap::new();
    for op in ops {
        let RecordedGpuOp::BindDescriptors(bind) = op else {
            continue;
        };
        let pslots = slots
            .entry(bind.pipeline)
            .or_insert_with(|| pipeline_image_slots(pipelines, bind.pipeline));
        for view in compared_views(images, pslots, bind) {
            tracked.extend([view.image]);
        }
    }
    (tracked, slots)
}

fn note_pass_attachments(op: &RecordedGpuOp, out: &mut Vec<ImageHandle>) {
    match op {
        RecordedGpuOp::BeginRendering(pass) => {
            out.extend(pass.color_attachments.iter().flatten().copied());
            if let Some(depth) = pass.depth_stencil {
                out.push(depth);
            }
        }
        RecordedGpuOp::BeginRenderingSubresource(pass) => {
            out.extend(
                pass.color_attachments
                    .iter()
                    .flatten()
                    .map(|attachment| attachment.image),
            );
            if let Some(depth) = pass.depth_stencil {
                out.push(depth.image);
            }
        }
        _ => {}
    }
}

fn note_op_writes(
    images: &ImageTable,
    slots: &HashMap<PipelineHandle, PipelineImageSlots>,
    op: &RecordedGpuOp,
    in_pass: bool,
    tracker: &mut PlanTracker<'_>,
) {
    match op {
        RecordedGpuOp::CopyBufferToImage(copy) => tracker.bump(copy.image, in_pass),
        RecordedGpuOp::CopyImage(copy) => tracker.bump(copy.dst, in_pass),
        RecordedGpuOp::ResolveImage(resolve) => tracker.bump(resolve.dst_image, in_pass),
        RecordedGpuOp::ExportImage(export) => tracker.bump(export.dst, in_pass),
        RecordedGpuOp::ClearColorImage(clear) => tracker.bump(clear.image, in_pass),
        RecordedGpuOp::ClearColorSubresource(clear) => tracker.bump(clear.clear.image, in_pass),
        RecordedGpuOp::ClearDepthStencilImage(clear) => tracker.bump(clear.image, in_pass),
        RecordedGpuOp::ClearDepthStencilSubresource(clear) => {
            tracker.bump(clear.clear.image, in_pass);
        }
        RecordedGpuOp::BindDescriptors(bind) => {
            if let Some(pslots) = slots.get(&bind.pipeline) {
                for write in &bind.writes {
                    if let DescriptorResourceRef::Image { image, .. } = write.resource
                        && pslots.storage.contains(&(write.set, write.binding))
                    {
                        tracker.bump(image, in_pass);
                    }
                }
            }
            if bind.resource_heap.is_some()
                && slots.get(&bind.pipeline).is_some_and(|s| s.heap_storage)
            {
                let heap_written: Vec<ImageHandle> = tracker
                    .tracked
                    .iter()
                    .copied()
                    .filter(|&image| {
                        images
                            .get(image)
                            .is_ok_and(|record| record.resource_heap_storage_refs > 0)
                    })
                    .collect();
                for image in heap_written {
                    tracker.bump(image, in_pass);
                }
            }
        }
        _ => {}
    }
}

fn refresh_before_op(
    ops: &[RecordedGpuOp],
    bind: &BindDescriptorsOp,
    op_index: usize,
    open_pass: Option<usize>,
) -> usize {
    if bind.is_compute {
        let mut before = op_index;
        while before > 0
            && matches!(
                ops[before - 1],
                RecordedGpuOp::BindComputePipeline(_) | RecordedGpuOp::PushConstants(_)
            )
        {
            before -= 1;
        }
        before
    } else {
        open_pass.unwrap_or(op_index)
    }
}

pub(super) fn plan_mirror_work(
    images: &ImageTable,
    pipelines: &PipelineTable,
    ops: &[RecordedGpuOp],
) -> MirrorPlan {
    let (tracked, slots) = collect_tracked_sources(images, pipelines, ops);
    if tracked.is_empty() {
        return MirrorPlan {
            binds: Vec::new(),
            mirrored_targets: HashSet::new(),
            refreshes: Vec::new(),
            commit: CompareMirrorCommit::default(),
        };
    }
    let mut state = PlanTracker::new(images, tracked);
    let mut binds = Vec::new();
    let mut mirrored_targets = HashSet::new();
    let mut refreshes = Vec::new();
    let mut open_pass = None;
    let mut pass_attachments = Vec::new();

    for (op_index, op) in ops.iter().enumerate() {
        match op {
            RecordedGpuOp::BeginRendering(_) | RecordedGpuOp::BeginRenderingSubresource(_) => {
                for attachment in pass_attachments.drain(..) {
                    state.bump(attachment, false);
                }
                state.clear_pass_entry_versions();
                open_pass = Some(op_index);
                note_pass_attachments(op, &mut pass_attachments);
            }
            RecordedGpuOp::EndRendering => {
                open_pass = None;
                state.clear_pass_entry_versions();
                for attachment in pass_attachments.drain(..) {
                    state.bump(attachment, false);
                }
            }
            RecordedGpuOp::BindDescriptors(bind) => {
                let fixed_views = slots
                    .get(&bind.pipeline)
                    .map_or_else(Vec::new, |s| compared_views(images, s, bind));
                let before_op = refresh_before_op(ops, bind, op_index, open_pass);
                let before_open_pass = open_pass.is_some() && !bind.is_compute;
                for view in &fixed_views {
                    mirrored_targets.extend([view.image]);
                    let version = state.version_for_refresh(view.image, before_open_pass);
                    if !state.is_range_fresh(view.image, view.range, version) {
                        refreshes.push(MirrorRefresh {
                            before_op,
                            image: view.image,
                            range: view.range,
                            version,
                        });
                        state.mark_range_synced(view.image, view.range, version);
                    }
                }
                if !fixed_views.is_empty() {
                    binds.push(ComparedBind {
                        op_index,
                        views: fixed_views,
                    });
                }
                note_op_writes(images, &slots, op, open_pass.is_some(), &mut state);
            }
            _ => note_op_writes(images, &slots, op, open_pass.is_some(), &mut state),
        }
    }
    for attachment in pass_attachments.drain(..) {
        state.bump(attachment, false);
    }
    refreshes.sort_by_key(|refresh| refresh.before_op);
    let synced_ranges = refreshes
        .iter()
        .map(|r| (r.image, r.range, r.version))
        .collect();
    MirrorPlan {
        binds,
        mirrored_targets,
        refreshes,
        commit: CompareMirrorCommit {
            version_bumps: state.version_bumps,
            synced_ranges,
        },
    }
}
