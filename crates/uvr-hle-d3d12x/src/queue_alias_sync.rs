// SPDX-License-Identifier: MIT

#[path = "queue_alias_heap.rs"]
mod heap;
#[path = "queue_stencil_sync.rs"]
mod stencil;
#[path = "queue_alias_undo.rs"]
mod undo;

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorResourceRef, ExportImageOp, ImageHandle, ImageSubresourceRange,
    PipelineHandle, RecordedGpuOp, ResourceHeapSetHandle, STORAGE_IMAGE_SET,
};

use self::heap::{HeapPairedImages, HeapScopeAccess, collect_heap_images};
use self::stencil::insert_stencil_exports;
pub(crate) use self::undo::{AliasPlanUndo, undo_alias_plan};

use crate::depth_color_alias::{AliasGroupKey, DepthColorAliasTracker};
use crate::state::{DeviceState, ObjectTables};

pub(crate) const WHOLE_IMAGE: ImageSubresourceRange = ImageSubresourceRange {
    base_mip: 0,
    mip_count: 0,
    base_layer: 0,
    layer_count: 0,
};

const FIRST_MIP: ImageSubresourceRange = ImageSubresourceRange {
    mip_count: 1,
    ..WHOLE_IMAGE
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AliasAccess {
    Read,
    ReadWrite,
    Overwrite,
}

#[derive(Default)]
struct AliasScope {
    accesses: Vec<(ImageHandle, AliasAccess)>,
    heaps: Vec<HeapScopeAccess>,
}

#[derive(Default)]
pub(crate) struct AliasSyncPlan {
    pub(crate) has_exports: bool,
    pub(crate) written_images: Vec<ImageHandle>,
    pub(crate) refreshed_images: Vec<ImageHandle>,
    pub(crate) undo: AliasPlanUndo,
}

fn axis_covers(base: u32, count: u32, total: u32) -> bool {
    base == 0 && (count == 0 || count >= total)
}

fn range_covers(key: &AliasGroupKey, range: ImageSubresourceRange) -> bool {
    axis_covers(range.base_mip, range.mip_count, key.mip_levels)
        && axis_covers(range.base_layer, range.layer_count, key.array_layers)
}

fn region_covers(key: &AliasGroupKey, offset: [u32; 3], extent: [u32; 3]) -> bool {
    key.mip_levels == 1
        && key.array_layers == 1
        && offset == [0; 3]
        && u64::from(extent[0]) >= key.width
        && extent[1] >= key.height
}

pub(super) fn is_draw(op: &RecordedGpuOp) -> bool {
    matches!(
        op,
        RecordedGpuOp::Draw(_)
            | RecordedGpuOp::DrawIndexed(_)
            | RecordedGpuOp::DrawIndirect(_)
            | RecordedGpuOp::DrawIndexedIndirect(_)
            | RecordedGpuOp::DrawMeshTasks(_)
            | RecordedGpuOp::DrawMeshTasksIndirect(_)
    )
}

#[derive(Default)]
struct UniqueImages {
    seen: HashSet<ImageHandle>,
    ordered: Vec<ImageHandle>,
}

impl UniqueImages {
    fn push(&mut self, image: ImageHandle) {
        if self.seen.insert(image) {
            self.ordered.push(image);
        }
    }
}

struct AliasSyncPlanner<'a> {
    tables: &'a ObjectTables,
    dev_handle: u64,
    uma_prefix_op_count: usize,
    tracker: &'a mut DepthColorAliasTracker,
    heap_images: HashMap<ResourceHeapSetHandle, HeapPairedImages>,
    exports: Vec<(usize, ExportImageOp)>,
    written: UniqueImages,
    refreshed: UniqueImages,
}

impl AliasSyncPlanner<'_> {
    fn pipeline_flag(
        &self,
        pipeline: PipelineHandle,
        map: fn(&DeviceState) -> &HashMap<PipelineHandle, bool>,
        default: bool,
    ) -> bool {
        self.tables
            .devices
            .get(&self.dev_handle)
            .and_then(|dev| map(dev).get(&pipeline).copied())
            .unwrap_or(default)
    }

    fn push_write(
        &self,
        scope: &mut AliasScope,
        image: ImageHandle,
        covers: impl FnOnce(&AliasGroupKey) -> bool,
    ) {
        if self.tracker.is_in_paired_group(image)
            && let Some(key) = self.tracker.group_key(image)
        {
            let access = if covers(&key) {
                AliasAccess::Overwrite
            } else {
                AliasAccess::ReadWrite
            };
            scope.accesses.push((image, access));
        }
    }

    fn push_read(&self, scope: &mut AliasScope, image: ImageHandle) {
        if self.tracker.is_in_paired_group(image) {
            scope.accesses.push((image, AliasAccess::Read));
        }
    }

    fn push_descriptors(&self, scope: &mut AliasScope, bind: &BindDescriptorsOp) {
        for write in &bind.writes {
            let DescriptorResourceRef::Image { image, .. } = write.resource else {
                continue;
            };
            if write.set == STORAGE_IMAGE_SET {
                self.push_write(scope, image, |_| false);
            } else {
                self.push_read(scope, image);
            }
        }
        if let Some(set) = bind.resource_heap {
            let reads_sampled = self.pipeline_flag(
                bind.pipeline,
                |d| &d.pipeline_uses_resource_heap_sampled_images,
                false,
            );
            let writes_storage = self.pipeline_flag(
                bind.pipeline,
                |d| &d.pipeline_uses_resource_heap_storage_images,
                false,
            );
            if reads_sampled || writes_storage {
                if let Some(existing) = scope.heaps.iter_mut().find(|h| h.set == set) {
                    existing.reads_sampled |= reads_sampled;
                    existing.writes_storage |= writes_storage;
                } else {
                    scope.heaps.push(HeapScopeAccess {
                        set,
                        reads_sampled,
                        writes_storage,
                    });
                }
            }
        }
    }

    fn pass_scope(
        &self,
        colors: impl Iterator<Item = ImageHandle>,
        depth: Option<ImageHandle>,
        body: &[RecordedGpuOp],
    ) -> AliasScope {
        let mut scope = AliasScope::default();
        if !body.iter().any(is_draw) {
            return scope;
        }
        for image in colors {
            self.push_write(&mut scope, image, |_| false);
        }
        if let Some(image) = depth {
            let writes_depth = body.iter().any(|op| {
                matches!(op, RecordedGpuOp::BindGraphicsPipeline(pipeline)
                    if self.pipeline_flag(*pipeline, |d| &d.pipeline_writes_depth, true))
            });
            if writes_depth {
                self.push_write(&mut scope, image, |_| false);
            } else {
                self.push_read(&mut scope, image);
            }
        }
        for op in body {
            if let RecordedGpuOp::BindDescriptors(bind) = op {
                self.push_descriptors(&mut scope, bind);
            }
        }
        scope
    }

    fn transfer_scope(&self, op: &RecordedGpuOp) -> AliasScope {
        let mut scope = AliasScope::default();
        match op {
            RecordedGpuOp::CopyBufferToImage(copy) => {
                self.push_write(&mut scope, copy.image, |key| {
                    region_covers(key, copy.image_offset, copy.image_extent)
                });
            }
            RecordedGpuOp::CopyImageToBuffer(copy) => self.push_read(&mut scope, copy.image),
            RecordedGpuOp::CopyImage(copy) => {
                self.push_read(&mut scope, copy.src);
                self.push_write(&mut scope, copy.dst, |key| {
                    region_covers(key, copy.dst_offset, copy.extent)
                });
            }
            RecordedGpuOp::ResolveImage(resolve) => {
                self.push_read(&mut scope, resolve.src_image);
                self.push_write(&mut scope, resolve.dst_image, |key| {
                    region_covers(key, [0; 3], [resolve.width, resolve.height, 1])
                });
            }
            RecordedGpuOp::ClearColorImage(clear) => {
                self.push_write(&mut scope, clear.image, |key| {
                    clear.rects.is_empty() && range_covers(key, FIRST_MIP)
                });
            }
            RecordedGpuOp::ClearColorSubresource(op) => {
                self.push_write(&mut scope, op.clear.image, |key| {
                    op.clear.rects.is_empty() && range_covers(key, op.subresource)
                });
            }
            RecordedGpuOp::ClearDepthStencilImage(clear) if clear.depth.is_some() => {
                self.push_write(&mut scope, clear.image, |key| {
                    clear.rects.is_empty() && range_covers(key, FIRST_MIP)
                });
            }
            RecordedGpuOp::ClearDepthStencilSubresource(op) if op.clear.depth.is_some() => {
                self.push_write(&mut scope, op.clear.image, |key| {
                    op.clear.rects.is_empty() && range_covers(key, op.subresource)
                });
            }
            _ => {}
        }
        scope
    }

    fn refresh(&mut self, at: usize, image: ImageHandle) {
        if let Some(src) = self.tracker.plan_refresh(image) {
            self.exports.push((
                at,
                ExportImageOp {
                    src,
                    dst: image,
                    subresource: WHOLE_IMAGE,
                },
            ));
            if at >= self.uma_prefix_op_count {
                self.refreshed.push(image);
            }
        }
    }

    fn record_write(&mut self, at: usize, image: ImageHandle) {
        self.tracker.plan_write(image);
        if at >= self.uma_prefix_op_count {
            self.written.push(image);
        }
    }

    fn apply_heap_refreshes(
        &mut self,
        at: usize,
        access: HeapScopeAccess,
        images: &HeapPairedImages,
        written_groups: &HashSet<AliasGroupKey>,
        storage_writes: &mut Vec<ImageHandle>,
    ) {
        let is_free = |tracker: &DepthColorAliasTracker, img: ImageHandle| {
            tracker
                .group_key(img)
                .is_none_or(|key| !written_groups.contains(&key))
        };
        if access.reads_sampled {
            for &image in &images.sampled {
                if is_free(self.tracker, image) {
                    self.refresh(at, image);
                }
            }
        }
        if access.writes_storage {
            for &image in &images.storage {
                if is_free(self.tracker, image) {
                    self.refresh(at, image);
                    storage_writes.push(image);
                }
            }
        }
    }

    fn apply(&mut self, at: usize, scope: &AliasScope) {
        for &(image, access) in &scope.accesses {
            if access != AliasAccess::Overwrite {
                self.refresh(at, image);
            }
        }
        let mut heap_storage_writes = Vec::new();
        if !scope.heaps.is_empty() {
            let written_groups: HashSet<AliasGroupKey> = scope
                .accesses
                .iter()
                .filter(|&&(_, access)| access != AliasAccess::Read)
                .filter_map(|&(image, _)| self.tracker.group_key(image))
                .collect();
            for &access in &scope.heaps {
                let images = self.heap_images.remove(&access.set).unwrap_or_else(|| {
                    collect_heap_images(self.tables, self.dev_handle, self.tracker, access.set)
                });
                self.apply_heap_refreshes(
                    at,
                    access,
                    &images,
                    &written_groups,
                    &mut heap_storage_writes,
                );
                self.heap_images.extend([(access.set, images)]);
            }
        }
        for image in heap_storage_writes {
            self.record_write(at, image);
        }
        for &(image, access) in &scope.accesses {
            if access != AliasAccess::Read {
                self.record_write(at, image);
            }
        }
    }

    fn plan(&mut self, ops: &[RecordedGpuOp]) {
        let mut compute_bind_start = None;
        let mut idx = 0;
        while let Some(op) = ops.get(idx) {
            let mut next = idx + 1;
            match op {
                RecordedGpuOp::BeginRendering(_) | RecordedGpuOp::BeginRenderingSubresource(_) => {
                    let body_len = ops[next..]
                        .iter()
                        .position(|op| matches!(op, RecordedGpuOp::EndRendering))
                        .unwrap_or(ops.len() - next);
                    let body = &ops[next..next + body_len];
                    let scope = match op {
                        RecordedGpuOp::BeginRendering(pass) => self.pass_scope(
                            pass.color_attachments.iter().flatten().copied(),
                            pass.depth_stencil,
                            body,
                        ),
                        RecordedGpuOp::BeginRenderingSubresource(pass) => self.pass_scope(
                            pass.color_attachments.iter().flatten().map(|att| att.image),
                            pass.depth_stencil.map(|att| att.image),
                            body,
                        ),
                        _ => AliasScope::default(),
                    };
                    self.apply(idx, &scope);
                    next += body_len;
                }
                RecordedGpuOp::BindComputePipeline(_) => compute_bind_start = Some(idx),
                RecordedGpuOp::BindDescriptors(bind) if bind.is_compute => {
                    let mut scope = AliasScope::default();
                    self.push_descriptors(&mut scope, bind);
                    self.apply(compute_bind_start.take().unwrap_or(idx), &scope);
                }
                _ => {
                    let scope = self.transfer_scope(op);
                    self.apply(idx, &scope);
                }
            }
            idx = next;
        }
    }
}

pub(super) fn splice_exports(ops: &mut Vec<RecordedGpuOp>, exports: Vec<(usize, ExportImageOp)>) {
    let mut spliced = Vec::with_capacity(ops.len() + exports.len());
    let mut pending = exports.into_iter().peekable();
    for (idx, op) in std::mem::take(ops).into_iter().enumerate() {
        while let Some((_, export)) = pending.next_if(|&(at, _)| at == idx) {
            spliced.push(RecordedGpuOp::ExportImage(export));
        }
        spliced.push(op);
    }
    *ops = spliced;
}

pub(crate) fn insert_alias_exports(
    tables: &mut ObjectTables,
    dev_handle: u64,
    preuploaded: &[ImageHandle],
    uma_prefix_op_count: usize,
    stencil_init_clear_count: usize,
    ops: &mut Vec<RecordedGpuOp>,
) -> AliasSyncPlan {
    let mut has_exports = false;
    let mut written_images = Vec::new();
    let mut refreshed_images = Vec::new();
    let mut depth_undo = Vec::new();
    let mut init_clear_indices: Vec<usize> =
        (uma_prefix_op_count..uma_prefix_op_count + stencil_init_clear_count).collect();
    if let Some(mut tracker) = tables
        .devices
        .get_mut(&dev_handle)
        .filter(|dev| dev.depth_aliases.has_paired_groups())
        .map(|dev| std::mem::take(&mut dev.depth_aliases))
    {
        for &image in preuploaded {
            if tracker.is_in_paired_group(image) {
                tracker.plan_write(image);
            }
        }
        let mut planner = AliasSyncPlanner {
            tables,
            dev_handle,
            uma_prefix_op_count,
            tracker: &mut tracker,
            heap_images: HashMap::new(),
            exports: Vec::new(),
            written: UniqueImages::default(),
            refreshed: UniqueImages::default(),
        };
        planner.plan(ops);
        let exports = planner.exports;
        written_images = planner.written.ordered;
        refreshed_images = planner.refreshed.ordered;
        depth_undo = tracker.finish_plan();
        if let Some(dev) = tables.devices.get_mut(&dev_handle) {
            dev.depth_aliases = tracker;
        }
        if !exports.is_empty() {
            has_exports = true;
            for idx in &mut init_clear_indices {
                *idx += exports.iter().filter(|&&(at, _)| at <= *idx).count();
            }
            splice_exports(ops, exports);
        }
    }
    let (stencil_exports, stencil_undo) =
        insert_stencil_exports(tables, dev_handle, &init_clear_indices, ops);
    AliasSyncPlan {
        has_exports: has_exports || stencil_exports,
        written_images,
        refreshed_images,
        undo: AliasPlanUndo {
            depth: depth_undo,
            stencil: stencil_undo,
            claimed_stencil_clears: Vec::new(),
            reresolve_packed_float_resources: Vec::new(),
        },
    }
}

#[cfg(test)]
#[path = "tests_queue_alias_sync.rs"]
mod tests;
