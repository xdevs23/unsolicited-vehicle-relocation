// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorResourceRef, ExportImageOp, ImageHandle, ImageViewSpec,
    PipelineHandle, RecordedGpuOp, ResourceHeapSetHandle, ResourceHeapSlot, STORAGE_IMAGE_SET,
};

use super::{WHOLE_IMAGE, is_draw, splice_exports};
use crate::state::{DeviceState, ObjectTables, StencilAliasTracker, StencilAliasUndo};

#[derive(Default)]
struct HeapStencilImages {
    sampled: Vec<ImageHandle>,
    storage: Vec<ImageHandle>,
}

fn slot_views_stencil(
    tracker: &StencilAliasTracker,
    image: ImageHandle,
    view: Option<ImageViewSpec>,
) -> bool {
    tracker.is_companion(image)
        || (tracker.is_paired(image)
            && view.is_some_and(|spec| spec.format.is_stencil_plane_view()))
}

fn collect_heap_stencil_images(
    tables: &ObjectTables,
    dev_handle: u64,
    tracker: &StencilAliasTracker,
    set: ResourceHeapSetHandle,
) -> HeapStencilImages {
    let mut out = HeapStencilImages::default();
    let Some(heap) = tables
        .descriptor_heaps
        .values()
        .find(|h| h.device_handle == dev_handle && h.gpu_resource_heap_set == Some(set))
    else {
        return out;
    };
    let mut sampled_seen = HashSet::new();
    let mut storage_seen = HashSet::new();
    for &slot in heap.synced_resources.values() {
        let view = match slot {
            ResourceHeapSlot::SampledImage { view, .. }
            | ResourceHeapSlot::StorageImage { view, .. }
            | ResourceHeapSlot::SampledAndStorageImage { view, .. } => view,
            ResourceHeapSlot::Empty | ResourceHeapSlot::Buffer { .. } => None,
        };
        if let Some(img) = slot.sampled_image()
            && slot_views_stencil(tracker, img, view)
            && sampled_seen.insert(img)
        {
            out.sampled.push(img);
        }
        if let Some(img) = slot.storage_image()
            && tracker.is_companion(img)
            && storage_seen.insert(img)
        {
            out.storage.push(img);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StencilAccess {
    Read,
    ReadWrite,
    Overwrite,
}

#[derive(Clone, Copy)]
struct HeapStencilAccess {
    set: ResourceHeapSetHandle,
    reads_sampled: bool,
    writes_storage: bool,
}

#[derive(Default)]
struct StencilScope {
    accesses: Vec<(ImageHandle, StencilAccess)>,
    heaps: Vec<HeapStencilAccess>,
}

struct StencilSyncPlanner<'a> {
    tables: &'a ObjectTables,
    dev_handle: u64,
    init_clear_indices: &'a [usize],
    tracker: &'a mut StencilAliasTracker,
    heap_images: HashMap<ResourceHeapSetHandle, HeapStencilImages>,
    exports: Vec<(usize, ExportImageOp)>,
}

impl StencilSyncPlanner<'_> {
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

    fn push_access(&self, scope: &mut StencilScope, image: ImageHandle, access: StencilAccess) {
        if self.tracker.is_tracked(image) {
            scope.accesses.push((image, access));
        }
    }

    fn push_companion_access(
        &self,
        scope: &mut StencilScope,
        image: ImageHandle,
        access: StencilAccess,
    ) {
        if self.tracker.is_companion(image) {
            scope.accesses.push((image, access));
        }
    }

    fn push_descriptors(&self, scope: &mut StencilScope, bind: &BindDescriptorsOp) {
        for write in &bind.writes {
            let DescriptorResourceRef::Image { image, view } = write.resource else {
                continue;
            };
            if write.set == STORAGE_IMAGE_SET {
                self.push_companion_access(scope, image, StencilAccess::ReadWrite);
            } else if slot_views_stencil(self.tracker, image, view) {
                self.push_access(scope, image, StencilAccess::Read);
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
                    scope.heaps.push(HeapStencilAccess {
                        set,
                        reads_sampled,
                        writes_storage,
                    });
                }
            }
        }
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
        }
    }

    fn apply(&mut self, at: usize, scope: &StencilScope) {
        for &(image, access) in &scope.accesses {
            if access != StencilAccess::Overwrite {
                self.refresh(at, image);
            }
        }
        let mut heap_storage_writes = Vec::new();
        if !scope.heaps.is_empty() {
            let written_dsvs: HashSet<ImageHandle> = scope
                .accesses
                .iter()
                .filter(|&&(_, access)| access != StencilAccess::Read)
                .filter_map(|&(image, _)| self.tracker.dsv_for(image))
                .collect();
            for &access in &scope.heaps {
                let images = self.heap_images.remove(&access.set).unwrap_or_else(|| {
                    collect_heap_stencil_images(
                        self.tables,
                        self.dev_handle,
                        self.tracker,
                        access.set,
                    )
                });
                let is_free = |tracker: &StencilAliasTracker, img: ImageHandle| {
                    tracker
                        .dsv_for(img)
                        .is_none_or(|dsv| !written_dsvs.contains(&dsv))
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
                            heap_storage_writes.push(image);
                        }
                    }
                }
                self.heap_images.extend([(access.set, images)]);
            }
        }
        for image in heap_storage_writes {
            self.tracker.plan_write(image);
        }
        for &(image, access) in &scope.accesses {
            if access != StencilAccess::Read {
                self.tracker.plan_write(image);
            }
        }
    }

    fn companion_clear_matches(op: &RecordedGpuOp, companion: ImageHandle) -> bool {
        match op {
            RecordedGpuOp::ClearColorImage(clear) => clear.image == companion,
            RecordedGpuOp::ClearColorSubresource(op) => op.clear.image == companion,
            _ => false,
        }
    }

    fn plan_stencil_clear(
        &mut self,
        idx: usize,
        image: ImageHandle,
        whole: bool,
        next_op: Option<&RecordedGpuOp>,
    ) -> usize {
        let paired_clear = self
            .tracker
            .companion_of(image)
            .filter(|&comp| next_op.is_some_and(|op| Self::companion_clear_matches(op, comp)));
        if let Some(comp) = paired_clear {
            if !whole {
                self.refresh(idx, image);
                self.refresh(idx, comp);
            }
            self.tracker.plan_sync_both(image);
            return 2;
        }
        if self.tracker.is_tracked(image) {
            if !whole {
                self.refresh(idx, image);
            }
            self.tracker.plan_write(image);
        }
        1
    }

    fn plan_transfer_or_clear(&mut self, idx: usize, op: &RecordedGpuOp) {
        let mut scope = StencilScope::default();
        match op {
            RecordedGpuOp::ClearColorImage(clear) => {
                let access = if clear.rects.is_empty() {
                    StencilAccess::Overwrite
                } else {
                    StencilAccess::ReadWrite
                };
                self.push_companion_access(&mut scope, clear.image, access);
            }
            RecordedGpuOp::ClearColorSubresource(op) => {
                let access = if op.clear.rects.is_empty() && op.subresource == WHOLE_IMAGE {
                    StencilAccess::Overwrite
                } else {
                    StencilAccess::ReadWrite
                };
                self.push_companion_access(&mut scope, op.clear.image, access);
            }
            RecordedGpuOp::CopyImage(copy) => {
                self.push_companion_access(&mut scope, copy.src, StencilAccess::Read);
                self.push_companion_access(&mut scope, copy.dst, StencilAccess::ReadWrite);
            }
            RecordedGpuOp::CopyImageToBuffer(copy) => {
                self.push_companion_access(&mut scope, copy.image, StencilAccess::Read);
            }
            RecordedGpuOp::CopyBufferToImage(copy) => {
                self.push_companion_access(&mut scope, copy.image, StencilAccess::ReadWrite);
            }
            RecordedGpuOp::ResolveImage(resolve) => {
                self.push_companion_access(&mut scope, resolve.src_image, StencilAccess::Read);
                self.push_companion_access(&mut scope, resolve.dst_image, StencilAccess::ReadWrite);
            }
            _ => return,
        }
        self.apply(idx, &scope);
    }

    fn plan(&mut self, ops: &[RecordedGpuOp]) {
        let mut compute_bind_start = None;
        let mut idx = 0;
        while let Some(op) = ops.get(idx) {
            let mut next = idx + 1;
            if self.init_clear_indices.binary_search(&idx).is_ok() {
                idx = next;
                continue;
            }
            match op {
                RecordedGpuOp::BeginRendering(_) | RecordedGpuOp::BeginRenderingSubresource(_) => {
                    let body_len = ops[next..]
                        .iter()
                        .position(|op| matches!(op, RecordedGpuOp::EndRendering))
                        .unwrap_or(ops.len() - next);
                    let body = &ops[next..next + body_len];
                    if body.iter().any(is_draw) {
                        let depth = match op {
                            RecordedGpuOp::BeginRendering(pass) => pass.depth_stencil,
                            RecordedGpuOp::BeginRenderingSubresource(pass) => {
                                pass.depth_stencil.map(|att| att.image)
                            }
                            _ => None,
                        };
                        let mut scope = StencilScope::default();
                        if let Some(dsv) = depth {
                            let writes_stencil = body.iter().any(|op| {
                                matches!(op, RecordedGpuOp::BindGraphicsPipeline(pipeline)
                                if self.pipeline_flag(
                                    *pipeline,
                                    |d| &d.pipeline_writes_stencil,
                                    true,
                                ))
                            });
                            if writes_stencil {
                                self.push_access(&mut scope, dsv, StencilAccess::ReadWrite);
                            } else {
                                let reads_stencil = body.iter().any(|op| {
                                    matches!(op, RecordedGpuOp::BindGraphicsPipeline(pipeline)
                                    if self.pipeline_flag(
                                        *pipeline,
                                        |d| &d.pipeline_reads_stencil,
                                        true,
                                    ))
                                });
                                if reads_stencil {
                                    self.push_access(&mut scope, dsv, StencilAccess::Read);
                                }
                            }
                        }
                        for body_op in body {
                            if let RecordedGpuOp::BindDescriptors(bind) = body_op {
                                self.push_descriptors(&mut scope, bind);
                            }
                        }
                        self.apply(idx, &scope);
                    }
                    next += body_len;
                }
                RecordedGpuOp::BindComputePipeline(_) => compute_bind_start = Some(idx),
                RecordedGpuOp::BindDescriptors(bind) if bind.is_compute => {
                    let mut scope = StencilScope::default();
                    self.push_descriptors(&mut scope, bind);
                    self.apply(compute_bind_start.take().unwrap_or(idx), &scope);
                }
                RecordedGpuOp::ClearDepthStencilImage(clear) if clear.stencil.is_some() => {
                    next = idx
                        + self.plan_stencil_clear(
                            idx,
                            clear.image,
                            clear.rects.is_empty(),
                            ops.get(next),
                        );
                }
                RecordedGpuOp::ClearDepthStencilSubresource(op) if op.clear.stencil.is_some() => {
                    let whole = op.clear.rects.is_empty() && op.subresource == WHOLE_IMAGE;
                    next = idx + self.plan_stencil_clear(idx, op.clear.image, whole, ops.get(next));
                }
                _ => self.plan_transfer_or_clear(idx, op),
            }
            idx = next;
        }
    }
}

pub(super) fn insert_stencil_exports(
    tables: &mut ObjectTables,
    dev_handle: u64,
    init_clear_indices: &[usize],
    ops: &mut Vec<RecordedGpuOp>,
) -> (bool, Vec<StencilAliasUndo>) {
    let Some(mut tracker) = tables
        .devices
        .get_mut(&dev_handle)
        .filter(|dev| dev.image_tracking.stencil_aliases.has_tracked())
        .map(|dev| std::mem::take(&mut dev.image_tracking.stencil_aliases))
    else {
        return (false, Vec::new());
    };
    let mut planner = StencilSyncPlanner {
        tables,
        dev_handle,
        init_clear_indices,
        tracker: &mut tracker,
        heap_images: HashMap::new(),
        exports: Vec::new(),
    };
    planner.plan(ops);
    let exports = planner.exports;
    let undo = tracker.finish_plan();
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        dev.image_tracking.stencil_aliases = tracker;
    }
    let has_exports = !exports.is_empty();
    if has_exports {
        splice_exports(ops, exports);
    }
    (has_exports, undo)
}
