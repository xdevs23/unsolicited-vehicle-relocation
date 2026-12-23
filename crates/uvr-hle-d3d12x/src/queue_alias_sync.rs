// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorResourceRef, ExportImageOp, ImageHandle, ImageSubresourceRange,
    PipelineHandle, RecordedGpuOp, ResourceHeapSetHandle,
};

use crate::depth_color_alias::{AliasGroupKey, AliasGroupUndo, DepthColorAliasTracker};
use crate::queue_ops_descriptors::STORAGE_IMAGE_SET;
use crate::state::{CbvSrvUavDescriptor, ObjectTables};

const WHOLE_IMAGE: ImageSubresourceRange = ImageSubresourceRange {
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
    heaps: Vec<ResourceHeapSetHandle>,
}

pub(crate) struct AliasSyncPlan {
    pub(crate) has_exports: bool,
    pub(crate) written_images: Vec<ImageHandle>,
    pub(crate) undo: Vec<AliasGroupUndo>,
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

fn is_draw(op: &RecordedGpuOp) -> bool {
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

struct AliasSyncPlanner<'a> {
    tables: &'a ObjectTables,
    dev_handle: u64,
    tracker: &'a mut DepthColorAliasTracker,
    heap_sampled: HashMap<ResourceHeapSetHandle, Vec<ImageHandle>>,
    exports: Vec<(usize, ExportImageOp)>,
    seen_written: HashSet<ImageHandle>,
    written_images: Vec<ImageHandle>,
}

impl AliasSyncPlanner<'_> {
    fn record_written(&mut self, image: ImageHandle) {
        if self.seen_written.insert(image) {
            self.written_images.push(image);
        }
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
        if let Some(heap) = bind.resource_heap
            && !scope.heaps.contains(&heap)
        {
            scope.heaps.push(heap);
        }
    }

    fn pipeline_writes_depth(&self, pipeline: PipelineHandle) -> bool {
        self.tables
            .devices
            .get(&self.dev_handle)
            .and_then(|dev| dev.pipeline_writes_depth.get(&pipeline).copied())
            .unwrap_or(true)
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
                    if self.pipeline_writes_depth(*pipeline))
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

    fn collect_heap_sampled_images(&self, set: ResourceHeapSetHandle) -> Vec<ImageHandle> {
        let Some(heap) = self.tables.descriptor_heaps.values().find(|heap| {
            heap.device_handle == self.dev_handle && heap.gpu_resource_heap_set == Some(set)
        }) else {
            return Vec::new();
        };
        self.tracker
            .paired_images()
            .filter(|image| {
                heap.image_to_synced_slots.get(image).is_some_and(|slots| {
                    slots.iter().any(|slot| {
                        matches!(
                            heap.decoded_guest_slots.get(slot),
                            Some(CbvSrvUavDescriptor::Image { is_uav: false, .. })
                        )
                    })
                })
            })
            .collect()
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
            self.record_written(image);
        }
    }

    fn apply_heap(
        &mut self,
        at: usize,
        sampled: &[ImageHandle],
        explicit: &[(AliasGroupKey, AliasAccess)],
    ) {
        for &image in sampled {
            let key = self.tracker.group_key(image);
            let written_in_scope = explicit
                .iter()
                .any(|&(group, access)| Some(group) == key && access != AliasAccess::Read);
            if !written_in_scope {
                self.refresh(at, image);
            }
        }
    }

    fn apply(&mut self, at: usize, scope: &AliasScope) {
        for &(image, access) in &scope.accesses {
            if access != AliasAccess::Overwrite {
                self.refresh(at, image);
            }
        }
        if !scope.heaps.is_empty() {
            let explicit: Vec<(AliasGroupKey, AliasAccess)> = scope
                .accesses
                .iter()
                .filter_map(|&(image, access)| Some((self.tracker.group_key(image)?, access)))
                .collect();
            for &heap in &scope.heaps {
                let sampled = match self.heap_sampled.remove(&heap) {
                    Some(images) => images,
                    None => self.collect_heap_sampled_images(heap),
                };
                self.apply_heap(at, &sampled, &explicit);
                self.heap_sampled.extend([(heap, sampled)]);
            }
        }
        for &(image, access) in &scope.accesses {
            if access != AliasAccess::Read {
                self.tracker.plan_write(image);
                self.record_written(image);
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

fn splice_exports(ops: &mut Vec<RecordedGpuOp>, exports: Vec<(usize, ExportImageOp)>) {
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
    ops: &mut Vec<RecordedGpuOp>,
) -> AliasSyncPlan {
    let Some(mut tracker) = tables
        .devices
        .get_mut(&dev_handle)
        .filter(|dev| dev.depth_aliases.has_paired_groups())
        .map(|dev| std::mem::take(&mut dev.depth_aliases))
    else {
        return AliasSyncPlan {
            has_exports: false,
            written_images: Vec::new(),
            undo: Vec::new(),
        };
    };
    for &image in preuploaded {
        if tracker.is_in_paired_group(image) {
            tracker.plan_write(image);
        }
    }
    let mut planner = AliasSyncPlanner {
        tables,
        dev_handle,
        tracker: &mut tracker,
        heap_sampled: HashMap::new(),
        exports: Vec::new(),
        seen_written: HashSet::new(),
        written_images: Vec::new(),
    };
    planner.plan(ops);
    let exports = planner.exports;
    let written_images = planner.written_images;
    let undo = tracker.finish_plan();
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        dev.depth_aliases = tracker;
    }
    let has_exports = !exports.is_empty();
    if has_exports {
        splice_exports(ops, exports);
    }
    AliasSyncPlan {
        has_exports,
        written_images,
        undo,
    }
}

pub(crate) fn undo_alias_plan(
    tables: &mut ObjectTables,
    dev_handle: u64,
    undo: Vec<AliasGroupUndo>,
) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        dev.depth_aliases.undo_plan(undo);
    }
}

#[cfg(test)]
#[path = "tests_queue_alias_sync.rs"]
mod tests;
