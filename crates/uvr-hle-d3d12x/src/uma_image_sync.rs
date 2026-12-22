// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{
    BarrierStage, BufferHandle, BufferImageCopyOp, ImageHandle, ImageUsageFlags, MemoryBarrierOp,
    RecordedGpuOp,
};
use uvr_runtime_core::SurfaceLayoutCalculator;

use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::pso_enums::decode_dxgi_format;
use crate::resource_heap_sync::collect_resource_heap_handles;
use crate::state::{
    CbvSrvUavDescriptor, ImageSyncState, ObjectTables, RecordedCmdOp, RecordedIndirectTarget,
    ResourceState, RootBindingView, RootViewSource, evict_set_key,
};
use crate::uma_image_layout::required_image_source_bytes;
pub(crate) use crate::uma_image_pack::pack_uma_image_candidates;

pub(crate) enum ImageSourceInput {
    PreRead(Vec<u8>),
    LiveUma,
}

pub(crate) struct UmaImageCandidate {
    pub resource_handle: u64,
    pub gpu_image: ImageHandle,
    pub desc: D3D12ResourceDesc,
    pub is_depth_stencil: bool,
    pub gpu_va: u64,
    pub byte_size: u64,
    pub cpu_image_dirty: bool,
    pub from_resource_heap_only: bool,
    pub dirty_generation: u64,
    pub last_digest: Option<[u8; 32]>,
    pub source: ImageSourceInput,
}

pub(crate) const GPU_WRITABLE_IMAGE_FLAGS: u32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

pub(crate) fn is_pending_uma_image_resource(
    res: &ResourceState,
    image_sync: &HashMap<ImageHandle, ImageSyncState>,
) -> bool {
    if res.desc.sample_desc.count > 1 {
        return false;
    }
    let has_source = res.cpu_backing.is_some() || (res.is_uma_backed && res.gpu_va != 0);
    if !has_source {
        return false;
    }
    let Some(img) = res.gpu_image else {
        return (res.desc.flags & GPU_WRITABLE_IMAGE_FLAGS) == 0;
    };
    let sync = image_sync.get(&img);
    let cpu_dirty = sync.is_some_and(|s| s.cpu_image_dirty);
    if !cpu_dirty
        && (sync.is_some_and(|s| s.gpu_written)
            || (res.desc.flags & GPU_WRITABLE_IMAGE_FLAGS) != 0
            || sync.is_some_and(|s| s.last_uma_image_digest.is_some() || s.heap_unreadable_checked))
    {
        return false;
    }
    true
}

#[derive(Clone, Copy)]
pub(crate) struct PendingImageUpload {
    pub buffer_offset: u64,
    pub row_length_texels: u32,
    pub image_height_texels: u32,
    pub image: ImageHandle,
    pub mip_level: u32,
    pub array_layer: u32,
    pub image_offset: [u32; 3],
    pub image_extent: [u32; 3],
}

impl PendingImageUpload {
    #[must_use]
    pub(crate) const fn into_copy_op(self, buffer: BufferHandle) -> BufferImageCopyOp {
        BufferImageCopyOp {
            buffer,
            buffer_offset: self.buffer_offset,
            row_length_texels: self.row_length_texels,
            image_height_texels: self.image_height_texels,
            image: self.image,
            mip_level: self.mip_level,
            array_layer: self.array_layer,
            image_offset: self.image_offset,
            image_extent: self.image_extent,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ImageDigestCommit {
    pub resource_handle: u64,
    pub image: ImageHandle,
    pub dirty_generation: u64,
    pub digest: [u8; 32],
}

#[derive(Clone, Copy)]
pub(crate) struct ImageUnreadableCommit {
    pub resource_handle: u64,
    pub image: ImageHandle,
    pub dirty_generation: u64,
}

pub(crate) struct PackedUmaImages {
    pub uploads: Vec<PendingImageUpload>,
    pub digest_commits: Vec<ImageDigestCommit>,
    pub unreadable_commits: Vec<ImageUnreadableCommit>,
}

fn collect_pipeline_source_images(
    tables: &ObjectTables,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    out: &mut Vec<u64>,
) {
    for view in bindings.root_views {
        if let RootViewSource::Resource { handle, .. } = view.source
            && tables
                .resources
                .get(&handle)
                .is_some_and(|r| r.gpu_image.is_some())
        {
            out.push(handle);
        }
    }
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| {
        if let CbvSrvUavDescriptor::Image {
            resource_handle,
            is_uav: false,
            ..
        } = desc
        {
            out.push(resource_handle);
        }
    });
}

fn collect_source_image_handles(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> (Vec<u64>, Vec<u64>) {
    let mut explicit_handles = Vec::new();
    for op in recorded_ops {
        let bindings = match op {
            RecordedCmdOp::Draw { state, .. }
            | RecordedCmdOp::DrawIndexed { state, .. }
            | RecordedCmdOp::DispatchMesh { state, .. } => Some(state.root_bindings()),
            RecordedCmdOp::Dispatch(state) => Some(state.root_bindings()),
            RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
                RecordedIndirectTarget::Graphics(state) => Some(state.root_bindings()),
                RecordedIndirectTarget::Compute(state) => Some(state.root_bindings()),
            },
            RecordedCmdOp::CopyImage { src_image, .. } => {
                explicit_handles.push(*src_image);
                None
            }
            RecordedCmdOp::CopyResource { src_resource, .. }
            | RecordedCmdOp::ResolveSubresource { src_resource, .. } => {
                if tables
                    .resources
                    .get(src_resource)
                    .is_some_and(|r| r.gpu_image.is_some())
                {
                    explicit_handles.push(*src_resource);
                }
                None
            }
            RecordedCmdOp::CopyImageToBuffer(copy) => {
                explicit_handles.push(copy.image_resource);
                None
            }
            RecordedCmdOp::CopyBufferRegion { .. }
            | RecordedCmdOp::CopyBufferToImage(_)
            | RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::FillBuffer { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. }
            | RecordedCmdOp::WriteValue { .. }
            | RecordedCmdOp::CopyMemoryVa { .. }
            | RecordedCmdOp::ResolveQueryData { .. } => None,
        };
        if let Some(bindings) = bindings {
            collect_pipeline_source_images(
                tables,
                bindings,
                live_guest_mem,
                desc_cache,
                &mut explicit_handles,
            );
        }
    }
    explicit_handles.sort_unstable();
    explicit_handles.dedup();

    let mut heap_handles = Vec::new();
    for heap_h in collect_resource_heap_handles(tables, dev_handle, recorded_ops) {
        if let Some(heap) = tables.descriptor_heaps.get(&heap_h) {
            heap_handles.extend(heap.pending_uma_image_resources.iter().copied());
        }
    }
    heap_handles.sort_unstable();
    heap_handles.dedup();
    (explicit_handles, heap_handles)
}

#[derive(Clone, Copy)]
struct UmaImageSnapshotCtx<'a> {
    tables: &'a ObjectTables,
    dev_handle: u64,
    live_guest_mem: bool,
    layout_calc: Option<&'a dyn SurfaceLayoutCalculator>,
}

fn append_uma_image_candidates(
    ctx: UmaImageSnapshotCtx<'_>,
    res_handles: &[u64],
    from_resource_heap_only: bool,
    seen_images: &mut HashSet<ImageHandle>,
    candidates: &mut Vec<UmaImageCandidate>,
) -> Result<(), D3D12XError> {
    let image_sync_map = ctx
        .tables
        .devices
        .get(&ctx.dev_handle)
        .map(|dev| &dev.image_sync);
    for &res_handle in res_handles {
        let Some(res) = ctx
            .tables
            .resources
            .get(&res_handle)
            .filter(|r| r.desc.sample_desc.count <= 1)
        else {
            continue;
        };
        let Some(gpu_image) = res.gpu_image.filter(|&img| seen_images.insert(img)) else {
            continue;
        };
        let sync = image_sync_map.and_then(|map| map.get(&gpu_image));
        let cpu_image_dirty = sync.is_some_and(|s| s.cpu_image_dirty);
        let gpu_written = sync.is_some_and(|s| s.gpu_written);
        if !cpu_image_dirty && (gpu_written || (res.desc.flags & GPU_WRITABLE_IMAGE_FLAGS) != 0) {
            continue;
        }
        if from_resource_heap_only
            && !cpu_image_dirty
            && sync.is_some_and(|s| s.last_uma_image_digest.is_some() || s.heap_unreadable_checked)
        {
            continue;
        }
        let source = if let Some(backing) = res.cpu_backing.as_ref() {
            let Some((required, _)) =
                required_image_source_bytes(&res.desc, res.gpu_va, res.byte_size, ctx.layout_calc)
            else {
                continue;
            };
            let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
            if len == 0 {
                continue;
            }
            let Some(pre) = backing.read_at(0, len) else {
                continue;
            };
            ImageSourceInput::PreRead(pre)
        } else if ctx.live_guest_mem && res.is_uma_backed && res.gpu_va != 0 {
            ImageSourceInput::LiveUma
        } else {
            continue;
        };
        let is_depth_stencil = res
            .gpu_image_usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            || res.backing_flags.used_as_dsv()
            || (res.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
            || decode_dxgi_format(res.desc.format).is_depth_stencil();
        candidates.push(UmaImageCandidate {
            resource_handle: res_handle,
            gpu_image,
            desc: res.desc,
            is_depth_stencil,
            gpu_va: res.gpu_va,
            byte_size: res.byte_size,
            cpu_image_dirty,
            from_resource_heap_only,
            dirty_generation: sync.map_or(0, |s| s.dirty_generation),
            last_digest: sync.and_then(|s| s.last_uma_image_digest),
            source,
        });
    }
    Ok(())
}

pub(crate) fn snapshot_uma_image_candidates(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    desc_cache: &mut DescriptorTableCache,
) -> Result<Vec<UmaImageCandidate>, D3D12XError> {
    let (explicit_handles, heap_handles) =
        collect_source_image_handles(tables, dev_handle, recorded_ops, live_guest_mem, desc_cache);
    let total = explicit_handles.len() + heap_handles.len();
    let mut candidates = Vec::with_capacity(explicit_handles.len());
    let mut seen_images: HashSet<ImageHandle> = HashSet::with_capacity(total);
    let ctx = UmaImageSnapshotCtx {
        tables,
        dev_handle,
        live_guest_mem,
        layout_calc,
    };

    append_uma_image_candidates(
        ctx,
        &explicit_handles,
        false,
        &mut seen_images,
        &mut candidates,
    )?;
    append_uma_image_candidates(ctx, &heap_handles, true, &mut seen_images, &mut candidates)?;
    Ok(candidates)
}

pub(crate) fn emit_uma_image_upload_prefix(
    active_staging: Option<BufferHandle>,
    uploads: &[PendingImageUpload],
    gpu_ops: &mut Vec<RecordedGpuOp>,
) {
    if let Some(buf) = active_staging
        && !uploads.is_empty()
    {
        gpu_ops.reserve(uploads.len() + 1);
        for upload in uploads {
            gpu_ops.push(RecordedGpuOp::CopyBufferToImage(upload.into_copy_op(buf)));
        }
        gpu_ops.push(RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::Copy,
            dst_stage: BarrierStage::All,
        }));
    }
}

fn clear_pending_uma_image_resource(
    tables: &mut ObjectTables,
    dev_handle: u64,
    resource_handle: u64,
) {
    if resource_handle == 0 {
        return;
    }
    let Some(refs) = tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.resource_to_heap_slots.get(&resource_handle))
    else {
        return;
    };
    let heap_handles: Vec<u64> = refs.iter().map(|&(heap_h, _)| heap_h).collect();
    for heap_h in heap_handles {
        if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_h) {
            evict_set_key(&mut heap.pending_uma_image_resources, &resource_handle);
        }
    }
}

pub(crate) fn commit_uma_image_digests(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[ImageDigestCommit],
) {
    let mut cleared_resources = Vec::new();
    {
        let Some(dev) = tables.devices.get_mut(&dev_handle) else {
            return;
        };
        for commit in commits {
            if !dev.image_refcounts.contains_key(&commit.image) {
                continue;
            }
            let sync = dev.image_sync.entry(commit.image).or_default();
            if sync.dirty_generation == commit.dirty_generation {
                sync.last_uma_image_digest = Some(commit.digest);
                sync.cpu_image_dirty = false;
                sync.heap_unreadable_checked = false;
                cleared_resources.push(commit.resource_handle);
            }
        }
    }
    for res_h in cleared_resources {
        clear_pending_uma_image_resource(tables, dev_handle, res_h);
    }
}

pub(crate) fn commit_uma_unreadable_images(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[ImageUnreadableCommit],
) {
    let mut cleared_resources = Vec::new();
    {
        let Some(dev) = tables.devices.get_mut(&dev_handle) else {
            return;
        };
        for commit in commits {
            if !dev.image_refcounts.contains_key(&commit.image) {
                continue;
            }
            let sync = dev.image_sync.entry(commit.image).or_default();
            if sync.dirty_generation == commit.dirty_generation {
                sync.heap_unreadable_checked = true;
                cleared_resources.push(commit.resource_handle);
            }
        }
    }
    for res_h in cleared_resources {
        clear_pending_uma_image_resource(tables, dev_handle, res_h);
    }
}

pub(crate) fn mark_cpu_dirty_image(tables: &mut ObjectTables, dev_handle: u64, img: ImageHandle) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        let sync = dev.image_sync.entry(img).or_default();
        sync.cpu_image_dirty = true;
        sync.heap_unreadable_checked = false;
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        sync.last_uma_image_digest = None;
    }
    for heap in tables.descriptor_heaps.values_mut() {
        if heap.device_handle != dev_handle {
            continue;
        }
        if let Some(slots) = heap.image_to_synced_slots.get(&img) {
            for &slot_idx in slots {
                if let Some(&CbvSrvUavDescriptor::Image {
                    resource_handle,
                    is_uav: false,
                    ..
                }) = heap.decoded_guest_slots.get(&slot_idx)
                {
                    heap.pending_uma_image_resources.extend([resource_handle]);
                }
            }
        }
    }
}

pub(crate) fn commit_gpu_written_images(
    tables: &mut ObjectTables,
    dev_handle: u64,
    images: &[ImageHandle],
) {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    for &img in images {
        if !dev.image_refcounts.contains_key(&img) {
            continue;
        }
        let sync = dev.image_sync.entry(img).or_default();
        sync.gpu_written = true;
        sync.cpu_image_dirty = false;
        sync.heap_unreadable_checked = false;
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
    }
}
