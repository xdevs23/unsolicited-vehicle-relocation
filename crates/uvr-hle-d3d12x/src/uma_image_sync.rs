// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::{
    BarrierStage, BufferHandle, BufferImageCopyOp, ImageHandle, MemoryBarrierOp, RecordedGpuOp,
};
use uvr_runtime_core::SurfaceLayoutCalculator;

use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::state::{
    CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp, RootBindingView, RootViewSource,
    TableScanLimit,
};
use crate::uma_image_pack::required_image_source_bytes;
pub(crate) use crate::uma_image_pack::{
    ImageSourceInput, UmaImageCandidate, pack_uma_image_candidates,
};

const GPU_WRITABLE_IMAGE_FLAGS: u32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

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
    pub image: ImageHandle,
    pub dirty_generation: u64,
    pub digest: [u8; 32],
}

pub(crate) struct PackedUmaImages {
    pub uploads: Vec<PendingImageUpload>,
    pub digest_commits: Vec<ImageDigestCommit>,
}

fn collect_pipeline_source_images(
    tables: &ObjectTables,
    dev_handle: u64,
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
    let slot_limit = match tables.effective_table_slot_limit(
        dev_handle,
        bindings.pipeline_digest,
        bindings.variant,
    ) {
        TableScanLimit::Skip => return,
        TableScanLimit::Bounded(n) => Some(n),
        TableScanLimit::Unbounded => None,
    };
    for &(_, base_gpu_handle) in bindings.root_tables {
        let descriptors =
            desc_cache.get_or_scan(tables, base_gpu_handle, live_guest_mem, slot_limit);
        for &(_, desc) in descriptors.as_ref() {
            if let CbvSrvUavDescriptor::Image {
                resource_handle,
                is_uav: false,
                ..
            } = desc
            {
                out.push(resource_handle);
            }
        }
    }
}

fn collect_source_image_handles(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> Vec<u64> {
    let mut handles = Vec::new();
    for op in recorded_ops {
        let bindings = match op {
            RecordedCmdOp::Draw { state, .. } | RecordedCmdOp::DrawIndexed { state, .. } => {
                Some(state.root_bindings())
            }
            RecordedCmdOp::Dispatch(state) => Some(state.root_bindings()),
            RecordedCmdOp::CopyImage { src_image, .. } => {
                handles.push(*src_image);
                None
            }
            RecordedCmdOp::CopyResource { src_resource, .. } => {
                if tables
                    .resources
                    .get(src_resource)
                    .is_some_and(|r| r.gpu_image.is_some())
                {
                    handles.push(*src_resource);
                }
                None
            }
            RecordedCmdOp::CopyImageToBuffer(copy) => {
                handles.push(copy.image_resource);
                None
            }
            RecordedCmdOp::CopyBufferRegion { .. }
            | RecordedCmdOp::CopyBufferToImage(_)
            | RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. }
            | RecordedCmdOp::WriteValue { .. } => None,
        };
        if let Some(bindings) = bindings {
            collect_pipeline_source_images(
                tables,
                dev_handle,
                bindings,
                live_guest_mem,
                desc_cache,
                &mut handles,
            );
        }
    }
    handles.sort_unstable();
    handles.dedup();
    handles
}

pub(crate) fn snapshot_uma_image_candidates(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    desc_cache: &mut DescriptorTableCache,
) -> Result<Vec<UmaImageCandidate>, D3D12XError> {
    let res_handles =
        collect_source_image_handles(tables, dev_handle, recorded_ops, live_guest_mem, desc_cache);
    let image_sync_map = tables.devices.get(&dev_handle).map(|dev| &dev.image_sync);
    let mut candidates = Vec::with_capacity(res_handles.len());
    let mut seen_images: HashSet<ImageHandle> = HashSet::with_capacity(res_handles.len());

    for res_handle in res_handles {
        let Some(res) = tables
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
        let source = if let Some(backing) = res.cpu_backing.as_ref() {
            let Some((required, _)) =
                required_image_source_bytes(&res.desc, res.gpu_va, res.byte_size, layout_calc)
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
        } else if live_guest_mem && res.is_uma_backed && res.gpu_va != 0 {
            ImageSourceInput::LiveUma
        } else {
            continue;
        };
        candidates.push(UmaImageCandidate {
            gpu_image,
            desc: res.desc,
            gpu_va: res.gpu_va,
            byte_size: res.byte_size,
            cpu_image_dirty,
            dirty_generation: sync.map_or(0, |s| s.dirty_generation),
            last_digest: sync.and_then(|s| s.last_uma_image_digest),
            source,
        });
    }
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

pub(crate) fn commit_uma_image_digests(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[ImageDigestCommit],
) {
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
        }
    }
}

pub(crate) fn mark_cpu_dirty_image(tables: &mut ObjectTables, dev_handle: u64, img: ImageHandle) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        let sync = dev.image_sync.entry(img).or_default();
        sync.cpu_image_dirty = true;
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        sync.last_uma_image_digest = None;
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
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
    }
}
