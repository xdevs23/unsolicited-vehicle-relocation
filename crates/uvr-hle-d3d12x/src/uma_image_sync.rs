// SPDX-License-Identifier: MIT

#[path = "uma_image_commit.rs"]
mod commit;
#[path = "uma_image_sources.rs"]
mod sources;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{
    BarrierStage, BufferHandle, BufferImageCopyOp, ImageHandle, ImageUsageFlags, MemoryBarrierOp,
    RecordedGpuOp,
};
use uvr_runtime_core::SurfaceLayoutCalculator;

pub(crate) use self::commit::{
    commit_gpu_written_images, commit_uma_image_digests, commit_uma_unreadable_images,
    mark_cpu_dirty_image, mark_remapped_image,
};
use self::sources::collect_source_image_handles;
use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::image_binding_resolve::is_redirected_to_r32_sibling;
use crate::pso_enums::decode_dxgi_format;
use crate::state::{ObjectTables, RecordedCmdOp, ResourceState};
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;
use crate::uma_image_layout::required_image_source_bytes;
pub(crate) use crate::uma_image_pack::pack_uma_image_candidates;
use crate::uma_image_stream::BackgroundImageBudget;

#[derive(Default)]
pub struct ImageSyncState {
    pub gpu_written: bool,
    pub cpu_image_dirty: bool,
    pub heap_unreadable_checked: bool,
    pub dirty_generation: u64,
    pub pending_since_seq: Option<u64>,
    pub last_write_seq: u64,
    pub last_gpu_write_seq: u64,
    pub last_uma_image_digest: Option<[u8; 32]>,
    pub last_subresource_digests: Option<Arc<[[u8; 32]]>>,
}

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
    pub budget_admitted: Option<u64>,
    pub dirty_generation: u64,
    pub last_digest: Option<[u8; 32]>,
    pub last_subresource_digests: Option<Arc<[[u8; 32]]>>,
    pub source: ImageSourceInput,
}

pub(crate) const GPU_WRITABLE_IMAGE_FLAGS: u32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

pub(crate) fn is_cpu_dirty_image_resource(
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
    if res.backing_flags.pending_cpu_image_dirty() {
        return true;
    }
    res.gpu_image
        .and_then(|img| image_sync.get(&img))
        .is_some_and(|s| s.cpu_image_dirty)
}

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
        return res.backing_flags.pending_cpu_image_dirty()
            || (res.desc.flags & GPU_WRITABLE_IMAGE_FLAGS) == 0;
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

pub(crate) struct ImageDigestCommit {
    pub resource_handle: u64,
    pub image: ImageHandle,
    pub dirty_generation: u64,
    pub digest: [u8; 32],
    pub subresource_digests: Option<Arc<[[u8; 32]]>>,
    pub uploaded: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct ImageUnreadableCommit {
    pub resource_handle: u64,
    pub image: ImageHandle,
    pub dirty_generation: u64,
}

#[derive(Default)]
pub(crate) struct PackedUmaImages {
    pub uploads: Vec<PendingImageUpload>,
    pub digest_commits: Vec<ImageDigestCommit>,
    pub unreadable_commits: Vec<ImageUnreadableCommit>,
    pub hashed_unchanged: u64,
    pub background_staged_bytes: u64,
}

#[derive(Clone, Copy)]
struct UmaImageSnapshotCtx<'a> {
    tables: &'a ObjectTables,
    dev_handle: u64,
    live_guest_mem: bool,
    layout_calc: Option<&'a dyn SurfaceLayoutCalculator>,
    max_background_bytes: u64,
    background: &'a BackgroundImageBudget,
}

fn order_background_handles(ctx: UmaImageSnapshotCtx<'_>, res_handles: &mut [u64]) {
    let Some(dev) = ctx.tables.devices.get(&ctx.dev_handle) else {
        return;
    };
    res_handles.sort_by_cached_key(|&res_handle| {
        let pending_seq = ctx
            .tables
            .resources
            .get(&res_handle)
            .and_then(|res| dev.image_sync.get(&res.gpu_image?))
            .and_then(|sync| sync.pending_since_seq)
            .unwrap_or(0);
        (pending_seq, res_handle)
    });
}

enum AdmittedSource {
    Ready(ImageSourceInput, u64, Option<u64>),
    Skip,
    BudgetFull,
}

fn admit_and_read_source(
    ctx: UmaImageSnapshotCtx<'_>,
    res: &ResourceState,
    from_resource_heap_only: bool,
) -> Result<AdmittedSource, D3D12XError> {
    let cpu_req = if res.cpu_backing.is_some() {
        let Some((required, _)) =
            required_image_source_bytes(&res.desc, res.gpu_va, res.byte_size, ctx.layout_calc)
        else {
            return Ok(AdmittedSource::Skip);
        };
        let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
        if len == 0 {
            return Ok(AdmittedSource::Skip);
        }
        Some((required, len))
    } else if ctx.live_guest_mem && res.is_uma_backed && res.gpu_va != 0 {
        None
    } else {
        return Ok(AdmittedSource::Skip);
    };
    let est_bytes = cpu_req.map_or_else(
        || {
            required_image_source_bytes(&res.desc, res.gpu_va, res.byte_size, ctx.layout_calc)
                .map_or(res.byte_size, |(req, _)| req)
        },
        |(req, _)| req,
    );
    let Some((required, len)) = cpu_req else {
        return Ok(AdmittedSource::Ready(
            ImageSourceInput::LiveUma,
            est_bytes,
            None,
        ));
    };
    let budget_admitted = if from_resource_heap_only {
        if !ctx.background.try_admit(required) {
            return Ok(if ctx.background.is_full() {
                AdmittedSource::BudgetFull
            } else {
                AdmittedSource::Skip
            });
        }
        Some(required)
    } else {
        None
    };
    let Some(backing) = res.cpu_backing.as_ref() else {
        if let Some(admitted) = budget_admitted {
            ctx.background.refund(admitted);
        }
        return Ok(AdmittedSource::Skip);
    };
    let read_started = from_resource_heap_only.then(Instant::now);
    let pre = backing.read_at(0, len);
    if let Some(started) = read_started {
        ctx.background.add_elapsed(started.elapsed());
    }
    let Some(pre) = pre else {
        if let Some(admitted) = budget_admitted {
            ctx.background.refund(admitted);
        }
        return Ok(AdmittedSource::Skip);
    };
    Ok(AdmittedSource::Ready(
        ImageSourceInput::PreRead(pre),
        required,
        budget_admitted,
    ))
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
    let mut selected_bytes = 0u64;
    for &res_handle in res_handles {
        if from_resource_heap_only
            && selected_bytes > 0
            && selected_bytes >= ctx.max_background_bytes
        {
            break;
        }
        let Some(res) = ctx
            .tables
            .resources
            .get(&res_handle)
            .filter(|r| r.desc.sample_desc.count <= 1)
        else {
            continue;
        };
        let Some(gpu_image) = res.gpu_image.filter(|&img| !seen_images.contains(&img)) else {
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
            && (sync
                .is_some_and(|s| s.last_uma_image_digest.is_some() || s.heap_unreadable_checked)
                || is_redirected_to_r32_sibling(ctx.tables, res_handle))
        {
            continue;
        }
        let (source, est_bytes, budget_admitted) =
            match admit_and_read_source(ctx, res, from_resource_heap_only)? {
                AdmittedSource::Ready(src, est, adm) => (src, est, adm),
                AdmittedSource::Skip => continue,
                AdmittedSource::BudgetFull => break,
            };
        seen_images.extend([gpu_image]);
        let is_depth_stencil = res
            .gpu_image_usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            || res.backing_flags.used_as_dsv()
            || (res.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
            || decode_dxgi_format(res.desc.format).is_depth_stencil();
        if budget_admitted.is_some() {
            selected_bytes = selected_bytes.saturating_add(est_bytes);
        }
        candidates.push(UmaImageCandidate {
            resource_handle: res_handle,
            gpu_image,
            desc: res.desc,
            is_depth_stencil,
            gpu_va: res.gpu_va,
            byte_size: res.byte_size,
            cpu_image_dirty,
            from_resource_heap_only,
            budget_admitted,
            dirty_generation: sync.map_or(0, |s| s.dirty_generation),
            last_digest: sync.and_then(|s| s.last_uma_image_digest),
            last_subresource_digests: sync.and_then(|s| s.last_subresource_digests.clone()),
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
    background: &BackgroundImageBudget,
) -> Result<Vec<UmaImageCandidate>, D3D12XError> {
    let (explicit_handles, mut heap_handles) =
        collect_source_image_handles(tables, dev_handle, recorded_ops, live_guest_mem, desc_cache);
    let total = explicit_handles.len() + heap_handles.len();
    let mut candidates = Vec::with_capacity(explicit_handles.len());
    let mut seen_images: HashSet<ImageHandle> = HashSet::with_capacity(total);
    let ctx = UmaImageSnapshotCtx {
        tables,
        dev_handle,
        live_guest_mem,
        layout_calc,
        max_background_bytes: tables.gpu_device_for(dev_handle).map_or(0, |gpu_dev| {
            uma_image_chunk_budget_bytes(gpu_dev.capabilities())
        }),
        background,
    };
    order_background_handles(ctx, &mut heap_handles);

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
