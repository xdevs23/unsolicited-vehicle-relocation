// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::{
    BarrierStage, BufferHandle, BufferImageCopyOp, ImageHandle, MemoryBarrierOp, RecordedGpuOp,
};
use uvr_runtime_core::{PhysicalPageStore, SurfaceLayoutCalculator};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12ResourceDesc, effective_mip_levels, format_block_extent, format_bytes_per_element,
};
use crate::error::D3D12XError;
use crate::queue_ops_descriptors::collect_table_descriptors;
use crate::resource_alloc::{is_linear_texture_layout, resolve_surface_desc_for_resource};
use crate::resource_subresource::{
    append_tight_linear_rows, compute_linear_subresource_layout, mip_dimensions,
};
use crate::state::{
    CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp, ResourceState, RootBindingView,
    RootViewSource, TableScanLimit,
};
use crate::uma_read::read_live_uma_bytes;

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

const fn image_staging_align(bpe: usize) -> Option<usize> {
    if bpe == 0 {
        return None;
    }
    let mut x = 4usize;
    let mut y = bpe;
    while y != 0 {
        let rem = x % y;
        x = y;
        y = rem;
    }
    (4 / x).checked_mul(bpe)
}

fn collect_pipeline_source_images(
    tables: &ObjectTables,
    dev_handle: u64,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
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
    for &(param_idx, base_gpu_handle) in bindings.root_tables {
        let slot_limit = match tables.effective_table_slot_limit(
            dev_handle,
            bindings.pipeline_digest,
            bindings.variant,
            bindings.root_signature,
            param_idx,
        ) {
            TableScanLimit::Skip => continue,
            TableScanLimit::Bounded(n) => Some(n),
            TableScanLimit::Unbounded => None,
        };
        for (_, desc) in collect_table_descriptors(
            tables,
            dev_handle,
            base_gpu_handle,
            live_guest_mem,
            slot_limit,
        ) {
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
            | RecordedCmdOp::MemoryBarrier { .. } => None,
        };
        if let Some(bindings) = bindings {
            collect_pipeline_source_images(
                tables,
                dev_handle,
                bindings,
                live_guest_mem,
                &mut handles,
            );
        }
    }
    handles.sort_unstable();
    handles.dedup();
    handles
}

fn image_array_layers(desc: &D3D12ResourceDesc) -> u32 {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    }
}

fn required_image_source_bytes(
    res: &ResourceState,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Option<(u64, u64)> {
    if is_linear_texture_layout(&res.desc) {
        let mips = effective_mip_levels(&res.desc).max(1);
        let layers = image_array_layers(&res.desc);
        let last = compute_linear_subresource_layout(&res.desc, mips - 1, layers - 1)?;
        return Some((
            last.offset_bytes
                .checked_add(last.size_bytes)?
                .min(res.byte_size),
            res.gpu_va,
        ));
    }
    let (surface_desc, aligned_read_va) =
        resolve_surface_desc_for_resource(&res.desc, res.gpu_va, layout_calc)?;
    let layout = layout_calc?.compute_layout(&surface_desc).ok()?;
    Some((layout.total_bytes.min(res.byte_size), aligned_read_va))
}

fn read_image_source_bytes(
    res: &ResourceState,
    live_guest_mem: bool,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    let Some((required, read_va)) = required_image_source_bytes(res, layout_calc) else {
        return Ok(None);
    };
    let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
    if len == 0 {
        return Ok(None);
    }
    if let Some(backing) = res.cpu_backing.as_ref() {
        return Ok(backing.read_at(0, len));
    }
    if live_guest_mem && res.is_uma_backed && read_va != 0 {
        return read_live_uma_bytes(read_va, len, page_store);
    }
    Ok(None)
}

fn align_staging_offset(bytes: &[u8], align: usize) -> Option<(usize, u64)> {
    let aligned = bytes.len().checked_next_multiple_of(align)?;
    let offset = u64::try_from(aligned).ok()?;
    Some((aligned, offset))
}

fn pack_linear_image(
    desc: &D3D12ResourceDesc,
    gpu_image: ImageHandle,
    src_bytes: &[u8],
    bytes: &mut Vec<u8>,
    uploads: &mut Vec<PendingImageUpload>,
) -> Option<()> {
    let mips = effective_mip_levels(desc).max(1);
    let array_layers = image_array_layers(desc);
    let bpe = usize::try_from(format_bytes_per_element(desc.format))
        .ok()
        .filter(|&v| v > 0)?;
    let align = image_staging_align(bpe)?;

    for array_layer in 0..array_layers {
        for mip in 0..mips {
            let sub = compute_linear_subresource_layout(desc, mip, array_layer)?;
            let src_off = usize::try_from(sub.offset_bytes).ok()?;
            let sub_len = usize::try_from(sub.size_bytes).ok()?;
            let slice = src_bytes.get(src_off..src_off.checked_add(sub_len)?)?;
            let (aligned, buffer_offset) = align_staging_offset(bytes, align)?;
            bytes.resize(aligned, 0);
            let (row_length_texels, image_height_texels) = if sub.row_pitch.is_multiple_of(sub.bpe)
            {
                let row_len =
                    u32::try_from((sub.row_pitch / sub.bpe).checked_mul(sub.block_w)?).ok()?;
                let img_h = u32::try_from(sub.elem_rows.checked_mul(sub.block_h)?).ok()?;
                bytes.extend_from_slice(slice);
                (row_len, img_h)
            } else {
                append_tight_linear_rows(&sub, slice, bytes).then_some((0, 0))?
            };
            uploads.push(PendingImageUpload {
                buffer_offset,
                row_length_texels,
                image_height_texels,
                image: gpu_image,
                mip_level: mip,
                array_layer,
                image_offset: [0, 0, 0],
                image_extent: [sub.mip_w, sub.mip_h, sub.mip_d],
            });
        }
    }
    Some(())
}

fn pack_tiled_image(
    res: &ResourceState,
    gpu_image: ImageHandle,
    src_bytes: &[u8],
    calc: &dyn SurfaceLayoutCalculator,
    bytes: &mut Vec<u8>,
    uploads: &mut Vec<PendingImageUpload>,
) -> Option<()> {
    let (surface_desc, _) = resolve_surface_desc_for_resource(&res.desc, res.gpu_va, Some(calc))?;
    let desc = &res.desc;
    let (block_w, block_h) = format_block_extent(desc.format);
    let bpe = format_bytes_per_element(desc.format);
    let bpe_usize = usize::try_from(bpe).ok().filter(|&v| v > 0)?;
    let align = image_staging_align(bpe_usize)?;
    let mips = surface_desc.mip_levels.max(1);
    let array_layers = surface_desc.array_layers.max(1);

    for array_layer in 0..array_layers {
        for mip in 0..mips {
            let subresource = array_layer.checked_mul(mips)?.checked_add(mip)?;
            let (mip_w, mip_h, mip_d) = mip_dimensions(desc, mip)?;
            let row_pitch = u64::from(mip_w).div_ceil(block_w).checked_mul(bpe)?;
            let slice_pitch = row_pitch.checked_mul(u64::from(mip_h).div_ceil(block_h))?;
            let total_len = usize::try_from(slice_pitch.checked_mul(u64::from(mip_d))?).ok()?;
            let (aligned, buffer_offset) = align_staging_offset(bytes, align)?;
            let end = aligned.checked_add(total_len)?;
            bytes.try_reserve(end - bytes.len()).ok()?;
            bytes.resize(end, 0);
            calc.detile_subresource(
                &surface_desc,
                subresource,
                src_bytes,
                &mut bytes[aligned..end],
                row_pitch,
                slice_pitch,
            )
            .ok()?;
            uploads.push(PendingImageUpload {
                buffer_offset,
                row_length_texels: 0,
                image_height_texels: 0,
                image: gpu_image,
                mip_level: mip,
                array_layer,
                image_offset: [0, 0, 0],
                image_extent: [mip_w, mip_h, mip_d],
            });
        }
    }
    Some(())
}

pub(crate) fn pack_uma_image_uploads(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    let candidates = collect_source_image_handles(tables, dev_handle, recorded_ops, live_guest_mem);
    let image_sync_map = tables.devices.get(&dev_handle).map(|dev| &dev.image_sync);
    let mut uploads = Vec::new();
    let mut digest_commits = Vec::new();
    let mut seen_images: HashSet<ImageHandle> = HashSet::with_capacity(candidates.len());

    for res_handle in candidates {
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
        let dirty_generation = sync.map_or(0, |s| s.dirty_generation);
        let last_digest = sync.and_then(|s| s.last_uma_image_digest);
        if !cpu_image_dirty && (gpu_written || (res.desc.flags & GPU_WRITABLE_IMAGE_FLAGS) != 0) {
            continue;
        }
        let Some(src_bytes) =
            read_image_source_bytes(res, live_guest_mem, layout_calc, page_store)?
        else {
            continue;
        };
        let digest = *blake3::hash(&src_bytes).as_bytes();
        if !cpu_image_dirty && last_digest == Some(digest) {
            continue;
        }
        let (byte_checkpoint, upload_checkpoint) = (bytes.len(), uploads.len());
        let packed = if is_linear_texture_layout(&res.desc) {
            pack_linear_image(&res.desc, gpu_image, &src_bytes, bytes, &mut uploads)
        } else {
            layout_calc.and_then(|calc| {
                pack_tiled_image(res, gpu_image, &src_bytes, calc, bytes, &mut uploads)
            })
        };
        if packed.is_some() {
            digest_commits.push(ImageDigestCommit {
                image: gpu_image,
                dirty_generation,
                digest,
            });
        } else {
            bytes.truncate(byte_checkpoint);
            uploads.truncate(upload_checkpoint);
        }
    }

    Ok(PackedUmaImages {
        uploads,
        digest_commits,
    })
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
