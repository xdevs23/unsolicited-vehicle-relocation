// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GraphicsDevice, MemoryRole, PrimitiveTopology,
};
use uvr_runtime_core::PhysicalPageStore;

use crate::error::D3D12XError;
use crate::queue_ops_descriptors::collect_table_descriptors;
use crate::rectlist::expand_rectlist_vertices;
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, D3D12XInner, ObjectTables, RecordedCmdOp,
    RootBindingView, RootViewSource, TableScanLimit,
};
use crate::uma_image_sync::{ImageDigestCommit, PendingImageUpload, pack_uma_image_uploads};
use crate::uma_read::{append_aligned_uma_slice, read_live_uma_bounded, read_live_uma_bytes};

const MIN_UMA_SLICE_ALIGN: usize = 16;
const MAX_ROOT_VIEW_UMA_BYTES: usize = 4096 * 16;

#[derive(Clone, Copy)]
pub(crate) struct UmaStagingView<'a> {
    pub buffer: BufferHandle,
    pub offsets: &'a HashMap<(u64, u64), u64>,
    pub root_view_offsets: &'a HashMap<u64, (u64, u64)>,
    pub rectlist_draws: &'a HashMap<usize, u64>,
}

impl UmaStagingView<'_> {
    #[must_use]
    pub fn resolve(self, gpu_va: u64, size: u64) -> Option<(BufferHandle, u64)> {
        self.offsets
            .get(&(gpu_va, size))
            .copied()
            .map(|offset| (self.buffer, offset))
    }

    #[must_use]
    pub fn resolve_root_view(self, gpu_va: u64) -> Option<(BufferHandle, u64, u64)> {
        self.root_view_offsets
            .get(&gpu_va)
            .copied()
            .map(|(offset, range)| (self.buffer, offset, range))
    }

    #[must_use]
    pub fn resolve_rectlist(self, op_index: usize) -> Option<(BufferHandle, u64)> {
        self.rectlist_draws
            .get(&op_index)
            .copied()
            .map(|offset| (self.buffer, offset))
    }
}

pub(crate) struct PackedUmaStaging {
    pub bytes: Vec<u8>,
    pub offsets: HashMap<(u64, u64), u64>,
    pub root_view_offsets: HashMap<u64, (u64, u64)>,
    pub rectlist_draws: HashMap<usize, u64>,
    pub image_uploads: Vec<PendingImageUpload>,
    pub image_digest_commits: Vec<ImageDigestCommit>,
}

pub(crate) struct UmaStagingPrep {
    pub gpu_device: Arc<dyn GraphicsDevice>,
    pub packed: PackedUmaStaging,
    pub alloc_size: Option<u64>,
}

fn collect_table_raw_uma_slices(
    tables: &ObjectTables,
    dev_handle: u64,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    slices: &mut BTreeSet<(u64, u64)>,
    root_view_vas: &mut BTreeSet<u64>,
) {
    for view in bindings.root_views {
        if let RootViewSource::RawUma { gpu_va } = view.source
            && gpu_va != 0
        {
            root_view_vas.extend([gpu_va]);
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
            if let CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size } = desc
                && gpu_va != 0
                && size > 0
            {
                slices.extend([(gpu_va, size)]);
            }
        }
    }
}

fn collect_raw_uma_slices(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> (BTreeSet<(u64, u64)>, BTreeSet<u64>) {
    let mut slices = BTreeSet::new();
    let mut root_view_vas = BTreeSet::new();
    for op in recorded_ops {
        match op {
            RecordedCmdOp::Draw { state, .. } | RecordedCmdOp::DrawIndexed { state, .. } => {
                for vb in state.vertex_buffers.iter().flatten() {
                    if let BufferSource::RawUma { gpu_va, size } = vb.source
                        && gpu_va != 0
                        && size > 0
                    {
                        slices.extend([(gpu_va, size)]);
                    }
                }
                if let Some(BoundIndexBuffer {
                    source: BufferSource::RawUma { gpu_va, size },
                    ..
                }) = state.index_buffer
                    && gpu_va != 0
                    && size > 0
                {
                    slices.extend([(gpu_va, size)]);
                }
                collect_table_raw_uma_slices(
                    tables,
                    dev_handle,
                    state.root_bindings(),
                    live_guest_mem,
                    &mut slices,
                    &mut root_view_vas,
                );
            }
            RecordedCmdOp::Dispatch(state) => {
                collect_table_raw_uma_slices(
                    tables,
                    dev_handle,
                    state.root_bindings(),
                    live_guest_mem,
                    &mut slices,
                    &mut root_view_vas,
                );
            }
            RecordedCmdOp::CopyBufferRegion { .. }
            | RecordedCmdOp::CopyResource { .. }
            | RecordedCmdOp::CopyBufferToImage(_)
            | RecordedCmdOp::CopyImageToBuffer(_)
            | RecordedCmdOp::CopyImage { .. }
            | RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. } => {}
        }
    }
    (slices, root_view_vas)
}

fn read_rectlist_source_bytes(
    tables: &ObjectTables,
    source: BufferSource,
    byte_offset: u64,
    byte_len: u64,
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    let Ok(len) = usize::try_from(byte_len) else {
        return Ok(None);
    };
    if len == 0 {
        return Ok(None);
    }
    match source {
        BufferSource::RawUma { gpu_va, size } => {
            if gpu_va == 0
                || byte_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > size)
            {
                return Ok(None);
            }
            let Some(addr) = gpu_va.checked_add(byte_offset) else {
                return Ok(None);
            };
            read_live_uma_bytes(addr, len, page_store)
        }
        BufferSource::Resource { handle, offset } => {
            let Some(res) = tables.resources.get(&handle) else {
                return Ok(None);
            };
            let Some(total_offset) = offset.checked_add(byte_offset) else {
                return Ok(None);
            };
            if let Some(backing) = res.cpu_backing.as_ref() {
                let Some(off_usize) = usize::try_from(total_offset).ok() else {
                    return Ok(None);
                };
                return Ok(backing.read_at(off_usize, len));
            }
            if live_guest_mem && res.is_uma_backed && res.gpu_va != 0 {
                if total_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > res.byte_size)
                {
                    return Ok(None);
                }
                let Some(addr) = res.gpu_va.checked_add(total_offset) else {
                    return Ok(None);
                };
                return read_live_uma_bytes(addr, len, page_store);
            }
            Ok(None)
        }
    }
}

fn pack_rectlist_draws(
    tables: &ObjectTables,
    recorded_ops: &[RecordedCmdOp],
    entry_align: usize,
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<HashMap<usize, u64>, D3D12XError> {
    let mut rectlist_draws = HashMap::new();
    for (op_index, op) in recorded_ops.iter().enumerate() {
        let RecordedCmdOp::Draw {
            state,
            vertex_count,
            first_vertex,
            ..
        } = op
        else {
            continue;
        };
        if state.variant.primitive_topology != PrimitiveTopology::RectList
            || *vertex_count < 3
            || !vertex_count.is_multiple_of(3)
        {
            continue;
        }
        let Some(Some(vb)) = state.vertex_buffers.first() else {
            continue;
        };
        if vb.stride == 0 {
            continue;
        }
        let input_elements = state.pso_descriptor.input_elements.as_slice();
        if input_elements.is_empty() {
            continue;
        }
        let (Some(byte_offset), Some(byte_len), Ok(stride_usize)) = (
            u64::from(*first_vertex).checked_mul(u64::from(vb.stride)),
            u64::from(*vertex_count).checked_mul(u64::from(vb.stride)),
            usize::try_from(vb.stride),
        ) else {
            continue;
        };
        let Some(src_bytes) = read_rectlist_source_bytes(
            tables,
            vb.source,
            byte_offset,
            byte_len,
            live_guest_mem,
            page_store,
        )?
        else {
            continue;
        };
        let Some(expanded) = expand_rectlist_vertices(&src_bytes, stride_usize, input_elements)
        else {
            continue;
        };
        let Ok(offset_u64) = append_aligned_uma_slice(bytes, entry_align, &expanded) else {
            break;
        };
        rectlist_draws.extend([(op_index, offset_u64)]);
    }
    Ok(rectlist_draws)
}

fn pack_raw_uma_slices(
    inner: &D3D12XInner,
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    min_cbv_align: u64,
    live_guest_mem: bool,
) -> Result<Option<PackedUmaStaging>, D3D12XError> {
    let layout_calc = inner.surface_layout_calculator();
    let page_store = inner.physical_page_store();
    let (slices, root_view_vas) =
        collect_raw_uma_slices(tables, dev_handle, recorded_ops, live_guest_mem);
    let entry_align = usize::try_from(min_cbv_align)
        .ok()
        .filter(|a| a.is_power_of_two())
        .map_or(MIN_UMA_SLICE_ALIGN, |a| a.max(MIN_UMA_SLICE_ALIGN));
    let mut bytes = Vec::new();
    let mut entries = Vec::with_capacity(slices.len());
    for (gpu_va, size) in slices {
        let Ok(len) = usize::try_from(size) else {
            continue;
        };
        let Some(slice_bytes) = read_live_uma_bytes(gpu_va, len, page_store)? else {
            continue;
        };
        let offset_u64 = append_aligned_uma_slice(&mut bytes, entry_align, &slice_bytes)?;
        entries.push(((gpu_va, size), offset_u64));
    }
    let mut root_view_entries = Vec::with_capacity(root_view_vas.len());
    for gpu_va in root_view_vas {
        let Some(slice_bytes) = read_live_uma_bounded(gpu_va, MAX_ROOT_VIEW_UMA_BYTES, page_store)?
        else {
            if inner.should_log_unreadable_root_view(gpu_va) {
                eprintln!("uvr-hle-d3d12x: unreadable raw UMA root view VA 0x{gpu_va:x}");
            }
            continue;
        };
        let offset_u64 = append_aligned_uma_slice(&mut bytes, entry_align, &slice_bytes)?;
        let len_u64 = u64::try_from(slice_bytes.len()).map_err(|_| D3D12XError::OutOfMemory)?;
        root_view_entries.push((gpu_va, (offset_u64, len_u64)));
    }
    let rectlist_draws = pack_rectlist_draws(
        tables,
        recorded_ops,
        entry_align,
        live_guest_mem,
        page_store,
        &mut bytes,
    )?;
    let images = pack_uma_image_uploads(
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        layout_calc,
        page_store,
        &mut bytes,
    )?;
    if bytes.is_empty() && images.digest_commits.is_empty() {
        return Ok(None);
    }
    let offsets = entries.into_iter().collect();
    let root_view_offsets = root_view_entries.into_iter().collect();
    Ok(Some(PackedUmaStaging {
        bytes,
        offsets,
        root_view_offsets,
        rectlist_draws,
        image_uploads: images.uploads,
        image_digest_commits: images.digest_commits,
    }))
}

pub(crate) fn prepare_uma_staging(
    inner: &D3D12XInner,
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> Result<Option<UmaStagingPrep>, D3D12XError> {
    let Some(gpu_device) = tables.gpu_device_for(dev_handle) else {
        return Ok(None);
    };
    let min_cbv_align = gpu_device
        .capabilities()
        .limits
        .min_uniform_buffer_offset_alignment
        .get();
    let Some(packed) = pack_raw_uma_slices(
        inner,
        tables,
        dev_handle,
        recorded_ops,
        min_cbv_align,
        live_guest_mem,
    )?
    else {
        return Ok(None);
    };
    let required_size = u64::try_from(packed.bytes.len()).map_err(|_| D3D12XError::OutOfMemory)?;
    let existing_cap = tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.uma_staging_buffer)
        .map_or(0, |(_, cap)| cap);
    let alloc_size = (required_size > 0 && existing_cap < required_size).then_some(required_size);
    Ok(Some(UmaStagingPrep {
        gpu_device,
        packed,
        alloc_size,
    }))
}

pub(crate) fn allocate_new_uma_staging(
    uma_prep: Option<&UmaStagingPrep>,
) -> Result<Option<(BufferHandle, u64)>, D3D12XError> {
    if let Some(prep) = uma_prep
        && let Some(alloc_size) = prep.alloc_size
    {
        Ok(Some((
            create_uma_staging_buffer(prep.gpu_device.as_ref(), alloc_size)?,
            alloc_size,
        )))
    } else {
        Ok(None)
    }
}

pub(crate) fn create_uma_staging_buffer(
    gpu_device: &dyn GraphicsDevice,
    byte_size: u64,
) -> Result<BufferHandle, D3D12XError> {
    let size = NonZeroU64::new(byte_size).ok_or(D3D12XError::InvalidArgument)?;
    let desc = BufferDesc {
        size,
        usage: BufferUsageFlags::VERTEX
            | BufferUsageFlags::INDEX
            | BufferUsageFlags::UNIFORM
            | BufferUsageFlags::STORAGE
            | BufferUsageFlags::TRANSFER_SRC
            | BufferUsageFlags::TRANSFER_DST,
        role: MemoryRole::Upload,
    };
    gpu_device.create_buffer(&desc).map_err(D3D12XError::from)
}

pub(crate) fn install_uma_staging_buffer(
    tables: &mut ObjectTables,
    dev_handle: u64,
    new_staging: Option<(BufferHandle, u64)>,
) -> (Option<BufferHandle>, Option<BufferHandle>) {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return (None, new_staging.map(|(buf, _)| buf));
    };
    match (new_staging, dev.uma_staging_buffer) {
        (Some((new_buf, new_cap)), Some((old_buf, old_cap))) if old_cap >= new_cap => {
            (Some(old_buf), Some(new_buf))
        }
        (Some((new_buf, new_cap)), old) => {
            dev.uma_staging_buffer = Some((new_buf, new_cap));
            (Some(new_buf), old.map(|(old_buf, _)| old_buf))
        }
        (None, Some((buf, _))) => (Some(buf), None),
        (None, None) => (None, None),
    }
}

pub(crate) fn destroy_uma_staging_buffer(gpu_device: &dyn GraphicsDevice, buffer: BufferHandle) {
    if let Err(err) = gpu_device.destroy_buffer(buffer) {
        eprintln!("uvr-hle-d3d12x: destroy UMA staging buffer failed: {err}");
    }
}

#[cfg(test)]
#[path = "tests_uma_mirror.rs"]
mod tests;
