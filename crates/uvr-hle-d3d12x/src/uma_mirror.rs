// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice, PipelineStateDescriptor, PrimitiveTopology};
use uvr_runtime_core::PhysicalPageStore;

use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::collect_raw_uma_global_va_candidates;
use crate::raw_uma_heap_buffers::collect_uncovered_resource_heap_raw_uma_slices;
use crate::rectlist::expand_rectlist_vertices;
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp,
    RecordedDrawState, RecordedIndirectTarget, RootBindingView, RootViewSource,
};
use crate::state_services::D3D12XServices;
use crate::uma_image_sync::{
    ImageDigestCommit, ImageUnreadableCommit, PendingImageUpload, UmaImageCandidate,
    pack_uma_image_candidates, snapshot_uma_image_candidates,
};
use crate::uma_raw_pack::pack_raw_uma_slices;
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
    pub global_va_raw_offsets: HashMap<u64, (u64, u64)>,
    pub rectlist_draws: HashMap<usize, u64>,
    pub image_uploads: Vec<PendingImageUpload>,
    pub image_digest_commits: Vec<ImageDigestCommit>,
    pub image_unreadable_commits: Vec<ImageUnreadableCommit>,
}

pub(crate) struct UmaStagingPrep {
    pub gpu_device: Arc<dyn GraphicsDevice>,
    pub packed: PackedUmaStaging,
}

enum RectlistSource {
    PreRead(Vec<u8>),
    LiveUma { addr: u64, len: usize },
}

struct RectlistCandidate {
    op_index: usize,
    stride: usize,
    pso_descriptor: Arc<PipelineStateDescriptor>,
    source: RectlistSource,
}

pub(crate) struct UmaStagingSnapshot {
    pub(crate) gpu_device: Arc<dyn GraphicsDevice>,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    raw_slices: BTreeSet<(u64, u64)>,
    root_view_vas: BTreeSet<u64>,
    global_va_raw_vas: BTreeSet<u64>,
    rectlist_candidates: Vec<RectlistCandidate>,
    pub(crate) image_candidates: Vec<UmaImageCandidate>,
}

fn collect_table_raw_uma_slices(
    tables: &ObjectTables,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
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
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| {
        if let CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. } = desc
            && gpu_va != 0
            && size > 0
        {
            slices.extend([(gpu_va, size)]);
        }
    });
}

fn collect_draw_raw_uma_slices(
    tables: &ObjectTables,
    state: &RecordedDrawState,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    slices: &mut BTreeSet<(u64, u64)>,
    root_view_vas: &mut BTreeSet<u64>,
) {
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
        state.root_bindings(),
        live_guest_mem,
        desc_cache,
        slices,
        root_view_vas,
    );
}

fn collect_raw_uma_slices(
    tables: &ObjectTables,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> (BTreeSet<(u64, u64)>, BTreeSet<u64>) {
    let mut slices = BTreeSet::new();
    let mut root_view_vas = BTreeSet::new();
    for op in recorded_ops {
        match op {
            RecordedCmdOp::Draw { state, .. }
            | RecordedCmdOp::DrawIndexed { state, .. }
            | RecordedCmdOp::DispatchMesh { state, .. } => {
                collect_draw_raw_uma_slices(
                    tables,
                    state,
                    live_guest_mem,
                    desc_cache,
                    &mut slices,
                    &mut root_view_vas,
                );
            }
            RecordedCmdOp::Dispatch(state) => {
                collect_table_raw_uma_slices(
                    tables,
                    state.root_bindings(),
                    live_guest_mem,
                    desc_cache,
                    &mut slices,
                    &mut root_view_vas,
                );
            }
            RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
                RecordedIndirectTarget::Graphics(state) => {
                    collect_draw_raw_uma_slices(
                        tables,
                        state,
                        live_guest_mem,
                        desc_cache,
                        &mut slices,
                        &mut root_view_vas,
                    );
                }
                RecordedIndirectTarget::Compute(state) => {
                    collect_table_raw_uma_slices(
                        tables,
                        state.root_bindings(),
                        live_guest_mem,
                        desc_cache,
                        &mut slices,
                        &mut root_view_vas,
                    );
                }
            },
            RecordedCmdOp::CopyBufferRegion { .. }
            | RecordedCmdOp::CopyResource { .. }
            | RecordedCmdOp::CopyBufferToImage(_)
            | RecordedCmdOp::CopyImageToBuffer(_)
            | RecordedCmdOp::CopyImage { .. }
            | RecordedCmdOp::ResolveSubresource { .. }
            | RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::FillBuffer { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. }
            | RecordedCmdOp::WriteValue { .. } => {}
        }
    }
    (slices, root_view_vas)
}

fn snapshot_rectlist_source(
    tables: &ObjectTables,
    source: BufferSource,
    byte_offset: u64,
    byte_len: u64,
    live_guest_mem: bool,
) -> Option<RectlistSource> {
    let len = usize::try_from(byte_len).ok()?;
    if len == 0 {
        return None;
    }
    match source {
        BufferSource::RawUma { gpu_va, size } => {
            if gpu_va == 0
                || byte_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > size)
            {
                return None;
            }
            let addr = gpu_va.checked_add(byte_offset)?;
            Some(RectlistSource::LiveUma { addr, len })
        }
        BufferSource::Resource { handle, offset } => {
            let res = tables.resources.get(&handle)?;
            let total_offset = offset.checked_add(byte_offset)?;
            if let Some(backing) = res.cpu_backing.as_ref() {
                let off_usize = usize::try_from(total_offset).ok()?;
                return backing.read_at(off_usize, len).map(RectlistSource::PreRead);
            }
            if live_guest_mem && res.is_uma_backed && res.gpu_va != 0 {
                if total_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > res.byte_size)
                {
                    return None;
                }
                let addr = res.gpu_va.checked_add(total_offset)?;
                return Some(RectlistSource::LiveUma { addr, len });
            }
            None
        }
    }
}

fn snapshot_rectlist_draws(
    tables: &ObjectTables,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> Vec<RectlistCandidate> {
    let mut candidates = Vec::new();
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
        if vb.stride == 0 || state.pso_descriptor.input_elements.is_empty() {
            continue;
        }
        let (Some(byte_offset), Some(byte_len), Ok(stride)) = (
            u64::from(*first_vertex).checked_mul(u64::from(vb.stride)),
            u64::from(*vertex_count).checked_mul(u64::from(vb.stride)),
            usize::try_from(vb.stride),
        ) else {
            continue;
        };
        if let Some(source) =
            snapshot_rectlist_source(tables, vb.source, byte_offset, byte_len, live_guest_mem)
        {
            candidates.push(RectlistCandidate {
                op_index,
                stride,
                pso_descriptor: Arc::clone(&state.pso_descriptor),
                source,
            });
        }
    }
    candidates
}

fn pack_rectlist_candidates(
    candidates: Vec<RectlistCandidate>,
    entry_align: usize,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<HashMap<usize, u64>, D3D12XError> {
    let mut rectlist_draws = HashMap::new();
    for cand in candidates {
        let src_bytes = match cand.source {
            RectlistSource::PreRead(pre) => pre,
            RectlistSource::LiveUma { addr, len } => {
                let Some(live) = read_live_uma_bytes(addr, len, page_store)? else {
                    continue;
                };
                live
            }
        };
        let Some(expanded) = expand_rectlist_vertices(
            &src_bytes,
            cand.stride,
            cand.pso_descriptor.input_elements.as_slice(),
        ) else {
            continue;
        };
        let Ok(offset_u64) = append_aligned_uma_slice(bytes, entry_align, &expanded) else {
            break;
        };
        rectlist_draws.extend([(cand.op_index, offset_u64)]);
    }
    Ok(rectlist_draws)
}

pub(crate) fn snapshot_uma_staging(
    services: &D3D12XServices,
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> Result<Option<UmaStagingSnapshot>, D3D12XError> {
    let Some(gpu_device) = tables.gpu_device_for(dev_handle) else {
        return Ok(None);
    };
    let limits = &gpu_device.capabilities().limits;
    let min_cbv_align = limits.min_uniform_buffer_offset_alignment.get();
    let max_buffer_size = limits.max_buffer_size;
    let entry_align = usize::try_from(min_cbv_align)
        .ok()
        .filter(|a| a.is_power_of_two())
        .map_or(MIN_UMA_SLICE_ALIGN, |a| a.max(MIN_UMA_SLICE_ALIGN));
    let (mut raw_slices, root_view_vas) =
        collect_raw_uma_slices(tables, recorded_ops, live_guest_mem, desc_cache);
    collect_uncovered_resource_heap_raw_uma_slices(
        tables,
        dev_handle,
        recorded_ops,
        crate::raw_uma_heap_buffers::raw_uma_span_limits(gpu_device.capabilities()).1,
        &mut raw_slices,
    );
    let global_va_raw_vas =
        collect_raw_uma_global_va_candidates(tables, dev_handle, recorded_ops, live_guest_mem);
    let rectlist_candidates = snapshot_rectlist_draws(tables, recorded_ops, live_guest_mem);
    let layout_calc = services.surface_layout_calculator();
    let image_candidates = snapshot_uma_image_candidates(
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        layout_calc.as_deref(),
        desc_cache,
    )?;
    if raw_slices.is_empty()
        && root_view_vas.is_empty()
        && global_va_raw_vas.is_empty()
        && rectlist_candidates.is_empty()
        && image_candidates.is_empty()
    {
        return Ok(None);
    }
    Ok(Some(UmaStagingSnapshot {
        gpu_device,
        entry_align,
        max_buffer_size,
        raw_slices,
        root_view_vas,
        global_va_raw_vas,
        rectlist_candidates,
        image_candidates,
    }))
}

fn append_bounded_uma_va(
    gpu_va: u64,
    entry_align: usize,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<Option<(u64, u64)>, D3D12XError> {
    let Some(slice_bytes) = read_live_uma_bounded(gpu_va, MAX_ROOT_VIEW_UMA_BYTES, page_store)?
    else {
        return Ok(None);
    };
    let offset_u64 = append_aligned_uma_slice(bytes, entry_align, &slice_bytes)?;
    let len_u64 = u64::try_from(slice_bytes.len()).map_err(|_| D3D12XError::OutOfMemory)?;
    Ok(Some((offset_u64, len_u64)))
}

pub(crate) fn pack_uma_staging(
    services: &D3D12XServices,
    snapshot: UmaStagingSnapshot,
) -> Result<Option<UmaStagingPrep>, D3D12XError> {
    let page_store_arc = services.physical_page_store();
    let page_store = page_store_arc.as_deref();
    let layout_calc_arc = services.surface_layout_calculator();
    let layout_calc = layout_calc_arc.as_deref();
    let mut bytes = Vec::new();
    let offsets = pack_raw_uma_slices(
        &snapshot.raw_slices,
        snapshot.entry_align,
        snapshot.max_buffer_size,
        page_store,
        &mut bytes,
    )?;
    let mut root_view_entries = Vec::with_capacity(snapshot.root_view_vas.len());
    for gpu_va in snapshot.root_view_vas {
        if let Some(entry) =
            append_bounded_uma_va(gpu_va, snapshot.entry_align, page_store, &mut bytes)?
        {
            root_view_entries.push((gpu_va, entry));
        } else if services.should_log_unreadable_root_view(gpu_va) {
            eprintln!("uvr-hle-d3d12x: unreadable raw UMA root view VA 0x{gpu_va:x}");
        }
    }
    let mut global_va_raw_offsets = HashMap::with_capacity(snapshot.global_va_raw_vas.len());
    for gpu_va in snapshot.global_va_raw_vas {
        if let Some(entry) =
            append_bounded_uma_va(gpu_va, snapshot.entry_align, page_store, &mut bytes)?
        {
            global_va_raw_offsets.extend([(gpu_va, entry)]);
        }
    }
    let rectlist_draws = pack_rectlist_candidates(
        snapshot.rectlist_candidates,
        snapshot.entry_align,
        page_store,
        &mut bytes,
    )?;
    let images = pack_uma_image_candidates(
        &snapshot.image_candidates,
        layout_calc,
        page_store,
        &mut bytes,
    )?;
    if bytes.is_empty() && images.digest_commits.is_empty() && images.unreadable_commits.is_empty()
    {
        return Ok(None);
    }
    Ok(Some(UmaStagingPrep {
        gpu_device: snapshot.gpu_device,
        packed: PackedUmaStaging {
            bytes,
            offsets,
            root_view_offsets: root_view_entries.into_iter().collect(),
            global_va_raw_offsets,
            rectlist_draws,
            image_uploads: images.uploads,
            image_digest_commits: images.digest_commits,
            image_unreadable_commits: images.unreadable_commits,
        },
    }))
}

#[cfg(test)]
#[path = "tests_uma_mirror.rs"]
mod tests;
