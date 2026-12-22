// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};

use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::collect_raw_uma_global_va_candidates;
use crate::raw_uma_heap_buffers::{
    UncoveredHeapStaging, collect_uncovered_resource_heap_raw_uma_slices, raw_uma_span_limits,
};
use crate::rectlist::{RectlistCandidate, pack_rectlist_candidates, snapshot_rectlist_draws};
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp,
    RecordedDrawState, RecordedIndirectTarget, RootBindingView, RootViewSource,
};
use crate::state_services::D3D12XServices;
use crate::uma_image_layout::PreparedImageLayout;
use crate::uma_image_pack::pack_uma_image_candidates_prepared;
use crate::uma_image_sync::{
    ImageDigestCommit, ImageUnreadableCommit, PendingImageUpload, UmaImageCandidate,
    pack_uma_image_candidates, snapshot_uma_image_candidates,
};
use crate::uma_raw_pack::{pack_bounded_uma_vas, pack_raw_uma_slices};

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

pub(crate) struct UmaStagingSnapshot {
    pub(crate) gpu_device: Arc<dyn GraphicsDevice>,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    raw_slices: BTreeSet<(u64, u64)>,
    vb_ib_raw_slices: BTreeSet<(u64, u64)>,
    root_view_vas: BTreeSet<u64>,
    global_va_raw_vas: BTreeSet<u64>,
    rectlist_candidates: Vec<RectlistCandidate>,
    pub(crate) image_candidates: Vec<UmaImageCandidate>,
    pub(crate) prepared_image_layouts: Option<Vec<PreparedImageLayout>>,
    pub(crate) has_pooled_chunk_staging: bool,
}

#[derive(Default)]
struct CollectedRawUmaSlices {
    raw_slices: BTreeSet<(u64, u64)>,
    vb_ib_raw_slices: BTreeSet<(u64, u64)>,
    root_view_vas: BTreeSet<u64>,
}

fn collect_table_raw_uma_slices(
    tables: &ObjectTables,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    collected: &mut CollectedRawUmaSlices,
) {
    for view in bindings.root_views {
        if let RootViewSource::RawUma { gpu_va } = view.source
            && gpu_va != 0
        {
            collected.root_view_vas.extend([gpu_va]);
        }
    }
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| {
        if let CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. } = desc
            && gpu_va != 0
            && size > 0
        {
            collected.raw_slices.extend([(gpu_va, size)]);
        }
    });
}

fn collect_draw_raw_uma_slices(
    tables: &ObjectTables,
    state: &RecordedDrawState,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    collected: &mut CollectedRawUmaSlices,
) {
    for vb in state.vertex_buffers.iter().flatten() {
        if let BufferSource::RawUma { gpu_va, size } = vb.source
            && gpu_va != 0
            && size > 0
        {
            collected.vb_ib_raw_slices.extend([(gpu_va, size)]);
        }
    }
    if let Some(BoundIndexBuffer {
        source: BufferSource::RawUma { gpu_va, size },
        ..
    }) = state.index_buffer
        && gpu_va != 0
        && size > 0
    {
        collected.vb_ib_raw_slices.extend([(gpu_va, size)]);
    }
    collect_table_raw_uma_slices(
        tables,
        state.root_bindings(),
        live_guest_mem,
        desc_cache,
        collected,
    );
}

fn collect_raw_uma_slices(
    tables: &ObjectTables,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> CollectedRawUmaSlices {
    let mut collected = CollectedRawUmaSlices::default();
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
                    &mut collected,
                );
            }
            RecordedCmdOp::Dispatch(state) => {
                collect_table_raw_uma_slices(
                    tables,
                    state.root_bindings(),
                    live_guest_mem,
                    desc_cache,
                    &mut collected,
                );
            }
            RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
                RecordedIndirectTarget::Graphics(state) => {
                    collect_draw_raw_uma_slices(
                        tables,
                        state,
                        live_guest_mem,
                        desc_cache,
                        &mut collected,
                    );
                }
                RecordedIndirectTarget::Compute(state) => {
                    collect_table_raw_uma_slices(
                        tables,
                        state.root_bindings(),
                        live_guest_mem,
                        desc_cache,
                        &mut collected,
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
    collected
}

pub(crate) fn snapshot_uma_staging(
    services: &D3D12XServices,
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    uncovered_heap_staging: UncoveredHeapStaging,
    desc_cache: &mut DescriptorTableCache,
) -> Result<Option<UmaStagingSnapshot>, D3D12XError> {
    let Some(gpu_device) = tables.gpu_device_for(dev_handle) else {
        return Ok(None);
    };
    let caps = gpu_device.capabilities();
    let min_cbv_align = caps.limits.min_uniform_buffer_offset_alignment.get();
    let (_, max_buffer_size) = raw_uma_span_limits(caps);
    let entry_align = usize::try_from(min_cbv_align)
        .ok()
        .filter(|a| a.is_power_of_two())
        .map_or(MIN_UMA_SLICE_ALIGN, |a| a.max(MIN_UMA_SLICE_ALIGN));
    let mut collected = collect_raw_uma_slices(tables, recorded_ops, live_guest_mem, desc_cache);
    if uncovered_heap_staging == UncoveredHeapStaging::Collect {
        collect_uncovered_resource_heap_raw_uma_slices(
            tables,
            dev_handle,
            recorded_ops,
            max_buffer_size,
            &mut collected.raw_slices,
        );
    }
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
    if collected.raw_slices.is_empty()
        && collected.vb_ib_raw_slices.is_empty()
        && collected.root_view_vas.is_empty()
        && global_va_raw_vas.is_empty()
        && rectlist_candidates.is_empty()
        && image_candidates.is_empty()
    {
        return Ok(None);
    }
    let has_pooled_chunk_staging = tables
        .devices
        .get(&dev_handle)
        .is_some_and(|dev| dev.uma_chunk_staging_slots.iter().any(Option::is_some));
    Ok(Some(UmaStagingSnapshot {
        gpu_device,
        entry_align,
        max_buffer_size: Some(max_buffer_size),
        raw_slices: collected.raw_slices,
        vb_ib_raw_slices: collected.vb_ib_raw_slices,
        root_view_vas: collected.root_view_vas,
        global_va_raw_vas,
        rectlist_candidates,
        image_candidates,
        prepared_image_layouts: None,
        has_pooled_chunk_staging,
    }))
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
        &snapshot.vb_ib_raw_slices,
        snapshot.entry_align,
        snapshot.max_buffer_size,
        page_store,
        &mut bytes,
    )?;
    let packed_root_views = pack_bounded_uma_vas(
        &snapshot.root_view_vas,
        MAX_ROOT_VIEW_UMA_BYTES,
        snapshot.entry_align,
        snapshot.max_buffer_size,
        page_store,
        &mut bytes,
    )?;
    for gpu_va in packed_root_views.unreadable_vas {
        if services.should_log_unreadable_root_view(gpu_va) {
            eprintln!("uvr-hle-d3d12x: unreadable raw UMA root view VA 0x{gpu_va:x}");
        }
    }
    let packed_global_vas = pack_bounded_uma_vas(
        &snapshot.global_va_raw_vas,
        MAX_ROOT_VIEW_UMA_BYTES,
        snapshot.entry_align,
        snapshot.max_buffer_size,
        page_store,
        &mut bytes,
    )?;
    let rectlist_draws = pack_rectlist_candidates(
        snapshot.rectlist_candidates,
        snapshot.entry_align,
        page_store,
        &mut bytes,
    )?;
    let images = if let Some(layouts) = snapshot.prepared_image_layouts.as_deref() {
        pack_uma_image_candidates_prepared(
            &snapshot.image_candidates,
            layouts,
            layout_calc,
            page_store,
            &mut bytes,
        )?
    } else {
        pack_uma_image_candidates(
            &snapshot.image_candidates,
            layout_calc,
            page_store,
            &mut bytes,
        )?
    };
    if bytes.is_empty() && images.digest_commits.is_empty() && images.unreadable_commits.is_empty()
    {
        return Ok(None);
    }
    Ok(Some(UmaStagingPrep {
        gpu_device: snapshot.gpu_device,
        packed: PackedUmaStaging {
            bytes,
            offsets,
            root_view_offsets: packed_root_views.offsets,
            global_va_raw_offsets: packed_global_vas.offsets,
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
