// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GpuFeatureFlags, GraphicsDevice};
use uvr_runtime_core::{PhysicalPageStore, SurfaceLayoutCalculator};

use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::collect_raw_uma_global_va_candidates;
use crate::queue_ops_query::{
    QueryResolveCandidate, compute_copy_scratch_slice, copy_memory_raw_uma_slice,
    overlapping_copy_memory_scratch_size, pack_query_resolve_candidates,
};
use crate::raw_uma_bindings::{
    PooledRawUmaBindings, ROOT_VIEW_WINDOW_BYTES, raw_descriptor_offset_align,
};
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
    ImageDigestCommit, ImageUnreadableCommit, PackedUmaImages, PendingImageUpload,
    UmaImageCandidate, pack_uma_image_candidates, snapshot_uma_image_candidates,
};
use crate::uma_raw_pack::{pack_bounded_uma_vas, pack_raw_uma_slices};
use crate::uma_upload_metrics::SubmitStagingBytes;

const MIN_UMA_SLICE_ALIGN: usize = 16;
const MAX_ROOT_VIEW_UMA_BYTES: usize = 4096 * 16;
const _: () = assert!(MAX_ROOT_VIEW_UMA_BYTES as u64 == ROOT_VIEW_WINDOW_BYTES);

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
    pub source_bytes: SubmitStagingBytes,
    pub offsets: HashMap<(u64, u64), u64>,
    pub root_view_offsets: HashMap<u64, (u64, u64)>,
    pub global_va_raw_offsets: HashMap<u64, (u64, u64)>,
    pub rectlist_draws: HashMap<usize, u64>,
    pub query_resolves: HashMap<usize, (u64, u64)>,
    pub copy_scratch: Option<(u64, u64)>,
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
    query_resolves: Vec<QueryResolveCandidate>,
    copy_scratch_bytes: u64,
    pub(crate) image_candidates: Vec<UmaImageCandidate>,
    pub(crate) prepared_image_layouts: Option<Vec<PreparedImageLayout>>,
}

pub(crate) struct UmaSubmitSnapshot {
    pub(crate) staging: Option<UmaStagingSnapshot>,
    pub(crate) pooled: PooledRawUmaBindings,
}

#[derive(Default)]
struct CollectedRawUmaSlices {
    raw_slices: BTreeSet<(u64, u64)>,
    vb_ib_raw_slices: BTreeSet<(u64, u64)>,
    root_view_vas: BTreeSet<u64>,
    query_resolves: Vec<QueryResolveCandidate>,
    copy_scratch_bytes: u64,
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
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> CollectedRawUmaSlices {
    let mut collected = CollectedRawUmaSlices::default();
    for (op_index, op) in recorded_ops.iter().enumerate() {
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
            RecordedCmdOp::CopyMemoryVa {
                dst_va,
                src_va,
                size_bytes,
            } => {
                if let Some(scratch) = overlapping_copy_memory_scratch_size(
                    tables,
                    dev_handle,
                    *dst_va,
                    *src_va,
                    *size_bytes,
                ) {
                    collected.copy_scratch_bytes = collected.copy_scratch_bytes.max(scratch);
                }
                if live_guest_mem
                    && let Some(slice) =
                        copy_memory_raw_uma_slice(tables, dev_handle, *dst_va, *src_va, *size_bytes)
                {
                    collected.vb_ib_raw_slices.extend([slice]);
                }
            }
            RecordedCmdOp::ResolveQueryData {
                query_type,
                num_queries,
                ..
            } if *num_queries > 0 => {
                collected.query_resolves.push(QueryResolveCandidate {
                    op_index,
                    query_type: *query_type,
                    num_queries: *num_queries,
                });
            }
            RecordedCmdOp::CopyBufferRegion { .. }
            | RecordedCmdOp::CopyResource { .. }
            | RecordedCmdOp::CopyBufferToImage(_)
            | RecordedCmdOp::CopyImageToBuffer(_)
            | RecordedCmdOp::CopyImage { .. }
            | RecordedCmdOp::ResolveSubresource { .. }
            | RecordedCmdOp::ResolveQueryData { .. }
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
) -> Result<UmaSubmitSnapshot, D3D12XError> {
    let Some(gpu_device) = tables.gpu_device_for(dev_handle) else {
        return Ok(UmaSubmitSnapshot {
            staging: None,
            pooled: PooledRawUmaBindings::default(),
        });
    };
    let caps = gpu_device.capabilities();
    let descriptor_align = raw_descriptor_offset_align(caps);
    let (_, max_buffer_size) = raw_uma_span_limits(caps);
    let entry_align = usize::try_from(descriptor_align)
        .ok()
        .filter(|a| a.is_power_of_two())
        .map_or(MIN_UMA_SLICE_ALIGN, |a| a.max(MIN_UMA_SLICE_ALIGN));
    let mut collected =
        collect_raw_uma_slices(tables, dev_handle, recorded_ops, live_guest_mem, desc_cache);
    let pooled =
        tables
            .devices
            .get(&dev_handle)
            .map_or_else(PooledRawUmaBindings::default, |dev| {
                PooledRawUmaBindings::take_from(
                    &dev.raw_uma_heap_buffers,
                    descriptor_align,
                    &mut collected.raw_slices,
                    &mut collected.vb_ib_raw_slices,
                    &mut collected.root_view_vas,
                )
            });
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
    let rectlist_candidates = if caps.features.contains(GpuFeatureFlags::GEOMETRY_SHADER) {
        Vec::new()
    } else {
        snapshot_rectlist_draws(tables, recorded_ops, live_guest_mem)
    };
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
        && collected.query_resolves.is_empty()
        && collected.copy_scratch_bytes == 0
        && global_va_raw_vas.is_empty()
        && rectlist_candidates.is_empty()
        && image_candidates.is_empty()
    {
        return Ok(UmaSubmitSnapshot {
            staging: None,
            pooled,
        });
    }
    let staging = UmaStagingSnapshot {
        gpu_device,
        entry_align,
        max_buffer_size: Some(max_buffer_size),
        raw_slices: collected.raw_slices,
        vb_ib_raw_slices: collected.vb_ib_raw_slices,
        root_view_vas: collected.root_view_vas,
        global_va_raw_vas,
        rectlist_candidates,
        query_resolves: collected.query_resolves,
        copy_scratch_bytes: collected.copy_scratch_bytes,
        image_candidates,
        prepared_image_layouts: None,
    };
    Ok(UmaSubmitSnapshot {
        staging: Some(staging),
        pooled,
    })
}

fn pack_snapshot_images(
    candidates: &[UmaImageCandidate],
    prepared_layouts: Option<&[PreparedImageLayout]>,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    match prepared_layouts {
        Some(layouts) => {
            pack_uma_image_candidates_prepared(candidates, layouts, layout_calc, page_store, bytes)
        }
        None => pack_uma_image_candidates(candidates, layout_calc, page_store, bytes),
    }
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
    let root_views_start = bytes.len();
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
    let root_views_end = bytes.len();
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
    let query_resolves = pack_query_resolve_candidates(
        services,
        &snapshot.query_resolves,
        MIN_UMA_SLICE_ALIGN,
        &mut bytes,
    )?;
    let images_start = bytes.len();
    let images = pack_snapshot_images(
        &snapshot.image_candidates,
        snapshot.prepared_image_layouts.as_deref(),
        layout_calc,
        page_store,
        &mut bytes,
    )?;
    let root_view_bytes = root_views_end - root_views_start;
    let section_bytes = |len: usize| u64::try_from(len).map_err(|_| D3D12XError::OutOfMemory);
    let source_bytes = SubmitStagingBytes {
        raw_slices: section_bytes(images_start - root_view_bytes)?,
        root_views: section_bytes(root_view_bytes)?,
        images: section_bytes(bytes.len() - images_start)?,
    };
    let copy_scratch = compute_copy_scratch_slice(
        bytes.len(),
        snapshot.copy_scratch_bytes,
        MIN_UMA_SLICE_ALIGN,
        snapshot.max_buffer_size,
    )?;
    if bytes.is_empty()
        && copy_scratch.is_none()
        && images.digest_commits.is_empty()
        && images.unreadable_commits.is_empty()
    {
        return Ok(None);
    }
    Ok(Some(UmaStagingPrep {
        gpu_device: snapshot.gpu_device,
        packed: PackedUmaStaging {
            bytes,
            source_bytes,
            offsets,
            root_view_offsets: packed_root_views.offsets,
            global_va_raw_offsets: packed_global_vas.offsets,
            rectlist_draws,
            query_resolves,
            copy_scratch,
            image_uploads: images.uploads,
            image_digest_commits: images.digest_commits,
            image_unreadable_commits: images.unreadable_commits,
        },
    }))
}

#[cfg(test)]
#[path = "tests_uma_mirror.rs"]
mod tests;
