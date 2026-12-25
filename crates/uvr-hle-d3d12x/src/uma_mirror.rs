// SPDX-License-Identifier: MIT

#[path = "uma_staging_pack.rs"]
mod pack;

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GpuFeatureFlags, GraphicsDevice};

pub(crate) use self::pack::pack_uma_staging;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::collect_raw_uma_global_va_candidates;
use crate::queue_ops_query::{
    QueryResolveCandidate, copy_memory_raw_uma_slice, overlapping_copy_memory_scratch_size,
};
use crate::raw_uma_bindings::{
    PooledRawUmaBindings, ROOT_VIEW_WINDOW_BYTES, raw_descriptor_offset_align, raw_draw_streams,
};
use crate::raw_uma_heap_buffers::{
    UncoveredHeapStaging, collect_uncovered_resource_heap_raw_uma_slices, raw_uma_span_limits,
};
use crate::rectlist::{RectlistCandidate, snapshot_rectlist_draws};
use crate::state::{
    CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp, RecordedDrawState, RecordedIndirectTarget,
    RootBindingView, RootViewKind, RootViewSource,
};
use crate::state_services::D3D12XServices;
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;
use crate::uma_image_layout::PreparedImageLayout;
use crate::uma_image_stream::{BackgroundImageBudget, BackgroundImagePacer};
use crate::uma_image_sync::{
    ImageDigestCommit, ImageUnreadableCommit, PendingImageUpload, UmaImageCandidate,
    snapshot_uma_image_candidates,
};
use crate::uma_upload_metrics::SubmitStagingBytes;

const MIN_UMA_SLICE_ALIGN: usize = 16;
const MAX_STAGED_ROOT_VIEW_BYTES: usize = 4096 * 16;
const _: () = assert!(MAX_STAGED_ROOT_VIEW_BYTES as u64 == ROOT_VIEW_WINDOW_BYTES);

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
    pub background_image_staged_bytes: u64,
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
    pub(crate) background_images: Arc<BackgroundImageBudget>,
}

pub(crate) struct UmaSubmitSnapshot {
    pub(crate) staging: Option<UmaStagingSnapshot>,
    pub(crate) pooled: PooledRawUmaBindings,
    pub(crate) unsized_root_view_vas: BTreeSet<u64>,
}

#[derive(Default)]
struct CollectedRawUmaSlices {
    raw_slices: BTreeSet<(u64, u64)>,
    vb_ib_raw_slices: BTreeSet<(u64, u64)>,
    root_view_vas: BTreeSet<u64>,
    unsized_root_view_vas: BTreeSet<u64>,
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
            if view.kind != RootViewKind::Cbv {
                collected.unsized_root_view_vas.extend([gpu_va]);
            }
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
    collected.vb_ib_raw_slices.extend(raw_draw_streams(state));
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
            | RecordedCmdOp::WriteValue { .. }
            | RecordedCmdOp::WaitMemory { .. } => {}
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
            unsized_root_view_vas: BTreeSet::new(),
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
    let background_cap = BackgroundImagePacer::ceiling_bytes(uma_image_chunk_budget_bytes(caps));
    let background_limit = tables.devices.get(&dev_handle).map_or(0, |dev| {
        dev.background_images.limit_bytes().min(background_cap)
    });
    let background_images = Arc::new(BackgroundImageBudget::new(background_limit));
    let layout_calc = services.surface_layout_calculator();
    let image_candidates = snapshot_uma_image_candidates(
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        layout_calc.as_deref(),
        desc_cache,
        &background_images,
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
            unsized_root_view_vas: collected.unsized_root_view_vas,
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
        background_images,
    };
    Ok(UmaSubmitSnapshot {
        staging: Some(staging),
        pooled,
        unsized_root_view_vas: collected.unsized_root_view_vas,
    })
}

#[cfg(test)]
#[path = "tests_uma_mirror.rs"]
mod tests;
