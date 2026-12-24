// SPDX-License-Identifier: MIT

#[path = "global_va_table_pool.rs"]
mod pool;
#[path = "global_va_table_sources.rs"]
mod sources;
#[path = "global_va_table_spans.rs"]
mod spans;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, DrawVariantKey, GlobalVaTableEntry, GpuFeatureFlags,
    GraphicsDevice, RootArgumentLayout,
};
use uvr_runtime_core::UmaUploadSource;

pub(crate) use self::pool::{
    GlobalVaTableReleaseToken, GlobalVaTableReservation, GlobalVaTableReservationGuard,
    GlobalVaTableState, destroy_global_va_table_buffers,
};
use self::sources::{collect_staging_global_va_spans, ensure_cached_base_entries};
use self::spans::{
    global_va_table_byte_size, overlay_staging_spans_onto_base, pack_global_va_table,
};
use crate::error::D3D12XError;
use crate::guest_address::cached_heap_slot_entries;
use crate::queue_flush::PersistentFlushJob;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::{
    BundleRootConstantOverlay, DeviceState, ObjectTables, RecordedCmdOp, RecordedIndirectTarget,
    apply_root_constant_overlay,
};
use crate::uma_mirror::UmaStagingPrep;
use crate::uma_upload_metrics::FlushAttribution;

const MIN_RAW_GLOBAL_VA: u64 = 0x1_0000;

#[derive(Default)]
pub(crate) struct GlobalVaTableBindings {
    pub default: Option<(BufferHandle, u64)>,
    pub by_heap: BTreeMap<u64, (BufferHandle, u64)>,
}

impl GlobalVaTableBindings {
    #[must_use]
    pub(crate) const fn is_active(&self) -> bool {
        self.default.is_some()
    }

    #[must_use]
    pub(crate) fn for_heap(&self, heap: Option<u64>) -> Option<(BufferHandle, u64)> {
        heap.and_then(|handle| self.by_heap.get(&handle).copied())
            .or(self.default)
    }
}

pub(crate) struct GlobalVaTableSync {
    pub reservations: Vec<GlobalVaTableReservation>,
    pub bindings: GlobalVaTableBindings,
    pub retired_buffers: Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)>,
}

#[must_use]
pub(crate) fn pipeline_uses_global_va_table(
    tables: &ObjectTables,
    dev_handle: u64,
    digest: ContentDigest,
    variant: &DrawVariantKey,
) -> bool {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return false;
    };
    let Some(pipeline) = dev.resolved_pipelines.get(&(digest, variant.clone())) else {
        return false;
    };
    dev.pipeline_uses_global_va_table
        .get(pipeline)
        .copied()
        .unwrap_or(false)
}

#[must_use]
pub(crate) fn pipeline_uses_heap_guest_address(
    tables: &ObjectTables,
    dev_handle: u64,
    digest: ContentDigest,
    variant: &DrawVariantKey,
) -> bool {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return false;
    };
    let Some(pipeline) = dev.resolved_pipelines.get(&(digest, variant.clone())) else {
        return false;
    };
    dev.pipeline_uses_heap_guest_address
        .get(pipeline)
        .copied()
        .unwrap_or(false)
}

struct PipelineConstantsRef<'a> {
    digest: ContentDigest,
    variant: &'a DrawVariantKey,
    resource_heap: Option<u64>,
    root_signature: Option<u64>,
    pso_layout: Option<&'a RootArgumentLayout>,
    constants: &'a [u32],
    overlay: &'a BundleRootConstantOverlay,
}

fn pipeline_constants_for_op(op: &RecordedCmdOp) -> Option<PipelineConstantsRef<'_>> {
    match op {
        RecordedCmdOp::Draw { state, .. }
        | RecordedCmdOp::DrawIndexed { state, .. }
        | RecordedCmdOp::DispatchMesh { state, .. } => Some(PipelineConstantsRef {
            digest: state.pipeline_digest,
            variant: &state.variant,
            resource_heap: state.bound_resource_heap,
            root_signature: state.root_signature,
            pso_layout: state.pso_descriptor.root_argument_layout.as_ref(),
            constants: &state.root_constants,
            overlay: &state.root_constant_overlay,
        }),
        RecordedCmdOp::Dispatch(state) => Some(PipelineConstantsRef {
            digest: state.pipeline_digest,
            variant: &state.variant,
            resource_heap: state.bound_resource_heap,
            root_signature: state.root_signature,
            pso_layout: state.pso_root_layout.as_ref(),
            constants: &state.root_constants,
            overlay: &state.root_constant_overlay,
        }),
        RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
            RecordedIndirectTarget::Graphics(state) => Some(PipelineConstantsRef {
                digest: state.pipeline_digest,
                variant: &state.variant,
                resource_heap: state.bound_resource_heap,
                root_signature: state.root_signature,
                pso_layout: state.pso_descriptor.root_argument_layout.as_ref(),
                constants: &state.root_constants,
                overlay: &state.root_constant_overlay,
            }),
            RecordedIndirectTarget::Compute(state) => Some(PipelineConstantsRef {
                digest: state.pipeline_digest,
                variant: &state.variant,
                resource_heap: state.bound_resource_heap,
                root_signature: state.root_signature,
                pso_layout: state.pso_root_layout.as_ref(),
                constants: &state.root_constants,
                overlay: &state.root_constant_overlay,
            }),
        },
        _ => None,
    }
}

#[must_use]
pub(crate) fn recorded_ops_use_global_va_table(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
) -> bool {
    recorded_ops.iter().any(|op| {
        pipeline_constants_for_op(op).is_some_and(|info| {
            pipeline_uses_global_va_table(tables, dev_handle, info.digest, info.variant)
        })
    })
}

#[must_use]
pub(crate) fn heaps_of_heap_guest_address_pipelines(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
) -> BTreeSet<u64> {
    recorded_ops
        .iter()
        .filter_map(pipeline_constants_for_op)
        .filter(|info| {
            info.resource_heap.is_some()
                && pipeline_uses_global_va_table(tables, dev_handle, info.digest, info.variant)
                && pipeline_uses_heap_guest_address(tables, dev_handle, info.digest, info.variant)
        })
        .filter_map(|info| info.resource_heap)
        .collect()
}

fn resolve_constants_for_scan<'a>(
    tables: &ObjectTables,
    root_signature: Option<u64>,
    pso_layout: Option<&RootArgumentLayout>,
    base: &'a [u32],
    overlay: &BundleRootConstantOverlay,
) -> Option<Cow<'a, [u32]>> {
    if overlay.is_empty() {
        return Some(Cow::Borrowed(base));
    }
    let layout = tables.resolve_root_argument_layout(root_signature, pso_layout);
    let mut merged = base.to_vec();
    apply_root_constant_overlay(&mut merged, overlay, layout)
        .ok()
        .map(|()| Cow::Owned(merged))
}

fn scan_root_constant_pairs(constants: &[u32], out: &mut BTreeSet<u64>) {
    for pair in constants.windows(2) {
        let va = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
        if va != 0 {
            out.extend([va]);
        }
    }
}

fn collect_global_va_root_constant_vas(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
) -> BTreeSet<u64> {
    let mut vas = BTreeSet::new();
    for op in recorded_ops {
        let Some(info) = pipeline_constants_for_op(op) else {
            continue;
        };
        if !pipeline_uses_global_va_table(tables, dev_handle, info.digest, info.variant) {
            continue;
        }
        if let Some(constants) = resolve_constants_for_scan(
            tables,
            info.root_signature,
            info.pso_layout,
            info.constants,
            info.overlay,
        ) {
            scan_root_constant_pairs(constants.as_ref(), &mut vas);
        }
    }
    vas
}

#[must_use]
pub(crate) fn collect_raw_uma_global_va_candidates(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> BTreeSet<u64> {
    if !live_guest_mem {
        return BTreeSet::new();
    }
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return BTreeSet::new();
    };
    let mut raw_vas = BTreeSet::new();
    for va in collect_global_va_root_constant_vas(tables, dev_handle, recorded_ops) {
        let aligned = va & !3u64;
        if aligned >= MIN_RAW_GLOBAL_VA
            && dev.va_map.resolve(va).is_none()
            && dev.raw_uma_heap_buffers.resolve_span(aligned, 4).is_none()
        {
            raw_vas.extend([aligned]);
        }
    }
    raw_vas
}

fn wrap_retired_buffers(
    gpu_dev: Arc<dyn GraphicsDevice>,
    buffers: Vec<BufferHandle>,
) -> Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)> {
    (!buffers.is_empty()).then_some((gpu_dev, buffers))
}

fn reserve_and_pack_table(
    dev: &mut DeviceState,
    gpu_dev: &Arc<dyn GraphicsDevice>,
    va_gen: u64,
    override_entries: Option<Vec<GlobalVaTableEntry>>,
    entry_count: usize,
    retired: &mut Vec<BufferHandle>,
    flushes: &mut Vec<PersistentFlushJob>,
) -> Result<GlobalVaTableReservation, D3D12XError> {
    let required_bytes = global_va_table_byte_size(entry_count)?;
    let (reservation, replaced_buf) = dev.global_va_table.reserve_slot(
        gpu_dev.as_ref(),
        va_gen,
        override_entries,
        required_bytes,
    )?;
    if let Some(old_buf) = replaced_buf {
        retired.push(old_buf);
    }
    if let Some(ref uploaded) = reservation.uploaded_entries {
        let packed = match pack_global_va_table(uploaded) {
            Ok(bytes) => bytes,
            Err(err) => {
                dev.global_va_table
                    .release_reservation(reservation.release_token());
                return Err(err);
            }
        };
        flushes.push((
            Arc::clone(gpu_dev),
            reservation.buffer,
            0,
            packed,
            FlushAttribution::Source(UmaUploadSource::LookupTables),
        ));
    }
    Ok(reservation)
}

fn abort_reservations(
    dev: &mut DeviceState,
    gpu_dev: &dyn GraphicsDevice,
    reservations: Vec<GlobalVaTableReservation>,
    retired: &[BufferHandle],
) {
    for reservation in reservations {
        dev.global_va_table
            .release_reservation(reservation.release_token());
    }
    destroy_global_va_table_buffers(gpu_dev, retired);
}

struct GlobalVaTablePlan {
    va_gen: u64,
    base_len: usize,
    merged_spans: Option<Vec<GlobalVaTableEntry>>,
    heap_slot_tables: Vec<(u64, Arc<[GlobalVaTableEntry]>)>,
}

fn reserve_global_va_tables(
    dev: &mut DeviceState,
    gpu_dev: &Arc<dyn GraphicsDevice>,
    plan: GlobalVaTablePlan,
    retired: &mut Vec<BufferHandle>,
    flushes: &mut Vec<PersistentFlushJob>,
) -> Result<(Vec<GlobalVaTableReservation>, GlobalVaTableBindings), D3D12XError> {
    let mut reservations = Vec::with_capacity(plan.heap_slot_tables.len().max(1));
    let mut bindings = GlobalVaTableBindings::default();
    let flushes_start = flushes.len();

    if plan.heap_slot_tables.is_empty() {
        let entry_count = plan.merged_spans.as_ref().map_or(plan.base_len, Vec::len);
        match reserve_and_pack_table(
            dev,
            gpu_dev,
            plan.va_gen,
            plan.merged_spans,
            entry_count,
            retired,
            flushes,
        ) {
            Ok(reservation) => {
                bindings.default = Some(reservation.binding());
                reservations.push(reservation);
            }
            Err(err) => {
                flushes.truncate(flushes_start);
                abort_reservations(dev, gpu_dev.as_ref(), reservations, retired);
                return Err(err);
            }
        }
        return Ok((reservations, bindings));
    }

    let span_entries: Vec<GlobalVaTableEntry> = plan.merged_spans.unwrap_or_else(|| {
        dev.global_va_table
            .cached_base_entries(plan.va_gen)
            .map_or_else(Vec::new, <[GlobalVaTableEntry]>::to_vec)
    });
    for (heap_handle, slot_entries) in plan.heap_slot_tables {
        let mut combined = Vec::with_capacity(span_entries.len() + slot_entries.len());
        combined.extend_from_slice(&span_entries);
        combined.extend_from_slice(&slot_entries);
        let entry_count = combined.len();
        match reserve_and_pack_table(
            dev,
            gpu_dev,
            plan.va_gen,
            Some(combined),
            entry_count,
            retired,
            flushes,
        ) {
            Ok(reservation) => {
                let binding = reservation.binding();
                if bindings.default.is_none() {
                    bindings.default = Some(binding);
                }
                bindings.by_heap.extend([(heap_handle, binding)]);
                reservations.push(reservation);
            }
            Err(err) => {
                flushes.truncate(flushes_start);
                abort_reservations(dev, gpu_dev.as_ref(), reservations, retired);
                return Err(err);
            }
        }
    }
    Ok((reservations, bindings))
}

pub(crate) fn sync_global_va_table(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    active_staging: Option<BufferHandle>,
    uma_prep: Option<&UmaStagingPrep>,
    pooled_raw_uma: &PooledRawUmaBindings,
    flushes: &mut Vec<PersistentFlushJob>,
) -> Result<GlobalVaTableSync, D3D12XError> {
    let Some(gpu_dev) = tables.gpu_device_for(dev_handle) else {
        return Ok(GlobalVaTableSync {
            reservations: Vec::new(),
            bindings: GlobalVaTableBindings::default(),
            retired_buffers: None,
        });
    };
    let mut retired = if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        dev.global_va_table
            .drain_completed_deferred_destroys(gpu_dev.as_ref())?
    } else {
        Vec::new()
    };

    if !recorded_ops_use_global_va_table(tables, dev_handle, recorded_ops)
        || !gpu_dev
            .capabilities()
            .features
            .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
    {
        return Ok(GlobalVaTableSync {
            reservations: Vec::new(),
            bindings: GlobalVaTableBindings::default(),
            retired_buffers: wrap_retired_buffers(gpu_dev, retired),
        });
    }

    let heap_handles = heaps_of_heap_guest_address_pipelines(tables, dev_handle, recorded_ops);
    let heap_slot_tables: Vec<(u64, Arc<[GlobalVaTableEntry]>)> = heap_handles
        .into_iter()
        .map(|heap_handle| (heap_handle, cached_heap_slot_entries(tables, heap_handle)))
        .collect();

    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        destroy_global_va_table_buffers(gpu_dev.as_ref(), &retired);
        return Ok(GlobalVaTableSync {
            reservations: Vec::new(),
            bindings: GlobalVaTableBindings::default(),
            retired_buffers: None,
        });
    };
    let va_gen = ensure_cached_base_entries(dev, gpu_dev.as_ref());
    let staging_spans = collect_staging_global_va_spans(
        dev,
        gpu_dev.as_ref(),
        active_staging,
        uma_prep,
        pooled_raw_uma,
    );
    let Some(base_entries) = dev.global_va_table.cached_base_entries(va_gen) else {
        destroy_global_va_table_buffers(gpu_dev.as_ref(), &retired);
        return Err(D3D12XError::RuntimeFault);
    };
    let merged_spans = overlay_staging_spans_onto_base(base_entries, &staging_spans);
    let base_len = base_entries.len();

    let (reservations, bindings) = reserve_global_va_tables(
        dev,
        &gpu_dev,
        GlobalVaTablePlan {
            va_gen,
            base_len,
            merged_spans,
            heap_slot_tables,
        },
        &mut retired,
        flushes,
    )?;

    Ok(GlobalVaTableSync {
        reservations,
        bindings,
        retired_buffers: wrap_retired_buffers(gpu_dev, retired),
    })
}

#[cfg(test)]
#[path = "tests_global_va_table.rs"]
mod tests;
