// SPDX-License-Identifier: MIT

#[path = "global_va_table_pool.rs"]
mod pool;
#[path = "global_va_table_spans.rs"]
mod spans;

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, DrawVariantKey, GpuFeatureFlags, GraphicsDevice,
    RootArgumentLayout,
};
use uvr_runtime_core::UmaUploadSource;

pub(crate) use self::pool::{
    GlobalVaTableReleaseToken, GlobalVaTableReservation, GlobalVaTableReservationGuard,
    GlobalVaTableState, destroy_global_va_table_buffers,
};
pub(crate) use self::spans::{
    GlobalVaSpan, GlobalVaSpanPriority, MIN_GLOBAL_VA_SPAN_BYTES, global_va_table_byte_size,
    normalize_global_va_spans, overlay_staging_spans_onto_base, pack_global_va_table,
};
use crate::error::D3D12XError;
use crate::queue_flush::PersistentFlushJob;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::{
    BundleRootConstantOverlay, DeviceState, ObjectTables, RecordedCmdOp, RecordedIndirectTarget,
    apply_root_constant_overlay,
};
use crate::uma_mirror::UmaStagingPrep;
use crate::uma_upload_metrics::FlushAttribution;

const MIN_RAW_GLOBAL_VA: u64 = 0x1_0000;

pub(crate) struct GlobalVaTableSync {
    pub reservation: Option<GlobalVaTableReservation>,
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

struct PipelineConstantsRef<'a> {
    digest: ContentDigest,
    variant: &'a DrawVariantKey,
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
            root_signature: state.root_signature,
            pso_layout: state.pso_descriptor.root_argument_layout.as_ref(),
            constants: &state.root_constants,
            overlay: &state.root_constant_overlay,
        }),
        RecordedCmdOp::Dispatch(state) => Some(PipelineConstantsRef {
            digest: state.pipeline_digest,
            variant: &state.variant,
            root_signature: state.root_signature,
            pso_layout: state.pso_root_layout.as_ref(),
            constants: &state.root_constants,
            overlay: &state.root_constant_overlay,
        }),
        RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
            RecordedIndirectTarget::Graphics(state) => Some(PipelineConstantsRef {
                digest: state.pipeline_digest,
                variant: &state.variant,
                root_signature: state.root_signature,
                pso_layout: state.pso_descriptor.root_argument_layout.as_ref(),
                constants: &state.root_constants,
                overlay: &state.root_constant_overlay,
            }),
            RecordedIndirectTarget::Compute(state) => Some(PipelineConstantsRef {
                digest: state.pipeline_digest,
                variant: &state.variant,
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
        if aligned >= MIN_RAW_GLOBAL_VA && dev.va_map.resolve(va).is_none() {
            raw_vas.extend([aligned]);
        }
    }
    raw_vas
}

fn push_staging_span(
    spans: &mut Vec<GlobalVaSpan>,
    staging_bda: u64,
    guest_va: u64,
    staging_offset: u64,
    byte_len: u64,
    tier: u8,
) {
    if guest_va == 0 || byte_len < MIN_GLOBAL_VA_SPAN_BYTES {
        return;
    }
    let (Some(guest_end), Some(host_addr)) = (
        guest_va.checked_add(byte_len),
        staging_bda.checked_add(staging_offset),
    ) else {
        return;
    };
    let host_delta = host_addr.wrapping_sub(guest_va);
    if !host_delta.is_multiple_of(4) {
        return;
    }
    spans.push(GlobalVaSpan {
        guest_start: guest_va,
        guest_end,
        host_delta,
        priority: GlobalVaSpanPriority::Staging(tier),
    });
}

fn resolve_buffer_bda(
    cache: &mut HashMap<BufferHandle, u64>,
    gpu_dev: &dyn GraphicsDevice,
    buf: BufferHandle,
) -> Option<u64> {
    match cache.entry(buf) {
        Entry::Occupied(entry) => Some(*entry.get()),
        Entry::Vacant(slot) => {
            let bda = gpu_dev.buffer_device_address(buf).ok()?;
            Some(*slot.insert(bda))
        }
    }
}

fn ensure_cached_base_entries(dev: &mut DeviceState, gpu_dev: &dyn GraphicsDevice) -> u64 {
    let va_gen = dev.va_map.generation();
    if dev.global_va_table.cached_base_entries(va_gen).is_some() {
        return va_gen;
    }
    let mut spans = Vec::new();
    for (entry, is_committed) in dev.va_map.all_entries() {
        let Some(buf) = entry.buffer else {
            continue;
        };
        if entry.base_va == 0 || entry.size < MIN_GLOBAL_VA_SPAN_BYTES {
            continue;
        }
        let Some(guest_end) = entry.base_va.checked_add(entry.size) else {
            continue;
        };
        let Some(host_bda) = resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, buf) else {
            continue;
        };
        let host_delta = host_bda.wrapping_sub(entry.base_va);
        if !host_delta.is_multiple_of(4) {
            continue;
        }
        spans.push(GlobalVaSpan {
            guest_start: entry.base_va,
            guest_end,
            host_delta,
            priority: GlobalVaSpanPriority::VaMap {
                is_committed,
                base_va: entry.base_va,
                resource_handle: entry.resource_handle,
            },
        });
    }
    let base_entries = normalize_global_va_spans(&spans);
    dev.global_va_table
        .set_cached_base_entries(va_gen, base_entries);
    va_gen
}

fn collect_staging_global_va_spans(
    dev: &mut DeviceState,
    gpu_dev: &dyn GraphicsDevice,
    active_staging: Option<BufferHandle>,
    uma_prep: Option<&UmaStagingPrep>,
    pooled_raw_uma: &PooledRawUmaBindings,
) -> Vec<GlobalVaSpan> {
    let mut spans = Vec::new();
    for (tier, (span, guest_va, size)) in pooled_raw_uma
        .buffer_slices()
        .map(|slice| (1, slice))
        .chain(pooled_raw_uma.root_view_slices().map(|slice| (2, slice)))
    {
        if let Some(span_bda) = resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, span.buffer)
        {
            let offset = guest_va - span.base_va;
            push_staging_span(&mut spans, span_bda, guest_va, offset, size, tier);
        }
    }
    if let (Some(staging_buf), Some(prep)) = (active_staging, uma_prep)
        && let Some(staging_bda) =
            resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, staging_buf)
    {
        for (&(guest_va, size), &staging_off) in &prep.packed.offsets {
            push_staging_span(&mut spans, staging_bda, guest_va, staging_off, size, 1);
        }
        for (&guest_va, &(staging_off, len)) in &prep.packed.root_view_offsets {
            push_staging_span(&mut spans, staging_bda, guest_va, staging_off, len, 2);
        }
        for (&guest_va, &(staging_off, len)) in &prep.packed.global_va_raw_offsets {
            push_staging_span(&mut spans, staging_bda, guest_va, staging_off, len, 3);
        }
    }
    spans
}

fn wrap_retired_buffers(
    gpu_dev: Arc<dyn GraphicsDevice>,
    buffers: Vec<BufferHandle>,
) -> Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)> {
    (!buffers.is_empty()).then_some((gpu_dev, buffers))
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
            reservation: None,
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
            reservation: None,
            retired_buffers: wrap_retired_buffers(gpu_dev, retired),
        });
    }

    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        destroy_global_va_table_buffers(gpu_dev.as_ref(), &retired);
        return Ok(GlobalVaTableSync {
            reservation: None,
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
    let override_entries = overlay_staging_spans_onto_base(base_entries, &staging_spans);
    let entry_count = override_entries
        .as_ref()
        .map_or(base_entries.len(), Vec::len);
    let required_bytes = match global_va_table_byte_size(entry_count) {
        Ok(bytes) => bytes,
        Err(err) => {
            destroy_global_va_table_buffers(gpu_dev.as_ref(), &retired);
            return Err(err);
        }
    };
    let (reservation, replaced_buf) = match dev.global_va_table.reserve_slot(
        gpu_dev.as_ref(),
        va_gen,
        override_entries,
        required_bytes,
    ) {
        Ok(res) => res,
        Err(err) => {
            destroy_global_va_table_buffers(gpu_dev.as_ref(), &retired);
            return Err(err);
        }
    };
    if let Some(old_buf) = replaced_buf {
        retired.push(old_buf);
    }
    if let Some(ref uploaded) = reservation.uploaded_entries {
        let packed = match pack_global_va_table(uploaded) {
            Ok(bytes) => bytes,
            Err(err) => {
                dev.global_va_table
                    .release_reservation(reservation.release_token());
                destroy_global_va_table_buffers(gpu_dev.as_ref(), &retired);
                return Err(err);
            }
        };
        flushes.push((
            Arc::clone(&gpu_dev),
            reservation.buffer,
            0,
            packed,
            FlushAttribution::Source(UmaUploadSource::LookupTables),
        ));
    }
    Ok(GlobalVaTableSync {
        reservation: Some(reservation),
        retired_buffers: wrap_retired_buffers(gpu_dev, retired),
    })
}

#[cfg(test)]
#[path = "tests_global_va_table.rs"]
mod tests;
