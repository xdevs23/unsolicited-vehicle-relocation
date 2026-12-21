// SPDX-License-Identifier: MIT

#[path = "global_va_table_pool.rs"]
mod pool;

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, DrawVariantKey, GLOBAL_VA_TABLE_ENTRY_BYTES,
    GLOBAL_VA_TABLE_HEADER_BYTES, GlobalVaTableEntry, GlobalVaTableHeader, GpuFeatureFlags,
    GraphicsDevice, RootArgumentLayout,
};

pub(crate) use self::pool::{
    GlobalVaTableReleaseToken, GlobalVaTableReservation, GlobalVaTableReservationGuard,
    GlobalVaTableState, destroy_global_va_table_buffers,
};
use crate::error::D3D12XError;
use crate::queue_flush::PersistentFlushJob;
use crate::state::{
    BundleRootConstantOverlay, ObjectTables, RecordedCmdOp, RecordedIndirectTarget,
    apply_root_constant_overlay,
};
use crate::uma_mirror::UmaStagingPrep;

const MIN_RAW_GLOBAL_VA: u64 = 0x1_0000;
const MIN_GLOBAL_VA_SPAN_BYTES: u64 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlobalVaSpanPriority {
    Staging(u8),
    VaMap {
        is_committed: bool,
        base_va: u64,
        resource_handle: u64,
    },
}

impl GlobalVaSpanPriority {
    #[must_use]
    fn sort_rank(self) -> (u8, bool, u64, u64) {
        match self {
            Self::Staging(tier) => (0, false, 0, u64::from(tier)),
            Self::VaMap {
                is_committed,
                base_va,
                resource_handle,
            } => (1, is_committed, base_va, resource_handle),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GlobalVaSpan {
    pub guest_start: u64,
    pub guest_end: u64,
    pub host_delta: u64,
    pub priority: GlobalVaSpanPriority,
}

pub(crate) struct GlobalVaTableSync {
    pub reservation: Option<GlobalVaTableReservation>,
    pub retired_buffers: Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)>,
}

#[must_use]
pub(crate) fn normalize_global_va_spans(spans: &[GlobalVaSpan]) -> Vec<GlobalVaTableEntry> {
    let mut ordered: Vec<GlobalVaSpan> = spans
        .iter()
        .copied()
        .filter(|span| {
            span.guest_end > span.guest_start
                && span.guest_end - span.guest_start >= MIN_GLOBAL_VA_SPAN_BYTES
                && span.host_delta.is_multiple_of(4)
        })
        .collect();
    ordered.sort_unstable_by_key(|span| {
        (
            Reverse(span.priority.sort_rank()),
            span.guest_start,
            Reverse(span.guest_end),
            span.host_delta,
        )
    });

    let mut disjoint: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for span in ordered {
        let mut cursor = span.guest_start;
        if let Some((_, &(prev_end, _))) = disjoint.range(..=cursor).next_back()
            && prev_end > cursor
        {
            cursor = prev_end;
        }
        while cursor < span.guest_end {
            let next = disjoint
                .range(cursor..)
                .next()
                .map(|(&s, &(e, _))| (s, e))
                .filter(|&(s, _)| s < span.guest_end);
            if let Some((next_start, next_end)) = next {
                if next_start > cursor && next_start - cursor >= MIN_GLOBAL_VA_SPAN_BYTES {
                    disjoint.extend([(cursor, (next_start, span.host_delta))]);
                }
                cursor = next_end;
            } else {
                if span.guest_end - cursor >= MIN_GLOBAL_VA_SPAN_BYTES {
                    disjoint.extend([(cursor, (span.guest_end, span.host_delta))]);
                }
                break;
            }
        }
    }

    let mut out: Vec<GlobalVaTableEntry> = Vec::with_capacity(disjoint.len());
    for (guest_start, (guest_end, host_delta)) in disjoint {
        if let Some(prev) = out.last_mut()
            && prev.guest_end == guest_start
            && prev.host_delta == host_delta
        {
            prev.guest_end = guest_end;
            continue;
        }
        out.push(GlobalVaTableEntry::new(guest_start, guest_end, host_delta));
    }
    out
}

pub(crate) fn global_va_table_byte_size(entry_count: usize) -> Result<u64, D3D12XError> {
    let entries_bytes = entry_count
        .checked_mul(GLOBAL_VA_TABLE_ENTRY_BYTES)
        .ok_or(D3D12XError::OutOfMemory)?;
    let total = GLOBAL_VA_TABLE_HEADER_BYTES
        .checked_add(entries_bytes)
        .ok_or(D3D12XError::OutOfMemory)?;
    u64::try_from(total).map_err(|_| D3D12XError::OutOfMemory)
}

pub(crate) fn pack_global_va_table(entries: &[GlobalVaTableEntry]) -> Result<Vec<u8>, D3D12XError> {
    let count = u32::try_from(entries.len()).map_err(|_| D3D12XError::OutOfMemory)?;
    let byte_len = usize::try_from(global_va_table_byte_size(entries.len())?)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(byte_len)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    bytes.extend_from_slice(&GlobalVaTableHeader::new(count).to_le_bytes());
    for entry in entries {
        bytes.extend_from_slice(&entry.to_le_bytes());
    }
    Ok(bytes)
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

fn collect_device_global_va_spans(
    tables: &ObjectTables,
    dev_handle: u64,
    gpu_dev: &dyn GraphicsDevice,
    active_staging: Option<BufferHandle>,
    uma_prep: Option<&UmaStagingPrep>,
) -> Vec<GlobalVaSpan> {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return Vec::new();
    };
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
        let Ok(host_bda) = gpu_dev.buffer_device_address(buf) else {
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
    if let (Some(staging_buf), Some(prep)) = (active_staging, uma_prep)
        && let Ok(staging_bda) = gpu_dev.buffer_device_address(staging_buf)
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

    let spans = collect_device_global_va_spans(
        tables,
        dev_handle,
        gpu_dev.as_ref(),
        active_staging,
        uma_prep,
    );
    let entries = normalize_global_va_spans(&spans);
    let required_bytes = global_va_table_byte_size(entries.len())?;

    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        destroy_global_va_table_buffers(gpu_dev.as_ref(), &retired);
        return Ok(GlobalVaTableSync {
            reservation: None,
            retired_buffers: None,
        });
    };
    let (reservation, replaced_buf) =
        match dev
            .global_va_table
            .reserve_slot(gpu_dev.as_ref(), entries, required_bytes)
        {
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
        flushes.push((Arc::clone(&gpu_dev), reservation.buffer, 0, packed));
    }
    Ok(GlobalVaTableSync {
        reservation: Some(reservation),
        retired_buffers: wrap_retired_buffers(gpu_dev, retired),
    })
}

#[cfg(test)]
#[path = "tests_global_va_table.rs"]
mod tests;
