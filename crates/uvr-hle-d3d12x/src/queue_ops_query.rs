// SPDX-License-Identifier: MIT

#[path = "queue_ops_copy_mem.rs"]
#[forbid(unsafe_code)]
mod copy_mem;

use std::collections::HashMap;

use uvr_gfx_core::{BufferCopyOp, BufferHandle, RecordedGpuOp};

pub(crate) use self::copy_mem::{
    CopyMemoryVaOp, CpuMirrorCopy, collect_copy_memory_unmaterialized, copy_cpu_mirror,
    copy_memory_raw_uma_slice, overlapping_copy_memory_scratch_size, resolve_buffer_resource_va,
    resolve_copy_memory_dst, translate_copy_memory_va, write_cpu_backing_slice,
};
use crate::error::D3D12XError;
use crate::queue_ops::{TranslateOpsCtx, WrittenResources};
use crate::queue_write_value::{PendingGuestWriteKind, PendingValueWrite};
use crate::state::{ObjectTables, RecordedCmdOp};
use crate::state_services::D3D12XServices;
use crate::uma_read::append_aligned_uma_slice;

pub(crate) fn compute_copy_scratch_slice(
    bytes_len: usize,
    copy_scratch_bytes: u64,
    align: usize,
    max_buffer_size: Option<u64>,
) -> Result<Option<(u64, u64)>, D3D12XError> {
    if copy_scratch_bytes == 0 {
        return Ok(None);
    }
    let align = u64::try_from(align).map_err(|_| D3D12XError::OutOfMemory)?;
    let raw_len = u64::try_from(bytes_len).map_err(|_| D3D12XError::OutOfMemory)?;
    let scratch_offset = raw_len
        .checked_next_multiple_of(align)
        .ok_or(D3D12XError::OutOfMemory)?;
    let scratch_end = scratch_offset
        .checked_add(copy_scratch_bytes)
        .ok_or(D3D12XError::OutOfMemory)?;
    Ok(max_buffer_size
        .is_none_or(|limit| scratch_end <= limit)
        .then_some((scratch_offset, copy_scratch_bytes)))
}

#[derive(Clone, Copy)]
pub(crate) struct QueryStagingView<'a> {
    pub buffer: BufferHandle,
    pub query_resolves: &'a HashMap<usize, (u64, u64)>,
    pub staging_bytes: &'a [u8],
    pub copy_scratch: Option<(u64, u64)>,
}

impl<'a> QueryStagingView<'a> {
    #[must_use]
    pub fn resolve_query(self, op_index: usize) -> Option<(BufferHandle, u64, u64)> {
        self.query_resolves
            .get(&op_index)
            .copied()
            .map(|(offset, len)| (self.buffer, offset, len))
    }

    #[must_use]
    pub fn staged_slice(self, offset: u64, len: u64) -> Option<&'a [u8]> {
        let start = usize::try_from(offset).ok()?;
        let byte_len = usize::try_from(len).ok()?;
        let end = start.checked_add(byte_len)?;
        self.staging_bytes.get(start..end)
    }

    #[must_use]
    pub fn copy_scratch(self, size: u64) -> Option<(BufferHandle, u64)> {
        let (offset, capacity) = self.copy_scratch?;
        (size > 0 && capacity >= size).then_some((self.buffer, offset))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryType {
    Occlusion,
    BinaryOcclusion,
    Timestamp,
    PipelineStatistics,
    SoStatisticsStream(u8),
    PipelineStatistics1,
}

impl QueryType {
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Occlusion),
            1 => Some(Self::BinaryOcclusion),
            2 => Some(Self::Timestamp),
            3 => Some(Self::PipelineStatistics),
            4 => Some(Self::SoStatisticsStream(0)),
            5 => Some(Self::SoStatisticsStream(1)),
            6 => Some(Self::SoStatisticsStream(2)),
            7 => Some(Self::SoStatisticsStream(3)),
            10 => Some(Self::PipelineStatistics1),
            _ => None,
        }
    }

    #[must_use]
    pub const fn matches_heap_type(self, heap_type: u32) -> bool {
        matches!(
            (heap_type, self),
            (0, Self::Occlusion | Self::BinaryOcclusion)
                | (1, Self::Timestamp)
                | (2, Self::PipelineStatistics | Self::PipelineStatistics1)
                | (3, Self::SoStatisticsStream(_))
        )
    }

    #[must_use]
    pub const fn result_byte_size(self) -> u64 {
        match self {
            Self::Occlusion | Self::BinaryOcclusion | Self::Timestamp => 8,
            Self::PipelineStatistics => 88,
            Self::SoStatisticsStream(_) => 16,
            Self::PipelineStatistics1 => 112,
        }
    }

    pub fn encode_results(
        self,
        num_queries: u32,
        mut next_timestamp_ns: impl FnMut() -> u64,
    ) -> Result<Vec<u8>, D3D12XError> {
        let total_u64 = u64::from(num_queries)
            .checked_mul(self.result_byte_size())
            .ok_or(D3D12XError::InvalidArgument)?;
        let total_len = usize::try_from(total_u64).map_err(|_| D3D12XError::OutOfMemory)?;
        let mut out = Vec::new();
        out.try_reserve_exact(total_len)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        out.resize(total_len, 0);
        match self {
            Self::Occlusion | Self::BinaryOcclusion => {
                let one = 1u64.to_le_bytes();
                for chunk in out.as_chunks_mut::<8>().0 {
                    *chunk = one;
                }
            }
            Self::Timestamp => {
                for chunk in out.as_chunks_mut::<8>().0 {
                    *chunk = next_timestamp_ns().max(1).to_le_bytes();
                }
            }
            Self::PipelineStatistics | Self::SoStatisticsStream(_) | Self::PipelineStatistics1 => {}
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QueryResolveCandidate {
    pub op_index: usize,
    pub query_type: QueryType,
    pub num_queries: u32,
}

pub(crate) fn pack_query_resolve_candidates(
    services: &D3D12XServices,
    candidates: &[QueryResolveCandidate],
    align: usize,
    bytes: &mut Vec<u8>,
) -> Result<HashMap<usize, (u64, u64)>, D3D12XError> {
    if candidates.is_empty() {
        return Ok(HashMap::new());
    }
    let mut offsets = HashMap::with_capacity(candidates.len());
    for cand in candidates {
        let encoded = cand
            .query_type
            .encode_results(cand.num_queries, || services.queue_clock_ticks_ns())?;
        let byte_len = u64::try_from(encoded.len()).map_err(|_| D3D12XError::OutOfMemory)?;
        let offset = append_aligned_uma_slice(bytes, align, &encoded)?;
        offsets.extend([(cand.op_index, (offset, byte_len))]);
    }
    Ok(offsets)
}

#[derive(Clone, Copy)]
struct ResolveQueryTarget {
    op_index: usize,
    query_type: QueryType,
    num_queries: u32,
    dst_resource: u64,
    dst_offset: u64,
}

fn translate_resolve_query_data(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    target: ResolveQueryTarget,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    let ResolveQueryTarget {
        op_index,
        query_type,
        num_queries,
        dst_resource,
        dst_offset,
    } = target;
    if num_queries == 0 {
        return;
    }
    let Some((dst_gpu_buffer, is_uma_backed, dst_gpu_va, has_cpu_backing)) =
        tables.resources.get(&dst_resource).map(|res| {
            (
                res.gpu_buffer,
                res.is_uma_backed,
                res.gpu_va,
                res.cpu_backing.is_some(),
            )
        })
    else {
        return;
    };
    let staged = tctx
        .query_staging
        .and_then(|qs| qs.resolve_query(op_index).map(|info| (qs, info)));
    if let (Some(dst_buf), Some((_, (staging_buf, staging_off, byte_len)))) =
        (dst_gpu_buffer, staged)
    {
        written.push_buffer_range(dst_buf, dst_offset, byte_len);
        gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src: staging_buf,
            src_offset: staging_off,
            dst: dst_buf,
            dst_offset,
            size: byte_len,
        }));
    } else if dst_gpu_buffer.is_some() {
        eprintln!(
            "uvr-hle-d3d12x: ResolveQueryData missing staging slice dst=0x{dst_resource:x} op={op_index}"
        );
    }
    let pre_encoded =
        staged.and_then(|(qs, (_, staging_off, byte_len))| qs.staged_slice(staging_off, byte_len));
    if has_cpu_backing || !is_uma_backed || dst_gpu_va == 0 {
        if let Some(bytes) = pre_encoded {
            write_cpu_backing_slice(tables, dst_resource, dst_offset, bytes);
        } else if let Ok(bytes) =
            query_type.encode_results(num_queries, || tctx.services.queue_clock_ticks_ns())
        {
            write_cpu_backing_slice(tables, dst_resource, dst_offset, &bytes);
        }
    }
    if tctx.live_guest_mem
        && is_uma_backed
        && dst_gpu_va != 0
        && let Some(address) = dst_gpu_va.checked_add(dst_offset)
    {
        let kind = if let Some(bytes) = pre_encoded {
            Some(PendingGuestWriteKind::QueryBytes(bytes.to_vec()))
        } else if query_type == QueryType::Timestamp {
            Some(PendingGuestWriteKind::QueryTimestamps { num_queries })
        } else {
            query_type
                .encode_results(num_queries, || tctx.services.queue_clock_ticks_ns())
                .ok()
                .map(PendingGuestWriteKind::QueryBytes)
        };
        if let Some(kind) = kind {
            written.push_query_value_write(op_index, PendingValueWrite { address, kind });
        }
    }
}

pub(crate) fn translate_va_copy_or_query_op(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    op_index: usize,
    op: &RecordedCmdOp,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    match op {
        RecordedCmdOp::CopyMemoryVa {
            dst_va,
            src_va,
            size_bytes,
        } => translate_copy_memory_va(
            tables,
            tctx,
            CopyMemoryVaOp {
                op_index,
                dst_va: *dst_va,
                src_va: *src_va,
                size_bytes: *size_bytes,
            },
            gpu_ops,
            written,
        ),
        RecordedCmdOp::ResolveQueryData {
            query_type,
            num_queries,
            dst_resource,
            dst_offset,
        } => translate_resolve_query_data(
            tables,
            tctx,
            ResolveQueryTarget {
                op_index,
                query_type: *query_type,
                num_queries: *num_queries,
                dst_resource: *dst_resource,
                dst_offset: *dst_offset,
            },
            gpu_ops,
            written,
        ),
        _ => {}
    }
}
