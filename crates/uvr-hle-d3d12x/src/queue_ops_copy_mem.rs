// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BarrierStage, BufferCopyOp, BufferHandle, MemoryBarrierOp, RecordedGpuOp};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::PhysicalPageStore;

use crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER;
use crate::queue_ops::{TranslateOpsCtx, WrittenResources};
use crate::queue_ops_query::QueryStagingView;
use crate::queue_write_value::{PendingGuestWriteKind, PendingValueWrite};
use crate::state::ObjectTables;
use crate::uma_read::read_live_uma_bytes;

pub(crate) fn write_cpu_backing_slice(
    tables: &mut ObjectTables,
    resource: u64,
    offset: u64,
    bytes: &[u8],
) {
    let Ok(off) = usize::try_from(offset) else {
        return;
    };
    let Some(dst) = tables.resources.get_mut(&resource) else {
        return;
    };
    if dst.is_uma_backed && dst.cpu_backing.is_none() && dst.gpu_va != 0 {
        return;
    }
    if dst.cpu_backing.is_none()
        && let Ok(dst_len) = usize::try_from(dst.byte_size)
        && let Ok(buf) = GuestBuffer::new_zeroed(dst_len)
    {
        dst.cpu_backing = Some(buf);
    }
    if let Some(buf) = dst.cpu_backing.as_ref()
        && !buf.write_at(off, bytes)
    {
        eprintln!(
            "uvr-hle-d3d12x: CPU backing write out of bounds dst=0x{resource:x} off={off} len={}",
            bytes.len()
        );
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CpuMirrorCopy {
    pub dst_handle: u64,
    pub dst_offset: u64,
    pub src_handle: u64,
    pub src_offset: u64,
    pub num_bytes: u64,
}

pub(crate) fn copy_cpu_mirror(
    tables: &mut ObjectTables,
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
    copy: CpuMirrorCopy,
) {
    let (Ok(len), Ok(src_off)) = (
        usize::try_from(copy.num_bytes),
        usize::try_from(copy.src_offset),
    ) else {
        return;
    };
    if len == 0 {
        return;
    }
    let Some(bytes) = tables.resources.get(&copy.src_handle).and_then(|src| {
        if let Some(buf) = src.cpu_backing.as_ref() {
            buf.read_at(src_off, len)
        } else if live_guest_mem && src.is_uma_backed && src.gpu_va != 0 {
            let src_addr = src.gpu_va.checked_add(copy.src_offset)?;
            read_live_uma_bytes(src_addr, len, page_store)
                .ok()
                .flatten()
        } else {
            None
        }
    }) else {
        return;
    };
    write_cpu_backing_slice(tables, copy.dst_handle, copy.dst_offset, &bytes);
}

#[derive(Clone, Copy)]
pub(crate) struct ResolvedBufferVa {
    pub resource_handle: u64,
    pub offset: u64,
    pub byte_size: u64,
    pub gpu_buffer: Option<BufferHandle>,
}

#[must_use]
pub(crate) fn resolve_buffer_resource_va(
    tables: &ObjectTables,
    dev_handle: u64,
    va: u64,
) -> Option<ResolvedBufferVa> {
    let dev = tables.devices.get(&dev_handle)?;
    let (entry, offset) = dev.va_map.resolve(va)?;
    let res = tables.resources.get(&entry.resource_handle)?;
    if res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    Some(ResolvedBufferVa {
        resource_handle: entry.resource_handle,
        offset,
        byte_size: res.byte_size,
        gpu_buffer: res.gpu_buffer,
    })
}

pub(crate) fn collect_copy_memory_unmaterialized(
    tables: &ObjectTables,
    dev_handle: u64,
    dst_va: u64,
    src_va: u64,
    handles: &mut Vec<u64>,
) {
    if let Some(dst) = resolve_buffer_resource_va(tables, dev_handle, dst_va) {
        handles.push(dst.resource_handle);
    }
    if let Some(src) = resolve_buffer_resource_va(tables, dev_handle, src_va) {
        handles.push(src.resource_handle);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CopyMemoryDstTarget {
    pub resource_handle: Option<u64>,
    pub gpu_buffer: BufferHandle,
    pub dst_offset: u64,
    pub copy_size: u64,
}

#[must_use]
pub(crate) fn resolve_copy_memory_dst(
    tables: &ObjectTables,
    dev_handle: u64,
    dst_va: u64,
    size_bytes: u64,
) -> Option<CopyMemoryDstTarget> {
    if size_bytes == 0 {
        return None;
    }
    if let Some(dst) = resolve_buffer_resource_va(tables, dev_handle, dst_va) {
        let gpu_buffer = dst.gpu_buffer?;
        let copy_size = size_bytes.min(dst.byte_size.saturating_sub(dst.offset));
        return (copy_size > 0).then_some(CopyMemoryDstTarget {
            resource_handle: Some(dst.resource_handle),
            gpu_buffer,
            dst_offset: dst.offset,
            copy_size,
        });
    }
    let dev = tables.devices.get(&dev_handle)?;
    let (gpu_buffer, dst_offset) = dev.raw_uma_heap_buffers.resolve(dst_va, size_bytes)?;
    Some(CopyMemoryDstTarget {
        resource_handle: None,
        gpu_buffer,
        dst_offset,
        copy_size: size_bytes,
    })
}

#[must_use]
pub(crate) fn copy_memory_raw_uma_slice(
    tables: &ObjectTables,
    dev_handle: u64,
    dst_va: u64,
    src_va: u64,
    size_bytes: u64,
) -> Option<(u64, u64)> {
    let dst = resolve_copy_memory_dst(tables, dev_handle, dst_va, size_bytes)?;
    if resolve_buffer_resource_va(tables, dev_handle, src_va)
        .and_then(|src| src.gpu_buffer)
        .is_some()
    {
        return None;
    }
    if tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.raw_uma_heap_buffers.resolve(src_va, dst.copy_size))
        .is_some()
    {
        return None;
    }
    Some((src_va, dst.copy_size))
}

const fn copy_ranges_overlap(src_offset: u64, dst_offset: u64, size: u64) -> bool {
    size > 0
        && src_offset < dst_offset.saturating_add(size)
        && dst_offset < src_offset.saturating_add(size)
}

#[must_use]
pub(crate) fn overlapping_copy_memory_scratch_size(
    tables: &ObjectTables,
    dev_handle: u64,
    dst_va: u64,
    src_va: u64,
    size_bytes: u64,
) -> Option<u64> {
    let dst = resolve_copy_memory_dst(tables, dev_handle, dst_va, size_bytes)?;
    if let Some(src) = resolve_buffer_resource_va(tables, dev_handle, src_va) {
        let src_buf = src.gpu_buffer?;
        let copy_size = dst.copy_size.min(src.byte_size.saturating_sub(src.offset));
        return (src_buf == dst.gpu_buffer
            && src.offset != dst.dst_offset
            && copy_ranges_overlap(src.offset, dst.dst_offset, copy_size))
        .then_some(copy_size);
    }
    let (src_buf, src_offset) = tables
        .devices
        .get(&dev_handle)?
        .raw_uma_heap_buffers
        .resolve(src_va, dst.copy_size)?;
    (src_buf == dst.gpu_buffer
        && src_offset != dst.dst_offset
        && copy_ranges_overlap(src_offset, dst.dst_offset, dst.copy_size))
    .then_some(dst.copy_size)
}

fn emit_gpu_buffer_copy(
    copy: BufferCopyOp,
    query_staging: Option<QueryStagingView<'_>>,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    if copy.size == 0 || (copy.src == copy.dst && copy.src_offset == copy.dst_offset) {
        return;
    }
    if copy.src == copy.dst && copy_ranges_overlap(copy.src_offset, copy.dst_offset, copy.size) {
        let Some((scratch_buf, scratch_off)) =
            query_staging.and_then(|q| q.copy_scratch(copy.size))
        else {
            eprintln!(
                "uvr-hle-d3d12x: skipping overlapping CopyMemory without scratch buffer size={}",
                copy.size
            );
            return;
        };
        let barrier = MemoryBarrierOp {
            src_stage: BarrierStage::Copy,
            dst_stage: BarrierStage::Copy,
        };
        written.push_buffer_range(copy.dst, copy.dst_offset, copy.size);
        gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src: copy.src,
            src_offset: copy.src_offset,
            dst: scratch_buf,
            dst_offset: scratch_off,
            size: copy.size,
        }));
        gpu_ops.push(RecordedGpuOp::MemoryBarrier(barrier));
        gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src: scratch_buf,
            src_offset: scratch_off,
            dst: copy.dst,
            dst_offset: copy.dst_offset,
            size: copy.size,
        }));
        gpu_ops.push(RecordedGpuOp::MemoryBarrier(barrier));
        return;
    }
    written.push_buffer_range(copy.dst, copy.dst_offset, copy.size);
    gpu_ops.push(RecordedGpuOp::CopyBuffer(copy));
}

#[derive(Clone, Copy)]
pub(crate) struct CopyMemoryVaOp {
    pub op_index: usize,
    pub dst_va: u64,
    pub src_va: u64,
    pub size_bytes: u64,
}

fn translate_staged_uma_copy_memory(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    copy: CopyMemoryVaOp,
    dst: CopyMemoryDstTarget,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    let Some((staging_buf, staging_off)) = tctx
        .uma_staging
        .and_then(|uma| uma.resolve(copy.src_va, dst.copy_size))
    else {
        return;
    };
    let staged_bytes = tctx
        .query_staging
        .and_then(|q| q.staged_slice(staging_off, dst.copy_size));
    if let (Some(dst_res), Some(bytes)) = (dst.resource_handle, staged_bytes) {
        write_cpu_backing_slice(tables, dst_res, dst.dst_offset, bytes);
    }
    let dst_is_live_uma = match dst.resource_handle {
        None => true,
        Some(dst_res) => tables
            .resources
            .get(&dst_res)
            .is_some_and(|r| r.is_uma_backed && r.cpu_backing.is_none() && r.gpu_va != 0),
    };
    if tctx.live_guest_mem
        && copy.dst_va != 0
        && dst_is_live_uma
        && let Some(bytes) = staged_bytes
    {
        written.push_query_value_write(
            copy.op_index,
            PendingValueWrite {
                address: copy.dst_va,
                kind: PendingGuestWriteKind::CopyBytes(bytes.to_vec()),
            },
        );
    }
    written.push_buffer_range(dst.gpu_buffer, dst.dst_offset, dst.copy_size);
    gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
        src: staging_buf,
        src_offset: staging_off,
        dst: dst.gpu_buffer,
        dst_offset: dst.dst_offset,
        size: dst.copy_size,
    }));
}

pub(crate) fn translate_copy_memory_va(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    copy: CopyMemoryVaOp,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    let CopyMemoryVaOp {
        dst_va,
        src_va,
        size_bytes,
        ..
    } = copy;
    let Some(dst) = resolve_copy_memory_dst(tables, tctx.dev_handle, dst_va, size_bytes) else {
        return;
    };
    if let Some(src) = resolve_buffer_resource_va(tables, tctx.dev_handle, src_va) {
        let copy_size = dst.copy_size.min(src.byte_size.saturating_sub(src.offset));
        if copy_size == 0 {
            return;
        }
        if let Some(dst_res) = dst.resource_handle {
            copy_cpu_mirror(
                tables,
                tctx.live_guest_mem,
                tctx.page_store,
                CpuMirrorCopy {
                    dst_handle: dst_res,
                    dst_offset: dst.dst_offset,
                    src_handle: src.resource_handle,
                    src_offset: src.offset,
                    num_bytes: copy_size,
                },
            );
        }
        if let Some(src_buf) = src.gpu_buffer {
            emit_gpu_buffer_copy(
                BufferCopyOp {
                    src: src_buf,
                    src_offset: src.offset,
                    dst: dst.gpu_buffer,
                    dst_offset: dst.dst_offset,
                    size: copy_size,
                },
                tctx.query_staging,
                gpu_ops,
                written,
            );
        }
        return;
    }
    if let Some((src_buf, src_offset)) = tables
        .devices
        .get(&tctx.dev_handle)
        .and_then(|dev| dev.raw_uma_heap_buffers.resolve(src_va, dst.copy_size))
    {
        emit_gpu_buffer_copy(
            BufferCopyOp {
                src: src_buf,
                src_offset,
                dst: dst.gpu_buffer,
                dst_offset: dst.dst_offset,
                size: dst.copy_size,
            },
            tctx.query_staging,
            gpu_ops,
            written,
        );
        return;
    }
    translate_staged_uma_copy_memory(tables, tctx, copy, dst, gpu_ops, written);
}
