// SPDX-License-Identifier: MIT

use std::os::fd::OwnedFd;
use std::sync::Arc;

use crate::abi::memory_protect_to_linux_prot;
use crate::arena::{PageState, XMemArena};
use crate::error::XmemError;
use crate::sys::PROT_READ;

pub(crate) enum VirtualReadChunk {
    Zero {
        dst_offset: usize,
        len: usize,
    },
    Memfd {
        dst_offset: usize,
        fd: Arc<OwnedFd>,
        fd_offset: u64,
        len: usize,
    },
    SafeMemory {
        dst_offset: usize,
        va: u64,
        len: usize,
    },
}

fn push_zero(chunks: &mut Vec<VirtualReadChunk>, dst_offset: usize, len: usize) {
    if let Some(VirtualReadChunk::Zero {
        dst_offset: prev_dst,
        len: prev_len,
    }) = chunks.last_mut()
        && prev_dst.checked_add(*prev_len) == Some(dst_offset)
        && let Some(merged_len) = prev_len.checked_add(len)
    {
        *prev_len = merged_len;
        return;
    }
    chunks.push(VirtualReadChunk::Zero { dst_offset, len });
}

fn push_safe_memory(chunks: &mut Vec<VirtualReadChunk>, dst_offset: usize, va: u64, len: usize) {
    if let Some(VirtualReadChunk::SafeMemory {
        dst_offset: prev_dst,
        va: prev_va,
        len: prev_len,
    }) = chunks.last_mut()
        && prev_dst.checked_add(*prev_len) == Some(dst_offset)
        && u64::try_from(*prev_len)
            .ok()
            .and_then(|delta| prev_va.checked_add(delta))
            == Some(va)
        && let Some(merged_len) = prev_len.checked_add(len)
    {
        *prev_len = merged_len;
        return;
    }
    chunks.push(VirtualReadChunk::SafeMemory {
        dst_offset,
        va,
        len,
    });
}

fn push_memfd(
    chunks: &mut Vec<VirtualReadChunk>,
    dst_offset: usize,
    fd: Arc<OwnedFd>,
    fd_offset: u64,
    len: usize,
) {
    if let Some(VirtualReadChunk::Memfd {
        dst_offset: prev_dst,
        fd: prev_fd,
        fd_offset: prev_off,
        len: prev_len,
    }) = chunks.last_mut()
        && Arc::ptr_eq(prev_fd, &fd)
        && prev_dst.checked_add(*prev_len) == Some(dst_offset)
        && u64::try_from(*prev_len)
            .ok()
            .and_then(|delta| prev_off.checked_add(delta))
            == Some(fd_offset)
        && let Some(merged_len) = prev_len.checked_add(len)
    {
        *prev_len = merged_len;
        return;
    }
    chunks.push(VirtualReadChunk::Memfd {
        dst_offset,
        fd,
        fd_offset,
        len,
    });
}

pub(crate) fn plan_virtual_read(
    arena: &XMemArena,
    va: u64,
    byte_len: usize,
) -> Result<Option<Vec<VirtualReadChunk>>, XmemError> {
    let total_u64 = u64::try_from(byte_len).map_err(|_| XmemError::InvalidArgument)?;
    let end = va
        .checked_add(total_u64)
        .ok_or(XmemError::InvalidArgument)?;
    let mut chunks = Vec::new();
    let mut has_readable_candidate = false;
    let mut cursor = va;

    while cursor < end {
        let dst_offset = usize::try_from(cursor - va).map_err(|_| XmemError::InvalidArgument)?;
        if let Some(heap_base) = arena.heap_base_containing(cursor)
            && let Some(alloc) = arena.heap_allocs.get(&heap_base)
        {
            let heap_end = heap_base
                .checked_add(alloc.reservation.usable_size)
                .ok_or(XmemError::InvalidArgument)?;
            let seg_end = end.min(heap_end);
            let len = usize::try_from(seg_end - cursor).map_err(|_| XmemError::InvalidArgument)?;
            push_safe_memory(&mut chunks, dst_offset, cursor, len);
            has_readable_candidate = true;
            cursor = seg_end;
            continue;
        }
        if let Some(region_base) = arena.region_base_containing(cursor)
            && let Some(region) = arena.regions.get(&region_base)
        {
            let seg_end = end.min(region.end());
            let step = region.step_bytes;
            if step == 0 {
                return Err(XmemError::InvalidArgument);
            }
            while cursor < seg_end {
                let idx = usize::try_from((cursor - region_base) / step)
                    .map_err(|_| XmemError::InvalidArgument)?;
                let page_state = *region.pages.get(idx).ok_or(XmemError::InvalidArgument)?;
                let page_va = region.page_va(idx).ok_or(XmemError::InvalidArgument)?;
                let page_end = page_va
                    .checked_add(step)
                    .ok_or(XmemError::InvalidArgument)?;
                let slice_end = seg_end.min(page_end);
                let in_page_off = cursor - page_va;
                let span_u64 = slice_end - cursor;
                let chunk_len =
                    usize::try_from(span_u64).map_err(|_| XmemError::InvalidArgument)?;
                let dst_off =
                    usize::try_from(cursor - va).map_err(|_| XmemError::InvalidArgument)?;
                match page_state {
                    PageState::MappedPhysical { pfn, .. } => {
                        if let Some(target) = arena.slabs.io_target_for_mapped(pfn)
                            && in_page_off
                                .checked_add(span_u64)
                                .is_some_and(|e| e <= target.page_bytes)
                            && let Some(fd_offset) = target.offset.checked_add(in_page_off)
                        {
                            push_memfd(&mut chunks, dst_off, target.fd, fd_offset, chunk_len);
                            has_readable_candidate = true;
                        } else {
                            push_zero(&mut chunks, dst_off, chunk_len);
                        }
                    }
                    PageState::Committed {
                        protect,
                        raw_protect,
                        ..
                    } => {
                        if (memory_protect_to_linux_prot(protect, raw_protect) & PROT_READ) != 0 {
                            push_safe_memory(&mut chunks, dst_off, cursor, chunk_len);
                            has_readable_candidate = true;
                        } else {
                            push_zero(&mut chunks, dst_off, chunk_len);
                        }
                    }
                    PageState::Reserved => {
                        push_zero(&mut chunks, dst_off, chunk_len);
                    }
                }
                cursor = slice_end;
            }
            continue;
        }
        let next_region = arena.regions.range(cursor..end).next().map(|(&b, _)| b);
        let next_heap = arena.heap_allocs.range(cursor..end).next().map(|(&b, _)| b);
        let next_tracked = match (next_region, next_heap) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let gap_end = next_tracked.unwrap_or(end);
        let chunk_len =
            usize::try_from(gap_end - cursor).map_err(|_| XmemError::InvalidArgument)?;
        push_zero(&mut chunks, dst_offset, chunk_len);
        cursor = gap_end;
    }

    Ok(has_readable_candidate.then_some(chunks))
}
