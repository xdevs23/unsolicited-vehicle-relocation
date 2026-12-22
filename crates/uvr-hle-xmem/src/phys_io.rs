// SPDX-License-Identifier: MIT

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::Arc;

use rustix::io::{Errno, pread, pwrite};
use uvr_runtime_core::{PageMappingBatch, PhysicalPageStore, RuntimeError};

use crate::XMemAddressSpace;
use crate::abi::memory_protect_to_linux_prot;
use crate::actor::{OwnedPageMappingBatch, XMemCommand, XMemPhysicalCommand, XMemQueryCommand};
use crate::arena::{PageState, XMemArena};
use crate::error::{OsOperation, XmemError};
use crate::slab::PageIoTarget;
use crate::sys::{PROT_READ, host_page_size};
use crate::sys_read::safe_read_va_into;

fn validate_page_io_span(
    targets: &[PageIoTarget],
    first_page_offset: usize,
    byte_len: usize,
) -> Result<(), XmemError> {
    let first = targets.first().ok_or(XmemError::InvalidArgument)?;
    let first_offset_u64 =
        u64::try_from(first_page_offset).map_err(|_| XmemError::InvalidArgument)?;
    if first_offset_u64 >= first.page_bytes() {
        return Err(XmemError::InvalidArgument);
    }
    let total_capacity = targets.iter().try_fold(0u64, |acc, target| {
        acc.checked_add(target.page_bytes())
            .ok_or(XmemError::InvalidArgument)
    })?;
    let available = total_capacity
        .checked_sub(first_offset_u64)
        .ok_or(XmemError::InvalidArgument)?;
    let needed = u64::try_from(byte_len).map_err(|_| XmemError::InvalidArgument)?;
    if available < needed {
        return Err(XmemError::InvalidArgument);
    }
    Ok(())
}

pub(crate) fn pwrite_all(
    fd: BorrowedFd<'_>,
    mut offset: u64,
    mut data: &[u8],
) -> Result<(), XmemError> {
    while !data.is_empty() {
        match pwrite(fd, data, offset) {
            Ok(0) => {
                return Err(XmemError::Os {
                    operation: OsOperation::Pwrite,
                    source: io::Error::from(io::ErrorKind::WriteZero),
                });
            }
            Ok(written) => {
                let advance = u64::try_from(written).map_err(|_| XmemError::InvalidArgument)?;
                offset = offset
                    .checked_add(advance)
                    .ok_or(XmemError::InvalidArgument)?;
                data = &data[written..];
            }
            Err(Errno::INTR) => {}
            Err(errno) => {
                return Err(XmemError::Os {
                    operation: OsOperation::Pwrite,
                    source: io::Error::from(errno),
                });
            }
        }
    }
    Ok(())
}

fn pread_all(fd: BorrowedFd<'_>, mut offset: u64, mut out: &mut [u8]) -> Result<(), XmemError> {
    while !out.is_empty() {
        match pread(fd, &mut *out, offset) {
            Ok(0) => {
                return Err(XmemError::Os {
                    operation: OsOperation::Pread,
                    source: io::Error::from(io::ErrorKind::UnexpectedEof),
                });
            }
            Ok(read_bytes) => {
                let advance = u64::try_from(read_bytes).map_err(|_| XmemError::InvalidArgument)?;
                offset = offset
                    .checked_add(advance)
                    .ok_or(XmemError::InvalidArgument)?;
                out = &mut out[read_bytes..];
            }
            Err(Errno::INTR) => {}
            Err(errno) => {
                return Err(XmemError::Os {
                    operation: OsOperation::Pread,
                    source: io::Error::from(errno),
                });
            }
        }
    }
    Ok(())
}

impl XMemAddressSpace {
    fn write_pages_inner(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        data: &[u8],
    ) -> Result<(), XmemError> {
        if data.is_empty() {
            return Ok(());
        }
        let targets = self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::ResolvePageIoTargets {
                pfns: pfns.to_vec(),
                reply,
            })
        })?;
        validate_page_io_span(&targets, first_page_offset, data.len())?;

        let mut cursor = 0usize;
        for (idx, target) in targets.iter().enumerate() {
            if cursor >= data.len() {
                break;
            }
            let in_page_offset = if idx == 0 { first_page_offset } else { 0 };
            let page_bytes =
                usize::try_from(target.page_bytes()).map_err(|_| XmemError::InvalidArgument)?;
            let page_avail = page_bytes
                .checked_sub(in_page_offset)
                .ok_or(XmemError::InvalidArgument)?;
            let chunk_len = page_avail.min(data.len() - cursor);
            if let PageIoTarget::Backed(backed) = target {
                let offset_add =
                    u64::try_from(in_page_offset).map_err(|_| XmemError::InvalidArgument)?;
                let fd_offset = backed
                    .offset
                    .checked_add(offset_add)
                    .ok_or(XmemError::InvalidArgument)?;
                pwrite_all(
                    backed.fd.as_fd(),
                    fd_offset,
                    &data[cursor..cursor + chunk_len],
                )?;
            }
            cursor += chunk_len;
        }
        Ok(())
    }

    fn read_pages_inner(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        out: &mut [u8],
    ) -> Result<(), XmemError> {
        if out.is_empty() {
            return Ok(());
        }
        let targets = self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::ResolvePageIoTargets {
                pfns: pfns.to_vec(),
                reply,
            })
        })?;
        validate_page_io_span(&targets, first_page_offset, out.len())?;

        let mut cursor = 0usize;
        for (idx, target) in targets.iter().enumerate() {
            if cursor >= out.len() {
                break;
            }
            let in_page_offset = if idx == 0 { first_page_offset } else { 0 };
            let page_bytes =
                usize::try_from(target.page_bytes()).map_err(|_| XmemError::InvalidArgument)?;
            let page_avail = page_bytes
                .checked_sub(in_page_offset)
                .ok_or(XmemError::InvalidArgument)?;
            let chunk_len = page_avail.min(out.len() - cursor);
            match target {
                PageIoTarget::Backed(backed) => {
                    let offset_add =
                        u64::try_from(in_page_offset).map_err(|_| XmemError::InvalidArgument)?;
                    let fd_offset = backed
                        .offset
                        .checked_add(offset_add)
                        .ok_or(XmemError::InvalidArgument)?;
                    pread_all(
                        backed.fd.as_fd(),
                        fd_offset,
                        &mut out[cursor..cursor + chunk_len],
                    )?;
                }
                PageIoTarget::NullTile { .. } => {
                    out[cursor..cursor + chunk_len].fill(0);
                }
            }
            cursor += chunk_len;
        }
        Ok(())
    }

    fn read_virtual_range_inner(&self, va: u64, out: &mut [u8]) -> Result<bool, XmemError> {
        if out.is_empty() {
            return Ok(false);
        }
        let page_size = host_page_size()?;
        let Some(chunks) = self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::PlanVirtualRead {
                va,
                len: out.len(),
                reply,
            })
        })?
        else {
            return Ok(false);
        };
        let mut has_backed_page = false;
        for chunk in chunks {
            match chunk {
                VirtualReadChunk::Zero { dst_offset, len } => {
                    out[dst_offset..dst_offset + len].fill(0);
                }
                VirtualReadChunk::Memfd {
                    dst_offset,
                    fd,
                    fd_offset,
                    len,
                } => {
                    pread_all(
                        fd.as_fd(),
                        fd_offset,
                        &mut out[dst_offset..dst_offset + len],
                    )?;
                    has_backed_page = true;
                }
                VirtualReadChunk::SafeMemory {
                    dst_offset,
                    va: chunk_va,
                    len,
                } => {
                    let dst = &mut out[dst_offset..dst_offset + len];
                    if safe_read_va_into(chunk_va, dst, page_size)? {
                        has_backed_page = true;
                    }
                }
            }
        }
        Ok(has_backed_page)
    }
}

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

impl PhysicalPageStore for XMemAddressSpace {
    fn write_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        data: &[u8],
    ) -> Result<(), RuntimeError> {
        self.write_pages_inner(pfns, first_page_offset, data)
            .map_err(XmemError::into_runtime_error)
    }

    fn read_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        self.read_pages_inner(pfns, first_page_offset, out)
            .map_err(XmemError::into_runtime_error)
    }

    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
        self.read_virtual_range_inner(va, out)
            .map_err(XmemError::into_runtime_error)
    }

    fn snapshot_mapped_virtual_ranges(&self) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::SnapshotMappedVirtualRanges { reply })
        })
        .map(Some)
        .map_err(XmemError::into_runtime_error)
    }

    fn copy_page_mappings(
        &self,
        pool_va: u64,
        pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<(), RuntimeError> {
        let owned_batches = batches
            .iter()
            .map(|batch| OwnedPageMappingBatch {
                destination_va: batch.destination_va,
                ranges: batch.ranges.to_vec(),
            })
            .collect();
        self.ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::CopyPageMappings {
                pool_va,
                pool_page_count,
                batches: owned_batches,
                reply,
            })
        })
        .map_err(XmemError::into_runtime_error)
    }
}
