// SPDX-License-Identifier: MIT

use std::io;
use std::os::fd::{AsFd, BorrowedFd};
use std::sync::Arc;

use rustix::io::{Errno, pread, pwrite};
use uvr_runtime_core::{
    AliasedVirtualRangesVersioned, MappedVirtualRanges, PageMappingBatch, PhysicalPageStore,
    RuntimeError, WrittenVirtualRanges,
};

use crate::XMemAddressSpace;
use crate::actor::{OwnedPageMappingBatch, XMemCommand, XMemPhysicalCommand, XMemQueryCommand};
use crate::error::{OsOperation, XmemError};
use crate::phys_read_plan::{VirtualReadChunk, VirtualReadPlan};
use crate::pinned_store::PinnedPageStore;
use crate::slab::PageIoTarget;
use crate::sys::host_page_size;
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

pub(crate) fn write_page_targets(
    targets: &[PageIoTarget],
    first_page_offset: usize,
    data: &[u8],
) -> Result<(usize, Option<XmemError>), XmemError> {
    validate_page_io_span(targets, first_page_offset, data.len())?;

    let mut cursor = 0usize;
    let mut write_err: Option<XmemError> = None;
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
            if let Err(err) = pwrite_all(
                backed.fd.as_fd(),
                fd_offset,
                &data[cursor..cursor + chunk_len],
            ) {
                cursor += chunk_len;
                write_err = Some(err);
                break;
            }
        }
        cursor += chunk_len;
    }
    Ok((cursor, write_err))
}

struct PinnedPageWrite<'a> {
    space: &'a XMemAddressSpace,
    pfns: Vec<u64>,
}

impl<'a> PinnedPageWrite<'a> {
    fn begin(
        space: &'a XMemAddressSpace,
        pfns: &[u64],
    ) -> Result<(Self, Vec<PageIoTarget>), XmemError> {
        let targets = space.ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::PinPageIoTargets {
                pfns: pfns.to_vec(),
                reply,
            })
        })?;
        let pin = Self {
            space,
            pfns: pfns.to_vec(),
        };
        Ok((pin, targets))
    }

    fn release(&mut self, first_page_offset: usize, byte_len: usize) -> Result<(), XmemError> {
        let pfns = std::mem::take(&mut self.pfns);
        if pfns.is_empty() {
            return Ok(());
        }
        self.space.inner.ask(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::FinishPinnedPageWrite {
                pfns,
                first_page_offset,
                byte_len,
                reply,
            })
        })
    }

    fn finish(mut self, first_page_offset: usize, byte_len: usize) -> Result<(), XmemError> {
        self.release(first_page_offset, byte_len)
    }
}

impl Drop for PinnedPageWrite<'_> {
    fn drop(&mut self) {
        if let Err(err) = self.release(0, 0) {
            eprintln!("uvr-hle-xmem: releasing pinned pages failed: {err}");
        }
    }
}

pub(crate) fn read_planned_range(
    plan: &VirtualReadPlan,
    va: u64,
    out: &mut [u8],
) -> Result<bool, XmemError> {
    if out.is_empty() {
        return Ok(false);
    }
    let Some(chunks) = plan.chunks(va, out.len())? else {
        return Ok(false);
    };
    let page_size = host_page_size()?;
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
        let (pin, targets) = PinnedPageWrite::begin(self, pfns)?;
        let (written, write_err) = write_page_targets(&targets, first_page_offset, data)?;
        let recorded = pin.finish(first_page_offset, written);
        write_err.map_or(recorded, Err)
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
        let plan = self.inner.snapshot_read_plan()?;
        read_planned_range(&plan, va, out)
    }

    pub(crate) fn written_virtual_ranges_between(
        &self,
        since_cursor: u64,
        up_to_cursor: u64,
    ) -> Result<WrittenVirtualRanges, RuntimeError> {
        self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::WrittenVirtualRangesBetween {
                since_cursor,
                up_to_cursor,
                reply,
            })
        })
        .map_err(XmemError::into_runtime_error)
    }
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

    fn snapshot_mapped_virtual_ranges(&self) -> Result<Option<MappedVirtualRanges>, RuntimeError> {
        let snapshot = self
            .inner
            .snapshot_readable()
            .map_err(XmemError::into_runtime_error)?;
        Ok(Some(MappedVirtualRanges {
            map_version: snapshot.map_version,
            ranges: snapshot.ranges,
            reserved_ranges: snapshot.reserved,
            pinned_store: Some(Arc::new(PinnedPageStore::new(
                self.clone(),
                snapshot.plan,
                snapshot.write_log_cursor,
            ))),
        }))
    }

    fn written_virtual_ranges_since(
        &self,
        cursor: u64,
    ) -> Result<WrittenVirtualRanges, RuntimeError> {
        self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::WrittenVirtualRangesSince { cursor, reply })
        })
        .map_err(XmemError::into_runtime_error)
    }

    fn aliased_virtual_ranges(&self) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        self.ask_arena(|reply| XMemCommand::Query(XMemQueryCommand::AliasedVirtualRanges { reply }))
            .map(Some)
            .map_err(XmemError::into_runtime_error)
    }

    fn aliased_virtual_ranges_versioned(
        &self,
        since_gen: u64,
    ) -> Result<Option<AliasedVirtualRangesVersioned>, RuntimeError> {
        self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::AliasedVirtualRangesVersioned { since_gen, reply })
        })
        .map(Some)
        .map_err(XmemError::into_runtime_error)
    }

    fn expand_aliased_dirty_ranges(
        &self,
        dirty_va_ranges: &[(u64, u64)],
    ) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::ExpandAliasedDirtyRanges {
                dirty_va_ranges: dirty_va_ranges.to_vec(),
                reply,
            })
        })
        .map(Some)
        .map_err(XmemError::into_runtime_error)
    }

    fn take_same_pfn_skipped_pages(&self) -> u64 {
        self.inner.take_same_pfn_skipped_pages()
    }

    fn take_read_actor_calls(&self) -> u64 {
        self.inner.take_read_actor_calls()
    }

    fn copy_page_mappings(
        &self,
        pool_va: u64,
        pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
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
