// SPDX-License-Identifier: MIT

use std::os::fd::OwnedFd;
use std::sync::Arc;

use uvr_actor::{PersistentMap, SendError, WeakActorHandle};

use crate::actor::{XMemCommand, XMemPhysicalCommand};
use crate::arena::XMemArena;
use crate::error::XmemError;
use crate::slab::SlabPageIoTarget;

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

#[derive(Clone)]
struct FileBackedPage {
    end: u64,
    fd: Arc<OwnedFd>,
    offset: u64,
}

#[derive(Clone, Default)]
pub(crate) struct FileBackedPages {
    by_va: PersistentMap<u64, FileBackedPage>,
}

impl FileBackedPages {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            by_va: PersistentMap::new(),
        }
    }

    pub(crate) fn track(&mut self, page_va: u64, step: u64, target: SlabPageIoTarget) {
        if let Some(end) = page_va.checked_add(step.min(target.page_bytes)) {
            self.by_va.extend([(
                page_va,
                FileBackedPage {
                    end,
                    fd: target.fd,
                    offset: target.offset,
                },
            )]);
        }
    }

    pub(crate) fn untrack(&mut self, page_va: u64) {
        drop(self.by_va.remove(&page_va));
    }

    pub(crate) fn clear(&mut self) {
        self.by_va.clear();
    }
}

pub(crate) struct ReadSnapshotGuard {
    actor: WeakActorHandle<XMemCommand>,
    snapshot_id: u64,
}

impl ReadSnapshotGuard {
    pub(crate) const fn new(actor: WeakActorHandle<XMemCommand>, snapshot_id: u64) -> Self {
        Self { actor, snapshot_id }
    }
}

impl Drop for ReadSnapshotGuard {
    fn drop(&mut self) {
        let cmd = XMemCommand::Physical(XMemPhysicalCommand::ReleaseReadSnapshot {
            snapshot_id: self.snapshot_id,
        });
        match self.actor.tell(cmd) {
            Ok(()) | Err(SendError::ActorStopped(_)) => {}
            Err(err) => {
                eprintln!("uvr-hle-xmem: releasing read snapshot failed: {err}");
            }
        }
    }
}

pub(crate) struct RawReadPlanSnapshot {
    pub(crate) file_pages: FileBackedPages,
    pub(crate) readable: PersistentMap<u64, u64>,
    pub(crate) snapshot_id: u64,
    pub(crate) write_log_cursor: u64,
}

pub(crate) struct RawReadableSnapshot {
    pub(crate) map_version: u64,
    pub(crate) ranges: Arc<[(u64, u64)]>,
    pub(crate) reserved: Arc<[(u64, u64)]>,
    pub(crate) plan: RawReadPlanSnapshot,
}

pub(crate) struct VirtualReadPlan {
    file_pages: FileBackedPages,
    readable: PersistentMap<u64, u64>,
    pin: ReadSnapshotGuard,
}

impl VirtualReadPlan {
    pub(crate) const fn new(
        file_pages: FileBackedPages,
        readable: PersistentMap<u64, u64>,
        pin: ReadSnapshotGuard,
    ) -> Self {
        Self {
            file_pages,
            readable,
            pin,
        }
    }
}

struct ReadChunks {
    va: u64,
    chunks: Vec<VirtualReadChunk>,
    has_readable_candidate: bool,
}

impl ReadChunks {
    fn placement(&self, start: u64, end: u64) -> Result<(usize, usize), XmemError> {
        let dst_offset =
            usize::try_from(start - self.va).map_err(|_| XmemError::InvalidArgument)?;
        let len = usize::try_from(end - start).map_err(|_| XmemError::InvalidArgument)?;
        Ok((dst_offset, len))
    }

    fn push_unreadable(&mut self, start: u64, end: u64) -> Result<(), XmemError> {
        if end > start {
            let (dst_offset, len) = self.placement(start, end)?;
            push_zero(&mut self.chunks, dst_offset, len);
        }
        Ok(())
    }

    fn push_process_memory(&mut self, start: u64, end: u64) -> Result<(), XmemError> {
        let (dst_offset, len) = self.placement(start, end)?;
        push_safe_memory(&mut self.chunks, dst_offset, start, len);
        self.has_readable_candidate = true;
        Ok(())
    }

    fn push_file(
        &mut self,
        start: u64,
        end: u64,
        page: &FileBackedPage,
        in_page_offset: u64,
    ) -> Result<(), XmemError> {
        let (dst_offset, len) = self.placement(start, end)?;
        let fd_offset = page
            .offset
            .checked_add(in_page_offset)
            .ok_or(XmemError::InvalidArgument)?;
        push_memfd(
            &mut self.chunks,
            dst_offset,
            Arc::clone(&page.fd),
            fd_offset,
            len,
        );
        self.has_readable_candidate = true;
        Ok(())
    }

    fn push_without_file_pages(
        &mut self,
        readable: &PersistentMap<u64, u64>,
        start: u64,
        end: u64,
    ) -> Result<(), XmemError> {
        let mut cursor = start;
        for (&range_start, &range_end) in readable.range_from_floor(&start) {
            if range_start >= end {
                break;
            }
            if range_end <= cursor {
                continue;
            }
            let from = range_start.max(cursor);
            let to = range_end.min(end);
            self.push_unreadable(cursor, from)?;
            self.push_process_memory(from, to)?;
            cursor = to;
        }
        self.push_unreadable(cursor, end)
    }
}

impl VirtualReadPlan {
    pub(crate) fn chunks(
        &self,
        va: u64,
        byte_len: usize,
    ) -> Result<Option<Vec<VirtualReadChunk>>, XmemError> {
        debug_assert_ne!(self.pin.snapshot_id, 0);
        let end = u64::try_from(byte_len)
            .ok()
            .and_then(|len| va.checked_add(len))
            .ok_or(XmemError::InvalidArgument)?;
        let mut out = ReadChunks {
            va,
            chunks: Vec::new(),
            has_readable_candidate: false,
        };
        let mut cursor = va;
        for (&page_va, page) in self.file_pages.by_va.range_from_floor(&va) {
            if page_va >= end {
                break;
            }
            if page.end <= cursor {
                continue;
            }
            if page_va > cursor {
                out.push_without_file_pages(&self.readable, cursor, page_va)?;
                cursor = page_va;
            }
            let stop = page.end.min(end);
            out.push_file(cursor, stop, page, cursor - page_va)?;
            cursor = stop;
        }
        if cursor < end {
            out.push_without_file_pages(&self.readable, cursor, end)?;
        }
        Ok(out.has_readable_candidate.then_some(out.chunks))
    }
}

pub(crate) struct ReadableSnapshot {
    pub(crate) map_version: u64,
    pub(crate) ranges: Arc<[(u64, u64)]>,
    pub(crate) reserved: Arc<[(u64, u64)]>,
    pub(crate) plan: VirtualReadPlan,
    pub(crate) write_log_cursor: u64,
}

impl XMemArena {
    pub(crate) fn raw_read_plan_snapshot(&mut self) -> RawReadPlanSnapshot {
        let snapshot_id = self.slabs.acquire_read_snapshot();
        RawReadPlanSnapshot {
            file_pages: self.file_pages.clone(),
            readable: self.mapped_intervals.mapped_persistent(),
            snapshot_id,
            write_log_cursor: self.external_write_log.cursor(),
        }
    }

    pub(crate) fn raw_readable_snapshot(&mut self) -> RawReadableSnapshot {
        let plan = self.raw_read_plan_snapshot();
        let (map_version, ranges, reserved) = self.mapped_intervals.snapshot();
        RawReadableSnapshot {
            map_version,
            ranges,
            reserved,
            plan,
        }
    }
}
