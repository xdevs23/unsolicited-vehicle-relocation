// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_gfx_core::SubmissionTicket;

use crate::memory_value::{MemoryWait, MemoryWaitCompare, RecordedWriteValue};
use crate::queue_ops_query::QueryType;
use crate::queue_write_value::{PendingGuestWriteKind, PendingValueWrite};
use crate::state::RecordedCmdOp;

const CELL_BYTES: u64 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct WritePublicationId(pub(crate) u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WriteLanding {
    GuestMemory(WritePublicationId),
    TrackedOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PublishedWrite {
    Value {
        address: u64,
        kind: RecordedWriteValue,
    },
    UnknownRange {
        start: u64,
        end: u64,
    },
}

pub(crate) struct WritePublication {
    pub(crate) queue: u64,
    pub(crate) ticket: Option<SubmissionTicket>,
    pub(crate) landing: WriteLanding,
    pub(crate) writes: Vec<PublishedWrite>,
}

impl WritePublication {
    pub(crate) fn collect_pending(writes: &[PendingValueWrite]) -> Vec<PublishedWrite> {
        writes
            .iter()
            .filter_map(|write| match &write.kind {
                PendingGuestWriteKind::WriteValue(kind) => Some(PublishedWrite::Value {
                    address: write.address,
                    kind: *kind,
                }),
                PendingGuestWriteKind::CopyBytes(bytes)
                | PendingGuestWriteKind::QueryBytes(bytes) => {
                    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
                    (len > 0).then(|| PublishedWrite::UnknownRange {
                        start: write.address,
                        end: write.address.saturating_add(len),
                    })
                }
                PendingGuestWriteKind::QueryTimestamps { num_queries } => {
                    let len = u64::from(*num_queries)
                        .saturating_mul(QueryType::Timestamp.result_byte_size());
                    (len > 0).then(|| PublishedWrite::UnknownRange {
                        start: write.address,
                        end: write.address.saturating_add(len),
                    })
                }
            })
            .collect()
    }

    pub(crate) fn collect_tracked(recorded_ops: &[RecordedCmdOp]) -> Vec<PublishedWrite> {
        recorded_ops
            .iter()
            .filter_map(|op| match *op {
                RecordedCmdOp::WriteValue { address, kind } => {
                    Some(PublishedWrite::Value { address, kind })
                }
                RecordedCmdOp::CopyMemoryVa {
                    dst_va, size_bytes, ..
                } if dst_va != 0 && size_bytes > 0 => Some(PublishedWrite::UnknownRange {
                    start: dst_va,
                    end: dst_va.saturating_add(size_bytes),
                }),
                _ => None,
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct ByteSpan {
    cell: u64,
    shift: u64,
    mask: u64,
}

impl ByteSpan {
    fn new(address: u64, is_64bit: bool) -> Self {
        let shift = (address % CELL_BYTES) * u64::from(u8::BITS);
        let width_mask = if is_64bit {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
        Self {
            cell: address - address % CELL_BYTES,
            shift,
            mask: width_mask << shift,
        }
    }

    const fn from_mask(cell: u64, mask: u64) -> Self {
        Self {
            cell,
            shift: 0,
            mask,
        }
    }
}

fn cell_overlap_mask(cell: u64, start: u64, end: u64) -> u64 {
    let cell_end = cell.saturating_add(CELL_BYTES);
    let ov_start = start.max(cell);
    let ov_end = end.min(cell_end);
    if ov_start >= ov_end {
        return 0;
    }
    let byte_offset = ov_start - cell;
    let byte_count = ov_end - ov_start;
    let bit_shift = byte_offset * u64::from(u8::BITS);
    let bit_count = byte_count * u64::from(u8::BITS);
    let raw_mask = if bit_count >= u64::from(u64::BITS) {
        u64::MAX
    } else {
        (1u64 << bit_count) - 1
    };
    raw_mask << bit_shift
}

#[derive(Clone, Copy, Default)]
struct CellContents {
    bits: u64,
    known: u64,
}

impl CellContents {
    fn store(&mut self, span: ByteSpan, value: Option<u64>) {
        match value {
            Some(value) => {
                self.bits = (self.bits & !span.mask) | ((value << span.shift) & span.mask);
                self.known |= span.mask;
            }
            None => self.known &= !span.mask,
        }
    }

    fn load(self, span: ByteSpan) -> Option<u64> {
        (self.known & span.mask == span.mask).then_some((self.bits & span.mask) >> span.shift)
    }
}

struct TrackedWrite {
    seq: u64,
    queue: u64,
    ticket: Option<SubmissionTicket>,
    landing: WriteLanding,
    span: ByteSpan,
    value: Option<u64>,
}

struct UnknownRangeWrite {
    seq: u64,
    queue: u64,
    ticket: Option<SubmissionTicket>,
    landing: WriteLanding,
    start: u64,
    end: u64,
}

struct ResolvedEvent {
    seq: u64,
    span: ByteSpan,
    value: Option<u64>,
    ticket: Option<SubmissionTicket>,
}

#[derive(Default)]
pub(crate) struct InFlightWrites {
    next_seq: u64,
    cells: HashMap<u64, Vec<TrackedWrite>>,
    ranges: Vec<UnknownRangeWrite>,
    cells_by_publication: HashMap<WritePublicationId, Vec<u64>>,
}

impl InFlightWrites {
    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    pub(crate) fn publish(&mut self, publication: WritePublication) {
        let WritePublication {
            queue,
            ticket,
            landing,
            writes,
        } = publication;
        let mut published_cells = Vec::new();
        for item in writes {
            match item {
                PublishedWrite::Value { address, kind } => {
                    let seq = self.alloc_seq();
                    let (is_64bit, value) = match kind {
                        RecordedWriteValue::Value32(value) => (false, Some(u64::from(value))),
                        RecordedWriteValue::Value64(value) => (true, Some(value)),
                        RecordedWriteValue::GpuTimestamp | RecordedWriteValue::SystemTimestamp => {
                            (true, None)
                        }
                    };
                    let span = ByteSpan::new(address, is_64bit);
                    if let Some(earlier) = self.cells.get_mut(&span.cell) {
                        earlier.retain(|old| {
                            old.landing != WriteLanding::TrackedOnly
                                || old.span.mask & !span.mask != 0
                        });
                    }
                    if matches!(landing, WriteLanding::GuestMemory(_)) {
                        published_cells.push(span.cell);
                    }
                    self.cells.entry(span.cell).or_default().push(TrackedWrite {
                        seq,
                        queue,
                        ticket,
                        landing,
                        span,
                        value,
                    });
                }
                PublishedWrite::UnknownRange { start, end } if start < end => {
                    let seq = self.alloc_seq();
                    if landing == WriteLanding::TrackedOnly {
                        self.ranges.retain(|old| {
                            old.landing != WriteLanding::TrackedOnly
                                || old.start < start
                                || old.end > end
                        });
                    }
                    self.ranges.push(UnknownRangeWrite {
                        seq,
                        queue,
                        ticket,
                        landing,
                        start,
                        end,
                    });
                }
                PublishedWrite::UnknownRange { .. } => {}
            }
        }
        if let WriteLanding::GuestMemory(id) = landing
            && !published_cells.is_empty()
        {
            published_cells.sort_unstable();
            published_cells.dedup();
            self.cells_by_publication.extend([(id, published_cells)]);
        }
    }

    pub(crate) fn begin_landing(&mut self, id: WritePublicationId) {
        let Some(cells) = self.cells_by_publication.get(&id) else {
            return;
        };
        for &cell in cells {
            if let Some(writes) = self.cells.get_mut(&cell) {
                for write in writes {
                    if write.landing == WriteLanding::GuestMemory(id) {
                        write.value = None;
                    }
                }
            }
        }
    }

    pub(crate) fn retire(&mut self, id: WritePublicationId) {
        for cell in self.cells_by_publication.remove(&id).unwrap_or_default() {
            if let Some(writes) = self.cells.get_mut(&cell) {
                writes.retain(|write| write.landing != WriteLanding::GuestMemory(id));
                if writes.is_empty() {
                    drop(self.cells.remove(&cell));
                }
            }
        }
        if !self.ranges.is_empty() {
            self.ranges
                .retain(|range| range.landing != WriteLanding::GuestMemory(id));
        }
    }

    pub(crate) fn has_pending_landing_for(&self, wait: &MemoryWait) -> bool {
        if matches!(
            wait.compare,
            MemoryWaitCompare::Never | MemoryWaitCompare::Always
        ) {
            return false;
        }
        let span = ByteSpan::new(wait.address, wait.is_64bit);
        let has_unknown_range = self.ranges.iter().any(|range| {
            matches!(range.landing, WriteLanding::GuestMemory(_))
                && cell_overlap_mask(span.cell, range.start, range.end) & span.mask != 0
        });
        if has_unknown_range {
            return true;
        }
        self.cells.get(&span.cell).is_some_and(|writes| {
            writes.iter().any(|write| {
                if !matches!(write.landing, WriteLanding::GuestMemory(_))
                    || write.span.mask & span.mask == 0
                {
                    return false;
                }
                let mut cell = CellContents::default();
                cell.store(write.span, write.value);
                cell.load(span)
                    .is_none_or(|value| wait.is_satisfied_by(value))
            })
        })
    }

    fn next_overlapping_event(
        cell_writes: &[TrackedWrite],
        cell_idx: &mut usize,
        ranges: &[UnknownRangeWrite],
        range_idx: &mut usize,
        span: ByteSpan,
    ) -> Option<ResolvedEvent> {
        while let Some(write) = cell_writes.get(*cell_idx) {
            if write.span.mask & span.mask != 0 {
                break;
            }
            *cell_idx += 1;
        }
        while let Some(range) = ranges.get(*range_idx) {
            if cell_overlap_mask(span.cell, range.start, range.end) & span.mask != 0 {
                break;
            }
            *range_idx += 1;
        }
        match (cell_writes.get(*cell_idx), ranges.get(*range_idx)) {
            (Some(cell), Some(range)) if cell.seq <= range.seq => {
                *cell_idx += 1;
                Some(ResolvedEvent {
                    seq: cell.seq,
                    span: cell.span,
                    value: cell.value,
                    ticket: cell.ticket,
                })
            }
            (_, Some(range)) => {
                *range_idx += 1;
                let mask = cell_overlap_mask(span.cell, range.start, range.end);
                Some(ResolvedEvent {
                    seq: range.seq,
                    span: ByteSpan::from_mask(span.cell, mask),
                    value: None,
                    ticket: range.ticket,
                })
            }
            (Some(cell), None) => {
                *cell_idx += 1;
                Some(ResolvedEvent {
                    seq: cell.seq,
                    span: cell.span,
                    value: cell.value,
                    ticket: cell.ticket,
                })
            }
            (None, None) => None,
        }
    }

    pub(crate) fn resolve(
        &self,
        queue: u64,
        wait: &MemoryWait,
        guest_value: Option<u64>,
    ) -> Option<Vec<SubmissionTicket>> {
        if wait.compare == MemoryWaitCompare::Always {
            return Some(Vec::new());
        }
        if wait.compare == MemoryWaitCompare::Never {
            return None;
        }
        let span = ByteSpan::new(wait.address, wait.is_64bit);
        let cell_writes = self.cells.get(&span.cell).map_or(&[][..], Vec::as_slice);
        let last_own_cell = cell_writes
            .iter()
            .rev()
            .find(|write| write.queue == queue && write.span.mask & span.mask != 0)
            .map(|write| write.seq);
        let last_own_range = self
            .ranges
            .iter()
            .rev()
            .find(|range| {
                range.queue == queue
                    && cell_overlap_mask(span.cell, range.start, range.end) & span.mask != 0
            })
            .map(|range| range.seq);
        let min_applied_seq = match (last_own_cell, last_own_range) {
            (Some(cell_seq), Some(range_seq)) => Some(cell_seq.max(range_seq)),
            (cell_seq, range_seq) => cell_seq.or(range_seq),
        };

        let mut contents = CellContents::default();
        contents.store(span, guest_value);
        let mut tickets = Vec::new();
        let mut last_applied_seq: Option<u64> = None;
        let mut cell_idx = 0;
        let mut range_idx = 0;
        loop {
            let own_satisfied =
                min_applied_seq.is_none_or(|need| last_applied_seq.is_some_and(|got| got >= need));
            if own_satisfied
                && contents
                    .load(span)
                    .is_some_and(|current| wait.is_satisfied_by(current))
            {
                return Some(tickets);
            }
            let event = Self::next_overlapping_event(
                cell_writes,
                &mut cell_idx,
                &self.ranges,
                &mut range_idx,
                span,
            )?;
            contents.store(event.span, event.value);
            if span.mask & !event.span.mask == 0 {
                tickets.clear();
            }
            tickets.extend(event.ticket);
            last_applied_seq = Some(event.seq);
        }
    }
}
