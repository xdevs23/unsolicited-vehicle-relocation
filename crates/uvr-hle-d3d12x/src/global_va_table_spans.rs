// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::collections::BTreeMap;

use uvr_gfx_core::{
    GLOBAL_VA_TABLE_ENTRY_BYTES, GLOBAL_VA_TABLE_HEADER_BYTES, GlobalVaTableEntry,
    GlobalVaTableHeader,
};

use crate::error::D3D12XError;

pub(crate) const MIN_GLOBAL_VA_SPAN_BYTES: u64 = 4;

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

fn collect_ordered_spans(spans: &[GlobalVaSpan]) -> Vec<GlobalVaSpan> {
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
    ordered
}

fn push_coalesced(out: &mut Vec<GlobalVaTableEntry>, entry: GlobalVaTableEntry) {
    if let Some(prev) = out.last_mut()
        && prev.guest_end == entry.guest_start
        && prev.host_delta == entry.host_delta
    {
        prev.guest_end = entry.guest_end;
        return;
    }
    out.push(entry);
}

#[must_use]
pub(crate) fn normalize_global_va_spans(spans: &[GlobalVaSpan]) -> Vec<GlobalVaTableEntry> {
    let ordered = collect_ordered_spans(spans);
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

    let mut out = Vec::with_capacity(disjoint.len());
    for (guest_start, (guest_end, host_delta)) in disjoint {
        push_coalesced(
            &mut out,
            GlobalVaTableEntry::new(guest_start, guest_end, host_delta),
        );
    }
    out
}

fn covering_end_in_base(base: &[GlobalVaTableEntry], cursor: u64) -> Option<u64> {
    let idx = base.partition_point(|entry| entry.guest_start <= cursor);
    idx.checked_sub(1)
        .map(|i| base[i].guest_end)
        .filter(|&end| end > cursor)
}

fn next_in_base(base: &[GlobalVaTableEntry], cursor: u64, limit: u64) -> Option<(u64, u64)> {
    let idx = base.partition_point(|entry| entry.guest_start < cursor);
    base.get(idx)
        .filter(|entry| entry.guest_start < limit)
        .map(|entry| (entry.guest_start, entry.guest_end))
}

#[must_use]
pub(crate) fn overlay_staging_spans_onto_base(
    base: &[GlobalVaTableEntry],
    staging_spans: &[GlobalVaSpan],
) -> Option<Vec<GlobalVaTableEntry>> {
    if staging_spans.is_empty() {
        return None;
    }
    let ordered = collect_ordered_spans(staging_spans);
    if ordered.is_empty() {
        return None;
    }

    let mut staging_disjoint: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for span in ordered {
        let mut cursor = span.guest_start;
        while cursor < span.guest_end {
            if let Some(end) = covering_end_in_base(base, cursor) {
                cursor = end;
                continue;
            }
            if let Some((_, &(end, _))) = staging_disjoint.range(..=cursor).next_back()
                && end > cursor
            {
                cursor = end;
                continue;
            }
            let next_base = next_in_base(base, cursor, span.guest_end);
            let next_staging = staging_disjoint
                .range(cursor..)
                .next()
                .map(|(&s, &(e, _))| (s, e))
                .filter(|&(s, _)| s < span.guest_end);
            let next_obstacle = match (next_base, next_staging) {
                (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                (a, b) => a.or(b),
            };
            if let Some((next_start, next_end)) = next_obstacle {
                if next_start > cursor && next_start - cursor >= MIN_GLOBAL_VA_SPAN_BYTES {
                    staging_disjoint.extend([(cursor, (next_start, span.host_delta))]);
                }
                cursor = next_end;
            } else {
                if span.guest_end - cursor >= MIN_GLOBAL_VA_SPAN_BYTES {
                    staging_disjoint.extend([(cursor, (span.guest_end, span.host_delta))]);
                }
                break;
            }
        }
    }

    if staging_disjoint.is_empty() {
        return None;
    }

    let mut out = Vec::with_capacity(base.len() + staging_disjoint.len());
    let mut base_iter = base.iter().copied().peekable();
    let mut staging_iter = staging_disjoint
        .into_iter()
        .map(|(guest_start, (guest_end, host_delta))| {
            GlobalVaTableEntry::new(guest_start, guest_end, host_delta)
        })
        .peekable();
    while let Some(entry) = match (base_iter.peek(), staging_iter.peek()) {
        (Some(b), Some(s)) if b.guest_start <= s.guest_start => base_iter.next(),
        (_, Some(_)) => staging_iter.next(),
        (Some(_), None) => base_iter.next(),
        (None, None) => None,
    } {
        push_coalesced(&mut out, entry);
    }
    Some(out)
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
    let heap_slots = entries
        .iter()
        .rev()
        .take_while(|entry| entry.is_heap_slot())
        .count();
    let header = GlobalVaTableHeader::new(
        u32::try_from(entries.len() - heap_slots).map_err(|_| D3D12XError::OutOfMemory)?,
        u32::try_from(heap_slots).map_err(|_| D3D12XError::OutOfMemory)?,
    );
    let byte_len = usize::try_from(global_va_table_byte_size(entries.len())?)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(byte_len)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    bytes.extend_from_slice(&header.to_le_bytes());
    for entry in entries {
        bytes.extend_from_slice(&entry.to_le_bytes());
    }
    Ok(bytes)
}
