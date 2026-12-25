// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use uvr_gfx_core::{BarrierStage, BufferCopyOp, BufferHandle, MemoryBarrierOp, RecordedGpuOp};

use super::pool::{RawUmaHeapBufferPool, RawUmaHeapSpan};
use super::release::release_raw_uma_spans_batch;
use super::sync::{WinningCopySegment, collect_diverged_candidates, resolve_winning_segments};
use crate::buffer_dirty_track::{ArmedPageSpan, punch_out_armed_spans, update_armed_spans};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferPageDigestCommit, coalesce_page_ranges, subtract_page_ranges,
};
use crate::buffer_sync_state::{BufferSyncState, DivergedPageRange};
use crate::state::ObjectTables;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PendingSpanCopy {
    pub src: BufferHandle,
    pub src_offset: u64,
    pub dst: BufferHandle,
    pub dst_offset: u64,
    pub size: u64,
}

const fn span_covers(outer: RawUmaHeapSpan, inner: RawUmaHeapSpan) -> bool {
    let outer_end = outer.base_va.saturating_add(outer.byte_size);
    let inner_end = inner.base_va.saturating_add(inner.byte_size);
    outer.base_va <= inner.base_va && inner_end <= outer_end
}

fn collect_armed_runs_for_segments(
    buffer_sync: &HashMap<BufferHandle, BufferSyncState>,
    dst_span: RawUmaHeapSpan,
    segments: &[WinningCopySegment],
) -> Vec<ArmedPageSpan> {
    let mut out: Vec<ArmedPageSpan> = Vec::new();
    for seg in segments {
        let Some(old_sync) = buffer_sync.get(&seg.src_span.buffer) else {
            continue;
        };
        if old_sync.armed_runs.is_empty() {
            continue;
        }
        let src_start_page = (seg.start_va - seg.src_span.base_va) / BUFFER_SYNC_PAGE_SIZE;
        let src_end_page = (seg.end_va - seg.src_span.base_va).div_ceil(BUFFER_SYNC_PAGE_SIZE);
        let dst_start_page = (seg.start_va - dst_span.base_va) / BUFFER_SYNC_PAGE_SIZE;
        let first = old_sync
            .armed_runs
            .partition_point(|span| span.end_page <= src_start_page);
        for &armed in &old_sync.armed_runs[first..] {
            if armed.start_page >= src_end_page {
                break;
            }
            let ov_s = armed.start_page.max(src_start_page);
            let ov_e = armed.end_page.min(src_end_page);
            if ov_e <= ov_s {
                continue;
            }
            let dst_s = dst_start_page + (ov_s - src_start_page);
            let dst_e = dst_start_page + (ov_e - src_start_page);
            if let Some(last) = out.last_mut()
                && last.end_page == dst_s
                && last.synced_epoch == armed.synced_epoch
            {
                last.end_page = dst_e;
            } else {
                out.push(ArmedPageSpan {
                    start_page: dst_s,
                    end_page: dst_e,
                    synced_epoch: armed.synced_epoch,
                });
            }
        }
    }
    out
}

pub(super) fn transfer_segment_sync(
    buffer_sync: &mut HashMap<BufferHandle, BufferSyncState>,
    dst_span: RawUmaHeapSpan,
    segments: &[WinningCopySegment],
    is_new_span: bool,
) -> (Vec<PendingSpanCopy>, u64) {
    if segments.is_empty() {
        return (Vec::new(), 0);
    }
    let mut copies = Vec::with_capacity(segments.len());
    let mut copied_digests = Vec::new();
    let mut diverged_batch = Vec::with_capacity(segments.len());
    let mut seg_page_ranges = Vec::with_capacity(segments.len());
    let mut gva_copied_pages = Vec::new();
    let mut max_write_seq = 0u64;
    let mut max_gva_epoch = 0u64;
    let mut max_gva_seq = 0u64;
    for seg in segments {
        let src_offset = seg.start_va - seg.src_span.base_va;
        let dst_offset = seg.start_va - dst_span.base_va;
        let size = seg.end_va - seg.start_va;
        copies.push(PendingSpanCopy {
            src: seg.src_span.buffer,
            src_offset,
            dst: dst_span.buffer,
            dst_offset,
            size,
        });
        let src_start_page = src_offset / BUFFER_SYNC_PAGE_SIZE;
        let dst_start_page = dst_offset / BUFFER_SYNC_PAGE_SIZE;
        let dst_end_page = (seg.end_va - dst_span.base_va).div_ceil(BUFFER_SYNC_PAGE_SIZE);
        let page_count = size.div_ceil(BUFFER_SYNC_PAGE_SIZE);
        if let Some(old_sync) = buffer_sync.get(&seg.src_span.buffer) {
            for rel in 0..page_count {
                if let Some(digest) = old_sync.page_digests.get(src_start_page + rel) {
                    copied_digests.push((dst_start_page + rel, digest));
                }
            }
        }
        diverged_batch.push(DivergedPageRange {
            start_page: dst_start_page,
            end_page: dst_end_page,
            write_seq: seg.write_seq,
            definite: seg.definite,
        });
        seg_page_ranges.push((dst_start_page, dst_end_page));
        if seg.global_va_epoch > 0 {
            gva_copied_pages.push((dst_start_page, dst_end_page));
            max_gva_epoch = max_gva_epoch.max(seg.global_va_epoch);
            max_gva_seq = max_gva_seq.max(seg.write_seq);
        }
        max_write_seq = max_write_seq.max(seg.write_seq);
    }
    let transferred_armed = collect_armed_runs_for_segments(buffer_sync, dst_span, segments);
    let new_sync = buffer_sync.entry(dst_span.buffer).or_default();
    new_sync.page_digests.extend(copied_digests);
    if is_new_span {
        if !transferred_armed.is_empty() {
            new_sync.armed_runs = Arc::new(transferred_armed);
        }
    } else {
        coalesce_page_ranges(&mut seg_page_ranges);
        let armed_mut = Arc::make_mut(&mut new_sync.armed_runs);
        punch_out_armed_spans(armed_mut, &seg_page_ranges);
        for armed in transferred_armed {
            update_armed_spans(
                armed_mut,
                armed.start_page,
                armed.end_page,
                armed.synced_epoch,
            );
        }
    }
    if max_gva_epoch > 0 {
        new_sync.global_va_write_epoch = new_sync.global_va_write_epoch.max(max_gva_epoch);
        new_sync.global_va_write_seq = new_sync.global_va_write_seq.max(max_gva_seq);
        if is_new_span {
            let total_pages = dst_span.byte_size.div_ceil(BUFFER_SYNC_PAGE_SIZE);
            coalesce_page_ranges(&mut gva_copied_pages);
            new_sync.global_va_clean_epoch = max_gva_epoch;
            new_sync.global_va_clean_pages =
                subtract_page_ranges(&[(0, total_pages)], &gva_copied_pages);
        }
    }
    new_sync.mark_diverged_batch(&diverged_batch);
    (copies, max_write_seq)
}

pub(super) struct SpanCommitOutcome {
    pub redundant: Option<BufferHandle>,
    pub retired: Vec<BufferHandle>,
}

pub(super) fn commit_span_with_replacement(
    tables: &mut ObjectTables,
    dev_handle: u64,
    span: RawUmaHeapSpan,
    in_resource_heap: bool,
    newly_inserted: &mut RawUmaHeapBufferPool,
) -> SpanCommitOutcome {
    let Some(end) = span.base_va.checked_add(span.byte_size) else {
        return SpanCommitOutcome {
            redundant: Some(span.buffer),
            retired: Vec::new(),
        };
    };
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return SpanCommitOutcome {
            redundant: Some(span.buffer),
            retired: Vec::new(),
        };
    };
    if dev
        .raw_uma_heap_buffers
        .resolve(span.base_va, span.byte_size)
        .is_some()
    {
        return SpanCommitOutcome {
            redundant: Some(span.buffer),
            retired: Vec::new(),
        };
    }
    let overlapping = dev.raw_uma_heap_buffers.overlapping_meta(span.base_va, end);
    let inherited_in_heap = in_resource_heap
        || overlapping
            .iter()
            .any(|meta| meta.in_resource_heap && span_covers(span, meta.span));
    let covered: Vec<BufferHandle> = overlapping
        .iter()
        .filter(|meta| span_covers(span, meta.span))
        .map(|meta| meta.span.buffer)
        .collect();
    let candidates = collect_diverged_candidates(
        &dev.buffer_sync,
        &overlapping,
        dev.global_va_write_epoch,
        dev.global_va_write_seq,
        span.base_va,
        end,
    );
    let segments = resolve_winning_segments(&candidates, None);
    let (copies, max_write_seq) =
        transfer_segment_sync(&mut dev.buffer_sync, span, &segments, true);
    if !dev.raw_uma_heap_buffers.try_insert_with_kind_at_epoch(
        span,
        inherited_in_heap,
        dev.global_va_write_epoch,
    ) {
        return SpanCommitOutcome {
            redundant: Some(span.buffer),
            retired: Vec::new(),
        };
    }
    dev.buffer_refcounts.extend([(span.buffer, 1)]);
    if max_write_seq > 0 {
        dev.raw_uma_heap_buffers
            .note_gpu_write_seq(span.buffer, max_write_seq);
    }
    dev.raw_uma_heap_buffers.push_pending_span_copies(copies);
    let inserted = newly_inserted.try_insert_with_kind(span, inherited_in_heap);
    debug_assert!(inserted);
    let retired = if covered.is_empty() {
        Vec::new()
    } else {
        dev.raw_uma_heap_buffers.remove_by_buffers(&covered)
    };
    SpanCommitOutcome {
        redundant: None,
        retired,
    }
}

fn has_incomplete_device_queue_ticket(tables: &ObjectTables, dev_handle: u64) -> bool {
    let Some(gpu_dev) = tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.gpu_device.as_ref())
    else {
        return false;
    };
    tables
        .command_queues
        .values()
        .filter(|q| q.device_handle == dev_handle)
        .flat_map(|q| q.last_tickets.iter().copied().chain(q.last_ticket))
        .any(|ticket| !matches!(gpu_dev.is_ticket_completed(ticket), Ok(true)))
}

pub(super) fn finalize_retired_spans_batch(
    tables: &mut ObjectTables,
    dev_handle: u64,
    retired: &[BufferHandle],
) -> Vec<BufferHandle> {
    if retired.is_empty() {
        return Vec::new();
    }
    let in_flight_queue = has_incomplete_device_queue_ticket(tables, dev_handle);
    let immediate_destroy = {
        let Some(dev) = tables.devices.get_mut(&dev_handle) else {
            return retired.to_vec();
        };
        let pending_refs = dev.raw_uma_heap_buffers.pending_copy_buffer_set();
        let gpu_dev = dev.gpu_device.as_ref().map(Arc::clone);
        let mut immediate = Vec::new();
        let mut deferred = Vec::new();
        for &buf in retired {
            if pending_refs.contains(&buf) {
                deferred.push(buf);
            } else if gpu_dev
                .as_ref()
                .is_some_and(|gdev| dev.global_va_table.maybe_defer_destroy(gdev.as_ref(), buf))
            {
            } else if in_flight_queue {
                deferred.push(buf);
            } else {
                immediate.push(buf);
            }
        }
        dev.raw_uma_heap_buffers.defer_retired_buffers(deferred);
        immediate
    };
    release_raw_uma_spans_batch(tables, dev_handle, retired);
    immediate_destroy
}

pub(crate) fn emit_pending_span_copies(
    copies: &[PendingSpanCopy],
    digest_commits: &[BufferPageDigestCommit],
    gpu_ops: &mut Vec<RecordedGpuOp>,
) {
    if copies.is_empty() {
        return;
    }
    let mut uploaded_by_buf: HashMap<BufferHandle, Vec<(u64, u64)>> = HashMap::new();
    for commit in digest_commits {
        if commit.uploaded {
            uploaded_by_buf
                .entry(commit.buffer)
                .or_default()
                .push((commit.page_idx, commit.page_idx.saturating_add(1)));
        }
    }
    for ranges in uploaded_by_buf.values_mut() {
        coalesce_page_ranges(ranges);
    }
    let mut emitted = Vec::new();
    for &copy in copies {
        let Some(uploaded) = uploaded_by_buf.get(&copy.dst) else {
            emitted.push(copy);
            continue;
        };
        let dst_start_page = copy.dst_offset / BUFFER_SYNC_PAGE_SIZE;
        let dst_end_page = copy
            .dst_offset
            .saturating_add(copy.size)
            .div_ceil(BUFFER_SYNC_PAGE_SIZE);
        let surviving = subtract_page_ranges(&[(dst_start_page, dst_end_page)], uploaded);
        for (p_start, p_end) in surviving {
            let rel_start = p_start.saturating_sub(dst_start_page) * BUFFER_SYNC_PAGE_SIZE;
            let rel_end =
                (p_end.saturating_sub(dst_start_page) * BUFFER_SYNC_PAGE_SIZE).min(copy.size);
            if rel_end > rel_start {
                emitted.push(PendingSpanCopy {
                    src: copy.src,
                    src_offset: copy.src_offset.saturating_add(rel_start),
                    dst: copy.dst,
                    dst_offset: copy.dst_offset.saturating_add(rel_start),
                    size: rel_end - rel_start,
                });
            }
        }
    }
    if emitted.is_empty() {
        return;
    }
    gpu_ops.push(RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
        src_stage: BarrierStage::All,
        dst_stage: BarrierStage::Copy,
    }));
    let mut written_dsts: HashSet<BufferHandle> = HashSet::new();
    for copy in emitted {
        if written_dsts.contains(&copy.src) {
            gpu_ops.push(RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                src_stage: BarrierStage::Copy,
                dst_stage: BarrierStage::Copy,
            }));
            written_dsts.clear();
        }
        gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src: copy.src,
            src_offset: copy.src_offset,
            dst: copy.dst,
            dst_offset: copy.dst_offset,
            size: copy.size,
        }));
        written_dsts.extend([copy.dst]);
    }
    gpu_ops.push(RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
        src_stage: BarrierStage::Copy,
        dst_stage: BarrierStage::All,
    }));
}
