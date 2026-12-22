// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::PageDirtyTracker;
use uvr_runtime_core::{PhysicalPageStore, WrittenVirtualRanges};

use super::{
    ArmedPageSpan, BufferArmedCommit, DirtyTrackLogState, RunCoverage, UmaDirtyTracker,
    split_run_by_armed,
};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferRunData, coalesce_page_ranges,
};
use crate::error::D3D12XError;

pub(crate) struct PlannedSubRun {
    pub dirty_pages: Vec<(u64, u64)>,
    pub armed_commit: Option<BufferArmedCommit>,
}

pub(super) struct LiveUmaRunInput {
    pub key: (usize, usize),
    pub buffer: BufferHandle,
    pub dirty_generation: u64,
    pub byte_size: u64,
    pub base_addr: u64,
    pub start_page: u64,
    pub end_page: u64,
    pub armed_runs: Option<Arc<Vec<ArmedPageSpan>>>,
}

struct RunCoverageEntry {
    run_idx: usize,
    split: Vec<RunCoverage>,
}

struct SubRunArmFlag {
    cov: RunCoverage,
    needs_arm: bool,
    armed_ok: bool,
}

struct PendingRunArmPlan {
    run_idx: usize,
    sub_flags: Vec<SubRunArmFlag>,
}

fn sub_run_va_bounds(
    base_addr: u64,
    byte_size: u64,
    start_page: u64,
    end_page: u64,
) -> Option<(u64, u64)> {
    let aligned_start = start_page.checked_mul(BUFFER_SYNC_PAGE_SIZE)?;
    let aligned_end = end_page
        .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
        .min(byte_size);
    if aligned_end <= aligned_start {
        return None;
    }
    let va_start = base_addr.checked_add(aligned_start)?;
    let va_end = base_addr.checked_add(aligned_end)?;
    Some((va_start, va_end))
}

fn overlaps_sorted(sorted: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let idx = sorted.partition_point(|&(s, _)| s < end);
    idx > 0 && sorted[idx - 1].1 > start
}

fn push_va_overlap_pages(
    out: &mut Vec<(u64, u64)>,
    base_addr: u64,
    va_bounds: (u64, u64),
    page_bounds: (u64, u64),
    range: (u64, u64),
) {
    let (va_start, va_end) = va_bounds;
    let (start_page, end_page) = page_bounds;
    let ov_start = range.0.max(va_start);
    let ov_end = range.1.min(va_end);
    if ov_end <= ov_start {
        return;
    }
    let rel_start = ov_start - base_addr;
    let rel_end = ov_end - base_addr;
    let p_start = (rel_start / BUFFER_SYNC_PAGE_SIZE).max(start_page);
    let p_end = ((rel_end - 1) / BUFFER_SYNC_PAGE_SIZE + 1).min(end_page);
    if p_end > p_start {
        out.push((p_start, p_end));
    }
}

fn collect_dirty_pages_for_sub_run(
    log: &DirtyTrackLogState,
    synced_epoch: u64,
    base_addr: u64,
    va_bounds: (u64, u64),
    page_bounds: (u64, u64),
    aliased_ranges: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    let mut dirty = Vec::new();
    for &(entry_epoch, d_start, d_end) in log.entries.iter().rev() {
        if entry_epoch <= synced_epoch {
            break;
        }
        push_va_overlap_pages(
            &mut dirty,
            base_addr,
            va_bounds,
            page_bounds,
            (d_start, d_end),
        );
    }
    for &(a_start, a_end) in aliased_ranges {
        push_va_overlap_pages(
            &mut dirty,
            base_addr,
            va_bounds,
            page_bounds,
            (a_start, a_end),
        );
    }
    coalesce_page_ranges(&mut dirty);
    dirty
}

fn collect_armed_coverages(
    runs: &[LiveUmaRunInput],
    min_retained_epoch: u64,
) -> (Vec<RunCoverageEntry>, Vec<(u64, u64)>) {
    let mut scan_vas = Vec::new();
    let mut coverages = Vec::with_capacity(runs.len());
    for (run_idx, run) in runs.iter().enumerate() {
        let armed_slice = run.armed_runs.as_deref().map_or(&[][..], Vec::as_slice);
        let split = split_run_by_armed(run.start_page, run.end_page, armed_slice);
        for &cov in &split {
            if let RunCoverage::Armed {
                start_page,
                end_page,
                synced_epoch,
            } = cov
                && synced_epoch >= min_retained_epoch
                && let Some((va_s, va_e)) =
                    sub_run_va_bounds(run.base_addr, run.byte_size, start_page, end_page)
            {
                scan_vas.push((va_s, va_e));
            }
        }
        coverages.push(RunCoverageEntry { run_idx, split });
    }
    (coverages, scan_vas)
}

fn arm_sub_run_and_record(
    page_tracker: &PageDirtyTracker,
    base_addr: u64,
    byte_size: u64,
    start_page: u64,
    end_page: u64,
    attempted_arm_vas: &mut Vec<(u64, u64)>,
) -> bool {
    sub_run_va_bounds(base_addr, byte_size, start_page, end_page).is_some_and(|(va_s, va_e)| {
        let ok = page_tracker.track_and_arm_range(va_s, va_e - va_s);
        if let Some(aligned) = PageDirtyTracker::align_page_range(va_s, va_e - va_s) {
            attempted_arm_vas.push(aligned);
        }
        ok
    })
}

fn arm_untracked_sub_runs(
    runs: &[LiveUmaRunInput],
    coverages: Vec<RunCoverageEntry>,
    page_tracker: &PageDirtyTracker,
    pre_arm_min_retained: u64,
    fallback_vas: &[(u64, u64)],
) -> (Vec<PendingRunArmPlan>, Vec<(u64, u64)>) {
    let mut attempted_arm_vas = Vec::new();
    let mut pending_plans = Vec::with_capacity(coverages.len());
    for entry in coverages {
        let run = &runs[entry.run_idx];
        let mut sub_flags = Vec::with_capacity(entry.split.len());
        for cov in entry.split {
            let (start_page, end_page, needs_arm) = match cov {
                RunCoverage::Unarmed {
                    start_page,
                    end_page,
                } => (start_page, end_page, true),
                RunCoverage::Armed {
                    start_page,
                    end_page,
                    synced_epoch,
                } => {
                    let needs = synced_epoch < pre_arm_min_retained
                        || sub_run_va_bounds(run.base_addr, run.byte_size, start_page, end_page)
                            .is_some_and(|(s, e)| overlaps_sorted(fallback_vas, s, e));
                    (start_page, end_page, needs)
                }
            };
            let armed_ok = if needs_arm {
                arm_sub_run_and_record(
                    page_tracker,
                    run.base_addr,
                    run.byte_size,
                    start_page,
                    end_page,
                    &mut attempted_arm_vas,
                )
            } else {
                false
            };
            sub_flags.push(SubRunArmFlag {
                cov,
                needs_arm,
                armed_ok,
            });
        }
        pending_plans.push(PendingRunArmPlan {
            run_idx: entry.run_idx,
            sub_flags,
        });
    }
    (pending_plans, attempted_arm_vas)
}

fn rearm_overflow_evicted_sub_runs(
    runs: &[LiveUmaRunInput],
    pending_plans: &mut [PendingRunArmPlan],
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
) {
    loop {
        let min_retained = log.min_retained_epoch;
        let mut overflow_arm_vas = Vec::new();
        for plan in pending_plans.iter_mut() {
            let run = &runs[plan.run_idx];
            for flag in &mut plan.sub_flags {
                if flag.needs_arm {
                    continue;
                }
                if let RunCoverage::Armed {
                    start_page,
                    end_page,
                    synced_epoch,
                } = flag.cov
                    && synced_epoch < min_retained
                {
                    flag.needs_arm = true;
                    flag.armed_ok = arm_sub_run_and_record(
                        page_tracker,
                        run.base_addr,
                        run.byte_size,
                        start_page,
                        end_page,
                        &mut overflow_arm_vas,
                    );
                }
            }
        }
        if overflow_arm_vas.is_empty() {
            break;
        }
        log.record_ranges(&overflow_arm_vas);
    }
}

fn build_sub_run_plans(
    runs: &[LiveUmaRunInput],
    pending_plans: Vec<PendingRunArmPlan>,
    log: &DirtyTrackLogState,
    aliased_ranges: Option<&[(u64, u64)]>,
) -> HashMap<(usize, usize), Vec<PlannedSubRun>> {
    let snap_epoch = log.current_epoch;
    let mut planned = HashMap::with_capacity(pending_plans.len());
    for plan in pending_plans {
        let run = &runs[plan.run_idx];
        let mut sub_plans = Vec::with_capacity(plan.sub_flags.len());
        for flag in plan.sub_flags {
            match flag.cov {
                RunCoverage::Unarmed {
                    start_page,
                    end_page,
                } => {
                    sub_plans.push(PlannedSubRun {
                        dirty_pages: vec![(start_page, end_page)],
                        armed_commit: flag.armed_ok.then_some(BufferArmedCommit {
                            buffer: run.buffer,
                            dirty_generation: run.dirty_generation,
                            start_page,
                            end_page,
                            synced_epoch: snap_epoch,
                        }),
                    });
                }
                RunCoverage::Armed {
                    start_page,
                    end_page,
                    synced_epoch,
                } => {
                    if flag.needs_arm {
                        sub_plans.push(PlannedSubRun {
                            dirty_pages: vec![(start_page, end_page)],
                            armed_commit: flag.armed_ok.then_some(BufferArmedCommit {
                                buffer: run.buffer,
                                dirty_generation: run.dirty_generation,
                                start_page,
                                end_page,
                                synced_epoch: snap_epoch,
                            }),
                        });
                    } else if let Some(va_bounds) =
                        sub_run_va_bounds(run.base_addr, run.byte_size, start_page, end_page)
                    {
                        let dirty_pages = match aliased_ranges {
                            None => vec![(start_page, end_page)],
                            Some(aliased) => collect_dirty_pages_for_sub_run(
                                log,
                                synced_epoch,
                                run.base_addr,
                                va_bounds,
                                (start_page, end_page),
                                aliased,
                            ),
                        };
                        let armed_commit =
                            (snap_epoch != synced_epoch).then_some(BufferArmedCommit {
                                buffer: run.buffer,
                                dirty_generation: run.dirty_generation,
                                start_page,
                                end_page,
                                synced_epoch: snap_epoch,
                            });
                        sub_plans.push(PlannedSubRun {
                            dirty_pages,
                            armed_commit,
                        });
                    }
                }
            }
        }
        planned.extend([(run.key, sub_plans)]);
    }
    planned
}

pub(super) fn plan_live_uma_on_actor(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    runs: &[LiveUmaRunInput],
    xmem_sync: Option<WrittenVirtualRanges>,
    aliased_ranges: Option<&[(u64, u64)]>,
) -> HashMap<(usize, usize), Vec<PlannedSubRun>> {
    log.apply_xmem_sync(xmem_sync);
    if runs.is_empty() {
        return HashMap::new();
    }
    let (coverages, mut scan_vas) = collect_armed_coverages(runs, log.min_retained_epoch);
    if coverages.is_empty() {
        return HashMap::new();
    }

    coalesce_page_ranges(&mut scan_vas);
    let mut scanned_dirty = Vec::new();
    let mut fallback_vas = Vec::new();
    for &(va_s, va_e) in &scan_vas {
        if let Some(dirty) = page_tracker.scan_dirty_and_rearm(va_s, va_e - va_s) {
            scanned_dirty.extend(dirty);
        } else {
            let aligned =
                PageDirtyTracker::align_page_range(va_s, va_e - va_s).unwrap_or((va_s, va_e));
            fallback_vas.push(aligned);
        }
    }
    coalesce_page_ranges(&mut fallback_vas);
    log.record_ranges(&scanned_dirty);
    log.record_ranges(&fallback_vas);

    let pre_arm_min_retained = log.min_retained_epoch;
    let (mut pending_plans, attempted_arm_vas) = arm_untracked_sub_runs(
        runs,
        coverages,
        page_tracker,
        pre_arm_min_retained,
        &fallback_vas,
    );
    log.record_ranges(&attempted_arm_vas);
    rearm_overflow_evicted_sub_runs(runs, &mut pending_plans, page_tracker, log);

    build_sub_run_plans(runs, pending_plans, log, aliased_ranges)
}

pub(crate) fn plan_live_uma_sub_runs(
    candidates: &[BufferFlushCandidate],
    tracker: Option<&UmaDirtyTracker>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<HashMap<(usize, usize), Vec<PlannedSubRun>>, D3D12XError> {
    let Some(tracker) = tracker else {
        return Ok(HashMap::new());
    };
    if !tracker.is_available() {
        return Ok(HashMap::new());
    }
    let mut runs = Vec::new();
    for (cand_idx, cand) in candidates.iter().enumerate() {
        for (run_idx, run) in cand.runs.iter().enumerate() {
            let BufferRunData::LiveUma { base_addr } = run.data else {
                continue;
            };
            runs.push(LiveUmaRunInput {
                key: (cand_idx, run_idx),
                buffer: cand.gpu_buffer,
                dirty_generation: cand.dirty_generation,
                byte_size: cand.byte_size,
                base_addr,
                start_page: run.start_page,
                end_page: run.end_page,
                armed_runs: cand.armed_runs.clone(),
            });
        }
    }
    if runs.is_empty() {
        return Ok(HashMap::new());
    }
    tracker.plan_live_uma(runs, page_store)
}
