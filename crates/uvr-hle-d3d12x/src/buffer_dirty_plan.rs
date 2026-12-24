// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::PageDirtyTracker;
use uvr_runtime_core::{PhysicalPageStore, WrittenVirtualRanges};

use super::alias::{
    AliasSync, ResolvedAliasMode, apply_alias_expand_result, apply_alias_sync,
    collect_and_rearm_alias_dirty,
};
use super::scan::scan_va_clusters;
use super::spans::{collect_dirty_pages_for_sub_run, overlaps_sorted, sub_run_va_bounds};
use super::{
    ArmedPageSpan, BufferArmedCommit, DirtyTrackLogState, RunCoverage, UmaDirtyTracker,
    split_run_by_armed,
};
use crate::buffer_page_sync::{BufferFlushCandidate, BufferRunData, coalesce_page_ranges};
use crate::error::D3D12XError;

const CLEAN_EPOCH_REFRESH_LAG: u64 = 64;

pub(crate) struct PlannedSubRun {
    pub dirty_pages: Vec<(u64, u64)>,
    pub confirmed_cpu_write: bool,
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

struct ArmTarget {
    plan_idx: usize,
    flag_idx: usize,
    aligned: (u64, u64),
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
                let aligned =
                    PageDirtyTracker::align_page_range(va_s, va_e - va_s).unwrap_or((va_s, va_e));
                scan_vas.push(aligned);
            }
        }
        coverages.push(RunCoverageEntry { run_idx, split });
    }
    coalesce_page_ranges(&mut scan_vas);
    (coverages, scan_vas)
}

fn arm_targets_batched(
    page_tracker: &PageDirtyTracker,
    pending_plans: &mut [PendingRunArmPlan],
    targets: &[ArmTarget],
) -> Vec<(u64, u64)> {
    if targets.is_empty() {
        return Vec::new();
    }
    let mut batches: Vec<(u64, u64)> = targets.iter().map(|t| t.aligned).collect();
    coalesce_page_ranges(&mut batches);
    let mut failed_batches = Vec::new();
    for &(batch_s, batch_e) in &batches {
        if !page_tracker.track_and_arm_range(batch_s, batch_e - batch_s) {
            failed_batches.push((batch_s, batch_e));
        }
    }
    for target in targets {
        let (a_s, a_e) = target.aligned;
        let armed_ok = if failed_batches.is_empty() || !overlaps_sorted(&failed_batches, a_s, a_e) {
            true
        } else if failed_batches.binary_search(&(a_s, a_e)).is_ok() {
            false
        } else {
            page_tracker.track_and_arm_range(a_s, a_e - a_s)
        };
        pending_plans[target.plan_idx].sub_flags[target.flag_idx].armed_ok = armed_ok;
    }
    batches
}

fn arm_untracked_sub_runs(
    runs: &[LiveUmaRunInput],
    coverages: Vec<RunCoverageEntry>,
    page_tracker: &PageDirtyTracker,
    pre_arm_min_retained: u64,
    fallback_vas: &[(u64, u64)],
) -> (Vec<PendingRunArmPlan>, Vec<(u64, u64)>) {
    let mut targets = Vec::new();
    let mut pending_plans = Vec::with_capacity(coverages.len());
    for entry in coverages {
        let plan_idx = pending_plans.len();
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
            let flag_idx = sub_flags.len();
            if needs_arm
                && let Some((va_s, va_e)) =
                    sub_run_va_bounds(run.base_addr, run.byte_size, start_page, end_page)
                && let Some(aligned) = PageDirtyTracker::align_page_range(va_s, va_e - va_s)
            {
                targets.push(ArmTarget {
                    plan_idx,
                    flag_idx,
                    aligned,
                });
            }
            sub_flags.push(SubRunArmFlag {
                cov,
                needs_arm,
                armed_ok: false,
            });
        }
        pending_plans.push(PendingRunArmPlan {
            run_idx: entry.run_idx,
            sub_flags,
        });
    }
    let attempted_arm_vas = arm_targets_batched(page_tracker, &mut pending_plans, &targets);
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
        let mut targets = Vec::new();
        for (plan_idx, plan) in pending_plans.iter_mut().enumerate() {
            let run = &runs[plan.run_idx];
            for (flag_idx, flag) in plan.sub_flags.iter_mut().enumerate() {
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
                    flag.armed_ok = false;
                    if let Some((va_s, va_e)) =
                        sub_run_va_bounds(run.base_addr, run.byte_size, start_page, end_page)
                        && let Some(aligned) = PageDirtyTracker::align_page_range(va_s, va_e - va_s)
                    {
                        targets.push(ArmTarget {
                            plan_idx,
                            flag_idx,
                            aligned,
                        });
                    }
                }
            }
        }
        if targets.is_empty() {
            break;
        }
        let overflow_arm_vas = arm_targets_batched(page_tracker, pending_plans, &targets);
        log.record_armed_ranges(&overflow_arm_vas);
    }
}

fn build_sub_run_plans(
    runs: &[LiveUmaRunInput],
    pending_plans: Vec<PendingRunArmPlan>,
    log: &DirtyTrackLogState,
    aliased_ranges: Option<&[(u64, u64)]>,
) -> HashMap<(usize, usize), Vec<PlannedSubRun>> {
    log.telemetry
        .time_epoch_walk(|| walk_sub_run_epochs(runs, pending_plans, log, aliased_ranges))
}

fn walk_sub_run_epochs(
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
                        confirmed_cpu_write: false,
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
                            confirmed_cpu_write: false,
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
                        let (dirty_pages, confirmed_cpu_write) = match aliased_ranges {
                            None => (vec![(start_page, end_page)], false),
                            Some(aliased) => (
                                collect_dirty_pages_for_sub_run(
                                    log,
                                    synced_epoch,
                                    run.base_addr,
                                    va_bounds,
                                    (start_page, end_page),
                                    aliased,
                                ),
                                true,
                            ),
                        };
                        let should_commit = snap_epoch != synced_epoch
                            && (!dirty_pages.is_empty()
                                || snap_epoch.saturating_sub(synced_epoch)
                                    >= CLEAN_EPOCH_REFRESH_LAG
                                || (log.min_retained_epoch > 0
                                    && synced_epoch
                                        <= log
                                            .min_retained_epoch
                                            .saturating_add(CLEAN_EPOCH_REFRESH_LAG)));
                        let armed_commit = should_commit.then_some(BufferArmedCommit {
                            buffer: run.buffer,
                            dirty_generation: run.dirty_generation,
                            start_page,
                            end_page,
                            synced_epoch: snap_epoch,
                        });
                        sub_plans.push(PlannedSubRun {
                            dirty_pages,
                            confirmed_cpu_write,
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

pub(super) struct PendingLiveUmaPlan {
    runs: Vec<LiveUmaRunInput>,
    pending_plans: Vec<PendingRunArmPlan>,
}

pub(super) enum PlanLiveUmaStep {
    Ready(HashMap<(usize, usize), Vec<PlannedSubRun>>),
    NeedsAliasExpand {
        pending: PendingLiveUmaPlan,
        expand_id: u64,
        dirty_alias_vas: Vec<(u64, u64)>,
    },
}

pub(super) fn plan_live_uma_start(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    runs: Vec<LiveUmaRunInput>,
    xmem_sync: Option<WrittenVirtualRanges>,
    alias_sync: AliasSync,
) -> PlanLiveUmaStep {
    log.apply_xmem_sync(xmem_sync);
    if runs.is_empty() {
        return PlanLiveUmaStep::Ready(HashMap::new());
    }
    let alias_mode = apply_alias_sync(page_tracker, log, alias_sync);
    let (coverages, mut scan_vas) = collect_armed_coverages(&runs, log.min_retained_epoch);
    if coverages.is_empty() {
        return PlanLiveUmaStep::Ready(HashMap::new());
    }

    let runs_overlap_aliases = !log.alias.armed_alias_ranges.is_empty()
        && scan_vas
            .iter()
            .any(|&(s, e)| overlaps_sorted(&log.alias.armed_alias_ranges, s, e));
    let use_alias_tracking = matches!(alias_mode, ResolvedAliasMode::Tracked { .. });
    if use_alias_tracking && runs_overlap_aliases {
        scan_vas.extend_from_slice(&log.alias.armed_alias_ranges);
        coalesce_page_ranges(&mut scan_vas);
    }

    let mut scanned_dirty = Vec::new();
    let mut fallback_vas = Vec::new();
    let discovered_splits = log.telemetry.time_scan(|| {
        scan_va_clusters(
            page_tracker,
            &scan_vas,
            &log.non_wp_split_vas,
            &mut scanned_dirty,
            &mut fallback_vas,
        )
    });
    for split_va in discovered_splits {
        log.record_non_wp_split(split_va);
    }
    coalesce_page_ranges(&mut fallback_vas);
    log.record_ranges(&scanned_dirty);
    log.record_ranges(&fallback_vas);

    let (dirty_alias_vas, legacy_ranges) = match alias_mode {
        ResolvedAliasMode::Tracked { newly_added } => (
            collect_and_rearm_alias_dirty(
                page_tracker,
                log,
                newly_added,
                &scanned_dirty,
                &fallback_vas,
                runs_overlap_aliases,
            ),
            None,
        ),
        ResolvedAliasMode::Legacy(ranges) => (Vec::new(), Some(ranges)),
        ResolvedAliasMode::FallbackAll => (Vec::new(), None),
    };

    let pre_arm_min_retained = log.min_retained_epoch;
    let (mut pending_plans, attempted_arm_vas) = arm_untracked_sub_runs(
        &runs,
        coverages,
        page_tracker,
        pre_arm_min_retained,
        &fallback_vas,
    );
    log.record_armed_ranges(&attempted_arm_vas);
    rearm_overflow_evicted_sub_runs(&runs, &mut pending_plans, page_tracker, log);

    if !dirty_alias_vas.is_empty() {
        let expand_id = log.alias.register_pending_expand(dirty_alias_vas.clone());
        return PlanLiveUmaStep::NeedsAliasExpand {
            pending: PendingLiveUmaPlan {
                runs,
                pending_plans,
            },
            expand_id,
            dirty_alias_vas,
        };
    }

    let always_dirty = match legacy_ranges {
        Some(ref ranges) => ranges.as_deref(),
        None => Some(log.alias.unarmed_alias_ranges.as_slice()),
    };
    PlanLiveUmaStep::Ready(build_sub_run_plans(&runs, pending_plans, log, always_dirty))
}

pub(super) fn plan_live_uma_finish(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    mut pending: PendingLiveUmaPlan,
    expand_id: u64,
    expanded: Option<Vec<(u64, u64)>>,
) -> HashMap<(usize, usize), Vec<PlannedSubRun>> {
    apply_alias_expand_result(log, expand_id, expanded);
    rearm_overflow_evicted_sub_runs(&pending.runs, &mut pending.pending_plans, page_tracker, log);
    build_sub_run_plans(
        &pending.runs,
        pending.pending_plans,
        log,
        Some(&log.alias.unarmed_alias_ranges),
    )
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
