// SPDX-License-Identifier: MIT

#[path = "buffer_dirty_plan.rs"]
mod plan;
#[path = "buffer_dirty_scan.rs"]
mod scan;
#[path = "buffer_dirty_spans.rs"]
mod spans;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use uvr_actor::{Actor, ActorHandle, Flow, Intake, OnceInit, ReplySender, spawn};
use uvr_guest_mem::PageDirtyTracker;
use uvr_runtime_core::{ApiStatus, PhysicalPageStore, RuntimeError, WrittenVirtualRanges};

use self::plan::{LiveUmaRunInput, plan_live_uma_on_actor};
pub(crate) use self::plan::{PlannedSubRun, plan_live_uma_sub_runs};
pub use self::spans::ArmedPageSpan;
pub(crate) use self::spans::{
    BufferArmedCommit, BufferSyncCommits, RunCoverage, split_run_by_armed, update_armed_spans,
};
use self::spans::{
    intersect_sorted_ranges, normalize_va_ranges, overlaps_sorted, push_sorted_va_overlaps,
};
use crate::buffer_page_sync::coalesce_page_ranges;
use crate::error::D3D12XError;

const DIRTY_VA_LOG_MAX_INTERVALS: usize = 262_144;
const DIRTY_VA_LOG_MAX_EPOCHS: usize = 4096;
const MAX_NON_WP_SPLIT_VAS: usize = 1024;

static SHARED_PAGE_TRACKER: OnceInit<Option<Arc<PageDirtyTracker>>> = OnceInit::new();

fn shared_page_tracker() -> Option<Arc<PageDirtyTracker>> {
    SHARED_PAGE_TRACKER
        .get_or_init(|| PageDirtyTracker::new().map(Arc::new))
        .clone()
}

pub(crate) type DirtyVaRangeScan = (u64, Vec<(u64, u64)>);

pub(super) struct DirtyEpochEntry {
    pub(super) epoch: u64,
    pub(super) ranges: Vec<(u64, u64)>,
}

#[derive(Default)]
pub(super) struct DirtyTrackLogState {
    pub(super) xmem_cursor: u64,
    pub(super) current_epoch: u64,
    pub(super) min_retained_epoch: u64,
    pub(super) epochs: VecDeque<DirtyEpochEntry>,
    pub(super) total_intervals: usize,
    pub(super) armed_os_ranges: Vec<(u64, u64)>,
    pub(super) non_wp_split_vas: Vec<u64>,
}

impl DirtyTrackLogState {
    fn record_coalesced_ranges(&mut self, merged: Vec<(u64, u64)>) {
        if merged.is_empty() {
            return;
        }
        let next_epoch = self.current_epoch.wrapping_add(1);
        if next_epoch == 0 {
            self.epochs.clear();
            self.total_intervals = 0;
            self.current_epoch = 1;
            self.min_retained_epoch = 1;
            return;
        }
        self.current_epoch = next_epoch;
        self.total_intervals = self.total_intervals.saturating_add(merged.len());
        self.epochs.push_back(DirtyEpochEntry {
            epoch: next_epoch,
            ranges: merged,
        });
        while self.total_intervals > DIRTY_VA_LOG_MAX_INTERVALS
            || self.epochs.len() > DIRTY_VA_LOG_MAX_EPOCHS
        {
            let Some(evicted) = self.epochs.pop_front() else {
                break;
            };
            self.total_intervals = self.total_intervals.saturating_sub(evicted.ranges.len());
            self.min_retained_epoch = self.min_retained_epoch.max(evicted.epoch);
        }
    }

    pub(super) fn record_ranges(&mut self, raw_ranges: &[(u64, u64)]) {
        let mut merged: Vec<(u64, u64)> =
            raw_ranges.iter().copied().filter(|&(s, e)| e > s).collect();
        if merged.is_empty() {
            return;
        }
        coalesce_page_ranges(&mut merged);
        self.record_coalesced_ranges(merged);
    }

    pub(super) fn record_armed_ranges(&mut self, raw_ranges: &[(u64, u64)]) {
        let mut coalesced: Vec<(u64, u64)> =
            raw_ranges.iter().copied().filter(|&(s, e)| e > s).collect();
        if coalesced.is_empty() {
            return;
        }
        coalesce_page_ranges(&mut coalesced);
        let overlap = intersect_sorted_ranges(&coalesced, &self.armed_os_ranges);
        let armed_grew = overlap != coalesced;
        if !overlap.is_empty() {
            self.record_coalesced_ranges(overlap);
        }
        if armed_grew {
            self.non_wp_split_vas.clear();
            self.armed_os_ranges.extend(coalesced);
            coalesce_page_ranges(&mut self.armed_os_ranges);
        } else {
            self.non_wp_split_vas
                .retain(|&va| !overlaps_sorted(&coalesced, va, va.saturating_add(1)));
        }
    }

    pub(super) fn record_non_wp_split(&mut self, split_va: u64) {
        if let Err(idx) = self.non_wp_split_vas.binary_search(&split_va) {
            if self.non_wp_split_vas.len() >= MAX_NON_WP_SPLIT_VAS {
                self.non_wp_split_vas.clear();
                self.non_wp_split_vas.push(split_va);
            } else {
                self.non_wp_split_vas.insert(idx, split_va);
            }
        }
    }

    pub(super) fn record_overflow(&mut self) {
        let next_epoch = self.current_epoch.wrapping_add(1).max(1);
        self.current_epoch = next_epoch;
        self.min_retained_epoch = next_epoch;
        self.epochs.clear();
        self.total_intervals = 0;
        self.non_wp_split_vas.clear();
    }

    pub(super) fn apply_xmem_sync(&mut self, sync: Option<WrittenVirtualRanges>) {
        let Some((new_cursor, maybe_ranges)) = sync else {
            return;
        };
        match maybe_ranges {
            None => {
                if new_cursor > self.xmem_cursor {
                    self.xmem_cursor = new_cursor;
                }
                self.record_overflow();
            }
            Some(ranges) => {
                if new_cursor < self.xmem_cursor {
                    return;
                }
                self.xmem_cursor = new_cursor;
                if !ranges.is_empty() {
                    self.record_ranges(&ranges);
                }
            }
        }
    }
}

enum DirtyTrackerCmd {
    GetXmemCursor {
        reply: ReplySender<u64>,
    },
    ArmVaRange {
        start_va: u64,
        byte_len: u64,
        reply: ReplySender<Option<u64>>,
    },
    RecordDirtyVaRanges {
        ranges: Vec<(u64, u64)>,
        reply: ReplySender<()>,
    },
    ScanVaRangeSince {
        start_va: u64,
        byte_len: u64,
        since_epoch: u64,
        xmem_sync: Option<WrittenVirtualRanges>,
        aliased_ranges: Option<Vec<(u64, u64)>>,
        reply: ReplySender<Option<DirtyVaRangeScan>>,
    },
    PlanLiveUma {
        runs: Vec<LiveUmaRunInput>,
        xmem_sync: Option<WrittenVirtualRanges>,
        aliased_ranges: Option<Vec<(u64, u64)>>,
        reply: ReplySender<HashMap<(usize, usize), Vec<PlannedSubRun>>>,
    },
}

struct UmaDirtyTrackerActor {
    page_tracker: Arc<PageDirtyTracker>,
    log: DirtyTrackLogState,
}

impl UmaDirtyTrackerActor {
    fn new(page_tracker: Arc<PageDirtyTracker>) -> Self {
        Self {
            page_tracker,
            log: DirtyTrackLogState::default(),
        }
    }

    fn handle_arm_va_range(&mut self, start_va: u64, byte_len: u64) -> Option<u64> {
        let aligned = PageDirtyTracker::align_page_range(start_va, byte_len)?;
        let ok = self.page_tracker.track_and_arm_range(start_va, byte_len);
        self.log.record_armed_ranges(&[aligned]);
        ok.then_some(self.log.current_epoch)
    }

    fn handle_scan_va_range_since(
        &mut self,
        start_va: u64,
        byte_len: u64,
        since_epoch: u64,
        xmem_sync: Option<WrittenVirtualRanges>,
        aliased_ranges: Option<Vec<(u64, u64)>>,
    ) -> Option<DirtyVaRangeScan> {
        self.log.apply_xmem_sync(xmem_sync);
        let aligned = PageDirtyTracker::align_page_range(start_va, byte_len)?;
        let end_va = start_va.checked_add(byte_len)?;
        let Some(dirty) = self.page_tracker.scan_dirty_and_rearm(start_va, byte_len) else {
            self.log.record_ranges(&[aligned]);
            return None;
        };
        self.log.record_ranges(&dirty);
        if since_epoch < self.log.min_retained_epoch || since_epoch > self.log.current_epoch {
            return None;
        }
        let current_epoch = self.log.current_epoch;
        let mut overlapping = Vec::new();
        if since_epoch < current_epoch {
            for entry in self.log.epochs.iter().rev() {
                if entry.epoch <= since_epoch {
                    break;
                }
                push_sorted_va_overlaps(&mut overlapping, &entry.ranges, start_va, end_va);
            }
        }
        match aliased_ranges {
            None => overlapping.push((start_va, end_va)),
            Some(mut aliased) => {
                normalize_va_ranges(&mut aliased);
                push_sorted_va_overlaps(&mut overlapping, &aliased, start_va, end_va);
            }
        }
        coalesce_page_ranges(&mut overlapping);
        Some((current_epoch, overlapping))
    }
}

impl Actor for UmaDirtyTrackerActor {
    type Message = DirtyTrackerCmd;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            DirtyTrackerCmd::GetXmemCursor { reply } => {
                reply.send(self.log.xmem_cursor);
            }
            DirtyTrackerCmd::ArmVaRange {
                start_va,
                byte_len,
                reply,
            } => {
                reply.send(self.handle_arm_va_range(start_va, byte_len));
            }
            DirtyTrackerCmd::RecordDirtyVaRanges { ranges, reply } => {
                self.log.record_ranges(&ranges);
                reply.send(());
            }
            DirtyTrackerCmd::ScanVaRangeSince {
                start_va,
                byte_len,
                since_epoch,
                xmem_sync,
                aliased_ranges,
                reply,
            } => {
                reply.send(self.handle_scan_va_range_since(
                    start_va,
                    byte_len,
                    since_epoch,
                    xmem_sync,
                    aliased_ranges,
                ));
            }
            DirtyTrackerCmd::PlanLiveUma {
                runs,
                xmem_sync,
                aliased_ranges,
                reply,
            } => {
                reply.send(plan_live_uma_on_actor(
                    &self.page_tracker,
                    &mut self.log,
                    &runs,
                    xmem_sync,
                    aliased_ranges,
                ));
            }
        }
        Flow::Continue
    }
}

fn map_page_store_err(err: &RuntimeError) -> D3D12XError {
    eprintln!("uvr-hle-d3d12x: physical page store query failed: {err}");
    if matches!(
        err,
        RuntimeError::Api {
            status: ApiStatus::Fault,
            ..
        }
    ) {
        D3D12XError::RuntimeFault
    } else {
        D3D12XError::InvalidArgument
    }
}

struct PageStoreSyncState {
    xmem_sync: Option<WrittenVirtualRanges>,
    aliased_ranges: Option<Vec<(u64, u64)>>,
}

fn query_page_store(
    actor: &ActorHandle<DirtyTrackerCmd>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<PageStoreSyncState, D3D12XError> {
    let Some(store) = page_store else {
        return Ok(PageStoreSyncState {
            xmem_sync: None,
            aliased_ranges: Some(Vec::new()),
        });
    };
    let prev_cursor = actor
        .ask(|reply| DirtyTrackerCmd::GetXmemCursor { reply })
        .map_err(|err| {
            eprintln!("uvr-hle-d3d12x: uma dirty tracker cursor ask failed: {err}");
            D3D12XError::RuntimeFault
        })?;
    let aliased_ranges = store
        .aliased_virtual_ranges()
        .map_err(|err| map_page_store_err(&err))?;
    let written = store
        .written_virtual_ranges_since(prev_cursor)
        .map_err(|err| map_page_store_err(&err))?;
    Ok(PageStoreSyncState {
        xmem_sync: Some(written),
        aliased_ranges,
    })
}

pub(crate) struct UmaDirtyTracker {
    page_tracker: Option<Arc<PageDirtyTracker>>,
    actor: OnceInit<Option<ActorHandle<DirtyTrackerCmd>>>,
}

impl UmaDirtyTracker {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            page_tracker: shared_page_tracker(),
            actor: OnceInit::new(),
        }
    }

    #[must_use]
    pub(crate) fn is_available(&self) -> bool {
        self.page_tracker.is_some()
    }

    fn actor(&self) -> Option<&ActorHandle<DirtyTrackerCmd>> {
        let page_tracker = self.page_tracker.as_ref()?;
        self.actor
            .get_or_init(|| {
                match spawn(
                    "uvr-uma-dirty",
                    Intake::unbounded(),
                    UmaDirtyTrackerActor::new(Arc::clone(page_tracker)),
                ) {
                    Ok(handle) => Some(handle),
                    Err(err) => {
                        eprintln!("uvr-hle-d3d12x: uma dirty tracker actor spawn failed: {err}");
                        None
                    }
                }
            })
            .as_ref()
    }

    pub(crate) fn record_dirty_va_ranges(&self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let Some(actor) = self.actor() else {
            return;
        };
        if let Err(err) = actor.ask(|reply| DirtyTrackerCmd::RecordDirtyVaRanges {
            ranges: ranges.to_vec(),
            reply,
        }) {
            eprintln!("uvr-hle-d3d12x: uma dirty tracker record ask failed: {err}");
        }
    }

    #[must_use]
    pub(crate) fn arm_va_range(&self, start_va: u64, byte_len: u64) -> Option<u64> {
        let actor = self.actor()?;
        match actor.ask(|reply| DirtyTrackerCmd::ArmVaRange {
            start_va,
            byte_len,
            reply,
        }) {
            Ok(epoch) => epoch,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: uma dirty tracker arm ask failed: {err}");
                None
            }
        }
    }

    pub(crate) fn scan_va_range_since(
        &self,
        start_va: u64,
        byte_len: u64,
        since_epoch: u64,
        page_store: Option<&dyn PhysicalPageStore>,
    ) -> Result<Option<DirtyVaRangeScan>, D3D12XError> {
        let Some(actor) = self.actor() else {
            return Ok(None);
        };
        let sync = query_page_store(actor, page_store)?;
        actor
            .ask(|reply| DirtyTrackerCmd::ScanVaRangeSince {
                start_va,
                byte_len,
                since_epoch,
                xmem_sync: sync.xmem_sync,
                aliased_ranges: sync.aliased_ranges,
                reply,
            })
            .map_err(|err| {
                eprintln!("uvr-hle-d3d12x: uma dirty tracker scan ask failed: {err}");
                D3D12XError::RuntimeFault
            })
    }

    fn plan_live_uma(
        &self,
        runs: Vec<LiveUmaRunInput>,
        page_store: Option<&dyn PhysicalPageStore>,
    ) -> Result<HashMap<(usize, usize), Vec<PlannedSubRun>>, D3D12XError> {
        let Some(actor) = self.actor() else {
            return Ok(HashMap::new());
        };
        let sync = query_page_store(actor, page_store)?;
        actor
            .ask(|reply| DirtyTrackerCmd::PlanLiveUma {
                runs,
                xmem_sync: sync.xmem_sync,
                aliased_ranges: sync.aliased_ranges,
                reply,
            })
            .map_err(|err| {
                eprintln!("uvr-hle-d3d12x: uma dirty tracker plan ask failed: {err}");
                D3D12XError::RuntimeFault
            })
    }
}

impl Drop for UmaDirtyTracker {
    fn drop(&mut self) {
        if let Some(Some(actor)) = self.actor.get()
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-d3d12x: uma dirty tracker actor stop failed: {err}");
        }
    }
}

#[cfg(test)]
#[path = "tests_uma_dirty_track_scale.rs"]
mod scale_tests;
#[cfg(test)]
#[path = "tests_uma_dirty_track_window.rs"]
mod window_tests;
