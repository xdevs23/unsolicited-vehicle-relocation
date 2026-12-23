// SPDX-License-Identifier: MIT

#[path = "buffer_dirty_alias.rs"]
mod alias;
#[path = "buffer_dirty_log.rs"]
mod log;
#[path = "buffer_dirty_plan.rs"]
mod plan;
#[path = "buffer_dirty_scan.rs"]
mod scan;
#[path = "buffer_dirty_spans.rs"]
mod spans;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_actor::{Actor, ActorHandle, Flow, Intake, OnceInit, ReplySender, spawn};
use uvr_guest_mem::PageDirtyTracker;
use uvr_runtime_core::{PhysicalPageStore, WrittenVirtualRanges};

use self::alias::{
    AliasSync, PageStoreSyncState, abort_alias_expand, expand_dirty_aliases, query_page_store,
};
use self::log::DirtyTrackLogState;
use self::plan::{
    LiveUmaRunInput, PendingLiveUmaPlan, PlanLiveUmaStep, plan_live_uma_finish, plan_live_uma_start,
};
pub(crate) use self::plan::{PlannedSubRun, plan_live_uma_sub_runs};
use self::scan::{ScanVaRangeStep, scan_va_range_since_finish, scan_va_range_since_start};
pub use self::spans::{ArmedPageSpan, RemappedPageSpan};
pub(crate) use self::spans::{
    BufferArmedCommit, BufferSyncCommits, RunCoverage, intersect_sorted_ranges,
    is_page_remapped_since, overlaps_sorted, punch_out_armed_spans, split_run_by_armed,
    update_armed_spans, update_remapped_spans,
};
use crate::buffer_page_sync::coalesce_page_ranges;
use crate::error::D3D12XError;

static SHARED_PAGE_TRACKER: OnceInit<Option<Arc<PageDirtyTracker>>> = OnceInit::new();

fn shared_page_tracker() -> Option<Arc<PageDirtyTracker>> {
    SHARED_PAGE_TRACKER
        .get_or_init(|| PageDirtyTracker::new().map(Arc::new))
        .clone()
}

pub(crate) type DirtyVaRangeScan = (u64, Vec<(u64, u64)>);

enum DirtyTrackerCmd {
    GetSyncState {
        reply: ReplySender<(u64, u64)>,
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
    RecordAndRearmRemappedVaRanges {
        ranges: Vec<(u64, u64)>,
        reply: ReplySender<()>,
    },
    ScanVaRangeSinceStart {
        start_va: u64,
        byte_len: u64,
        since_epoch: u64,
        xmem_sync: Option<WrittenVirtualRanges>,
        alias_sync: AliasSync,
        reply: ReplySender<ScanVaRangeStep>,
    },
    ScanVaRangeSinceFinish {
        start_va: u64,
        end_va: u64,
        since_epoch: u64,
        expand_id: u64,
        expanded: Option<Vec<(u64, u64)>>,
        heap_scan_failed: bool,
        reply: ReplySender<Option<DirtyVaRangeScan>>,
    },
    PlanLiveUmaStart {
        runs: Vec<LiveUmaRunInput>,
        xmem_sync: Option<WrittenVirtualRanges>,
        alias_sync: AliasSync,
        reply: ReplySender<PlanLiveUmaStep>,
    },
    PlanLiveUmaFinish {
        pending: PendingLiveUmaPlan,
        expand_id: u64,
        expanded: Option<Vec<(u64, u64)>>,
        reply: ReplySender<HashMap<(usize, usize), Vec<PlannedSubRun>>>,
    },
    AbortAliasExpand {
        expand_id: u64,
        reply: ReplySender<()>,
    },
}

struct UmaDirtyTrackerActor {
    page_tracker: Arc<PageDirtyTracker>,
    log: DirtyTrackLogState,
}

impl UmaDirtyTrackerActor {
    fn new(page_tracker: Arc<PageDirtyTracker>, dirty_log_evictions: Arc<AtomicU64>) -> Self {
        Self {
            page_tracker,
            log: DirtyTrackLogState::counting_evictions_in(dirty_log_evictions),
        }
    }

    fn handle_arm_va_range(&mut self, start_va: u64, byte_len: u64) -> Option<u64> {
        let aligned = PageDirtyTracker::align_page_range(start_va, byte_len)?;
        let ok = self.page_tracker.track_and_arm_range(start_va, byte_len);
        self.log.record_armed_ranges(&[aligned]);
        ok.then_some(self.log.current_epoch)
    }

    fn handle_record_and_rearm_remapped_va_ranges(&mut self, raw_ranges: &[(u64, u64)]) {
        let mut aligned: Vec<(u64, u64)> = raw_ranges
            .iter()
            .filter_map(|&(s, e)| {
                e.checked_sub(s)
                    .filter(|&len| len > 0)
                    .and_then(|len| PageDirtyTracker::align_page_range(s, len))
            })
            .collect();
        if aligned.is_empty() {
            return;
        }
        coalesce_page_ranges(&mut aligned);
        let overlap = intersect_sorted_ranges(&aligned, &self.log.armed_os_ranges);
        self.log.record_coalesced_ranges(aligned);
        let mut rearmed = Vec::new();
        for &(s, e) in &overlap {
            if self.page_tracker.track_and_arm_range(s, e - s) {
                rearmed.push((s, e));
            }
        }
        self.log.prune_non_wp_split_vas(&rearmed);
    }
}

impl Actor for UmaDirtyTrackerActor {
    type Message = DirtyTrackerCmd;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            DirtyTrackerCmd::GetSyncState { reply } => {
                reply.send((self.log.xmem_cursor, self.log.alias.alias_gen));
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
            DirtyTrackerCmd::RecordAndRearmRemappedVaRanges { ranges, reply } => {
                self.handle_record_and_rearm_remapped_va_ranges(&ranges);
                reply.send(());
            }
            DirtyTrackerCmd::ScanVaRangeSinceStart {
                start_va,
                byte_len,
                since_epoch,
                xmem_sync,
                alias_sync,
                reply,
            } => {
                reply.send(scan_va_range_since_start(
                    &self.page_tracker,
                    &mut self.log,
                    start_va,
                    byte_len,
                    since_epoch,
                    xmem_sync,
                    alias_sync,
                ));
            }
            DirtyTrackerCmd::ScanVaRangeSinceFinish {
                start_va,
                end_va,
                since_epoch,
                expand_id,
                expanded,
                heap_scan_failed,
                reply,
            } => {
                reply.send(scan_va_range_since_finish(
                    &mut self.log,
                    start_va,
                    end_va,
                    since_epoch,
                    expand_id,
                    expanded,
                    heap_scan_failed,
                ));
            }
            DirtyTrackerCmd::PlanLiveUmaStart {
                runs,
                xmem_sync,
                alias_sync,
                reply,
            } => {
                reply.send(plan_live_uma_start(
                    &self.page_tracker,
                    &mut self.log,
                    runs,
                    xmem_sync,
                    alias_sync,
                ));
            }
            DirtyTrackerCmd::PlanLiveUmaFinish {
                pending,
                expand_id,
                expanded,
                reply,
            } => {
                reply.send(plan_live_uma_finish(
                    &self.page_tracker,
                    &mut self.log,
                    pending,
                    expand_id,
                    expanded,
                ));
            }
            DirtyTrackerCmd::AbortAliasExpand { expand_id, reply } => {
                abort_alias_expand(&mut self.log, expand_id);
                reply.send(());
            }
        }
        Flow::Continue
    }
}

pub(crate) struct UmaDirtyTracker {
    page_tracker: Option<Arc<PageDirtyTracker>>,
    actor: OnceInit<Option<ActorHandle<DirtyTrackerCmd>>>,
    write_log_overflows: AtomicU64,
    dirty_log_evictions: Arc<AtomicU64>,
}

impl UmaDirtyTracker {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            page_tracker: shared_page_tracker(),
            actor: OnceInit::new(),
            write_log_overflows: AtomicU64::new(0),
            dirty_log_evictions: Arc::default(),
        }
    }

    pub(crate) fn take_write_log_overflows(&self) -> u64 {
        self.write_log_overflows.swap(0, Ordering::Relaxed)
    }

    pub(crate) fn take_dirty_log_evictions(&self) -> u64 {
        self.dirty_log_evictions.swap(0, Ordering::Relaxed)
    }

    fn sync_page_store(
        &self,
        actor: &ActorHandle<DirtyTrackerCmd>,
        page_store: Option<&dyn PhysicalPageStore>,
    ) -> Result<PageStoreSyncState, D3D12XError> {
        let sync = query_page_store(actor, page_store)?;
        if matches!(sync.xmem_sync, Some((_, None))) {
            let earlier = self.write_log_overflows.fetch_add(1, Ordering::Relaxed);
            debug_assert!(earlier < u64::MAX);
        }
        Ok(sync)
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
                    UmaDirtyTrackerActor::new(
                        Arc::clone(page_tracker),
                        Arc::clone(&self.dirty_log_evictions),
                    ),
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

    pub(crate) fn record_and_rearm_remapped_va_ranges(&self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let Some(actor) = self.actor() else {
            return;
        };
        if let Err(err) = actor.ask(|reply| DirtyTrackerCmd::RecordAndRearmRemappedVaRanges {
            ranges: ranges.to_vec(),
            reply,
        }) {
            eprintln!("uvr-hle-d3d12x: uma dirty tracker remap rearm ask failed: {err}");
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
        let sync = self.sync_page_store(actor, page_store)?;
        let step = actor
            .ask(|reply| DirtyTrackerCmd::ScanVaRangeSinceStart {
                start_va,
                byte_len,
                since_epoch,
                xmem_sync: sync.xmem_sync,
                alias_sync: sync.alias_sync,
                reply,
            })
            .map_err(|err| {
                eprintln!("uvr-hle-d3d12x: uma dirty tracker scan ask failed: {err}");
                D3D12XError::RuntimeFault
            })?;
        match step {
            ScanVaRangeStep::Ready(result) => Ok(result),
            ScanVaRangeStep::NeedsAliasExpand {
                expand_id,
                dirty_alias_vas,
                heap_scan_failed,
                end_va,
            } => {
                let expanded =
                    expand_dirty_aliases(actor, page_store, expand_id, &dirty_alias_vas)?;
                actor
                    .ask(|reply| DirtyTrackerCmd::ScanVaRangeSinceFinish {
                        start_va,
                        end_va,
                        since_epoch,
                        expand_id,
                        expanded,
                        heap_scan_failed,
                        reply,
                    })
                    .map_err(|err| {
                        eprintln!(
                            "uvr-hle-d3d12x: uma dirty tracker scan finish ask failed: {err}"
                        );
                        D3D12XError::RuntimeFault
                    })
            }
        }
    }

    fn plan_live_uma(
        &self,
        runs: Vec<LiveUmaRunInput>,
        page_store: Option<&dyn PhysicalPageStore>,
    ) -> Result<HashMap<(usize, usize), Vec<PlannedSubRun>>, D3D12XError> {
        let Some(actor) = self.actor() else {
            return Ok(HashMap::new());
        };
        let sync = self.sync_page_store(actor, page_store)?;
        let step = actor
            .ask(|reply| DirtyTrackerCmd::PlanLiveUmaStart {
                runs,
                xmem_sync: sync.xmem_sync,
                alias_sync: sync.alias_sync,
                reply,
            })
            .map_err(|err| {
                eprintln!("uvr-hle-d3d12x: uma dirty tracker plan ask failed: {err}");
                D3D12XError::RuntimeFault
            })?;
        match step {
            PlanLiveUmaStep::Ready(planned) => Ok(planned),
            PlanLiveUmaStep::NeedsAliasExpand {
                pending,
                expand_id,
                dirty_alias_vas,
            } => {
                let expanded =
                    expand_dirty_aliases(actor, page_store, expand_id, &dirty_alias_vas)?;
                actor
                    .ask(|reply| DirtyTrackerCmd::PlanLiveUmaFinish {
                        pending,
                        expand_id,
                        expanded,
                        reply,
                    })
                    .map_err(|err| {
                        eprintln!(
                            "uvr-hle-d3d12x: uma dirty tracker plan finish ask failed: {err}"
                        );
                        D3D12XError::RuntimeFault
                    })
            }
        }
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
#[path = "tests_uma_dirty_track_parallel.rs"]
mod parallel_tests;
#[cfg(test)]
#[path = "tests_uma_dirty_track_scale.rs"]
mod scale_tests;
#[cfg(test)]
#[path = "tests_uma_dirty_track_window.rs"]
mod window_tests;
