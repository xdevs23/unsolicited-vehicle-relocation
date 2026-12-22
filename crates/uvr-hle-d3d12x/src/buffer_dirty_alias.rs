// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_actor::ActorHandle;
use uvr_guest_mem::PageDirtyTracker;
use uvr_runtime_core::{ApiStatus, PhysicalPageStore, RuntimeError, WrittenVirtualRanges};

use super::spans::{intersect_sorted_ranges, normalize_va_ranges};
use super::{DirtyTrackLogState, DirtyTrackerCmd};
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::error::D3D12XError;

pub(super) enum AliasSync {
    None,
    Unchanged {
        generation: u64,
    },
    Updated {
        generation: u64,
        ranges: Vec<(u64, u64)>,
    },
    Legacy(Option<Vec<(u64, u64)>>),
}

pub(super) enum ResolvedAliasMode {
    Legacy(Option<Vec<(u64, u64)>>),
    Tracked { newly_added: Vec<(u64, u64)> },
    FallbackAll,
}

pub(super) struct AliasTrackState {
    pub(super) alias_gen: u64,
    pub(super) armed_alias_ranges: Vec<(u64, u64)>,
    pub(super) unarmed_alias_ranges: Vec<(u64, u64)>,
    pub(super) alias_tracking_supported: bool,
    next_expand_id: u64,
    pending_expands: BTreeMap<u64, Vec<(u64, u64)>>,
}

impl Default for AliasTrackState {
    fn default() -> Self {
        Self {
            alias_gen: 0,
            armed_alias_ranges: Vec::new(),
            unarmed_alias_ranges: Vec::new(),
            alias_tracking_supported: true,
            next_expand_id: 1,
            pending_expands: BTreeMap::new(),
        }
    }
}

impl AliasTrackState {
    pub(super) fn register_pending_expand(&mut self, dirty_alias_vas: Vec<(u64, u64)>) -> u64 {
        let id = self.next_expand_id;
        self.next_expand_id = self.next_expand_id.wrapping_add(1).max(1);
        if self.pending_expands.insert(id, dirty_alias_vas).is_some() {
            eprintln!("uvr-hle-d3d12x: duplicate pending alias expand id {id}");
        }
        id
    }

    pub(super) fn finish_pending_expand(&mut self, expand_id: u64) -> bool {
        self.pending_expands.remove(&expand_id).is_some()
    }

    pub(super) fn extend_with_pending_expands(&self, out: &mut Vec<(u64, u64)>) {
        for ranges in self.pending_expands.values() {
            out.extend_from_slice(ranges);
        }
    }

    pub(super) fn disable_alias_tracking(&mut self) {
        self.alias_tracking_supported = false;
        self.unarmed_alias_ranges
            .append(&mut self.armed_alias_ranges);
        coalesce_page_ranges(&mut self.unarmed_alias_ranges);
    }
}

pub(super) fn subtract_va_ranges(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    if a.is_empty() {
        return Vec::new();
    }
    if b.is_empty() {
        return a.to_vec();
    }
    let mut out = Vec::new();
    let mut j = 0usize;
    for &(a_start, a_end) in a {
        if a_end <= a_start {
            continue;
        }
        while j < b.len() && b[j].1 <= a_start {
            j += 1;
        }
        let mut cursor = a_start;
        let mut k = j;
        while k < b.len() && b[k].0 < a_end {
            let (b_start, b_end) = b[k];
            if b_start > cursor {
                out.push((cursor, b_start));
            }
            cursor = cursor.max(b_end);
            if cursor >= a_end {
                break;
            }
            k += 1;
        }
        if cursor < a_end {
            out.push((cursor, a_end));
        }
    }
    out
}

fn align_and_coalesce_va_ranges(ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut aligned: Vec<(u64, u64)> = ranges
        .into_iter()
        .filter(|&(s, e)| e > s)
        .filter_map(|(s, e)| PageDirtyTracker::align_page_range(s, e - s))
        .collect();
    coalesce_page_ranges(&mut aligned);
    aligned
}

fn arm_alias_range_recursive(
    page_tracker: &PageDirtyTracker,
    start: u64,
    end: u64,
    min_split_bytes: u64,
    armed_out: &mut Vec<(u64, u64)>,
    unarmed_out: &mut Vec<(u64, u64)>,
) {
    if end <= start {
        return;
    }
    if page_tracker.track_and_arm_range(start, end - start) {
        armed_out.push((start, end));
        return;
    }
    let len = end - start;
    if len <= min_split_bytes {
        unarmed_out.push((start, end));
        return;
    }
    let half_pages = (len / min_split_bytes) / 2;
    if half_pages == 0 {
        unarmed_out.push((start, end));
        return;
    }
    let mid = start + half_pages * min_split_bytes;
    arm_alias_range_recursive(
        page_tracker,
        start,
        mid,
        min_split_bytes,
        armed_out,
        unarmed_out,
    );
    arm_alias_range_recursive(
        page_tracker,
        mid,
        end,
        min_split_bytes,
        armed_out,
        unarmed_out,
    );
}

struct ArmedAliasBatch {
    armed: Vec<(u64, u64)>,
    unarmed: Vec<(u64, u64)>,
}

fn arm_alias_ranges(page_tracker: &PageDirtyTracker, ranges: &[(u64, u64)]) -> ArmedAliasBatch {
    let min_split_bytes = PageDirtyTracker::align_page_range(0, 1)
        .map_or(BUFFER_SYNC_PAGE_SIZE, |(s, e)| e.saturating_sub(s))
        .max(1);
    let mut armed = Vec::new();
    let mut unarmed = Vec::new();
    for &(start, end) in ranges {
        arm_alias_range_recursive(
            page_tracker,
            start,
            end,
            min_split_bytes,
            &mut armed,
            &mut unarmed,
        );
    }
    ArmedAliasBatch { armed, unarmed }
}

pub(super) fn apply_alias_sync(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    alias_sync: AliasSync,
) -> ResolvedAliasMode {
    match alias_sync {
        AliasSync::None => ResolvedAliasMode::Legacy(Some(Vec::new())),
        AliasSync::Legacy(mut ranges) => {
            if let Some(ref mut aliased) = ranges {
                normalize_va_ranges(aliased);
            }
            ResolvedAliasMode::Legacy(ranges)
        }
        AliasSync::Unchanged { generation } => {
            if generation > log.alias.alias_gen {
                log.alias.alias_gen = generation;
            }
            if log.alias.alias_tracking_supported {
                ResolvedAliasMode::Tracked {
                    newly_added: Vec::new(),
                }
            } else {
                ResolvedAliasMode::FallbackAll
            }
        }
        AliasSync::Updated { generation, ranges } => {
            if generation < log.alias.alias_gen
                || (generation == log.alias.alias_gen && log.alias.alias_gen != 0)
            {
                return if log.alias.alias_tracking_supported {
                    ResolvedAliasMode::Tracked {
                        newly_added: Vec::new(),
                    }
                } else {
                    ResolvedAliasMode::FallbackAll
                };
            }
            let aligned = align_and_coalesce_va_ranges(ranges);
            if !log.alias.alias_tracking_supported {
                log.alias.armed_alias_ranges.clear();
                log.alias.unarmed_alias_ranges = aligned;
                log.alias.alias_gen = generation;
                return ResolvedAliasMode::FallbackAll;
            }
            log.alias.armed_alias_ranges =
                intersect_sorted_ranges(&log.alias.armed_alias_ranges, &aligned);
            let newly_added = subtract_va_ranges(&aligned, &log.alias.armed_alias_ranges);
            log.alias.unarmed_alias_ranges.clear();
            if !newly_added.is_empty() {
                let ArmedAliasBatch {
                    armed: mut newly_armed,
                    unarmed: mut newly_unarmed,
                } = arm_alias_ranges(page_tracker, &newly_added);
                coalesce_page_ranges(&mut newly_armed);
                coalesce_page_ranges(&mut newly_unarmed);
                if !newly_armed.is_empty() {
                    log.alias.armed_alias_ranges.extend_from_slice(&newly_armed);
                    coalesce_page_ranges(&mut log.alias.armed_alias_ranges);
                    log.record_armed_ranges(&newly_armed);
                    log.record_ranges(&newly_armed);
                }
                if !newly_unarmed.is_empty() {
                    log.record_ranges(&newly_unarmed);
                    log.alias.unarmed_alias_ranges = newly_unarmed;
                }
            }
            log.alias.alias_gen = generation;
            ResolvedAliasMode::Tracked { newly_added }
        }
    }
}

pub(super) fn collect_and_rearm_alias_dirty(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    newly_added: Vec<(u64, u64)>,
    scanned_dirty: &[(u64, u64)],
    fallback_vas: &[(u64, u64)],
    include_unarmed_and_pending: bool,
) -> Vec<(u64, u64)> {
    let mut combined_dirty = Vec::with_capacity(scanned_dirty.len() + fallback_vas.len());
    combined_dirty.extend_from_slice(scanned_dirty);
    combined_dirty.extend_from_slice(fallback_vas);
    normalize_va_ranges(&mut combined_dirty);

    let mut to_expand = newly_added;
    if !combined_dirty.is_empty() && !log.alias.armed_alias_ranges.is_empty() {
        let hit_aliases = intersect_sorted_ranges(&combined_dirty, &log.alias.armed_alias_ranges);
        to_expand.extend(hit_aliases);
    }

    if !fallback_vas.is_empty() && !log.alias.armed_alias_ranges.is_empty() {
        let alias_fallbacks = intersect_sorted_ranges(fallback_vas, &log.alias.armed_alias_ranges);
        if !alias_fallbacks.is_empty() {
            let ArmedAliasBatch {
                armed: mut rearmed,
                unarmed: mut failed_rearm,
            } = arm_alias_ranges(page_tracker, &alias_fallbacks);
            coalesce_page_ranges(&mut rearmed);
            coalesce_page_ranges(&mut failed_rearm);
            if !rearmed.is_empty() {
                log.record_armed_ranges(&rearmed);
                log.record_ranges(&rearmed);
            }
            if !failed_rearm.is_empty() {
                log.alias.armed_alias_ranges =
                    subtract_va_ranges(&log.alias.armed_alias_ranges, &failed_rearm);
                log.alias
                    .unarmed_alias_ranges
                    .extend_from_slice(&failed_rearm);
                coalesce_page_ranges(&mut log.alias.unarmed_alias_ranges);
                log.record_ranges(&failed_rearm);
            }
        }
    }

    if include_unarmed_and_pending {
        to_expand.extend_from_slice(&log.alias.unarmed_alias_ranges);
        log.alias.extend_with_pending_expands(&mut to_expand);
    }
    normalize_va_ranges(&mut to_expand);
    to_expand
}

pub(super) fn apply_alias_expand_result(
    log: &mut DirtyTrackLogState,
    expand_id: u64,
    expanded: Option<Vec<(u64, u64)>>,
) {
    if !log.alias.finish_pending_expand(expand_id) {
        eprintln!("uvr-hle-d3d12x: missing pending alias expand id {expand_id}");
    }
    match expanded {
        Some(ranges) => {
            log.record_ranges(&ranges);
        }
        None => {
            log.alias.disable_alias_tracking();
        }
    }
}

pub(super) fn abort_alias_expand(log: &mut DirtyTrackLogState, expand_id: u64) {
    if !log.alias.finish_pending_expand(expand_id) {
        eprintln!("uvr-hle-d3d12x: missing aborted alias expand id {expand_id}");
    }
    log.record_overflow();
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

pub(super) struct PageStoreSyncState {
    pub(super) xmem_sync: Option<WrittenVirtualRanges>,
    pub(super) alias_sync: AliasSync,
}

pub(super) fn query_page_store(
    actor: &ActorHandle<DirtyTrackerCmd>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<PageStoreSyncState, D3D12XError> {
    let Some(store) = page_store else {
        return Ok(PageStoreSyncState {
            xmem_sync: None,
            alias_sync: AliasSync::None,
        });
    };
    let (prev_cursor, prev_alias_gen) = actor
        .ask(|reply| DirtyTrackerCmd::GetSyncState { reply })
        .map_err(|err| {
            eprintln!("uvr-hle-d3d12x: uma dirty tracker sync state ask failed: {err}");
            D3D12XError::RuntimeFault
        })?;
    let written = store
        .written_virtual_ranges_since(prev_cursor)
        .map_err(|err| map_page_store_err(&err))?;
    let alias_sync = match store
        .aliased_virtual_ranges_versioned(prev_alias_gen)
        .map_err(|err| map_page_store_err(&err))?
    {
        Some((generation, None)) => AliasSync::Unchanged { generation },
        Some((generation, Some(ranges))) => AliasSync::Updated { generation, ranges },
        None => {
            let aliased_ranges = store
                .aliased_virtual_ranges()
                .map_err(|err| map_page_store_err(&err))?;
            AliasSync::Legacy(aliased_ranges)
        }
    };
    Ok(PageStoreSyncState {
        xmem_sync: Some(written),
        alias_sync,
    })
}

struct PendingAliasExpandGuard<'a> {
    actor: &'a ActorHandle<DirtyTrackerCmd>,
    expand_id: u64,
    active: bool,
}

impl<'a> PendingAliasExpandGuard<'a> {
    const fn new(actor: &'a ActorHandle<DirtyTrackerCmd>, expand_id: u64) -> Self {
        Self {
            actor,
            expand_id,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for PendingAliasExpandGuard<'_> {
    fn drop(&mut self) {
        if self.active
            && let Err(err) = self.actor.ask(|reply| DirtyTrackerCmd::AbortAliasExpand {
                expand_id: self.expand_id,
                reply,
            })
        {
            eprintln!("uvr-hle-d3d12x: uma dirty tracker abort alias expand ask failed: {err}");
        }
    }
}

pub(super) fn expand_dirty_aliases(
    actor: &ActorHandle<DirtyTrackerCmd>,
    page_store: Option<&dyn PhysicalPageStore>,
    expand_id: u64,
    dirty_alias_vas: &[(u64, u64)],
) -> Result<Option<Vec<(u64, u64)>>, D3D12XError> {
    let mut guard = PendingAliasExpandGuard::new(actor, expand_id);
    let expanded = match page_store {
        Some(store) => store
            .expand_aliased_dirty_ranges(dirty_alias_vas)
            .map_err(|err| map_page_store_err(&err))?,
        None => None,
    };
    guard.disarm();
    Ok(expanded)
}
