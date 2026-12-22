// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use uvr_gfx_core::BufferHandle;
#[cfg(target_os = "linux")]
use uvr_guest_mem::PageDirtyTracker;

#[cfg(target_os = "linux")]
use super::alias::AliasSync;
use super::log::DirtyTrackLogState;
#[cfg(target_os = "linux")]
use super::plan::{
    LiveUmaRunInput, PlanLiveUmaStep, PlannedSubRun, plan_live_uma_finish, plan_live_uma_start,
};
#[cfg(target_os = "linux")]
use super::scan::{ScanVaRangeStep, scan_va_clusters, scan_va_range_since_start};
#[cfg(target_os = "linux")]
use super::{ArmedPageSpan, update_armed_spans};
#[cfg(target_os = "linux")]
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
#[cfg(target_os = "linux")]
use crate::tests_uma_dirty_track::buffer_handle;

#[cfg(target_os = "linux")]
fn u64_from_usize(v: usize) -> u64 {
    u64::try_from(v).unwrap_or_else(|err| panic!("usize {v} out of u64 range: {err}"))
}

#[cfg(target_os = "linux")]
fn make_live_run(
    idx: usize,
    buffer: BufferHandle,
    base_addr: u64,
    byte_size: u64,
    armed_map: &HashMap<BufferHandle, Vec<ArmedPageSpan>>,
) -> LiveUmaRunInput {
    LiveUmaRunInput {
        key: (idx, 0),
        buffer,
        dirty_generation: 1,
        byte_size,
        base_addr,
        start_page: 0,
        end_page: byte_size.div_ceil(BUFFER_SYNC_PAGE_SIZE),
        armed_runs: armed_map.get(&buffer).cloned().map(Arc::new),
    }
}

#[cfg(target_os = "linux")]
fn commit_plan_arms(
    armed_map: &mut HashMap<BufferHandle, Vec<ArmedPageSpan>>,
    plan: &HashMap<(usize, usize), Vec<PlannedSubRun>>,
) {
    for sub_runs in plan.values() {
        for sub_run in sub_runs {
            if let Some(commit) = sub_run.armed_commit {
                let spans = armed_map.entry(commit.buffer).or_default();
                update_armed_spans(
                    spans,
                    commit.start_page,
                    commit.end_page,
                    commit.synced_epoch,
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn collect_plan_dirty(
    plan: &HashMap<(usize, usize), Vec<PlannedSubRun>>,
    idx: usize,
) -> Vec<(u64, u64)> {
    let Some(sub_runs) = plan.get(&(idx, 0)) else {
        panic!("missing planned sub-run {idx}");
    };
    sub_runs
        .iter()
        .flat_map(|sr| sr.dirty_pages.iter().copied())
        .collect()
}

#[cfg(target_os = "linux")]
fn expect_plan_ready(
    step: PlanLiveUmaStep,
    context: &str,
) -> HashMap<(usize, usize), Vec<PlannedSubRun>> {
    match step {
        PlanLiveUmaStep::Ready(plan) => plan,
        PlanLiveUmaStep::NeedsAliasExpand { .. } => panic!("unexpected alias expand: {context}"),
    }
}

#[cfg(target_os = "linux")]
fn expect_plan_expand_and_finish(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    step: PlanLiveUmaStep,
    expected_dirty_alias_vas: &[(u64, u64)],
    expanded: Vec<(u64, u64)>,
    context: &str,
) -> HashMap<(usize, usize), Vec<PlannedSubRun>> {
    match step {
        PlanLiveUmaStep::NeedsAliasExpand {
            pending,
            expand_id,
            dirty_alias_vas,
        } => {
            assert_eq!(dirty_alias_vas, expected_dirty_alias_vas);
            plan_live_uma_finish(page_tracker, log, pending, expand_id, Some(expanded))
        }
        PlanLiveUmaStep::Ready(_) => panic!("expected alias expand: {context}"),
    }
}

#[test]
fn record_armed_ranges_growth_prunes_only_covered_non_wp_splits() {
    let mut log = DirtyTrackLogState::default();
    let base = 0x0000_3000_0000_0000u64;
    let page = 4096u64;
    log.record_armed_ranges(&[(base, base + page)]);

    let split_before = base + 2 * page;
    let split_at_start = base + 5 * page;
    let split_inside = base + 5 * page + 2048;
    let split_at_end = base + 7 * page;
    let split_after = base + 9 * page;
    for split in [
        split_before,
        split_at_start,
        split_inside,
        split_at_end,
        split_after,
    ] {
        log.record_non_wp_split(split);
    }

    log.record_armed_ranges(&[(base + 5 * page, base + 7 * page)]);
    assert_eq!(
        log.armed_os_ranges,
        vec![(base, base + page), (base + 5 * page, base + 7 * page)]
    );
    assert_eq!(
        log.non_wp_split_vas,
        vec![split_before, split_at_end, split_after]
    );
}

#[cfg(target_os = "linux")]
#[test]
fn plan_live_uma_start_skips_alias_scan_for_non_aliased_runs_and_catches_va2_on_aliased_submit() {
    let Some(page_tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let mut pages = GuardedPages::new(5);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    let sync_pages_per_os = page_u64 / BUFFER_SYNC_PAGE_SIZE;

    pages.write_page(0, &vec![0x11u8; page_bytes]);
    pages.write_page(2, &vec![0x22u8; page_bytes]);
    pages.write_page(4, &vec![0x33u8; page_bytes]);
    pages.unmap_page(1);
    pages.unmap_page(3);

    let va_plain = pages.addr();
    let va1 = pages.addr() + 2 * page_u64;
    let va2 = pages.addr() + 4 * page_u64;
    let buf_plain = buffer_handle(41_001);
    let buf_alias = buffer_handle(41_002);
    let alias_ranges = vec![(va1, va1 + page_u64), (va2, va2 + page_u64)];

    let mut log = DirtyTrackLogState::default();
    let mut armed_map: HashMap<BufferHandle, Vec<ArmedPageSpan>> = HashMap::new();

    let init_step = plan_live_uma_start(
        &page_tracker,
        &mut log,
        vec![
            make_live_run(0, buf_plain, va_plain, page_u64, &armed_map),
            make_live_run(1, buf_alias, va1, page_u64, &armed_map),
        ],
        None,
        AliasSync::Updated {
            generation: 1,
            ranges: alias_ranges.clone(),
        },
    );
    let init_plan = expect_plan_expand_and_finish(
        &page_tracker,
        &mut log,
        init_step,
        &alias_ranges,
        alias_ranges.clone(),
        "initial newly added alias ranges",
    );
    commit_plan_arms(&mut armed_map, &init_plan);

    let warmup_plan = expect_plan_ready(
        plan_live_uma_start(
            &page_tracker,
            &mut log,
            vec![make_live_run(0, buf_alias, va1, page_u64, &armed_map)],
            None,
            AliasSync::Unchanged { generation: 1 },
        ),
        "clean aliased warmup submit",
    );
    assert_eq!(collect_plan_dirty(&warmup_plan, 0), Vec::new());

    pages.write_page(4, &vec![0xEEu8; page_bytes]);

    let non_aliased_plan = expect_plan_ready(
        plan_live_uma_start(
            &page_tracker,
            &mut log,
            vec![make_live_run(0, buf_plain, va_plain, page_u64, &armed_map)],
            None,
            AliasSync::Unchanged { generation: 1 },
        ),
        "non-aliased submit must skip scanning armed_alias_ranges",
    );
    assert_eq!(collect_plan_dirty(&non_aliased_plan, 0), Vec::new());

    let aliased_step = plan_live_uma_start(
        &page_tracker,
        &mut log,
        vec![make_live_run(0, buf_alias, va1, page_u64, &armed_map)],
        None,
        AliasSync::Unchanged { generation: 1 },
    );
    let aliased_plan = expect_plan_expand_and_finish(
        &page_tracker,
        &mut log,
        aliased_step,
        &[(va2, va2 + page_u64)],
        alias_ranges,
        "aliased submit must detect preserved dirty write on va2",
    );
    assert_eq!(
        collect_plan_dirty(&aliased_plan, 0),
        vec![(0, sync_pages_per_os)]
    );
    commit_plan_arms(&mut armed_map, &aliased_plan);

    let after_clean_plan = expect_plan_ready(
        plan_live_uma_start(
            &page_tracker,
            &mut log,
            vec![make_live_run(0, buf_alias, va1, page_u64, &armed_map)],
            None,
            AliasSync::Unchanged { generation: 1 },
        ),
        "aliased submit after va2 dirty bit was rearmed",
    );
    assert_eq!(collect_plan_dirty(&after_clean_plan, 0), Vec::new());
}

#[cfg(target_os = "linux")]
struct ParallelClusterFixture {
    pages: GuardedPages,
    scan_vas: Vec<(u64, u64)>,
    cached_splits: Vec<u64>,
}

#[cfg(target_os = "linux")]
fn build_parallel_cluster_fixture(
    page_tracker: &PageDirtyTracker,
    cluster_count: usize,
    pages_per_cluster: usize,
    split_clusters: &[usize],
    fallback_clusters: &[usize],
) -> ParallelClusterFixture {
    let mut pages = GuardedPages::new(cluster_count * pages_per_cluster);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    for p in 0..(cluster_count * pages_per_cluster) {
        pages.write_page(p, &vec![u8::try_from(p & 0xFF).unwrap_or(0xFF); page_bytes]);
    }
    let mut scan_vas = Vec::with_capacity(cluster_count * 2);
    let mut cached_splits = Vec::with_capacity(cluster_count);
    for cluster in 0..cluster_count {
        let base_idx = cluster * pages_per_cluster;
        if !split_clusters.contains(&cluster) {
            pages.unmap_page(base_idx + 1);
        }
        pages.unmap_page(base_idx + 3);
        let va_a = pages.addr() + u64_from_usize(base_idx) * page_u64;
        let va_b = pages.addr() + u64_from_usize(base_idx + 2) * page_u64;
        assert!(page_tracker.track_and_arm_range(va_a, page_u64));
        assert!(page_tracker.track_and_arm_range(va_b, page_u64));
        scan_vas.push((va_a, va_a + page_u64));
        scan_vas.push((va_b, va_b + page_u64));
        let sep_va = pages.addr() + u64_from_usize(base_idx + 3) * page_u64;
        cached_splits.push(sep_va + page_u64 / 2);
    }
    for &cluster in fallback_clusters {
        let idx_b = cluster * pages_per_cluster + 2;
        pages.remap_page_fixed(idx_b);
        pages.write_page(idx_b, &vec![0x7Au8; page_bytes]);
    }
    ParallelClusterFixture {
        pages,
        scan_vas,
        cached_splits,
    }
}

#[cfg(target_os = "linux")]
#[test]
fn parallel_scan_va_clusters_reports_exact_dirty_fallbacks_and_splits() {
    let Some(page_tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let cluster_count = 20usize;
    let pages_per_cluster = 4usize;
    let split_clusters = [3usize, 17];
    let fallback_clusters = [5usize, 18];
    let mut fixture = build_parallel_cluster_fixture(
        &page_tracker,
        cluster_count,
        pages_per_cluster,
        &split_clusters,
        &fallback_clusters,
    );
    let page_bytes = fixture.pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);

    let dirty_targets = [
        (0usize, 0usize),
        (3, 2),
        (5, 0),
        (7, 0),
        (7, 2),
        (12, 2),
        (17, 0),
        (19, 0),
        (19, 2),
    ];
    let mut expected_dirty = Vec::with_capacity(dirty_targets.len());
    for &(cluster, offset) in &dirty_targets {
        let page_idx = cluster * pages_per_cluster + offset;
        fixture
            .pages
            .write_page(page_idx, &vec![0xD5u8; page_bytes]);
        let va = fixture.pages.addr() + u64_from_usize(page_idx) * page_u64;
        expected_dirty.push((va, va + page_u64));
    }
    let expected_fallbacks: Vec<(u64, u64)> = fallback_clusters
        .iter()
        .map(|&cluster| {
            let va =
                fixture.pages.addr() + u64_from_usize(cluster * pages_per_cluster + 2) * page_u64;
            (va, va + page_u64)
        })
        .collect();
    let expected_splits: Vec<u64> = split_clusters
        .iter()
        .map(|&cluster| {
            let gap_start =
                fixture.pages.addr() + u64_from_usize(cluster * pages_per_cluster + 1) * page_u64;
            gap_start + page_u64 / 2
        })
        .collect();

    let mut scanned_dirty = Vec::new();
    let mut fallback_vas = Vec::new();
    let discovered_splits = scan_va_clusters(
        &page_tracker,
        &fixture.scan_vas,
        &fixture.cached_splits,
        &mut scanned_dirty,
        &mut fallback_vas,
    );
    assert_eq!(scanned_dirty, expected_dirty);
    assert_eq!(fallback_vas, expected_fallbacks);
    assert_eq!(discovered_splits, expected_splits);

    let clean_scan_vas: Vec<(u64, u64)> = fixture
        .scan_vas
        .into_iter()
        .filter(|range| !expected_fallbacks.contains(range))
        .collect();
    fixture.cached_splits.extend(discovered_splits);
    fixture.cached_splits.sort_unstable();
    let mut clean_dirty = Vec::new();
    let mut clean_fallbacks = Vec::new();
    let clean_splits = scan_va_clusters(
        &page_tracker,
        &clean_scan_vas,
        &fixture.cached_splits,
        &mut clean_dirty,
        &mut clean_fallbacks,
    );
    assert_eq!(clean_dirty, Vec::new());
    assert_eq!(clean_fallbacks, Vec::new());
    assert_eq!(clean_splits, Vec::new());
}

#[cfg(target_os = "linux")]
#[test]
fn scan_va_range_since_start_invalid_range_does_not_advance_alias_gen() {
    let Some(page_tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let pages = GuardedPages::new(2);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    pages.write_page(0, &vec![0x41u8; page_bytes]);
    pages.write_page(1, &vec![0x42u8; page_bytes]);
    let alias_va = pages.addr();
    let alias_ranges = vec![(alias_va, alias_va + page_u64)];

    let mut log = DirtyTrackLogState::default();
    for (start_va, byte_len) in [
        (alias_va, 0),
        (0, page_u64),
        (u64::MAX - page_u64 + 1, page_u64),
    ] {
        let step = scan_va_range_since_start(
            &page_tracker,
            &mut log,
            start_va,
            byte_len,
            0,
            None,
            AliasSync::Updated {
                generation: 7,
                ranges: alias_ranges.clone(),
            },
        );
        assert!(matches!(step, ScanVaRangeStep::Ready(None)));
        assert_eq!(log.alias.alias_gen, 0);
        assert_eq!(log.alias.armed_alias_ranges, Vec::new());
    }

    let step_valid = scan_va_range_since_start(
        &page_tracker,
        &mut log,
        pages.addr() + page_u64,
        page_u64,
        0,
        None,
        AliasSync::Updated {
            generation: 7,
            ranges: alias_ranges.clone(),
        },
    );
    assert!(matches!(
        step_valid,
        ScanVaRangeStep::NeedsAliasExpand {
            ref dirty_alias_vas,
            ..
        } if dirty_alias_vas == &alias_ranges
    ));
    assert_eq!(log.alias.alias_gen, 7);
    assert_eq!(log.alias.armed_alias_ranges, alias_ranges);
}
