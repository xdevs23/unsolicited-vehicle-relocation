// SPDX-License-Identifier: MIT

#[path = "tests_uma_dirty_track_remap.rs"]
mod remap_tests;

#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use uvr_gfx_core::{BufferHandle, GraphicsDevice};
#[cfg(target_os = "linux")]
use uvr_guest_mem::PageDirtyTracker;

#[cfg(target_os = "linux")]
use super::alias::AliasSync;
#[cfg(target_os = "linux")]
use super::plan::{LiveUmaRunInput, PlanLiveUmaStep, PlannedSubRun, plan_live_uma_start};
#[cfg(target_os = "linux")]
use super::{ArmedPageSpan, DirtyTrackLogState, UmaDirtyTracker, update_armed_spans};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData, SourceFlushSnapshot,
    resolve_source_flushes,
};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
#[cfg(target_os = "linux")]
use crate::tests_live_uma_fixture::with_readability;
#[cfg(target_os = "linux")]
use crate::tests_uma_dirty_track::{buffer_handle, make_mock_device};

#[cfg(target_os = "linux")]
fn u64_from_usize(v: usize) -> u64 {
    u64::try_from(v).unwrap_or_else(|err| panic!("usize {v} out of u64 range: {err}"))
}

#[cfg(target_os = "linux")]
fn build_candidates(
    gpu_dev: &Arc<dyn GraphicsDevice>,
    specs: &[(BufferHandle, u64, u64)],
    armed_map: &HashMap<BufferHandle, Vec<ArmedPageSpan>>,
) -> Vec<BufferFlushCandidate> {
    specs
        .iter()
        .map(|&(buf, base_addr, byte_size)| {
            let end_page = byte_size.div_ceil(BUFFER_SYNC_PAGE_SIZE);
            let armed = armed_map.get(&buf).cloned().unwrap_or_default();
            BufferFlushCandidate {
                source_kind: crate::buffer_page_sync::FlushSourceKind::Resource,
                gpu_device: Arc::clone(gpu_dev),
                gpu_buffer: buf,
                byte_size,
                dirty_generation: 1,
                remap_seq: 0,
                global_va_write_epoch: 0,
                prev_digests: None,
                armed_runs: Some(Arc::new(armed)),
                diverged_pages: Vec::new(),
                runs: vec![BufferPageRun {
                    start_page: 0,
                    end_page,
                    upload: true,
                    data: BufferRunData::LiveUma { base_addr },
                }],
            }
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn build_live_runs(
    specs: &[(BufferHandle, u64, u64)],
    armed_map: &HashMap<BufferHandle, Vec<ArmedPageSpan>>,
) -> Vec<LiveUmaRunInput> {
    specs
        .iter()
        .enumerate()
        .map(|(idx, &(buf, base_addr, byte_size))| LiveUmaRunInput {
            key: (idx, 0),
            buffer: buf,
            dirty_generation: 1,
            byte_size,
            base_addr,
            start_page: 0,
            end_page: byte_size.div_ceil(BUFFER_SYNC_PAGE_SIZE),
            armed_runs: armed_map.get(&buf).cloned().map(Arc::new),
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn apply_armed_commits(
    armed_map: &mut HashMap<BufferHandle, Vec<ArmedPageSpan>>,
    commits: &[super::BufferArmedCommit],
) {
    for commit in commits {
        let spans = armed_map.entry(commit.buffer).or_default();
        update_armed_spans(
            spans,
            commit.start_page,
            commit.end_page,
            commit.synced_epoch,
        );
    }
}

#[cfg(target_os = "linux")]
fn apply_plan_commits(
    armed_map: &mut HashMap<BufferHandle, Vec<ArmedPageSpan>>,
    plan: &HashMap<(usize, usize), Vec<PlannedSubRun>>,
) {
    for sub_runs in plan.values() {
        for sr in sub_runs {
            if let Some(commit) = sr.armed_commit {
                apply_armed_commits(armed_map, &[commit]);
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn assert_dirty_set(
    plan: &HashMap<(usize, usize), Vec<PlannedSubRun>>,
    count: usize,
    dirty_indices: &[usize],
    sync_pages_per_os: u64,
    assert_clean_no_commit: bool,
) {
    for idx in 0..count {
        let Some(sub_runs) = plan.get(&(idx, 0)) else {
            panic!("missing planned sub-run {idx}");
        };
        let dirty: Vec<_> = sub_runs
            .iter()
            .flat_map(|s| s.dirty_pages.iter().copied())
            .collect();
        if dirty_indices.contains(&idx) {
            assert_eq!(dirty, vec![(0, sync_pages_per_os)]);
        } else {
            assert_eq!(dirty, Vec::new());
            if assert_clean_no_commit {
                assert!(sub_runs.iter().all(|s| s.armed_commit.is_none()));
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn run_plan_ready(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    runs: Vec<LiveUmaRunInput>,
) -> HashMap<(usize, usize), Vec<PlannedSubRun>> {
    match plan_live_uma_start(page_tracker, log, runs, None, AliasSync::None) {
        PlanLiveUmaStep::Ready(plan) => plan,
        PlanLiveUmaStep::NeedsAliasExpand { .. } => {
            panic!("unexpected alias expand without page store")
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn wide_window_coalesces_armed_buffers_across_unmapped_gaps() {
    let Some(page_tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let mut pages = GuardedPages::new(9);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    let sync_pages_per_os = page_u64 / BUFFER_SYNC_PAGE_SIZE;
    for &p in &[0usize, 2, 4, 6, 8] {
        pages.write_page(p, &vec![u8::try_from(0x10 + p).unwrap_or(0xFF); page_bytes]);
    }
    for &gap in &[1usize, 3, 5, 7] {
        pages.unmap_page(gap);
    }

    let mut log = DirtyTrackLogState::default();
    let mut armed_map: HashMap<BufferHandle, Vec<ArmedPageSpan>> = HashMap::new();
    let specs: Vec<(BufferHandle, u64, u64)> = [0usize, 2, 4, 6, 8]
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            (
                buffer_handle(30_001 + u64_from_usize(i)),
                pages.addr() + u64_from_usize(p) * page_u64,
                page_u64,
            )
        })
        .collect();

    let plan1 = run_plan_ready(&page_tracker, &mut log, build_live_runs(&specs, &armed_map));
    apply_plan_commits(&mut armed_map, &plan1);
    assert_eq!(log.non_wp_split_vas, Vec::new());

    let plan2 = run_plan_ready(&page_tracker, &mut log, build_live_runs(&specs, &armed_map));
    assert_dirty_set(&plan2, specs.len(), &[], sync_pages_per_os, true);
    assert_eq!(log.non_wp_split_vas, Vec::new());

    pages.write_page(0, &vec![0xA0; page_bytes]);
    pages.write_page(4, &vec![0xA4; page_bytes]);
    pages.write_page(8, &vec![0xA8; page_bytes]);

    let plan3 = run_plan_ready(&page_tracker, &mut log, build_live_runs(&specs, &armed_map));
    assert_dirty_set(&plan3, specs.len(), &[0, 2, 4], sync_pages_per_os, true);
    assert_eq!(log.non_wp_split_vas, Vec::new());
}

#[cfg(target_os = "linux")]
#[test]
fn wide_window_binary_splits_around_unarmed_vma_without_false_fallbacks() {
    let Some(page_tracker) = PageDirtyTracker::new() else {
        panic!("expected UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN on Linux kernel");
    };
    let mut pages = GuardedPages::new(7);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    let sync_pages_per_os = page_u64 / BUFFER_SYNC_PAGE_SIZE;
    for p in 0..7 {
        pages.write_page(p, &vec![u8::try_from(0x20 + p).unwrap_or(0xFF); page_bytes]);
    }
    pages.unmap_page(1);
    pages.unmap_page(5);

    let mut log = DirtyTrackLogState::default();
    let mut armed_map: HashMap<BufferHandle, Vec<ArmedPageSpan>> = HashMap::new();
    let specs: Vec<(BufferHandle, u64, u64)> = [0usize, 2, 4, 6]
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            (
                buffer_handle(30_101 + u64_from_usize(i)),
                pages.addr() + u64_from_usize(p) * page_u64,
                page_u64,
            )
        })
        .collect();

    let plan1 = run_plan_ready(&page_tracker, &mut log, build_live_runs(&specs, &armed_map));
    apply_plan_commits(&mut armed_map, &plan1);

    pages.write_page(0, &vec![0xB0; page_bytes]);
    pages.write_page(6, &vec![0xB6; page_bytes]);
    let plan2 = run_plan_ready(&page_tracker, &mut log, build_live_runs(&specs, &armed_map));
    assert_dirty_set(&plan2, specs.len(), &[0, 3], sync_pages_per_os, true);
    apply_plan_commits(&mut armed_map, &plan2);

    let gap_start = pages.addr() + 3 * page_u64;
    let gap_end = pages.addr() + 4 * page_u64;
    assert_eq!(log.non_wp_split_vas.len(), 1);
    assert!(log.non_wp_split_vas[0] >= gap_start && log.non_wp_split_vas[0] < gap_end);

    pages.write_page(2, &vec![0xC2; page_bytes]);
    pages.write_page(4, &vec![0xC4; page_bytes]);
    let plan3 = run_plan_ready(&page_tracker, &mut log, build_live_runs(&specs, &armed_map));
    assert_dirty_set(&plan3, specs.len(), &[1, 2], sync_pages_per_os, true);

    let extra_va = pages.addr() + 3 * page_u64;
    log.record_armed_ranges(&[(extra_va, extra_va + page_u64)]);
    assert_eq!(log.non_wp_split_vas, Vec::new());
}

#[cfg(target_os = "linux")]
#[test]
fn wide_window_map_fixed_remap_falls_back_only_on_remapped_buffer() {
    let mut pages = GuardedPages::new(8);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    for p in 0..8 {
        pages.write_page(p, &vec![u8::try_from(0x30 + p).unwrap_or(0xFF); page_bytes]);
    }
    pages.unmap_page(2);
    pages.unmap_page(5);

    let gpu_dev = make_mock_device();
    let tracker = Arc::new(UmaDirtyTracker::new());
    let (b0, b1, b2) = (
        buffer_handle(30_201),
        buffer_handle(30_202),
        buffer_handle(30_203),
    );
    let specs = vec![
        (b0, pages.addr(), 2 * page_u64),
        (b1, pages.addr() + 3 * page_u64, 2 * page_u64),
        (b2, pages.addr() + 6 * page_u64, 2 * page_u64),
    ];
    let mut armed_map: HashMap<BufferHandle, Vec<ArmedPageSpan>> = HashMap::new();

    let snap1 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res1 = with_readability(None, |map| resolve_source_flushes(&snap1, map))
        .unwrap_or_else(|err| panic!("initial resolve failed: {err:?}"));
    apply_armed_commits(&mut armed_map, &res1.armed_commits);
    assert_eq!(res1.flushes.len(), 3);

    let mut b0_p0 = vec![0x30u8; page_bytes];
    b0_p0[16] = 0xE0;
    pages.write_page(0, &b0_p0);

    pages.remap_page_fixed(3);
    let mut b1_p0 = vec![0x77u8; page_bytes];
    b1_p0[24] = 0xE1;
    pages.write_page(3, &b1_p0);

    let mut b2_p1 = vec![0x37u8; page_bytes];
    b2_p1[32] = 0xE2;
    pages.write_page(7, &b2_p1);

    let snap2 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res2 = with_readability(None, |map| resolve_source_flushes(&snap2, map))
        .unwrap_or_else(|err| panic!("post-remap resolve failed: {err:?}"));
    apply_armed_commits(&mut armed_map, &res2.armed_commits);

    let by_buf: HashMap<BufferHandle, Vec<(u64, Vec<u8>)>> =
        res2.flushes
            .into_iter()
            .fold(HashMap::new(), |mut acc, (_, buf, off, data, _)| {
                acc.entry(buf).or_default().push((off, data));
                acc
            });

    assert_eq!(by_buf.get(&b0), Some(&vec![(0, b0_p0)]));
    assert_eq!(
        by_buf
            .get(&b1)
            .map(|v| v.iter().map(|(o, d)| (*o, d.len())).collect::<Vec<_>>()),
        Some(vec![(0, 2 * page_bytes)])
    );
    assert_eq!(by_buf.get(&b1).map(|v| v[0].1[24]), Some(0xE1));
    assert_eq!(by_buf.get(&b2), Some(&vec![(page_u64, b2_p1)]));

    let snap3 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res3 = with_readability(None, |map| resolve_source_flushes(&snap3, map))
        .unwrap_or_else(|err| panic!("post-rearm clean resolve failed: {err:?}"));
    assert_eq!(res3.flushes.len(), 0);

    let mut b1_p1 = vec![0x34u8; page_bytes];
    b1_p1[40] = 0xF5;
    pages.write_page(4, &b1_p1);
    let snap4 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(tracker),
    };
    let res4 = with_readability(None, |map| resolve_source_flushes(&snap4, map))
        .unwrap_or_else(|err| panic!("post-rearm dirty resolve failed: {err:?}"));
    assert_eq!(res4.flushes.len(), 1);
    assert_eq!(res4.flushes[0].1, b1);
    assert_eq!(res4.flushes[0].2, page_u64);
    assert_eq!(res4.flushes[0].3, b1_p1);
}
