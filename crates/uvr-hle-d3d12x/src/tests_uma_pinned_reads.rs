// SPDX-License-Identifier: MIT

use uvr_hle_xmem::{XMemAddressSpace, XMemModule};
use uvr_runtime_core::{
    ApiModule, ApiStatus, DxMetricKind, PhysicalPageStore, SubmitDetail, SymbolKey,
};

use super::{RecordedProfile, buffer_handle, disjoint_dirty_ranges, every_other_page};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE, ResolvedSourceFlushes, resolve_source_flushes,
};
use crate::submit_profile::SubmitProfile;
use crate::tests::ptr_u64;
use crate::uma_readability::LiveUmaReadabilityMap;

const TILES: usize = 152;
const TILE_BYTES: u64 = 64 * 1024;
const RESERVE_PHYSICAL: u64 = 0x2000 | 0x0040_0000;
const PAGE_READWRITE: u64 = 0x04;

fn invoke(module: &XMemModule, name: &str, args: &[u64]) -> u64 {
    let outcome = module.invoke(&SymbolKey::Name(name.to_owned()), args);
    assert_eq!(outcome.status, ApiStatus::Ok, "{name}");
    outcome.return_value
}

fn tile_fill(pfn_index: usize) -> u8 {
    u8::try_from(pfn_index % 251 + 1).unwrap_or(1)
}

fn resolve(space: &XMemAddressSpace, va: u64) -> (ResolvedSourceFlushes, RecordedProfile) {
    let profile = SubmitProfile::default();
    let resolved = LiveUmaReadabilityMap::snapshot(Some(space), &profile)
        .and_then(|map| resolve_source_flushes(&disjoint_dirty_ranges(va), &map))
        .unwrap_or_else(|err| panic!("resolve failed: {err:?}"));
    (resolved, RecordedProfile::of(&profile))
}

#[test]
fn over_a_thousand_live_reads_ask_the_address_space_once_per_submit() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let mut count = u64::try_from(TILES).unwrap_or(0);
    let mut pfns = vec![0u64; TILES];
    let count_ptr = ptr_u64(&raw mut count);
    let allocated = invoke(
        &module,
        "XMemAllocatePhysicalPages",
        &[0, count_ptr, ptr_u64(pfns.as_mut_ptr())],
    );
    assert_eq!(allocated, 1);
    for (index, &pfn) in pfns.iter().enumerate() {
        let fill = vec![tile_fill(index); 64 * 1024];
        assert!(space.write_pages(&[pfn], 0, &fill).is_ok());
    }
    let reserve = [0, count * TILE_BYTES, RESERVE_PHYSICAL, 0, PAGE_READWRITE];
    let va = invoke(&module, "XMemVirtualAlloc", &reserve);

    let forward: Vec<usize> = (0..TILES).collect();
    let scattered: Vec<usize> = (0..TILES).map(|tile| (tile * 37) % TILES).collect();
    for layout in [forward, scattered] {
        let mapped: Vec<u64> = layout.iter().map(|&index| pfns[index]).collect();
        assert_eq!(
            invoke(
                &module,
                "XMemMapPhysicalPages",
                &[va, count, ptr_u64(mapped.as_ptr())]
            ),
            va
        );
        assert!(space.take_read_actor_calls() <= 1);
        let (resolved, profile) = resolve(&space, va);
        assert_eq!(space.take_read_actor_calls(), 1);
        assert_eq!(resolved.flushes.len(), every_other_page().count());
        for (_, buffer, offset, bytes, _) in &resolved.flushes {
            assert_eq!(*buffer, buffer_handle(501));
            let tile = usize::try_from(offset / TILE_BYTES).unwrap_or(TILES);
            let expected = vec![tile_fill(layout[tile]); BUFFER_SYNC_PAGE_LEN];
            assert_eq!(*bytes, expected, "offset 0x{offset:x}");
        }
        let detail = |detail| profile.metric(DxMetricKind::SubmitDetail(detail));
        let pages = u64::try_from(resolved.flushes.len()).unwrap_or(0);
        assert_eq!(detail(SubmitDetail::UploadedPages), pages);
        assert_eq!(detail(SubmitDetail::UniqueDirtyPages), pages);
    }
}

#[test]
fn mirrors_of_the_same_pages_count_as_uploaded_twice_but_dirty_once() {
    let base = 0x0000_2BA0_0000_0000u64;
    let store = super::UniformPageStore::new(0x5A, &[(base, base + super::SPAN_BYTES)]);
    let mut snapshot = disjoint_dirty_ranges(base);
    let mut mirror = disjoint_dirty_ranges(base + 2 * BUFFER_SYNC_PAGE_SIZE).candidates;
    for candidate in &mut mirror {
        candidate.gpu_buffer = buffer_handle(502);
        candidate.runs.truncate(10);
    }
    snapshot.candidates.extend(mirror);
    let profile = SubmitProfile::default();
    let resolved = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .and_then(|map| resolve_source_flushes(&snapshot, &map));
    assert!(resolved.is_ok());
    let recorded = RecordedProfile::of(&profile);
    let detail = |detail| recorded.metric(DxMetricKind::SubmitDetail(detail));
    assert_eq!(detail(SubmitDetail::UniqueDirtyPages), 1200);
    assert_eq!(detail(SubmitDetail::UploadedPages), 1210);
}

#[test]
fn hash_unchanged_dirty_pages_still_count_in_unique_dirty_pages() {
    let base = 0x0000_2BB0_0000_0000u64;
    let store = super::UniformPageStore::new(0x5A, &[(base, base + super::SPAN_BYTES)]);
    let digest = *blake3::hash(&[0x5Au8; BUFFER_SYNC_PAGE_LEN]).as_bytes();
    let mut snapshot = disjoint_dirty_ranges(base);
    snapshot.candidates[0].prev_digests = Some(std::sync::Arc::new(
        every_other_page().map(|page| (page, digest)).collect(),
    ));
    let profile = SubmitProfile::default();
    let resolved = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .and_then(|map| resolve_source_flushes(&snapshot, &map))
        .unwrap_or_else(|err| panic!("resolve failed: {err:?}"));
    assert!(resolved.flushes.is_empty());
    let recorded = RecordedProfile::of(&profile);
    let detail = |detail| recorded.metric(DxMetricKind::SubmitDetail(detail));
    assert_eq!(detail(SubmitDetail::UniqueDirtyPages), 1200);
    assert_eq!(detail(SubmitDetail::UploadedPages), 0);
}

#[cfg(target_os = "linux")]
fn commit_resolved_flushes(
    tables: &mut crate::state::ObjectTables,
    resolved: ResolvedSourceFlushes,
) -> Vec<crate::buffer_page_sync::PersistentFlushJob> {
    crate::buffer_page_sync::commit_uma_buffer_sync(
        tables,
        1,
        &crate::buffer_dirty_track::BufferSyncCommits {
            digests: resolved.digest_commits,
            armed: resolved.armed_commits,
            unreadable: resolved.unreadable_commits,
            possibly_gpu_written: Vec::new(),
            used_global_va_table: false,
        },
    );
    resolved.flushes
}

#[cfg(target_os = "linux")]
#[test]
fn remap_between_submit_snapshot_and_dirty_resolve_is_uploaded_on_next_submit() {
    use std::sync::Arc;

    use crate::buffer_dirty_track::UmaDirtyTracker;
    use crate::buffer_page_sync::{
        BufferFlushCandidate, BufferPageRun, BufferRunData, FlushSourceKind, SourceFlushSnapshot,
    };
    use crate::fast_views::FastTableViews;
    use crate::state::{DeviceState, ObjectTables};

    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let mut count = 2u64;
    let mut pfns = [0u64; 2];
    let allocated = invoke(
        &module,
        "XMemAllocatePhysicalPages",
        &[0, ptr_u64(&raw mut count), ptr_u64(pfns.as_mut_ptr())],
    );
    assert_eq!(allocated, 1);
    assert!(
        space
            .write_pages(&pfns[..1], 0, &vec![0x11; 64 * 1024])
            .is_ok()
    );
    assert!(
        space
            .write_pages(&pfns[1..], 0, &vec![0x22; 64 * 1024])
            .is_ok()
    );
    let va = invoke(
        &module,
        "XMemVirtualAlloc",
        &[0, TILE_BYTES, RESERVE_PHYSICAL, 0, PAGE_READWRITE],
    );
    assert_eq!(
        invoke(
            &module,
            "XMemMapPhysicalPages",
            &[va, 1, ptr_u64(&raw const pfns[0])]
        ),
        va
    );

    let tracker = Arc::new(UmaDirtyTracker::new());
    let gpu_dev = super::make_mock_device();
    let buf = buffer_handle(701);
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let mut dev = DeviceState::new(Some(Arc::clone(&gpu_dev)), None);
    dev.buffer_refcounts.extend([(buf, 1)]);
    tables.devices.extend([(1, dev)]);
    let run_submit = |tables: &mut ObjectTables, remap_to_pfn: Option<u64>| {
        let profile = SubmitProfile::default();
        let map = LiveUmaReadabilityMap::snapshot(Some(&space), &profile)
            .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
        if let Some(pfn) = remap_to_pfn {
            assert_eq!(
                invoke(
                    &module,
                    "XMemMapPhysicalPages",
                    &[va, 1, ptr_u64(&raw const pfn)]
                ),
                va
            );
        }
        let sync = tables.devices.get(&1).and_then(|d| d.buffer_sync.get(&buf));
        let snap = SourceFlushSnapshot {
            candidates: vec![BufferFlushCandidate {
                source_kind: FlushSourceKind::ProbedRawSpan,
                gpu_device: Arc::clone(&gpu_dev),
                gpu_buffer: buf,
                byte_size: TILE_BYTES,
                dirty_generation: sync.map_or(0, |s| s.dirty_generation),
                remap_seq: sync.map_or(0, |s| s.remap_seq),
                global_va_write_epoch: 0,
                prev_digests: sync.map(|s| Arc::clone(&s.page_digests)),
                armed_runs: sync.map(|s| Arc::clone(&s.armed_runs)),
                diverged_pages: Vec::new(),
                runs: vec![BufferPageRun {
                    start_page: 0,
                    end_page: TILE_BYTES / BUFFER_SYNC_PAGE_SIZE,
                    upload: true,
                    data: BufferRunData::LiveUma { base_addr: va },
                }],
            }],
            dirty_tracker: Some(Arc::clone(&tracker)),
        };
        let resolved = resolve_source_flushes(&snap, &map)
            .unwrap_or_else(|err| panic!("resolve failed: {err:?}"));
        commit_resolved_flushes(tables, resolved)
    };

    let flushes0 = run_submit(&mut tables, None);
    assert_eq!(flushes0.len(), 1);
    assert_eq!(flushes0[0].3, vec![0x11; 64 * 1024]);

    let flushes1 = run_submit(&mut tables, Some(pfns[1]));
    assert!(flushes1.is_empty() || flushes1[0].3 == vec![0x11; 64 * 1024]);

    let flushes2 = run_submit(&mut tables, None);
    assert_eq!(flushes2.len(), 1);
    assert_eq!(flushes2[0].3, vec![0x22; 64 * 1024]);
}
