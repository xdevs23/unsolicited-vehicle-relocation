// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::BufferHandle;

use super::super::{RawUmaHeapBufferPool, RawUmaHeapSpan};
use super::{BoundSpanCap, RECENT_FRAME_WINDOW, RawSpanActivity};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::fast_views::FastTableViews;
use crate::queue_page_mappings::{
    PageMappingEvent, RemappedVaSpans, invalidate_remapped_uma_resources_on_tables,
};
use crate::raw_uma_heap_buffers::{RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables};
use crate::state::{DeviceState, ObjectTables};
use crate::tests_uma_dirty_track::make_mock_device;

const GIB: u64 = 1 << 30;
const SLICE: u64 = 64 * 1024;
const BIG_VA: u64 = 0x1_0000_0000;
const SLICES_VA: u64 = 0x8_0000_0000;
const CHUNK_BUDGET: BoundSpanCap = BoundSpanCap::KeepRecentFrames {
    soft_cap_bytes: 763 << 20,
    vram_share_bytes: 6 * GIB,
};

fn buffer(raw: u64) -> BufferHandle {
    let Some(raw) = NonZeroU64::new(raw) else {
        panic!("buffer handle must be non-zero");
    };
    BufferHandle::new(raw)
}

#[derive(Default)]
struct SubmittingPool {
    pool: RawUmaHeapBufferPool,
    next_buffer: u64,
    evicted: Vec<BufferHandle>,
}

impl SubmittingPool {
    fn submit(&mut self, bound: &[(u64, u64)], cap: BoundSpanCap) {
        self.pool.advance_submit_gen();
        for &(base_va, byte_size) in bound {
            if self
                .pool
                .resolve_and_touch_span(base_va, byte_size)
                .is_none()
            {
                self.next_buffer += 1;
                let span = RawUmaHeapSpan {
                    base_va,
                    byte_size,
                    buffer: buffer(self.next_buffer),
                };
                assert!(self.pool.try_insert_with_kind(span, false));
            }
        }
        let evicted = self.pool.evict_lru_bound_only(cap, |_| false);
        self.evicted.extend(evicted);
    }

    fn present(&mut self, frames: u64) {
        for _ in 0..frames {
            self.pool.advance_frame();
        }
    }
}

#[test]
fn a_large_span_outlives_rotating_slices_until_it_leaves_the_frame_window() {
    let mut submits = SubmittingPool::default();
    for submit in 0..100u64 {
        let slice = (SLICES_VA + submit % 8 * SLICE, SLICE);
        if submit % 7 == 0 {
            submits.submit(&[(BIG_VA, GIB), slice], CHUNK_BUDGET);
        } else {
            submits.submit(&[slice], CHUNK_BUDGET);
        }
        if submit == 50 {
            submits.present(1);
        }
    }
    assert_eq!(submits.evicted, []);
    assert_eq!(
        submits.pool.take_activity(),
        RawSpanActivity {
            created: 9,
            ..RawSpanActivity::default()
        }
    );
    assert_eq!(submits.pool.resident_bytes(), GIB + 8 * SLICE);

    submits.present(RECENT_FRAME_WINDOW - 1);
    submits.submit(&[(SLICES_VA, SLICE)], CHUNK_BUDGET);
    assert_eq!(submits.evicted, [], "still inside the window");

    submits.present(1);
    submits.submit(&[(SLICES_VA, SLICE)], CHUNK_BUDGET);
    assert_eq!(submits.evicted.last(), Some(&buffer(1)));
    assert!(submits.pool.resolve(BIG_VA, GIB).is_none());
    assert!(submits.pool.resolve(SLICES_VA, SLICE).is_some());
    assert_eq!(
        submits.pool.take_activity().evicted_lru,
        u64::try_from(submits.evicted.len()).unwrap_or(0)
    );
}

#[test]
fn cold_spans_stay_while_the_pool_fits_its_cap() {
    let mut submits = SubmittingPool::default();
    submits.submit(&[(BIG_VA, 512 << 20)], CHUNK_BUDGET);
    submits.present(10 * RECENT_FRAME_WINDOW);
    submits.submit(&[(SLICES_VA, SLICE)], CHUNK_BUDGET);
    assert_eq!(submits.evicted, []);

    let scarce = BoundSpanCap::KeepRecentFrames {
        soft_cap_bytes: 763 << 20,
        vram_share_bytes: 256 << 20,
    };
    submits.submit(&[(SLICES_VA, SLICE)], scarce);
    assert_eq!(submits.evicted, [buffer(1)]);
}

#[test]
fn elevated_pressure_spares_only_the_current_submit() {
    let mut submits = SubmittingPool::default();
    submits.submit(&[(BIG_VA, SLICE)], CHUNK_BUDGET);
    submits.submit(&[(BIG_VA + GIB, SLICE)], CHUNK_BUDGET);
    submits.submit(&[(BIG_VA, SLICE)], CHUNK_BUDGET);
    submits.submit(&[(SLICES_VA, SLICE)], BoundSpanCap::KeepCurrentSubmit);
    assert_eq!(submits.evicted, [buffer(2), buffer(1)]);
    assert!(submits.pool.resolve(SLICES_VA, SLICE).is_some());
    assert_eq!(submits.pool.resident_bytes(), SLICE);
}

struct UnmapFixture {
    tables: ObjectTables,
}

impl UnmapFixture {
    const DEVICE: u64 = 1;
    const PAGES: u64 = 16;
    const BUFFER: u64 = 77;

    fn new() -> Self {
        let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
        tables.devices.extend([(
            Self::DEVICE,
            DeviceState::new(Some(make_mock_device()), None),
        )]);
        let span = RawUmaHeapSpan {
            base_va: BIG_VA,
            byte_size: Self::PAGES * BUFFER_SYNC_PAGE_SIZE,
            buffer: buffer(Self::BUFFER),
        };
        let commit = RawUmaHeapSpanCommit {
            spans: vec![(span, false)],
            evict_bound_cap: None,
            heap_span_room: None,
        };
        let redundant = commit_raw_uma_heap_spans_on_tables(&mut tables, Self::DEVICE, commit);
        assert_eq!(redundant, []);
        let mut fixture = Self { tables };
        fixture.upload_every_page();
        fixture
    }

    fn upload_every_page(&mut self) {
        if let Some(dev) = self.tables.devices.get_mut(&Self::DEVICE) {
            let sync = dev.buffer_sync.entry(buffer(Self::BUFFER)).or_default();
            Arc::make_mut(&mut sync.page_digests)
                .extend((0..Self::PAGES).map(|page| (page, [7; 32])));
        }
    }

    fn remap(&mut self, mapped: &[(u64, u64)], unmapped: &[(u64, u64)]) -> Vec<BufferHandle> {
        let events: Vec<PageMappingEvent> = unmapped
            .iter()
            .map(|&(s, e)| PageMappingEvent::Unmapped(s, e))
            .chain(mapped.iter().map(|&(s, e)| PageMappingEvent::Mapped(s, e)))
            .collect();
        self.remap_events(&events)
    }

    fn remap_events(&mut self, events: &[PageMappingEvent]) -> Vec<BufferHandle> {
        let va_events = events
            .iter()
            .map(|&event| match event {
                PageMappingEvent::Mapped(s, e) => PageMappingEvent::Mapped(
                    BIG_VA + s * BUFFER_SYNC_PAGE_SIZE,
                    BIG_VA + e * BUFFER_SYNC_PAGE_SIZE,
                ),
                PageMappingEvent::Unmapped(s, e) => PageMappingEvent::Unmapped(
                    BIG_VA + s * BUFFER_SYNC_PAGE_SIZE,
                    BIG_VA + e * BUFFER_SYNC_PAGE_SIZE,
                ),
            })
            .collect();
        let spans = RemappedVaSpans { events: va_events };
        invalidate_remapped_uma_resources_on_tables(&mut self.tables, Self::DEVICE, &spans)
            .map(|(_, buffers)| buffers)
            .unwrap_or_default()
    }

    fn pages_with_digest(&self) -> Option<Vec<u64>> {
        let sync = self
            .tables
            .devices
            .get(&Self::DEVICE)?
            .buffer_sync
            .get(&buffer(Self::BUFFER))?;
        let mut pages: Vec<u64> = sync.page_digests.keys().copied().collect();
        pages.sort_unstable();
        Some(pages)
    }
}

#[test]
fn unmapping_one_page_keeps_the_span_and_the_digests_of_its_other_pages() {
    let mut fixture = UnmapFixture::new();
    assert_eq!(fixture.remap(&[], &[(3, 4)]), []);
    let others: Vec<u64> = (0..UnmapFixture::PAGES).filter(|&page| page != 3).collect();
    assert_eq!(fixture.pages_with_digest(), Some(others));

    assert_eq!(
        fixture.remap(&[], &[(0, 16)]),
        [buffer(UnmapFixture::BUFFER)]
    );
    assert_eq!(fixture.pages_with_digest(), None);
}

#[test]
fn a_span_is_destroyed_once_partial_unmaps_add_up_to_all_of_it() {
    let mut fixture = UnmapFixture::new();
    assert_eq!(fixture.remap(&[], &[(0, 8)]), []);
    assert_eq!(fixture.remap(&[(2, 4)], &[]), []);
    assert_eq!(
        fixture.remap(&[], &[(8, 16)]),
        [],
        "pages 2 and 3 are mapped"
    );
    assert_eq!(fixture.remap(&[(5, 6)], &[(2, 6)]), []);
    assert_eq!(
        fixture.remap(&[], &[(5, 6)]),
        [buffer(UnmapFixture::BUFFER)]
    );
    let Some(dev) = fixture.tables.devices.get_mut(&UnmapFixture::DEVICE) else {
        panic!("device vanished");
    };
    assert_eq!(dev.raw_uma_heap_buffers.take_activity().evicted_unmap, 1);
    assert_eq!(dev.raw_uma_heap_buffers.resident_bytes(), 0);
}

#[test]
fn zero_presents_still_enforces_vram_share_hard_cap() {
    let mut submits = SubmittingPool::default();
    for index in 0..64u64 {
        let va = BIG_VA + index * GIB;
        submits.submit(&[(va, GIB)], CHUNK_BUDGET);
        assert!(submits.pool.bound_only_bytes() <= 6 * GIB);
    }
    assert_eq!(submits.pool.bound_only_bytes(), 6 * GIB);
    assert_eq!(submits.evicted.len(), 58);
    assert!(submits.pool.resolve(BIG_VA, GIB).is_none());
    assert!(submits.pool.resolve(BIG_VA + 63 * GIB, GIB).is_some());
}

#[test]
fn map_then_unmap_in_one_batch_destroys_span_while_unmap_then_map_keeps_it() {
    let mut destroy_fixture = UnmapFixture::new();
    let destroyed = destroy_fixture.remap_events(&[
        PageMappingEvent::Mapped(0, UnmapFixture::PAGES),
        PageMappingEvent::Unmapped(0, UnmapFixture::PAGES),
    ]);
    assert_eq!(destroyed, [buffer(UnmapFixture::BUFFER)]);

    let mut keep_fixture = UnmapFixture::new();
    let kept = keep_fixture.remap_events(&[
        PageMappingEvent::Unmapped(0, UnmapFixture::PAGES),
        PageMappingEvent::Mapped(0, UnmapFixture::PAGES),
    ]);
    assert_eq!(kept, []);
    assert!(keep_fixture.pages_with_digest().is_some());
}

#[test]
fn unmapping_removes_only_spans_without_a_mapped_page_whoever_references_them() {
    let mut pool = RawUmaHeapBufferPool::default();
    let heap_span = RawUmaHeapSpan {
        base_va: BIG_VA,
        byte_size: 4 * BUFFER_SYNC_PAGE_SIZE,
        buffer: buffer(10),
    };
    let extra_bound_span = RawUmaHeapSpan {
        base_va: BIG_VA + 2 * BUFFER_SYNC_PAGE_SIZE,
        byte_size: 4 * BUFFER_SYNC_PAGE_SIZE,
        buffer: buffer(20),
    };
    assert!(pool.try_insert_with_kind(heap_span, true));
    assert!(pool.try_insert_with_kind(extra_bound_span, false));
    assert_eq!(pool.bound_only_bytes(), 4 * BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(pool.resident_bytes(), 8 * BUFFER_SYNC_PAGE_SIZE);

    let evicted = pool.note_remapped(&[PageMappingEvent::Unmapped(
        BIG_VA + BUFFER_SYNC_PAGE_SIZE,
        BIG_VA + 6 * BUFFER_SYNC_PAGE_SIZE,
    )]);
    assert_eq!(evicted, [buffer(20)]);
    assert_eq!(pool.bound_only_bytes(), 0);
    assert_eq!(pool.resident_bytes(), 4 * BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(
        pool.resolve(BIG_VA, 4 * BUFFER_SYNC_PAGE_SIZE),
        Some((buffer(10), 0))
    );
    assert!(
        pool.resolve(
            BIG_VA + 2 * BUFFER_SYNC_PAGE_SIZE,
            4 * BUFFER_SYNC_PAGE_SIZE
        )
        .is_none()
    );

    let first_page = PageMappingEvent::Unmapped(BIG_VA, BIG_VA + BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(pool.note_remapped(&[first_page]), [buffer(10)]);
    assert_eq!((pool.bound_only_bytes(), pool.resident_bytes()), (0, 0));
}

#[test]
fn pinned_gpu_written_span_does_not_evict_recent_unpinned_spans_within_cap() {
    let cap = BoundSpanCap::KeepRecentFrames {
        soft_cap_bytes: 200 * BUFFER_SYNC_PAGE_SIZE,
        vram_share_bytes: 200 * BUFFER_SYNC_PAGE_SIZE,
    };
    let mut pool = RawUmaHeapBufferPool::default();
    let pinned = buffer(1);
    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: BIG_VA,
            byte_size: 256 * BUFFER_SYNC_PAGE_SIZE,
            buffer: pinned,
        },
        false,
    ));
    let mut recent = Vec::new();
    for idx in 0..8u64 {
        let bh = buffer(10 + idx);
        assert!(pool.try_insert_with_kind(
            RawUmaHeapSpan {
                base_va: SLICES_VA + idx * 32 * BUFFER_SYNC_PAGE_SIZE,
                byte_size: 16 * BUFFER_SYNC_PAGE_SIZE,
                buffer: bh,
            },
            false,
        ));
        recent.push(bh);
    }
    pool.advance_submit_gen();
    let evicted = pool.evict_lru_bound_only(cap, |b| b == pinned);
    assert_eq!(evicted, []);
    for (idx, _) in recent.iter().enumerate() {
        let va = SLICES_VA + u64::try_from(idx).unwrap_or(0) * 32 * BUFFER_SYNC_PAGE_SIZE;
        assert!(
            pool.resolve(va, 16 * BUFFER_SYNC_PAGE_SIZE).is_some(),
            "recent unpinned span {idx} must not be evicted by pinned span pressure"
        );
    }
}
