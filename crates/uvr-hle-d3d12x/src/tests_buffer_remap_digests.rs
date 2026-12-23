// SPDX-License-Identifier: MIT

use uvr_runtime_core::UmaSyncCounter;

use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_live_uma_fixture::RawSpanFixture;

const PAGES: usize = 4;
const REMAPPED: usize = 1;

struct RemapScenario {
    guest: GuardedPages,
    span: RawSpanFixture,
}

impl RemapScenario {
    fn new(track_writes: bool) -> Self {
        let guest = GuardedPages::new(PAGES);
        let byte_size = u64::try_from(PAGES * guest.page_size()).unwrap_or(0);
        let mut scenario = Self {
            span: RawSpanFixture::new(guest.addr(), byte_size, track_writes),
            guest,
        };
        for page in 0..PAGES {
            scenario.write(page, 0x10);
        }
        let first = scenario.submit();
        assert_eq!(first, [(0, vec![0x10; PAGES * scenario.guest.page_size()])]);
        assert_eq!(scenario.submit(), []);
        scenario
    }

    fn write(&self, page: usize, fill: u8) {
        self.guest
            .write_page(page, &vec![fill; self.guest.page_size()]);
    }

    fn submit(&mut self) -> Vec<(u64, Vec<u8>)> {
        self.span.submit(None).flushes
    }

    fn page_bytes(&self) -> u64 {
        u64::try_from(self.guest.page_size()).unwrap_or(0)
    }

    fn remapped_va(&self) -> (u64, u64) {
        let start = self.guest.addr() + self.page_bytes();
        (start, start + self.page_bytes())
    }

    fn remapped_pages(&self) -> (u64, u64) {
        let pages = self.page_bytes() / BUFFER_SYNC_PAGE_SIZE;
        (pages, 2 * pages)
    }

    fn remap_to(&mut self, fill: u8) {
        self.guest.remap_page_fixed(REMAPPED);
        self.write(REMAPPED, fill);
        let va = self.remapped_va();
        self.span.remap(&[va], &[]);
    }

    fn upload_of(&self, fill: u8) -> [(u64, Vec<u8>); 1] {
        [(self.page_bytes(), vec![fill; self.guest.page_size()])]
    }
}

#[test]
fn remap_to_identical_bytes_skips_the_upload_and_still_tracks_later_writes() {
    for track_writes in [true, false] {
        let mut scenario = RemapScenario::new(track_writes);
        scenario.remap_to(0x10);
        assert_eq!(scenario.submit(), []);
        assert_eq!(scenario.submit(), []);
        scenario.write(REMAPPED, 0x44);
        let submit = scenario.span.submit(None);
        assert_eq!(submit.flushes, scenario.upload_of(0x44));
        assert_eq!(
            submit
                .profile
                .counter(UmaSyncCounter::HeapSpanBytesContentChanged),
            scenario.page_bytes()
        );
        assert_eq!(
            submit
                .profile
                .counter(UmaSyncCounter::HeapSpanBytesNoDigest),
            0
        );
    }
}

#[test]
fn remap_to_different_bytes_uploads_them_once() {
    for track_writes in [true, false] {
        let mut scenario = RemapScenario::new(track_writes);
        scenario.remap_to(0x99);
        assert_eq!(scenario.submit(), scenario.upload_of(0x99));
        assert_eq!(scenario.submit(), []);
    }
}

#[test]
fn remap_to_the_original_bytes_after_a_gpu_write_uploads_them() {
    for track_writes in [true, false] {
        let mut scenario = RemapScenario::new(track_writes);
        let written = scenario.remapped_pages();
        scenario.span.write_from_gpu(&[written]);
        assert_eq!(scenario.submit(), [], "GPU bytes must not be overwritten");
        scenario.remap_to(0x10);
        assert_eq!(scenario.submit(), scenario.upload_of(0x10));
        scenario.remap_to(0x10);
        assert_eq!(scenario.submit(), []);
    }
}

#[test]
fn upload_overtaken_by_a_remap_does_not_leave_the_older_digest_behind() {
    for track_writes in [true, false] {
        let mut scenario = RemapScenario::new(track_writes);
        scenario.write(REMAPPED, 0x77);
        let (in_flight, _) = scenario.span.resolve(None);
        scenario.remap_to(0x10);
        let uploaded = scenario.span.commit(in_flight);
        assert_eq!(uploaded, scenario.upload_of(0x77));
        assert_eq!(scenario.submit(), scenario.upload_of(0x10));
    }
}

#[test]
fn unmapping_forgets_the_uploaded_bytes() {
    let mut scenario = RemapScenario::new(true);
    let va = scenario.remapped_va();
    scenario.span.remap(&[], &[va]);
    assert_eq!(scenario.submit(), scenario.upload_of(0x10));
}
