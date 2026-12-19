// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Mutex;

use uvr_runtime_core::{ApiStatus, PageMappingBatch, PhysicalPageStore, RuntimeError};

use crate::buffer_page_sync::BUFFER_SYNC_PAGE_LEN;
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::uma_read::{read_live_uma_bounded, read_live_uma_bytes};

struct TrackingPageStore {
    ranges: BTreeMap<u64, Vec<u8>>,
    max_read_len: Mutex<usize>,
}

impl TrackingPageStore {
    fn new() -> Self {
        Self {
            ranges: BTreeMap::new(),
            max_read_len: Mutex::new(0),
        }
    }

    fn insert(&mut self, va: u64, bytes: Vec<u8>) {
        self.ranges.extend([(va, bytes)]);
    }

    fn max_read_len(&self) -> usize {
        match self.max_read_len.lock() {
            Ok(g) => *g,
            Err(err) => panic!("max_read_len lock poisoned: {err}"),
        }
    }

    fn reset_max_read_len(&self) {
        match self.max_read_len.lock() {
            Ok(mut g) => *g = 0,
            Err(err) => panic!("max_read_len lock poisoned: {err}"),
        }
    }
}

impl PhysicalPageStore for TrackingPageStore {
    fn write_pages(
        &self,
        _pfns: &[u64],
        _first_page_offset: usize,
        _data: &[u8],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_pages(
        &self,
        _pfns: &[u64],
        _first_page_offset: usize,
        _out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
        let Ok(mut max_len) = self.max_read_len.lock() else {
            return Err(RuntimeError::Api {
                module: "tracking-page-store",
                status: ApiStatus::Fault,
            });
        };
        *max_len = (*max_len).max(out.len());
        drop(max_len);
        for (&base, bytes) in &self.ranges {
            let Some(offset_u64) = va.checked_sub(base) else {
                continue;
            };
            let Ok(offset) = usize::try_from(offset_u64) else {
                continue;
            };
            let Some(end) = offset.checked_add(out.len()) else {
                continue;
            };
            if end <= bytes.len() {
                out.copy_from_slice(&bytes[offset..end]);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn copy_page_mappings(
        &self,
        _pool_va: u64,
        _pool_page_count: u32,
        _batches: &[PageMappingBatch<'_>],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from((i * 19 + (i >> 9) * 11 + 5) & 0xFF).unwrap_or(0))
        .collect()
}

#[test]
fn read_live_uma_bytes_streams_page_store_and_stops_at_interior_hole_without_huge_alloc() {
    let base_va = 0x0000_2000_0000_0000u64;
    let huge_len = 512 * 1024 * 1024usize;
    let huge_len_u64 = u64::try_from(huge_len).unwrap_or_else(|err| panic!("len overflow: {err}"));
    let page_u64 =
        u64::try_from(BUFFER_SYNC_PAGE_LEN).unwrap_or_else(|err| panic!("page overflow: {err}"));

    let mut store = TrackingPageStore::new();
    let head = pattern(BUFFER_SYNC_PAGE_LEN);
    let tail = pattern(BUFFER_SYNC_PAGE_LEN);
    store.insert(base_va, head);
    store.insert(base_va + huge_len_u64 - page_u64, tail);

    let result = read_live_uma_bytes(base_va, huge_len, Some(&store));
    assert_eq!(result, Ok(None));
    assert!(store.max_read_len() <= BUFFER_SYNC_PAGE_LEN * 2);

    let contiguous_va = 0x0000_2100_0000_0000u64;
    let contiguous = pattern(20_000);
    store.insert(contiguous_va, contiguous.clone());
    store.reset_max_read_len();
    assert_eq!(
        read_live_uma_bytes(contiguous_va, contiguous.len(), Some(&store)),
        Ok(Some(contiguous))
    );
}

#[test]
fn read_live_uma_bounded_streams_page_store_prefix_and_bounds_chunk_size() {
    let huge_len = 512 * 1024 * 1024usize;
    let mut store = TrackingPageStore::new();

    let aligned_va = 0x0000_3000_0000_0000u64;
    let aligned_bytes = pattern(BUFFER_SYNC_PAGE_LEN);
    store.insert(aligned_va, aligned_bytes.clone());
    assert_eq!(
        read_live_uma_bounded(aligned_va, huge_len, Some(&store)),
        Ok(Some(aligned_bytes))
    );
    assert!(store.max_read_len() <= BUFFER_SYNC_PAGE_LEN * 2);

    let mid_va = 0x0000_3100_0000_0000u64;
    let mid_bytes = pattern(BUFFER_SYNC_PAGE_LEN + 904);
    store.insert(mid_va, mid_bytes.clone());
    store.reset_max_read_len();
    assert_eq!(
        read_live_uma_bounded(mid_va, huge_len, Some(&store)),
        Ok(Some(mid_bytes))
    );
    assert!(store.max_read_len() <= BUFFER_SYNC_PAGE_LEN * 2);

    let sub_page_va = 0x0000_3200_0000_0000u64;
    let sub_page_bytes = pattern(123);
    store.insert(sub_page_va, sub_page_bytes.clone());
    store.reset_max_read_len();
    assert_eq!(
        read_live_uma_bounded(sub_page_va, huge_len, Some(&store)),
        Ok(Some(sub_page_bytes))
    );
    assert!(store.max_read_len() <= BUFFER_SYNC_PAGE_LEN);

    let full_va = 0x0000_3300_0000_0000u64;
    let full_bytes = pattern(20_000);
    store.insert(full_va, full_bytes.clone());
    store.reset_max_read_len();
    assert_eq!(
        read_live_uma_bounded(full_va, full_bytes.len(), Some(&store)),
        Ok(Some(full_bytes))
    );

    let unmapped_va = 0x0000_3400_0000_0000u64;
    store.reset_max_read_len();
    assert_eq!(
        read_live_uma_bounded(unmapped_va, huge_len, Some(&store)),
        Ok(None)
    );
    assert_eq!(store.max_read_len(), 1);
}

#[cfg(target_os = "linux")]
#[test]
fn read_live_uma_bounded_host_process_stops_at_prot_none_with_huge_max_len() {
    let pages = GuardedPages::new(3);
    let page_size = pages.page_size();
    let first_bytes = pattern(page_size);
    let second_bytes = pattern(page_size);
    pages.write_page(0, &first_bytes);
    pages.write_page(1, &second_bytes);
    pages.protect_none(2);

    let mut expected = Vec::with_capacity(page_size * 2);
    expected.extend_from_slice(&first_bytes);
    expected.extend_from_slice(&second_bytes);

    let huge_len = 512 * 1024 * 1024usize;
    assert_eq!(
        read_live_uma_bounded(pages.addr(), huge_len, None),
        Ok(Some(expected))
    );
}
