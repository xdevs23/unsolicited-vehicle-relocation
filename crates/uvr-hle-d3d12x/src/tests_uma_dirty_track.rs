// SPDX-License-Identifier: MIT

#[path = "tests_uma_dirty_track_fixes.rs"]
mod fixes;
#[path = "tests_uma_dirty_track_heap.rs"]
mod heap;
#[path = "tests_uma_dirty_track_live.rs"]
mod live;

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    BufferHandle, ContentDigest, DeviceOpenRequest, DrawVariantKey, GraphicsBackend, GraphicsDevice,
};
use uvr_runtime_core::{
    MappedVirtualRanges, PageMappingBatch, PhysicalPageStore, RuntimeError, WrittenVirtualRanges,
};

use crate::buffer_dirty_track::UmaDirtyTracker;
use crate::buffer_dirty_track::{
    ArmedPageSpan, BufferSyncCommits, RunCoverage, split_run_by_armed, update_armed_spans,
};
use crate::buffer_page_sync::{
    bump_buffer_dirty_generation, commit_uma_buffer_sync, resolve_source_flushes,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::fast_views::FastTableViews;
use crate::queue_flush::snapshot_source_flushes;
use crate::raw_uma_heap_buffers::{
    RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
};
use crate::state::{DeviceState, ObjectTables, RecordedCmdOp};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_live_uma_fixture::{remapped_by, with_readability};
use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap};

pub(crate) fn buffer_handle(raw: u64) -> BufferHandle {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("non-zero buffer handle required");
    };
    BufferHandle::new(nz)
}

pub(crate) fn make_mock_device() -> Arc<dyn GraphicsDevice> {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let request = DeviceOpenRequest {
        preferred_device_uuid: None,
        enable_presentation: false,
        run_pipeline_cache_probe: false,
    };
    backend
        .open_device(&request)
        .unwrap_or_else(|err| panic!("mock open_device failed: {err:?}"))
}

#[derive(Clone)]
struct CountingExternalStoreState {
    bytes: Vec<u8>,
    cursor: u64,
    writes: Vec<(u64, u64, u64)>,
    aliased: Vec<(u64, u64)>,
    mapped_ranges: Option<MappedVirtualRanges>,
    read_calls: usize,
    bytes_read: usize,
    snapshot_calls: usize,
}

pub(crate) struct CountingLivePageStore {
    base_va: u64,
    state: ConsistentCell<CountingExternalStoreState>,
}

impl CountingLivePageStore {
    pub(crate) fn new(base_va: u64, initial: Vec<u8>) -> Self {
        Self {
            base_va,
            state: ConsistentCell::new(CountingExternalStoreState {
                bytes: initial,
                cursor: 0,
                writes: Vec::new(),
                aliased: Vec::new(),
                mapped_ranges: None,
                read_calls: 0,
                bytes_read: 0,
                snapshot_calls: 0,
            }),
        }
    }

    pub(crate) fn set_mapped_ranges(&self, ranges: Vec<(u64, u64)>) {
        self.state.modify(|cur| {
            let mut next = cur.clone();
            let arc: Arc<[(u64, u64)]> = ranges.into();
            next.mapped_ranges = Some(MappedVirtualRanges {
                map_version: cur.mapped_ranges.as_ref().map_or(1, |m| m.map_version + 1),
                reserved_ranges: Arc::clone(&arc),
                ranges: arc,
                pinned_store: None,
            });
            (next, ())
        });
    }

    pub(super) fn set_aliased_ranges(&self, ranges: Vec<(u64, u64)>) {
        self.state.modify(|cur| {
            let mut next = cur.clone();
            next.aliased = ranges;
            (next, ())
        });
    }

    pub(crate) fn reset_counts(&self) {
        self.state.modify(|cur| {
            let mut next = cur.clone();
            next.read_calls = 0;
            next.bytes_read = 0;
            next.snapshot_calls = 0;
            (next, ())
        });
    }

    pub(crate) fn counts(&self) -> (usize, usize) {
        let guard = self.state.read();
        (guard.read_calls, guard.bytes_read)
    }

    pub(crate) fn snapshot_calls(&self) -> usize {
        self.state.read().snapshot_calls
    }

    pub(crate) fn sync_cpu_write(&self, offset: usize, data: &[u8]) {
        self.state.modify(|cur| {
            let mut next = cur.clone();
            next.bytes[offset..offset + data.len()].copy_from_slice(data);
            (next, ())
        });
    }

    pub(super) fn external_pwrite(&self, offset: usize, data: &[u8]) {
        let va_start = self.base_va + u64::try_from(offset).unwrap_or(0);
        let va_end = va_start + u64::try_from(data.len()).unwrap_or(0);
        self.state.modify(|cur| {
            let mut next = cur.clone();
            next.bytes[offset..offset + data.len()].copy_from_slice(data);
            next.cursor += 1;
            let c = next.cursor;
            next.writes.push((c, va_start, va_end));
            (next, ())
        });
    }
}

impl PhysicalPageStore for CountingLivePageStore {
    fn write_pages(&self, _pfns: &[u64], _off: usize, _data: &[u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_pages(&self, _pfns: &[u64], _off: usize, _out: &mut [u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
        let out_len = out.len();
        self.state.modify(|cur| {
            let mut next = cur.clone();
            next.read_calls += 1;
            next.bytes_read += out_len;
            (next, ())
        });
        let guard = self.state.read();
        let Some(rel) = va.checked_sub(self.base_va) else {
            return Ok(false);
        };
        let Ok(rel_usize) = usize::try_from(rel) else {
            return Ok(false);
        };
        let Some(end) = rel_usize.checked_add(out_len) else {
            return Ok(false);
        };
        if end > guard.bytes.len() {
            return Ok(false);
        }
        out.copy_from_slice(&guard.bytes[rel_usize..end]);
        Ok(true)
    }

    fn written_virtual_ranges_since(
        &self,
        cursor: u64,
    ) -> Result<WrittenVirtualRanges, RuntimeError> {
        let guard = self.state.read();
        let ranges = guard
            .writes
            .iter()
            .filter_map(|&(c, s, e)| (c > cursor).then_some((s, e)))
            .collect();
        Ok((guard.cursor, Some(ranges)))
    }

    fn aliased_virtual_ranges(&self) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        Ok(Some(self.state.read().aliased.clone()))
    }

    fn snapshot_mapped_virtual_ranges(&self) -> Result<Option<MappedVirtualRanges>, RuntimeError> {
        let ranges = self.state.modify(|cur| {
            let mut next = cur.clone();
            next.snapshot_calls += 1;
            let ranges = next.mapped_ranges.clone();
            (next, ranges)
        });
        Ok(ranges)
    }

    fn copy_page_mappings(
        &self,
        _pool_va: u64,
        _pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
        Ok(remapped_by(batches))
    }
}

pub(crate) fn resolve_and_commit(
    tables: &mut ObjectTables,
    dev_handle: u64,
    ops: &[RecordedCmdOp],
    store: Option<&dyn PhysicalPageStore>,
) -> Vec<(BufferHandle, u64, Vec<u8>)> {
    let mut cache = DescriptorTableCache::new(tables, dev_handle);
    let pooled = crate::raw_uma_bindings::PooledRawUmaBindings::default();
    let resolved = with_readability(store, |map| {
        let version = map.map_version();
        let snap =
            snapshot_source_flushes(tables, dev_handle, ops, true, &pooled, &mut cache, version)?;
        resolve_source_flushes(&snap, map)
    })
    .unwrap_or_else(|err| panic!("resolve_source_flushes failed: {err:?}"));
    let flushes = resolved
        .flushes
        .into_iter()
        .map(|(_, buf, off, data, _)| (buf, off, data))
        .collect();
    commit_uma_buffer_sync(
        tables,
        dev_handle,
        &BufferSyncCommits {
            digests: resolved.digest_commits,
            armed: resolved.armed_commits,
            unreadable: resolved.unreadable_commits,
            possibly_gpu_written: Vec::new(),
            used_global_va_table: false,
        },
    );
    flushes
}

#[test]
fn armed_span_splitting_and_merging_preserve_per_range_epochs() {
    let mut spans = Vec::new();
    update_armed_spans(&mut spans, 0, 10, 1);
    update_armed_spans(&mut spans, 3, 6, 2);
    assert_eq!(
        spans,
        vec![
            ArmedPageSpan {
                start_page: 0,
                end_page: 3,
                synced_epoch: 1
            },
            ArmedPageSpan {
                start_page: 3,
                end_page: 6,
                synced_epoch: 2
            },
            ArmedPageSpan {
                start_page: 6,
                end_page: 10,
                synced_epoch: 1
            },
        ]
    );
    assert_eq!(
        split_run_by_armed(2, 12, &spans),
        vec![
            RunCoverage::Armed {
                start_page: 2,
                end_page: 3,
                synced_epoch: 1
            },
            RunCoverage::Armed {
                start_page: 3,
                end_page: 6,
                synced_epoch: 2
            },
            RunCoverage::Armed {
                start_page: 6,
                end_page: 10,
                synced_epoch: 1
            },
            RunCoverage::Unarmed {
                start_page: 10,
                end_page: 12
            },
        ]
    );
    update_armed_spans(&mut spans, 0, 10, 5);
    assert_eq!(
        spans,
        vec![ArmedPageSpan {
            start_page: 0,
            end_page: 10,
            synced_epoch: 5
        }]
    );
}

#[cfg(target_os = "linux")]
#[test]
fn raw_uma_span_skips_clean_reads_and_catches_cpu_and_xmem_writes_and_map_fixed() {
    let gpu_dev = make_mock_device();
    let page_count = 32usize;
    let pages = GuardedPages::new(page_count);
    let page_bytes = pages.page_size();
    let total_bytes = page_count * page_bytes;
    for p in 0..page_count {
        pages.write_page(p, &vec![0x33u8; page_bytes]);
    }
    let store = CountingLivePageStore::new(pages.addr(), vec![0x33u8; total_bytes]);

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let span_buf = buffer_handle(88);
    let digest = ContentDigest::from_bytes([0xCC; 32]);
    let variant = DrawVariantKey::default();
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_handle, dev)]);
    tables
        .descriptor_heaps
        .extend([(heap_handle, make_resource_heap(dev_handle, 8))]);
    let redundant = commit_raw_uma_heap_spans_on_tables(
        &mut tables,
        dev_handle,
        RawUmaHeapSpanCommit {
            spans: vec![(
                RawUmaHeapSpan {
                    base_va: pages.addr(),
                    byte_size: u64::try_from(total_bytes).unwrap_or(0),
                    buffer: span_buf,
                },
                true,
            )],
            evict_bound_cap: None,
            heap_span_room: None,
        },
    );
    assert_eq!(redundant, Vec::new());

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    let f1 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
    assert_eq!(f1.len(), 1);
    assert_eq!(f1[0].2.len(), total_bytes);

    store.reset_counts();
    let f2 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
    assert_eq!(f2.len(), 0);
    assert_eq!(store.counts(), (0, 0));

    let edited_page = 19usize;
    let mut p19 = vec![0x33u8; page_bytes];
    p19[128] = 0xFA;
    pages.write_page(edited_page, &p19);
    store.sync_cpu_write(edited_page * page_bytes, &p19);
    store.reset_counts();
    let f3 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
    assert_eq!(f3.len(), 1);
    assert_eq!(
        f3[0].1,
        u64::try_from(edited_page * page_bytes).unwrap_or(0)
    );
    assert_eq!(f3[0].2, p19);
    assert!(store.counts().1 <= page_bytes + 2);

    let ext_page = 7usize;
    let mut p7 = vec![0x33u8; page_bytes];
    p7[64] = 0xDE;
    store.external_pwrite(ext_page * page_bytes, &p7);
    store.reset_counts();
    let f4 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
    assert_eq!(f4.len(), 1);
    assert_eq!(f4[0].1, u64::try_from(ext_page * page_bytes).unwrap_or(0));
    assert_eq!(f4[0].2, p7);
    assert!(store.counts().1 <= page_bytes + 2);

    let remap_page = 4usize;
    pages.remap_page_fixed(remap_page);
    let f5 = resolve_and_commit(&mut tables, dev_handle, &ops, None);
    assert!(f5.iter().any(|(_, off, data)| {
        *off == u64::try_from(remap_page * page_bytes).unwrap_or(0) && data.iter().all(|&b| b == 0)
    }));

    bump_buffer_dirty_generation(&mut tables, dev_handle, span_buf);
    let cleared = tables
        .devices
        .get(&dev_handle)
        .and_then(|d| d.buffer_sync.get(&span_buf))
        .is_some_and(|s| s.armed_runs.is_empty());
    assert!(cleared);
}

#[cfg(target_os = "linux")]
#[test]
fn two_uma_dirty_trackers_share_process_vma_without_ebusy() {
    let pages = GuardedPages::new(4);
    let page_bytes = pages.page_size();
    let page_u64 = u64::try_from(page_bytes).unwrap_or(0);
    let total_bytes = page_u64 * 4;
    for p in 0..4 {
        pages.write_page(p, &vec![0x55u8; page_bytes]);
    }

    let tracker_a = UmaDirtyTracker::new();
    let tracker_b = UmaDirtyTracker::new();
    assert!(tracker_a.is_available());
    assert!(tracker_b.is_available());

    let epoch_a = tracker_a.arm_va_range(pages.addr(), total_bytes);
    let epoch_b = tracker_b.arm_va_range(pages.addr(), total_bytes);
    assert!(epoch_a.is_some());
    assert!(epoch_b.is_some());

    let mut dirty = vec![0x55u8; page_bytes];
    dirty[8] = 0x77;
    pages.write_page(2, &dirty);

    let scan_a = tracker_a
        .scan_va_range_since(pages.addr(), total_bytes, epoch_a.unwrap_or(0), None)
        .unwrap_or_else(|err| panic!("tracker_a scan failed: {err:?}"));
    let Some((_, dirty_a)) = scan_a else {
        panic!("expected tracker_a scan to succeed");
    };
    assert_eq!(
        dirty_a,
        vec![(pages.addr() + 2 * page_u64, pages.addr() + 3 * page_u64)]
    );
    assert!(tracker_b.arm_va_range(pages.addr(), total_bytes).is_some());
}

struct DefaultStore;

impl PhysicalPageStore for DefaultStore {
    fn write_pages(&self, _pfns: &[u64], _off: usize, _data: &[u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_pages(&self, _pfns: &[u64], _off: usize, _out: &mut [u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_virtual_range(&self, _va: u64, _out: &mut [u8]) -> Result<bool, RuntimeError> {
        Ok(false)
    }

    fn copy_page_mappings(
        &self,
        _pool_va: u64,
        _pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
        Ok(remapped_by(batches))
    }
}

#[test]
fn default_physical_page_store_methods_force_conservative_fallback() {
    let store = DefaultStore;
    assert!(matches!(
        store.written_virtual_ranges_since(7),
        Ok((7, None))
    ));
    assert!(matches!(store.aliased_virtual_ranges(), Ok(None)));
    assert!(matches!(
        store.aliased_virtual_ranges_versioned(0),
        Ok(None)
    ));
    assert!(matches!(
        store.expand_aliased_dirty_ranges(&[(0x1000, 0x2000)]),
        Ok(None)
    ));
}
