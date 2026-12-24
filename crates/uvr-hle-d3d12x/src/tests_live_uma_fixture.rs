// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{BufferHandle, ContentDigest, DrawVariantKey};
use uvr_runtime_core::{
    DxMetricKind, MappedVirtualRanges, PageMappingBatch, PageMappingRange, PhysicalPageStore,
    RuntimeError, UmaSyncCounter,
};

use crate::buffer_dirty_track::{BufferSyncCommits, UmaDirtyTracker};
use crate::buffer_page_sync::{
    ResolvedSourceFlushes, SourceFlushSnapshot, coalesce_page_ranges, commit_uma_buffer_sync,
    record_gpu_written_buffer_pages, resolve_source_flushes,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::fast_views::FastTableViews;
use crate::queue_flush::snapshot_source_flushes;
use crate::queue_page_mappings::{
    PageMappingEvent, RemappedVaSpans, invalidate_remapped_uma_resources_on_tables,
};
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::{
    RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
};
use crate::state::{D3D12XInner, DeviceState, ObjectTables, RecordedCmdOp};
use crate::submit_profile::SubmitProfile;
use crate::tests_pso_metrics::fixtures::RecordingTelemetrySink;
use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap};
use crate::tests_uma_dirty_track::{buffer_handle, make_mock_device};
use crate::uma_readability::LiveUmaReadabilityMap;
use crate::uma_upload_metrics::UmaUploadTally;

pub(crate) fn with_readability<T>(
    page_store: Option<&dyn PhysicalPageStore>,
    work: impl FnOnce(&LiveUmaReadabilityMap<'_>) -> T,
) -> T {
    let profile = SubmitProfile::default();
    match LiveUmaReadabilityMap::snapshot(page_store, &profile) {
        Ok(readability) => work(&readability),
        Err(err) => panic!("readability snapshot failed: {err:?}"),
    }
}

pub(crate) fn remapped_by(batches: &[PageMappingBatch<'_>]) -> Vec<(u64, u64)> {
    let mut remapped = Vec::new();
    for batch in batches {
        let mut cursor = batch.destination_va;
        for range in batch.ranges {
            let (page_count, changes) = match *range {
                PageMappingRange::CopyFromPool { page_count, .. }
                | PageMappingRange::RepeatPoolPage { page_count, .. }
                | PageMappingRange::Unmap { page_count } => (page_count, true),
                PageMappingRange::LeaveUnchanged { page_count } => (page_count, false),
            };
            let end = cursor + u64::from(page_count) * 65_536;
            if changes {
                remapped.push((cursor, end));
            }
            cursor = end;
        }
    }
    coalesce_page_ranges(&mut remapped);
    remapped
}

pub(crate) struct RecordedProfile(Arc<RecordingTelemetrySink>);

impl RecordedProfile {
    pub(crate) fn of(profile: &SubmitProfile) -> Self {
        let sink = Arc::new(RecordingTelemetrySink::new(true));
        let inner = D3D12XInner::new();
        inner.attach_runtime_telemetry(Arc::clone(&sink) as _);
        profile.record(&inner);
        Self(sink)
    }

    pub(crate) fn of_with_flushes(
        profile: &SubmitProfile,
        flushes: &[crate::buffer_page_sync::PersistentFlushJob],
    ) -> Self {
        let sink = Arc::new(RecordingTelemetrySink::new(true));
        let inner = D3D12XInner::new();
        inner.attach_runtime_telemetry(Arc::clone(&sink) as _);
        let mut tally = UmaUploadTally::default();
        for (_, _, _, bytes, attr) in flushes {
            tally.add(*attr, u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        }
        tally.record(&inner);
        profile.record(&inner);
        Self(sink)
    }

    pub(crate) fn metric(&self, kind: DxMetricKind) -> u64 {
        self.0.count_metric(kind)
    }

    pub(crate) fn counter(&self, counter: UmaSyncCounter) -> u64 {
        self.metric(DxMetricKind::UmaSync(counter))
    }
}

pub(crate) struct UniformPageStore {
    fill: u8,
    mapped: ConsistentCell<MappedVirtualRanges>,
    snapshots: AtomicUsize,
}

impl UniformPageStore {
    pub(crate) fn new(fill: u8, mapped: &[(u64, u64)]) -> Self {
        Self::with_reserved(fill, mapped, mapped)
    }

    pub(crate) fn with_reserved(fill: u8, mapped: &[(u64, u64)], reserved: &[(u64, u64)]) -> Self {
        Self {
            fill,
            mapped: ConsistentCell::new(MappedVirtualRanges {
                map_version: 1,
                ranges: Arc::from(mapped),
                reserved_ranges: Arc::from(reserved),
                pinned_store: None,
            }),
            snapshots: AtomicUsize::new(0),
        }
    }

    pub(crate) fn publish(&self, mapped: &[(u64, u64)]) {
        self.mapped.modify(|current| {
            let next = MappedVirtualRanges {
                map_version: current.map_version + 1,
                ranges: Arc::from(mapped),
                reserved_ranges: Arc::clone(&current.reserved_ranges),
                pinned_store: None,
            };
            (next, ())
        });
    }

    pub(crate) fn snapshots(&self) -> usize {
        self.snapshots.load(Ordering::Relaxed)
    }
}

impl PhysicalPageStore for UniformPageStore {
    fn write_pages(&self, _: &[u64], _: usize, _: &[u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_pages(&self, _: &[u64], _: usize, _: &mut [u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
        let end = va + u64::try_from(out.len()).unwrap_or(u64::MAX - va);
        let mapped = self.mapped.read();
        let covered = mapped.ranges.iter().any(|&(s, e)| s <= va && end <= e);
        if covered {
            out.fill(self.fill);
        }
        Ok(covered)
    }

    fn snapshot_mapped_virtual_ranges(&self) -> Result<Option<MappedVirtualRanges>, RuntimeError> {
        assert!(self.snapshots.fetch_add(1, Ordering::Relaxed) < usize::MAX);
        Ok(Some((*self.mapped.read()).clone()))
    }

    fn copy_page_mappings(
        &self,
        _: u64,
        _: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
        Ok(remapped_by(batches))
    }
}

pub(crate) struct SpanSubmit {
    pub(crate) flushes: Vec<(u64, Vec<u8>)>,
    pub(crate) newly_unreadable: usize,
    pub(crate) profile: RecordedProfile,
}

pub(crate) struct RawSpanFixture {
    tables: ObjectTables,
    ops: [RecordedCmdOp; 1],
    tracker: Option<Arc<UmaDirtyTracker>>,
    buffer: BufferHandle,
}

impl RawSpanFixture {
    const DEVICE: u64 = 1;
    const HEAP: u64 = 2;

    pub(crate) fn new(base_va: u64, byte_size: u64, track_writes: bool) -> Self {
        let digest = ContentDigest::from_bytes([0xE7; 32]);
        let variant = DrawVariantKey::default();
        let mut dev = DeviceState::new(Some(make_mock_device()), None);
        dev.resource_heap_variants
            .extend([(digest, vec![variant.clone()])]);
        let tracker = track_writes.then(|| Arc::clone(&dev.uma_dirty_tracker));
        let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
        tables.devices.extend([(Self::DEVICE, dev)]);
        let heap = make_resource_heap(Self::DEVICE, 8);
        tables.descriptor_heaps.extend([(Self::HEAP, heap)]);
        let buffer = buffer_handle(77);
        let span = RawUmaHeapSpan {
            base_va,
            byte_size,
            buffer,
        };
        let commit = RawUmaHeapSpanCommit {
            spans: vec![(span, true)],
            evict_bound_cap: None,
            heap_span_room: None,
        };
        let redundant = commit_raw_uma_heap_spans_on_tables(&mut tables, Self::DEVICE, commit);
        assert_eq!(redundant, Vec::new());
        Self {
            tables,
            ops: [make_dispatch_op(digest, variant, Self::HEAP)],
            tracker,
            buffer,
        }
    }

    pub(crate) fn resolve(
        &self,
        store: Option<&dyn PhysicalPageStore>,
    ) -> (ResolvedSourceFlushes, RecordedProfile) {
        let profile = SubmitProfile::default();
        let resolved = LiveUmaReadabilityMap::snapshot(store, &profile)
            .and_then(|map| {
                let mut cache = DescriptorTableCache::new(&self.tables, Self::DEVICE);
                let snapshot = snapshot_source_flushes(
                    &self.tables,
                    Self::DEVICE,
                    &self.ops,
                    true,
                    &PooledRawUmaBindings::default(),
                    &mut cache,
                    map.map_version(),
                )?;
                let snapshot = SourceFlushSnapshot {
                    dirty_tracker: self.tracker.clone(),
                    ..snapshot
                };
                resolve_source_flushes(&snapshot, &map)
            })
            .unwrap_or_else(|err| panic!("resolve failed: {err:?}"));
        let profile = RecordedProfile::of_with_flushes(&profile, &resolved.flushes);
        (resolved, profile)
    }

    pub(crate) fn commit(&mut self, resolved: ResolvedSourceFlushes) -> Vec<(u64, Vec<u8>)> {
        let commits = BufferSyncCommits {
            digests: resolved.digest_commits,
            armed: resolved.armed_commits,
            unreadable: resolved.unreadable_commits,
            possibly_gpu_written: Vec::new(),
            used_global_va_table: false,
        };
        commit_uma_buffer_sync(&mut self.tables, Self::DEVICE, &commits);
        resolved
            .flushes
            .into_iter()
            .map(|(_, _, offset, bytes, _)| (offset, bytes))
            .collect()
    }

    pub(crate) fn submit(&mut self, store: Option<&dyn PhysicalPageStore>) -> SpanSubmit {
        let (resolved, profile) = self.resolve(store);
        SpanSubmit {
            newly_unreadable: resolved.unreadable_commits.len(),
            flushes: self.commit(resolved),
            profile,
        }
    }

    pub(crate) fn write_from_gpu(&mut self, pages: &[(u64, u64)]) {
        record_gpu_written_buffer_pages(&mut self.tables, Self::DEVICE, self.buffer, pages);
    }

    pub(crate) fn remap(&mut self, mapped: &[(u64, u64)], unmapped: &[(u64, u64)]) {
        let events = unmapped
            .iter()
            .map(|&(s, e)| PageMappingEvent::Unmapped(s, e))
            .chain(mapped.iter().map(|&(s, e)| PageMappingEvent::Mapped(s, e)))
            .collect();
        let spans = RemappedVaSpans { events };
        if let Some(tracker) = &self.tracker {
            tracker.record_and_rearm_remapped_va_ranges(&spans.combined_coalesced());
        }
        let evicted =
            invalidate_remapped_uma_resources_on_tables(&mut self.tables, Self::DEVICE, &spans);
        assert!(evicted.is_none());
    }
}
