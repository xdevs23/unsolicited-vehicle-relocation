// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod delta_cache;
mod hardening;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, ThreadId};

use ash::vk::{self, Handle};
use uvr_actor::{ActorHandle, ConsistentCell, Intake, spawn};
use uvr_gfx_core::{
    GfxOperation, PipelineLayoutHandle, PipelineLibraryHandle, QueueRole, SubmissionTicket,
    TimelinePoint,
};

use super::actor::{PipelineTableActor, PipelineTableCommand};
use super::bundles::PipelineBundleTable;
use super::cache_ops::{
    CacheDeltaExportPin, CacheExportPin, PipelineCacheDevice, import_pipeline_cache_batch_with,
    import_pipeline_cache_with, merge_pipeline_cache_blobs_with,
};
use super::pin::{BuildPinCacheMode, PipelineBuildPin};
use crate::error::VulkanError;
use crate::pipeline_retire::{ReadyDestroyItem, ReadyPipelineDestroys};
use crate::sync::CompletionProbe;
use crate::sync_tracker::CompletionTracker;

#[derive(Clone, Default)]
struct FakeCacheStore {
    live_caches: BTreeMap<u64, BTreeSet<u8>>,
    destroyed_caches: Vec<u64>,
    destroyed_pipelines: Vec<u64>,
    destroyed_layouts: Vec<u64>,
    active_exclusive: BTreeSet<u64>,
    destroy_threads: Vec<ThreadId>,
    create_ops: Vec<GfxOperation>,
}

#[derive(Clone)]
struct FakeCacheDevice {
    next_cache_id: Arc<AtomicU64>,
    store: ConsistentCell<FakeCacheStore>,
    merge_failure: ConsistentCell<Option<vk::Result>>,
    fail_merge_on_call: ConsistentCell<Option<(usize, vk::Result)>>,
    merge_calls: Arc<AtomicUsize>,
    export_failure: ConsistentCell<Option<vk::Result>>,
}

impl FakeCacheDevice {
    fn new() -> Self {
        Self {
            next_cache_id: Arc::new(AtomicU64::new(100)),
            store: ConsistentCell::new(FakeCacheStore::default()),
            merge_failure: ConsistentCell::new(None),
            fail_merge_on_call: ConsistentCell::new(None),
            merge_calls: Arc::new(AtomicUsize::new(0)),
            export_failure: ConsistentCell::new(None),
        }
    }

    fn set_merge_failure(&self, failure: Option<vk::Result>) {
        assert!(self.merge_failure.store(failure) > 0);
    }

    fn set_fail_merge_on_call(&self, rule: Option<(usize, vk::Result)>) {
        self.merge_calls.store(0, Ordering::Release);
        assert!(self.fail_merge_on_call.store(rule) > 0);
    }

    fn set_export_failure(&self, failure: Option<vk::Result>) {
        assert!(self.export_failure.store(failure) > 0);
    }

    fn simulate_compile_into(&self, cache: vk::PipelineCache, tag: u8) {
        let raw = cache.as_raw();
        assert_ne!(raw, 0);
        self.store.modify(|cur| {
            let mut next = cur.clone();
            assert!(next.live_caches.contains_key(&raw));
            assert!(next.active_exclusive.insert(raw));
            (next, ())
        });
        self.store.modify(|cur| {
            let mut next = cur.clone();
            if let Some(entries) = next.live_caches.get_mut(&raw) {
                entries.extend([tag]);
            }
            assert!(next.active_exclusive.remove(&raw));
            (next, ())
        });
    }

    fn cache_contains(&self, cache: vk::PipelineCache, byte: u8) -> bool {
        self.store
            .read()
            .live_caches
            .get(&cache.as_raw())
            .is_some_and(|entries| entries.contains(&byte))
    }
}

impl PipelineCacheDevice for FakeCacheDevice {
    fn create_pipeline_cache(
        &self,
        initial_data: &[u8],
        operation: GfxOperation,
    ) -> Result<vk::PipelineCache, VulkanError> {
        let id = self.next_cache_id.fetch_add(1, Ordering::AcqRel);
        let initial: BTreeSet<u8> = initial_data.iter().copied().collect();
        self.store.modify(|cur| {
            let mut next = cur.clone();
            assert!(next.live_caches.insert(id, initial).is_none());
            next.create_ops.push(operation);
            (next, ())
        });
        Ok(vk::PipelineCache::from_raw(id))
    }

    fn merge_pipeline_caches(
        &self,
        dst_cache: vk::PipelineCache,
        sources: &[vk::PipelineCache],
    ) -> Result<(), VulkanError> {
        let call_idx = self.merge_calls.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some((target_call, err)) = *self.fail_merge_on_call.read()
            && call_idx == target_call
        {
            return Err(VulkanError::driver(GfxOperation::MergePipelineCaches, err));
        }
        if let Some(err) = *self.merge_failure.read() {
            return Err(VulkanError::driver(GfxOperation::MergePipelineCaches, err));
        }
        let dst = dst_cache.as_raw();
        let src_ids: Vec<u64> = sources.iter().map(|c| c.as_raw()).collect();
        self.store.modify(|cur| {
            let mut next = cur.clone();
            assert!(next.active_exclusive.insert(dst));
            let mut merged = BTreeSet::new();
            for &src in &src_ids {
                assert_ne!(src, dst);
                assert!(!next.active_exclusive.contains(&src));
                let Some(src_entries) = next.live_caches.get(&src) else {
                    panic!("src cache {src} must be live during merge");
                };
                merged.extend(src_entries.iter().copied());
            }
            let Some(dst_entries) = next.live_caches.get_mut(&dst) else {
                panic!("dst cache {dst} must be live during merge");
            };
            dst_entries.extend(merged);
            assert!(next.active_exclusive.remove(&dst));
            (next, ())
        });
        Ok(())
    }

    fn export_pipeline_cache(&self, cache: vk::PipelineCache) -> Result<Vec<u8>, VulkanError> {
        if let Some(err) = *self.export_failure.read() {
            return Err(VulkanError::driver(GfxOperation::ExportPipelineCache, err));
        }
        let raw = cache.as_raw();
        let store = self.store.read();
        let Some(entries) = store.live_caches.get(&raw) else {
            panic!("export cache {raw} must be live");
        };
        assert!(!store.active_exclusive.contains(&raw));
        Ok(entries.iter().copied().collect())
    }

    fn destroy_pipeline_cache(&self, cache: vk::PipelineCache) {
        let raw = cache.as_raw();
        let tid = thread::current().id();
        self.store.modify(|cur| {
            let mut next = cur.clone();
            assert!(next.live_caches.remove(&raw).is_some());
            next.destroyed_caches.push(raw);
            next.destroy_threads.push(tid);
            (next, ())
        });
    }

    fn destroy_ready(&self, ready: ReadyPipelineDestroys) {
        let tid = thread::current().id();
        self.store.modify(|cur| {
            let mut next = cur.clone();
            ready.destroy_with(|item| {
                match item {
                    ReadyDestroyItem::Pipeline(pipe) => {
                        next.destroyed_pipelines.push(pipe.as_raw());
                    }
                    ReadyDestroyItem::Layout(layout, _) => {
                        next.destroyed_layouts.push(layout.as_raw());
                    }
                    ReadyDestroyItem::Cache(cache) => {
                        let raw = cache.as_raw();
                        assert!(next.live_caches.remove(&raw).is_some());
                        next.destroyed_caches.push(raw);
                    }
                }
                next.destroy_threads.push(tid);
            });
            (next, ())
        });
    }
}

fn spawn_test_actor_with(
    cache_control: bool,
) -> (ActorHandle<PipelineTableCommand>, Arc<AtomicUsize>) {
    let bundles = PipelineBundleTable::new();
    let retired_count = Arc::new(AtomicUsize::new(0));
    let actor = PipelineTableActor::new(bundles, Arc::clone(&retired_count), cache_control);
    let Ok(handle) = spawn("uvr-test-pipelines", Intake::unbounded(), actor) else {
        panic!("pipeline table test actor must spawn");
    };
    (handle, retired_count)
}

fn spawn_test_actor() -> (ActorHandle<PipelineTableCommand>, Arc<AtomicUsize>) {
    spawn_test_actor_with(false)
}

fn insert_layout(actor: &ActorHandle<PipelineTableCommand>, raw: u64) -> PipelineLayoutHandle {
    let Ok(Ok(handle)) = actor.ask(|reply| PipelineTableCommand::InsertLayout {
        layout: vk::PipelineLayout::from_raw(raw),
        set_layouts: Vec::new(),
        bindings: Vec::new(),
        push_constant_bytes: 0,
        reply,
    }) else {
        panic!("layout insert must succeed");
    };
    handle
}

fn insert_library(actor: &ActorHandle<PipelineTableCommand>, raw: u64) -> PipelineLibraryHandle {
    let Ok(Ok(handle)) = actor.ask(|reply| PipelineTableCommand::InsertLibrary {
        pipeline: vk::Pipeline::from_raw(raw),
        writes_depth_stencil: false,
        reply,
    }) else {
        panic!("library insert must succeed");
    };
    handle
}

fn export_bytes(actor: &ActorHandle<PipelineTableCommand>, device: &FakeCacheDevice) -> Vec<u8> {
    let Ok(mut lease) = CacheExportPin::acquire(actor, device) else {
        panic!("export pin must acquire");
    };
    let Ok(bytes) = lease.export() else {
        panic!("export must succeed");
    };
    bytes
}

fn destroy_actor_cleanly(actor: &ActorHandle<PipelineTableCommand>, device: &FakeCacheDevice) {
    let Ok(ready) = actor.ask(|reply| PipelineTableCommand::DestroyAll { reply }) else {
        panic!("destroy_all must succeed");
    };
    assert_eq!(actor.stop_and_wait(), Ok(()));
    device.destroy_ready(ready);
}

#[test]
fn concurrent_compiles_export_and_import_never_contend_or_leak() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor();
    let layout = insert_layout(&actor, 10);

    assert!(import_pipeline_cache_with(&actor, &device, &[1, 2, 3]).is_ok());

    thread::scope(|scope| {
        let workers: Vec<_> = (0u8..4)
            .map(|worker_idx| {
                let (actor_ref, device_ref) = (&actor, &device);
                scope.spawn(move || {
                    for step in 0u8..20 {
                        let tag = 10 + worker_idx * 20 + step;
                        let Ok(mut pin) = PipelineBuildPin::acquire(
                            actor_ref,
                            device_ref,
                            BuildPinCacheMode::Legacy,
                            layout,
                            &[],
                        ) else {
                            panic!("build pin must acquire");
                        };
                        for seed in [1u8, 2, 3] {
                            assert!(device_ref.cache_contains(pin.cache(), seed));
                        }
                        device_ref.simulate_compile_into(pin.cache(), tag);
                        pin.mark_dirty();
                    }
                })
            })
            .collect();

        let exporters: Vec<_> = (0..2)
            .map(|_| {
                let (actor_ref, device_ref) = (&actor, &device);
                scope.spawn(move || {
                    for _ in 0..15 {
                        let bytes = export_bytes(actor_ref, device_ref);
                        for seed in [1u8, 2, 3] {
                            assert!(bytes.contains(&seed));
                        }
                    }
                })
            })
            .collect();

        let importer = scope.spawn(|| {
            for tag in 200u8..205 {
                assert!(import_pipeline_cache_with(&actor, &device, &[tag]).is_ok());
            }
        });

        for handle in workers.into_iter().chain(exporters) {
            assert!(handle.join().is_ok());
        }
        assert!(importer.join().is_ok());
    });

    let exported = export_bytes(&actor, &device);
    for expected in [1u8, 2, 3].into_iter().chain(10u8..90).chain(200u8..205) {
        assert!(exported.contains(&expected));
    }

    destroy_actor_cleanly(&actor, &device);
    let final_store = device.store.read();
    assert!(final_store.live_caches.is_empty());
    assert_eq!(final_store.destroyed_layouts, vec![10]);
    assert!(
        final_store
            .create_ops
            .contains(&GfxOperation::ImportPipelineCache)
    );
}

#[test]
fn export_and_import_do_not_block_on_active_compile_pin() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor();
    let layout = insert_layout(&actor, 11);

    let Ok(mut active_pin) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
    else {
        panic!("active build pin must acquire");
    };
    device.simulate_compile_into(active_pin.cache(), 42);
    active_pin.mark_dirty();

    assert!(import_pipeline_cache_with(&actor, &device, &[7, 8]).is_ok());
    assert_eq!(export_bytes(&actor, &device), vec![7, 8]);

    drop(active_pin);
    assert_eq!(export_bytes(&actor, &device), vec![7, 8, 42]);

    let Ok(mut held_export) = CacheExportPin::acquire(&actor, &device) else {
        panic!("overlapping export 1 must acquire");
    };
    let Ok(held_bytes) = held_export.export() else {
        panic!("overlapping export 1 must succeed");
    };
    assert_eq!(held_bytes, vec![7, 8, 42]);

    let Ok(mut second_build) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
    else {
        panic!("second build pin must acquire during export");
    };
    device.simulate_compile_into(second_build.cache(), 43);
    second_build.mark_dirty();
    drop(second_build);

    let overlap_bytes = thread::scope(|scope| {
        let overlap_thread = scope.spawn(|| export_bytes(&actor, &device));
        drop(held_export);
        let Ok(bytes) = overlap_thread.join() else {
            panic!("overlapping export thread must join");
        };
        bytes
    });
    assert_eq!(overlap_bytes, vec![7, 8, 42, 43]);

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn drain_retired_and_release_build_pin_destroy_on_caller_thread() {
    let caller_tid = thread::current().id();
    let device = FakeCacheDevice::new();
    let (actor, retired_count) = spawn_test_actor();
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    let tracker = Arc::new(tracker);
    let probe = CompletionProbe::new(Arc::clone(&tracker), false);

    let layout = insert_layout(&actor, 50);
    let lib = insert_library(&actor, 60);
    let Ok(Ok(pipeline_handle)) = actor.ask(|reply| PipelineTableCommand::RegisterPipeline {
        pipeline: vk::Pipeline::from_raw(70),
        layout_handle: layout,
        writes_depth_stencil: false,
        reply,
    }) else {
        panic!("pipeline register must succeed");
    };

    let ticket = SubmissionTicket {
        role: QueueRole::Graphics,
        point: TimelinePoint::new(NonZeroU64::MIN),
    };
    assert!(
        actor
            .tell(PipelineTableCommand::NoteSubmission {
                touched: vec![pipeline_handle],
                ticket,
            })
            .is_ok()
    );

    let Ok(Ok(immediate)) = actor.ask(|reply| PipelineTableCommand::RetirePipeline {
        probe: probe.clone(),
        handle: pipeline_handle,
        reply,
    }) else {
        panic!("retire pipeline must succeed");
    };
    device.destroy_ready(immediate);
    assert_eq!(device.store.read().destroyed_pipelines, Vec::<u64>::new());
    assert_eq!(retired_count.load(Ordering::Acquire), 1);

    tracker.mark_completed(QueueRole::Graphics, ticket.point);
    let Ok(Ok(drained)) = actor.ask(|reply| PipelineTableCommand::DrainRetired { probe, reply })
    else {
        panic!("drain_retired must succeed");
    };
    assert_eq!(retired_count.load(Ordering::Acquire), 0);
    assert_eq!(device.store.read().destroyed_pipelines, Vec::<u64>::new());
    device.destroy_ready(drained);
    assert_eq!(device.store.read().destroyed_pipelines, vec![70]);

    let Ok(pin) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[lib])
    else {
        panic!("build pin must acquire");
    };
    let probe_done = CompletionProbe::new(Arc::clone(&tracker), false);
    let Ok(Ok(retire_layout_ready)) = actor.ask(|reply| PipelineTableCommand::RetireLayout {
        probe: probe_done,
        handle: layout,
        reply,
    }) else {
        panic!("retire layout must succeed");
    };
    device.destroy_ready(retire_layout_ready);
    assert_eq!(device.store.read().destroyed_layouts, Vec::<u64>::new());
    let Ok(Ok(retire_lib_ready)) =
        actor.ask(|reply| PipelineTableCommand::RetireLibrary { handle: lib, reply })
    else {
        panic!("retire library must succeed");
    };
    device.destroy_ready(retire_lib_ready);
    assert_eq!(device.store.read().destroyed_pipelines, vec![70]);

    drop(pin);

    let after_release = device.store.read();
    assert_eq!(after_release.destroyed_layouts, vec![50]);
    assert_eq!(after_release.destroyed_pipelines, vec![70, 60]);
    assert!(
        after_release
            .destroy_threads
            .iter()
            .all(|&tid| tid == caller_tid)
    );
    drop(after_release);

    destroy_actor_cleanly(&actor, &device);
    let final_store = device.store.read();
    assert!(final_store.live_caches.is_empty());
    assert!(
        final_store
            .destroy_threads
            .iter()
            .all(|&tid| tid == caller_tid)
    );
    tracker.shutdown();
}
