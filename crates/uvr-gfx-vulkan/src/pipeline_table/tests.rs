// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, ThreadId};

use ash::vk::{self, Handle};
use uvr_actor::{ActorHandle, ConsistentCell, Intake, reply_channel, spawn};
use uvr_gfx_core::{
    GfxActorRole, GfxError, GfxOperation, PipelineLayoutHandle, PipelineLibraryHandle, QueueRole,
    SubmissionTicket, TimelinePoint,
};

use super::actor::{PipelineTableActor, PipelineTableCommand};
use super::bundles::PipelineBundleTable;
use super::pin::{
    CacheExportPin, PipelineBuildPin, PipelineCacheDevice, import_pipeline_cache_with,
};
use crate::error::VulkanError;
use crate::pipeline_retire::ReadyPipelineDestroys;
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
}

#[derive(Clone)]
struct FakeCacheDevice {
    next_cache_id: Arc<AtomicU64>,
    store: ConsistentCell<FakeCacheStore>,
}

impl FakeCacheDevice {
    fn new() -> Self {
        Self {
            next_cache_id: Arc::new(AtomicU64::new(100)),
            store: ConsistentCell::new(FakeCacheStore::default()),
        }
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
        _operation: GfxOperation,
    ) -> Result<vk::PipelineCache, VulkanError> {
        let id = self.next_cache_id.fetch_add(1, Ordering::AcqRel);
        let initial: BTreeSet<u8> = initial_data.iter().copied().collect();
        self.store.modify(|cur| {
            let mut next = cur.clone();
            assert!(next.live_caches.insert(id, initial).is_none());
            (next, ())
        });
        Ok(vk::PipelineCache::from_raw(id))
    }

    fn merge_pipeline_caches(
        &self,
        dst_cache: vk::PipelineCache,
        sources: &[vk::PipelineCache],
        _operation: GfxOperation,
    ) -> Result<(), VulkanError> {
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
            for pipe in &ready.pipelines {
                next.destroyed_pipelines.push(pipe.as_raw());
                next.destroy_threads.push(tid);
            }
            for (layout, _) in &ready.layouts {
                next.destroyed_layouts.push(layout.as_raw());
                next.destroy_threads.push(tid);
            }
            for cache in &ready.caches {
                let raw = cache.as_raw();
                assert!(next.live_caches.remove(&raw).is_some());
                next.destroyed_caches.push(raw);
                next.destroy_threads.push(tid);
            }
            (next, ())
        });
    }

    fn wait_device_idle_on_abrupt_exit(&self) -> Result<(), vk::Result> {
        Ok(())
    }
}

fn spawn_test_actor(
    device: FakeCacheDevice,
) -> (ActorHandle<PipelineTableCommand>, Arc<AtomicUsize>) {
    let bundles = PipelineBundleTable::new();
    let retired_count = Arc::new(AtomicUsize::new(0));
    let actor = PipelineTableActor::new(device, bundles, Arc::clone(&retired_count));
    let Ok(handle) = spawn("uvr-test-pipelines", Intake::unbounded(), actor) else {
        panic!("pipeline table test actor must spawn");
    };
    (handle, retired_count)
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
    let (actor, _) = spawn_test_actor(device.clone());
    let layout = insert_layout(&actor, 10);

    assert!(import_pipeline_cache_with(&actor, &device, &[1, 2, 3]).is_ok());

    thread::scope(|scope| {
        let workers: Vec<_> = (0u8..4)
            .map(|worker_idx| {
                let (actor_ref, device_ref) = (&actor, &device);
                scope.spawn(move || {
                    for step in 0u8..20 {
                        let tag = 10 + worker_idx * 20 + step;
                        let Ok(mut pin) =
                            PipelineBuildPin::acquire(actor_ref, device_ref, layout, &[])
                        else {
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
}

#[test]
fn export_and_import_do_not_block_on_active_compile_pin() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor(device.clone());
    let layout = insert_layout(&actor, 11);

    let Ok(mut active_pin) = PipelineBuildPin::acquire(&actor, &device, layout, &[]) else {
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

    let Ok(mut second_build) = PipelineBuildPin::acquire(&actor, &device, layout, &[]) else {
        panic!("second build pin must acquire during export");
    };
    device.simulate_compile_into(second_build.cache(), 43);
    second_build.mark_dirty();
    drop(second_build);

    let overlap_bytes = export_bytes(&actor, &device);
    assert!(overlap_bytes.contains(&43));
    drop(held_export);

    assert_eq!(export_bytes(&actor, &device), vec![7, 8, 42, 43]);

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn drain_retired_and_release_build_pin_destroy_on_caller_thread() {
    let caller_tid = thread::current().id();
    let device = FakeCacheDevice::new();
    let (actor, retired_count) = spawn_test_actor(device.clone());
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
    assert_eq!(immediate.pipelines, Vec::new());
    assert_eq!(retired_count.load(Ordering::Acquire), 1);

    tracker.mark_completed(QueueRole::Graphics, ticket.point);
    let Ok(Ok(drained)) = actor.ask(|reply| PipelineTableCommand::DrainRetired { probe, reply })
    else {
        panic!("drain_retired must succeed");
    };
    assert_eq!(retired_count.load(Ordering::Acquire), 0);
    assert_eq!(drained.pipelines, vec![vk::Pipeline::from_raw(70)]);
    assert_eq!(device.store.read().destroyed_pipelines, Vec::<u64>::new());
    device.destroy_ready(drained);
    assert_eq!(device.store.read().destroyed_pipelines, vec![70]);

    let Ok(pin) = PipelineBuildPin::acquire(&actor, &device, layout, &[lib]) else {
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
    assert_eq!(retire_layout_ready.layouts, Vec::new());
    let Ok(Ok(retire_lib_ready)) =
        actor.ask(|reply| PipelineTableCommand::RetireLibrary { handle: lib, reply })
    else {
        panic!("retire library must succeed");
    };
    assert_eq!(retire_lib_ready.pipelines, Vec::new());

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

#[test]
fn destroy_all_waits_for_active_build_and_export_pins_and_rejects_new_acquires() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor(device.clone());
    let layout = insert_layout(&actor, 80);
    let lib = insert_library(&actor, 81);

    let Ok(build_pin) = PipelineBuildPin::acquire(&actor, &device, layout, &[lib]) else {
        panic!("build pin must acquire");
    };
    let Ok(export_pin) = CacheExportPin::acquire(&actor, &device) else {
        panic!("export pin must acquire");
    };

    let (destroy_tx, destroy_rx) = reply_channel();
    assert!(
        actor
            .tell(PipelineTableCommand::DestroyAll { reply: destroy_tx })
            .is_ok()
    );

    let stopped = Some(GfxError::ActorStopped {
        actor: GfxActorRole::PipelineTable,
    });
    assert_eq!(
        PipelineBuildPin::acquire(&actor, &device, layout, &[])
            .err()
            .map(GfxError::from),
        stopped
    );
    assert_eq!(
        CacheExportPin::acquire(&actor, &device)
            .err()
            .map(GfxError::from),
        stopped
    );
    assert_eq!(
        import_pipeline_cache_with(&actor, &device, &[99])
            .err()
            .map(GfxError::from),
        stopped
    );

    drop(export_pin);
    drop(build_pin);

    let Ok(ready) = destroy_rx.recv() else {
        panic!("destroy_all must complete once all active pins release");
    };
    assert_eq!(actor.stop_and_wait(), Ok(()));
    device.destroy_ready(ready);

    let final_store = device.store.read();
    assert!(final_store.live_caches.is_empty());
    assert_eq!(final_store.destroyed_layouts, vec![80]);
    assert_eq!(final_store.destroyed_pipelines, vec![81]);
}
