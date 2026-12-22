// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::thread;

use ash::vk::{self, Handle};
use uvr_actor::reply_channel;
use uvr_gfx_core::{GfxActorRole, GfxError, GfxOperation};

use super::super::actor::PipelineTableCommand;
use super::{
    BuildPinCacheMode, CacheExportPin, FakeCacheDevice, PipelineBuildPin, PipelineCacheDevice,
    destroy_actor_cleanly, export_bytes, import_pipeline_cache_with, insert_layout, insert_library,
    spawn_test_actor,
};
use crate::error::VulkanError;

#[test]
fn repeated_imports_retire_superseded_seeds_without_breaking_active_pins() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor();
    let layout = insert_layout(&actor, 20);

    assert!(import_pipeline_cache_with(&actor, &device, &[1]).is_ok());
    assert_eq!(device.store.read().live_caches.len(), 1);

    let Ok(active_pin) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
    else {
        panic!("build pin must acquire");
    };
    assert!(device.cache_contains(active_pin.cache(), 1));
    assert_eq!(device.store.read().live_caches.len(), 2);

    for tag in 2u8..=8 {
        assert!(import_pipeline_cache_with(&actor, &device, &[tag]).is_ok());
    }
    assert_eq!(device.store.read().live_caches.len(), 3);

    drop(active_pin);
    assert_eq!(device.store.read().live_caches.len(), 2);

    let Ok(next_pin) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
    else {
        panic!("second build pin must acquire");
    };
    for expected in 1u8..=8 {
        assert!(device.cache_contains(next_pin.cache(), expected));
    }
    drop(next_pin);

    assert_eq!(export_bytes(&actor, &device), vec![1, 2, 3, 4, 5, 6, 7, 8]);

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn abrupt_actor_stop_preserves_pinned_handles_and_pins_destroy_own_caches() {
    let caller_tid = thread::current().id();
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor();
    let layout = insert_layout(&actor, 21);

    assert!(import_pipeline_cache_with(&actor, &device, &[1, 2]).is_ok());
    let Ok(mut first_build) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
    else {
        panic!("first build pin must acquire");
    };
    device.simulate_compile_into(first_build.cache(), 8);
    first_build.mark_dirty();
    drop(first_build);

    let Ok(mut export_pin) = CacheExportPin::acquire(&actor, &device) else {
        panic!("export pin must acquire");
    };
    let Ok(initial_export) = export_pin.export() else {
        panic!("export must succeed");
    };
    assert_eq!(initial_export, vec![1, 2, 8]);

    let Ok(mut build_pin) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
    else {
        panic!("build pin must acquire");
    };
    let build_cache_raw = build_pin.cache().as_raw();
    device.simulate_compile_into(build_pin.cache(), 9);
    build_pin.mark_dirty();

    assert_eq!(actor.stop_and_wait(), Ok(()));

    let while_pinned = device.store.read();
    assert!(while_pinned.live_caches.contains_key(&build_cache_raw));
    assert_eq!(while_pinned.destroyed_caches, Vec::<u64>::new());
    assert_eq!(while_pinned.destroyed_layouts, Vec::<u64>::new());
    drop(while_pinned);

    device.simulate_compile_into(build_pin.cache(), 10);
    drop(build_pin);
    drop(export_pin);

    let after_drop = device.store.read();
    assert!(after_drop.destroyed_caches.contains(&build_cache_raw));
    assert_eq!(after_drop.destroyed_caches.len(), 2);
    assert!(
        after_drop
            .destroy_threads
            .iter()
            .all(|&tid| tid == caller_tid)
    );
}

#[test]
fn merge_failure_reports_merge_operation_and_releases_pins_cleanly() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor();
    let layout = insert_layout(&actor, 22);

    assert!(import_pipeline_cache_with(&actor, &device, &[5]).is_ok());
    device.set_merge_failure(Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY));

    let failed_build =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[]);
    assert!(matches!(
        failed_build,
        Err(VulkanError::Driver {
            operation: GfxOperation::MergePipelineCaches,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        })
    ));

    let failed_import = import_pipeline_cache_with(&actor, &device, &[6]);
    assert!(matches!(
        failed_import,
        Err(VulkanError::Driver {
            operation: GfxOperation::MergePipelineCaches,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        })
    ));

    device.set_merge_failure(None);
    let Ok(pin) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
    else {
        panic!("build pin must recover after merge failure");
    };
    assert!(device.cache_contains(pin.cache(), 5));
    assert!(!device.cache_contains(pin.cache(), 6));
    drop(pin);

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn destroy_all_waits_for_active_build_and_export_pins_and_rejects_new_acquires() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor();
    let layout = insert_layout(&actor, 80);
    let lib = insert_library(&actor, 81);

    let Ok(build_pin) =
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[lib])
    else {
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
        PipelineBuildPin::acquire(&actor, &device, BuildPinCacheMode::Legacy, layout, &[])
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
