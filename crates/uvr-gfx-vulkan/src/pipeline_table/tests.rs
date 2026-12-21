// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use ash::vk::{self, Handle};
use uvr_actor::reply_channel;
use uvr_gfx_core::{GfxActorRole, GfxError};

use super::pin::PipelineTableState;
use super::scheduler::{PendingCacheAcquire, PinScheduler};
use crate::pipeline_retire::{PipelineLayoutRecord, PipelineLibraryRecord};
use crate::queue_tickets::QueueTicketSet;

fn cache_handle() -> vk::PipelineCache {
    vk::PipelineCache::from_raw(777)
}

#[test]
fn cache_write_pin_waits_for_readers_and_blocks_subsequent_readers_until_released() {
    let mut state = PipelineTableState::new();
    let mut scheduler = PinScheduler::new();
    let cache = cache_handle();

    let (r1_tx, r1_rx) = reply_channel();
    scheduler.request_acquire(&mut state, cache, PendingCacheAcquire::ReadOnly(r1_tx));
    assert_eq!(r1_rx.recv().ok().and_then(Result::ok), Some(cache));

    let (w1_tx, w1_rx) = reply_channel();
    scheduler.request_cache_write(cache, w1_tx);

    let (r2_tx, r2_rx) = reply_channel();
    scheduler.request_acquire(&mut state, cache, PendingCacheAcquire::ReadOnly(r2_tx));

    assert!(scheduler.has_active_pins());
    assert!(scheduler.release_cache_read(&mut state, cache).is_none());
    assert_eq!(w1_rx.recv().ok().and_then(Result::ok), Some(cache));

    assert!(scheduler.release_cache_write(&mut state, cache).is_none());
    assert_eq!(r2_rx.recv().ok().and_then(Result::ok), Some(cache));

    assert!(scheduler.release_cache_read(&mut state, cache).is_none());
    assert!(!scheduler.has_active_pins());
}

#[test]
fn destroy_all_waits_for_active_build_and_read_pins_and_rejects_new_acquires() {
    let mut state = PipelineTableState::new();
    let Ok(layout_handle) = state.alloc_layout_handle() else {
        panic!("layout handle must allocate");
    };
    state.stores.layouts.extend([(
        layout_handle,
        PipelineLayoutRecord {
            layout: vk::PipelineLayout::from_raw(10),
            set_layouts: Vec::new(),
            bindings: Vec::new(),
            push_constant_bytes: 0,
            last_tickets: QueueTicketSet::default(),
            active_builds: 0,
        },
    )]);
    let Ok(lib_handle) = state.alloc_library_handle() else {
        panic!("library handle must allocate");
    };
    state.stores.libraries.extend([(
        lib_handle,
        PipelineLibraryRecord {
            pipeline: vk::Pipeline::from_raw(20),
            active_builds: 0,
        },
    )]);

    let mut scheduler = PinScheduler::new();
    let cache = cache_handle();

    let (build_tx, build_rx) = reply_channel();
    scheduler.request_acquire(
        &mut state,
        cache,
        PendingCacheAcquire::BuildPin {
            layout_handle,
            library_handles: vec![lib_handle],
            reply: build_tx,
        },
    );
    let Ok(Ok(acquired)) = build_rx.recv() else {
        panic!("build pin must be granted immediately");
    };
    assert_eq!(acquired.vk_layout.as_raw(), 10);
    assert_eq!(acquired.vk_libraries.len(), 1);

    let (read_tx, read_rx) = reply_channel();
    scheduler.request_acquire(&mut state, cache, PendingCacheAcquire::ReadOnly(read_tx));
    assert_eq!(read_rx.recv().ok().and_then(Result::ok), Some(cache));

    let (queued_write_tx, queued_write_rx) = reply_channel();
    scheduler.request_cache_write(cache, queued_write_tx);

    let (destroy_tx, destroy_rx) = reply_channel();
    assert!(scheduler.begin_destroy_all(destroy_tx).is_none());
    assert!(scheduler.is_destroying());

    let queued_write_res = queued_write_rx
        .recv()
        .ok()
        .map(|res| res.map_err(GfxError::from));
    assert_eq!(
        queued_write_res,
        Some(Err(GfxError::ActorStopped {
            actor: GfxActorRole::PipelineTable,
        }))
    );

    let (late_read_tx, late_read_rx) = reply_channel();
    scheduler.request_acquire(
        &mut state,
        cache,
        PendingCacheAcquire::ReadOnly(late_read_tx),
    );
    let late_res = late_read_rx
        .recv()
        .ok()
        .map(|res| res.map_err(GfxError::from));
    assert_eq!(
        late_res,
        Some(Err(GfxError::ActorStopped {
            actor: GfxActorRole::PipelineTable,
        }))
    );

    assert!(scheduler.release_cache_read(&mut state, cache).is_none());
    let Some(ready_destroy) = scheduler.release_build_pin(&mut state, cache) else {
        panic!("destroy_all must fire once final active pin releases");
    };
    ready_destroy.send(());
    assert_eq!(destroy_rx.recv(), Ok(()));
    assert!(!scheduler.has_active_pins());
}

#[test]
fn destroy_all_waits_for_active_cache_write_pin() {
    let mut state = PipelineTableState::new();
    let mut scheduler = PinScheduler::new();
    let cache = cache_handle();

    let (write_tx, write_rx) = reply_channel();
    scheduler.request_cache_write(cache, write_tx);
    assert_eq!(write_rx.recv().ok().and_then(Result::ok), Some(cache));

    let (destroy_tx, destroy_rx) = reply_channel();
    assert!(scheduler.begin_destroy_all(destroy_tx).is_none());

    let Some(ready_destroy) = scheduler.release_cache_write(&mut state, cache) else {
        panic!("destroy_all must fire when active cache write pin releases");
    };
    ready_destroy.send(());
    assert_eq!(destroy_rx.recv(), Ok(()));
}
