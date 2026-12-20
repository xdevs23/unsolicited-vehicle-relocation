// SPDX-License-Identifier: MIT

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

use uvr_gfx_core::{GfxError, GraphicsDevice};

use crate::cache::ResolverCache;
use crate::disk_cache::{digest_non_empty, digest_winners, persist_disk_cache};
use crate::worker::lower_current_thread_priority;

pub struct PersistedCacheState {
    last_vkcache_digest: Option<[u8; 32]>,
    last_winners_digest: Option<[u8; 32]>,
}

impl PersistedCacheState {
    pub const fn new(
        last_vkcache_digest: Option<[u8; 32]>,
        last_winners_digest: Option<[u8; 32]>,
    ) -> Self {
        Self {
            last_vkcache_digest,
            last_winners_digest,
        }
    }
}

#[derive(Clone)]
pub struct CacheSnapshotContext {
    device: Arc<dyn GraphicsDevice>,
    cache_dir: PathBuf,
    persist_state: Arc<Mutex<PersistedCacheState>>,
    cache: Arc<Mutex<ResolverCache>>,
}

impl CacheSnapshotContext {
    pub fn new(
        device: Arc<dyn GraphicsDevice>,
        cache_dir: PathBuf,
        persist_state: Arc<Mutex<PersistedCacheState>>,
        cache: Arc<Mutex<ResolverCache>>,
    ) -> Self {
        Self {
            device,
            cache_dir,
            persist_state,
            cache,
        }
    }

    pub fn write_snapshot(&self) -> Result<u64, GfxError> {
        let mut persist_state = self
            .persist_state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        let winners = {
            let cache = self
                .cache
                .lock()
                .map_err(|_| GfxError::SynchronizationPoisoned)?;
            cache.promoted_winners.clone()
        };
        let vkcache_bytes = self.device.export_pipeline_cache()?;
        let vkcache_digest = digest_non_empty(&vkcache_bytes);
        let winners_digest = digest_winners(&winners);
        if vkcache_digest == persist_state.last_vkcache_digest
            && winners_digest == persist_state.last_winners_digest
        {
            return Ok(0);
        }
        let saved_bytes = persist_disk_cache(
            &self.cache_dir,
            &self.device.capabilities().pipeline_cache_id,
            &vkcache_bytes,
            &winners,
        )?;
        if vkcache_digest.is_some() {
            persist_state.last_vkcache_digest = vkcache_digest;
        }
        if winners_digest.is_some() {
            persist_state.last_winners_digest = winners_digest;
        }
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        cache.stats.disk_cache_saved_bytes = saved_bytes;
        Ok(saved_bytes)
    }
}

struct SnapshotSignalState {
    dirty: bool,
    shutdown: bool,
    worker_exited: bool,
}

struct SnapshotSignal {
    state: Mutex<SnapshotSignalState>,
    cv: Condvar,
}

struct SnapshotExitGuard<'a> {
    signal: &'a SnapshotSignal,
}

impl Drop for SnapshotExitGuard<'_> {
    fn drop(&mut self) {
        let mut state = match self.signal.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.worker_exited = true;
    }
}

fn run_snapshot_loop(context: &CacheSnapshotContext, signal: &SnapshotSignal) {
    let exit_guard = SnapshotExitGuard { signal };
    lower_current_thread_priority("snapshot worker");

    loop {
        {
            let mut state = match signal.state.lock() {
                Ok(g) => g,
                Err(err) => {
                    eprintln!("uvr-shader-tiers: snapshot worker signal lock poisoned: {err}");
                    break;
                }
            };
            while !state.dirty && !state.shutdown {
                match signal.cv.wait(state) {
                    Ok(next) => state = next,
                    Err(err) => {
                        eprintln!("uvr-shader-tiers: snapshot worker condvar wait failed: {err}");
                        return;
                    }
                }
            }
            if !state.dirty && state.shutdown {
                break;
            }
            state.dirty = false;
        }

        if let Err(err) = context.write_snapshot() {
            eprintln!("uvr-shader-tiers: background pipeline cache snapshot failed: {err}");
        }
    }
    drop(exit_guard);
}

pub struct CacheSnapshotWorker {
    context: CacheSnapshotContext,
    signal: Arc<SnapshotSignal>,
    thread: Option<JoinHandle<()>>,
}

impl CacheSnapshotWorker {
    pub fn spawn(context: CacheSnapshotContext) -> Result<Self, GfxError> {
        let signal = Arc::new(SnapshotSignal {
            state: Mutex::new(SnapshotSignalState {
                dirty: false,
                shutdown: false,
                worker_exited: false,
            }),
            cv: Condvar::new(),
        });
        let worker_context = context.clone();
        let worker_signal = Arc::clone(&signal);
        let thread = thread::Builder::new()
            .name(String::from("uvr-cache-snap"))
            .spawn(move || run_snapshot_loop(&worker_context, &worker_signal))
            .map_err(|_| GfxError::CompletionActorStopped)?;
        Ok(Self {
            context,
            signal,
            thread: Some(thread),
        })
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, SnapshotSignalState>, GfxError> {
        self.signal
            .state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)
    }

    pub fn schedule(&self) -> Result<(), GfxError> {
        let mut state = self.lock_state()?;
        if state.worker_exited {
            return Err(GfxError::CompletionActorStopped);
        }
        if !state.shutdown {
            state.dirty = true;
            self.signal.cv.notify_one();
        }
        Ok(())
    }

    pub fn write_snapshot_sync(&self) -> Result<u64, GfxError> {
        {
            let mut state = self.lock_state()?;
            state.dirty = false;
        }
        self.context.write_snapshot()
    }

    pub fn shutdown_and_join(&mut self) {
        {
            let mut state = match self.signal.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            state.shutdown = true;
            self.signal.cv.notify_one();
        }
        if let Some(handle) = self.thread.take()
            && let Err(err) = handle.join()
        {
            eprintln!("uvr-shader-tiers: snapshot worker thread panicked: {err:?}");
        }
    }
}

impl Drop for CacheSnapshotWorker {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}
