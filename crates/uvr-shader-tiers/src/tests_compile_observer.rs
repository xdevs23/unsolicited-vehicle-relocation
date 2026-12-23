// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::{ReplySender, reply_channel};
use uvr_gfx_core::{
    CompileActivityObserver, ContentDigest, GraphicsResolveOutcome, PipelineResolver,
    PipelineResolverConfig, PipelineStateDescriptor, ShaderStage, StageBytecodeRef,
};

use crate::cache_types::PipelineCacheKind;
use crate::compile_lease::CompileAdmission;
use crate::keys::compute_pipeline_key;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{SampleGraphicsInput, build_tools, owned_stages, sample_compute_input};
use crate::tests_mock::MockDevice;
use crate::worker::CompileKey;

#[derive(Default)]
struct ObserverCounts {
    wait_starts: AtomicUsize,
    wait_active: AtomicUsize,
    compile_starts: AtomicUsize,
    compile_active: AtomicUsize,
}

impl ObserverCounts {
    fn snapshot(&self) -> (usize, usize, usize, usize) {
        (
            self.wait_starts.load(Ordering::SeqCst),
            self.wait_active.load(Ordering::SeqCst),
            self.compile_starts.load(Ordering::SeqCst),
            self.compile_active.load(Ordering::SeqCst),
        )
    }
}

struct RecordingObserver {
    counts: Arc<ObserverCounts>,
    on_wait_started: Option<ReplySender<()>>,
}

impl CompileActivityObserver for RecordingObserver {
    fn compile_wait_started(&mut self) {
        assert!(self.counts.wait_starts.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        assert!(self.counts.wait_active.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        if let Some(tx) = self.on_wait_started.take() {
            tx.send(());
        }
    }

    fn compile_wait_finished(&mut self) {
        assert!(self.counts.wait_active.fetch_sub(1, Ordering::SeqCst) >= 1);
    }

    fn compile_started(&mut self) {
        assert!(self.counts.compile_starts.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        assert!(self.counts.compile_active.fetch_add(1, Ordering::SeqCst) < usize::MAX);
    }

    fn compile_finished(&mut self) {
        assert!(self.counts.compile_active.fetch_sub(1, Ordering::SeqCst) >= 1);
    }
}

#[test]
fn resolve_graphics_non_blocking_observes_sync_fallback_only_and_not_cache_hits_or_async_workers() {
    let (dev, _) = MockDevice::new(true);
    let (tools, _) = build_tools();
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: true,
    };
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };
    let sample = SampleGraphicsInput::new(0x52);
    let desc = Arc::new(sample.desc.clone());
    let stages = owned_stages(&sample.stages());
    let counts = Arc::new(ObserverCounts::default());
    let mut observer = RecordingObserver {
        counts: Arc::clone(&counts),
        on_wait_started: None,
    };

    let first = match resolver.resolve_graphics_non_blocking_observed(
        &desc,
        &sample.variant,
        &stages,
        &mut observer,
    ) {
        Ok(outcome) => outcome,
        Err(err) => panic!("initial async resolve failed: {err}"),
    };
    assert!(matches!(
        first,
        GraphicsResolveOutcome::CompilingAsync { .. }
    ));
    assert_eq!(counts.snapshot(), (0, 0, 0, 0));

    assert!(resolver.worker.flush_and_drain().is_ok());
    assert_eq!(counts.snapshot(), (0, 0, 0, 0));

    let ready_after_async = match resolver.resolve_graphics_non_blocking_observed(
        &desc,
        &sample.variant,
        &stages,
        &mut observer,
    ) {
        Ok(outcome) => outcome,
        Err(err) => panic!("post-async resolve failed: {err}"),
    };
    assert!(matches!(
        ready_after_async,
        GraphicsResolveOutcome::Ready(_)
    ));
    assert_eq!(counts.snapshot(), (0, 0, 0, 0));

    let cached = match resolver.resolve_graphics_non_blocking_observed(
        &desc,
        &sample.variant,
        &stages,
        &mut observer,
    ) {
        Ok(outcome) => outcome,
        Err(err) => panic!("cached resolve failed: {err}"),
    };
    assert!(matches!(cached, GraphicsResolveOutcome::Ready(pipe) if pipe.cache_hit));
    assert_eq!(counts.snapshot(), (0, 0, 0, 0));

    let fallback_desc = Arc::new(PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([0x53; 32]),
        ..sample.desc.clone()
    });
    let fallback = match resolver.resolve_graphics_non_blocking_observed(
        &fallback_desc,
        &sample.variant,
        &stages,
        &mut observer,
    ) {
        Ok(outcome) => outcome,
        Err(err) => panic!("sync GPL fast-link fallback failed: {err}"),
    };
    assert!(matches!(fallback, GraphicsResolveOutcome::Ready(pipe) if pipe.gpl_fast_linked));
    assert_eq!(counts.snapshot(), (1, 0, 1, 0));

    let fallback_cached = match resolver.resolve_graphics_non_blocking_observed(
        &fallback_desc,
        &sample.variant,
        &stages,
        &mut observer,
    ) {
        Ok(outcome) => outcome,
        Err(err) => panic!("cached fallback resolve failed: {err}"),
    };
    assert!(matches!(fallback_cached, GraphicsResolveOutcome::Ready(pipe) if pipe.cache_hit));
    assert_eq!(counts.snapshot(), (1, 0, 1, 0));
}

#[test]
fn blocking_lease_wait_notifies_wait_observer_without_inflating_compile_count() {
    let (dev, _) = MockDevice::new(true);
    let (tools, _) = build_tools();
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => Arc::new(r),
        Err(err) => panic!("resolver init failed: {err}"),
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(0x63);
    let key = CompileKey::Pipeline(
        PipelineCacheKind::Compute,
        compute_pipeline_key(&cs_desc, cs_digest),
    );
    let held_lease = match resolver.worker.acquire_compile_lease(key, 64) {
        Ok(CompileAdmission::Granted(lease)) => lease,
        Ok(CompileAdmission::InFlightFinished) => panic!("expected granted lease"),
        Err(err) => panic!("acquire_compile_lease failed: {err}"),
    };

    let counts = Arc::new(ObserverCounts::default());
    let (wait_tx, wait_rx) = reply_channel();
    let resolver_bg = Arc::clone(&resolver);
    let counts_bg = Arc::clone(&counts);
    let cs_desc_bg = cs_desc.clone();
    let handle = std::thread::spawn(move || {
        let mut observer = RecordingObserver {
            counts: counts_bg,
            on_wait_started: Some(wait_tx),
        };
        resolver_bg.resolve_compute_observed(
            &cs_desc_bg,
            StageBytecodeRef {
                stage: ShaderStage::Compute,
                digest: cs_digest,
                bytes: &cs_bytes,
            },
            &mut observer,
        )
    });
    assert_eq!(wait_rx.recv(), Ok(()));
    assert!(resolver.worker.flush_and_drain().is_ok());
    assert_eq!(counts.snapshot(), (1, 1, 0, 0));

    drop(held_lease);
    match handle.join() {
        Ok(Ok(_)) => {}
        Ok(Err(err)) => panic!("resolve_compute_observed failed: {err}"),
        Err(panic) => std::panic::resume_unwind(panic),
    }
    assert_eq!(counts.snapshot(), (1, 0, 1, 0));

    let mut cached_observer = RecordingObserver {
        counts: Arc::clone(&counts),
        on_wait_started: None,
    };
    assert!(
        resolver
            .resolve_compute_observed(
                &cs_desc,
                StageBytecodeRef {
                    stage: ShaderStage::Compute,
                    digest: cs_digest,
                    bytes: &cs_bytes,
                },
                &mut cached_observer,
            )
            .is_ok()
    );
    assert_eq!(counts.snapshot(), (1, 0, 1, 0));
}

#[test]
fn in_flight_join_notifies_wait_observer_without_calling_compile_started() {
    let (dev, _) = MockDevice::new(true);
    let (tools, _) = build_tools();
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => Arc::new(r),
        Err(err) => panic!("resolver init failed: {err}"),
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(0x64);
    let pipe_key = compute_pipeline_key(&cs_desc, cs_digest);
    let key = CompileKey::Pipeline(PipelineCacheKind::Compute, pipe_key);
    let held_lease = match resolver.worker.acquire_compile_lease(key, 64) {
        Ok(CompileAdmission::Granted(lease)) => lease,
        Ok(CompileAdmission::InFlightFinished) => panic!("expected granted lease"),
        Err(err) => panic!("acquire_compile_lease failed: {err}"),
    };

    let counts = Arc::new(ObserverCounts::default());
    let (wait_tx, wait_rx) = reply_channel();
    let resolver_bg = Arc::clone(&resolver);
    let counts_bg = Arc::clone(&counts);
    let cs_desc_bg = cs_desc.clone();
    let handle = std::thread::spawn(move || {
        let mut observer = RecordingObserver {
            counts: counts_bg,
            on_wait_started: Some(wait_tx),
        };
        resolver_bg.resolve_compute_observed(
            &cs_desc_bg,
            StageBytecodeRef {
                stage: ShaderStage::Compute,
                digest: cs_digest,
                bytes: &cs_bytes,
            },
            &mut observer,
        )
    });
    assert_eq!(wait_rx.recv(), Ok(()));
    assert!(resolver.worker.flush_and_drain().is_ok());
    assert_eq!(counts.snapshot(), (1, 1, 0, 0));

    let built = resolver.builder().build_compute_pipeline(
        &cs_desc,
        StageBytecodeRef {
            stage: ShaderStage::Compute,
            digest: cs_digest,
            bytes: &cs_bytes,
        },
    );
    let finalized = crate::resolver_ops::finalize_built_pipeline(
        crate::resolver_ops::FinalizeTarget {
            device: resolver.device.as_ref(),
            cache: &resolver.cache,
            snapshot_worker: None,
            kind: PipelineCacheKind::Compute,
            pipe_key,
            origin: crate::cache::PipelineInsertOrigin::SyncDraw,
        },
        built,
        None,
        |_| {},
    );
    assert!(finalized.is_ok());
    drop(held_lease);

    let joined = match handle.join() {
        Ok(Ok(pipe)) => pipe,
        Ok(Err(err)) => panic!("resolve_compute_observed failed: {err}"),
        Err(panic) => std::panic::resume_unwind(panic),
    };
    assert!(joined.cache_hit);
    assert_eq!(counts.snapshot(), (1, 0, 0, 0));
}
