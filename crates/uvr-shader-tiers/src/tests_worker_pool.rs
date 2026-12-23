// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use uvr_actor::{ConsistentCell, ReplySender, reply_channel};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::cache_types::PipelineCacheKind;
use crate::registration_backlog::{RegistrationBacklog, RegistrationEntry, RegistrationTier};
use crate::tests_boot_prewarm::while_workers_fenced;
use crate::tests_fixtures::{SampleGraphicsInput, owned_stages, sample_compute_input};
use crate::tests_mock::MockDevice;
use crate::worker::{CompileJob, CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime};

pub(crate) fn digest(tag: u8) -> ContentDigest {
    ContentDigest::from_bytes([tag; 32])
}

fn non_zero(n: usize) -> NonZeroUsize {
    match NonZeroUsize::new(n) {
        Some(v) => v,
        None => panic!("expected non-zero worker count"),
    }
}

pub(crate) fn spawn_pool(workers: usize) -> CompileWorkerPool {
    let (device, counters) = MockDevice::new(true);
    assert_eq!(counters.snapshot().compute_created, 0);
    match CompileWorkerPool::spawn_with_workers(
        device as Arc<dyn GraphicsDevice>,
        non_zero(workers),
    ) {
        Ok(p) => p,
        Err(err) => panic!("spawn pool failed: {err}"),
    }
}

pub(crate) fn task_job(
    key: CompileKey,
    priority: CompilePriority,
    secondary_rank: u64,
    counts_as_prewarm_pipeline: bool,
    work: impl FnOnce() + Send + 'static,
) -> CompileJob {
    CompileJob {
        key,
        pipeline_digest: None,
        priority,
        secondary_rank,
        tertiary_rank: 0,
        tier2_key: None,
        counts_as_prewarm_pipeline,
        estimated_cost: None,
        work: Box::new(move || {
            work();
            None
        }),
    }
}

fn hold_single_worker(pool: &CompileWorkerPool, tag: u8) -> ReplySender<()> {
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    let (started_tx, started_rx) = reply_channel();
    let (release_tx, release_rx) = reply_channel();
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(tag)),
            CompilePriority::ObservedPrewarm,
            0,
            false,
            move || {
                started_tx.send(());
                assert_eq!(release_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(started_rx.recv(), Ok(()));
    release_tx
}

fn enqueue_tag_recorder(
    pool: &CompileWorkerPool,
    kind: PipelineCacheKind,
    tag: u8,
    priority: CompilePriority,
    rank: u64,
    order: &ConsistentCell<Vec<(PipelineCacheKind, u8)>>,
    runs: Option<&Arc<AtomicUsize>>,
) {
    let log = order.clone();
    let counter = runs.map(Arc::clone);
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(kind, digest(tag)),
            priority,
            rank,
            true,
            move || {
                if let Some(c) = counter {
                    assert!(c.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                }
                log.modify(|cur| {
                    let mut next = cur.clone();
                    next.push((kind, tag));
                    (next, ())
                });
            },
        )),
        Ok(())
    );
}

#[test]
fn priority_ordering_dispatches_all_five_lanes_in_strict_order() {
    for (idx, priority) in CompilePriority::DISPATCH_ORDER.iter().enumerate() {
        assert_eq!(priority.dispatch_index(), idx);
    }
    let pool = spawn_pool(1);
    let release_tx = hold_single_worker(&pool, 0);
    let order = ConsistentCell::new(Vec::<CompilePriority>::new());
    let (spec_done_tx, spec_done_rx) = reply_channel();
    let lanes_reverse = [
        (4u8, CompilePriority::SpeculativeGraphicsStageWarm),
        (1u8, CompilePriority::Tier2Optimize),
        (2u8, CompilePriority::PsoRegistrationWarm),
        (3u8, CompilePriority::ObservedPrewarm),
        (5u8, CompilePriority::UrgentAsyncDraw),
    ];
    let mut batch = Vec::new();
    let mut spec_tx = Some(spec_done_tx);
    for (tag, priority) in lanes_reverse {
        let log = order.clone();
        let notify = (priority == CompilePriority::SpeculativeGraphicsStageWarm)
            .then(|| spec_tx.take())
            .flatten();
        batch.push(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(tag)),
            priority,
            0,
            priority == CompilePriority::ObservedPrewarm,
            move || {
                log.modify(|cur| {
                    let mut next = cur.clone();
                    next.push(priority);
                    (next, ())
                });
                if let Some(tx) = notify {
                    tx.send(());
                }
            },
        ));
    }
    assert_eq!(pool.enqueue_batch(batch), Ok(()));
    release_tx.send(());
    assert_eq!(spec_done_rx.recv(), Ok(()));
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(*order.read(), CompilePriority::DISPATCH_ORDER.to_vec());
    assert_eq!(pool.prewarm_queued_count(), 1);
}

#[test]
fn priority_promotion_canonical_key_dedup_and_cancel_key() {
    let pool = spawn_pool(1);
    let release_tx = hold_single_worker(&pool, 10);

    let order = ConsistentCell::new(Vec::<(PipelineCacheKind, u8)>::new());
    let gfx_a_runs = Arc::new(AtomicUsize::new(0));
    let cancelled_runs = Arc::new(AtomicUsize::new(0));
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Graphics,
        21,
        CompilePriority::Tier2Optimize,
        1,
        &order,
        Some(&gfx_a_runs),
    );
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Graphics,
        22,
        CompilePriority::ObservedPrewarm,
        5,
        &order,
        None,
    );
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Graphics,
        21,
        CompilePriority::ObservedPrewarm,
        10,
        &order,
        Some(&gfx_a_runs),
    );
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Compute,
        21,
        CompilePriority::PsoRegistrationWarm,
        1,
        &order,
        None,
    );
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Compute,
        23,
        CompilePriority::ObservedPrewarm,
        20,
        &order,
        Some(&cancelled_runs),
    );
    assert_eq!(
        pool.cancel_key(CompileKey::Pipeline(PipelineCacheKind::Compute, digest(23))),
        Ok(())
    );

    release_tx.send(());
    assert!(pool.flush_and_drain().is_ok());

    assert_eq!(gfx_a_runs.load(Ordering::SeqCst), 1);
    assert_eq!(cancelled_runs.load(Ordering::SeqCst), 0);
    assert_eq!(pool.prewarm_queued_count(), 4);
    assert_eq!(
        *order.read(),
        vec![
            (PipelineCacheKind::Graphics, 21),
            (PipelineCacheKind::Graphics, 22),
            (PipelineCacheKind::Compute, 21),
        ]
    );
}

#[test]
fn boot_and_tight_regimes_gate_lanes_and_lower_worker_priority() {
    let pool = spawn_pool(2);
    let caller_nice = rustix::process::getpriority_process(Some(rustix::thread::gettid())).ok();

    let (boot_tx, boot_rx) = reply_channel();
    let tier2_ran = Arc::new(AtomicUsize::new(0));
    let tier2_flag = Arc::clone(&tier2_ran);
    let spec_ran = Arc::new(AtomicUsize::new(0));
    let spec_flag = Arc::clone(&spec_ran);
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(30)),
            CompilePriority::Tier2Optimize,
            1,
            false,
            move || {
                assert!(tier2_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::PsoStages(digest(29)),
            CompilePriority::SpeculativeGraphicsStageWarm,
            1,
            false,
            move || {
                assert!(spec_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Compute, digest(31)),
            CompilePriority::ObservedPrewarm,
            1,
            true,
            move || {
                let worker_nice =
                    rustix::process::getpriority_process(Some(rustix::thread::gettid())).ok();
                boot_tx.send(worker_nice);
            },
        )),
        Ok(())
    );
    let worker_nice = match boot_rx.recv() {
        Ok(n) => n,
        Err(err) => panic!("boot prewarm did not execute: {err}"),
    };
    if caller_nice.is_some_and(|n| n < 19) {
        assert_eq!(worker_nice, Some(19));
    }
    while_workers_fenced(&pool, 2, 0xA0, || {
        assert_eq!(tier2_ran.load(Ordering::SeqCst), 0);
        assert_eq!(spec_ran.load(Ordering::SeqCst), 0);
    });

    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    let tight_prewarm_ran = Arc::new(AtomicUsize::new(0));
    let tight_flag = Arc::clone(&tight_prewarm_ran);
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Compute, digest(32)),
            CompilePriority::ObservedPrewarm,
            1,
            true,
            move || {
                assert!(tight_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    while_workers_fenced(&pool, 1, 0xB0, || {
        assert_eq!(tight_prewarm_ran.load(Ordering::SeqCst), 0);
    });
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(tier2_ran.load(Ordering::SeqCst), 1);
    assert_eq!(spec_ran.load(Ordering::SeqCst), 0);
    assert_eq!(tight_prewarm_ran.load(Ordering::SeqCst), 1);
}

#[test]
fn registration_backlog_retains_burst_and_deduplicates_without_dropping() {
    let mut backlog = RegistrationBacklog::default();
    let gfx = SampleGraphicsInput::new(1);
    let gfx_stages = owned_stages(&gfx.stages());
    let gfx_desc = Arc::new(gfx.desc);

    let mut accepted = 0usize;
    for idx in 0u16..500 {
        let mut bytes = [0u8; 32];
        bytes[0..2].copy_from_slice(&idx.to_le_bytes());
        let entry = RegistrationEntry {
            key: CompileKey::PsoStages(ContentDigest::from_bytes(bytes)),
            tier: RegistrationTier::Graphics,
            desc: Arc::clone(&gfx_desc),
            stages: gfx_stages.clone(),
            estimated_cost: None,
        };
        if backlog.push(entry) {
            accepted += 1;
        }
    }
    assert_eq!(accepted, 500);
    assert!(!backlog.is_empty());

    let duplicate = RegistrationEntry {
        key: CompileKey::PsoStages(ContentDigest::from_bytes([0u8; 32])),
        tier: RegistrationTier::Graphics,
        desc: Arc::clone(&gfx_desc),
        stages: gfx_stages,
        estimated_cost: None,
    };
    assert!(!backlog.push(duplicate));

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(9);
    let cs_stage = uvr_gfx_core::StageBytecodeRef {
        stage: uvr_gfx_core::ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    assert!(backlog.push(RegistrationEntry {
        key: CompileKey::Pipeline(PipelineCacheKind::Compute, digest(0xCC)),
        tier: RegistrationTier::Compute,
        desc: Arc::new(cs_desc),
        stages: owned_stages(&[cs_stage]),
        estimated_cost: None,
    }));

    let mut popped_compute = 0usize;
    while backlog
        .pop_for_priority(CompilePriority::PsoRegistrationWarm)
        .is_some()
    {
        popped_compute += 1;
    }
    assert_eq!(popped_compute, 1);

    let mut popped_gfx = 0usize;
    while backlog
        .pop_for_priority(CompilePriority::SpeculativeGraphicsStageWarm)
        .is_some()
    {
        popped_gfx += 1;
    }
    assert_eq!(popped_gfx, 500);
    assert!(backlog.is_empty());
}

#[test]
fn open_regime_runs_multiple_workers_concurrently() {
    let pool = spawn_pool(3);
    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    let (w1_start_tx, w1_start_rx) = reply_channel();
    let (w2_start_tx, w2_start_rx) = reply_channel();
    let (go1_tx, go1_rx) = reply_channel();
    let (go2_tx, go2_rx) = reply_channel();
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(34)),
            CompilePriority::PsoRegistrationWarm,
            1,
            false,
            move || {
                w1_start_tx.send(());
                assert_eq!(go1_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(35)),
            CompilePriority::PsoRegistrationWarm,
            1,
            false,
            move || {
                w2_start_tx.send(());
                assert_eq!(go2_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 2 })
            .is_ok()
    );
    assert_eq!(w1_start_rx.recv(), Ok(()));
    assert_eq!(w2_start_rx.recv(), Ok(()));
    go1_tx.send(());
    go2_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
}

#[test]
fn concurrent_enqueue_panic_cancel_and_shutdown_do_not_deadlock() {
    let pool = Arc::new(spawn_pool(2));
    let completed = Arc::new(AtomicUsize::new(0));
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(40)),
            CompilePriority::ObservedPrewarm,
            1,
            true,
            || {
                panic!("simulated worker task panic");
            },
        )),
        Ok(())
    );

    let mut threads = Vec::new();
    for worker_idx in 0u8..4 {
        let pool_ref = Arc::clone(&pool);
        let done = Arc::clone(&completed);
        threads.push(thread::spawn(move || {
            for item in 0u8..8 {
                let tag = 50u8
                    .saturating_add(worker_idx.saturating_mul(16))
                    .saturating_add(item);
                let c = Arc::clone(&done);
                let priority = if item % 2 == 0 {
                    CompilePriority::ObservedPrewarm
                } else {
                    CompilePriority::PsoRegistrationWarm
                };
                if pool_ref
                    .enqueue(task_job(
                        CompileKey::Pipeline(PipelineCacheKind::Compute, digest(tag)),
                        priority,
                        u64::from(item),
                        true,
                        move || {
                            assert!(c.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                        },
                    ))
                    .is_err()
                {
                    break;
                }
            }
        }));
    }
    for handle in threads {
        if let Err(err) = handle.join() {
            panic!("producer thread panicked: {err:?}");
        }
    }
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(completed.load(Ordering::SeqCst), 32);
    assert!(pool.cancel_pending_and_wait_in_flight().is_ok());
    assert!(pool.shutdown_and_join().is_empty());
}
