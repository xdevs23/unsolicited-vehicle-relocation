// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;

use uvr_actor::{ConsistentCell, ThreadSchedulingClass, current_thread_scheduling, reply_channel};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::cache::PipelineCacheKind;
use crate::tests_mock::MockDevice;
use crate::worker::{CompileJob, CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime};

fn run_priority_probe(
    pool: &CompileWorkerPool,
    kind: PipelineCacheKind,
    tag: u8,
    priority: CompilePriority,
) -> (Result<i32, rustix::io::Errno>, ThreadSchedulingClass) {
    let (tx, rx) = reply_channel();
    assert!(
        pool.enqueue(CompileJob {
            key: CompileKey::Pipeline(kind, ContentDigest::from_bytes([tag; 32])),
            pipeline_digest: None,
            priority,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            estimated_cost: None,
            work: Box::new(move || {
                let tid = rustix::thread::gettid();
                let nice = rustix::process::getpriority_process(Some(tid));
                let class = match current_thread_scheduling() {
                    Ok(c) => c,
                    Err(err) => panic!("current_thread_scheduling failed: {err}"),
                };
                tx.send((nice, class));
                None
            }),
        })
        .is_ok()
    );
    match rx.recv() {
        Ok(res) => res,
        Err(err) => panic!("priority probe reply failed: {err}"),
    }
}

#[test]
fn compile_worker_applies_per_job_os_scheduling_priority() {
    let inherited_nice = match rustix::process::getpriority_process(None) {
        Ok(n) => n,
        Err(err) => panic!("getpriority_process failed: {err}"),
    };
    let (device, _) = MockDevice::new(true);
    let pool = match CompileWorkerPool::spawn_with_workers(
        device as Arc<dyn GraphicsDevice>,
        NonZeroUsize::MIN,
    ) {
        Ok(p) => p,
        Err(err) => panic!("spawn_with_workers failed: {err}"),
    };
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );

    assert_eq!(
        run_priority_probe(
            &pool,
            PipelineCacheKind::Graphics,
            0xE1,
            CompilePriority::UrgentAsyncDraw,
        ),
        (Ok(inherited_nice), ThreadSchedulingClass::Normal)
    );
    assert_eq!(
        run_priority_probe(
            &pool,
            PipelineCacheKind::Compute,
            0xE2,
            CompilePriority::ObservedPrewarm,
        ),
        (Ok(19), ThreadSchedulingClass::Idle)
    );
    let (after_bg_nice, after_bg_class) = run_priority_probe(
        &pool,
        PipelineCacheKind::Graphics,
        0xE3,
        CompilePriority::UrgentAsyncDraw,
    );
    assert_eq!(after_bg_class, ThreadSchedulingClass::Normal);
    if rustix::process::getuid().is_root() {
        assert_eq!(after_bg_nice, Ok(inherited_nice));
    } else {
        assert!(matches!(after_bg_nice, Ok(n) if n == inherited_nice || n == 19));
    }
    assert!(pool.flush_and_drain().is_ok());
}

#[test]
fn urgent_draws_prefer_untouched_front_workers_while_background_reuses_back_workers() {
    let (device, _) = MockDevice::new(true);
    let Some(two) = NonZeroUsize::new(2) else {
        panic!("expected 2");
    };
    let pool = match CompileWorkerPool::spawn_with_workers(device as Arc<dyn GraphicsDevice>, two) {
        Ok(p) => p,
        Err(err) => panic!("spawn_with_workers failed: {err}"),
    };
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );

    let probe_tid = |tag: u8, priority: CompilePriority| -> rustix::thread::Pid {
        let (tx, rx) = reply_channel();
        assert!(
            pool.enqueue(CompileJob {
                key: CompileKey::Pipeline(
                    PipelineCacheKind::Graphics,
                    ContentDigest::from_bytes([tag; 32]),
                ),
                pipeline_digest: None,
                priority,
                secondary_rank: 0,
                tertiary_rank: 0,
                tier2_key: None,
                counts_as_prewarm_pipeline: false,
                estimated_cost: None,
                work: Box::new(move || {
                    tx.send(rustix::thread::gettid());
                    None
                }),
            })
            .is_ok()
        );
        match rx.recv() {
            Ok(tid) => tid,
            Err(err) => panic!("tid probe failed: {err}"),
        }
    };

    let bg1 = probe_tid(0xF1, CompilePriority::ObservedPrewarm);
    let bg2 = probe_tid(0xF2, CompilePriority::PsoRegistrationWarm);
    let urgent1 = probe_tid(0xF3, CompilePriority::UrgentAsyncDraw);
    let urgent2 = probe_tid(0xF4, CompilePriority::UrgentAsyncDraw);
    assert_eq!(bg1, bg2);
    assert_eq!(urgent1, urgent2);
    assert_ne!(bg1, urgent1);
    assert!(pool.flush_and_drain().is_ok());
}

fn probe_urgent_tid_and_nice(
    pool: &CompileWorkerPool,
    tag: u8,
) -> (rustix::thread::Pid, Result<i32, rustix::io::Errno>) {
    let (tx, rx) = reply_channel();
    assert!(
        pool.enqueue(CompileJob {
            key: CompileKey::Pipeline(
                PipelineCacheKind::Graphics,
                ContentDigest::from_bytes([tag; 32]),
            ),
            pipeline_digest: None,
            priority: CompilePriority::UrgentAsyncDraw,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            estimated_cost: None,
            work: Box::new(move || {
                let tid = rustix::thread::gettid();
                tx.send((tid, rustix::process::getpriority_process(Some(tid))));
                None
            }),
        })
        .is_ok()
    );
    match rx.recv() {
        Ok(pair) => pair,
        Err(err) => panic!("urgent tid/nice probe failed: {err}"),
    }
}

#[test]
fn multi_worker_pool_reserves_worker_zero_at_inherited_nice_under_heavy_background_load() {
    let inherited_nice = match rustix::process::getpriority_process(None) {
        Ok(n) => n,
        Err(err) => panic!("getpriority_process failed: {err}"),
    };
    let (device, _) = MockDevice::new(true);
    let Some(three) = NonZeroUsize::new(3) else {
        panic!("expected 3");
    };
    let pool = match CompileWorkerPool::spawn_with_workers(device as Arc<dyn GraphicsDevice>, three)
    {
        Ok(p) => p,
        Err(err) => panic!("spawn_with_workers failed: {err}"),
    };
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 3 })
            .is_ok()
    );

    let (worker0_tid, initial_nice) = probe_urgent_tid_and_nice(&pool, 0x01);
    assert_eq!(initial_nice, Ok(inherited_nice));

    let bg_tids = ConsistentCell::new(Vec::<rustix::thread::Pid>::new());
    let mut batch = Vec::new();
    for tag in 0x10u8..0x30u8 {
        let log = bg_tids.clone();
        let priority = match tag % 4 {
            0 => CompilePriority::ObservedPrewarm,
            1 => CompilePriority::PsoRegistrationWarm,
            2 => CompilePriority::Tier2Optimize,
            _ => CompilePriority::SpeculativeGraphicsStageWarm,
        };
        batch.push(CompileJob {
            key: CompileKey::Pipeline(
                PipelineCacheKind::Compute,
                ContentDigest::from_bytes([tag; 32]),
            ),
            pipeline_digest: None,
            priority,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            estimated_cost: None,
            work: Box::new(move || {
                let tid = rustix::thread::gettid();
                log.modify(|cur| {
                    let mut next = cur.clone();
                    next.push(tid);
                    (next, ())
                });
                None
            }),
        });
    }
    assert!(pool.enqueue_batch(batch).is_ok());
    assert!(pool.flush_and_drain().is_ok());

    let observed_bg_tids = bg_tids.read();
    assert!(!observed_bg_tids.is_empty());
    assert!(
        !observed_bg_tids.contains(&worker0_tid),
        "worker 0 must never execute background jobs"
    );

    let (after_tid, after_nice) = probe_urgent_tid_and_nice(&pool, 0xFE);
    assert_eq!(after_tid, worker0_tid);
    assert_eq!(after_nice, Ok(inherited_nice));
    assert!(pool.flush_and_drain().is_ok());
}
