// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;

use uvr_actor::reply_channel;
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::cache::PipelineCacheKind;
use crate::tests_mock::MockDevice;
use crate::worker::{CompileJob, CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime};

fn run_nice_probe(
    pool: &CompileWorkerPool,
    kind: PipelineCacheKind,
    tag: u8,
    priority: CompilePriority,
) -> Result<i32, rustix::io::Errno> {
    let (tx, rx) = reply_channel();
    assert!(
        pool.enqueue(CompileJob {
            key: CompileKey::Pipeline(kind, ContentDigest::from_bytes([tag; 32])),
            priority,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            pso_warm_permit: None,
            work: Box::new(move || {
                let tid = rustix::thread::gettid();
                tx.send(rustix::process::getpriority_process(Some(tid)));
                None
            }),
        })
        .is_ok()
    );
    match rx.recv() {
        Ok(res) => res,
        Err(err) => panic!("nice probe reply failed: {err}"),
    }
}

#[test]
fn compile_worker_applies_per_job_os_scheduling_priority() {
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
        run_nice_probe(
            &pool,
            PipelineCacheKind::Graphics,
            0xE1,
            CompilePriority::UrgentAsyncDraw,
        ),
        Ok(0)
    );
    assert_eq!(
        run_nice_probe(
            &pool,
            PipelineCacheKind::Compute,
            0xE2,
            CompilePriority::ObservedPrewarm,
        ),
        Ok(19)
    );
    let after_bg = run_nice_probe(
        &pool,
        PipelineCacheKind::Graphics,
        0xE3,
        CompilePriority::UrgentAsyncDraw,
    );
    if rustix::process::getuid().is_root() {
        assert_eq!(after_bg, Ok(0));
    } else {
        assert!(matches!(after_bg, Ok(0 | 19)));
    }
    assert!(pool.flush_and_drain().is_ok());
}
