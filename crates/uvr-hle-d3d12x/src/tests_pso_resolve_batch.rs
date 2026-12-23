// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::atomic::AtomicU32;

use uvr_gfx_core::{PipelineKind, PrimitiveTopology};

use super::PipelineJobBatch;
use crate::state::D3D12XInner;
use crate::tests_pso_metrics::fixtures::{StubResolver, make_job};

#[test]
fn unresolved_compiles_are_ordered_by_decoded_cost_and_resolved_jobs_last() {
    let compute = |cost: u8, already_resolved| {
        make_job(
            PipelineKind::Compute,
            [cost, 0, 0, 0],
            true,
            already_resolved,
            PrimitiveTopology::Undefined,
        )
    };
    let jobs = [
        compute(3, false),
        compute(200, true),
        compute(90, false),
        compute(41, false),
    ];
    let inner = D3D12XInner::new();
    let resolver = StubResolver::with_cost_from_digest();
    let batch = PipelineJobBatch {
        inner: &inner,
        resolver: &resolver,
        jobs: &jobs,
        track_activity: false,
        batch_total: 0,
        next_batch_index: &AtomicU32::new(0),
    };
    let mut order = vec![0, 1, 2, 3];
    batch.sort_longest_first(&mut order, NonZeroUsize::MIN);
    assert_eq!(order, [2, 3, 0, 1]);
}

#[test]
fn lone_sync_compile_still_populates_cost_estimate() {
    let jobs = [make_job(
        PipelineKind::Compute,
        [77, 0, 0, 0],
        true,
        false,
        PrimitiveTopology::Undefined,
    )];
    let inner = D3D12XInner::new();
    let resolver = StubResolver::with_cost_from_digest();
    let batch = PipelineJobBatch {
        inner: &inner,
        resolver: &resolver,
        jobs: &jobs,
        track_activity: false,
        batch_total: 0,
        next_batch_index: &AtomicU32::new(0),
    };
    let outcomes = super::run_pipeline_jobs(&batch, vec![0], 1);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(
        resolver
            .estimated_cost_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
}
