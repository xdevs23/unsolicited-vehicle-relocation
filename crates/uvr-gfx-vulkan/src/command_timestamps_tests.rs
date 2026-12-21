// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BarrierStage, DispatchOp, DrawOp, MemoryBarrierOp, PipelineHandle, RecordedGpuOp,
};

use super::{compute_timestamp_delta_ns, count_pipeline_timestamp_spans};

fn pipe(id: u64) -> PipelineHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("non-zero pipeline handle required");
    };
    PipelineHandle::new(nz)
}

#[test]
fn computes_timestamp_delta_across_wraparound_and_fractional_periods() {
    assert_eq!(compute_timestamp_delta_ns(100, 350, 64, 1.0), Some(250));
    assert_eq!(compute_timestamp_delta_ns(10, 20, 36, 40.0), Some(400));
    assert_eq!(
        compute_timestamp_delta_ns((1u64 << 36) - 5, 15, 36, 2.0),
        Some(40)
    );
    assert_eq!(
        compute_timestamp_delta_ns(0, 12, 64, 83.333_336),
        Some(1000)
    );
    assert_eq!(compute_timestamp_delta_ns(0, 100, 0, 1.0), None);
    assert_eq!(compute_timestamp_delta_ns(0, 100, 64, 0.0), None);
    assert_eq!(compute_timestamp_delta_ns(0, 100, 64, f32::NAN), None);
}

#[test]
fn counts_contiguous_pipeline_spans_without_overcounting_consecutive_draws() {
    let draw = RecordedGpuOp::Draw(DrawOp {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    let dispatch = RecordedGpuOp::Dispatch(DispatchOp {
        group_x: 1,
        group_y: 1,
        group_z: 1,
    });
    let ops = vec![
        RecordedGpuOp::BindGraphicsPipeline(pipe(1)),
        draw.clone(),
        draw.clone(),
        RecordedGpuOp::BindGraphicsPipeline(pipe(2)),
        draw,
        RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::Graphics,
            dst_stage: BarrierStage::Compute,
        }),
        RecordedGpuOp::BindComputePipeline(pipe(3)),
        dispatch.clone(),
        dispatch,
    ];
    assert_eq!(count_pipeline_timestamp_spans(&ops), 3);
}
