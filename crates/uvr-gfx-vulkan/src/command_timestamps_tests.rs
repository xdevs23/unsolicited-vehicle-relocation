// SPDX-License-Identifier: MIT

use std::mem::size_of;
use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    BarrierStage, DispatchOp, DrawOp, MemoryBarrierOp, PipelineHandle, PipelineTimestampSample,
    QueueCapabilityFlags, QueueFamilyInfo, RecordedGpuOp, select_primary_graphics_queue_family,
};

use super::{
    RecordedTimestampSpan, SlotTimestamps, TIMESTAMP_WRITE_STAGE, TimestampQueryConfig,
    TimestampQueryPlan, aggregate_timestamp_results, compute_timestamp_delta_ns,
    count_pipeline_timestamp_spans, planned_batch_timestamp_queries,
};
use crate::probe::select_queue_families;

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

#[test]
fn aggregates_two_u64_stride_query_results_and_skips_unavailable_spans() {
    assert_eq!(size_of::<[u64; 2]>(), 16);
    assert_eq!(
        TIMESTAMP_WRITE_STAGE,
        vk::PipelineStageFlags::BOTTOM_OF_PIPE
    );
    let config = TimestampQueryConfig {
        valid_bits: 36,
        period_ns: 2.0,
    };
    let spans = vec![
        RecordedTimestampSpan {
            handle: pipe(1),
            invocations: 2,
            start_query: 0,
            end_query: 1,
        },
        RecordedTimestampSpan {
            handle: pipe(2),
            invocations: 1,
            start_query: 2,
            end_query: 3,
        },
        RecordedTimestampSpan {
            handle: pipe(1),
            invocations: 3,
            start_query: 4,
            end_query: 5,
        },
        RecordedTimestampSpan {
            handle: pipe(3),
            invocations: 1,
            start_query: 6,
            end_query: 7,
        },
    ];
    let raw: Vec<[u64; 2]> = vec![
        [100, 1],
        [250, 1],
        [300, 1],
        [450, 0],
        [500, 1],
        [600, 1],
        [(1u64 << 36) - 10, 1],
        [30, 1],
    ];
    assert_eq!(raw.len(), 8);
    let mut out = Vec::new();
    aggregate_timestamp_results(&spans, &raw, config, &mut out);
    assert_eq!(
        out,
        vec![
            PipelineTimestampSample {
                handle: pipe(1),
                gpu_duration_ns: 500,
                invocation_count: 5,
            },
            PipelineTimestampSample {
                handle: pipe(3),
                gpu_duration_ns: 80,
                invocation_count: 1,
            },
        ]
    );
}

#[test]
fn disabled_timestamps_and_reset_on_failure_produce_zero_queries_and_samples() {
    let config = TimestampQueryConfig {
        valid_bits: 36,
        period_ns: 1.0,
    };
    let ops = vec![
        RecordedGpuOp::BindGraphicsPipeline(pipe(1)),
        RecordedGpuOp::Draw(DrawOp {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }),
    ];
    assert_eq!(
        planned_batch_timestamp_queries(config, false, false, &ops),
        None
    );
    assert_eq!(
        planned_batch_timestamp_queries(config, true, true, &ops),
        None
    );
    assert_eq!(
        planned_batch_timestamp_queries(TimestampQueryConfig::unsupported(), true, false, &ops),
        None
    );
    assert_eq!(
        planned_batch_timestamp_queries(config, true, false, &ops),
        Some(2)
    );

    let mut slot = SlotTimestamps::new();
    slot.spans.push(RecordedTimestampSpan {
        handle: pipe(1),
        invocations: 1,
        start_query: 0,
        end_query: 1,
    });
    assert!(slot.has_recorded_spans());
    slot.reset_recorded();
    assert!(!slot.has_recorded_spans());
}

#[test]
fn primary_graphics_queue_family_aligns_device_and_capability_timestamp_checks() {
    let families = vec![
        QueueFamilyInfo {
            family_index: 0,
            capabilities: QueueCapabilityFlags::GRAPHICS
                | QueueCapabilityFlags::COMPUTE
                | QueueCapabilityFlags::TRANSFER,
            queue_count: 1,
            timestamp_valid_bits: 0,
            min_image_transfer_granularity: [1, 1, 1],
        },
        QueueFamilyInfo {
            family_index: 1,
            capabilities: QueueCapabilityFlags::COMPUTE | QueueCapabilityFlags::TRANSFER,
            queue_count: 1,
            timestamp_valid_bits: 36,
            min_image_transfer_granularity: [1, 1, 1],
        },
    ];
    let Some(selected) = select_queue_families(&families) else {
        panic!("expected graphics queue selection");
    };
    let Some(primary) = select_primary_graphics_queue_family(&families) else {
        panic!("expected primary graphics family");
    };
    assert_eq!(primary.family_index, selected.graphics);
    assert_eq!(primary.timestamp_valid_bits, 0);
}

#[test]
fn timestamp_query_plan_orders_indices_monotonically_and_respects_capacity() {
    let draw = RecordedGpuOp::Draw(DrawOp {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    let ops = [
        RecordedGpuOp::BindGraphicsPipeline(pipe(1)),
        draw.clone(),
        draw.clone(),
        RecordedGpuOp::BindGraphicsPipeline(pipe(2)),
        draw.clone(),
        RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::Graphics,
            dst_stage: BarrierStage::Graphics,
        }),
        RecordedGpuOp::BindGraphicsPipeline(pipe(3)),
        draw,
    ];

    let mut spans = Vec::new();
    let mut plan = TimestampQueryPlan::new(4, &mut spans);
    let mut emitted_queries = Vec::new();
    for op in &ops {
        let (close, start) = plan.before_op(op);
        if let Some(q) = close {
            emitted_queries.push(q);
        }
        if let Some(q) = start {
            emitted_queries.push(q);
        }
    }
    if let Some(q) = plan.finish() {
        emitted_queries.push(q);
    }

    assert_eq!(emitted_queries, vec![0, 1, 2, 3]);
    assert_eq!(
        spans,
        vec![
            RecordedTimestampSpan {
                handle: pipe(1),
                invocations: 2,
                start_query: 0,
                end_query: 1,
            },
            RecordedTimestampSpan {
                handle: pipe(2),
                invocations: 1,
                start_query: 2,
                end_query: 3,
            },
        ]
    );
}

#[test]
fn timestamp_query_plan_closes_previous_span_before_starting_next_on_direct_switch() {
    let draw = RecordedGpuOp::Draw(DrawOp {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    let mut spans = Vec::new();
    let mut plan = TimestampQueryPlan::new(4, &mut spans);
    assert_eq!(
        plan.before_op(&RecordedGpuOp::BindGraphicsPipeline(pipe(10))),
        (None, None)
    );
    assert_eq!(plan.before_op(&draw), (None, Some(0)));
    assert_eq!(plan.before_op(&draw), (None, None));
    assert_eq!(
        plan.before_op(&RecordedGpuOp::BindGraphicsPipeline(pipe(20))),
        (Some(1), None)
    );
    assert_eq!(plan.before_op(&draw), (None, Some(2)));
    assert_eq!(plan.finish(), Some(3));
    assert_eq!(spans[0].start_query, 0);
    assert_eq!(spans[0].end_query, 1);
    assert_eq!(spans[1].start_query, 2);
    assert_eq!(spans[1].end_query, 3);
}
