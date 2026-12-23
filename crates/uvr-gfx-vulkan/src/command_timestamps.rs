// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    GfxOperation, PipelineHandle, PipelineTimestampSample, RecordedGpuOp, scale_timestamp_ticks_ns,
};

use crate::error::VulkanError;

pub(crate) const TIMESTAMP_WRITE_STAGE: vk::PipelineStageFlags =
    vk::PipelineStageFlags::BOTTOM_OF_PIPE;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimestampQueryConfig {
    pub valid_bits: u32,
    pub period_ns: f32,
}

impl TimestampQueryConfig {
    #[must_use]
    pub const fn unsupported() -> Self {
        Self {
            valid_bits: 0,
            period_ns: 0.0,
        }
    }

    #[must_use]
    pub fn is_supported(self) -> bool {
        self.valid_bits > 0 && self.period_ns.is_finite() && self.period_ns > 0.0
    }
}

#[must_use]
pub fn compute_timestamp_delta_ns(
    start: u64,
    end: u64,
    valid_bits: u32,
    period_ns: f32,
) -> Option<u64> {
    if valid_bits == 0 {
        return None;
    }
    let mask = if valid_bits >= u64::BITS {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let ticks = end.wrapping_sub(start) & mask;
    scale_timestamp_ticks_ns(ticks, period_ns)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecordedTimestampSpan {
    pub(crate) handle: PipelineHandle,
    pub(crate) invocations: u64,
    pub(crate) start_query: u32,
    pub(crate) end_query: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpInvocationKind {
    Graphics,
    Compute,
}

const fn invocation_kind(op: &RecordedGpuOp) -> Option<OpInvocationKind> {
    match op {
        RecordedGpuOp::Draw(_)
        | RecordedGpuOp::DrawIndexed(_)
        | RecordedGpuOp::DrawIndirect(_)
        | RecordedGpuOp::DrawIndexedIndirect(_)
        | RecordedGpuOp::DrawMeshTasks(_)
        | RecordedGpuOp::DrawMeshTasksIndirect(_) => Some(OpInvocationKind::Graphics),
        RecordedGpuOp::Dispatch(_) | RecordedGpuOp::DispatchIndirect(_) => {
            Some(OpInvocationKind::Compute)
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpanAction {
    None,
    Close,
    Continue,
    Start {
        close_previous: bool,
        handle: PipelineHandle,
    },
}

#[derive(Default)]
struct SpanTracker {
    bound_graphics: Option<PipelineHandle>,
    bound_compute: Option<PipelineHandle>,
    active_handle: Option<PipelineHandle>,
}

impl SpanTracker {
    fn step(&mut self, op: &RecordedGpuOp) -> SpanAction {
        match op {
            RecordedGpuOp::BindGraphicsPipeline(handle) => {
                self.bound_graphics = Some(*handle);
                if self.active_handle.is_some_and(|active| active != *handle) {
                    self.active_handle = None;
                    SpanAction::Close
                } else {
                    SpanAction::None
                }
            }
            RecordedGpuOp::BindComputePipeline(handle) => {
                self.bound_compute = Some(*handle);
                if self.active_handle.is_some_and(|active| active != *handle) {
                    self.active_handle = None;
                    SpanAction::Close
                } else {
                    SpanAction::None
                }
            }
            RecordedGpuOp::BeginRendering(_)
            | RecordedGpuOp::BeginRenderingSubresource(_)
            | RecordedGpuOp::EndRendering
            | RecordedGpuOp::ExportImage(_)
            | RecordedGpuOp::MemoryBarrier(_) => {
                if self.active_handle.take().is_some() {
                    SpanAction::Close
                } else {
                    SpanAction::None
                }
            }
            other => {
                let Some(kind) = invocation_kind(other) else {
                    return SpanAction::None;
                };
                let bound = match kind {
                    OpInvocationKind::Graphics => self.bound_graphics,
                    OpInvocationKind::Compute => self.bound_compute,
                };
                let Some(handle) = bound else {
                    return SpanAction::None;
                };
                if self.active_handle == Some(handle) {
                    SpanAction::Continue
                } else {
                    let close_previous = self.active_handle.replace(handle).is_some();
                    SpanAction::Start {
                        close_previous,
                        handle,
                    }
                }
            }
        }
    }

    fn finish(&mut self) -> bool {
        self.active_handle.take().is_some()
    }
}

#[must_use]
pub fn count_pipeline_timestamp_spans(ops: &[RecordedGpuOp]) -> u32 {
    let mut tracker = SpanTracker::default();
    let mut spans = 0u32;
    for op in ops {
        if matches!(tracker.step(op), SpanAction::Start { .. }) {
            spans = spans.saturating_add(1);
        }
    }
    spans
}

pub(crate) fn aggregate_timestamp_results(
    spans: &[RecordedTimestampSpan],
    raw: &[[u64; 2]],
    config: TimestampQueryConfig,
    out: &mut Vec<PipelineTimestampSample>,
) {
    let mut aggregated: BTreeMap<PipelineHandle, (u64, u64)> = BTreeMap::new();
    for &span in spans {
        let Some(start_idx) = usize::try_from(span.start_query).ok() else {
            continue;
        };
        let Some(end_idx) = usize::try_from(span.end_query).ok() else {
            continue;
        };
        let (Some(&[start_val, start_avail]), Some(&[end_val, end_avail])) =
            (raw.get(start_idx), raw.get(end_idx))
        else {
            continue;
        };
        if start_avail == 0 || end_avail == 0 {
            continue;
        }
        if let Some(delta_ns) =
            compute_timestamp_delta_ns(start_val, end_val, config.valid_bits, config.period_ns)
        {
            let entry = aggregated.entry(span.handle).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(delta_ns);
            entry.1 = entry.1.saturating_add(span.invocations);
        }
    }
    for (handle, (gpu_duration_ns, invocation_count)) in aggregated {
        out.push(PipelineTimestampSample {
            handle,
            gpu_duration_ns,
            invocation_count,
        });
    }
}

pub(crate) fn planned_batch_timestamp_queries(
    config: TimestampQueryConfig,
    record_timestamps: bool,
    transfer_only: bool,
    ops: &[RecordedGpuOp],
) -> Option<u32> {
    if !record_timestamps || transfer_only || !config.is_supported() {
        return None;
    }
    let span_count = count_pipeline_timestamp_spans(ops);
    let needed = span_count.checked_mul(2)?;
    (needed > 0).then_some(needed)
}

pub struct SlotTimestamps {
    pool: vk::QueryPool,
    capacity: u32,
    pub(crate) spans: Vec<RecordedTimestampSpan>,
}

impl SlotTimestamps {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pool: vk::QueryPool::null(),
            capacity: 0,
            spans: Vec::new(),
        }
    }

    #[must_use]
    pub const fn has_recorded_spans(&self) -> bool {
        !self.spans.is_empty()
    }

    pub fn reset_recorded(&mut self) {
        self.spans.clear();
    }

    fn ensure_capacity(
        &mut self,
        device: &ash::Device,
        needed_queries: u32,
    ) -> Result<(), VulkanError> {
        if needed_queries <= self.capacity && self.pool != vk::QueryPool::null() {
            return Ok(());
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(needed_queries);
        // SAFETY: Unavoidable Vulkan FFI (`vkCreateQueryPool`) via `ash::Device` with no safe wrapper. `device` is a live logical device and `info` specifies `QueryType::TIMESTAMP` with a checked non-zero `query_count`.
        let new_pool = unsafe { device.create_query_pool(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
        if self.pool != vk::QueryPool::null() {
            // SAFETY: Unavoidable Vulkan FFI (`vkDestroyQueryPool`) via `ash::Device` with no safe wrapper. `self.pool` is non-null, belongs to `device`, and the caller only invokes `prepare_for_batch` after the slot's previous GPU submission completed.
            unsafe { device.destroy_query_pool(self.pool, None) };
        }
        self.pool = new_pool;
        self.capacity = needed_queries;
        Ok(())
    }

    pub fn prepare_for_batch(
        &mut self,
        device: &ash::Device,
        cmd_buf: vk::CommandBuffer,
        config: TimestampQueryConfig,
        record_timestamps: bool,
        transfer_only: bool,
        ops: &[RecordedGpuOp],
    ) -> Result<TimestampRecorder<'_>, VulkanError> {
        self.spans.clear();
        let Some(needed_queries) =
            planned_batch_timestamp_queries(config, record_timestamps, transfer_only, ops)
        else {
            return Ok(TimestampRecorder::disabled());
        };
        self.ensure_capacity(device, needed_queries)?;
        // SAFETY: Unavoidable Vulkan FFI (`vkCmdResetQueryPool`) via `ash::Device` with no safe wrapper. `cmd_buf` is recording outside any render pass, `self.pool` belongs to `device`, and `ensure_capacity` guaranteed `self.capacity >= needed_queries`.
        unsafe { device.cmd_reset_query_pool(cmd_buf, self.pool, 0, needed_queries) };
        Ok(TimestampRecorder {
            active: Some(ActiveRecorder {
                pool: self.pool,
                plan: TimestampQueryPlan::new(needed_queries, &mut self.spans),
            }),
        })
    }

    pub fn harvest_completed(
        &mut self,
        device: &ash::Device,
        config: TimestampQueryConfig,
        out: &mut Vec<PipelineTimestampSample>,
    ) {
        if self.spans.is_empty() || self.pool == vk::QueryPool::null() || !config.is_supported() {
            self.spans.clear();
            return;
        }
        let Some(query_count) = self.spans.last().and_then(|s| s.end_query.checked_add(1)) else {
            self.spans.clear();
            return;
        };
        let Ok(count_usize) = usize::try_from(query_count) else {
            self.spans.clear();
            return;
        };
        let mut raw: Vec<[u64; 2]> = vec![[0u64; 2]; count_usize];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
        // SAFETY: Unavoidable Vulkan FFI (`vkGetQueryPoolResults`) via `ash::Device` with no safe wrapper. `self.pool` is non-null with at least `count_usize` queries, the slot's submission completed, `query_count` was checked via `checked_add(1)` and `usize::try_from`, and each `[u64; 2]` element holds one 64-bit timestamp plus one 64-bit availability word matching `ash`'s stride of `size_of::<[u64; 2]>()`.
        let read_res = unsafe { device.get_query_pool_results(self.pool, 0, &mut raw, flags) };
        let spans = std::mem::take(&mut self.spans);
        if let Err(err) = read_res {
            if err != vk::Result::NOT_READY {
                eprintln!("uvr-gfx-vulkan: failed reading timestamp query results: {err}");
            }
            return;
        }
        aggregate_timestamp_results(&spans, &raw, config, out);
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.spans.clear();
        if self.pool != vk::QueryPool::null() {
            // SAFETY: Unavoidable Vulkan FFI (`vkDestroyQueryPool`) via `ash::Device` with no safe wrapper. `self.pool` is non-null, belongs to `device`, and the device is idle during shutdown so no command buffer references the pool.
            unsafe { device.destroy_query_pool(self.pool, None) };
            self.pool = vk::QueryPool::null();
            self.capacity = 0;
        }
    }
}

struct ActiveSpan {
    handle: PipelineHandle,
    invocations: u64,
    start_query: u32,
}

pub(crate) struct TimestampQueryPlan<'a> {
    capacity: u32,
    next_query: u32,
    tracker: SpanTracker,
    current_span: Option<ActiveSpan>,
    spans: &'a mut Vec<RecordedTimestampSpan>,
}

impl<'a> TimestampQueryPlan<'a> {
    pub(crate) fn new(capacity: u32, spans: &'a mut Vec<RecordedTimestampSpan>) -> Self {
        Self {
            capacity,
            next_query: 0,
            tracker: SpanTracker::default(),
            current_span: None,
            spans,
        }
    }

    fn close_span(&mut self) -> Option<u32> {
        let span = self.current_span.take()?;
        if self.next_query >= self.capacity {
            return None;
        }
        let end_query = self.next_query;
        self.next_query = self.next_query.saturating_add(1);
        self.spans.push(RecordedTimestampSpan {
            handle: span.handle,
            invocations: span.invocations,
            start_query: span.start_query,
            end_query,
        });
        Some(end_query)
    }

    fn start_span(&mut self, handle: PipelineHandle) -> Option<u32> {
        let end_needed = self.next_query.checked_add(2)?;
        if end_needed > self.capacity {
            return None;
        }
        let start_query = self.next_query;
        self.next_query = self.next_query.saturating_add(1);
        self.current_span = Some(ActiveSpan {
            handle,
            invocations: 1,
            start_query,
        });
        Some(start_query)
    }

    pub(crate) fn before_op(&mut self, op: &RecordedGpuOp) -> (Option<u32>, Option<u32>) {
        match self.tracker.step(op) {
            SpanAction::None => (None, None),
            SpanAction::Close => (self.close_span(), None),
            SpanAction::Continue => {
                if let Some(span) = self.current_span.as_mut() {
                    span.invocations = span.invocations.saturating_add(1);
                }
                (None, None)
            }
            SpanAction::Start {
                close_previous,
                handle,
            } => {
                let close = close_previous.then(|| self.close_span()).flatten();
                let start = self.start_span(handle);
                (close, start)
            }
        }
    }

    pub(crate) fn finish(&mut self) -> Option<u32> {
        self.tracker.finish().then(|| self.close_span()).flatten()
    }
}

struct ActiveRecorder<'a> {
    pool: vk::QueryPool,
    plan: TimestampQueryPlan<'a>,
}

impl ActiveRecorder<'_> {
    fn write_query(&self, device: &ash::Device, cmd_buf: vk::CommandBuffer, query: u32) {
        // SAFETY: Unavoidable Vulkan FFI (`vkCmdWriteTimestamp`) via `ash::Device` with no safe wrapper. `cmd_buf` is recording, `self.pool` belongs to `device`, and `TimestampQueryPlan` checked `query` lies within `[0, capacity)`.
        unsafe {
            device.cmd_write_timestamp(cmd_buf, TIMESTAMP_WRITE_STAGE, self.pool, query);
        }
    }
}

pub struct TimestampRecorder<'a> {
    active: Option<ActiveRecorder<'a>>,
}

impl TimestampRecorder<'_> {
    #[must_use]
    pub const fn disabled() -> Self {
        Self { active: None }
    }

    pub fn before_op(
        &mut self,
        device: &ash::Device,
        cmd_buf: vk::CommandBuffer,
        op: &RecordedGpuOp,
    ) {
        let Some(rec) = self.active.as_mut() else {
            return;
        };
        let (close, start) = rec.plan.before_op(op);
        if let Some(end_query) = close {
            rec.write_query(device, cmd_buf, end_query);
        }
        if let Some(start_query) = start {
            rec.write_query(device, cmd_buf, start_query);
        }
    }

    pub fn finish(&mut self, device: &ash::Device, cmd_buf: vk::CommandBuffer) {
        if let Some(rec) = self.active.as_mut()
            && let Some(end_query) = rec.plan.finish()
        {
            rec.write_query(device, cmd_buf, end_query);
        }
    }
}

#[cfg(test)]
#[path = "command_timestamps_tests.rs"]
mod tests;
