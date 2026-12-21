// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{GfxOperation, PipelineHandle, PipelineTimestampSample, RecordedGpuOp};

use crate::error::VulkanError;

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
    if valid_bits == 0 || !period_ns.is_finite() || period_ns <= 0.0 {
        return None;
    }
    let mask = if valid_bits >= u64::BITS {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let ticks = end.wrapping_sub(start) & mask;
    let bits = period_ns.to_bits();
    let exp_bits = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    let (mantissa, raw_shift): (u128, i32) = if exp_bits == 0 {
        if frac == 0 {
            return None;
        }
        (u128::from(frac), -149)
    } else {
        let exp = i32::try_from(exp_bits).ok()?;
        (u128::from(frac | (1u32 << 23)), exp - 150)
    };
    let scaled = u128::from(ticks).checked_mul(mantissa);
    let nanos = match scaled {
        Some(prod) if raw_shift >= 0 => {
            let shift = u32::try_from(raw_shift).ok()?;
            prod.checked_shl(shift)
                .and_then(|v| u64::try_from(v).ok())
                .unwrap_or(u64::MAX)
        }
        Some(prod) => {
            let shift = raw_shift.unsigned_abs();
            let shifted = if shift >= u128::BITS {
                0
            } else {
                prod >> shift
            };
            u64::try_from(shifted).unwrap_or(u64::MAX)
        }
        None => u64::MAX,
    };
    Some(nanos)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecordedTimestampSpan {
    handle: PipelineHandle,
    invocations: u64,
    start_query: u32,
    end_query: u32,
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

#[must_use]
pub fn count_pipeline_timestamp_spans(ops: &[RecordedGpuOp]) -> u32 {
    let mut bound_graphics: Option<PipelineHandle> = None;
    let mut bound_compute: Option<PipelineHandle> = None;
    let mut active_span: Option<PipelineHandle> = None;
    let mut spans = 0u32;

    for op in ops {
        match op {
            RecordedGpuOp::BindGraphicsPipeline(handle) => {
                if active_span.is_some() && active_span != Some(*handle) {
                    active_span = None;
                }
                bound_graphics = Some(*handle);
            }
            RecordedGpuOp::BindComputePipeline(handle) => {
                if active_span.is_some() && active_span != Some(*handle) {
                    active_span = None;
                }
                bound_compute = Some(*handle);
            }
            RecordedGpuOp::BeginRendering(_)
            | RecordedGpuOp::BeginRenderingSubresource(_)
            | RecordedGpuOp::EndRendering
            | RecordedGpuOp::MemoryBarrier(_) => {
                active_span = None;
            }
            other => {
                if let Some(kind) = invocation_kind(other) {
                    let bound = match kind {
                        OpInvocationKind::Graphics => bound_graphics,
                        OpInvocationKind::Compute => bound_compute,
                    };
                    if let Some(handle) = bound
                        && active_span != Some(handle)
                    {
                        spans = spans.saturating_add(1);
                        active_span = Some(handle);
                    }
                }
            }
        }
    }
    spans
}

pub struct SlotTimestamps {
    pool: vk::QueryPool,
    capacity: u32,
    spans: Vec<RecordedTimestampSpan>,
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
        // SAFETY: `device` is a live logical device and `info` specifies a non-zero timestamp pool.
        let new_pool = unsafe { device.create_query_pool(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
        if self.pool != vk::QueryPool::null() {
            // SAFETY: Caller only calls `prepare_for_batch` after the slot's previous submission completed.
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
        transfer_only: bool,
        ops: &[RecordedGpuOp],
    ) -> Result<TimestampRecorder<'_>, VulkanError> {
        self.spans.clear();
        if transfer_only || !config.is_supported() {
            return Ok(TimestampRecorder::disabled());
        }
        let span_count = count_pipeline_timestamp_spans(ops);
        let Some(needed_queries) = span_count.checked_mul(2) else {
            return Ok(TimestampRecorder::disabled());
        };
        if needed_queries == 0 {
            return Ok(TimestampRecorder::disabled());
        }
        self.ensure_capacity(device, needed_queries)?;
        // SAFETY: `cmd_buf` is recording outside any render pass and `self.pool` has at least `needed_queries` entries.
        unsafe { device.cmd_reset_query_pool(cmd_buf, self.pool, 0, needed_queries) };
        Ok(TimestampRecorder {
            active: Some(ActiveRecorder {
                pool: self.pool,
                capacity: needed_queries,
                next_query: 0,
                bound_graphics: None,
                bound_compute: None,
                current_span: None,
                spans: &mut self.spans,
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
        let mut raw = vec![0u64; count_usize.saturating_mul(2)];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
        // SAFETY: `self.pool` is valid, the slot's submission completed, and `raw` holds 2 `u64`s per query.
        let read_res = unsafe { device.get_query_pool_results(self.pool, 0, &mut raw, flags) };
        let spans = std::mem::take(&mut self.spans);
        if let Err(err) = read_res {
            if err != vk::Result::NOT_READY {
                eprintln!("uvr-gfx-vulkan: failed reading timestamp query results: {err}");
            }
            return;
        }
        let mut aggregated: BTreeMap<PipelineHandle, (u64, u64)> = BTreeMap::new();
        for span in spans {
            let Some(start_idx) = usize::try_from(span.start_query).ok().map(|i| i * 2) else {
                continue;
            };
            let Some(end_idx) = usize::try_from(span.end_query).ok().map(|i| i * 2) else {
                continue;
            };
            let (Some(&start_val), Some(&start_avail), Some(&end_val), Some(&end_avail)) = (
                raw.get(start_idx),
                raw.get(start_idx + 1),
                raw.get(end_idx),
                raw.get(end_idx + 1),
            ) else {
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

    pub fn destroy(&mut self, device: &ash::Device) {
        self.spans.clear();
        if self.pool != vk::QueryPool::null() {
            // SAFETY: Device is idle during shutdown before destroying query pools.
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

struct ActiveRecorder<'a> {
    pool: vk::QueryPool,
    capacity: u32,
    next_query: u32,
    bound_graphics: Option<PipelineHandle>,
    bound_compute: Option<PipelineHandle>,
    current_span: Option<ActiveSpan>,
    spans: &'a mut Vec<RecordedTimestampSpan>,
}

impl ActiveRecorder<'_> {
    fn close_span(&mut self, device: &ash::Device, cmd_buf: vk::CommandBuffer) {
        let Some(span) = self.current_span.take() else {
            return;
        };
        if self.next_query >= self.capacity {
            return;
        }
        let end_query = self.next_query;
        self.next_query = self.next_query.saturating_add(1);
        // SAFETY: `cmd_buf` is recording and `end_query` was reset within `self.pool`.
        unsafe {
            device.cmd_write_timestamp(
                cmd_buf,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                end_query,
            );
        }
        self.spans.push(RecordedTimestampSpan {
            handle: span.handle,
            invocations: span.invocations,
            start_query: span.start_query,
            end_query,
        });
    }

    fn begin_or_continue(
        &mut self,
        device: &ash::Device,
        cmd_buf: vk::CommandBuffer,
        handle: PipelineHandle,
    ) {
        if let Some(span) = self.current_span.as_mut() {
            if span.handle == handle {
                span.invocations = span.invocations.saturating_add(1);
                return;
            }
            self.close_span(device, cmd_buf);
        }
        let Some(end_needed) = self.next_query.checked_add(2) else {
            return;
        };
        if end_needed > self.capacity {
            return;
        }
        let start_query = self.next_query;
        self.next_query = self.next_query.saturating_add(1);
        // SAFETY: `cmd_buf` is recording and `start_query` was reset within `self.pool`.
        unsafe {
            device.cmd_write_timestamp(
                cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.pool,
                start_query,
            );
        }
        self.current_span = Some(ActiveSpan {
            handle,
            invocations: 1,
            start_query,
        });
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
        match op {
            RecordedGpuOp::BindGraphicsPipeline(handle) => {
                if rec
                    .current_span
                    .as_ref()
                    .is_some_and(|s| s.handle != *handle)
                {
                    rec.close_span(device, cmd_buf);
                }
                rec.bound_graphics = Some(*handle);
            }
            RecordedGpuOp::BindComputePipeline(handle) => {
                if rec
                    .current_span
                    .as_ref()
                    .is_some_and(|s| s.handle != *handle)
                {
                    rec.close_span(device, cmd_buf);
                }
                rec.bound_compute = Some(*handle);
            }
            RecordedGpuOp::BeginRendering(_)
            | RecordedGpuOp::BeginRenderingSubresource(_)
            | RecordedGpuOp::EndRendering
            | RecordedGpuOp::MemoryBarrier(_) => {
                rec.close_span(device, cmd_buf);
            }
            other => {
                if let Some(kind) = invocation_kind(other) {
                    let bound = match kind {
                        OpInvocationKind::Graphics => rec.bound_graphics,
                        OpInvocationKind::Compute => rec.bound_compute,
                    };
                    if let Some(handle) = bound {
                        rec.begin_or_continue(device, cmd_buf, handle);
                    }
                }
            }
        }
    }

    pub fn finish(&mut self, device: &ash::Device, cmd_buf: vk::CommandBuffer) {
        if let Some(rec) = self.active.as_mut() {
            rec.close_span(device, cmd_buf);
        }
    }
}

#[cfg(test)]
#[path = "command_timestamps_tests.rs"]
mod tests;
