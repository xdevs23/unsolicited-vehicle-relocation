// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use uvr_gfx_core::{GfxOperation, SubmissionTiming, scale_timestamp_ticks_ns};

use crate::command_timestamps::TimestampQueryConfig;
use crate::error::VulkanError;

const NANOS_PER_MICRO: u64 = 1_000;
const BUSY_START_QUERY: u32 = 0;
const BUSY_END_QUERY: u32 = 1;
const BUSY_QUERY_COUNT: u32 = 2;

#[derive(Default)]
struct NanosCounter(AtomicU64);

impl NanosCounter {
    fn add(&self, nanos: u64) {
        let earlier = self.0.fetch_add(nanos, Ordering::Relaxed);
        debug_assert!(earlier <= u64::MAX - nanos);
    }

    fn take_whole_micros(&self) -> u64 {
        let nanos = self.0.swap(0, Ordering::Relaxed);
        self.add(nanos % NANOS_PER_MICRO);
        nanos / NANOS_PER_MICRO
    }
}

#[derive(Default)]
pub(crate) struct SubmissionTimingCounters {
    command_slot_wait: NanosCounter,
    gpu_busy: NanosCounter,
}

impl SubmissionTimingCounters {
    pub(crate) fn add_command_slot_wait(&self, waited: Duration) {
        self.command_slot_wait
            .add(u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX));
    }

    fn add_gpu_busy_nanos(&self, nanos: u64) {
        self.gpu_busy.add(nanos);
    }

    pub(crate) fn take(&self) -> SubmissionTiming {
        SubmissionTiming {
            command_slot_wait_us: self.command_slot_wait.take_whole_micros(),
            gpu_busy_us: self.gpu_busy.take_whole_micros(),
        }
    }
}

pub(crate) struct QueueBusyClock {
    config: TimestampQueryConfig,
    busy_until: Option<u64>,
    last_observed_at: Option<Instant>,
}

impl QueueBusyClock {
    pub(crate) const fn new(config: TimestampQueryConfig) -> Self {
        Self {
            config,
            busy_until: None,
            last_observed_at: None,
        }
    }

    fn half_wrap_period(&self) -> Option<Duration> {
        if self.config.valid_bits == 0 || self.config.valid_bits > u64::BITS {
            return None;
        }
        let half_ticks = 1u64 << (self.config.valid_bits - 1);
        scale_timestamp_ticks_ns(half_ticks, self.config.period_ns).map(Duration::from_nanos)
    }

    fn ticks_between(&self, earlier: u64, later: u64) -> u64 {
        let unused_bits = u64::BITS.saturating_sub(self.config.valid_bits);
        let mask = u64::MAX.checked_shr(unused_bits).unwrap_or(0);
        later.wrapping_sub(earlier) & mask
    }

    fn advance(&mut self, start: u64, end: u64) -> u64 {
        self.advance_at(start, end, Instant::now())
    }

    fn advance_at(&mut self, start: u64, end: u64, observed_at: Instant) -> u64 {
        if let (Some(prev), Some(half_wrap)) = (self.last_observed_at, self.half_wrap_period())
            && observed_at.saturating_duration_since(prev) >= half_wrap
        {
            self.busy_until = None;
        }
        let span = self.ticks_between(start, end);
        let overlap = self.busy_until.map_or(0, |busy_until| {
            let ahead_of_start = self.ticks_between(start, busy_until);
            let behind_start = self.ticks_between(busy_until, start);
            if ahead_of_start < behind_start {
                ahead_of_start
            } else {
                0
            }
        });
        if overlap >= span {
            return 0;
        }
        self.busy_until = Some(end);
        self.last_observed_at = Some(observed_at);
        scale_timestamp_ticks_ns(span - overlap, self.config.period_ns).unwrap_or(0)
    }
}

pub(crate) struct SlotBusyQueries {
    pool: vk::QueryPool,
}

impl SlotBusyQueries {
    pub(crate) fn new(
        device: &ash::Device,
        config: TimestampQueryConfig,
    ) -> Result<Self, VulkanError> {
        if !config.is_supported() {
            return Ok(Self {
                pool: vk::QueryPool::null(),
            });
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(BUSY_QUERY_COUNT);
        // SAFETY: Vulkan FFI (`vkCreateQueryPool`) is unavoidable via `ash::Device`; `device` is live and `info` borrows nothing.
        let pool = unsafe { device.create_query_pool(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;
        Ok(Self { pool })
    }

    fn is_active(&self) -> bool {
        self.pool != vk::QueryPool::null()
    }

    pub(crate) fn record_start(&self, device: &ash::Device, cmd_buf: vk::CommandBuffer) {
        if !self.is_active() {
            return;
        }
        // SAFETY: Vulkan FFI is unavoidable via `ash::Device`; `cmd_buf` is recording outside any render pass on a timestamp-capable queue family, and the slot's previous submission completed, so its queries may be reset.
        unsafe {
            device.cmd_reset_query_pool(cmd_buf, self.pool, BUSY_START_QUERY, BUSY_QUERY_COUNT);
            device.cmd_write_timestamp(
                cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.pool,
                BUSY_START_QUERY,
            );
        }
    }

    pub(crate) fn record_end(&self, device: &ash::Device, cmd_buf: vk::CommandBuffer) {
        if !self.is_active() {
            return;
        }
        // SAFETY: Vulkan FFI is unavoidable via `ash::Device`; `cmd_buf` is recording outside any render pass and `record_start` reset this query earlier in the same command buffer.
        unsafe {
            device.cmd_write_timestamp(
                cmd_buf,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                BUSY_END_QUERY,
            );
        }
    }

    pub(crate) fn harvest_completed(
        &self,
        device: &ash::Device,
        clock: &mut QueueBusyClock,
        counters: &SubmissionTimingCounters,
    ) {
        if !self.is_active() {
            return;
        }
        let mut raw = [0u64; 2];
        // SAFETY: Vulkan FFI (`vkGetQueryPoolResults`) is unavoidable via `ash::Device`; the pool holds exactly two queries, each read into one 64-bit element, and the submission that wrote them completed.
        let read = unsafe {
            device.get_query_pool_results(
                self.pool,
                BUSY_START_QUERY,
                &mut raw,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        match read {
            Ok(()) => counters.add_gpu_busy_nanos(clock.advance(raw[0], raw[1])),
            Err(err) => eprintln!("uvr-gfx-vulkan: failed reading GPU busy timestamps: {err}"),
        }
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        if self.is_active() {
            // SAFETY: Vulkan FFI (`vkDestroyQueryPool`) is unavoidable via `ash::Device`; the pool belongs to `device` and no submission that uses it is pending.
            unsafe { device.destroy_query_pool(self.pool, None) };
            self.pool = vk::QueryPool::null();
        }
    }
}

#[cfg(test)]
#[path = "submission_timing_tests.rs"]
mod tests;
