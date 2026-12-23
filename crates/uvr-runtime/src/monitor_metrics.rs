// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::Serialize;
use uvr_runtime_core::{DxMetricKind, IoMetricKind, MissingApiKind, ShaderCompileActivity};

use crate::guest_clock::GuestClockTotals;
use crate::monitor_audio::AudioTotals;
use crate::monitor_submit::{SubmitCounters, SubmitTotals};
use crate::monitor_uma::{UmaCounters, UmaTotals};

#[derive(Debug, Clone, Copy)]
pub(crate) struct ActiveShaderCompile {
    pub(crate) activity: ShaderCompileActivity,
    pub(crate) started_at: Instant,
}

#[repr(align(64))]
#[derive(Default)]
pub(crate) struct DxCounters {
    present: AtomicU64,
    submit: AtomicU64,
    draw: AtomicU64,
    draw_indexed: AtomicU64,
    dispatch: AtomicU64,
    dispatch_mesh: AtomicU64,
    execute_indirect: AtomicU64,
    copy_texture: AtomicU64,
    copy_buffer: AtomicU64,
    clear: AtomicU64,
    create_pso: AtomicU64,
    create_resource: AtomicU64,
    page_mapping_batch: AtomicU64,
    uma_upload: AtomicU64,
    uma_upload_bytes: AtomicU64,
    shader_compiled: AtomicU64,
    shader_cache_hit: AtomicU64,
    shader_failed: AtomicU64,
    shader_compiling: AtomicU64,
    gpu_work_inflight: AtomicU64,
    deferred_draw: AtomicU64,
    trace_dropped: AtomicU64,
    uma: UmaCounters,
    submit_profile: SubmitCounters,
}

pub(crate) fn add_counter(counter: &AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let prev = counter.fetch_add(delta, Ordering::Relaxed);
    if prev > u64::MAX - delta {
        counter.store(u64::MAX, Ordering::Relaxed);
    }
}

fn sub_saturating(counter: &AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            break;
        }
        let next = cur.saturating_sub(delta);
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

impl DxCounters {
    pub(crate) fn record(&self, kind: DxMetricKind, count: u64) {
        let counter = match kind {
            DxMetricKind::Present => &self.present,
            DxMetricKind::Submit => &self.submit,
            DxMetricKind::Draw => &self.draw,
            DxMetricKind::DrawIndexed => &self.draw_indexed,
            DxMetricKind::Dispatch => &self.dispatch,
            DxMetricKind::DispatchMesh => &self.dispatch_mesh,
            DxMetricKind::ExecuteIndirect => &self.execute_indirect,
            DxMetricKind::CopyTexture => &self.copy_texture,
            DxMetricKind::CopyBuffer => &self.copy_buffer,
            DxMetricKind::Clear => &self.clear,
            DxMetricKind::CreatePso => &self.create_pso,
            DxMetricKind::CreateResource => &self.create_resource,
            DxMetricKind::PageMappingBatch => &self.page_mapping_batch,
            DxMetricKind::UmaUpload => &self.uma_upload,
            DxMetricKind::UmaUploadBytes => &self.uma_upload_bytes,
            DxMetricKind::ShaderCompiled => &self.shader_compiled,
            DxMetricKind::ShaderCacheHit => &self.shader_cache_hit,
            DxMetricKind::ShaderCompileFailed => &self.shader_failed,
            DxMetricKind::ShaderCompileStart => {
                add_counter(&self.shader_compiling, count);
                return;
            }
            DxMetricKind::ShaderCompileDone => {
                sub_saturating(&self.shader_compiling, count);
                return;
            }
            DxMetricKind::GpuWorkStart => {
                add_counter(&self.gpu_work_inflight, count);
                return;
            }
            DxMetricKind::GpuWorkDone => {
                sub_saturating(&self.gpu_work_inflight, count);
                return;
            }
            DxMetricKind::DeferredDraw => &self.deferred_draw,
            DxMetricKind::UmaSourceBytes(source) => {
                self.uma.record_source_bytes(source, count);
                return;
            }
            DxMetricKind::SubmitStageMicros(stage) => {
                self.submit_profile.record_stage_micros(stage, count);
                return;
            }
            DxMetricKind::SubmitDetail(detail) => {
                self.submit_profile.detail.record(detail, count);
                return;
            }
            DxMetricKind::UmaSync(sync_counter) => {
                self.submit_profile.record_sync_counter(sync_counter, count);
                return;
            }
            DxMetricKind::DirtyLogOverflow => {
                self.uma.record_dirty_log_overflows(count);
                return;
            }
            DxMetricKind::PageDirtyTrackerActive => {
                self.uma.set_page_dirty_tracker_active(count);
                return;
            }
        };
        add_counter(counter, count);
    }

    pub(crate) fn record_trace_dropped(&self, count: u64) {
        add_counter(&self.trace_dropped, count);
    }

    #[must_use]
    pub(crate) fn trace_dropped(&self) -> u64 {
        self.trace_dropped.load(Ordering::Relaxed)
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> DxTotals {
        DxTotals {
            present: self.present.load(Ordering::Relaxed),
            submit: self.submit.load(Ordering::Relaxed),
            draw: self.draw.load(Ordering::Relaxed),
            draw_indexed: self.draw_indexed.load(Ordering::Relaxed),
            dispatch: self.dispatch.load(Ordering::Relaxed),
            dispatch_mesh: self.dispatch_mesh.load(Ordering::Relaxed),
            execute_indirect: self.execute_indirect.load(Ordering::Relaxed),
            copy_texture: self.copy_texture.load(Ordering::Relaxed),
            copy_buffer: self.copy_buffer.load(Ordering::Relaxed),
            clear: self.clear.load(Ordering::Relaxed),
            create_pso: self.create_pso.load(Ordering::Relaxed),
            create_resource: self.create_resource.load(Ordering::Relaxed),
            page_mapping_batch: self.page_mapping_batch.load(Ordering::Relaxed),
            uma_upload: self.uma_upload.load(Ordering::Relaxed),
            uma_upload_bytes: self.uma_upload_bytes.load(Ordering::Relaxed),
            shader_compiled: self.shader_compiled.load(Ordering::Relaxed),
            shader_cache_hit: self.shader_cache_hit.load(Ordering::Relaxed),
            shader_failed: self.shader_failed.load(Ordering::Relaxed),
            shader_compiling: self.shader_compiling.load(Ordering::Relaxed),
            gpu_work_inflight: self.gpu_work_inflight.load(Ordering::Relaxed),
            deferred_draw: self.deferred_draw.load(Ordering::Relaxed),
            uma: self.uma.snapshot(),
            submit_profile: self.submit_profile.snapshot(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct DxTotals {
    pub(crate) present: u64,
    pub(crate) submit: u64,
    pub(crate) draw: u64,
    pub(crate) draw_indexed: u64,
    pub(crate) dispatch: u64,
    pub(crate) dispatch_mesh: u64,
    pub(crate) execute_indirect: u64,
    pub(crate) copy_texture: u64,
    pub(crate) copy_buffer: u64,
    pub(crate) clear: u64,
    pub(crate) create_pso: u64,
    pub(crate) create_resource: u64,
    pub(crate) page_mapping_batch: u64,
    pub(crate) uma_upload: u64,
    pub(crate) uma_upload_bytes: u64,
    pub(crate) shader_compiled: u64,
    pub(crate) shader_cache_hit: u64,
    pub(crate) shader_failed: u64,
    pub(crate) shader_compiling: u64,
    pub(crate) gpu_work_inflight: u64,
    pub(crate) deferred_draw: u64,
    #[serde(flatten)]
    pub(crate) uma: UmaTotals,
    #[serde(flatten)]
    pub(crate) submit_profile: SubmitTotals,
}

#[repr(align(64))]
#[derive(Default)]
pub(crate) struct IoCounters {
    read_ops: AtomicU64,
    read_bytes: AtomicU64,
    write_ops: AtomicU64,
    write_bytes: AtomicU64,
    decomp_in_bytes: AtomicU64,
    decomp_out_bytes: AtomicU64,
    inflight: AtomicU64,
}

impl IoCounters {
    pub(crate) fn record(&self, kind: IoMetricKind, ops: u64, bytes: u64) {
        match kind {
            IoMetricKind::Read => {
                add_counter(&self.read_ops, ops);
                add_counter(&self.read_bytes, bytes);
            }
            IoMetricKind::Write => {
                add_counter(&self.write_ops, ops);
                add_counter(&self.write_bytes, bytes);
            }
            IoMetricKind::DecompressIn => {
                add_counter(&self.decomp_in_bytes, bytes);
            }
            IoMetricKind::DecompressOut => {
                add_counter(&self.decomp_out_bytes, bytes);
            }
            IoMetricKind::InflightStart => {
                add_counter(&self.inflight, ops);
            }
            IoMetricKind::InflightDone => {
                sub_saturating(&self.inflight, ops);
            }
        }
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> IoTotals {
        IoTotals {
            read_ops: self.read_ops.load(Ordering::Relaxed),
            read_bytes: self.read_bytes.load(Ordering::Relaxed),
            write_ops: self.write_ops.load(Ordering::Relaxed),
            write_bytes: self.write_bytes.load(Ordering::Relaxed),
            decomp_in_bytes: self.decomp_in_bytes.load(Ordering::Relaxed),
            decomp_out_bytes: self.decomp_out_bytes.load(Ordering::Relaxed),
            inflight: self.inflight.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct IoTotals {
    pub(crate) read_ops: u64,
    pub(crate) read_bytes: u64,
    pub(crate) write_ops: u64,
    pub(crate) write_bytes: u64,
    pub(crate) decomp_in_bytes: u64,
    pub(crate) decomp_out_bytes: u64,
    pub(crate) inflight: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct RecentFileEntry {
    pub(crate) path: String,
    pub(crate) read_ops: u64,
    pub(crate) total_bytes: u64,
    pub(crate) last_seen_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MissingApiKindWire {
    QueryApiImpl,
    QueryInterface,
    UnimplementedSymbol,
    TrapSlot,
}

impl From<MissingApiKind> for MissingApiKindWire {
    fn from(kind: MissingApiKind) -> Self {
        match kind {
            MissingApiKind::QueryApiImpl => Self::QueryApiImpl,
            MissingApiKind::QueryInterface => Self::QueryInterface,
            MissingApiKind::UnimplementedSymbol => Self::UnimplementedSymbol,
            MissingApiKind::TrapSlot => Self::TrapSlot,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct MissingApiEntryJson {
    pub(crate) module: String,
    pub(crate) kind: MissingApiKindWire,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) api_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) iid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) symbol: Option<String>,
    pub(crate) count: u64,
    pub(crate) first_seen_ms: u64,
    pub(crate) last_seen_ms: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RateBaseline {
    pub(crate) at_ms: u64,
    pub(crate) dx: DxTotals,
    pub(crate) io: IoTotals,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct MetricsSnapshot {
    #[serde(rename = "type")]
    pub(crate) msg_type: &'static str,
    pub(crate) t_ms: u64,
    pub(crate) dx: DxTotals,
    pub(crate) io: IoTotals,
    pub(crate) audio: AudioTotals,
    #[serde(flatten)]
    pub(crate) guest_clock: GuestClockTotals,
    pub(crate) shader_compiling: u64,
    pub(crate) fps: u64,
    pub(crate) submits_per_s: u64,
    pub(crate) draws_per_s: u64,
    pub(crate) dispatches_per_s: u64,
    pub(crate) uma_upload_bytes_per_s: u64,
    pub(crate) io_read_iops: u64,
    pub(crate) io_read_bytes_per_s: u64,
    pub(crate) io_write_iops: u64,
    pub(crate) io_write_bytes_per_s: u64,
    pub(crate) xcrd_inflight: u64,
    pub(crate) xcrd_decomp_in_bytes_per_s: u64,
    pub(crate) xcrd_decomp_out_bytes_per_s: u64,
    pub(crate) dx_trace_dropped: u64,
    pub(crate) recent_files: Vec<RecentFileEntry>,
    pub(crate) missing_api_unique: usize,
    pub(crate) missing_api_total: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CounterTotals {
    pub(crate) t_ms: u64,
    pub(crate) dx: DxTotals,
    pub(crate) io: IoTotals,
    pub(crate) audio: AudioTotals,
    pub(crate) guest_clock: GuestClockTotals,
    pub(crate) dx_trace_dropped: u64,
}

pub(crate) struct MonitorMetricsInput {
    pub(crate) totals: CounterTotals,
    pub(crate) recent_files: Vec<RecentFileEntry>,
    pub(crate) missing_api_unique: usize,
    pub(crate) missing_api_total: u64,
}

#[must_use]
pub(crate) fn assemble_metrics_snapshot(
    input: MonitorMetricsInput,
    baseline: &mut Option<RateBaseline>,
) -> MetricsSnapshot {
    let totals = input.totals;
    let rates = baseline.map_or(MetricRates::ZERO, |prev| {
        compute_rates(
            totals.t_ms.saturating_sub(prev.at_ms),
            &prev.dx,
            &totals.dx,
            prev.io,
            totals.io,
        )
    });
    *baseline = Some(RateBaseline {
        at_ms: totals.t_ms,
        dx: totals.dx,
        io: totals.io,
    });
    MetricsSnapshot {
        msg_type: "metrics",
        t_ms: totals.t_ms,
        dx: totals.dx,
        io: totals.io,
        audio: totals.audio,
        guest_clock: totals.guest_clock,
        shader_compiling: totals.dx.shader_compiling,
        fps: rates.fps,
        submits_per_s: rates.submits_per_s,
        draws_per_s: rates.draws_per_s,
        dispatches_per_s: rates.dispatches_per_s,
        uma_upload_bytes_per_s: rates.uma_upload_bytes_per_s,
        io_read_iops: rates.io_read_iops,
        io_read_bytes_per_s: rates.io_read_bytes_per_s,
        io_write_iops: rates.io_write_iops,
        io_write_bytes_per_s: rates.io_write_bytes_per_s,
        xcrd_inflight: totals.io.inflight,
        xcrd_decomp_in_bytes_per_s: rates.xcrd_decomp_in_bytes_per_s,
        xcrd_decomp_out_bytes_per_s: rates.xcrd_decomp_out_bytes_per_s,
        dx_trace_dropped: totals.dx_trace_dropped,
        recent_files: input.recent_files,
        missing_api_unique: input.missing_api_unique,
        missing_api_total: input.missing_api_total,
    }
}

struct MetricRates {
    fps: u64,
    submits_per_s: u64,
    draws_per_s: u64,
    dispatches_per_s: u64,
    uma_upload_bytes_per_s: u64,
    io_read_iops: u64,
    io_read_bytes_per_s: u64,
    io_write_iops: u64,
    io_write_bytes_per_s: u64,
    xcrd_decomp_in_bytes_per_s: u64,
    xcrd_decomp_out_bytes_per_s: u64,
}

impl MetricRates {
    const ZERO: Self = Self {
        fps: 0,
        submits_per_s: 0,
        draws_per_s: 0,
        dispatches_per_s: 0,
        uma_upload_bytes_per_s: 0,
        io_read_iops: 0,
        io_read_bytes_per_s: 0,
        io_write_iops: 0,
        io_write_bytes_per_s: 0,
        xcrd_decomp_in_bytes_per_s: 0,
        xcrd_decomp_out_bytes_per_s: 0,
    };
}

const fn compute_rates(
    dt_ms: u64,
    prev_dx: &DxTotals,
    dx: &DxTotals,
    prev_io: IoTotals,
    io: IoTotals,
) -> MetricRates {
    let draw_total = dx
        .draw
        .saturating_add(dx.draw_indexed)
        .saturating_add(dx.execute_indirect);
    let prev_draw_total = prev_dx
        .draw
        .saturating_add(prev_dx.draw_indexed)
        .saturating_add(prev_dx.execute_indirect);
    let dispatch_total = dx.dispatch.saturating_add(dx.dispatch_mesh);
    let prev_dispatch_total = prev_dx.dispatch.saturating_add(prev_dx.dispatch_mesh);
    MetricRates {
        fps: rate_per_sec(dx.present.saturating_sub(prev_dx.present), dt_ms),
        submits_per_s: rate_per_sec(dx.submit.saturating_sub(prev_dx.submit), dt_ms),
        draws_per_s: rate_per_sec(draw_total.saturating_sub(prev_draw_total), dt_ms),
        dispatches_per_s: rate_per_sec(dispatch_total.saturating_sub(prev_dispatch_total), dt_ms),
        uma_upload_bytes_per_s: rate_per_sec(
            dx.uma_upload_bytes.saturating_sub(prev_dx.uma_upload_bytes),
            dt_ms,
        ),
        io_read_iops: rate_per_sec(io.read_ops.saturating_sub(prev_io.read_ops), dt_ms),
        io_read_bytes_per_s: rate_per_sec(io.read_bytes.saturating_sub(prev_io.read_bytes), dt_ms),
        io_write_iops: rate_per_sec(io.write_ops.saturating_sub(prev_io.write_ops), dt_ms),
        io_write_bytes_per_s: rate_per_sec(
            io.write_bytes.saturating_sub(prev_io.write_bytes),
            dt_ms,
        ),
        xcrd_decomp_in_bytes_per_s: rate_per_sec(
            io.decomp_in_bytes.saturating_sub(prev_io.decomp_in_bytes),
            dt_ms,
        ),
        xcrd_decomp_out_bytes_per_s: rate_per_sec(
            io.decomp_out_bytes.saturating_sub(prev_io.decomp_out_bytes),
            dt_ms,
        ),
    }
}

const fn rate_per_sec(delta: u64, dt_ms: u64) -> u64 {
    match delta.saturating_mul(1_000).checked_div(dt_ms) {
        Some(rate) => rate,
        None => 0,
    }
}
