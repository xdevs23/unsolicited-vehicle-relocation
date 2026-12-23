// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::time::Instant;

use uvr_gfx_core::{
    HudActivityState, HudMissingApiEntry, HudOverlayProvider, HudOverlaySnapshot,
    HudShaderCompileProgress, PipelineKind,
};
use uvr_runtime_core::ShaderCompileKind;

use crate::monitor::LiveMonitor;
use crate::monitor_metrics::{DxTotals, IoTotals, MissingApiEntryJson, RateBaseline};

const TOP_MISSING_APIS_LIMIT: usize = 3;
const GUID_PREFIX_LEN: usize = 8;

pub(crate) fn u64_to_f64(value: u64) -> f64 {
    let hi = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    let lo = u32::try_from(value & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

fn rate_f64(delta: u64, dt_ms: u64) -> f64 {
    if delta == 0 || dt_ms == 0 {
        return 0.0;
    }
    u64_to_f64(delta) * 1_000.0 / u64_to_f64(dt_ms)
}

fn draw_total(dx: &DxTotals) -> u64 {
    dx.draw
        .saturating_add(dx.draw_indexed)
        .saturating_add(dx.execute_indirect)
}

fn dispatch_total(dx: &DxTotals) -> u64 {
    dx.dispatch.saturating_add(dx.dispatch_mesh)
}

fn dx_work_increased(prev: &DxTotals, cur: &DxTotals) -> bool {
    cur.submit > prev.submit
        || cur.draw > prev.draw
        || cur.draw_indexed > prev.draw_indexed
        || cur.dispatch > prev.dispatch
        || cur.dispatch_mesh > prev.dispatch_mesh
        || cur.execute_indirect > prev.execute_indirect
        || cur.copy_texture > prev.copy_texture
        || cur.copy_buffer > prev.copy_buffer
        || cur.clear > prev.clear
        || cur.create_pso > prev.create_pso
        || cur.create_resource > prev.create_resource
        || cur.page_mapping_batch > prev.page_mapping_batch
        || cur.uma_upload > prev.uma_upload
        || cur.uma_upload_bytes > prev.uma_upload_bytes
}

fn compute_frame_timing(
    present_delta: u64,
    dt_ms: u64,
    t_ms: u64,
    last_present_at_ms: Option<u64>,
    last_frame_interval_ms: Option<f64>,
) -> (f64, f64) {
    if present_delta > 0 {
        if let Some(interval_ms) = last_frame_interval_ms
            && interval_ms > 0.0
        {
            return (1_000.0 / interval_ms, interval_ms);
        }
        let fps = rate_f64(present_delta, dt_ms);
        let frame_ms = if fps > 0.0 { 1_000.0 / fps } else { 0.0 };
        return (fps, frame_ms);
    }
    if let Some(last_ms) = last_present_at_ms {
        let elapsed_ms = u64_to_f64(t_ms.saturating_sub(last_ms));
        let effective_frame_ms = last_frame_interval_ms.unwrap_or(0.0).max(elapsed_ms);
        if effective_frame_ms > 0.0 {
            return (1_000.0 / effective_frame_ms, effective_frame_ms);
        }
    }
    (0.0, 0.0)
}

struct HudRates {
    fps: f64,
    frame_ms: f64,
    submits_per_s: f64,
    draws_per_s: f64,
    dispatches_per_s: f64,
    uma_upload_bytes_per_s: f64,
    io_read_iops: f64,
    io_read_bytes_per_s: f64,
    io_write_iops: f64,
    io_write_bytes_per_s: f64,
    decomp_in_bytes_per_s: f64,
    decomp_out_bytes_per_s: f64,
}

impl HudRates {
    const ZERO: Self = Self {
        fps: 0.0,
        frame_ms: 0.0,
        submits_per_s: 0.0,
        draws_per_s: 0.0,
        dispatches_per_s: 0.0,
        uma_upload_bytes_per_s: 0.0,
        io_read_iops: 0.0,
        io_read_bytes_per_s: 0.0,
        io_write_iops: 0.0,
        io_write_bytes_per_s: 0.0,
        decomp_in_bytes_per_s: 0.0,
        decomp_out_bytes_per_s: 0.0,
    };

    fn from_delta(
        prev: &RateBaseline,
        t_ms: u64,
        dx: &DxTotals,
        io: IoTotals,
        present_delta: u64,
        last_present_at_ms: Option<u64>,
        last_frame_interval_ms: Option<f64>,
    ) -> Self {
        let dt_ms = t_ms.saturating_sub(prev.at_ms);
        let (fps, frame_ms) = compute_frame_timing(
            present_delta,
            dt_ms,
            t_ms,
            last_present_at_ms,
            last_frame_interval_ms,
        );
        if dt_ms == 0 {
            return Self {
                fps,
                frame_ms,
                ..Self::ZERO
            };
        }
        Self {
            fps,
            frame_ms,
            submits_per_s: rate_f64(dx.submit.saturating_sub(prev.dx.submit), dt_ms),
            draws_per_s: rate_f64(draw_total(dx).saturating_sub(draw_total(&prev.dx)), dt_ms),
            dispatches_per_s: rate_f64(
                dispatch_total(dx).saturating_sub(dispatch_total(&prev.dx)),
                dt_ms,
            ),
            uma_upload_bytes_per_s: rate_f64(
                dx.uma_upload_bytes.saturating_sub(prev.dx.uma_upload_bytes),
                dt_ms,
            ),
            io_read_iops: rate_f64(io.read_ops.saturating_sub(prev.io.read_ops), dt_ms),
            io_read_bytes_per_s: rate_f64(io.read_bytes.saturating_sub(prev.io.read_bytes), dt_ms),
            io_write_iops: rate_f64(io.write_ops.saturating_sub(prev.io.write_ops), dt_ms),
            io_write_bytes_per_s: rate_f64(
                io.write_bytes.saturating_sub(prev.io.write_bytes),
                dt_ms,
            ),
            decomp_in_bytes_per_s: rate_f64(
                io.decomp_in_bytes.saturating_sub(prev.io.decomp_in_bytes),
                dt_ms,
            ),
            decomp_out_bytes_per_s: rate_f64(
                io.decomp_out_bytes.saturating_sub(prev.io.decomp_out_bytes),
                dt_ms,
            ),
        }
    }
}

fn short_guid_label(prefix: &str, raw: &str) -> String {
    let trimmed = raw.trim_start_matches('{');
    let short: String = trimmed.chars().take(GUID_PREFIX_LEN).collect();
    format!("{prefix}:{short}")
}

fn format_missing_api_label(entry: &MissingApiEntryJson) -> String {
    if let Some(symbol) = entry.symbol.as_deref()
        && !symbol.is_empty()
    {
        return symbol.to_owned();
    }
    if let Some(api_id) = entry.api_id.as_deref()
        && !api_id.is_empty()
    {
        return short_guid_label("api", api_id);
    }
    if let Some(iid) = entry.iid.as_deref()
        && !iid.is_empty()
    {
        return short_guid_label("iid", iid);
    }
    entry.module.clone()
}

fn path_basename(path: &str) -> String {
    path.rsplit(['/', '\\'])
        .find(|part| !part.is_empty())
        .unwrap_or(path)
        .to_owned()
}

const fn pipeline_kind_from_compile(kind: ShaderCompileKind) -> PipelineKind {
    match kind {
        ShaderCompileKind::Compute => PipelineKind::Compute,
        ShaderCompileKind::Graphics => PipelineKind::Graphics,
        ShaderCompileKind::Mesh => PipelineKind::Mesh,
    }
}

fn derive_activity(
    compiling_shaders: bool,
    io_inflight: u64,
    rates: &HudRates,
    presented_this_window: bool,
    dx_work_active: bool,
) -> HudActivityState {
    if compiling_shaders {
        HudActivityState::CompilingShaders
    } else if io_inflight > 0
        || rates.io_read_bytes_per_s > 0.0
        || rates.io_write_bytes_per_s > 0.0
        || rates.decomp_in_bytes_per_s > 0.0
        || rates.decomp_out_bytes_per_s > 0.0
    {
        HudActivityState::StreamingIo
    } else if presented_this_window {
        HudActivityState::Rendering
    } else if dx_work_active {
        HudActivityState::GpuBusy
    } else {
        HudActivityState::Idle
    }
}

impl LiveMonitor {
    pub(crate) fn poll_snapshot_at(&self, now: Instant) -> Option<HudOverlaySnapshot> {
        if !self.is_hud_visible() {
            return None;
        }
        let sample = self.poll_hud_sample_at(now)?;
        let prev = sample.prev_baseline;
        let snap = sample.snapshot;
        let present_delta = prev.map_or(0, |baseline| {
            snap.dx.present.saturating_sub(baseline.dx.present)
        });
        let rates = prev.map_or(HudRates::ZERO, |baseline| {
            HudRates::from_delta(
                &baseline,
                snap.t_ms,
                &snap.dx,
                snap.io,
                present_delta,
                sample.last_present_at_ms,
                sample.last_frame_interval_ms,
            )
        });
        let shaders_compiled_increased =
            prev.is_some_and(|baseline| snap.dx.shader_compiled > baseline.dx.shader_compiled);
        let dx_work_active = snap.dx.gpu_work_inflight > 0
            || prev.is_some_and(|baseline| dx_work_increased(&baseline.dx, &snap.dx));
        let active_shader_compile =
            sample
                .active_shader_compile
                .map(|active| HudShaderCompileProgress {
                    kind: pipeline_kind_from_compile(active.activity.kind),
                    digest_prefix: active.activity.digest_prefix,
                    batch_index: active.activity.batch_index,
                    batch_total: active.activity.batch_total,
                    elapsed: now.saturating_duration_since(active.started_at),
                });
        let compiling_shaders = snap.dx.shader_compiling > 0
            || active_shader_compile.is_some()
            || shaders_compiled_increased;
        let activity = derive_activity(
            compiling_shaders,
            snap.io.inflight,
            &rates,
            present_delta > 0,
            dx_work_active,
        );
        let active_file = snap
            .recent_files
            .last()
            .map(|entry| (path_basename(&entry.path), entry.total_bytes));
        let mut top_missing_apis: Vec<HudMissingApiEntry> = sample
            .missing_apis
            .into_iter()
            .map(|entry| HudMissingApiEntry {
                label: format_missing_api_label(&entry),
                count: entry.count,
            })
            .collect();
        top_missing_apis.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.label.cmp(&b.label)));
        top_missing_apis.truncate(TOP_MISSING_APIS_LIMIT);

        Some(HudOverlaySnapshot {
            activity,
            fps: rates.fps,
            frame_ms: rates.frame_ms,
            submits_per_s: rates.submits_per_s,
            draws_per_s: rates.draws_per_s,
            dispatches_per_s: rates.dispatches_per_s,
            pso_count: snap.dx.create_pso,
            resource_count: snap.dx.create_resource,
            shaders_compiled: snap.dx.shader_compiled,
            shaders_cache_hits: snap.dx.shader_cache_hit,
            shaders_failed: snap.dx.shader_failed,
            shaders_compiling: snap.dx.shader_compiling,
            active_shader_compile,
            uma_upload_bytes_per_s: rates.uma_upload_bytes_per_s,
            io_read_iops: rates.io_read_iops,
            io_read_bytes_per_s: rates.io_read_bytes_per_s,
            io_write_iops: rates.io_write_iops,
            io_write_bytes_per_s: rates.io_write_bytes_per_s,
            io_inflight: snap.io.inflight,
            decomp_in_bytes_per_s: rates.decomp_in_bytes_per_s,
            decomp_out_bytes_per_s: rates.decomp_out_bytes_per_s,
            active_file,
            missing_api_unique: u64::try_from(snap.missing_api_unique).unwrap_or(u64::MAX),
            missing_api_total: snap.missing_api_total,
            top_missing_apis,
        })
    }
}

impl HudOverlayProvider for LiveMonitor {
    fn is_visible(&self) -> bool {
        self.is_hud_visible()
    }

    fn set_visible(&self, visible: bool) {
        self.set_hud_visible(visible);
    }

    fn poll_snapshot(&self) -> Option<HudOverlaySnapshot> {
        self.poll_snapshot_at(Instant::now())
    }
}
