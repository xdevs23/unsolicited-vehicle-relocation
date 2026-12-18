// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::{HudOverlaySnapshot, HudShaderCompileProgress, HudShaderKind};

pub(crate) fn u64_to_f64(value: u64) -> f64 {
    let hi = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    let lo = u32::try_from(value & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

pub(crate) fn format_rate(value: f64) -> String {
    if !value.is_finite() || value <= 0.0 {
        String::from("0")
    } else if value >= 10_000.0 {
        format!("{:.1}k", value / 1_000.0)
    } else {
        format!("{value:.0}")
    }
}

pub(crate) fn format_mb(bytes_per_s: f64) -> String {
    let mb = bytes_per_s / (1024.0 * 1024.0);
    if !mb.is_finite() || mb <= 0.0 {
        String::from("0.0M")
    } else if mb >= 100.0 {
        format!("{mb:.0}M")
    } else {
        format!("{mb:.1}M")
    }
}

pub(crate) fn format_bytes_mb(bytes: u64) -> String {
    format_mb(u64_to_f64(bytes))
}

pub(crate) fn format_shader_row(snapshot: &HudOverlaySnapshot) -> String {
    match (snapshot.shaders_failed > 0, snapshot.shaders_compiling > 0) {
        (false, false) => format!(
            "{} ok PSO {} RES {}",
            snapshot.shaders_compiled, snapshot.pso_count, snapshot.resource_count
        ),
        (false, true) => format!(
            "{} ok ({} act) PSO {} RES {}",
            snapshot.shaders_compiled,
            snapshot.shaders_compiling,
            snapshot.pso_count,
            snapshot.resource_count
        ),
        (true, false) => format!(
            "{} ok {} err PSO {} RES {}",
            snapshot.shaders_compiled,
            snapshot.shaders_failed,
            snapshot.pso_count,
            snapshot.resource_count
        ),
        (true, true) => format!(
            "{} ok {} err ({} act) PSO {} RES {}",
            snapshot.shaders_compiled,
            snapshot.shaders_failed,
            snapshot.shaders_compiling,
            snapshot.pso_count,
            snapshot.resource_count
        ),
    }
}

pub(crate) fn format_active_shader(active: &HudShaderCompileProgress) -> String {
    let kind = match active.kind {
        HudShaderKind::Compute => "CS",
        HudShaderKind::Graphics => "GFX",
        HudShaderKind::Mesh => "MSH",
    };
    let elapsed_s = u64_to_f64(active.elapsed_ms) / 1_000.0;
    format!(
        "{kind} {}  {}/{}  {elapsed_s:.1}s",
        active.digest_prefix, active.batch_index, active.batch_total
    )
}
