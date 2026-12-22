// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;
use std::time::Duration;

use uvr_gfx_core::{
    HudActivityState, HudMissingApiEntry, HudOverlaySnapshot, HudShaderCompileProgress,
    PipelineKind,
};

use crate::hud_format::{format_active_shader, format_shader_row};
use crate::hud_render::{HUD_WIDTH, HudRenderer, HudSurfaceImage, format_perf};

struct PremultipliedArgbStats {
    opaque_pixels: usize,
    transparent_corners: usize,
    distinct_colors: usize,
}

fn assert_premultiplied_argb(img: &HudSurfaceImage) -> PremultipliedArgbStats {
    assert_eq!(
        img.pixels.len(),
        usize::try_from(img.width).unwrap_or(0) * usize::try_from(img.height).unwrap_or(0) * 4
    );
    let mut opaque_pixels = 0usize;
    let mut transparent_corners = 0usize;
    let mut distinct = HashSet::new();
    let (chunks, remainder) = img.pixels.as_chunks::<4>();
    assert_eq!(remainder, []);
    for &chunk in chunks {
        let px = u32::from_le_bytes(chunk);
        let a = (px >> 24) & 0xFF;
        let r = (px >> 16) & 0xFF;
        let g = (px >> 8) & 0xFF;
        let b = px & 0xFF;
        assert!(r <= a && g <= a && b <= a);
        if a == 255 {
            opaque_pixels += 1;
        } else if a == 0 {
            transparent_corners += 1;
        }
        distinct.extend([px]);
    }
    PremultipliedArgbStats {
        opaque_pixels,
        transparent_corners,
        distinct_colors: distinct.len(),
    }
}

fn sample_snapshot(activity: HudActivityState) -> HudOverlaySnapshot {
    HudOverlaySnapshot {
        activity,
        fps: 60.0,
        frame_ms: 16.6,
        submits_per_s: 120.0,
        draws_per_s: 4_200.0,
        dispatches_per_s: 80.0,
        pso_count: 14,
        resource_count: 88,
        shaders_compiled: 42,
        shaders_cache_hits: 0,
        shaders_failed: 0,
        shaders_compiling: u64::from(activity == HudActivityState::CompilingShaders),
        active_shader_compile: None,
        uma_upload_bytes_per_s: 4.0 * 1024.0 * 1024.0,
        io_read_iops: 95.0,
        io_read_bytes_per_s: 32.0 * 1024.0 * 1024.0,
        io_write_iops: 0.0,
        io_write_bytes_per_s: 0.0,
        io_inflight: 2,
        decomp_in_bytes_per_s: 10.0 * 1024.0 * 1024.0,
        decomp_out_bytes_per_s: 24.0 * 1024.0 * 1024.0,
        active_file: Some((String::from("world_chunk.bin"), 64 * 1024 * 1024)),
        missing_api_unique: 2,
        missing_api_total: 7,
        top_missing_apis: vec![
            HudMissingApiEntry {
                label: String::from("ID3D12Device::slot_88"),
                count: 5,
            },
            HudMissingApiEntry {
                label: String::from("api:11223344"),
                count: 2,
            },
        ],
    }
}

#[test]
fn hud_renderer_produces_premultiplied_argb8888_with_text_and_sparkline() {
    let mut renderer = HudRenderer::new();
    let mut snap = sample_snapshot(HudActivityState::CompilingShaders);
    let img = renderer.render(&snap);
    assert_eq!(usize::try_from(img.width), Ok(HUD_WIDTH));
    assert!(usize::try_from(img.height).unwrap_or(0) > 120);

    let stats = assert_premultiplied_argb(&img);
    assert!(stats.opaque_pixels > 500);
    assert!(stats.transparent_corners > 0);
    assert!(stats.distinct_colors >= 6);
    if env::var_os("UVR_HUD_FONT").is_some_and(|v| !v.is_empty()) {
        assert!(stats.distinct_colors > 24);
    }

    let repeat = renderer.render(&snap);
    assert_eq!(repeat.width, img.width);
    assert_eq!(repeat.height, img.height);

    snap.activity = HudActivityState::Rendering;
    snap.frame_ms = 38.0;
    snap.active_file = None;
    snap.missing_api_unique = 0;
    snap.missing_api_total = 0;
    snap.top_missing_apis.clear();
    let compact = renderer.render(&snap);
    assert!(compact.height < img.height);
}

#[test]
fn hud_renderer_expands_for_active_shader_compile_and_formats_failures() {
    let mut renderer = HudRenderer::new();
    let mut snap = sample_snapshot(HudActivityState::Idle);
    snap.shaders_compiling = 0;
    assert_eq!(format_shader_row(&snap), "42 ok 0 hit PSO 14 RES 88");

    snap.shaders_cache_hits = 18;
    assert_eq!(format_shader_row(&snap), "42 ok 18 hit PSO 14 RES 88");

    snap.shaders_failed = 2;
    assert_eq!(format_shader_row(&snap), "42 ok 18 hit 2 err PSO 14 RES 88");

    snap.shaders_compiling = 1;
    assert_eq!(
        format_shader_row(&snap),
        "42 ok 18 hit 2 err (1 act) PSO 14 RES 88"
    );

    let baseline = renderer.render(&snap);

    let progress = HudShaderCompileProgress {
        kind: PipelineKind::Compute,
        digest_prefix: [0xde, 0xad, 0xbe, 0xef],
        batch_index: 3,
        batch_total: 12,
        elapsed: Duration::from_millis(1_500),
    };
    assert_eq!(format_active_shader(&progress), "CS deadbeef  3/12  1.5s");
    assert_eq!(
        format_active_shader(&HudShaderCompileProgress {
            kind: PipelineKind::Graphics,
            digest_prefix: [0x01, 0x02, 0x03, 0x04],
            batch_index: 1,
            batch_total: 1,
            elapsed: Duration::from_millis(300),
        }),
        "GFX 01020304  1/1  0.3s"
    );
    assert_eq!(
        format_active_shader(&HudShaderCompileProgress {
            kind: PipelineKind::Mesh,
            digest_prefix: [0xaa, 0xbb, 0xcc, 0xdd],
            batch_index: 2,
            batch_total: 4,
            elapsed: Duration::from_millis(12_400),
        }),
        "MSH aabbccdd  2/4  12.4s"
    );

    snap.activity = HudActivityState::CompilingShaders;
    snap.active_shader_compile = Some(progress);
    let expanded = renderer.render(&snap);
    assert_eq!(expanded.width, baseline.width);
    assert!(expanded.height > baseline.height);
    let expanded_stats = assert_premultiplied_argb(&expanded);
    assert!(expanded_stats.opaque_pixels > 500);
    assert!(expanded_stats.distinct_colors >= 6);

    snap.active_shader_compile = None;
    snap.shaders_compiling = 0;
    let restored = renderer.render(&snap);
    assert_eq!(restored.height, baseline.height);
}

#[test]
fn hud_renderer_formats_sub_one_fps_and_renders_gpu_busy_badge() {
    assert_eq!(format_perf(0.0, 0.0), "-- FPS --ms");
    assert_eq!(format_perf(f64::NAN, 16.6), "-- FPS --ms");
    assert_eq!(format_perf(60.0, 16.6), "60.0 FPS 16.6ms");
    assert_eq!(format_perf(2.5, 400.0), " 2.5 FPS 400.0ms");
    assert_eq!(format_perf(1_000.0 / 2_400.0, 2_400.0), "0.42 FPS 2400ms");

    let mut renderer = HudRenderer::new();
    let mut gpu_snap = sample_snapshot(HudActivityState::GpuBusy);
    gpu_snap.fps = 1_000.0 / 2_400.0;
    gpu_snap.frame_ms = 2_400.0;
    let gpu_img = renderer.render(&gpu_snap);
    assert_eq!(usize::try_from(gpu_img.width), Ok(HUD_WIDTH));
    let gpu_stats = assert_premultiplied_argb(&gpu_img);
    assert!(gpu_stats.opaque_pixels > 500);
    assert!(gpu_stats.distinct_colors >= 6);

    let mut idle_snap = gpu_snap;
    idle_snap.activity = HudActivityState::Idle;
    let idle_img = renderer.render(&idle_snap);
    assert_ne!(gpu_img.pixels, idle_img.pixels);
}
