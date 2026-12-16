// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;

use uvr_gfx_core::{HudActivityState, HudMissingApiEntry, HudOverlaySnapshot};

use crate::hud_render::{HUD_WIDTH, HudRenderer};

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
        shaders_compiling: u64::from(activity == HudActivityState::CompilingShaders),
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
    assert!(opaque_pixels > 500);
    assert!(transparent_corners > 0);
    assert!(distinct.len() >= 6);
    if env::var_os("UVR_HUD_FONT").is_some_and(|v| !v.is_empty()) {
        assert!(distinct.len() > 24);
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
