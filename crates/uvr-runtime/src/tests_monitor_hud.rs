// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs;
use std::io::{BufRead, BufReader};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use uvr_gfx_core::{HudActivityState, HudMissingApiEntry, HudOverlayProvider, PipelineKind};
use uvr_runtime_core::{
    DxMetricKind, IoMetricKind, MissingApiEvent, MissingApiKind, ShaderCompileActivity,
    ShaderCompileKind, TelemetrySink,
};

use crate::monitor::{LiveMonitor, MonitorConfig};
use crate::tests_monitor::snapshot_checked;

static MONITOR_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TempMonitorDir {
    pub(crate) path: PathBuf,
}

impl TempMonitorDir {
    pub(crate) fn new(label: &str) -> Self {
        let seq = MONITOR_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("uvr-monitor-test-{label}-{}-{seq}", process::id()));
        if let Err(err) = fs::create_dir_all(&path) {
            panic!("failed creating temp dir {}: {err}", path.display());
        }
        Self { path }
    }
}

impl Drop for TempMonitorDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "uvr-runtime monitor test cleanup failed for {}: {err}",
                self.path.display()
            );
        }
    }
}

fn close_and_wait_server_eof(mut reader: BufReader<UnixStream>) {
    if let Err(err) = reader.get_ref().shutdown(Shutdown::Write) {
        panic!("failed shutting down monitor client write half: {err}");
    }
    let mut drain = String::new();
    loop {
        drain.clear();
        match reader.read_line(&mut drain) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => panic!("failed waiting for monitor server EOF: {err}"),
        }
    }
    drop(reader);
}

#[test]
fn hud_hide_unhooks_metrics_and_socket_client_reactivates_until_disconnect() {
    let dir = TempMonitorDir::new("unhook");
    let sock_path = dir.path.join("monitor.sock");
    let monitor = LiveMonitor::start(MonitorConfig {
        socket_path: Some(sock_path.clone()),
        missing_apis_path: None,
        env_dx_trace: false,
        hud_visible: true,
    });

    assert!(monitor.is_visible());
    assert!(monitor.metrics_enabled());

    monitor.set_visible(false);
    assert!(!monitor.is_visible());
    assert!(!monitor.metrics_enabled());
    assert!(monitor.poll_snapshot().is_none());

    monitor.record_dx_metric(DxMetricKind::Present, 10);
    monitor.record_dx_metric(DxMetricKind::DrawIndexed, 25);
    monitor.record_io(IoMetricKind::Read, 4, 16_384);
    monitor.record_io_file("/game/ignored.pak", 16_384);
    monitor.record_missing_api(MissingApiEvent {
        module: "uvr-hle-user",
        kind: MissingApiKind::QueryApiImpl,
        api_id: Some("11111111-2222-3333-4444-555555555555"),
        iid: None,
        symbol: None,
    });

    let mut baseline = None;
    let hidden_snap = snapshot_checked(&monitor, &mut baseline);
    assert_eq!(hidden_snap.dx.present, 0);
    assert_eq!(hidden_snap.dx.draw_indexed, 0);
    assert_eq!(hidden_snap.io.read_ops, 0);
    assert_eq!(hidden_snap.io.read_bytes, 0);
    assert_eq!(hidden_snap.recent_files.len(), 0);
    assert_eq!(hidden_snap.missing_api_unique, 0);
    assert_eq!(hidden_snap.missing_api_total, 0);

    let stream = match UnixStream::connect(&sock_path) {
        Ok(s) => s,
        Err(err) => panic!("failed connecting monitor client: {err}"),
    };
    if let Err(err) = stream.set_read_timeout(Some(Duration::from_secs(5))) {
        panic!("failed setting client timeout: {err}");
    }
    let mut reader = BufReader::new(stream);
    let mut first_line = String::new();
    match reader.read_line(&mut first_line) {
        Ok(0) => panic!("unexpected EOF on monitor socket"),
        Ok(_) => {}
        Err(err) => panic!("failed reading initial snapshot: {err}"),
    }

    assert!(!monitor.is_visible());
    assert!(monitor.metrics_enabled());
    monitor.record_dx_metric(DxMetricKind::Submit, 7);
    monitor.record_io(IoMetricKind::Read, 1, 4096);

    let active_snap = snapshot_checked(&monitor, &mut baseline);
    assert_eq!(active_snap.dx.submit, 7);
    assert_eq!(active_snap.io.read_bytes, 4096);

    close_and_wait_server_eof(reader);
    assert!(!monitor.metrics_enabled());
    monitor.record_dx_metric(DxMetricKind::Submit, 99);
    let after_disconnect = snapshot_checked(&monitor, &mut baseline);
    assert_eq!(after_disconnect.dx.submit, 7);

    monitor.shutdown();
}

#[test]
fn hud_reenable_reports_shader_compile_activity_missing_apis_and_active_file() {
    let monitor = LiveMonitor::start(MonitorConfig {
        socket_path: None,
        missing_apis_path: None,
        env_dx_trace: false,
        hud_visible: false,
    });
    assert!(!monitor.is_visible());
    assert!(!monitor.metrics_enabled());

    monitor.set_visible(true);
    assert!(monitor.is_visible());
    assert!(monitor.metrics_enabled());

    monitor.record_dx_metric(DxMetricKind::ShaderCompileStart, 1);
    monitor.record_dx_metric(DxMetricKind::ShaderCompiled, 9);
    monitor.record_dx_metric(DxMetricKind::ShaderCacheHit, 6);
    monitor.record_dx_metric(DxMetricKind::CreatePso, 3);
    monitor.record_dx_metric(DxMetricKind::CreateResource, 12);
    monitor.record_io_file("C:\\title\\data\\world_chunk.bin", 8 * 1024 * 1024);

    for _ in 0..3 {
        monitor.record_missing_api(MissingApiEvent {
            module: "uvr-hle-d3d12x",
            kind: MissingApiKind::TrapSlot,
            api_id: None,
            iid: None,
            symbol: Some("ID3D12Device::slot_88"),
        });
    }
    monitor.record_missing_api(MissingApiEvent {
        module: "uvr-hle-user",
        kind: MissingApiKind::QueryApiImpl,
        api_id: Some("abcdef01-2222-3333-4444-555555555555"),
        iid: None,
        symbol: None,
    });
    monitor.record_missing_api(MissingApiEvent {
        module: "uvr-hle-xcrdapi",
        kind: MissingApiKind::QueryInterface,
        api_id: None,
        iid: Some("99887766-1111-2222-3333-444444444444"),
        symbol: None,
    });
    monitor.record_missing_api(MissingApiEvent {
        module: "custom.dll",
        kind: MissingApiKind::UnimplementedSymbol,
        api_id: None,
        iid: None,
        symbol: Some("ZetaExport"),
    });

    let Some(snap) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot when visible");
    };
    assert_eq!(snap.activity, HudActivityState::CompilingShaders);
    assert_eq!(snap.shaders_compiled, 9);
    assert_eq!(snap.shaders_cache_hits, 6);
    assert_eq!(snap.shaders_compiling, 1);
    assert_eq!(snap.pso_count, 3);
    assert_eq!(snap.resource_count, 12);
    assert_eq!(
        snap.active_file,
        Some((String::from("world_chunk.bin"), 8 * 1024 * 1024))
    );
    assert_eq!(snap.missing_api_unique, 4);
    assert_eq!(snap.missing_api_total, 6);
    assert_eq!(
        snap.top_missing_apis,
        vec![
            HudMissingApiEntry {
                label: String::from("ID3D12Device::slot_88"),
                count: 3,
            },
            HudMissingApiEntry {
                label: String::from("ZetaExport"),
                count: 1,
            },
            HudMissingApiEntry {
                label: String::from("api:abcdef01"),
                count: 1,
            },
        ]
    );

    monitor.record_dx_metric(DxMetricKind::ShaderCompileDone, 5);
    let Some(idle_snap) = monitor.poll_snapshot() else {
        panic!("expected second HUD snapshot");
    };
    assert_eq!(idle_snap.shaders_compiling, 0);
    assert_eq!(idle_snap.activity, HudActivityState::Idle);

    monitor.record_io(IoMetricKind::InflightStart, 2, 0);
    let Some(io_snap) = monitor.poll_snapshot() else {
        panic!("expected io HUD snapshot");
    };
    assert_eq!(io_snap.io_inflight, 2);
    assert_eq!(io_snap.activity, HudActivityState::StreamingIo);

    monitor.shutdown();
}

#[test]
fn hud_ignores_shader_progress_while_hidden_and_honors_clear_while_hidden() {
    let monitor = LiveMonitor::start(MonitorConfig {
        socket_path: None,
        missing_apis_path: None,
        env_dx_trace: false,
        hud_visible: false,
    });

    monitor.record_dx_metric(DxMetricKind::ShaderCompileFailed, 3);
    monitor.set_shader_compile_activity(
        1,
        Some(ShaderCompileActivity {
            kind: ShaderCompileKind::Compute,
            digest_prefix: [0xde, 0xad, 0xbe, 0xef],
            batch_index: 1,
            batch_total: 4,
        }),
    );

    monitor.set_visible(true);
    let Some(initial) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot after enabling");
    };
    assert_eq!(initial.shaders_failed, 0);
    assert_eq!(initial.active_shader_compile, None);
    assert_eq!(initial.activity, HudActivityState::Idle);

    monitor.record_dx_metric(DxMetricKind::ShaderCompileFailed, 2);
    monitor.set_shader_compile_activity(
        1,
        Some(ShaderCompileActivity {
            kind: ShaderCompileKind::Graphics,
            digest_prefix: [0x0a, 0xbc, 0x05, 0xff],
            batch_index: 2,
            batch_total: 5,
        }),
    );

    let Some(compiling) = monitor.poll_snapshot_at(Instant::now() + Duration::from_millis(15))
    else {
        panic!("expected HUD snapshot during active compile");
    };
    assert_eq!(compiling.activity, HudActivityState::CompilingShaders);
    assert_eq!(compiling.shaders_failed, 2);
    let Some(active) = compiling.active_shader_compile else {
        panic!("expected active shader compile progress");
    };
    assert_eq!(active.kind, PipelineKind::Graphics);
    assert_eq!(active.digest_prefix, [0x0a, 0xbc, 0x05, 0xff]);
    assert_eq!(active.batch_index, 2);
    assert_eq!(active.batch_total, 5);
    assert!(active.elapsed >= Duration::from_millis(10));

    monitor.set_shader_compile_activity(
        1,
        Some(ShaderCompileActivity {
            kind: ShaderCompileKind::Mesh,
            digest_prefix: [0x11, 0x22, 0x33, 0x44],
            batch_index: 3,
            batch_total: 5,
        }),
    );
    let Some(mesh_snap) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot for mesh compile");
    };
    assert_eq!(
        mesh_snap.active_shader_compile.map(|p| p.kind),
        Some(PipelineKind::Mesh)
    );
    assert_eq!(
        mesh_snap.active_shader_compile.map(|p| p.digest_prefix),
        Some([0x11, 0x22, 0x33, 0x44])
    );

    monitor.set_visible(false);
    monitor.set_shader_compile_activity(1, None);
    monitor.set_visible(true);

    let Some(cleared) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot after clearing while hidden");
    };
    assert_eq!(cleared.active_shader_compile, None);
    assert_eq!(cleared.activity, HudActivityState::Idle);
    assert_eq!(cleared.shaders_failed, 2);

    monitor.shutdown();
}

#[test]
fn hud_tracks_concurrent_shader_compiles_by_token_and_picks_oldest() {
    let monitor = LiveMonitor::start(MonitorConfig {
        socket_path: None,
        missing_apis_path: None,
        env_dx_trace: false,
        hud_visible: true,
    });

    monitor.set_shader_compile_activity(
        10,
        Some(ShaderCompileActivity {
            kind: ShaderCompileKind::Graphics,
            digest_prefix: [0xaa, 0xbb, 0xcc, 0xdd],
            batch_index: 1,
            batch_total: 3,
        }),
    );
    monitor.set_shader_compile_activity(
        20,
        Some(ShaderCompileActivity {
            kind: ShaderCompileKind::Compute,
            digest_prefix: [0x11, 0x22, 0x33, 0x44],
            batch_index: 1,
            batch_total: 2,
        }),
    );

    let Some(both_active) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot with two active compiles");
    };
    assert_eq!(
        both_active.active_shader_compile.map(|p| p.digest_prefix),
        Some([0xaa, 0xbb, 0xcc, 0xdd])
    );

    monitor.set_shader_compile_activity(20, None);
    let Some(after_second_clear) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot after clearing second token");
    };
    assert_eq!(
        after_second_clear
            .active_shader_compile
            .map(|p| p.digest_prefix),
        Some([0xaa, 0xbb, 0xcc, 0xdd])
    );

    monitor.set_shader_compile_activity(
        30,
        Some(ShaderCompileActivity {
            kind: ShaderCompileKind::Compute,
            digest_prefix: [0x55, 0x66, 0x77, 0x88],
            batch_index: 2,
            batch_total: 2,
        }),
    );
    monitor.set_shader_compile_activity(10, None);
    let Some(after_first_clear) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot after clearing oldest token");
    };
    assert_eq!(
        after_first_clear
            .active_shader_compile
            .map(|p| (p.kind, p.digest_prefix)),
        Some((PipelineKind::Compute, [0x55, 0x66, 0x77, 0x88]))
    );

    monitor.set_shader_compile_activity(30, None);
    let Some(all_cleared) = monitor.poll_snapshot() else {
        panic!("expected HUD snapshot after clearing all tokens");
    };
    assert_eq!(all_cleared.active_shader_compile, None);
    assert_eq!(all_cleared.activity, HudActivityState::Idle);

    monitor.shutdown();
}

#[test]
fn hud_reports_sub_one_fps_and_live_elapsed_ms_during_long_frames() {
    let monitor = LiveMonitor::start(MonitorConfig {
        socket_path: None,
        missing_apis_path: None,
        env_dx_trace: false,
        hud_visible: true,
    });
    let base = Instant::now() + Duration::from_secs(1);
    let poll = |ms: u64| match monitor.poll_snapshot_at(base + Duration::from_millis(ms)) {
        Some(snap) => snap,
        None => panic!("expected HUD snapshot at +{ms}ms"),
    };

    let before_present = poll(0);
    assert_eq!(before_present.fps, 0.0);
    assert_eq!(before_present.frame_ms, 0.0);
    assert_eq!(before_present.activity, HudActivityState::Idle);

    monitor.record_dx_metric(DxMetricKind::Present, 1);
    let first_present = poll(100);
    assert_eq!(first_present.activity, HudActivityState::Rendering);
    assert!((first_present.frame_ms - 100.0).abs() < 1e-6);

    let mid_frame = poll(1_300);
    assert!((mid_frame.frame_ms - 1_200.0).abs() < 1e-6);
    assert!((mid_frame.fps - (1_000.0 / 1_200.0)).abs() < 1e-6);
    assert_eq!(mid_frame.activity, HudActivityState::Idle);

    monitor.record_dx_metric(DxMetricKind::Present, 1);
    let second_present = poll(2_500);
    assert_eq!(second_present.activity, HudActivityState::Rendering);
    assert!((second_present.frame_ms - 2_400.0).abs() < 1e-6);
    assert!((second_present.fps - (1_000.0 / 2_400.0)).abs() < 1e-6);

    let after_second = poll(2_900);
    assert!((after_second.frame_ms - 2_400.0).abs() < 1e-6);
    assert!((after_second.fps - (1_000.0 / 2_400.0)).abs() < 1e-6);

    let stalled_frame = poll(5_700);
    assert!((stalled_frame.frame_ms - 3_200.0).abs() < 1e-6);
    assert!((stalled_frame.fps - (1_000.0 / 3_200.0)).abs() < 1e-6);
    monitor.shutdown();
}

#[test]
fn hud_reports_gpu_busy_for_non_present_work_and_idle_only_when_quiet() {
    let monitor = LiveMonitor::start(MonitorConfig {
        socket_path: None,
        missing_apis_path: None,
        env_dx_trace: false,
        hud_visible: true,
    });
    let base = Instant::now() + Duration::from_secs(1);
    let poll = |ms: u64| match monitor.poll_snapshot_at(base + Duration::from_millis(ms)) {
        Some(snap) => snap,
        None => panic!("expected HUD snapshot at +{ms}ms"),
    };
    drop(poll(0));

    let gpu_cases = [
        (DxMetricKind::Submit, 2),
        (DxMetricKind::Draw, 1),
        (DxMetricKind::DrawIndexed, 5),
        (DxMetricKind::Dispatch, 1),
        (DxMetricKind::DispatchMesh, 1),
        (DxMetricKind::ExecuteIndirect, 1),
        (DxMetricKind::UmaUpload, 1),
        (DxMetricKind::UmaUploadBytes, 4096),
        (DxMetricKind::CreatePso, 1),
        (DxMetricKind::CreateResource, 1),
        (DxMetricKind::PageMappingBatch, 1),
        (DxMetricKind::CopyTexture, 1),
        (DxMetricKind::CopyBuffer, 1),
        (DxMetricKind::Clear, 1),
    ];
    for (idx, (kind, count)) in gpu_cases.into_iter().enumerate() {
        let offset = u64::try_from(idx + 1).unwrap_or(1) * 100;
        monitor.record_dx_metric(kind, count);
        assert_eq!(poll(offset).activity, HudActivityState::GpuBusy);
    }

    assert_eq!(poll(2_000).activity, HudActivityState::Idle);
    monitor.record_io(IoMetricKind::DecompressOut, 1, 8192);
    assert_eq!(poll(2_100).activity, HudActivityState::StreamingIo);
    monitor.shutdown();
}
