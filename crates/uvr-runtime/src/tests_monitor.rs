// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, poll};
use rustix::fs::inotify;
use rustix::io::Errno;
use serde::Deserialize;
use uvr_runtime_core::{
    DxMetricKind, IoMetricKind, MissingApiEvent, MissingApiKind, TelemetrySink,
};

use crate::monitor::{LiveMonitor, MonitorConfig};
use crate::monitor_metrics::MetricsSnapshot;
use crate::monitor_metrics::RateBaseline;
use crate::reactor_wake::{EventFdWaker, timespec_until};
use crate::tests_monitor_hud::TempMonitorDir;

#[derive(Debug, Deserialize)]
pub(crate) struct PersistedMissingEntry {
    pub(crate) module: String,
    pub(crate) kind: String,
    pub(crate) api_id: Option<String>,
    pub(crate) iid: Option<String>,
    pub(crate) symbol: Option<String>,
    pub(crate) count: u64,
    pub(crate) first_seen_ms: u64,
    pub(crate) last_seen_ms: u64,
}

#[derive(Debug, Deserialize)]
struct PersistedMissingFile {
    entries: Vec<PersistedMissingEntry>,
}

pub(crate) fn parse_json<T: for<'de> Deserialize<'de>>(text: &str) -> T {
    match serde_json::from_str(text) {
        Ok(parsed) => parsed,
        Err(err) => panic!("invalid JSON `{text}`: {err}"),
    }
}

pub(crate) fn start_monitor(
    socket_path: Option<PathBuf>,
    missing_apis_path: Option<PathBuf>,
) -> Arc<LiveMonitor> {
    LiveMonitor::start(MonitorConfig {
        socket_path,
        missing_apis_path,
        env_dx_trace: false,
        hud_visible: true,
    })
}

pub(crate) fn read_string_checked(path: &Path) -> String {
    match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) => panic!("failed reading {}: {err}", path.display()),
    }
}

pub(crate) fn snapshot_checked(
    monitor: &LiveMonitor,
    baseline: &mut Option<RateBaseline>,
) -> MetricsSnapshot {
    match monitor.client.build_metrics_snapshot(baseline) {
        Some(snap) => snap,
        None => panic!("expected live monitor metrics snapshot"),
    }
}

fn wait_for_path_in_dir(dir: &Path, target: &Path, deadline: Instant) -> bool {
    let inotify_fd =
        match inotify::init(inotify::CreateFlags::NONBLOCK | inotify::CreateFlags::CLOEXEC) {
            Ok(fd) => fd,
            Err(err) => panic!("failed initializing inotify: {err}"),
        };
    if let Err(err) = inotify::add_watch(
        &inotify_fd,
        dir,
        inotify::WatchFlags::MOVED_TO | inotify::WatchFlags::CREATE,
    ) {
        panic!("failed watching {}: {err}", dir.display());
    }
    let mut drain_buf = [0u8; 512];
    loop {
        if target.exists() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        let ts = timespec_until(deadline);
        let mut fds = [PollFd::new(&inotify_fd, PollFlags::IN)];
        match poll(&mut fds, Some(&ts)) {
            Ok(0) => return target.exists(),
            Ok(_) => loop {
                match rustix::io::read(&inotify_fd, &mut drain_buf) {
                    Ok(0) | Err(Errno::AGAIN) => break,
                    Ok(_) | Err(Errno::INTR) => {}
                    Err(err) => panic!("failed reading inotify events: {err}"),
                }
            },
            Err(Errno::INTR) => {}
            Err(err) => panic!("failed polling inotify fd: {err}"),
        }
    }
}

fn wait_for_nested_file_created(
    parent_dir: &Path,
    child_dir: &Path,
    target: &Path,
    timeout: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    wait_for_path_in_dir(parent_dir, child_dir, deadline)
        && wait_for_path_in_dir(child_dir, target, deadline)
}

#[test]
fn live_monitor_accumulates_dx_io_and_recent_files_ring() {
    let monitor = start_monitor(None, None);

    for (kind, count) in [
        (DxMetricKind::Present, 2),
        (DxMetricKind::Submit, 3),
        (DxMetricKind::Draw, 5),
        (DxMetricKind::DrawIndexed, 7),
        (DxMetricKind::Dispatch, 11),
        (DxMetricKind::DispatchMesh, 12),
        (DxMetricKind::ExecuteIndirect, 13),
        (DxMetricKind::CopyTexture, 17),
        (DxMetricKind::CopyBuffer, 19),
        (DxMetricKind::Clear, 23),
        (DxMetricKind::CreatePso, 29),
        (DxMetricKind::CreateResource, 31),
        (DxMetricKind::PageMappingBatch, 37),
        (DxMetricKind::UmaUpload, 41),
        (DxMetricKind::UmaUploadBytes, 4300),
        (DxMetricKind::ShaderCompiled, 47),
        (DxMetricKind::ShaderCacheHit, 19),
    ] {
        monitor.record_dx_metric(kind, count);
    }

    monitor.record_io(IoMetricKind::Read, 4, 4096);
    monitor.record_io(IoMetricKind::Write, 2, 1024);
    monitor.record_io(IoMetricKind::DecompressIn, 1, 512);
    monitor.record_io(IoMetricKind::DecompressOut, 1, 2048);
    monitor.record_io(IoMetricKind::InflightStart, 3, 0);
    monitor.record_io(IoMetricKind::InflightDone, 1, 0);
    monitor.record_io(IoMetricKind::InflightDone, 10, 0);
    monitor.record_io(IoMetricKind::InflightStart, 2, 0);

    for idx in 0..35u64 {
        monitor.record_io_file(&format!("/game/pak_{idx}.bin"), 100 + idx);
    }
    monitor.record_io_file("/game/pak_5.bin", 500);

    let mut baseline = None;
    let snap = snapshot_checked(&monitor, &mut baseline);
    assert_eq!(snap.msg_type, "metrics");
    assert_eq!(snap.dx.present, 2);
    assert_eq!(snap.dx.submit, 3);
    assert_eq!(snap.dx.draw, 5);
    assert_eq!(snap.dx.draw_indexed, 7);
    assert_eq!(snap.dx.dispatch, 11);
    assert_eq!(snap.dx.dispatch_mesh, 12);
    assert_eq!(snap.dx.execute_indirect, 13);
    assert_eq!(snap.dx.copy_texture, 17);
    assert_eq!(snap.dx.copy_buffer, 19);
    assert_eq!(snap.dx.clear, 23);
    assert_eq!(snap.dx.create_pso, 29);
    assert_eq!(snap.dx.create_resource, 31);
    assert_eq!(snap.dx.page_mapping_batch, 37);
    assert_eq!(snap.dx.uma_upload, 41);
    assert_eq!(snap.dx.uma_upload_bytes, 4300);
    assert_eq!(snap.dx.shader_compiled, 47);
    assert_eq!(snap.dx.shader_cache_hit, 19);
    assert_eq!(snap.dx_trace_dropped, 0);

    assert_eq!(snap.io.read_ops, 4);
    assert_eq!(snap.io.read_bytes, 4096);
    assert_eq!(snap.io.write_ops, 2);
    assert_eq!(snap.io.write_bytes, 1024);
    assert_eq!(snap.io.decomp_in_bytes, 512);
    assert_eq!(snap.io.decomp_out_bytes, 2048);
    assert_eq!(snap.io.inflight, 2);
    assert_eq!(snap.xcrd_inflight, 2);

    assert_eq!(snap.recent_files.len(), 32);
    assert_eq!(snap.recent_files[0].path, "/game/pak_3.bin");
    let Some(last) = snap.recent_files.last() else {
        panic!("recent_files should not be empty");
    };
    assert_eq!(last.path, "/game/pak_5.bin");
    assert_eq!(last.read_ops, 2);
    assert_eq!(last.total_bytes, 605);
    monitor.shutdown();
}

#[test]
fn live_monitor_deduplicates_and_flushes_missing_apis_in_background_and_shutdown() {
    let dir = TempMonitorDir::new("missing");
    let logs_dir = dir.path.join("logs");
    let json_path = logs_dir.join("missing-apis.json");
    assert!(!logs_dir.exists());
    let monitor = start_monitor(None, Some(json_path.clone()));

    let event = MissingApiEvent {
        module: "uvr-hle-user",
        kind: MissingApiKind::QueryApiImpl,
        api_id: Some("11111111-2222-3333-4444-555555555555"),
        iid: Some("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
        symbol: None,
    };
    monitor.record_missing_api(event);
    let Some(snapshot) = monitor.client.missing_apis_snapshot() else {
        panic!("expected missing APIs snapshot");
    };
    assert_eq!(snapshot.len(), 1);
    assert!(!json_path.exists());
    assert!(wait_for_nested_file_created(
        &dir.path,
        &logs_dir,
        &json_path,
        Duration::from_secs(3)
    ));

    let parsed_first: PersistedMissingFile = parse_json(&read_string_checked(&json_path));
    assert_eq!(parsed_first.entries.len(), 1);
    assert_eq!(parsed_first.entries[0].count, 1);
    assert_eq!(parsed_first.entries[0].kind, "query_api_impl");

    monitor.record_missing_api(event);
    monitor.record_missing_api(event);
    monitor.record_missing_api(MissingApiEvent {
        module: "uvr-hle-d3d12x",
        kind: MissingApiKind::TrapSlot,
        api_id: None,
        iid: None,
        symbol: Some("ID3D12Device::slot_99"),
    });
    monitor.shutdown();

    let parsed_final: PersistedMissingFile = parse_json(&read_string_checked(&json_path));
    assert_eq!(parsed_final.entries.len(), 2);

    let Some(user_entry) = parsed_final
        .entries
        .iter()
        .find(|e| e.module == "uvr-hle-user")
    else {
        panic!("missing uvr-hle-user entry");
    };
    assert_eq!(user_entry.count, 3);
    assert_eq!(
        user_entry.api_id.as_deref(),
        Some("11111111-2222-3333-4444-555555555555")
    );
    assert_eq!(
        user_entry.iid.as_deref(),
        Some("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
    );
    assert!(user_entry.last_seen_ms >= user_entry.first_seen_ms);

    let Some(dx_entry) = parsed_final
        .entries
        .iter()
        .find(|e| e.module == "uvr-hle-d3d12x")
    else {
        panic!("missing uvr-hle-d3d12x entry");
    };
    assert_eq!(dx_entry.kind, "trap_slot");
    assert_eq!(dx_entry.symbol.as_deref(), Some("ID3D12Device::slot_99"));
    assert_eq!(dx_entry.count, 1);
}

#[test]
fn live_monitor_preserves_missing_apis_recorded_immediately_before_shutdown() {
    let dir = TempMonitorDir::new("shutdown_flush");
    let json_path = dir.path.join("logs").join("missing-apis.json");
    let monitor = start_monitor(None, Some(json_path.clone()));

    for idx in 0..10u32 {
        let sym = format!("ExportBeforeShutdown_{idx}");
        monitor.record_missing_api(MissingApiEvent {
            module: "uvr-hle-user",
            kind: MissingApiKind::UnimplementedSymbol,
            api_id: None,
            iid: None,
            symbol: Some(&sym),
        });
    }
    monitor.shutdown();

    let parsed: PersistedMissingFile = parse_json(&read_string_checked(&json_path));
    assert_eq!(parsed.entries.len(), 10);
    for idx in 0..10u32 {
        let expected = format!("ExportBeforeShutdown_{idx}");
        assert!(
            parsed
                .entries
                .iter()
                .any(|entry| entry.symbol.as_deref() == Some(expected.as_str()) && entry.count == 1)
        );
    }
}

#[test]
fn live_monitor_prunes_dead_dx_trace_subscriber_on_next_emit() {
    let monitor = start_monitor(None, None);
    let waker = match EventFdWaker::new() {
        Ok(waker) => waker,
        Err(err) => panic!("failed creating test eventfd waker: {err}"),
    };
    let Some((guard, receiver)) = monitor.client.subscribe_dx_trace(waker) else {
        panic!("expected dx trace subscription");
    };
    assert!(monitor.dx_trace_enabled());

    drop(receiver);
    monitor.record_dx_trace(uvr_runtime_core::DxTraceEvent {
        op: "DrawInstanced",
        handle: 0x42,
        arg0: 3,
        arg1: 1,
        arg2: 0,
    });

    let mut baseline = None;
    let snap = snapshot_checked(&monitor, &mut baseline);
    assert!(!monitor.dx_trace_enabled());
    assert_eq!(snap.dx_trace_dropped, 0);

    drop(guard);
    monitor.shutdown();
}
