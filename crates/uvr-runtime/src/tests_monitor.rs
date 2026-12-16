// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;
use uvr_bridge_abi::BridgeStatus;
use uvr_runtime_core::{
    DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent, MissingApiKind, TelemetrySink,
};

use crate::monitor::{LiveMonitor, MonitorConfig};
use crate::state::{reinit_runtime, reset_runtime};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("uvr-monitor-test-{label}-{}-{seq}", process::id()));
        if let Err(err) = fs::create_dir_all(&path) {
            panic!("failed creating temp test dir {}: {err}", path.display());
        }
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "uvr-runtime test cleanup failed for {}: {err}",
                self.path.display()
            );
        }
    }
}

#[derive(Debug, Deserialize)]
struct PersistedMissingFile {
    entries: Vec<PersistedMissingEntry>,
}

#[derive(Debug, Deserialize)]
struct PersistedMissingEntry {
    module: String,
    kind: String,
    api_id: Option<String>,
    iid: Option<String>,
    symbol: Option<String>,
    count: u64,
    first_seen_ms: u64,
    last_seen_ms: u64,
}

#[derive(Debug, Deserialize)]
struct WireDxTotals {
    present: u64,
    draw_indexed: u64,
}

#[derive(Debug, Deserialize)]
struct WireIoTotals {
    read_ops: u64,
    read_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct WireMetricsMsg {
    #[serde(rename = "type")]
    msg_type: String,
    dx: WireDxTotals,
    io: WireIoTotals,
    xcrd_inflight: u64,
    dx_trace_dropped: u64,
    missing_api_unique: usize,
    missing_api_total: u64,
}

#[derive(Debug, Deserialize)]
struct WireTraceMsg {
    #[serde(rename = "type")]
    msg_type: String,
    op: String,
    handle: u64,
    args: [u64; 3],
}

#[derive(Debug, Deserialize)]
struct WireMissingMsg {
    #[serde(rename = "type")]
    msg_type: String,
    entries: Vec<PersistedMissingEntry>,
}

fn connect_client(sock_path: &Path) -> (UnixStream, BufReader<UnixStream>) {
    let writer = match UnixStream::connect(sock_path) {
        Ok(stream) => stream,
        Err(err) => panic!("failed connecting to monitor socket: {err}"),
    };
    if let Err(err) = writer.set_read_timeout(Some(Duration::from_secs(5))) {
        panic!("failed setting socket read timeout: {err}");
    }
    let reader_stream = match writer.try_clone() {
        Ok(cloned) => cloned,
        Err(err) => panic!("failed cloning unix stream: {err}"),
    };
    (writer, BufReader::new(reader_stream))
}

fn write_checked(stream: &mut UnixStream, bytes: &[u8]) {
    if let Err(err) = stream.write_all(bytes) {
        panic!("failed writing to monitor socket: {err}");
    }
}

fn read_line_checked(reader: &mut BufReader<UnixStream>) -> String {
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => panic!("unexpected EOF from monitor socket"),
        Ok(_) => line,
        Err(err) => panic!("failed reading line from monitor socket: {err}"),
    }
}

fn parse_json<T: for<'de> Deserialize<'de>>(text: &str) -> T {
    match serde_json::from_str(text) {
        Ok(parsed) => parsed,
        Err(err) => panic!("invalid JSON `{text}`: {err}"),
    }
}

fn start_monitor(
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

fn start_socket_monitor(sock_path: PathBuf) -> Arc<LiveMonitor> {
    start_monitor(Some(sock_path), None)
}

fn read_string_checked(path: &Path) -> String {
    match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) => panic!("failed reading {}: {err}", path.display()),
    }
}

fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while !pred() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    true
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
    let snap = monitor.build_metrics_snapshot(&mut baseline);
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
    let dir = TempDirGuard::new("missing");
    let json_path = dir.path.join("logs").join("missing-apis.json");
    let monitor = start_monitor(None, Some(json_path.clone()));

    let event = MissingApiEvent {
        module: "uvr-hle-user",
        kind: MissingApiKind::QueryApiImpl,
        api_id: Some("11111111-2222-3333-4444-555555555555"),
        iid: Some("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
        symbol: None,
    };
    monitor.record_missing_api(event);
    assert_eq!(monitor.missing_apis_snapshot().len(), 1);
    assert!(!json_path.exists());
    assert!(wait_until(Duration::from_secs(3), || json_path.exists()));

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
fn live_monitor_socket_streams_metrics_dx_trace_missing_and_cleans_up() {
    let dir = TempDirGuard::new("sock");
    let sock_path = dir.path.join("monitor.sock");
    let monitor = start_socket_monitor(sock_path.clone());
    assert!(sock_path.exists());
    assert!(!monitor.dx_trace_enabled());

    monitor.record_dx_metric(DxMetricKind::Present, 4);
    monitor.record_dx_metric(DxMetricKind::DrawIndexed, 9);
    monitor.record_io(IoMetricKind::Read, 2, 8192);
    monitor.record_io(IoMetricKind::InflightStart, 1, 0);
    monitor.record_missing_api(MissingApiEvent {
        module: "custom.dll",
        kind: MissingApiKind::UnimplementedSymbol,
        api_id: None,
        iid: None,
        symbol: Some("MissingExport"),
    });

    let (mut writer, mut reader) = connect_client(&sock_path);
    let initial: WireMetricsMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(initial.msg_type, "metrics");
    assert_eq!(initial.dx.present, 4);
    assert_eq!(initial.dx.draw_indexed, 9);
    assert_eq!(initial.io.read_ops, 2);
    assert_eq!(initial.io.read_bytes, 8192);
    assert_eq!(initial.xcrd_inflight, 1);
    assert_eq!(initial.dx_trace_dropped, 0);
    assert_eq!(initial.missing_api_unique, 1);
    assert_eq!(initial.missing_api_total, 1);

    write_checked(&mut writer, b"trace dx\nsnapshot\n");
    let ack: WireMetricsMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(ack.msg_type, "metrics");
    assert!(monitor.dx_trace_enabled());

    monitor.record_dx_trace(DxTraceEvent {
        op: "DrawIndexedInstanced",
        handle: 0x1234,
        arg0: 36,
        arg1: 1,
        arg2: 0,
    });
    let trace: WireTraceMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(trace.msg_type, "dx_trace");
    assert_eq!(trace.op, "DrawIndexedInstanced");
    assert_eq!(trace.handle, 0x1234);
    assert_eq!(trace.args, [36, 1, 0]);

    write_checked(&mut writer, b"missing\n");
    let missing: WireMissingMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(missing.msg_type, "missing_apis");
    assert_eq!(missing.entries.len(), 1);
    assert_eq!(missing.entries[0].module, "custom.dll");
    assert_eq!(missing.entries[0].symbol.as_deref(), Some("MissingExport"));

    write_checked(&mut writer, b"trace off\nsnapshot\n");
    let off_metrics: WireMetricsMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(off_metrics.msg_type, "metrics");
    assert!(!monitor.dx_trace_enabled());

    write_checked(&mut writer, b"trace dx\nsnapshot\n");
    let resub_metrics: WireMetricsMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(resub_metrics.msg_type, "metrics");
    assert!(monitor.dx_trace_enabled());

    drop(reader);
    drop(writer);
    assert!(wait_until(Duration::from_secs(2), || {
        !monitor.dx_trace_enabled()
    }));

    monitor.shutdown();
    assert!(!sock_path.exists());
}

#[test]
fn live_monitor_restarts_on_same_socket_and_reinit_runtime_succeeds() {
    let dir = TempDirGuard::new("restart");
    let regular_file = dir.path.join("not-a-socket.txt");
    if let Err(err) = fs::write(&regular_file, b"keep-me") {
        panic!("failed creating regular file fixture: {err}");
    }
    start_socket_monitor(regular_file.clone()).shutdown();
    assert_eq!(read_string_checked(&regular_file), "keep-me");

    let sock_path = dir.path.join("monitor.sock");
    let first = start_socket_monitor(sock_path.clone());
    let (writer1, mut reader1) = connect_client(&sock_path);
    let msg1: WireMetricsMsg = parse_json(&read_line_checked(&mut reader1));
    assert_eq!(msg1.msg_type, "metrics");
    first.shutdown();
    drop(reader1);
    drop(writer1);
    assert!(!sock_path.exists());

    let second = start_socket_monitor(sock_path.clone());
    let (writer2, mut reader2) = connect_client(&sock_path);
    let msg2: WireMetricsMsg = parse_json(&read_line_checked(&mut reader2));
    assert_eq!(msg2.msg_type, "metrics");
    drop(reader2);
    drop(writer2);
    second.shutdown();
    assert!(!sock_path.exists());

    let guard = crate::tests::lock_runtime_tests();
    assert!(reinit_runtime().is_ok());
    assert!(reinit_runtime().is_ok());
    assert_eq!(reset_runtime(), BridgeStatus::Success);
    drop(guard);
}

#[test]
fn live_monitor_shutdown_completes_promptly_with_stalled_client() {
    let dir = TempDirGuard::new("stalled");
    let sock_path = dir.path.join("monitor.sock");
    let monitor = start_socket_monitor(sock_path.clone());

    let mut stalled = match UnixStream::connect(&sock_path) {
        Ok(stream) => stream,
        Err(err) => panic!("failed connecting stalled client: {err}"),
    };
    write_checked(&mut stalled, b"trace dx\n");
    assert!(wait_until(Duration::from_secs(2), || {
        monitor.dx_trace_enabled()
    }));

    for idx in 0..5_000u64 {
        monitor.record_dx_trace(DxTraceEvent {
            op: "DrawInstanced",
            handle: idx,
            arg0: 3,
            arg1: 1,
            arg2: 0,
        });
    }
    let mut baseline = None;
    let snap = monitor.build_metrics_snapshot(&mut baseline);
    assert!(snap.dx_trace_dropped > 0);

    let stop_started = Instant::now();
    monitor.shutdown();
    assert!(stop_started.elapsed() < Duration::from_secs(3));
    assert!(!sock_path.exists());
    drop(stalled);
}

#[test]
fn live_monitor_socket_discards_overlong_command_through_newline() {
    let dir = TempDirGuard::new("overlong");
    let sock_path = dir.path.join("monitor.sock");
    let monitor = start_socket_monitor(sock_path.clone());

    let (mut writer, mut reader) = connect_client(&sock_path);
    let initial: WireMetricsMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(initial.msg_type, "metrics");

    let mut payload = vec![b'a'; 1500];
    payload.extend_from_slice(b"trace dx\nmissing\n");
    write_checked(&mut writer, &payload);

    let reply: WireMissingMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(reply.msg_type, "missing_apis");
    assert!(!monitor.dx_trace_enabled());

    drop(reader);
    drop(writer);
    monitor.shutdown();
    assert!(!sock_path.exists());
}
