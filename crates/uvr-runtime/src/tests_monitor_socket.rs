// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;
use serde::Deserialize;
use uvr_bridge_abi::BridgeStatus;
use uvr_runtime_core::{
    AudioPlaybackTelemetry, DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent,
    MissingApiKind, TelemetryConsumerSlot, TelemetrySink,
};

use crate::monitor::LiveMonitor;
use crate::monitor_socket_client::MonitorClient;
use crate::reactor_wake::{EventFdWaker, timespec_until};
use crate::state::{reinit_runtime, reset_runtime};
use crate::tests_monitor::{
    PersistedMissingEntry, parse_json, read_string_checked, snapshot_checked, start_monitor,
};
use crate::tests_monitor_hud::TempMonitorDir;

#[derive(Debug, Deserialize)]
struct WireDxTotals {
    present: u64,
    draw_indexed: u64,
    shader_cache_hit: u64,
}

#[derive(Debug, Deserialize)]
struct WireIoTotals {
    read_ops: u64,
    read_bytes: u64,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct WireAudioTotals {
    underruns: u64,
    ring_fill_frames: u64,
    ring_target_frames: u64,
    tick_to_submit_us: u64,
    late_ticks: u64,
    lost_ticks: u64,
}

#[derive(Debug, Deserialize)]
struct WireMetricsMsg {
    #[serde(rename = "type")]
    msg_type: String,
    dx: WireDxTotals,
    io: WireIoTotals,
    audio: WireAudioTotals,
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

fn start_socket_monitor(sock_path: PathBuf) -> Arc<LiveMonitor> {
    start_monitor(Some(sock_path), None)
}

fn close_and_wait_server_eof(writer: UnixStream, mut reader: BufReader<UnixStream>) {
    if let Err(err) = writer.shutdown(Shutdown::Write) {
        panic!("failed shutting down client write half: {err}");
    }
    let mut drain = String::new();
    loop {
        drain.clear();
        match reader.read_line(&mut drain) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => panic!("failed waiting for server EOF: {err}"),
        }
    }
    drop(reader);
    drop(writer);
}

#[test]
fn live_monitor_socket_streams_metrics_dx_trace_missing_and_cleans_up() {
    let dir = TempMonitorDir::new("sock");
    let sock_path = dir.path.join("monitor.sock");
    let monitor = start_socket_monitor(sock_path.clone());
    assert!(sock_path.exists());
    assert!(!monitor.dx_trace_enabled());

    monitor.record_dx_metric(DxMetricKind::Present, 4);
    monitor.record_dx_metric(DxMetricKind::DrawIndexed, 9);
    monitor.record_dx_metric(DxMetricKind::ShaderCacheHit, 3);
    monitor.record_io(IoMetricKind::Read, 2, 8192);
    monitor.record_io(IoMetricKind::InflightStart, 1, 0);
    monitor.record_audio_playback(AudioPlaybackTelemetry {
        underruns: 3,
        ring_fill_frames: 2048,
        ring_target_frames: 3072,
        tick_to_submit_us: 1500,
        late_ticks: 2,
        lost_ticks: 1,
    });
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
    assert_eq!(initial.dx.shader_cache_hit, 3);
    assert_eq!(initial.io.read_ops, 2);
    assert_eq!(initial.io.read_bytes, 8192);
    assert_eq!(
        initial.audio,
        WireAudioTotals {
            underruns: 3,
            ring_fill_frames: 2048,
            ring_target_frames: 3072,
            tick_to_submit_us: 1500,
            late_ticks: 2,
            lost_ticks: 1,
        }
    );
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

    close_and_wait_server_eof(writer, reader);
    assert!(!monitor.dx_trace_enabled());

    monitor.shutdown();
    assert!(!sock_path.exists());
}

#[test]
fn live_monitor_restarts_on_same_socket_and_reinit_runtime_succeeds() {
    let dir = TempMonitorDir::new("restart");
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

fn wait_for_peer_hup(stream: &UnixStream, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if Instant::now() >= deadline {
            return false;
        }
        let ts = timespec_until(deadline);
        let mut fds = [PollFd::new(stream, PollFlags::empty())];
        match poll(&mut fds, Some(&ts)) {
            Ok(0) => return false,
            Ok(_) => {
                if fds[0].revents().intersects(PollFlags::HUP | PollFlags::ERR) {
                    return true;
                }
            }
            Err(Errno::INTR) => {}
            Err(err) => panic!("failed polling for peer disconnect: {err}"),
        }
    }
}

#[test]
fn live_monitor_evicts_unread_stalled_client_and_shuts_down_promptly() {
    let dir = TempMonitorDir::new("stalled");
    let sock_path = dir.path.join("monitor.sock");
    let monitor = start_socket_monitor(sock_path.clone());

    let mut stalled = match UnixStream::connect(&sock_path) {
        Ok(stream) => stream,
        Err(err) => panic!("failed connecting stalled client: {err}"),
    };
    write_checked(&mut stalled, b"trace dx\n");

    let (mut probe_writer, mut probe_reader) = connect_client(&sock_path);
    let probe_initial: WireMetricsMsg = parse_json(&read_line_checked(&mut probe_reader));
    assert_eq!(probe_initial.msg_type, "metrics");
    write_checked(&mut probe_writer, b"snapshot\n");
    let probe_ack: WireMetricsMsg = parse_json(&read_line_checked(&mut probe_reader));
    assert_eq!(probe_ack.msg_type, "metrics");
    assert!(monitor.dx_trace_enabled());
    close_and_wait_server_eof(probe_writer, probe_reader);
    assert!(monitor.dx_trace_enabled());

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
    let snap = snapshot_checked(&monitor, &mut baseline);
    assert!(snap.dx_trace_dropped > 0);

    assert!(wait_for_peer_hup(&stalled, Duration::from_secs(3)));
    assert!(!monitor.dx_trace_enabled());
    drop(stalled);

    let mut stalled_for_shutdown = match UnixStream::connect(&sock_path) {
        Ok(stream) => stream,
        Err(err) => panic!("failed connecting second stalled client: {err}"),
    };
    write_checked(&mut stalled_for_shutdown, b"trace dx\n");

    let stop_started = Instant::now();
    monitor.shutdown();
    assert!(stop_started.elapsed() < Duration::from_secs(3));
    assert!(!sock_path.exists());
    drop(stalled_for_shutdown);
}

#[test]
fn monitor_socket_client_suppresses_pollin_reads_while_outbound_write_pending() {
    let monitor = start_monitor(None, None);
    let (server_stream, mut peer_stream) = match UnixStream::pair() {
        Ok(pair) => pair,
        Err(err) => panic!("failed creating unix stream pair: {err}"),
    };
    if let Err(err) = server_stream.set_nonblocking(true) {
        panic!("failed setting server stream nonblocking: {err}");
    }
    if let Err(err) = peer_stream.set_nonblocking(true) {
        panic!("failed setting peer stream nonblocking: {err}");
    }
    let waker = match EventFdWaker::new() {
        Ok(waker) => waker,
        Err(err) => panic!("failed creating eventfd waker: {err}"),
    };

    let mut client = MonitorClient::new(1, &monitor.client, server_stream);
    assert!(!client.has_pending_write());
    assert_eq!(client.poll_flags(), PollFlags::IN);

    let mut attempts = 0usize;
    while !client.has_pending_write() {
        assert!(
            attempts < 4_096,
            "failed filling socket send buffer to trigger backpressure"
        );
        if let Err(err) = client.queue_metrics_snapshot() {
            panic!("failed queueing snapshot: {err}");
        }
        assert!(client.flush_writes());
        attempts += 1;
    }

    assert!(client.has_pending_write());
    assert_eq!(client.poll_flags(), PollFlags::OUT);
    assert!(!client.poll_flags().contains(PollFlags::IN));

    write_checked(&mut peer_stream, b"trace dx\n");
    assert!(client.read_and_process(&waker));
    assert!(!monitor.dx_trace_enabled());

    let mut scratch = [0u8; 4096];
    loop {
        match peer_stream.read(&mut scratch) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
            Err(err) => panic!("failed draining peer stream: {err}"),
        }
    }
    assert!(client.flush_writes());
    assert!(!client.has_pending_write());
    assert_eq!(client.poll_flags(), PollFlags::IN);

    assert!(client.read_and_process(&waker));
    assert!(monitor.dx_trace_enabled());

    drop(client);
    assert!(!monitor.dx_trace_enabled());
    drop(peer_stream);
    monitor.shutdown();
}

#[test]
fn live_monitor_socket_discards_overlong_command_through_newline() {
    let dir = TempMonitorDir::new("overlong");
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

#[test]
fn audio_telemetry_consumer_wires_to_live_monitor_and_serializes_nonzero_updates() {
    let dir = TempMonitorDir::new("audio_e2e");
    let sock_path = dir.path.join("monitor.sock");
    let monitor = start_socket_monitor(sock_path.clone());

    let store = uvr_hle_registry::build_store();
    let consumers = match store.all::<TelemetryConsumerSlot>() {
        Ok(list) => list,
        Err(err) => panic!("failed querying telemetry consumers: {err}"),
    };
    assert!(!consumers.is_empty());
    let sink: Arc<dyn TelemetrySink> = Arc::clone(&monitor) as Arc<dyn TelemetrySink>;
    for consumer in &consumers {
        consumer.attach_telemetry(Arc::clone(&sink));
    }

    let first = AudioPlaybackTelemetry {
        underruns: 2,
        ring_fill_frames: 1536,
        ring_target_frames: 5120,
        tick_to_submit_us: 8250,
        late_ticks: 4,
        lost_ticks: 1,
    };
    sink.record_audio_playback(first);

    let (mut writer, mut reader) = connect_client(&sock_path);
    let msg1: WireMetricsMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(
        msg1.audio,
        WireAudioTotals {
            underruns: 2,
            ring_fill_frames: 1536,
            ring_target_frames: 5120,
            tick_to_submit_us: 8250,
            late_ticks: 4,
            lost_ticks: 1,
        }
    );

    let updated = AudioPlaybackTelemetry {
        underruns: 5,
        ring_fill_frames: 4096,
        ring_target_frames: 8192,
        tick_to_submit_us: 12_400,
        late_ticks: 7,
        lost_ticks: 2,
    };
    sink.record_audio_playback(updated);
    write_checked(&mut writer, b"snapshot\n");
    let msg2: WireMetricsMsg = parse_json(&read_line_checked(&mut reader));
    assert_eq!(
        msg2.audio,
        WireAudioTotals {
            underruns: 5,
            ring_fill_frames: 4096,
            ring_target_frames: 8192,
            tick_to_submit_us: 12_400,
            late_ticks: 7,
            lost_ticks: 2,
        }
    );

    close_and_wait_server_eof(writer, reader);
    monitor.shutdown();
    assert!(!sock_path.exists());
}
