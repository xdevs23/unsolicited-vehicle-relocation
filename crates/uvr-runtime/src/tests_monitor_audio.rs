// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_runtime_core::{AudioPlaybackTelemetry, TelemetryConsumerSlot, TelemetrySink};

use crate::tests_monitor::parse_json;
use crate::tests_monitor_hud::TempMonitorDir;
use crate::tests_monitor_socket::{
    WireAudioTotals, WireMetricsMsg, close_and_wait_server_eof, connect_client, read_line_checked,
    start_socket_monitor, write_checked,
};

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
        silent_gap_blocks: 6,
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
            silent_gap_blocks: 6,
        }
    );

    let updated = AudioPlaybackTelemetry {
        underruns: 5,
        ring_fill_frames: 4096,
        ring_target_frames: 8192,
        tick_to_submit_us: 12_400,
        late_ticks: 7,
        lost_ticks: 2,
        silent_gap_blocks: 7,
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
            silent_gap_blocks: 7,
        }
    );

    close_and_wait_server_eof(writer, reader);
    monitor.shutdown();
    assert!(!sock_path.exists());
}
