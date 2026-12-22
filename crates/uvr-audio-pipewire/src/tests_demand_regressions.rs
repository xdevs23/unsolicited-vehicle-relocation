// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::time::Duration;

use uvr_runtime_core::{
    AudioPlaybackTelemetry, DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent,
    ShaderCompileActivity, TelemetrySink,
};

use crate::rt_process::{DECLICK_FADE_IN_FRAMES, RT_RING_CAPACITY, STEREO_CHANNELS};
use crate::tests_demand::{OTHER_VOICE, PERIOD_FRAMES, STEP, Simulation, VOICE};

struct TelemetryCapture {
    tx: std::sync::mpsc::Sender<AudioPlaybackTelemetry>,
}

impl TelemetrySink for TelemetryCapture {
    fn metrics_enabled(&self) -> bool {
        true
    }

    fn record_dx_metric(&self, _: DxMetricKind, _: u64) {}

    fn dx_trace_enabled(&self) -> bool {
        false
    }

    fn record_dx_trace(&self, _: DxTraceEvent<'_>) {}

    fn record_io(&self, _: IoMetricKind, _: u64, _: u64) {}

    fn record_io_file(&self, _: &str, _: u64) {}

    fn record_audio_playback(&self, playback: AudioPlaybackTelemetry) {
        assert!(self.tx.send(playback).is_ok());
    }

    fn record_missing_api(&self, _: MissingApiEvent<'_>) {}

    fn set_shader_compile_activity(&self, _: u64, _: Option<ShaderCompileActivity>) {}
}

#[test]
fn short_clip_from_attached_source_plays_and_drains_without_underrun() {
    let mut sim = Simulation::new(1024);
    sim.attach(VOICE, 0.5, Duration::ZERO, 1);
    let clip_frames = 2 * PERIOD_FRAMES;
    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.5; clip_frames * STEREO_CHANNELS])],
        sim.origin,
        sim.device_clock(),
    );
    sim.guest(VOICE).busy_until = Some(Duration::MAX);
    sim.service();
    assert!(clip_frames < sim.target());

    sim.run_for(Duration::from_millis(500));
    assert!(!sim.is_playing());
    assert_eq!(sim.underruns(), 0);
    let steady = sim
        .played
        .iter()
        .filter(|&&s| (s - 0.5).abs() < 1e-6)
        .count();
    assert!(steady >= clip_frames - DECLICK_FADE_IN_FRAMES);
    let telemetry = sim.feeder.telemetry(Some(&sim.feed), sim.underruns());
    assert_eq!(telemetry.lost_ticks, 1);
}

#[test]
fn spaced_60ms_stalls_every_3s_and_10s_never_re_underrun_after_learning() {
    for quantum in [256, 1024] {
        for spacing_periods in [300u64, 1000u64] {
            let mut sim = Simulation::new(quantum);
            sim.attach_with_warmup(VOICE, 0.5, Duration::ZERO, spacing_periods, 0);
            sim.run_for(Duration::from_secs(2));
            assert!(sim.is_playing());
            assert_eq!(sim.underruns(), 0);

            sim.guest(VOICE).stall = Duration::from_millis(60);
            sim.guest(VOICE).stall_after = sim.guest(VOICE).answered + 1;
            sim.run_for(Duration::from_secs(2));
            let after_first = sim.underruns();
            assert!(
                after_first <= 1,
                "quantum {quantum} spacing {spacing_periods} underran {after_first} times initially"
            );

            sim.run_for(Duration::from_secs(25));
            assert!(sim.is_playing());
            assert_eq!(
                sim.underruns(),
                after_first,
                "quantum {quantum} spacing {spacing_periods} re-underran on spaced stall"
            );
        }
    }
}

#[test]
fn single_500ms_outlier_hitch_stays_bounded_and_recovers_promptly() {
    let mut sim = Simulation::new(256);
    sim.attach_with_warmup(VOICE, 0.5, Duration::ZERO, 1, 0);
    sim.run_for(Duration::from_secs(2));
    let baseline_target = sim.target();
    assert_eq!(sim.underruns(), 0);

    sim.guest(VOICE).stall = Duration::from_millis(500);
    sim.guest(VOICE).stall_every = u64::MAX;
    sim.guest(VOICE).stall_after = sim.guest(VOICE).answered + 1;
    sim.run_for(Duration::from_secs(2));
    assert!(sim.is_playing());
    assert!(sim.target() <= RT_RING_CAPACITY.get() / 2);
    assert!(sim.target() > baseline_target);

    sim.guest(VOICE).stall = Duration::ZERO;
    sim.run_for(Duration::from_secs(16));
    assert_eq!(sim.target(), baseline_target);
}

#[test]
fn healthy_8ms_guest_at_1024_quantum_has_zero_lost_and_late_ticks() {
    let mut sim = Simulation::new(1024);
    sim.attach_with_warmup(VOICE, 0.5, Duration::from_millis(8), 1, 0);
    sim.run_for(Duration::from_secs(10));
    assert!(sim.is_playing());
    assert_eq!(sim.underruns(), 0);
    assert_eq!(sim.guest(VOICE).event.coalesced.load(Ordering::Acquire), 0);
    let telemetry = sim.feeder.telemetry(Some(&sim.feed), sim.underruns());
    assert_eq!((telemetry.late_ticks, telemetry.lost_ticks), (0, 0));
}

#[test]
fn quiet_attached_source_does_not_inflate_lost_ticks_forever() {
    let mut sim = Simulation::new(1024);
    sim.attach_with_warmup(VOICE, 0.5, Duration::from_secs(60), 1, 0);
    sim.run_for(Duration::from_secs(5));
    let telemetry = sim.feeder.telemetry(Some(&sim.feed), sim.underruns());
    assert_eq!(telemetry.lost_ticks, 1);
    assert_eq!(sim.underruns(), 0);
}

#[test]
fn empty_render_pass_advances_at_realtime_speed_with_zero_lost_ticks() {
    let mut sim = Simulation::new(1024);
    sim.attach(VOICE, 0.0, Duration::ZERO, 1);
    sim.guest(VOICE).empty_quantum = true;
    sim.run_for(Duration::from_secs(4));
    let answered = sim.guest(VOICE).answered;
    assert!(
        (398..=406).contains(&answered),
        "expected ~400 quanta in 4s, got {answered}"
    );
    let telemetry = sim.feeder.telemetry(Some(&sim.feed), sim.underruns());
    assert_eq!(telemetry.lost_ticks, 0);
    assert_eq!(sim.underruns(), 0);
}

#[test]
fn two_source_multi_voice_join_loses_zero_frames() {
    const JOINED_VOICE: u64 = 77;
    let mut sim = Simulation::new(1024);
    sim.attach(VOICE, 0.25, Duration::ZERO, 1);
    sim.attach(OTHER_VOICE, 0.1, Duration::ZERO, 1);
    sim.guest(VOICE).busy_until = Some(Duration::MAX);
    sim.guest(OTHER_VOICE).busy_until = Some(Duration::MAX);

    let clock = sim.device_clock();
    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.25; 2 * PERIOD_FRAMES * STEREO_CHANNELS])],
        sim.origin,
        clock,
    );
    sim.feeder.submit(
        VOICE,
        &[
            (VOICE, vec![0.25; PERIOD_FRAMES * STEREO_CHANNELS]),
            (JOINED_VOICE, vec![0.5; PERIOD_FRAMES * STEREO_CHANNELS]),
        ],
        sim.origin,
        clock,
    );
    sim.feeder.submit(
        OTHER_VOICE,
        &[(OTHER_VOICE, vec![0.1; 3 * PERIOD_FRAMES * STEREO_CHANNELS])],
        sim.origin,
        clock,
    );
    sim.feeder.detach_source(VOICE);
    sim.feeder.detach_source(OTHER_VOICE);
    sim.service();
    sim.run_for(Duration::from_millis(200));

    let joined_frames = sim
        .played
        .iter()
        .filter(|&&s| (s - 0.85).abs() < 1e-5)
        .count();
    assert_eq!(joined_frames, PERIOD_FRAMES);
    assert_eq!(sim.underruns(), 0);
}

#[test]
fn non_event_active_stream_gets_prefill_and_counts_underruns_until_deactivated() {
    let mut sim = Simulation::new(1024);
    sim.feeder.activate_stream(VOICE);
    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.5; PERIOD_FRAMES * STEREO_CHANNELS])],
        sim.origin,
        sim.device_clock(),
    );
    sim.service();
    sim.run_for(Duration::from_millis(100));
    assert!(!sim.is_playing());
    assert!(sim.played.iter().all(|&s| s == 0.0));
    assert_eq!(sim.underruns(), 0);

    let needed = sim.target();
    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.5; needed * STEREO_CHANNELS])],
        sim.origin + sim.clock,
        sim.device_clock(),
    );
    sim.service();
    sim.run_graph_cycle();
    assert!(sim.is_playing());

    sim.run_for(Duration::from_millis(200));
    assert!(!sim.is_playing());
    assert_eq!(sim.underruns(), 1);

    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.5; 100 * STEREO_CHANNELS])],
        sim.origin + sim.clock,
        sim.device_clock(),
    );
    sim.feeder.deactivate_stream(VOICE);
    sim.service();
    sim.run_for(Duration::from_millis(100));
    assert!(!sim.is_playing());
    assert_eq!(sim.underruns(), 1);
}

#[test]
fn feeder_publishes_nonzero_playback_telemetry_to_sink() {
    let mut sim = Simulation::new(256);
    sim.attach_with_warmup(VOICE, 0.5, Duration::ZERO, 32, 0);
    sim.run_for(Duration::from_secs(2));
    sim.guest(VOICE).stall = Duration::from_millis(150);
    sim.guest(VOICE).stall_after = sim.guest(VOICE).answered + 1;
    while sim.is_playing() {
        sim.run_for(STEP);
        assert!(sim.clock < Duration::from_secs(10));
    }
    while !sim.is_playing() {
        sim.run_for(STEP);
        assert!(sim.clock < Duration::from_secs(20));
    }
    sim.guest(VOICE).stall = Duration::from_millis(4);
    sim.guest(VOICE).stall_every = 1;
    sim.guest(VOICE).stall_after = sim.guest(VOICE).answered;
    sim.run_for(Duration::from_millis(100));

    let (tx, rx) = channel();
    let probe = Arc::new(TelemetryCapture { tx });
    sim.feeder
        .publish_telemetry(probe.as_ref(), Some(&sim.feed), sim.underruns());
    let recorded = match rx.recv() {
        Ok(telemetry) => telemetry,
        Err(err) => panic!("telemetry probe closed: {err}"),
    };
    assert_eq!(recorded.underruns, 1);
    assert!(recorded.ring_fill_frames > 0);
    assert!(recorded.ring_target_frames > 0);
    assert!(recorded.tick_to_submit_us > 0);
    assert!(recorded.late_ticks > 0);
    assert!(recorded.lost_ticks > 0);
}
