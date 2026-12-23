// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_runtime_core::{AudioDemandCadence, AudioDemandListener, AudioDemandSource, AudioPacing};

use crate::rt_process::{DECLICK_FADE_IN_FRAMES, STEREO_CHANNELS};
use crate::tests_demand_sim::{
    AutoResetEvent, MIN_TICK_GAP, MIXER_PERIOD, OTHER_VOICE, PERIOD_FRAMES, PacedSimulation, STEP,
    VOICE,
};

const QUANTA: [usize; 5] = [256, 480, 512, 1024, 2048];
const PROMPT_LATENCY: Duration = Duration::from_micros(500);

fn shortest_tick_gap(ticks: &[Duration]) -> Duration {
    ticks
        .windows(2)
        .map(|pair| pair[1].saturating_sub(pair[0]))
        .min()
        .unwrap_or(Duration::MAX)
}

#[test]
fn prompt_clocked_mixer_has_zero_silence_zero_underruns_and_paced_ticks_at_all_quanta() {
    for quantum in QUANTA {
        let mut sim = PacedSimulation::new(quantum);
        sim.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, None);
        sim.run_for(Duration::from_secs(20));

        assert!(sim.is_playing(), "quantum {quantum}");
        assert_eq!(sim.underruns(), 0, "quantum {quantum}");
        assert_eq!(sim.mixer(VOICE).silent_blocks, 0, "quantum {quantum}");
        assert!(sim.mixer(VOICE).mixed_blocks >= 1990, "quantum {quantum}");
        let telemetry = sim.feeder.telemetry(Some(&sim.feed), sim.underruns());
        assert_eq!(
            (
                telemetry.late_ticks,
                telemetry.lost_ticks,
                telemetry.silent_gap_blocks
            ),
            (0, 0, 0),
            "quantum {quantum}"
        );
        let gap = shortest_tick_gap(&sim.guest(VOICE).tick_times);
        assert!(gap >= MIN_TICK_GAP, "quantum {quantum} gap {gap:?}");
        let first = sim.played.iter().position(|&sample| sample != 0.0);
        let after_fade = first.unwrap_or(0) + DECLICK_FADE_IN_FRAMES;
        assert!(
            sim.played[after_fade..]
                .iter()
                .all(|&sample| (sample - 0.5).abs() < 1e-6),
            "quantum {quantum}"
        );
    }
}

#[test]
fn periodic_late_answer_jitter_stays_phase_locked_with_zero_underruns_and_zero_silence() {
    let patterns = [
        (Duration::from_micros(10_500), 2u64),
        (Duration::from_millis(11), 3),
        (Duration::from_millis(11), 5),
        (Duration::from_millis(11), 10),
        (Duration::from_millis(11), 15),
        (Duration::from_micros(9_600), 5),
        (Duration::from_millis(15), 20),
    ];
    for quantum in [256, 480, 1024, 2048] {
        for (stall, every) in patterns {
            let case = format!("q={quantum} stall={stall:?} every={every}");
            let mut sim = PacedSimulation::new(quantum);
            sim.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, None);
            sim.run_for(Duration::from_secs(1));
            assert!(sim.is_playing(), "{case}");
            sim.guest(VOICE).stall = stall;
            sim.guest(VOICE).stall_every = every;
            sim.guest(VOICE).stall_after = sim.guest(VOICE).answered + 1;
            sim.run_for(Duration::from_secs(2));
            let after_first = sim.underruns();
            let allowed_initial = u64::from(quantum == 256 && stall > Duration::from_millis(12));
            assert!(
                after_first <= allowed_initial,
                "{case} initial underruns {after_first} > {allowed_initial}"
            );
            sim.run_for(Duration::from_secs(15));

            assert!(sim.is_playing(), "{case}");
            assert_eq!(sim.underruns(), after_first, "{case}");
            assert_eq!(sim.mixer(VOICE).silent_blocks, 0, "{case}");
            let gap = shortest_tick_gap(&sim.guest(VOICE).tick_times);
            assert!(gap >= MIN_TICK_GAP, "{case} gap {gap:?}");
        }
    }
}

#[test]
fn frozen_device_bounds_queued_frames_and_clears_poll_deadline() {
    let mut mid_stream = PacedSimulation::new(1024);
    mid_stream.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, None);
    mid_stream.run_for(Duration::from_secs(2));
    assert!(mid_stream.is_playing());
    let bound = mid_stream.target() + PERIOD_FRAMES;
    mid_stream.run_frozen_device_for(Duration::from_secs(10));
    assert!(
        mid_stream.total_queued_frames() <= bound,
        "queued {} exceeded bound {bound}",
        mid_stream.total_queued_frames()
    );
    assert_eq!(mid_stream.feeder.next_service_deadline(), None);

    let mut before_start = PacedSimulation::new(1024);
    before_start.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, None);
    before_start.service();
    let initial_bound = before_start.target() + PERIOD_FRAMES;
    before_start.run_frozen_device_for(Duration::from_secs(10));
    assert!(!before_start.is_playing());
    assert!(
        before_start.total_queued_frames() <= initial_bound,
        "queued {} exceeded bound {initial_bound}",
        before_start.total_queued_frames()
    );
    assert_eq!(before_start.feeder.next_service_deadline(), None);
}

#[test]
fn reconnect_and_stop_start_preserve_minimum_tick_gap_and_zero_silence() {
    let mut sim = PacedSimulation::new(1024);
    let started_at = sim.now();
    sim.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, Some(started_at));
    sim.service();
    assert_eq!(sim.guest(VOICE).tick_times, [] as [Duration; 0]);
    sim.run_for(Duration::from_secs(1));
    assert!(sim.guest(VOICE).tick_times[0] >= MIN_TICK_GAP);

    for _ in 0..5 {
        sim.feeder.set_pacing(AudioPacing::MonotonicFallback);
        assert_eq!(sim.feeder.next_service_deadline(), None);
        sim.run_for(Duration::from_millis(2));
        sim.feeder.set_pacing(AudioPacing::DeviceDemand);
        sim.service();
        sim.run_for(Duration::from_millis(200));
    }
    assert_eq!(sim.mixer(VOICE).silent_blocks, 0);
    assert!(shortest_tick_gap(&sim.guest(VOICE).tick_times) >= MIN_TICK_GAP);

    let previous = sim.detach(VOICE);
    let last_before_stop = *previous.tick_times.last().unwrap_or(&Duration::ZERO);
    sim.run_for(Duration::from_millis(2));
    sim.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, None);
    sim.service();
    sim.run_for(Duration::from_secs(1));
    let first_after_restart = sim.guest(VOICE).tick_times[0];
    assert!(
        first_after_restart.saturating_sub(last_before_stop) >= MIN_TICK_GAP,
        "restart gap {:?} below minimum",
        first_after_restart.saturating_sub(last_before_stop)
    );
    assert_eq!(sim.mixer(VOICE).silent_blocks, 0);
    assert!(shortest_tick_gap(&sim.guest(VOICE).tick_times) >= MIN_TICK_GAP);
}

#[test]
fn reissued_tick_on_timeout_is_recorded_and_never_followed_by_a_burst_tick() {
    let mut sim = PacedSimulation::new(256);
    sim.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, None);
    sim.run_for(Duration::from_secs(1));
    assert!(sim.is_playing());

    while sim.guest(VOICE).busy_until.is_none() {
        sim.run_for(STEP);
    }
    sim.guest(VOICE).busy_until = Some(sim.clock + Duration::from_secs(5));
    while sim.guest(VOICE).event.reissues() == 0 {
        assert!(sim.clock < Duration::from_secs(3));
        sim.run_for(STEP);
    }
    let reissue_time = *sim
        .guest(VOICE)
        .tick_times
        .last()
        .unwrap_or(&Duration::ZERO);
    sim.guest(VOICE).busy_until = Some(sim.clock + Duration::from_millis(1));
    sim.run_for(Duration::from_secs(2));

    assert!(sim.guest(VOICE).event.reissues() >= 1);
    assert!(sim.guest(VOICE).tick_times.contains(&reissue_time));
    let gap = shortest_tick_gap(&sim.guest(VOICE).tick_times);
    assert!(gap >= MIN_TICK_GAP, "gap after reissue was {gap:?}");
}

#[test]
fn mid_stream_quantum_growth_never_causes_silent_blocks() {
    for (initial, grown) in [(256, 1024), (256, 2048), (480, 2048), (1024, 2048)] {
        let mut sim = PacedSimulation::new(initial);
        sim.attach_clocked_mixer(VOICE, 0.5, PROMPT_LATENCY, None);
        sim.run_for(Duration::from_secs(2));
        assert!(sim.is_playing(), "{initial} -> {grown}");

        sim.set_quantum(grown);
        sim.run_for(Duration::from_secs(5));

        assert!(sim.is_playing(), "{initial} -> {grown}");
        assert_eq!(sim.mixer(VOICE).silent_blocks, 0, "{initial} -> {grown}");
        let gap = shortest_tick_gap(&sim.guest(VOICE).tick_times);
        assert!(gap >= MIN_TICK_GAP, "{initial} -> {grown} gap {gap:?}");
    }
}

#[test]
fn joining_mixer_and_empty_quanta_stay_paced() {
    let mut sim = PacedSimulation::new(1024);
    sim.attach_clocked_mixer(VOICE, 0.25, PROMPT_LATENCY, None);
    sim.run_for(Duration::from_secs(1));
    sim.attach_clocked_mixer(OTHER_VOICE, 0.5, PROMPT_LATENCY, None);
    sim.run_for(Duration::from_secs(3));

    assert_eq!(sim.underruns(), 0);
    assert_eq!(sim.mixer(VOICE).silent_blocks, 0);
    assert_eq!(sim.mixer(OTHER_VOICE).silent_blocks, 0);
    assert!(shortest_tick_gap(&sim.guest(VOICE).tick_times) >= MIN_TICK_GAP);
    assert!(shortest_tick_gap(&sim.guest(OTHER_VOICE).tick_times) >= MIN_TICK_GAP);

    let mut empty_sim = PacedSimulation::new(2048);
    empty_sim.attach_paced(VOICE, 0.0, PROMPT_LATENCY, None);
    empty_sim.guest(VOICE).empty_quantum = true;
    empty_sim.run_for(Duration::from_secs(2));
    assert!(empty_sim.guest(VOICE).answered >= 198);
    assert!(shortest_tick_gap(&empty_sim.guest(VOICE).tick_times) >= MIXER_PERIOD);
}

#[test]
fn silent_gap_meter_counts_only_short_gaps_inside_continuous_audio() {
    let mut sim = PacedSimulation::new(1024);
    let mut now = sim.origin;
    let submit_block = |sim: &mut PacedSimulation, now: &mut Instant, level: f32, blocks: usize| {
        for _ in 0..blocks {
            sim.feeder.submit(
                VOICE,
                &[(VOICE, vec![level; PERIOD_FRAMES * STEREO_CHANNELS])],
                *now,
                sim.device_clock(),
            );
            *now += MIXER_PERIOD;
        }
        sim.feeder
            .telemetry(Some(&sim.feed), sim.underruns())
            .silent_gap_blocks
    };

    assert_eq!(submit_block(&mut sim, &mut now, 0.0, 2), 0);
    assert_eq!(submit_block(&mut sim, &mut now, 0.5, 1), 0);
    assert_eq!(submit_block(&mut sim, &mut now, 0.0, 2), 0);
    assert_eq!(submit_block(&mut sim, &mut now, 0.5, 1), 2);

    assert_eq!(submit_block(&mut sim, &mut now, 0.0, 15), 2);
    assert_eq!(submit_block(&mut sim, &mut now, 0.5, 1), 2);

    assert_eq!(submit_block(&mut sim, &mut now, 0.0, 1), 2);
    sim.feeder.submit(VOICE, &[], now, sim.device_clock());
    now += Duration::from_secs(5);
    assert_eq!(submit_block(&mut sim, &mut now, 0.5, 1), 2);

    assert_eq!(submit_block(&mut sim, &mut now, 0.0, 1), 2);
    now += Duration::from_secs(5);
    assert_eq!(submit_block(&mut sim, &mut now, 0.5, 1), 2);

    assert_eq!(submit_block(&mut sim, &mut now, 0.0, 1), 2);
    sim.feeder.flush();
    assert_eq!(submit_block(&mut sim, &mut now, 0.5, 1), 2);

    assert_eq!(submit_block(&mut sim, &mut now, 0.0, 1), 2);
    sim.feeder.set_pacing(AudioPacing::MonotonicFallback);
    sim.feeder.set_pacing(AudioPacing::DeviceDemand);
    assert_eq!(submit_block(&mut sim, &mut now, 0.5, 1), 2);
}

#[test]
fn poll_deadline_is_present_only_when_a_paced_source_awaits_its_beat() {
    let mut on_demand = PacedSimulation::new(1024);
    let event = Arc::new(AutoResetEvent::default());
    on_demand.feeder.attach_source(AudioDemandSource {
        source_id: VOICE,
        period_frames: PERIOD_FRAMES,
        cadence: AudioDemandCadence::OnDemand,
        listener: event as Arc<dyn AudioDemandListener>,
    });
    on_demand.service();
    assert_eq!(on_demand.feeder.next_service_deadline(), None);

    let mut paced = PacedSimulation::new(1024);
    paced.attach_clocked_mixer(VOICE, 0.5, Duration::ZERO, None);
    paced.service();
    paced.run_for(STEP);
    assert!(paced.feeder.next_service_deadline().is_some());

    paced.feeder.set_pacing(AudioPacing::MonotonicFallback);
    assert_eq!(paced.feeder.next_service_deadline(), None);

    paced.feeder.set_pacing(AudioPacing::DeviceDemand);
    paced.service();
    assert!(paced.feeder.next_service_deadline().is_some());

    drop(paced.detach(VOICE));
    assert_eq!(paced.feeder.next_service_deadline(), None);
}
