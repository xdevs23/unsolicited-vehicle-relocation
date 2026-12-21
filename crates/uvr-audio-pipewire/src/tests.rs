// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use uvr_actor::{ReactorWaker, SpscRing};
use uvr_audio_codec::AudioCodecError;
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    AudioBackend, AudioBackendFailure, AudioBackendSlot, AudioBuffer, AudioFormat, OUTPUT_CHANNELS,
    OUTPUT_SAMPLE_RATE_HZ, RuntimeError,
};

use crate::backend::pipewire_socket_candidates;
use crate::reactor::pump_ring_into_spsc;
use crate::ring::AudioMixRing;
use crate::rt_process::{TaggedFrame, drain_spsc_frames, maybe_wake_reactor, refill_target_frames};
use crate::spa::{AudioFormatPod, StreamState};
use crate::{PipeWireAudioSink, PipeWireError, register};

const TEST_RING_CAP: NonZeroUsize = match NonZeroUsize::new(16) {
    Some(cap) => cap,
    None => panic!("TEST_RING_CAP must be non-zero"),
};

struct CountingWaker {
    wakes: AtomicUsize,
}

impl CountingWaker {
    fn new() -> Self {
        Self {
            wakes: AtomicUsize::new(0),
        }
    }

    fn count(&self) -> usize {
        self.wakes.load(Ordering::Acquire)
    }
}

impl ReactorWaker for CountingWaker {
    fn wake(&self) {
        let prev = self.wakes.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
    }
}

#[test]
fn spa_audio_format_pod_matches_pipewire_wire_layout() {
    let pod = AudioFormatPod::new_stereo_f32_le(48_000);
    let words = pod.as_words();
    assert_eq!(words.len(), 42);
    assert_eq!(words[0], 0x0000_00A0);
    assert_eq!(words[1], 0x0000_000F);
    assert_eq!(words[2], 0x0004_0003);
    assert_eq!(words[3], 0x0000_0003);
    assert_eq!(words[4], 0x0000_0001);
    assert_eq!(words[5], 0);
    assert_eq!(words[6], 4);
    assert_eq!(words[7], 3);
    assert_eq!(words[8], 0x0000_0001);
    assert_eq!(words[9], 0);
    assert_eq!(words[10], 0x0000_0002);
    assert_eq!(words[11], 0);
    assert_eq!(words[12], 4);
    assert_eq!(words[13], 3);
    assert_eq!(words[14], 0x0000_0001);
    assert_eq!(words[15], 0);
    assert_eq!(words[16], 0x0001_0001);
    assert_eq!(words[17], 0);
    assert_eq!(words[18], 4);
    assert_eq!(words[19], 3);
    assert_eq!(words[20], 0x0000_011B);
    assert_eq!(words[21], 0);
    assert_eq!(words[22], 0x0001_0003);
    assert_eq!(words[23], 0);
    assert_eq!(words[24], 4);
    assert_eq!(words[25], 4);
    assert_eq!(words[26], 48_000);
    assert_eq!(words[27], 0);
    assert_eq!(words[28], 0x0001_0004);
    assert_eq!(words[29], 0);
    assert_eq!(words[30], 4);
    assert_eq!(words[31], 4);
    assert_eq!(words[32], 2);
    assert_eq!(words[33], 0);
    assert_eq!(words[34], 0x0001_0005);
    assert_eq!(words[35], 0);
    assert_eq!(words[36], 0x0000_0010);
    assert_eq!(words[37], 0x0000_000D);
    assert_eq!(words[38], 4);
    assert_eq!(words[39], 3);
    assert_eq!(words[40], 3);
    assert_eq!(words[41], 4);
}

#[test]
fn mix_ring_sums_multiple_voices_and_drains_long_buffers() {
    let mut ring = AudioMixRing::new();
    ring.push_sanitized_voice_stereo_f32(1, &[0.6, -0.4, 0.25, 0.25]);
    ring.push_sanitized_voice_stereo_f32(2, &[0.7, -0.8, 0.25, -0.5]);

    let mut mixed = [0.0f32; 6];
    let frames = ring.mix_into(&mut mixed);
    assert_eq!(frames, 2);
    assert!((mixed[0] - 1.0).abs() < 1e-5);
    assert!((mixed[1] + 1.0).abs() < 1e-5);
    assert!((mixed[2] - 0.5).abs() < 1e-5);
    assert!((mixed[3] + 0.25).abs() < 1e-5);
    assert_eq!(mixed[4], 0.0);
    assert_eq!(mixed[5], 0.0);

    let mut empty = [0.0f32; 4];
    assert_eq!(ring.mix_into(&mut empty), 0);
    assert_eq!(empty, [0.0; 4]);

    let three_seconds_frames = usize::try_from(OUTPUT_SAMPLE_RATE_HZ * 3).unwrap_or(144_000);
    let long_buf = vec![0.1f32; three_seconds_frames * usize::from(OUTPUT_CHANNELS)];
    ring.push_sanitized_voice_stereo_f32(7, &long_buf);

    let now = Instant::now();
    ring.drain_silent_clock(now + Duration::from_millis(10));
    ring.remove_voice(7);
    let mut after_remove = [1.0f32; 4];
    assert_eq!(ring.mix_into(&mut after_remove), 0);
    assert_eq!(after_remove, [1.0; 4]);
}

#[test]
fn pipewire_sink_registers_submits_and_propagates_decode_errors() {
    let mut store = LayerStore::new();
    register(&mut store);
    let backends = match store.all::<AudioBackendSlot>() {
        Ok(list) => list,
        Err(err) => panic!("AudioBackendSlot lookup failed: {err}"),
    };
    assert_eq!(backends.len(), 1);

    let sink = PipeWireAudioSink::new();
    let stereo = [0.25f32, -0.25, 0.5, -0.5];
    assert!(sink.submit_voice_frames(11, &stereo).is_ok());

    let mut pcm16 = Vec::new();
    for val in [16_384i16, -16_384, 8_192, -8_192] {
        pcm16.extend_from_slice(&val.to_le_bytes());
    }
    assert!(
        sink.submit_buffer(AudioBuffer {
            format: AudioFormat {
                sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
                channels: OUTPUT_CHANNELS,
                bits_per_sample: 16,
            },
            frames: 2,
            samples: pcm16,
        })
        .is_ok()
    );

    let bad_bits = sink.submit_buffer(AudioBuffer {
        format: AudioFormat {
            sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
            channels: OUTPUT_CHANNELS,
            bits_per_sample: 12,
        },
        frames: 1,
        samples: vec![0u8; 4],
    });
    assert!(matches!(
        bad_bits,
        Err(RuntimeError::AudioBackend {
            failure: AudioBackendFailure::InvalidFormat {
                bits_per_sample: Some(12),
                ..
            },
            ..
        })
    ));

    let bad_channels = sink.submit_buffer(AudioBuffer {
        format: AudioFormat {
            sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
            channels: 0,
            bits_per_sample: 16,
        },
        frames: 1,
        samples: vec![0u8; 4],
    });
    assert!(matches!(
        bad_channels,
        Err(RuntimeError::AudioBackend {
            failure: AudioBackendFailure::InvalidFormat {
                channels: Some(0),
                ..
            },
            ..
        })
    ));

    let bad_f32_layout = sink.submit_buffer(AudioBuffer {
        format: AudioFormat {
            sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
            channels: OUTPUT_CHANNELS,
            bits_per_sample: 32,
        },
        frames: 1,
        samples: vec![0u8; 5],
    });
    assert!(matches!(
        bad_f32_layout,
        Err(RuntimeError::AudioBackend {
            failure: AudioBackendFailure::InvalidBufferLayout,
            ..
        })
    ));

    assert!(sink.remove_voice(11).is_ok());
    assert!(sink.flush().is_ok());
}

#[test]
fn pipewire_error_and_socket_resolution_preserve_exact_details() {
    assert!(PipeWireError::LibraryUnavailable.is_permanent_library_error());
    assert!(PipeWireError::MissingSymbol { symbol: "pw_init" }.is_permanent_library_error());
    assert!(!PipeWireError::DaemonUnavailable.is_permanent_library_error());
    assert!(!PipeWireError::LoopCreateFailed.is_permanent_library_error());
    assert!(!PipeWireError::PropertiesCreateFailed.is_permanent_library_error());
    assert!(!PipeWireError::StreamCreateFailed.is_permanent_library_error());
    assert!(!PipeWireError::StreamConnectFailed { code: -13 }.is_permanent_library_error());
    assert!(!PipeWireError::LoopStartFailed { code: -1 }.is_permanent_library_error());
    assert!(!PipeWireError::ReactorUnavailable.is_permanent_library_error());
    assert!(
        !PipeWireError::Codec {
            source: AudioCodecError::InvalidFrameSlice,
        }
        .is_permanent_library_error()
    );

    let connect_err = PipeWireError::StreamConnectFailed { code: -13 }.to_runtime_error();
    assert!(matches!(
        connect_err,
        RuntimeError::AudioBackend {
            failure: AudioBackendFailure::OperationFailed {
                operation: "pw_stream_connect",
                code: Some(-13),
            },
            ..
        }
    ));
    let sym_err = PipeWireError::MissingSymbol { symbol: "pw_init" }.to_runtime_error();
    assert!(matches!(
        sym_err,
        RuntimeError::AudioBackend {
            failure: AudioBackendFailure::MissingSymbol { symbol: "pw_init" },
            ..
        }
    ));

    assert_eq!(
        pipewire_socket_candidates(
            None,
            Some(OsStr::new("/custom/pipewire")),
            Some(OsStr::new("/run/user/1000")),
        ),
        vec![PathBuf::from("/custom/pipewire/pipewire-0")]
    );
    assert_eq!(
        pipewire_socket_candidates(
            Some(OsStr::new("pipewire-1")),
            None,
            Some(OsStr::new("/run/user/1000")),
        ),
        vec![
            PathBuf::from("/run/user/1000/pipewire-1"),
            PathBuf::from("/run/pipewire/pipewire-1"),
        ]
    );
    assert_eq!(
        pipewire_socket_candidates(
            None,
            Some(OsStr::new("")),
            Some(OsStr::new("/run/user/1000")),
        ),
        vec![
            PathBuf::from("/run/user/1000/pipewire-0"),
            PathBuf::from("/run/pipewire/pipewire-0"),
        ]
    );
    assert_eq!(
        pipewire_socket_candidates(None, None, Some(OsStr::new("/run/pipewire"))),
        vec![PathBuf::from("/run/pipewire/pipewire-0")]
    );
    assert_eq!(
        pipewire_socket_candidates(None, None, Some(OsStr::new(""))),
        vec![PathBuf::from("/run/pipewire/pipewire-0")]
    );
    assert_eq!(
        pipewire_socket_candidates(None, None, None),
        vec![PathBuf::from("/run/pipewire/pipewire-0")]
    );
}

#[test]
fn mix_ring_reset_silent_clock_preserves_buffered_audio_on_pause() {
    let mut ring = AudioMixRing::new();
    let start = Instant::now();
    let streaming_tick = start + Duration::from_secs(10);

    ring.reset_silent_clock(streaming_tick);
    let buffered_frames = 1000usize;
    let mut samples = Vec::with_capacity(buffered_frames * usize::from(OUTPUT_CHANNELS));
    for frame in 0..buffered_frames {
        let idx = u16::try_from(frame).unwrap_or(u16::MAX);
        let value = f32::from(idx) / 1000.0;
        samples.push(value);
        samples.push(-value);
    }
    ring.push_sanitized_voice_stereo_f32(3, &samples);

    ring.drain_silent_clock(streaming_tick + Duration::from_millis(5));

    let expected_drained_frames = usize::try_from(OUTPUT_SAMPLE_RATE_HZ * 5 / 1_000).unwrap_or(240);
    let expected_remaining_frames = buffered_frames - expected_drained_frames;
    let mut out = vec![0.0f32; expected_remaining_frames * usize::from(OUTPUT_CHANNELS)];
    assert_eq!(ring.mix_into(&mut out), expected_remaining_frames);

    let first_remaining_idx = u16::try_from(expected_drained_frames).unwrap_or(u16::MAX);
    let expected_first = f32::from(first_remaining_idx) / 1000.0;
    assert!((out[0] - expected_first).abs() < 1e-6);
    assert!((out[1] + expected_first).abs() < 1e-6);

    let last_idx = u16::try_from(buffered_frames - 1).unwrap_or(u16::MAX);
    let expected_last = f32::from(last_idx) / 1000.0;
    let last_offset = (expected_remaining_frames - 1) * usize::from(OUTPUT_CHANNELS);
    assert!((out[last_offset] - expected_last).abs() < 1e-6);
    assert!((out[last_offset + 1] + expected_last).abs() < 1e-6);
}

#[test]
fn mix_ring_does_not_double_drain_after_rt_mix() {
    let mut ring = AudioMixRing::new();
    let now = Instant::now();
    ring.push_sanitized_voice_stereo_f32(5, &[0.25, -0.25, 0.5, -0.5, 0.75, -0.75]);

    let mut first_frame = [0.0f32; 2];
    assert_eq!(ring.mix_into(&mut first_frame), 1);
    assert_eq!(first_frame, [0.25, -0.25]);

    ring.drain_silent_clock(now + Duration::from_secs(5));

    let mut remaining = [0.0f32; 4];
    assert_eq!(ring.mix_into(&mut remaining), 2);
    assert_eq!(remaining, [0.5, -0.5, 0.75, -0.75]);
}

#[test]
fn stream_state_classifies_all_pipewire_states() {
    let cases = [
        (-1, StreamState::Error, false, true),
        (0, StreamState::Unconnected, false, true),
        (1, StreamState::Connecting, false, false),
        (2, StreamState::Paused, false, false),
        (3, StreamState::Streaming, true, false),
        (99, StreamState::Unknown, false, false),
    ];
    for (raw, expected_state, expected_streaming, expected_failed) in cases {
        let state = StreamState::from_raw(raw);
        assert_eq!(state, expected_state);
        assert_eq!(state.is_streaming(), expected_streaming);
        assert_eq!(state.is_failed(), expected_failed);
    }
}

#[test]
fn rt_spsc_drain_discards_only_pre_flush_and_preserves_post_flush_frames() {
    let (mut producer, mut consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    assert!(
        producer
            .push(TaggedFrame {
                epoch: 0,
                samples: [0.1, -0.1],
            })
            .is_ok()
    );
    assert!(
        producer
            .push(TaggedFrame {
                epoch: 0,
                samples: [0.2, -0.2],
            })
            .is_ok()
    );
    assert!(
        producer
            .push(TaggedFrame {
                epoch: 1,
                samples: [0.5, -0.5],
            })
            .is_ok()
    );
    assert!(
        producer
            .push(TaggedFrame {
                epoch: 2,
                samples: [0.75, -0.75],
            })
            .is_ok()
    );

    let mut out = [9.0f32; 6];
    assert_eq!(drain_spsc_frames(&mut consumer, 1, &mut out), 3);
    assert_eq!(out, [0.5, -0.5, 0.75, -0.75, 0.0, 0.0]);
}

#[test]
fn reactor_pump_omits_trailing_silence_padding_from_spsc_ring() {
    let (mut producer, mut consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    let mut ring = AudioMixRing::new();
    let mut mix_buf = Vec::new();

    assert_eq!(
        pump_ring_into_spsc(&mut ring, &mut mix_buf, &mut producer, 16, 0),
        0
    );
    assert_eq!(producer.len(), 0);

    ring.push_sanitized_voice_stereo_f32(1, &[0.25, -0.25, 0.5, -0.5]);
    assert_eq!(
        pump_ring_into_spsc(&mut ring, &mut mix_buf, &mut producer, 16, 0),
        2
    );
    assert_eq!(producer.len(), 2);

    ring.push_sanitized_voice_stereo_f32(1, &[0.75, -0.75]);
    assert_eq!(
        pump_ring_into_spsc(&mut ring, &mut mix_buf, &mut producer, 16, 0),
        1
    );
    assert_eq!(producer.len(), 3);

    let mut out = [1.0f32; 8];
    assert_eq!(drain_spsc_frames(&mut consumer, 0, &mut out), 4);
    assert_eq!(out, [0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 0.0, 0.0]);
}

#[test]
fn rt_wake_is_suppressed_when_unarmed_or_ring_above_refill_target() {
    let quantum = 1024usize;
    let target = refill_target_frames(quantum);
    assert_eq!(target, 2048);

    let wake_armed = AtomicBool::new(false);
    let waker = CountingWaker::new();

    maybe_wake_reactor(&wake_armed, 0, quantum, &waker);
    assert_eq!(waker.count(), 0);

    wake_armed.store(true, Ordering::Release);
    maybe_wake_reactor(&wake_armed, target, quantum, &waker);
    assert_eq!(waker.count(), 0);
    assert!(wake_armed.load(Ordering::Acquire));

    maybe_wake_reactor(&wake_armed, target - 1, quantum, &waker);
    assert_eq!(waker.count(), 1);
    assert!(!wake_armed.load(Ordering::Acquire));

    maybe_wake_reactor(&wake_armed, 0, quantum, &waker);
    assert_eq!(waker.count(), 1);
}
