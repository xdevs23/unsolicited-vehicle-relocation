// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    AudioBackend, AudioBackendFailure, AudioBackendSlot, AudioBuffer, AudioFormat, OUTPUT_CHANNELS,
    OUTPUT_SAMPLE_RATE_HZ, RuntimeError,
};

use crate::backend::resolve_pipewire_socket_path;
use crate::ring::AudioMixRing;
use crate::spa::AudioFormatPod;
use crate::{PipeWireAudioSink, PipeWireError, register};

#[test]
fn spa_audio_format_pod_matches_pipewire_wire_layout() {
    let pod = AudioFormatPod::new_f32_le(48_000, 2);
    let words = pod.as_words();
    assert_eq!(words[0], 0x0000_0080);
    assert_eq!(words[1], 0x0000_000F);
    assert_eq!(words[2], 0x0004_0003);
    assert_eq!(words[3], 0x0000_0003);
    assert_eq!(words[4], 0x0000_0001);
    assert_eq!(words[8], 0x0000_0001);
    assert_eq!(words[10], 0x0000_0002);
    assert_eq!(words[14], 0x0000_0001);
    assert_eq!(words[16], 0x0001_0001);
    assert_eq!(words[20], 0x0000_011B);
    assert_eq!(words[22], 0x0001_0003);
    assert_eq!(words[26], 48_000);
    assert_eq!(words[28], 0x0001_0004);
    assert_eq!(words[32], 2);
}

#[test]
fn mix_ring_sums_multiple_voices_and_drains_long_buffers() {
    let mut ring = AudioMixRing::new();
    ring.push_sanitized_voice_stereo_f32(1, &[0.6, -0.4, 0.25, 0.25]);
    ring.push_sanitized_voice_stereo_f32(2, &[0.7, -0.8, 0.25, -0.5]);
    assert_eq!(ring.queued_frames(), 2);

    let mut mixed = [0.0f32; 6];
    let frames = ring.mix_into(&mut mixed);
    assert_eq!(frames, 3);
    assert!((mixed[0] - 1.0).abs() < 1e-5);
    assert!((mixed[1] + 1.0).abs() < 1e-5);
    assert!((mixed[2] - 0.5).abs() < 1e-5);
    assert!((mixed[3] + 0.25).abs() < 1e-5);
    assert_eq!(mixed[4], 0.0);
    assert_eq!(mixed[5], 0.0);
    assert_eq!(ring.queued_frames(), 0);

    let three_seconds_frames = usize::try_from(OUTPUT_SAMPLE_RATE_HZ * 3).unwrap_or(144_000);
    let long_buf = vec![0.1f32; three_seconds_frames * usize::from(OUTPUT_CHANNELS)];
    ring.push_sanitized_voice_stereo_f32(7, &long_buf);
    assert_eq!(
        ring.queued_frames(),
        u64::try_from(three_seconds_frames).unwrap_or(0)
    );

    let now = Instant::now();
    ring.drain_silent_clock(now + Duration::from_millis(10));
    assert!(ring.queued_frames() < u64::try_from(three_seconds_frames).unwrap_or(0));
    ring.remove_voice(7);
    assert_eq!(ring.queued_frames(), 0);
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
    assert!(sink.queued_frames().is_ok());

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
    assert_eq!(sink.queued_frames().ok(), Some(0));
}

#[test]
fn pipewire_error_and_socket_resolution_preserve_exact_details() {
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
        resolve_pipewire_socket_path(
            None,
            Some(OsStr::new("/run/pipewire")),
            Some(OsStr::new("/run/user/1000")),
        ),
        PathBuf::from("/run/pipewire/pipewire-0")
    );
    assert_eq!(
        resolve_pipewire_socket_path(
            Some(OsStr::new("pipewire-1")),
            None,
            Some(OsStr::new("/run/user/1000")),
        ),
        PathBuf::from("/run/user/1000/pipewire-1")
    );
    assert_eq!(
        resolve_pipewire_socket_path(None, None, None),
        PathBuf::from("/run/pipewire/pipewire-0")
    );
}
