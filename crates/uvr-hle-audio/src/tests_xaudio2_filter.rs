// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::f32::consts::TAU;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, AudioBackend, ComDispatcher, SymbolKey};

use crate::error::HRESULT_S_OK;
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx, XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE, XAudio2Buffer,
    XAudio2FilterParameters,
};
use crate::xaudio2_filter::VoiceFilterState;
use crate::xaudio2_mixer::render_voice_frames;

const SAMPLE_RATE_HZ: f32 = 48_000.0;
const FRAME_COUNT: usize = 1920;
const STEADY_START: usize = 960;

fn svf_frequency(cutoff_hz: f32) -> f32 {
    2.0 * (std::f32::consts::PI * cutoff_hz / SAMPLE_RATE_HZ).sin()
}

fn one_pole_frequency(cutoff_hz: f32) -> f32 {
    1.0 - (-TAU * cutoff_hz / SAMPLE_RATE_HZ).exp()
}

fn sine_bytes(freq_hz: f32, frames: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(frames * 4);
    for idx in 0..frames {
        let t = f32::from(u16::try_from(idx).unwrap_or(0)) / SAMPLE_RATE_HZ;
        let sample = (TAU * freq_hz * t).sin();
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

fn rms(samples: &[f32]) -> f32 {
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    let count = f32::from(u16::try_from(samples.len().max(1)).unwrap_or(1));
    (sum_sq / count).sqrt()
}

fn setup_voice(xaudio2: &XAudio2Module) -> (u64, u64) {
    let mut out_engine: u64 = 0;
    let create = xaudio2.invoke(
        &SymbolKey::Ordinal(1),
        &[ptr_u64(&raw mut out_engine), 0, 0],
    );
    assert_eq!(create.return_value, HRESULT_S_OK);
    let Some(engine_obj) = create.created_object else {
        panic!("expected engine object");
    };
    let wfx = WaveFormatEx {
        format_tag: WAVE_FORMAT_IEEE_FLOAT,
        channels: 1,
        samples_per_sec: 48_000,
        avg_bytes_per_sec: 192_000,
        block_align: 4,
        bits_per_sample: 32,
        cb_size: 0,
    };
    let wfx_bytes = wfx.to_le_bytes();
    let mut out_src: u64 = 0;
    let src_res = xaudio2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        engine_obj.handle,
        5,
        &[
            ptr_u64(&raw mut out_src),
            ptr_u64(wfx_bytes.as_ptr()),
            0,
            u64::from(2.0f32.to_bits()),
            0,
            0,
            0,
        ],
    );
    assert_eq!(src_res.return_value, HRESULT_S_OK);
    let Some(src_obj) = src_res.created_object else {
        panic!("expected source voice");
    };
    (engine_obj.handle, src_obj.handle)
}

fn render_filtered_mono(
    freq_hz: f32,
    filter: XAudio2FilterParameters,
    is_output_filter: bool,
) -> Vec<f32> {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    let (eng, src) = setup_voice(&xaudio2);
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();

    let params_bytes = filter.to_le_bytes();
    let (slot, args): (u16, Vec<u64>) = if is_output_filter {
        (10, vec![0, ptr_u64(params_bytes.as_ptr()), 0])
    } else {
        (8, vec![ptr_u64(params_bytes.as_ptr()), 0])
    };
    assert_eq!(
        xaudio2.invoke_com(src_id, src, slot, &args).return_value,
        HRESULT_S_OK
    );

    let pcm = sine_bytes(freq_hz, FRAME_COUNT);
    let xbuf = XAudio2Buffer {
        audio_bytes: u32::try_from(pcm.len()).unwrap_or(0),
        audio_data: ptr_u64(pcm.as_ptr()),
        ..XAudio2Buffer::default()
    };
    let xbuf_bytes = xbuf.to_le_bytes();
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 21, &[ptr_u64(xbuf_bytes.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );

    let mut rendered = Vec::new();
    {
        let mut tables = match xaudio2.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => panic!("lock failed: {err}"),
        };
        let Some(voice) = tables.source_voices.get_mut(&src) else {
            panic!("missing voice");
        };
        render_voice_frames(voice, FRAME_COUNT, 1.0, None, &mut rendered);
    }
    xaudio2.release_com(src_id, src);
    xaudio2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
    rendered.into_iter().step_by(2).collect()
}

#[test]
fn xaudio2_filter_identity_passthrough_and_com_roundtrip() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    let (eng, src) = setup_voice(&xaudio2);
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();

    let custom = XAudio2FilterParameters {
        filter_type: 2,
        frequency: 0.25,
        one_over_q: 0.75,
    };
    let custom_bytes = custom.to_le_bytes();
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 8, &[ptr_u64(custom_bytes.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );
    let mut got_raw = [0u8; XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE];
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 9, &[ptr_u64(got_raw.as_mut_ptr())])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(XAudio2FilterParameters::from_le_bytes(got_raw), custom);

    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 10, &[0, ptr_u64(custom_bytes.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );
    let mut got_out_raw = [0u8; XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE];
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 11, &[0, ptr_u64(got_out_raw.as_mut_ptr())])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(XAudio2FilterParameters::from_le_bytes(got_out_raw), custom);
    xaudio2.release_com(src_id, src);
    xaudio2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);

    let out = render_filtered_mono(1000.0, XAudio2FilterParameters::default(), false);
    assert_eq!(out.len(), FRAME_COUNT);
    for (idx, &got) in out.iter().enumerate() {
        let t = f32::from(u16::try_from(idx).unwrap_or(0)) / SAMPLE_RATE_HZ;
        let want = (TAU * 1000.0 * t).sin();
        assert!((got - want).abs() < 1.0e-5, "idx {idx}: {got} vs {want}");
    }
}

#[test]
fn xaudio2_low_pass_and_high_pass_frequency_response() {
    let ref_rms = std::f32::consts::FRAC_1_SQRT_2;
    let lp = XAudio2FilterParameters {
        filter_type: 0,
        frequency: svf_frequency(500.0),
        one_over_q: 1.0,
    };
    let lp_low = rms(&render_filtered_mono(100.0, lp, false)[STEADY_START..]);
    let lp_high = rms(&render_filtered_mono(6000.0, lp, false)[STEADY_START..]);
    assert!(lp_low > 0.85 * ref_rms, "lp_low={lp_low}");
    assert!(lp_high < 0.15 * ref_rms, "lp_high={lp_high}");

    let hp = XAudio2FilterParameters {
        filter_type: 2,
        frequency: svf_frequency(2000.0),
        one_over_q: 1.0,
    };
    let hp_low = rms(&render_filtered_mono(100.0, hp, false)[STEADY_START..]);
    let hp_high = rms(&render_filtered_mono(8000.0, hp, false)[STEADY_START..]);
    assert!(hp_high > 0.85 * ref_rms, "hp_high={hp_high}");
    assert!(hp_low < 0.15 * ref_rms, "hp_low={hp_low}");

    let out_lp_high = rms(&render_filtered_mono(6000.0, lp, true)[STEADY_START..]);
    assert!(out_lp_high < 0.15 * ref_rms, "out_lp_high={out_lp_high}");
}

#[test]
fn xaudio2_band_pass_and_notch_selectivity() {
    let ref_rms = std::f32::consts::FRAC_1_SQRT_2;
    let bp = XAudio2FilterParameters {
        filter_type: 1,
        frequency: svf_frequency(1000.0),
        one_over_q: 0.5,
    };
    let bp_low = rms(&render_filtered_mono(100.0, bp, false)[STEADY_START..]);
    let bp_mid = rms(&render_filtered_mono(1000.0, bp, false)[STEADY_START..]);
    let bp_high = rms(&render_filtered_mono(8000.0, bp, false)[STEADY_START..]);
    assert!(bp_mid > 4.0 * bp_low, "bp_mid={bp_mid} bp_low={bp_low}");
    assert!(bp_mid > 4.0 * bp_high, "bp_mid={bp_mid} bp_high={bp_high}");

    let notch = XAudio2FilterParameters {
        filter_type: 3,
        frequency: svf_frequency(1000.0),
        one_over_q: 0.5,
    };
    let n_low = rms(&render_filtered_mono(100.0, notch, false)[STEADY_START..]);
    let n_mid = rms(&render_filtered_mono(1000.0, notch, false)[STEADY_START..]);
    let n_high = rms(&render_filtered_mono(8000.0, notch, false)[STEADY_START..]);
    assert!(n_low > 0.85 * ref_rms, "n_low={n_low}");
    assert!(n_high > 0.85 * ref_rms, "n_high={n_high}");
    assert!(n_mid < 0.1 * ref_rms, "n_mid={n_mid}");
}

#[test]
fn xaudio2_one_pole_filters_and_sanitization_stability() {
    let ref_rms = std::f32::consts::FRAC_1_SQRT_2;
    let one_pole_lp = XAudio2FilterParameters {
        filter_type: 4,
        frequency: one_pole_frequency(500.0),
        one_over_q: 1.0,
    };
    let low_pass_bass = rms(&render_filtered_mono(100.0, one_pole_lp, false)[STEADY_START..]);
    let low_pass_treble = rms(&render_filtered_mono(8000.0, one_pole_lp, false)[STEADY_START..]);
    assert!(low_pass_bass > 0.8 * ref_rms, "bass={low_pass_bass}");
    assert!(low_pass_treble < 0.2 * ref_rms, "treble={low_pass_treble}");

    let high_pass_one_pole = XAudio2FilterParameters {
        filter_type: 5,
        frequency: one_pole_frequency(2000.0),
        one_over_q: 1.0,
    };
    let high_pass_bass =
        rms(&render_filtered_mono(100.0, high_pass_one_pole, false)[STEADY_START..]);
    let high_pass_treble =
        rms(&render_filtered_mono(8000.0, high_pass_one_pole, false)[STEADY_START..]);
    assert!(
        high_pass_treble > 0.8 * ref_rms,
        "treble={high_pass_treble}"
    );
    assert!(high_pass_bass < 0.2 * ref_rms, "bass={high_pass_bass}");

    let bad_values = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        0.0,
        1.0,
        1.5,
        10.0,
    ];
    for filter_type in 0..=6u32 {
        for &freq in &bad_values {
            for &one_over_q in &bad_values {
                let mut state = VoiceFilterState::default();
                let params = XAudio2FilterParameters {
                    filter_type,
                    frequency: freq,
                    one_over_q,
                };
                let resolved = crate::xaudio2_filter::ResolvedFilter::from_parameters(params);
                for idx in 0..512usize {
                    let s = if idx % 2 == 0 { 1.0 } else { -1.0 };
                    let mut frame = [s, if idx == 17 { f32::NAN } else { -s }];
                    state.process_frame(resolved, &mut frame);
                    for sample in frame {
                        assert!(
                            sample.is_finite() && sample.abs() < 10.0,
                            "type={filter_type} f={freq} q={one_over_q} idx={idx} got={sample}"
                        );
                    }
                }
            }
        }
    }
}
