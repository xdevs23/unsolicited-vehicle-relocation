// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Instant;

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader};
use uvr_runtime_core::{ApiModule, ApiStatus, AudioBackend, ComDispatcher, SymbolKey};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::tests_audio_pipeline::{TestFrameRecorder, duration_for_frames, pump_active_at};
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx, XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE,
    XAUDIO2_SEND_DESCRIPTOR_WIRE_SIZE, XAUDIO2_VOICE_DETAILS_WIRE_SIZE, XAUDIO2_VOICE_MUSIC,
    XAUDIO2_VOICE_NOPITCH, XAUDIO2_VOICE_SENDS_WIRE_SIZE, XAUDIO2_VOICE_USEFILTER, XAudio2Buffer,
    XAudio2PerformanceData, XAudio2SendDescriptor, XAudio2VoiceDetails, XAudio2VoiceSends,
};
use crate::xaudio2_actor::XAudio2Command;

pub(crate) const SAMPLE_RATE_HZ: f32 = 48_000.0;

pub(crate) fn new_recorded_engine() -> (XAudio2Module, u64, Arc<TestFrameRecorder>) {
    let recorder = Arc::new(TestFrameRecorder::new());
    let xaudio2 = XAudio2Module::new(Arc::clone(&recorder) as Arc<dyn AudioBackend>);
    let eng = new_engine_on(&xaudio2);
    (xaudio2, eng, recorder)
}

pub(crate) fn pump_routed(
    xa2: &XAudio2Module,
    recorder: &TestFrameRecorder,
    eng: u64,
    srcs: &[u64],
    frames: u64,
) -> (Vec<f32>, Instant) {
    let eng_id = ComInterfaceId::XAudio2.as_u32();
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    assert_eq!(
        xa2.invoke_com(eng_id, eng, 9, &[]).return_value,
        HRESULT_S_OK
    );
    for &src in srcs {
        assert_eq!(
            xa2.invoke_com(src_id, src, 19, &[0, 0]).return_value,
            HRESULT_S_OK
        );
    }
    let base = Instant::now();
    match xa2.inner.ask(|reply| XAudio2Command::SetEngineRunning {
        handle: eng,
        running: true,
        now: base,
        reply,
    }) {
        Ok(Ok(_)) => {}
        Ok(Err(err)) | Err(err) => panic!("start engine failed: {err}"),
    }
    let target = base + duration_for_frames(frames);
    let has_more = pump_active_at(xa2, target);
    let samples = recorder.take_all_samples();
    assert!(!samples.is_empty() || !has_more);
    (samples, target)
}

pub(crate) fn encode_send_list(
    descs: &[XAudio2SendDescriptor],
) -> (Vec<u8>, [u8; XAUDIO2_VOICE_SENDS_WIRE_SIZE]) {
    let mut desc_bytes = Vec::with_capacity(descs.len() * XAUDIO2_SEND_DESCRIPTOR_WIRE_SIZE);
    for &desc in descs {
        desc_bytes.extend_from_slice(&desc.flags.to_le_bytes());
        desc_bytes.extend_from_slice(&desc.output_voice.to_le_bytes());
    }
    let sends = XAudio2VoiceSends {
        send_count: u32::try_from(descs.len()).unwrap_or(0),
        sends_ptr: if descs.is_empty() {
            0
        } else {
            ptr_u64(desc_bytes.as_ptr())
        },
    };
    let mut hdr = [0u8; XAUDIO2_VOICE_SENDS_WIRE_SIZE];
    hdr[0..4].copy_from_slice(&sends.send_count.to_le_bytes());
    hdr[4..12].copy_from_slice(&sends.sends_ptr.to_le_bytes());
    (desc_bytes, hdr)
}

pub(crate) fn make_proxy(iface: ComInterfaceId, handle: u64) -> ComProxyHeader {
    ComProxyHeader {
        vtbl: 0,
        refs: 1,
        iface_id: iface.as_u32(),
        handle,
    }
}

pub(crate) fn new_engine_on(xa2: &XAudio2Module) -> u64 {
    let mut out: u64 = 0;
    let res = xa2.invoke(&SymbolKey::Ordinal(1), &[ptr_u64(&raw mut out), 0, 0]);
    assert_eq!(
        (res.status, res.return_value),
        (ApiStatus::Ok, HRESULT_S_OK)
    );
    let Some(obj) = res.created_object else {
        panic!("expected engine");
    };
    obj.handle
}

pub(crate) fn new_engine() -> (XAudio2Module, u64) {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    let eng = new_engine_on(&xaudio2);
    (xaudio2, eng)
}

pub(crate) fn create_master(xa2: &XAudio2Module, eng: u64, ch: u32, rate: u32) -> u64 {
    let mut out: u64 = 0;
    let res = xa2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        eng,
        7,
        &[
            ptr_u64(&raw mut out),
            u64::from(ch),
            u64::from(rate),
            0,
            0,
            0,
            0,
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(obj) = res.created_object else {
        panic!("expected master");
    };
    obj.handle
}

pub(crate) fn create_submix(
    xa2: &XAudio2Module,
    eng: u64,
    ch: u32,
    rate: u32,
    flags: u32,
    stage: u32,
    sends: u64,
) -> u64 {
    let mut out: u64 = 0;
    let res = xa2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        eng,
        6,
        &[
            ptr_u64(&raw mut out),
            u64::from(ch),
            u64::from(rate),
            u64::from(flags),
            u64::from(stage),
            sends,
            0,
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(obj) = res.created_object else {
        panic!("expected submix");
    };
    assert_eq!(obj.iface_id, ComInterfaceId::XAudio2SubmixVoice.as_u32());
    obj.handle
}

pub(crate) fn create_source_with_flags(
    xa2: &XAudio2Module,
    eng: u64,
    ch: u16,
    flags: u32,
    max_ratio: f32,
) -> u64 {
    let block_align = ch.saturating_mul(4);
    let wfx = WaveFormatEx {
        format_tag: WAVE_FORMAT_IEEE_FLOAT,
        channels: ch,
        samples_per_sec: 48_000,
        avg_bytes_per_sec: u32::from(block_align).saturating_mul(48_000),
        block_align,
        bits_per_sample: 32,
        cb_size: 0,
    };
    let wfx_bytes = wfx.to_le_bytes();
    let mut out: u64 = 0;
    let res = xa2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        eng,
        5,
        &[
            ptr_u64(&raw mut out),
            ptr_u64(wfx_bytes.as_ptr()),
            u64::from(flags),
            u64::from(max_ratio.to_bits()),
            0,
            0,
            0,
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(obj) = res.created_object else {
        panic!("expected source");
    };
    obj.handle
}

pub(crate) fn create_source(xa2: &XAudio2Module, eng: u64, ch: u16, max_ratio: f32) -> u64 {
    create_source_with_flags(xa2, eng, ch, 0, max_ratio)
}

pub(crate) fn submit_f32(xa2: &XAudio2Module, src: u64, samples: &[f32]) {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    let xbuf = XAudio2Buffer {
        audio_bytes: u32::try_from(bytes.len()).unwrap_or(0),
        audio_data: ptr_u64(bytes.as_ptr()),
        ..XAudio2Buffer::default()
    };
    let raw = xbuf.to_le_bytes();
    assert_eq!(
        xa2.invoke_com(
            ComInterfaceId::XAudio2SourceVoice.as_u32(),
            src,
            21,
            &[ptr_u64(raw.as_ptr()), 0],
        )
        .return_value,
        HRESULT_S_OK,
    );
}

pub(crate) fn set_sends(
    xa2: &XAudio2Module,
    iface: ComInterfaceId,
    voice: u64,
    descs: &[XAudio2SendDescriptor],
) -> u64 {
    let (desc_bytes, hdr) = encode_send_list(descs);
    let hr = xa2
        .invoke_com(iface.as_u32(), voice, 1, &[ptr_u64(hdr.as_ptr())])
        .return_value;
    drop(desc_bytes);
    hr
}

pub(crate) fn rms_f64(samples: &[f32]) -> f64 {
    let mut count = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let x = f64::from(s);
        sum_sq += x * x;
        count += 1.0;
    }
    if count == 0.0 {
        0.0
    } else {
        (sum_sq / count).sqrt()
    }
}

pub(crate) fn svf_frequency(cutoff_hz: f32) -> f32 {
    2.0 * (std::f32::consts::PI * cutoff_hz / SAMPLE_RATE_HZ).sin()
}

#[test]
fn submix_voice_creation_details_perf_count_and_destroy() {
    let (xa2, eng) = new_engine();
    let xa2_id = ComInterfaceId::XAudio2.as_u32();
    let sub_id = ComInterfaceId::XAudio2SubmixVoice.as_u32();
    let master = create_master(&xa2, eng, 2, 48_000);

    let mut out_sub: u64 = 0;
    assert_eq!(
        xa2.invoke_com(
            xa2_id,
            eng,
            6,
            &[ptr_u64(&raw mut out_sub), 0, 48_000, 0, 0, 0, 0],
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        xa2.invoke_com(
            xa2_id,
            eng,
            6,
            &[ptr_u64(&raw mut out_sub), 2, 500, 0, 0, 0, 0],
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );
    for bad_flag in [XAUDIO2_VOICE_NOPITCH, XAUDIO2_VOICE_MUSIC, 0x8000] {
        assert_eq!(
            xa2.invoke_com(
                xa2_id,
                eng,
                6,
                &[
                    ptr_u64(&raw mut out_sub),
                    2,
                    48_000,
                    u64::from(bad_flag),
                    0,
                    0,
                    0,
                ],
            )
            .return_value,
            HRESULT_E_INVALIDARG
        );
    }

    let sub = create_submix(&xa2, eng, 6, 48_000, XAUDIO2_VOICE_USEFILTER, 2, 0);
    let mut details_raw = [0u8; XAUDIO2_VOICE_DETAILS_WIRE_SIZE];
    assert_eq!(
        xa2.invoke_com(sub_id, sub, 0, &[ptr_u64(details_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    let details = XAudio2VoiceDetails::from_le_bytes(details_raw);
    assert_eq!(
        (
            details.creation_flags,
            details.input_channels,
            details.input_sample_rate
        ),
        (XAUDIO2_VOICE_USEFILTER, 6, 48_000)
    );

    let mut perf_raw = [0u8; XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE];
    assert_eq!(
        xa2.invoke_com(xa2_id, eng, 11, &[ptr_u64(perf_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        XAudio2PerformanceData::from_le_bytes(perf_raw).active_submix_voice_count,
        1
    );

    assert_eq!(
        xa2.invoke_com(xa2_id, eng, 9, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xa2.invoke_com(xa2_id, eng, 11, &[ptr_u64(perf_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        XAudio2PerformanceData::from_le_bytes(perf_raw).active_submix_voice_count,
        0
    );
    assert_eq!(
        xa2.invoke_com(xa2_id, eng, 8, &[]).return_value,
        HRESULT_S_OK
    );

    xa2.release_com(sub_id, sub);
    assert_eq!(
        xa2.invoke_com(xa2_id, eng, 11, &[ptr_u64(perf_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        XAudio2PerformanceData::from_le_bytes(perf_raw).active_submix_voice_count,
        0
    );
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master);
    xa2.release_com(xa2_id, eng);
}

#[test]
fn submix_bus_routing_stage_ordering_and_output_matrix() {
    let (xa2, eng, recorder) = new_recorded_engine();
    let master = create_master(&xa2, eng, 2, 48_000);
    let sub_a = create_submix(&xa2, eng, 2, 48_000, 0, 0, 0);
    let sub_b = create_submix(&xa2, eng, 2, 48_000, 0, 1, 0);
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let sub_id = ComInterfaceId::XAudio2SubmixVoice.as_u32();
    let master_id = ComInterfaceId::XAudio2MasteringVoice.as_u32();

    let first_sub_proxy = make_proxy(ComInterfaceId::XAudio2SubmixVoice, sub_a);
    let second_sub_proxy = make_proxy(ComInterfaceId::XAudio2SubmixVoice, sub_b);
    let master_proxy = make_proxy(ComInterfaceId::XAudio2MasteringVoice, master);

    let send_to = |iface: ComInterfaceId, voice: u64, dst: &ComProxyHeader| {
        assert_eq!(
            set_sends(
                &xa2,
                iface,
                voice,
                &[XAudio2SendDescriptor {
                    flags: 0,
                    output_voice: ptr_u64(dst),
                }],
            ),
            HRESULT_S_OK
        );
    };
    send_to(ComInterfaceId::XAudio2SubmixVoice, sub_a, &second_sub_proxy);
    send_to(ComInterfaceId::XAudio2SubmixVoice, sub_b, &master_proxy);

    let src1 = create_source(&xa2, eng, 2, 2.0);
    let src2 = create_source(&xa2, eng, 2, 2.0);
    send_to(ComInterfaceId::XAudio2SourceVoice, src1, &first_sub_proxy);
    send_to(ComInterfaceId::XAudio2SourceVoice, src2, &second_sub_proxy);

    let swap_matrix = [0.0f32, 1.0, 1.0, 0.0];
    assert_eq!(
        xa2.invoke_com(
            src_id,
            src1,
            16,
            &[
                ptr_u64(&raw const first_sub_proxy),
                2,
                2,
                ptr_u64(swap_matrix.as_ptr()),
                0,
            ],
        )
        .return_value,
        HRESULT_S_OK
    );
    let half = u64::from(0.5f32.to_bits());
    assert_eq!(
        xa2.invoke_com(sub_id, sub_a, 12, &[half, 0]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xa2.invoke_com(sub_id, sub_b, 12, &[half, 0]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xa2.invoke_com(master_id, master, 12, &[half, 0])
            .return_value,
        HRESULT_S_OK
    );

    submit_f32(&xa2, src1, &[0.2, 0.8, 0.2, 0.8]);
    submit_f32(&xa2, src2, &[0.4, 0.0, 0.4, 0.0]);

    let (rendered, _) = pump_routed(&xa2, &recorder, eng, &[src1, src2], 2);
    assert_eq!(rendered.len(), 4);
    let want_l = f32::midpoint(0.8 * 0.5, 0.4) * 0.5;
    let want_r = f32::midpoint(0.2 * 0.5, 0.0) * 0.5;
    assert!((rendered[0] - want_l).abs() < 1.0e-5 && (rendered[1] - want_r).abs() < 1.0e-5);
    assert!((rendered[2] - want_l).abs() < 1.0e-5 && (rendered[3] - want_r).abs() < 1.0e-5);

    xa2.release_com(src_id, src1);
    xa2.release_com(src_id, src2);
    xa2.release_com(sub_id, sub_a);
    xa2.release_com(sub_id, sub_b);
    xa2.release_com(master_id, master);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}
