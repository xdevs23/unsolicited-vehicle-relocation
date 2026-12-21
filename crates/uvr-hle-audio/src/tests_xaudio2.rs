// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, ApiStatus, AudioBackend, ComDispatcher, SymbolKey};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL};
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::tests_audio_pipeline::{read_source_state_at, start_source_at};
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    Guid, IID_IXAUDIO2, KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_ADPCM, WAVE_FORMAT_EXTENSIBLE,
    WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WAVE_FORMAT_XMA2, WAVEFORMATEX_WIRE_SIZE,
    WaveFormatEx, XAUDIO2_BUFFER_WIRE_SIZE, XAUDIO2_DLL_NAME, XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE,
    XAUDIO2_VOICE_DETAILS_WIRE_SIZE, XAUDIO2_VOICE_STATE_WIRE_SIZE, XAudio2Buffer,
    XAudio2FilterParameters, XAudio2VoiceDetails, XAudio2VoiceState,
};
use crate::xaudio2_voices::channel_mask_for_channels;

fn create_xaudio2_engine(xaudio2: &XAudio2Module) -> u64 {
    let mut out_engine: u64 = 0;
    let create = xaudio2.invoke(
        &SymbolKey::Ordinal(1),
        &[ptr_u64(&raw mut out_engine), 0, 0],
    );
    assert_eq!(create.status, ApiStatus::Ok);
    assert_eq!(create.return_value, HRESULT_S_OK);
    let Some(engine_obj) = create.created_object else {
        panic!("expected XAudio2 engine COM proxy");
    };
    engine_obj.handle
}

fn create_mastering_voice(xaudio2: &XAudio2Module, eng: u64, channels: u64, rate: u64) -> u64 {
    let mut out_master: u64 = 0;
    let master_res = xaudio2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        eng,
        7,
        &[ptr_u64(&raw mut out_master), channels, rate, 0, 0, 0, 0],
    );
    assert_eq!(master_res.return_value, HRESULT_S_OK);
    let Some(master_obj) = master_res.created_object else {
        panic!("expected mastering voice COM proxy");
    };
    master_obj.handle
}

fn pcm_48k_stereo() -> WaveFormatEx {
    WaveFormatEx {
        format_tag: WAVE_FORMAT_PCM,
        channels: 2,
        samples_per_sec: 48_000,
        avg_bytes_per_sec: 192_000,
        block_align: 4,
        bits_per_sample: 16,
        cb_size: 0,
    }
}

fn create_source_voice_with_format(xaudio2: &XAudio2Module, eng: u64, wfx: WaveFormatEx) -> u64 {
    let mut packed = [0u8; WAVEFORMATEX_WIRE_SIZE + 1];
    packed[1..].copy_from_slice(&wfx.to_le_bytes());
    let unaligned_ptr = ptr_u64(packed.as_ptr().wrapping_add(1));
    let mut out_src: u64 = 0;
    let src_res = xaudio2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        eng,
        5,
        &[
            ptr_u64(&raw mut out_src),
            unaligned_ptr,
            0,
            u64::from(2.0f32.to_bits()),
            0,
            0,
            0,
        ],
    );
    assert_eq!(src_res.return_value, HRESULT_S_OK);
    let Some(src_obj) = src_res.created_object else {
        panic!("expected source voice COM proxy");
    };
    src_obj.handle
}

fn new_test_xaudio2() -> XAudio2Module {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    XAudio2Module::new(fallback)
}

#[test]
fn xaudio2_mastering_voice_channel_masks_and_release_com() {
    assert_eq!(channel_mask_for_channels(1), 0x4);
    assert_eq!(channel_mask_for_channels(2), 0x3);
    assert_eq!(channel_mask_for_channels(4), 0x33);
    assert_eq!(channel_mask_for_channels(6), 0x3F);
    assert_eq!(channel_mask_for_channels(8), 0x63F);
    assert_eq!(channel_mask_for_channels(3), 0x7);

    let xaudio2 = new_test_xaudio2();
    assert_eq!(xaudio2.dll_name(), XAUDIO2_DLL_NAME);
    let eng = create_xaudio2_engine(&xaudio2);
    let xa2_id = ComInterfaceId::XAudio2.as_u32();
    let mut qi_out: u64 = 0;
    let iid_xa2 = IID_IXAUDIO2;
    assert_eq!(
        xaudio2
            .invoke_com(
                xa2_id,
                eng,
                0,
                &[ptr_u64(&raw const iid_xa2), ptr_u64(&raw mut qi_out)],
            )
            .return_value,
        HRESULT_S_OK
    );

    let master = create_mastering_voice(&xaudio2, eng, 8, 48_000);
    let m_id = ComInterfaceId::XAudio2MasteringVoice.as_u32();

    let mut details_raw = [0u8; XAUDIO2_VOICE_DETAILS_WIRE_SIZE];
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 0, &[ptr_u64(details_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    let details = XAudio2VoiceDetails::from_le_bytes(details_raw);
    assert_eq!(
        (details.input_channels, details.input_sample_rate),
        (8, 48_000)
    );

    let mut mask: u32 = 0;
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 19, &[ptr_u64(&raw mut mask)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(mask, 0x63F);

    xaudio2.release_com(m_id, master);
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 19, &[ptr_u64(&raw mut mask)])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    xaudio2.release_com(xa2_id, eng);
}

#[test]
fn xaudio2_voice_effect_filter_channel_volume_and_matrix_outputs() {
    let xaudio2 = new_test_xaudio2();
    let eng = create_xaudio2_engine(&xaudio2);
    let master = create_mastering_voice(&xaudio2, eng, 2, 48_000);
    let m_id = ComInterfaceId::XAudio2MasteringVoice.as_u32();

    let mut effect_enabled: u32 = 1;
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 5, &[0, ptr_u64(&raw mut effect_enabled)])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(effect_enabled, 0);
    assert_eq!(
        xaudio2.invoke_com(m_id, master, 7, &[0, 0, 0]).return_value,
        XAUDIO2_E_INVALID_CALL
    );

    let mut filter_raw = [0u8; XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE];
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 9, &[ptr_u64(filter_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        XAudio2FilterParameters::from_le_bytes(filter_raw),
        XAudio2FilterParameters::default()
    );

    let set_vols = [0.25f32, 0.75f32];
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 14, &[2, ptr_u64(set_vols.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );
    let mut got_vols = [0.0f32; 2];
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 15, &[2, ptr_u64(got_vols.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert!((got_vols[0] - 0.25).abs() < 0.001 && (got_vols[1] - 0.75).abs() < 0.001);

    let mut matrix = [9.0f32; 4];
    assert_eq!(
        xaudio2
            .invoke_com(m_id, master, 17, &[0, 2, 2, ptr_u64(matrix.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(matrix, [1.0, 0.0, 0.0, 1.0]);

    xaudio2.release_com(m_id, master);
    xaudio2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}

fn build_extensible_wfx(subformat: Guid) -> [u8; 40] {
    let ext_wfx = WaveFormatEx {
        format_tag: WAVE_FORMAT_EXTENSIBLE,
        channels: 6,
        samples_per_sec: 48_000,
        block_align: 12,
        bits_per_sample: 16,
        cb_size: 22,
        ..WaveFormatEx::default()
    };
    let mut ext_buf = [0u8; 40];
    ext_buf[0..18].copy_from_slice(&ext_wfx.to_le_bytes());
    ext_buf[24..28].copy_from_slice(&subformat.data1.to_le_bytes());
    ext_buf[28..30].copy_from_slice(&subformat.data2.to_le_bytes());
    ext_buf[30..32].copy_from_slice(&subformat.data3.to_le_bytes());
    ext_buf[32..40].copy_from_slice(&subformat.data4);
    ext_buf
}

#[test]
fn xaudio2_source_voice_validates_wave_formats() {
    let xaudio2 = new_test_xaudio2();
    let eng = create_xaudio2_engine(&xaudio2);
    let xa2_id = ComInterfaceId::XAudio2.as_u32();
    let mut out_src: u64 = 0;

    assert_eq!(
        xaudio2
            .invoke_com(
                xa2_id,
                eng,
                5,
                &[ptr_u64(&raw mut out_src), 0, 0, 0, 0, 0, 0]
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );

    let bad_pcm = WaveFormatEx {
        format_tag: WAVE_FORMAT_PCM,
        channels: 2,
        samples_per_sec: 48_000,
        block_align: 0,
        bits_per_sample: 16,
        ..WaveFormatEx::default()
    };
    let bad_bytes = bad_pcm.to_le_bytes();
    assert_eq!(
        xaudio2
            .invoke_com(
                xa2_id,
                eng,
                5,
                &[
                    ptr_u64(&raw mut out_src),
                    ptr_u64(bad_bytes.as_ptr()),
                    0,
                    0,
                    0,
                    0,
                    0
                ],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );

    for fmt in [
        WaveFormatEx {
            format_tag: WAVE_FORMAT_IEEE_FLOAT,
            channels: 2,
            samples_per_sec: 48_000,
            block_align: 8,
            bits_per_sample: 32,
            ..WaveFormatEx::default()
        },
        WaveFormatEx {
            format_tag: WAVE_FORMAT_ADPCM,
            channels: 2,
            samples_per_sec: 44_100,
            block_align: 256,
            bits_per_sample: 4,
            ..WaveFormatEx::default()
        },
        WaveFormatEx {
            format_tag: WAVE_FORMAT_XMA2,
            channels: 2,
            samples_per_sec: 48_000,
            block_align: 0,
            bits_per_sample: 16,
            ..WaveFormatEx::default()
        },
    ] {
        let h = create_source_voice_with_format(&xaudio2, eng, fmt);
        xaudio2.release_com(ComInterfaceId::XAudio2SourceVoice.as_u32(), h);
    }
    xaudio2.release_com(xa2_id, eng);
}

#[test]
fn xaudio2_source_voice_validates_extensible_subformat() {
    let xaudio2 = new_test_xaudio2();
    let eng = create_xaudio2_engine(&xaudio2);
    let xa2_id = ComInterfaceId::XAudio2.as_u32();
    let mut out_src: u64 = 0;

    let ext_pcm = build_extensible_wfx(KSDATAFORMAT_SUBTYPE_PCM);
    let ext_ok = xaudio2.invoke_com(
        xa2_id,
        eng,
        5,
        &[
            ptr_u64(&raw mut out_src),
            ptr_u64(ext_pcm.as_ptr()),
            0,
            u64::from(2.0f32.to_bits()),
            0,
            0,
            0,
        ],
    );
    assert_eq!(ext_ok.return_value, HRESULT_S_OK);
    if let Some(obj) = ext_ok.created_object {
        xaudio2.release_com(ComInterfaceId::XAudio2SourceVoice.as_u32(), obj.handle);
    }

    let ext_bad = build_extensible_wfx(Guid {
        data1: 0xDEAD_BEEF,
        data2: 0x1234,
        data3: 0x5678,
        data4: [1, 2, 3, 4, 5, 6, 7, 8],
    });
    assert_eq!(
        xaudio2
            .invoke_com(
                xa2_id,
                eng,
                5,
                &[
                    ptr_u64(&raw mut out_src),
                    ptr_u64(ext_bad.as_ptr()),
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
    xaudio2.release_com(xa2_id, eng);
}

#[test]
fn xaudio2_source_voice_clock_and_unaligned_state_roundtrip() {
    let xaudio2 = new_test_xaudio2();
    let eng = create_xaudio2_engine(&xaudio2);
    let src = create_source_voice_with_format(&xaudio2, eng, pcm_48k_stereo());
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();

    let pcm = [0u8; 4096];
    let xbuf = XAudio2Buffer {
        audio_bytes: 4096,
        audio_data: ptr_u64(pcm.as_ptr()),
        context: 0xABCD,
        ..XAudio2Buffer::default()
    };
    let mut unaligned_buf = [0u8; XAUDIO2_BUFFER_WIRE_SIZE + 1];
    unaligned_buf[1..].copy_from_slice(&xbuf.to_le_bytes());
    assert_eq!(
        xaudio2
            .invoke_com(
                src_id,
                src,
                21,
                &[ptr_u64(unaligned_buf.as_ptr().wrapping_add(1)), 0],
            )
            .return_value,
        HRESULT_S_OK
    );

    let mut state_with_canary = [0xAAu8; XAUDIO2_VOICE_STATE_WIRE_SIZE + 5];
    assert_eq!(
        xaudio2
            .invoke_com(
                src_id,
                src,
                25,
                &[ptr_u64(state_with_canary.as_mut_ptr().wrapping_add(1)), 0],
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(state_with_canary[0], 0xAA);
    assert_eq!(&state_with_canary[21..25], &[0xAA; 4]);
    let mut state_slice = [0u8; XAUDIO2_VOICE_STATE_WIRE_SIZE];
    state_slice.copy_from_slice(&state_with_canary[1..21]);
    let stopped_state = XAudio2VoiceState::from_le_bytes(state_slice);
    assert_eq!(
        (
            stopped_state.buffers_queued,
            stopped_state.samples_played,
            stopped_state.current_buffer_context,
        ),
        (1, 0, 0xABCD)
    );

    let base = Instant::now();
    start_source_at(&xaudio2, src, base);
    let mid_state = read_source_state_at(&xaudio2, src, base + Duration::from_millis(10));
    assert_eq!(
        (mid_state.samples_played, mid_state.buffers_queued),
        (480, 1)
    );
    let drained_state = read_source_state_at(&xaudio2, src, base + Duration::from_millis(25));
    assert_eq!(
        (drained_state.samples_played, drained_state.buffers_queued),
        (1024, 0)
    );
    let mut drained_state_raw = [0u8; XAUDIO2_VOICE_STATE_WIRE_SIZE];
    assert_eq!(
        xaudio2
            .invoke_com(
                src_id,
                src,
                25,
                &[ptr_u64(drained_state_raw.as_mut_ptr()), 0],
            )
            .status,
        ApiStatus::Ok
    );
    let wire_state = XAudio2VoiceState::from_le_bytes(drained_state_raw);
    assert_eq!(
        (wire_state.samples_played, wire_state.buffers_queued),
        (1024, 0)
    );

    assert_eq!(
        xaudio2.invoke_com(src_id, src, 22, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xaudio2.invoke_com(src_id, src, 20, &[0, 0]).return_value,
        HRESULT_S_OK
    );
    xaudio2.release_com(src_id, src);
    assert_eq!(
        xaudio2.invoke_com(src_id, src, 22, &[]).return_value,
        HRESULT_E_INVALIDARG
    );
    xaudio2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}
