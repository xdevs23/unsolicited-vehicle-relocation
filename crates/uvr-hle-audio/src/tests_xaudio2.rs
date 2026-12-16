// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, SymbolKey};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL};
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    IID_IXAUDIO2, WAVE_FORMAT_ADPCM, WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT,
    WAVE_FORMAT_PCM, WAVE_FORMAT_XMA2, WAVEFORMATEX_WIRE_SIZE, WaveFormatEx,
    XAUDIO2_BUFFER_WIRE_SIZE, XAUDIO2_DLL_NAME, XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE,
    XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE, XAUDIO2_VOICE_DETAILS_WIRE_SIZE,
    XAUDIO2_VOICE_STATE_WIRE_SIZE, XAudio2Buffer, XAudio2FilterParameters, XAudio2PerformanceData,
    XAudio2VoiceDetails, XAudio2VoiceState,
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

#[test]
fn packed_xaudio2_wire_sizes_and_unaligned_round_trips() {
    assert_eq!(WAVEFORMATEX_WIRE_SIZE, 18);
    assert_eq!(XAUDIO2_BUFFER_WIRE_SIZE, 44);
    assert_eq!(XAUDIO2_VOICE_STATE_WIRE_SIZE, 20);
    assert_eq!(XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE, 12);
    assert_eq!(XAUDIO2_VOICE_DETAILS_WIRE_SIZE, 16);
    assert_eq!(XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE, 64);

    let wfx = pcm_48k_stereo();
    assert_eq!(WaveFormatEx::from_le_bytes(wfx.to_le_bytes()), wfx);

    let xbuf = XAudio2Buffer {
        flags: 0x40,
        audio_bytes: 4096,
        audio_data: 0x1122_3344_5566_7788,
        play_begin: 10,
        play_length: 500,
        loop_begin: 20,
        loop_length: 100,
        loop_count: 2,
        context: 0xDEAD_BEEF_CAFE_BABE,
    };
    let buf_bytes = xbuf.to_le_bytes();
    assert_eq!(&buf_bytes[36..44], &0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
    assert_eq!(XAudio2Buffer::from_le_bytes(buf_bytes), xbuf);

    let state = XAudio2VoiceState {
        current_buffer_context: 0xABCD,
        buffers_queued: 3,
        samples_played: 98_765,
    };
    let state_bytes = state.to_le_bytes();
    assert_eq!(&state_bytes[12..20], &98_765u64.to_le_bytes());
    assert_eq!(XAudio2VoiceState::from_le_bytes(state_bytes), state);
}

#[test]
fn xaudio2_mastering_voice_channel_masks_and_release_com() {
    assert_eq!(channel_mask_for_channels(1), 0x4);
    assert_eq!(channel_mask_for_channels(2), 0x3);
    assert_eq!(channel_mask_for_channels(4), 0x33);
    assert_eq!(channel_mask_for_channels(6), 0x3F);
    assert_eq!(channel_mask_for_channels(8), 0x63F);
    assert_eq!(channel_mask_for_channels(3), 0x7);

    let xaudio2 = XAudio2Module::new(SilentAudioSink::new());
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
    let xaudio2 = XAudio2Module::new(SilentAudioSink::new());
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

#[test]
fn xaudio2_source_voice_validates_wave_formats() {
    let xaudio2 = XAudio2Module::new(SilentAudioSink::new());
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
            format_tag: WAVE_FORMAT_EXTENSIBLE,
            channels: 6,
            samples_per_sec: 48_000,
            block_align: 12,
            bits_per_sample: 16,
            cb_size: 22,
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
fn xaudio2_source_voice_clock_and_unaligned_state_roundtrip() {
    let xaudio2 = XAudio2Module::new(SilentAudioSink::new());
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

    assert_eq!(
        xaudio2.invoke_com(src_id, src, 19, &[0, 0]).return_value,
        HRESULT_S_OK
    );
    {
        let mut tables = match xaudio2.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => panic!("lock failed: {err}"),
        };
        let Some(voice) = tables.source_voices.get_mut(&src) else {
            panic!("source voice missing");
        };
        let base = Instant::now();
        voice.started_at = Some(base);
        voice.advance_clock(base + Duration::from_millis(10), true);
        assert_eq!(
            (voice.completed_samples, voice.queued_buffers.len()),
            (480, 1)
        );
        voice.advance_clock(base + Duration::from_millis(25), true);
        assert_eq!(
            (voice.completed_samples, voice.queued_buffers.len()),
            (1024, 0)
        );
    }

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

#[test]
fn xaudio2_performance_data_is_scoped_per_engine() {
    let xaudio2 = XAudio2Module::new(SilentAudioSink::new());
    let eng1 = create_xaudio2_engine(&xaudio2);
    let eng2 = create_xaudio2_engine(&xaudio2);
    let xa2_id = ComInterfaceId::XAudio2.as_u32();
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let src = create_source_voice_with_format(&xaudio2, eng1, pcm_48k_stereo());
    assert_eq!(
        xaudio2.invoke_com(src_id, src, 19, &[0, 0]).return_value,
        HRESULT_S_OK
    );

    let mut perf1_raw = [0u8; XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE];
    let mut perf2_raw = [0u8; XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE];
    assert_eq!(
        xaudio2
            .invoke_com(xa2_id, eng1, 11, &[ptr_u64(perf1_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        xaudio2
            .invoke_com(xa2_id, eng2, 11, &[ptr_u64(perf2_raw.as_mut_ptr())])
            .status,
        ApiStatus::Ok
    );
    let perf1 = XAudio2PerformanceData::from_le_bytes(perf1_raw);
    let perf2 = XAudio2PerformanceData::from_le_bytes(perf2_raw);
    assert_eq!(
        (
            perf1.total_source_voice_count,
            perf1.active_source_voice_count
        ),
        (1, 1)
    );
    assert_eq!(
        (
            perf2.total_source_voice_count,
            perf2.active_source_voice_count
        ),
        (0, 0)
    );

    xaudio2.release_com(src_id, src);
    xaudio2.release_com(xa2_id, eng1);
    xaudio2.release_com(xa2_id, eng2);
}
