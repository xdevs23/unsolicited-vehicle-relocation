// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, ApiStatus, AudioBackend, ComDispatcher, SymbolKey};

use crate::error::HRESULT_S_OK;
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    WAVE_FORMAT_PCM, WAVEFORMATEX_WIRE_SIZE, WaveFormatEx, XAUDIO2_BUFFER_WIRE_SIZE,
    XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE, XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE,
    XAUDIO2_VOICE_DETAILS_WIRE_SIZE, XAUDIO2_VOICE_STATE_WIRE_SIZE, XAudio2Buffer,
    XAudio2PerformanceData, XAudio2VoiceDetails, XAudio2VoiceState,
};

impl WaveFormatEx {
    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; WAVEFORMATEX_WIRE_SIZE] {
        let mut out = [0u8; WAVEFORMATEX_WIRE_SIZE];
        out[0..2].copy_from_slice(&self.format_tag.to_le_bytes());
        out[2..4].copy_from_slice(&self.channels.to_le_bytes());
        out[4..8].copy_from_slice(&self.samples_per_sec.to_le_bytes());
        out[8..12].copy_from_slice(&self.avg_bytes_per_sec.to_le_bytes());
        out[12..14].copy_from_slice(&self.block_align.to_le_bytes());
        out[14..16].copy_from_slice(&self.bits_per_sample.to_le_bytes());
        out[16..18].copy_from_slice(&self.cb_size.to_le_bytes());
        out
    }
}

impl XAudio2VoiceDetails {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAUDIO2_VOICE_DETAILS_WIRE_SIZE]) -> Self {
        Self {
            creation_flags: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            active_flags: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            input_channels: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            input_sample_rate: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        }
    }
}

impl XAudio2Buffer {
    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAUDIO2_BUFFER_WIRE_SIZE] {
        let mut out = [0u8; XAUDIO2_BUFFER_WIRE_SIZE];
        out[0..4].copy_from_slice(&self.flags.to_le_bytes());
        out[4..8].copy_from_slice(&self.audio_bytes.to_le_bytes());
        out[8..16].copy_from_slice(&self.audio_data.to_le_bytes());
        out[16..20].copy_from_slice(&self.play_begin.to_le_bytes());
        out[20..24].copy_from_slice(&self.play_length.to_le_bytes());
        out[24..28].copy_from_slice(&self.loop_begin.to_le_bytes());
        out[28..32].copy_from_slice(&self.loop_length.to_le_bytes());
        out[32..36].copy_from_slice(&self.loop_count.to_le_bytes());
        out[36..44].copy_from_slice(&self.context.to_le_bytes());
        out
    }
}

impl XAudio2VoiceState {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAUDIO2_VOICE_STATE_WIRE_SIZE]) -> Self {
        Self {
            current_buffer_context: u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]),
            buffers_queued: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            samples_played: u64::from_le_bytes([
                b[12], b[13], b[14], b[15], b[16], b[17], b[18], b[19],
            ]),
        }
    }
}

impl XAudio2PerformanceData {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE]) -> Self {
        Self {
            audio_cycles_since_last_query: u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]),
            total_cycles_since_last_query: u64::from_le_bytes([
                b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
            ]),
            minimum_cycles_per_quantum: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            maximum_cycles_per_quantum: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            memory_usage_in_bytes: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            current_latency_in_samples: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
            glitches_since_engine_started: u32::from_le_bytes([b[32], b[33], b[34], b[35]]),
            active_source_voice_count: u32::from_le_bytes([b[36], b[37], b[38], b[39]]),
            total_source_voice_count: u32::from_le_bytes([b[40], b[41], b[42], b[43]]),
            active_submix_voice_count: u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
            active_resampler_count: u32::from_le_bytes([b[48], b[49], b[50], b[51]]),
            active_matrix_mix_count: u32::from_le_bytes([b[52], b[53], b[54], b[55]]),
            active_xma_source_voices: u32::from_le_bytes([b[56], b[57], b[58], b[59]]),
            active_xma_streams: u32::from_le_bytes([b[60], b[61], b[62], b[63]]),
        }
    }
}

#[test]
fn packed_xaudio2_wire_sizes_and_unaligned_round_trips() {
    assert_eq!(WAVEFORMATEX_WIRE_SIZE, 18);
    assert_eq!(XAUDIO2_BUFFER_WIRE_SIZE, 44);
    assert_eq!(XAUDIO2_VOICE_STATE_WIRE_SIZE, 20);
    assert_eq!(XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE, 12);
    assert_eq!(XAUDIO2_VOICE_DETAILS_WIRE_SIZE, 16);
    assert_eq!(XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE, 64);

    let wfx = WaveFormatEx {
        format_tag: WAVE_FORMAT_PCM,
        channels: 2,
        samples_per_sec: 48_000,
        avg_bytes_per_sec: 192_000,
        block_align: 4,
        bits_per_sample: 16,
        cb_size: 0,
    };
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
fn xaudio2_performance_data_is_scoped_per_engine() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    let mut out1: u64 = 0;
    let c1 = xaudio2.invoke(&SymbolKey::Ordinal(1), &[ptr_u64(&raw mut out1), 0, 0]);
    let Some(eng1) = c1.created_object.map(|o| o.handle) else {
        panic!("expected engine 1");
    };
    let mut out2: u64 = 0;
    let c2 = xaudio2.invoke(&SymbolKey::Ordinal(1), &[ptr_u64(&raw mut out2), 0, 0]);
    let Some(eng2) = c2.created_object.map(|o| o.handle) else {
        panic!("expected engine 2");
    };
    let xa2_id = ComInterfaceId::XAudio2.as_u32();
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let wfx = WaveFormatEx {
        format_tag: WAVE_FORMAT_PCM,
        channels: 2,
        samples_per_sec: 48_000,
        avg_bytes_per_sec: 192_000,
        block_align: 4,
        bits_per_sample: 16,
        cb_size: 0,
    };
    let wfx_bytes = wfx.to_le_bytes();
    let mut out_src: u64 = 0;
    let src_res = xaudio2.invoke_com(
        xa2_id,
        eng1,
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
    let Some(src) = src_res.created_object.map(|o| o.handle) else {
        panic!("expected source voice");
    };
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
