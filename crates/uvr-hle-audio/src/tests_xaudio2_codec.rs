// SPDX-License-Identifier: MIT

use crate::xaudio2_abi::{
    WAVEFORMATEX_WIRE_SIZE, WaveFormatEx, XAUDIO2_BUFFER_WIRE_SIZE,
    XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE, XAUDIO2_VOICE_DETAILS_WIRE_SIZE,
    XAUDIO2_VOICE_STATE_WIRE_SIZE, XAudio2Buffer, XAudio2PerformanceData, XAudio2VoiceDetails,
    XAudio2VoiceState,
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
