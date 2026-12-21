// SPDX-License-Identifier: MIT

pub(crate) const XAUDIO2_DLL_NAME: &str = "xaudio2_9.dll";
pub(crate) const XAUDIO2_CREATE_ORDINAL: u16 = 1;

pub(crate) const DEFAULT_SAMPLE_RATE_HZ: u32 = 48_000;
pub(crate) const DEFAULT_CHANNELS: u16 = 2;

pub(crate) const WAVE_FORMAT_PCM: u16 = 0x0001;
pub(crate) const WAVE_FORMAT_ADPCM: u16 = 0x0002;
pub(crate) const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
pub(crate) const WAVE_FORMAT_IMA_ADPCM: u16 = 0x0011;
pub(crate) const WAVE_FORMAT_CONSOLE_IMA_ADPCM: u16 = 0x0069;
pub(crate) const WAVE_FORMAT_XMA2: u16 = 0x0166;
pub(crate) const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

pub(crate) const XAUDIO2_VOICE_NOPITCH: u32 = 0x0002;
pub(crate) const XAUDIO2_VOICE_USEFILTER: u32 = 0x0008;
pub(crate) const XAUDIO2_VOICE_MUSIC: u32 = 0x0010;
pub(crate) const XAUDIO2_VOICE_NOSAMPLESPLAYED: u32 = 0x0100;
pub(crate) const XAUDIO2_SOURCE_VOICE_VALID_FLAGS: u32 = XAUDIO2_VOICE_NOPITCH
    | XAUDIO2_VOICE_USEFILTER
    | XAUDIO2_VOICE_MUSIC
    | XAUDIO2_VOICE_NOSAMPLESPLAYED;
pub(crate) const XAUDIO2_SUBMIX_VOICE_VALID_FLAGS: u32 = XAUDIO2_VOICE_USEFILTER;

pub(crate) const XAUDIO2_END_OF_STREAM: u32 = 0x0040;
pub(crate) const XAUDIO2_SEND_USEFILTER: u32 = 0x0080;
pub(crate) const XAUDIO2_LOOP_INFINITE: u32 = 255;

pub(crate) const XAUDIO2_DEFAULT_FREQ_RATIO: f32 = 2.0;
pub(crate) const XAUDIO2_MIN_FREQ_RATIO: f32 = 1.0 / 1024.0;
pub(crate) const XAUDIO2_MAX_FREQ_RATIO: f32 = 1024.0;
pub(crate) const XAUDIO2_MAX_AUDIO_CHANNELS: u32 = 64;
pub(crate) const XAUDIO2_MIN_SAMPLE_RATE: u32 = 1_000;
pub(crate) const XAUDIO2_MAX_SAMPLE_RATE: u32 = 200_000;

pub(crate) const WAVEFORMATEX_WIRE_SIZE: usize = 18;
pub(crate) const XAUDIO2_BUFFER_WIRE_SIZE: usize = 44;
pub(crate) const XAUDIO2_VOICE_STATE_WIRE_SIZE: usize = 20;
pub(crate) const XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE: usize = 12;
pub(crate) const XAUDIO2_VOICE_DETAILS_WIRE_SIZE: usize = 16;
pub(crate) const XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE: usize = 64;
pub(crate) const XAUDIO2_SEND_DESCRIPTOR_WIRE_SIZE: usize = 12;
pub(crate) const XAUDIO2_VOICE_SENDS_WIRE_SIZE: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct Guid {
    pub(crate) data1: u32,
    pub(crate) data2: u16,
    pub(crate) data3: u16,
    pub(crate) data4: [u8; 8],
}

pub(crate) const IID_IUNKNOWN: Guid = Guid {
    data1: 0x0000_0000,
    data2: 0x0000,
    data3: 0x0000,
    data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};

pub(crate) const IID_IXAUDIO2: Guid = Guid {
    data1: 0x2B02_E3CF,
    data2: 0x2E0B,
    data3: 0x4EC3,
    data4: [0xBE, 0x45, 0x1B, 0x2A, 0x3F, 0xE7, 0x21, 0x0D],
};

pub(crate) const KSDATAFORMAT_SUBTYPE_PCM: Guid = Guid {
    data1: 0x0000_0001,
    data2: 0x0000,
    data3: 0x0010,
    data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
};

pub(crate) const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid {
    data1: 0x0000_0003,
    data2: 0x0000,
    data3: 0x0010,
    data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
};

pub(crate) const WAVEFORMATEXTENSIBLE_SUBFORMAT_OFFSET: u64 = 24;
pub(crate) const WAVEFORMATEXTENSIBLE_MIN_CB_SIZE: u16 = 22;

impl Guid {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; 16]) -> Self {
        Self {
            data1: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            data2: u16::from_le_bytes([b[4], b[5]]),
            data3: u16::from_le_bytes([b[6], b[7]]),
            data4: [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct WaveFormatEx {
    pub(crate) format_tag: u16,
    pub(crate) channels: u16,
    pub(crate) samples_per_sec: u32,
    pub(crate) avg_bytes_per_sec: u32,
    pub(crate) block_align: u16,
    pub(crate) bits_per_sample: u16,
    pub(crate) cb_size: u16,
}

impl WaveFormatEx {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; WAVEFORMATEX_WIRE_SIZE]) -> Self {
        Self {
            format_tag: u16::from_le_bytes([b[0], b[1]]),
            channels: u16::from_le_bytes([b[2], b[3]]),
            samples_per_sec: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            avg_bytes_per_sec: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            block_align: u16::from_le_bytes([b[12], b[13]]),
            bits_per_sample: u16::from_le_bytes([b[14], b[15]]),
            cb_size: u16::from_le_bytes([b[16], b[17]]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XAudio2VoiceDetails {
    pub(crate) creation_flags: u32,
    pub(crate) active_flags: u32,
    pub(crate) input_channels: u32,
    pub(crate) input_sample_rate: u32,
}

impl XAudio2VoiceDetails {
    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAUDIO2_VOICE_DETAILS_WIRE_SIZE] {
        let mut out = [0u8; XAUDIO2_VOICE_DETAILS_WIRE_SIZE];
        out[0..4].copy_from_slice(&self.creation_flags.to_le_bytes());
        out[4..8].copy_from_slice(&self.active_flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.input_channels.to_le_bytes());
        out[12..16].copy_from_slice(&self.input_sample_rate.to_le_bytes());
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct XAudio2FilterParameters {
    pub(crate) filter_type: u32,
    pub(crate) frequency: f32,
    pub(crate) one_over_q: f32,
}

impl Default for XAudio2FilterParameters {
    fn default() -> Self {
        Self {
            filter_type: 0,
            frequency: 1.0,
            one_over_q: 1.0,
        }
    }
}

impl XAudio2FilterParameters {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE]) -> Self {
        Self {
            filter_type: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            frequency: f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            one_over_q: f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        }
    }

    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE] {
        let mut out = [0u8; XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE];
        out[0..4].copy_from_slice(&self.filter_type.to_le_bytes());
        out[4..8].copy_from_slice(&self.frequency.to_le_bytes());
        out[8..12].copy_from_slice(&self.one_over_q.to_le_bytes());
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XAudio2Buffer {
    pub(crate) flags: u32,
    pub(crate) audio_bytes: u32,
    pub(crate) audio_data: u64,
    pub(crate) play_begin: u32,
    pub(crate) play_length: u32,
    pub(crate) loop_begin: u32,
    pub(crate) loop_length: u32,
    pub(crate) loop_count: u32,
    pub(crate) context: u64,
}

impl XAudio2Buffer {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAUDIO2_BUFFER_WIRE_SIZE]) -> Self {
        Self {
            flags: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            audio_bytes: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            audio_data: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            play_begin: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            play_length: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            loop_begin: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            loop_length: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
            loop_count: u32::from_le_bytes([b[32], b[33], b[34], b[35]]),
            context: u64::from_le_bytes([b[36], b[37], b[38], b[39], b[40], b[41], b[42], b[43]]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XAudio2VoiceState {
    pub(crate) current_buffer_context: u64,
    pub(crate) buffers_queued: u32,
    pub(crate) samples_played: u64,
}

impl XAudio2VoiceState {
    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAUDIO2_VOICE_STATE_WIRE_SIZE] {
        let mut out = [0u8; XAUDIO2_VOICE_STATE_WIRE_SIZE];
        out[0..8].copy_from_slice(&self.current_buffer_context.to_le_bytes());
        out[8..12].copy_from_slice(&self.buffers_queued.to_le_bytes());
        out[12..20].copy_from_slice(&self.samples_played.to_le_bytes());
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XAudio2PerformanceData {
    pub(crate) audio_cycles_since_last_query: u64,
    pub(crate) total_cycles_since_last_query: u64,
    pub(crate) minimum_cycles_per_quantum: u32,
    pub(crate) maximum_cycles_per_quantum: u32,
    pub(crate) memory_usage_in_bytes: u32,
    pub(crate) current_latency_in_samples: u32,
    pub(crate) glitches_since_engine_started: u32,
    pub(crate) active_source_voice_count: u32,
    pub(crate) total_source_voice_count: u32,
    pub(crate) active_submix_voice_count: u32,
    pub(crate) active_resampler_count: u32,
    pub(crate) active_matrix_mix_count: u32,
    pub(crate) active_xma_source_voices: u32,
    pub(crate) active_xma_streams: u32,
}

impl XAudio2PerformanceData {
    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE] {
        let mut out = [0u8; XAUDIO2_PERFORMANCE_DATA_WIRE_SIZE];
        out[0..8].copy_from_slice(&self.audio_cycles_since_last_query.to_le_bytes());
        out[8..16].copy_from_slice(&self.total_cycles_since_last_query.to_le_bytes());
        out[16..20].copy_from_slice(&self.minimum_cycles_per_quantum.to_le_bytes());
        out[20..24].copy_from_slice(&self.maximum_cycles_per_quantum.to_le_bytes());
        out[24..28].copy_from_slice(&self.memory_usage_in_bytes.to_le_bytes());
        out[28..32].copy_from_slice(&self.current_latency_in_samples.to_le_bytes());
        out[32..36].copy_from_slice(&self.glitches_since_engine_started.to_le_bytes());
        out[36..40].copy_from_slice(&self.active_source_voice_count.to_le_bytes());
        out[40..44].copy_from_slice(&self.total_source_voice_count.to_le_bytes());
        out[44..48].copy_from_slice(&self.active_submix_voice_count.to_le_bytes());
        out[48..52].copy_from_slice(&self.active_resampler_count.to_le_bytes());
        out[52..56].copy_from_slice(&self.active_matrix_mix_count.to_le_bytes());
        out[56..60].copy_from_slice(&self.active_xma_source_voices.to_le_bytes());
        out[60..64].copy_from_slice(&self.active_xma_streams.to_le_bytes());
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XAudio2SendDescriptor {
    pub(crate) flags: u32,
    pub(crate) output_voice: u64,
}

impl XAudio2SendDescriptor {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAUDIO2_SEND_DESCRIPTOR_WIRE_SIZE]) -> Self {
        Self {
            flags: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            output_voice: u64::from_le_bytes([b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11]]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XAudio2VoiceSends {
    pub(crate) send_count: u32,
    pub(crate) sends_ptr: u64,
}

impl XAudio2VoiceSends {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAUDIO2_VOICE_SENDS_WIRE_SIZE]) -> Self {
        Self {
            send_count: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            sends_ptr: u64::from_le_bytes([b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11]]),
        }
    }
}
