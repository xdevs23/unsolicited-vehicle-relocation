// SPDX-License-Identifier: MIT

pub(crate) const PW_VERSION_STREAM_EVENTS: u32 = 2;
pub(crate) const PW_ID_ANY: u32 = 0xFFFF_FFFF;
pub(crate) const SPA_DIRECTION_OUTPUT: u32 = 1;

pub(crate) const PW_STREAM_FLAG_AUTOCONNECT: u32 = 0x0001;
pub(crate) const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 0x0004;
pub(crate) const PW_STREAM_FLAG_RT_PROCESS: u32 = 0x0010;

pub(crate) const SPA_TYPE_ID: u32 = 3;
pub(crate) const SPA_TYPE_INT: u32 = 4;
pub(crate) const SPA_TYPE_OBJECT: u32 = 15;

pub(crate) const SPA_TYPE_OBJECT_FORMAT: u32 = 0x0004_0003;
pub(crate) const SPA_PARAM_ENUM_FORMAT: u32 = 0x0000_0003;

pub(crate) const SPA_FORMAT_MEDIA_TYPE: u32 = 0x0000_0001;
pub(crate) const SPA_MEDIA_TYPE_AUDIO: u32 = 0x0000_0001;
pub(crate) const SPA_FORMAT_MEDIA_SUBTYPE: u32 = 0x0000_0002;
pub(crate) const SPA_MEDIA_SUBTYPE_RAW: u32 = 0x0000_0001;
pub(crate) const SPA_FORMAT_AUDIO_FORMAT: u32 = 0x0001_0001;
pub(crate) const SPA_AUDIO_FORMAT_F32_LE: u32 = 0x0000_011B;
pub(crate) const SPA_FORMAT_AUDIO_RATE: u32 = 0x0001_0003;
pub(crate) const SPA_FORMAT_AUDIO_CHANNELS: u32 = 0x0001_0004;

pub(crate) const AUDIO_FORMAT_POD_WORDS: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub(crate) struct AudioFormatPod {
    words: [u32; AUDIO_FORMAT_POD_WORDS],
}

impl AudioFormatPod {
    #[must_use]
    pub(crate) const fn new_f32_le(sample_rate_hz: u32, channels: u32) -> Self {
        let body_bytes = 128u32;
        Self {
            words: [
                body_bytes,
                SPA_TYPE_OBJECT,
                SPA_TYPE_OBJECT_FORMAT,
                SPA_PARAM_ENUM_FORMAT,
                SPA_FORMAT_MEDIA_TYPE,
                0,
                4,
                SPA_TYPE_ID,
                SPA_MEDIA_TYPE_AUDIO,
                0,
                SPA_FORMAT_MEDIA_SUBTYPE,
                0,
                4,
                SPA_TYPE_ID,
                SPA_MEDIA_SUBTYPE_RAW,
                0,
                SPA_FORMAT_AUDIO_FORMAT,
                0,
                4,
                SPA_TYPE_ID,
                SPA_AUDIO_FORMAT_F32_LE,
                0,
                SPA_FORMAT_AUDIO_RATE,
                0,
                4,
                SPA_TYPE_INT,
                sample_rate_hz,
                0,
                SPA_FORMAT_AUDIO_CHANNELS,
                0,
                4,
                SPA_TYPE_INT,
                channels,
                0,
            ],
        }
    }

    #[must_use]
    pub(crate) const fn as_words(&self) -> &[u32; AUDIO_FORMAT_POD_WORDS] {
        &self.words
    }
}
