// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_audio_codec::PcmSampleFormat;
use uvr_guest_mem::Guid;
use uvr_runtime_core::{AudioFormat, OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::wasapi_guids::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub(crate) enum PropVariantType {
    Empty = 0,
    Ui4 = 19,
    Lpwstr = 31,
    Blob = 65,
}

impl PropVariantType {
    #[must_use]
    pub(crate) const fn from_raw(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Empty),
            19 => Some(Self::Ui4),
            31 => Some(Self::Lpwstr),
            65 => Some(Self::Blob),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn as_u16(self) -> u16 {
        self as u16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum DataFlow {
    Render = 0,
    Capture = 1,
    All = 2,
}

impl DataFlow {
    #[must_use]
    pub(crate) const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Render),
            1 => Some(Self::Capture),
            2 => Some(Self::All),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum AudioClientShareMode {
    Shared = 0,
    Exclusive = 1,
}

impl AudioClientShareMode {
    #[must_use]
    pub(crate) const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Shared),
            1 => Some(Self::Exclusive),
            _ => None,
        }
    }
}

pub(crate) const WAVE_FORMAT_PCM: u16 = 0x0001;
pub(crate) const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
pub(crate) const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
pub(crate) const WAVEFORMATEX_WIRE_SIZE: usize = 18;
pub(crate) const WAVEFORMATEXTENSIBLE_WIRE_SIZE: usize = 40;
pub(crate) const WAVEFORMATEXTENSIBLE_CB_SIZE: u16 = 22;
pub(crate) const WAVEFORMATEXTENSIBLE_SUBFORMAT_OFFSET: u64 = 24;
pub(crate) const SPEAKER_STEREO_MASK: u32 = 0x0000_0003;

pub(crate) const PROPERTY_KEY_WIRE_SIZE: usize = 20;
pub(crate) const PROPVARIANT_WIRE_SIZE: usize = 24;

pub(crate) const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: Guid::new(
        0xA45C_254E,
        0xDF1C,
        0x4EFD,
        [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
    ),
    pid: 14,
};

pub(crate) const PKEY_AUDIO_ENDPOINT_FORM_FACTOR: PropertyKey = PropertyKey {
    fmtid: Guid::new(
        0x1DA5_D803,
        0xD492,
        0x4EDD,
        [0x8C, 0x23, 0xE0, 0xC0, 0xFF, 0xEE, 0x7F, 0x0E],
    ),
    pid: 0,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PropertyKey {
    pub(crate) fmtid: Guid,
    pub(crate) pid: u32,
}

impl PropertyKey {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; PROPERTY_KEY_WIRE_SIZE]) -> Self {
        let guid_bytes = [
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        ];
        Self {
            fmtid: Guid::from_le_bytes(&guid_bytes),
            pid: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
        }
    }

    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; PROPERTY_KEY_WIRE_SIZE] {
        let mut out = [0u8; PROPERTY_KEY_WIRE_SIZE];
        out[0..4].copy_from_slice(&self.fmtid.data1.to_le_bytes());
        out[4..6].copy_from_slice(&self.fmtid.data2.to_le_bytes());
        out[6..8].copy_from_slice(&self.fmtid.data3.to_le_bytes());
        out[8..16].copy_from_slice(&self.fmtid.data4);
        out[16..20].copy_from_slice(&self.pid.to_le_bytes());
        out
    }
}

pub(crate) struct PropVariantWire;

impl PropVariantWire {
    #[must_use]
    pub(crate) const fn encode_empty() -> [u8; PROPVARIANT_WIRE_SIZE] {
        let mut out = [0u8; PROPVARIANT_WIRE_SIZE];
        let vt = PropVariantType::Empty.as_u16().to_le_bytes();
        out[0] = vt[0];
        out[1] = vt[1];
        out
    }

    #[must_use]
    pub(crate) fn encode_u32(val: u32) -> [u8; PROPVARIANT_WIRE_SIZE] {
        let mut out = [0u8; PROPVARIANT_WIRE_SIZE];
        out[0..2].copy_from_slice(&PropVariantType::Ui4.as_u16().to_le_bytes());
        out[8..12].copy_from_slice(&val.to_le_bytes());
        out
    }

    #[must_use]
    pub(crate) fn encode_lpwstr(ptr: u64) -> [u8; PROPVARIANT_WIRE_SIZE] {
        let mut out = [0u8; PROPVARIANT_WIRE_SIZE];
        out[0..2].copy_from_slice(&PropVariantType::Lpwstr.as_u16().to_le_bytes());
        out[8..16].copy_from_slice(&ptr.to_le_bytes());
        out
    }

    #[must_use]
    pub(crate) const fn parse_blob(b: [u8; PROPVARIANT_WIRE_SIZE]) -> Option<(u32, u64)> {
        let vt = u16::from_le_bytes([b[0], b[1]]);
        if !matches!(PropVariantType::from_raw(vt), Some(PropVariantType::Blob)) {
            return None;
        }
        let cb_size = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let data_ptr = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
        Some((cb_size, data_ptr))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaveSampleEncoding {
    F32,
    I16,
}

impl WaveSampleEncoding {
    #[must_use]
    pub(crate) const fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::I16 => 2,
        }
    }

    #[must_use]
    pub(crate) const fn pcm_format(self) -> PcmSampleFormat {
        match self {
            Self::F32 => PcmSampleFormat::F32,
            Self::I16 => PcmSampleFormat::I16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct WaveFormatWire {
    pub(crate) format_tag: u16,
    pub(crate) channels: u16,
    pub(crate) samples_per_sec: u32,
    pub(crate) avg_bytes_per_sec: u32,
    pub(crate) block_align: u16,
    pub(crate) bits_per_sample: u16,
    pub(crate) cb_size: u16,
}

impl WaveFormatWire {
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

#[must_use]
pub(crate) fn mix_stereo_48k_f32_extensible_bytes() -> [u8; WAVEFORMATEXTENSIBLE_WIRE_SIZE] {
    let block_align = OUTPUT_CHANNELS * 4;
    let base = WaveFormatWire {
        format_tag: WAVE_FORMAT_EXTENSIBLE,
        channels: OUTPUT_CHANNELS,
        samples_per_sec: OUTPUT_SAMPLE_RATE_HZ,
        avg_bytes_per_sec: OUTPUT_SAMPLE_RATE_HZ * u32::from(block_align),
        block_align,
        bits_per_sample: 32,
        cb_size: WAVEFORMATEXTENSIBLE_CB_SIZE,
    }
    .to_le_bytes();
    let mut out = [0u8; WAVEFORMATEXTENSIBLE_WIRE_SIZE];
    out[0..18].copy_from_slice(&base);
    out[18..20].copy_from_slice(&32u16.to_le_bytes());
    out[20..24].copy_from_slice(&SPEAKER_STEREO_MASK.to_le_bytes());
    out[24..28].copy_from_slice(&KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data1.to_le_bytes());
    out[28..30].copy_from_slice(&KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data2.to_le_bytes());
    out[30..32].copy_from_slice(&KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data3.to_le_bytes());
    out[32..40].copy_from_slice(&KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data4);
    out
}

#[must_use]
pub(crate) fn parse_wasapi_client_format(
    wfx: WaveFormatWire,
    subformat: Option<Guid>,
    allow_resample: bool,
) -> Option<(AudioFormat, WaveSampleEncoding, u16)> {
    if wfx.channels == 0 || wfx.channels > 8 || wfx.samples_per_sec == 0 {
        return None;
    }
    if !allow_resample && wfx.samples_per_sec != OUTPUT_SAMPLE_RATE_HZ {
        return None;
    }
    let encoding = match wfx.format_tag {
        WAVE_FORMAT_IEEE_FLOAT if wfx.bits_per_sample == 32 => WaveSampleEncoding::F32,
        WAVE_FORMAT_PCM if wfx.bits_per_sample == 16 => WaveSampleEncoding::I16,
        WAVE_FORMAT_EXTENSIBLE => match subformat {
            Some(guid) if guid == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && wfx.bits_per_sample == 32 => {
                WaveSampleEncoding::F32
            }
            Some(guid) if guid == KSDATAFORMAT_SUBTYPE_PCM && wfx.bits_per_sample == 16 => {
                WaveSampleEncoding::I16
            }
            _ => return None,
        },
        _ => return None,
    };
    let Ok(sample_bytes) = u16::try_from(encoding.bytes_per_sample()) else {
        return None;
    };
    let expected_align = wfx.channels.checked_mul(sample_bytes)?;
    if wfx.block_align != expected_align {
        return None;
    }
    Some((
        AudioFormat {
            sample_rate_hz: wfx.samples_per_sec,
            channels: wfx.channels,
            bits_per_sample: wfx.bits_per_sample,
        },
        encoding,
        wfx.block_align,
    ))
}

#[must_use]
pub(crate) fn encode_utf16_nul(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity((text.len() + 1) * 2);
    for unit in text.encode_utf16() {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}
