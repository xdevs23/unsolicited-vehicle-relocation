// SPDX-License-Identifier: MIT

use crate::error::AudioCodecError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcmSampleFormat {
    U8,
    I16,
    I24,
    I32,
    F32,
}

impl PcmSampleFormat {
    pub fn from_pcm_bits(bits_per_sample: u16) -> Result<Self, AudioCodecError> {
        match bits_per_sample {
            8 => Ok(Self::U8),
            16 => Ok(Self::I16),
            24 => Ok(Self::I24),
            32 => Ok(Self::I32),
            _ => Err(AudioCodecError::InvalidBitsPerSample { bits_per_sample }),
        }
    }

    pub fn from_float_bits(bits_per_sample: u16) -> Result<Self, AudioCodecError> {
        match bits_per_sample {
            32 => Ok(Self::F32),
            _ => Err(AudioCodecError::InvalidBitsPerSample { bits_per_sample }),
        }
    }

    #[must_use]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::I16 => 2,
            Self::I24 => 3,
            Self::I32 | Self::F32 => 4,
        }
    }
}

pub fn decode_pcm_to_f32(
    input: &[u8],
    format: PcmSampleFormat,
    channels: u16,
) -> Result<Vec<f32>, AudioCodecError> {
    if channels == 0 {
        return Err(AudioCodecError::InvalidChannelCount { channels });
    }
    let ch = usize::from(channels);
    let sample_bytes = format.bytes_per_sample();
    let frame_bytes = ch.saturating_mul(sample_bytes);
    let frame_count = input.len() / frame_bytes;
    let total_samples = frame_count.saturating_mul(ch);
    let usable = &input[..frame_count.saturating_mul(frame_bytes)];
    let mut out = Vec::with_capacity(total_samples);

    match format {
        PcmSampleFormat::U8 => {
            for &byte in usable {
                let centered = f32::from(byte) - 128.0;
                out.push(centered / 128.0);
            }
        }
        PcmSampleFormat::I16 => {
            for &chunk in usable.as_chunks::<2>().0 {
                let sample = i16::from_le_bytes(chunk);
                out.push(f32::from(sample) / 32_768.0);
            }
        }
        PcmSampleFormat::I24 => {
            for &chunk in usable.as_chunks::<3>().0 {
                let hi = i16::from_le_bytes([chunk[1], chunk[2]]);
                let lo = chunk[0];
                let sample = f32::from(hi) / 32_768.0 + f32::from(lo) / 8_388_608.0;
                out.push(sample.clamp(-1.0, 1.0));
            }
        }
        PcmSampleFormat::I32 => {
            for &chunk in usable.as_chunks::<4>().0 {
                let hi = i16::from_le_bytes([chunk[2], chunk[3]]);
                let lo = u16::from_le_bytes([chunk[0], chunk[1]]);
                let sample = f32::from(hi) / 32_768.0 + f32::from(lo) / 2_147_483_648.0;
                out.push(sample.clamp(-1.0, 1.0));
            }
        }
        PcmSampleFormat::F32 => {
            for &chunk in usable.as_chunks::<4>().0 {
                let sample = f32::from_le_bytes(chunk);
                out.push(if sample.is_finite() { sample } else { 0.0 });
            }
        }
    }

    Ok(out)
}

#[must_use]
pub fn f32_to_i16_sample(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(-1.0, 1.0);
    let scaled = (clamped * 32_767.0).round();
    let bits = scaled.to_bits();
    let sign = (bits >> 31) != 0;
    let biased_exp = (bits >> 23) & 0xFF;
    if biased_exp < 127 {
        return 0;
    }
    let exp = biased_exp - 127;
    if exp >= 15 {
        return if sign { i16::MIN + 1 } else { i16::MAX };
    }
    let significand = (bits & 0x007F_FFFF) | 0x0080_0000;
    let shift = 23 - exp;
    let mag_u32 = significand >> shift;
    let mag = i16::try_from(mag_u32).unwrap_or(i16::MAX);
    if sign { -mag } else { mag }
}
