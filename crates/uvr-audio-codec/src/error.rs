// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

#[derive(Debug)]
pub enum AudioCodecError {
    InvalidChannelCount { channels: u16 },
    InvalidSampleRate { sample_rate_hz: u32 },
    InvalidBlockAlign { block_align: u16 },
    InvalidBitsPerSample { bits_per_sample: u16 },
    InvalidCoefficientTable,
    InvalidStepIndex { step_index: u8 },
    InvalidPredictorIndex { predictor_index: u8 },
    InvalidFrameSlice,
    EmptyOpusPacket,
    OpusInitFailed { source: opus_pure::Error },
    OpusDecodeFailed { source: opus_pure::Error },
    OpusResetFailed { source: opus_pure::Error },
}

impl fmt::Display for AudioCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidChannelCount { channels } => {
                write!(f, "unsupported audio channel count: {channels}")
            }
            Self::InvalidSampleRate { sample_rate_hz } => {
                write!(f, "unsupported audio sample rate: {sample_rate_hz} Hz")
            }
            Self::InvalidBlockAlign { block_align } => {
                write!(f, "invalid audio block alignment: {block_align}")
            }
            Self::InvalidBitsPerSample { bits_per_sample } => {
                write!(f, "unsupported PCM bit depth: {bits_per_sample}")
            }
            Self::InvalidCoefficientTable => {
                f.write_str("MS-ADPCM coefficient table must not be empty")
            }
            Self::InvalidStepIndex { step_index } => {
                write!(f, "IMA-ADPCM header step index out of range: {step_index}")
            }
            Self::InvalidPredictorIndex { predictor_index } => {
                write!(
                    f,
                    "MS-ADPCM predictor index out of range: {predictor_index}"
                )
            }
            Self::InvalidFrameSlice => f.write_str("audio frame buffer is not channel-aligned"),
            Self::EmptyOpusPacket => f.write_str("opus packet is empty"),
            Self::OpusInitFailed { source } => {
                write!(f, "opus decoder initialization failed: {source}")
            }
            Self::OpusDecodeFailed { source } => {
                write!(f, "opus packet decode failed: {source}")
            }
            Self::OpusResetFailed { source } => {
                write!(f, "opus decoder reset failed: {source}")
            }
        }
    }
}

impl Error for AudioCodecError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::OpusInitFailed { source }
            | Self::OpusDecodeFailed { source }
            | Self::OpusResetFailed { source } => Some(source),
            Self::InvalidChannelCount { .. }
            | Self::InvalidSampleRate { .. }
            | Self::InvalidBlockAlign { .. }
            | Self::InvalidBitsPerSample { .. }
            | Self::InvalidCoefficientTable
            | Self::InvalidStepIndex { .. }
            | Self::InvalidPredictorIndex { .. }
            | Self::InvalidFrameSlice
            | Self::EmptyOpusPacket => None,
        }
    }
}
