// SPDX-License-Identifier: MIT

use opus_pure::{MAX_PACKET_SAMPLES, OpusDecoder};

use crate::error::AudioCodecError;

pub const OPUS_MAX_FRAME_SAMPLES: usize = MAX_PACKET_SAMPLES;

pub struct OpusStreamDecoder {
    decoder: OpusDecoder,
    channels: u16,
    sample_rate_hz: u32,
}

impl OpusStreamDecoder {
    pub fn new(sample_rate_hz: u32, channels: u16) -> Result<Self, AudioCodecError> {
        if channels == 0 || channels > 2 {
            return Err(AudioCodecError::InvalidChannelCount { channels });
        }
        let rate_i32 = i32::try_from(sample_rate_hz)
            .map_err(|_| AudioCodecError::InvalidSampleRate { sample_rate_hz })?;
        let decoder = OpusDecoder::new(rate_i32, usize::from(channels))
            .map_err(|source| AudioCodecError::OpusInitFailed { source })?;
        Ok(Self {
            decoder,
            channels,
            sample_rate_hz,
        })
    }

    #[must_use]
    pub const fn channels(&self) -> u16 {
        self.channels
    }

    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    pub fn reset(&mut self) -> Result<(), AudioCodecError> {
        self.decoder
            .reset_state()
            .map_err(|source| AudioCodecError::OpusResetFailed { source })
    }

    pub fn decode_f32_into(
        &mut self,
        packet: &[u8],
        out: &mut Vec<f32>,
    ) -> Result<usize, AudioCodecError> {
        if packet.is_empty() {
            return Err(AudioCodecError::EmptyOpusPacket);
        }
        let ch = usize::from(self.channels);
        let max_samples = OPUS_MAX_FRAME_SAMPLES.saturating_mul(ch);
        out.resize(max_samples, 0.0);
        let frames = self
            .decoder
            .decode(packet, OPUS_MAX_FRAME_SAMPLES, out)
            .map_err(|source| AudioCodecError::OpusDecodeFailed { source })?;
        let produced_samples = frames.saturating_mul(ch).min(out.len());
        out.truncate(produced_samples);
        for sample in out.iter_mut() {
            if !sample.is_finite() {
                *sample = 0.0;
            }
        }
        Ok(frames)
    }

    pub fn decode_f32(&mut self, packet: &[u8]) -> Result<(Vec<f32>, usize), AudioCodecError> {
        let mut out = Vec::new();
        let frames = self.decode_f32_into(packet, &mut out)?;
        Ok((out, frames))
    }
}
