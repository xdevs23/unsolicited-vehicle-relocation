// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use crate::error::AudioCodecError;

const CENTER_DOWNMIX_GAIN: f32 = std::f32::consts::FRAC_1_SQRT_2;
const SURROUND_DOWNMIX_GAIN: f32 = std::f32::consts::FRAC_1_SQRT_2;
const QUAD_FRONT_GAIN: f32 = std::f32::consts::FRAC_1_SQRT_2;
const QUAD_REAR_GAIN: f32 = 0.5;
const SURROUND_71_REAR_GAIN: f32 = 0.5;
const FIVE_ONE_NORMALIZE: f32 = 1.0 / (1.0 + CENTER_DOWNMIX_GAIN + SURROUND_DOWNMIX_GAIN);
const SEVEN_ONE_NORMALIZE: f32 = 1.0 / (1.0 + CENTER_DOWNMIX_GAIN + 1.0);

pub const MIN_PITCH_RATIO: f32 = 0.125;
pub const MAX_PITCH_RATIO: f32 = 8.0;

const Q32_ONE: u64 = 1u64 << 32;
const Q32_MIN_PITCH: u64 = Q32_ONE / 8;
const Q32_MAX_PITCH: u64 = Q32_ONE * 8;
const Q32_FRAC_MASK: u64 = 0xFFFF_FFFF;

fn sample_with_gain(frame: &[f32], channel_gains: &[f32], idx: usize) -> f32 {
    let ch_gain = channel_gains.get(idx).copied().unwrap_or(1.0);
    let safe_ch_gain = if ch_gain.is_finite() { ch_gain } else { 0.0 };
    let raw = frame[idx];
    if raw.is_finite() {
        raw * safe_ch_gain
    } else {
        0.0
    }
}

#[must_use]
pub fn downmix_frame_to_stereo(frame: &[f32], channel_gains: &[f32]) -> (f32, f32) {
    let at = |idx: usize| sample_with_gain(frame, channel_gains, idx);
    match frame.len() {
        0 => (0.0, 0.0),
        1 => {
            let s = at(0);
            (s, s)
        }
        2 => (at(0), at(1)),
        4 => (
            at(0) * QUAD_FRONT_GAIN + at(2) * QUAD_REAR_GAIN,
            at(1) * QUAD_FRONT_GAIN + at(3) * QUAD_REAR_GAIN,
        ),
        6 => {
            let fc = at(2) * CENTER_DOWNMIX_GAIN;
            let l = (at(0) + fc + at(4) * SURROUND_DOWNMIX_GAIN) * FIVE_ONE_NORMALIZE;
            let r = (at(1) + fc + at(5) * SURROUND_DOWNMIX_GAIN) * FIVE_ONE_NORMALIZE;
            (l, r)
        }
        8 => {
            let fc = at(2) * CENTER_DOWNMIX_GAIN;
            let l = (at(0) + fc + (at(4) + at(6)) * SURROUND_71_REAR_GAIN) * SEVEN_ONE_NORMALIZE;
            let r = (at(1) + fc + (at(5) + at(7)) * SURROUND_71_REAR_GAIN) * SEVEN_ONE_NORMALIZE;
            (l, r)
        }
        ch => {
            let mut left_sum = 0.0f32;
            let mut right_sum = 0.0f32;
            let mut left_count = 0u16;
            let mut right_count = 0u16;
            for idx in 0..ch {
                if idx % 2 == 0 {
                    left_sum += at(idx);
                    left_count = left_count.saturating_add(1);
                } else {
                    right_sum += at(idx);
                    right_count = right_count.saturating_add(1);
                }
            }
            let l = if left_count > 0 {
                left_sum / f32::from(left_count)
            } else {
                0.0
            };
            let r = if right_count > 0 {
                right_sum / f32::from(right_count)
            } else {
                l
            };
            (l, r)
        }
    }
}

pub fn remix_to_stereo_f32(
    input: &[f32],
    src_channels: u16,
    channel_gains: &[f32],
    master_gain: f32,
) -> Result<Vec<f32>, AudioCodecError> {
    if src_channels == 0 {
        return Err(AudioCodecError::InvalidChannelCount {
            channels: src_channels,
        });
    }
    let ch = usize::from(src_channels);
    if !input.len().is_multiple_of(ch) {
        return Err(AudioCodecError::InvalidFrameSlice);
    }
    let frame_count = input.len() / ch;
    let mut out = Vec::with_capacity(frame_count.saturating_mul(2));
    let gain = if master_gain.is_finite() {
        master_gain
    } else {
        0.0
    };

    for frame in input.chunks_exact(ch) {
        let (left, right) = downmix_frame_to_stereo(frame, channel_gains);
        out.push(left * gain);
        out.push(right * gain);
    }

    Ok(out)
}

pub fn resample_interleaved_f32(
    input: &[f32],
    channels: u16,
    src_rate_hz: u32,
    dst_rate_hz: u32,
) -> Result<Vec<f32>, AudioCodecError> {
    if channels == 0 {
        return Err(AudioCodecError::InvalidChannelCount { channels });
    }
    if src_rate_hz == 0 {
        return Err(AudioCodecError::InvalidSampleRate {
            sample_rate_hz: src_rate_hz,
        });
    }
    if dst_rate_hz == 0 {
        return Err(AudioCodecError::InvalidSampleRate {
            sample_rate_hz: dst_rate_hz,
        });
    }
    let ch = usize::from(channels);
    if !input.len().is_multiple_of(ch) {
        return Err(AudioCodecError::InvalidFrameSlice);
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if src_rate_hz == dst_rate_hz {
        return Ok(input.to_vec());
    }

    let in_frames = input.len() / ch;
    let in_frames_u128 = u128::try_from(in_frames).unwrap_or(0);
    let out_frames_u128 = (in_frames_u128 * u128::from(dst_rate_hz)) / u128::from(src_rate_hz);
    let out_frames = usize::try_from(out_frames_u128).unwrap_or(in_frames).max(1);
    let step_q32 = (u128::from(src_rate_hz) << 32) / u128::from(dst_rate_hz);
    let mut out = Vec::with_capacity(out_frames.saturating_mul(ch));

    for out_idx in 0..out_frames {
        let pos_q32 = u128::try_from(out_idx)
            .unwrap_or(0)
            .saturating_mul(step_q32);
        let idx0 = usize::try_from(pos_q32 >> 32)
            .unwrap_or(in_frames - 1)
            .min(in_frames - 1);
        let idx1 = (idx0 + 1).min(in_frames - 1);
        let frac_u16 = u16::try_from((pos_q32 >> 16) & 0xFFFF).unwrap_or(0);
        let frac = f32::from(frac_u16) / 65_536.0;
        let base0 = idx0 * ch;
        let base1 = idx1 * ch;
        for c in 0..ch {
            let s0 = input[base0 + c];
            let s1 = input[base1 + c];
            out.push(s0 + (s1 - s0) * frac);
        }
    }

    Ok(out)
}

pub fn convert_to_stereo_48k_f32(
    input: &[f32],
    src_channels: u16,
    src_rate_hz: u32,
    dst_rate_hz: u32,
    channel_gains: &[f32],
    master_gain: f32,
) -> Result<Vec<f32>, AudioCodecError> {
    let stereo = remix_to_stereo_f32(input, src_channels, channel_gains, master_gain)?;
    resample_interleaved_f32(&stereo, 2, src_rate_hz, dst_rate_hz)
}

#[derive(Clone, Copy)]
enum PitchRamp {
    Snap,
    Linear(i64),
}

impl PitchRamp {
    fn from_f32(ramp: f32) -> Self {
        if !ramp.is_finite() || ramp == 0.0 {
            return Self::Snap;
        }
        let mag_u64 = positive_f32_to_q32(ramp.abs()).max(1);
        let mag = i64::try_from(mag_u64).unwrap_or(i64::MAX);
        Self::Linear(if ramp.is_sign_negative() { -mag } else { mag })
    }
}

#[derive(Debug, Clone)]
pub struct PitchResampler {
    channels: usize,
    pitch_q32: u64,
    phase_q32: u64,
    pending: VecDeque<f32>,
}

impl PitchResampler {
    pub fn new(channels: u16, start_pitch: f32) -> Result<Self, AudioCodecError> {
        if channels == 0 {
            return Err(AudioCodecError::InvalidChannelCount { channels });
        }
        Ok(Self {
            channels: usize::from(channels),
            pitch_q32: sanitize_pitch_q32(start_pitch),
            phase_q32: 0,
            pending: VecDeque::new(),
        })
    }

    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    #[must_use]
    pub fn pending_frames(&self) -> usize {
        self.pending.len() / self.channels
    }

    #[must_use]
    pub fn current_pitch(&self) -> f32 {
        q32_to_f32(self.pitch_q32)
    }

    pub fn reset(&mut self) {
        self.phase_q32 = 0;
        self.pending.clear();
    }

    pub fn push_interleaved(&mut self, samples: &[f32]) {
        let usable = samples.len() - (samples.len() % self.channels);
        self.pending.extend(
            samples[..usable]
                .iter()
                .map(|&s| if s.is_finite() { s } else { 0.0 }),
        );
    }

    #[must_use]
    pub fn can_produce(&self, frames: usize, pitch_ramp: f32, target_pitch: f32) -> bool {
        if frames == 0 {
            return false;
        }
        let target_q32 = sanitize_pitch_q32(target_pitch);
        let ramp = PitchRamp::from_f32(pitch_ramp);
        self.can_produce_q32(frames, ramp, target_q32)
    }

    fn can_produce_q32(&self, frames: usize, ramp: PitchRamp, target_q32: u64) -> bool {
        let available_frames = self.pending_frames();
        if available_frames == 0 {
            return false;
        }
        let mut phase = self.phase_q32;
        let mut pitch = match ramp {
            PitchRamp::Snap => target_q32,
            PitchRamp::Linear(_) => self.pitch_q32,
        };
        let mut consumed_total = 0usize;
        for _ in 0..frames {
            let idx0 = usize::try_from(phase >> 32).unwrap_or(usize::MAX);
            let abs0 = consumed_total.saturating_add(idx0);
            let needs_next = (phase & Q32_FRAC_MASK) != 0;
            let needed_idx = if needs_next {
                abs0.saturating_add(1)
            } else {
                abs0
            };
            if needed_idx >= available_frames {
                return false;
            }
            phase = phase.saturating_add(pitch);
            pitch = step_pitch_q32(pitch, ramp, target_q32);
            let step_consumed = usize::try_from(phase >> 32).unwrap_or(usize::MAX);
            consumed_total = consumed_total.saturating_add(step_consumed);
            phase &= Q32_FRAC_MASK;
        }
        true
    }

    pub fn produce(
        &mut self,
        max_frames: usize,
        pitch_ramp: f32,
        target_pitch: f32,
        flush: bool,
        out: &mut Vec<f32>,
    ) -> usize {
        out.clear();
        if max_frames == 0 {
            return 0;
        }
        let target_q32 = sanitize_pitch_q32(target_pitch);
        let ramp = PitchRamp::from_f32(pitch_ramp);
        if !flush && !self.can_produce_q32(max_frames, ramp, target_q32) {
            return 0;
        }
        if matches!(ramp, PitchRamp::Snap) {
            self.pitch_q32 = target_q32;
        }
        let mut produced = 0usize;
        while produced < max_frames {
            let available_frames = self.pending_frames();
            let idx0 = usize::try_from(self.phase_q32 >> 32).unwrap_or(usize::MAX);
            if idx0 >= available_frames {
                break;
            }
            let frac_raw = self.phase_q32 & Q32_FRAC_MASK;
            let idx1 = idx0.saturating_add(1);
            if frac_raw == 0 || idx1 >= available_frames {
                if frac_raw != 0 && !flush {
                    break;
                }
                let base0 = idx0 * self.channels;
                for c in 0..self.channels {
                    out.push(self.pending[base0 + c]);
                }
            } else {
                let frac_u16 = u16::try_from((frac_raw >> 16) & 0xFFFF).unwrap_or(0);
                let frac = f32::from(frac_u16) / 65_536.0;
                let base0 = idx0 * self.channels;
                let base1 = idx1 * self.channels;
                for c in 0..self.channels {
                    let s0 = self.pending[base0 + c];
                    let s1 = self.pending[base1 + c];
                    out.push(s0 + (s1 - s0) * frac);
                }
            }
            produced += 1;
            self.phase_q32 = self.phase_q32.saturating_add(self.pitch_q32);
            self.pitch_q32 = step_pitch_q32(self.pitch_q32, ramp, target_q32);
            let consumed = usize::try_from(self.phase_q32 >> 32).unwrap_or(0);
            if consumed > 0 {
                let drop_samples = consumed
                    .saturating_mul(self.channels)
                    .min(self.pending.len());
                drop(self.pending.drain(..drop_samples));
                self.phase_q32 &= Q32_FRAC_MASK;
            }
        }
        if flush && produced < max_frames {
            self.pending.clear();
            self.phase_q32 = 0;
        }
        produced
    }
}

#[must_use]
pub fn ratio_to_q32_clamped(ratio: f32, min_q32: u64, max_q32: u64) -> u64 {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Q32_ONE;
    }
    positive_f32_to_q32(ratio).clamp(min_q32, max_q32)
}

#[must_use]
pub fn sanitize_pitch_q32(pitch: f32) -> u64 {
    ratio_to_q32_clamped(pitch, Q32_MIN_PITCH, Q32_MAX_PITCH)
}

fn positive_f32_to_q32(value: f32) -> u64 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let biased_exp = (bits >> 23) & 0xFF;
    if biased_exp == 0 {
        return 0;
    }
    let exp = i32::try_from(biased_exp).unwrap_or(0) - 127;
    let significand = u128::from((bits & 0x007F_FFFF) | 0x0080_0000);
    let shift = exp + 9;
    let raw = if shift >= 0 {
        let lshift = u32::try_from(shift).unwrap_or(u32::MAX);
        if lshift >= 64 {
            return u64::MAX;
        }
        significand << lshift
    } else {
        let rshift = u32::try_from(-shift).unwrap_or(u32::MAX);
        if rshift >= 128 {
            return 0;
        }
        significand >> rshift
    };
    u64::try_from(raw).unwrap_or(u64::MAX)
}

fn q32_to_f32(value: u64) -> f32 {
    let hi = u16::try_from(value >> 32).unwrap_or(u16::MAX);
    let lo = u16::try_from((value >> 16) & 0xFFFF).unwrap_or(0);
    f32::from(hi) + f32::from(lo) / 65_536.0
}

fn step_pitch_q32(current: u64, ramp: PitchRamp, target: u64) -> u64 {
    let PitchRamp::Linear(delta) = ramp else {
        return target;
    };
    let cur = i128::from(current);
    let tgt = i128::from(target);
    let next = cur.saturating_add(i128::from(delta));
    let clamped = if (delta > 0 && next >= tgt) || (delta < 0 && next <= tgt) {
        tgt
    } else {
        next.clamp(i128::from(Q32_MIN_PITCH), i128::from(Q32_MAX_PITCH))
    };
    u64::try_from(clamped).unwrap_or(Q32_ONE)
}
