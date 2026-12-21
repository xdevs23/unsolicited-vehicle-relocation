// SPDX-License-Identifier: MIT

use crate::error::AudioCodecError;

const MS_ADPCM_ADAPTATION_TABLE: [i32; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

const MS_ADPCM_COEFFICIENTS: [(i32, i32); 7] = [
    (256, 0),
    (512, -256),
    (0, 0),
    (192, 64),
    (240, 0),
    (460, -208),
    (392, -232),
];

const HEADER_BYTES_PER_CHANNEL: usize = 7;

#[derive(Clone, Copy)]
struct AdpcmChannelState {
    coeff1: i32,
    coeff2: i32,
    delta: i32,
    sample1: i32,
    sample2: i32,
}

impl AdpcmChannelState {
    fn step_nibble(&mut self, raw_nibble: u8) -> i16 {
        let nibble = i32::from(raw_nibble & 0x0F);
        let signed_nibble = if nibble >= 8 { nibble - 16 } else { nibble };
        let predictor = ((self.sample1 * self.coeff1) + (self.sample2 * self.coeff2)) / 256
            + (signed_nibble * self.delta);
        let clamped = predictor.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        self.sample2 = self.sample1;
        self.sample1 = clamped;
        let idx = usize::from(raw_nibble & 0x0F);
        self.delta = ((MS_ADPCM_ADAPTATION_TABLE[idx] * self.delta) / 256).max(16);
        i16::try_from(clamped).unwrap_or(0)
    }
}

pub fn decode_ms_adpcm_to_f32(
    input: &[u8],
    channels: u16,
    block_align: u16,
) -> Result<Vec<f32>, AudioCodecError> {
    decode_ms_adpcm_with_coefficients_to_f32(input, channels, block_align, &MS_ADPCM_COEFFICIENTS)
}

pub fn decode_ms_adpcm_with_coefficients_to_f32(
    input: &[u8],
    channels: u16,
    block_align: u16,
    coefficients: &[(i32, i32)],
) -> Result<Vec<f32>, AudioCodecError> {
    if channels == 0 {
        return Err(AudioCodecError::InvalidChannelCount { channels });
    }
    if coefficients.is_empty() {
        return Err(AudioCodecError::InvalidCoefficientTable);
    }
    let ch = usize::from(channels);
    let min_block = ch.saturating_mul(HEADER_BYTES_PER_CHANNEL);
    let block_size = usize::from(block_align);
    if block_size < min_block {
        return Err(AudioCodecError::InvalidBlockAlign { block_align });
    }

    let mut out = Vec::new();
    for block in input.chunks(block_size) {
        if block.len() < min_block {
            break;
        }
        decode_ms_adpcm_block(block, ch, coefficients, &mut out)?;
    }
    Ok(out)
}

fn decode_ms_adpcm_block(
    block: &[u8],
    channels: usize,
    coefficients: &[(i32, i32)],
    out: &mut Vec<f32>,
) -> Result<(), AudioCodecError> {
    let mut states = Vec::with_capacity(channels);
    let pred_off = 0usize;
    let delta_off = channels;
    let sample1_off = channels * 3;
    let sample2_off = channels * 5;
    let data_off = channels * HEADER_BYTES_PER_CHANNEL;

    for c in 0..channels {
        let raw_pred = block[pred_off + c];
        let Some(&(coeff1, coeff2)) = coefficients.get(usize::from(raw_pred)) else {
            return Err(AudioCodecError::InvalidPredictorIndex {
                predictor_index: raw_pred,
            });
        };
        let delta = i32::from(i16::from_le_bytes([
            block[delta_off + c * 2],
            block[delta_off + c * 2 + 1],
        ]))
        .max(16);
        let sample1 = i32::from(i16::from_le_bytes([
            block[sample1_off + c * 2],
            block[sample1_off + c * 2 + 1],
        ]));
        let sample2 = i32::from(i16::from_le_bytes([
            block[sample2_off + c * 2],
            block[sample2_off + c * 2 + 1],
        ]));
        states.push(AdpcmChannelState {
            coeff1,
            coeff2,
            delta,
            sample1,
            sample2,
        });
    }

    for state in &states {
        let sample = i16::try_from(state.sample2).unwrap_or(0);
        out.push(f32::from(sample) / 32_768.0);
    }
    for state in &states {
        let sample = i16::try_from(state.sample1).unwrap_or(0);
        out.push(f32::from(sample) / 32_768.0);
    }

    let mut ch_cursor = 0usize;
    for &byte in &block[data_off..] {
        let high = byte >> 4;
        let s0 = states[ch_cursor].step_nibble(high);
        out.push(f32::from(s0) / 32_768.0);
        ch_cursor = (ch_cursor + 1) % channels;

        let low = byte & 0x0F;
        let s1 = states[ch_cursor].step_nibble(low);
        out.push(f32::from(s1) / 32_768.0);
        ch_cursor = (ch_cursor + 1) % channels;
    }

    let rem = out.len() % channels;
    if rem != 0 {
        out.truncate(out.len() - rem);
    }
    Ok(())
}
