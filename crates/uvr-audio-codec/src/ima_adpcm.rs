// SPDX-License-Identifier: MIT

use crate::error::AudioCodecError;

pub const IMA_CONSOLE_BLOCK_BYTES_PER_CHANNEL: usize = 36;
pub const IMA_CONSOLE_SAMPLES_PER_BLOCK: usize = 64;

const IMA_HEADER_BYTES_PER_CHANNEL: usize = 4;
const IMA_WORD_BYTES: usize = 4;
const IMA_MAX_STEP_INDEX: usize = IMA_STEP_TABLE.len() - 1;

const IMA_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10_442, 11_487, 12_635, 13_899, 15_289, 16_818, 18_500, 20_350, 22_385, 24_623, 27_086, 29_794,
    32_767,
];

const IMA_INDEX_TABLE: [isize; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

#[derive(Clone, Copy)]
struct ImaAdpcmState {
    predictor: i32,
    step_index: usize,
}

impl ImaAdpcmState {
    fn from_header(header: [u8; 4]) -> Result<Self, AudioCodecError> {
        let step_index = usize::from(header[2]);
        if step_index > IMA_MAX_STEP_INDEX {
            return Err(AudioCodecError::InvalidStepIndex {
                step_index: header[2],
            });
        }
        let predictor = i32::from(i16::from_le_bytes([header[0], header[1]]));
        Ok(Self {
            predictor,
            step_index,
        })
    }

    fn current_sample(self) -> f32 {
        let sample = i16::try_from(self.predictor).unwrap_or(0);
        f32::from(sample) / 32_768.0
    }

    fn step_nibble(&mut self, raw_nibble: u8) -> f32 {
        let nibble = raw_nibble & 0x0F;
        let step = IMA_STEP_TABLE[self.step_index];
        let mut diff = step >> 3;
        if (nibble & 0x04) != 0 {
            diff += step;
        }
        if (nibble & 0x02) != 0 {
            diff += step >> 1;
        }
        if (nibble & 0x01) != 0 {
            diff += step >> 2;
        }
        let next_predictor = if (nibble & 0x08) != 0 {
            self.predictor - diff
        } else {
            self.predictor + diff
        };
        self.predictor = next_predictor.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        let delta = IMA_INDEX_TABLE[usize::from(nibble)];
        self.step_index = self
            .step_index
            .saturating_add_signed(delta)
            .min(IMA_MAX_STEP_INDEX);
        self.current_sample()
    }
}

fn decode_ima_adpcm_block(
    block: &[u8],
    channels: usize,
    min_block: usize,
    max_frames: Option<usize>,
    out: &mut Vec<f32>,
) -> Result<(), AudioCodecError> {
    let mut states = Vec::with_capacity(channels);
    for c in 0..channels {
        let off = c * IMA_HEADER_BYTES_PER_CHANNEL;
        let state = ImaAdpcmState::from_header([
            block[off],
            block[off + 1],
            block[off + 2],
            block[off + 3],
        ])?;
        out.push(state.current_sample());
        states.push(state);
    }

    let mut emitted_frames = 1usize;
    let round_bytes = channels * IMA_WORD_BYTES;
    for round in block[min_block..].chunks_exact(round_bytes) {
        for byte_idx in 0..IMA_WORD_BYTES {
            if max_frames.is_some_and(|limit| emitted_frames >= limit) {
                return Ok(());
            }
            for (c, state) in states.iter_mut().enumerate() {
                let byte = round[c * IMA_WORD_BYTES + byte_idx];
                out.push(state.step_nibble(byte & 0x0F));
            }
            emitted_frames += 1;
            if max_frames.is_some_and(|limit| emitted_frames >= limit) {
                return Ok(());
            }
            for (c, state) in states.iter_mut().enumerate() {
                let byte = round[c * IMA_WORD_BYTES + byte_idx];
                out.push(state.step_nibble(byte >> 4));
            }
            emitted_frames += 1;
        }
    }
    Ok(())
}

pub fn decode_ima_adpcm_to_f32(
    input: &[u8],
    channels: u16,
    block_align: u16,
) -> Result<Vec<f32>, AudioCodecError> {
    if channels == 0 {
        return Err(AudioCodecError::InvalidChannelCount { channels });
    }
    let ch = usize::from(channels);
    let min_block = ch.saturating_mul(IMA_HEADER_BYTES_PER_CHANNEL);
    let block_size = usize::from(block_align);
    if block_size < min_block || !block_size.is_multiple_of(min_block) {
        return Err(AudioCodecError::InvalidBlockAlign { block_align });
    }

    let mut out = Vec::new();
    for block in input.chunks(block_size) {
        if block.len() < min_block {
            break;
        }
        decode_ima_adpcm_block(block, ch, min_block, None, &mut out)?;
    }
    Ok(out)
}

pub fn decode_console_ima_adpcm_to_f32(
    input: &[u8],
    channels: u16,
) -> Result<Vec<f32>, AudioCodecError> {
    if channels == 0 {
        return Err(AudioCodecError::InvalidChannelCount { channels });
    }
    let ch = usize::from(channels);
    let min_block = ch.saturating_mul(IMA_HEADER_BYTES_PER_CHANNEL);
    let block_size = ch.saturating_mul(IMA_CONSOLE_BLOCK_BYTES_PER_CHANNEL);
    let mut out = Vec::new();
    for block in input.chunks(block_size) {
        if block.len() < min_block {
            break;
        }
        decode_ima_adpcm_block(
            block,
            ch,
            min_block,
            Some(IMA_CONSOLE_SAMPLES_PER_BLOCK),
            &mut out,
        )?;
    }
    Ok(out)
}
