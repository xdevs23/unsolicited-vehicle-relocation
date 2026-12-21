// SPDX-License-Identifier: MIT

use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

const SHAPE_XMA_SAMPLE_RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];

#[derive(Clone, Copy)]
pub(crate) struct ContextField {
    word_idx: usize,
    shift: u32,
    bits: u32,
}

pub(crate) const FIELD_PACKET_COUNT_0: ContextField = ContextField {
    word_idx: 0,
    shift: 0,
    bits: 12,
};
pub(crate) const FIELD_LOOP_COUNT: ContextField = ContextField {
    word_idx: 0,
    shift: 12,
    bits: 8,
};
const FIELD_INPUT_VALID_0: ContextField = ContextField {
    word_idx: 0,
    shift: 20,
    bits: 1,
};
const FIELD_INPUT_VALID_1: ContextField = ContextField {
    word_idx: 0,
    shift: 21,
    bits: 1,
};
pub(crate) const FIELD_INPUT_VALID_MASK: ContextField = ContextField {
    word_idx: 0,
    shift: 20,
    bits: 2,
};
const FIELD_OUTPUT_RING_SIZE: ContextField = ContextField {
    word_idx: 0,
    shift: 22,
    bits: 5,
};
pub(crate) const FIELD_OUTPUT_WRITE_IDX: ContextField = ContextField {
    word_idx: 0,
    shift: 27,
    bits: 5,
};
pub(crate) const FIELD_PACKET_COUNT_1: ContextField = ContextField {
    word_idx: 1,
    shift: 0,
    bits: 12,
};
pub(crate) const FIELD_LOOP_KEEP_SUBFRAMES: ContextField = ContextField {
    word_idx: 1,
    shift: 12,
    bits: 2,
};
pub(crate) const FIELD_LOOP_SKIP_SUBFRAMES: ContextField = ContextField {
    word_idx: 1,
    shift: 17,
    bits: 3,
};
pub(crate) const FIELD_INITIAL_SKIP_SUBFRAMES: ContextField = ContextField {
    word_idx: 1,
    shift: 24,
    bits: 3,
};
const FIELD_SAMPLE_RATE: ContextField = ContextField {
    word_idx: 1,
    shift: 27,
    bits: 2,
};
const FIELD_STEREO: ContextField = ContextField {
    word_idx: 1,
    shift: 29,
    bits: 1,
};
pub(crate) const FIELD_OUTPUT_VALID: ContextField = ContextField {
    word_idx: 1,
    shift: 31,
    bits: 1,
};
pub(crate) const FIELD_READ_BIT_OFFSET: ContextField = ContextField {
    word_idx: 2,
    shift: 0,
    bits: 26,
};
pub(crate) const FIELD_ERROR_CODE: ContextField = ContextField {
    word_idx: 2,
    shift: 26,
    bits: 5,
};
pub(crate) const FIELD_ERROR_STATUS: ContextField = ContextField {
    word_idx: 2,
    shift: 26,
    bits: 6,
};
pub(crate) const FIELD_END_OF_INPUT: ContextField = ContextField {
    word_idx: 2,
    shift: 31,
    bits: 1,
};
pub(crate) const FIELD_LOOP_START_BIT: ContextField = ContextField {
    word_idx: 3,
    shift: 0,
    bits: 26,
};
pub(crate) const FIELD_LOOP_END_BIT: ContextField = ContextField {
    word_idx: 4,
    shift: 0,
    bits: 26,
};
pub(crate) const FIELD_CURRENT_BUFFER: ContextField = ContextField {
    word_idx: 4,
    shift: 31,
    bits: 1,
};
const FIELD_INPUT_ADDR_0: ContextField = ContextField {
    word_idx: 5,
    shift: 0,
    bits: 32,
};
const FIELD_INPUT_ADDR_1: ContextField = ContextField {
    word_idx: 6,
    shift: 0,
    bits: 32,
};
pub(crate) const FIELD_OUTPUT_ADDR: ContextField = ContextField {
    word_idx: 7,
    shift: 0,
    bits: 32,
};
pub(crate) const FIELD_OUTPUT_READ_IDX: ContextField = ContextField {
    word_idx: 9,
    shift: 0,
    bits: 5,
};

const fn field_mask(bits: u32) -> u32 {
    if bits == 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    }
}

#[derive(Clone, Copy)]
pub(crate) struct OutputRingState {
    pub(crate) size: u32,
    pub(crate) read_idx: u32,
    pub(crate) write_idx: u32,
    pub(crate) valid: bool,
}

impl OutputRingState {
    pub(crate) fn written_blocks(self) -> Option<u32> {
        if self.size == 0 || self.read_idx >= self.size || self.write_idx >= self.size {
            return None;
        }
        let written = if !self.valid {
            self.size
        } else if self.write_idx >= self.read_idx {
            self.write_idx - self.read_idx
        } else {
            self.size - self.read_idx + self.write_idx
        };
        Some(written)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct XmaContext {
    pub(crate) va: u64,
}

impl XmaContext {
    fn word_ptr(self, word_idx: usize) -> Option<*mut u32> {
        if self.va == 0 || word_idx >= 16 {
            return None;
        }
        let off = u64::try_from(word_idx.checked_mul(4)?).ok()?;
        let addr = self.va.checked_add(off)?;
        if !addr.is_multiple_of(4) {
            return None;
        }
        let raw = usize::try_from(addr).ok()?;
        Some(ptr::with_exposed_provenance_mut::<u32>(raw))
    }

    fn load_word(self, word_idx: usize) -> Option<u32> {
        let word_ptr = self.word_ptr(word_idx)?;
        // SAFETY: `self.va` points into an active `MappedApuRegion` allocated by
        // `AcpHalAllocateShapeContexts` with 64-byte context stride, `word_idx < 16`, and
        // `word_ptr` is 4-byte aligned.
        let atomic = unsafe { AtomicU32::from_ptr(word_ptr) };
        Some(atomic.load(Ordering::Acquire))
    }

    pub(crate) fn read(self, field: ContextField) -> Option<u32> {
        let word = self.load_word(field.word_idx)?;
        Some((word >> field.shift) & field_mask(field.bits))
    }

    pub(crate) fn write(self, field: ContextField, value: u32) {
        let Some(word_ptr) = self.word_ptr(field.word_idx) else {
            return;
        };
        let mask = field_mask(field.bits) << field.shift;
        let shifted = (value << field.shift) & mask;
        // SAFETY: `self.va` points into an active writable `MappedApuRegion` allocated by
        // `AcpHalAllocateShapeContexts`, `word_idx < 16`, and `word_ptr` is 4-byte aligned.
        let atomic = unsafe { AtomicU32::from_ptr(word_ptr) };
        if atomic
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some((cur & !mask) | shifted)
            })
            .is_err()
        {
            eprintln!(
                "uvr-hle-audio: failed atomic update on SHAPE XMA context word {}",
                field.word_idx
            );
        }
    }

    pub(crate) fn set_input_valid(self, buffer_idx: u32, valid: bool) {
        let field = if buffer_idx == 0 {
            FIELD_INPUT_VALID_0
        } else {
            FIELD_INPUT_VALID_1
        };
        self.write(field, u32::from(valid));
    }

    pub(crate) fn input_buffer(self, buffer_idx: u32) -> Option<(u32, u32)> {
        let (addr_field, count_field) = if buffer_idx == 0 {
            (FIELD_INPUT_ADDR_0, FIELD_PACKET_COUNT_0)
        } else {
            (FIELD_INPUT_ADDR_1, FIELD_PACKET_COUNT_1)
        };
        Some((self.read(addr_field)? & !0x7FF, self.read(count_field)?))
    }

    pub(crate) fn channels(self) -> Option<u16> {
        Some(if self.read(FIELD_STEREO)? == 0 { 1 } else { 2 })
    }

    pub(crate) fn sample_rate_hz(self) -> Option<u32> {
        let idx = usize::try_from(self.read(FIELD_SAMPLE_RATE)?).ok()?;
        SHAPE_XMA_SAMPLE_RATES.get(idx).copied()
    }

    pub(crate) fn ring_state(self) -> Option<OutputRingState> {
        Some(OutputRingState {
            size: self.read(FIELD_OUTPUT_RING_SIZE)?,
            read_idx: self.read(FIELD_OUTPUT_READ_IDX)?,
            write_idx: self.read(FIELD_OUTPUT_WRITE_IDX)?,
            valid: self.read(FIELD_OUTPUT_VALID)? != 0,
        })
    }
}
