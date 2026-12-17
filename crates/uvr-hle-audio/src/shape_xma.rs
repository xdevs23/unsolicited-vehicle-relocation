// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use uvr_audio_codec::{
    XMA2_PACKET_BYTES, XMA2_PACKET_HEADER_BITS, XMA2_SUBFRAME_SAMPLES, Xma2StreamDecoder,
    extract_xma2_frame, parse_xma2_packet_header,
};
use uvr_guest_mem::{read_slice, write_slice};

use crate::apu_mmap::ApuHeap;

pub(crate) const SHAPE_XMA_CONTEXT_STRIDE_BYTES: u64 = 64;
pub(crate) const SHAPE_XMA_OUTPUT_BLOCK_BYTES: usize = 256;
const SHAPE_XMA_SAMPLES_PER_BLOCK: usize = SHAPE_XMA_OUTPUT_BLOCK_BYTES / 2;
const SHAPE_XMA_INPUT_INVALID: u32 = 4;
const SHAPE_XMA_SAMPLE_RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
const MAX_BLOCKS_PER_PUMP: usize = 32;
const MAX_DECODE_STEPS_PER_BLOCK: usize = 8;

struct XmaVoiceSlot {
    decoder: Option<Xma2StreamDecoder>,
    pcm: VecDeque<i16>,
    scratch: Vec<i16>,
    frame_buf: Vec<u8>,
    skip_frames: usize,
    ended: bool,
}

pub(crate) struct ShapeXmaTable {
    array_va: u64,
    slots: Vec<Option<XmaVoiceSlot>>,
}

impl ShapeXmaTable {
    #[must_use]
    pub(crate) fn new(array_va: u64, count: usize) -> Self {
        Self {
            array_va,
            slots: (0..count).map(|_| None).collect(),
        }
    }

    #[must_use]
    pub(crate) const fn array_va(&self) -> u64 {
        self.array_va
    }

    #[must_use]
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn context_va(&self, index: u32) -> Option<u64> {
        let idx = usize::try_from(index).ok()?;
        if idx >= self.slots.len() || self.array_va == 0 {
            return None;
        }
        let offset = u64::from(index).checked_mul(SHAPE_XMA_CONTEXT_STRIDE_BYTES)?;
        self.array_va.checked_add(offset)
    }

    pub(crate) fn enable(&mut self, index: u32, heaps: &[ApuHeap]) {
        let Some(ctx_va) = self.context_va(index) else {
            return;
        };
        let Ok(slot_idx) = usize::try_from(index) else {
            return;
        };
        let Some(word1) = load_context_word(ctx_va, 1) else {
            return;
        };
        update_context_field(ctx_va, 2, 26, 6, 0);

        let channels = channels_from_word1(word1);
        let rate = sample_rate_from_word1(word1);
        let skip_subframes = usize::try_from(extract_field(word1, 24, 3)).unwrap_or(0);
        let decoder = Xma2StreamDecoder::new(channels, rate).ok();
        self.slots[slot_idx] = Some(XmaVoiceSlot {
            decoder,
            pcm: VecDeque::with_capacity(SHAPE_XMA_SAMPLES_PER_BLOCK * 4),
            scratch: Vec::with_capacity(512 * usize::from(channels)),
            frame_buf: Vec::with_capacity(XMA2_PACKET_BYTES),
            skip_frames: skip_subframes.saturating_mul(XMA2_SUBFRAME_SAMPLES),
            ended: false,
        });
        self.pump_slot(slot_idx, ctx_va, heaps);
    }

    pub(crate) fn disable(&mut self, index: u32) {
        if let Ok(slot_idx) = usize::try_from(index)
            && let Some(slot) = self.slots.get_mut(slot_idx)
        {
            *slot = None;
        }
    }

    pub(crate) fn advance_read(&mut self, index: u32, blocks: u32, heaps: &[ApuHeap]) {
        let Some(ctx_va) = self.context_va(index) else {
            return;
        };
        let Ok(slot_idx) = usize::try_from(index) else {
            return;
        };
        let Some(word0) = load_context_word(ctx_va, 0) else {
            return;
        };
        let Some(word9) = load_context_word(ctx_va, 9) else {
            return;
        };
        let ring_size = extract_field(word0, 22, 5).max(1);
        let next_read = (extract_field(word9, 0, 5) + (blocks % ring_size)) % ring_size;
        update_context_field(ctx_va, 9, 0, 5, next_read);
        if blocks > 0 {
            update_context_field(ctx_va, 1, 31, 1, 1);
        }
        self.pump_slot(slot_idx, ctx_va, heaps);
    }

    fn pump_slot(&mut self, slot_idx: usize, ctx_va: u64, heaps: &[ApuHeap]) {
        let Some(voice) = self.slots.get_mut(slot_idx).and_then(Option::as_mut) else {
            return;
        };
        for _ in 0..MAX_BLOCKS_PER_PUMP {
            if !pump_one_block(ctx_va, voice, heaps) {
                break;
            }
        }
    }
}

const fn extract_field(word: u32, shift: u32, bits: u32) -> u32 {
    (word >> shift) & ((1u32 << bits) - 1)
}

const fn channels_from_word1(word1: u32) -> u16 {
    if extract_field(word1, 29, 1) == 0 {
        1
    } else {
        2
    }
}

const fn sample_rate_from_word1(word1: u32) -> u32 {
    let idx = extract_field(word1, 27, 2) as usize;
    SHAPE_XMA_SAMPLE_RATES[idx]
}

fn context_word_ptr(ctx_va: u64, word_idx: usize) -> Option<*mut u32> {
    if ctx_va == 0 || word_idx >= 16 {
        return None;
    }
    let off = u64::try_from(word_idx.checked_mul(4)?).ok()?;
    let addr = ctx_va.checked_add(off)?;
    if !addr.is_multiple_of(4) {
        return None;
    }
    let raw = usize::try_from(addr).ok()?;
    Some(ptr::with_exposed_provenance_mut::<u32>(raw))
}

fn load_context_word(ctx_va: u64, word_idx: usize) -> Option<u32> {
    let word_ptr = context_word_ptr(ctx_va, word_idx)?;
    // SAFETY: `ctx_va` points into an active `MappedApuRegion` allocated by
    // `AcpHalAllocateShapeContexts` with 64-byte context stride, `word_idx < 16`, and `word_ptr`
    // is 4-byte aligned. Using `AtomicU32::from_ptr` safely synchronizes with concurrent guest reads/writes.
    let atomic = unsafe { AtomicU32::from_ptr(word_ptr) };
    Some(atomic.load(Ordering::Acquire))
}

fn update_context_field(ctx_va: u64, word_idx: usize, shift: u32, bits: u32, value: u32) {
    let Some(word_ptr) = context_word_ptr(ctx_va, word_idx) else {
        return;
    };
    let mask = ((1u32 << bits) - 1) << shift;
    let shifted = (value << shift) & mask;
    // SAFETY: `ctx_va` points into an active writable `MappedApuRegion` allocated by
    // `AcpHalAllocateShapeContexts`, `word_idx < 16`, and `word_ptr` is 4-byte aligned.
    // `try_update` updates only `mask` bits without clobbering concurrent guest writes to other bitfields.
    let atomic = unsafe { AtomicU32::from_ptr(word_ptr) };
    if atomic
        .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            Some((cur & !mask) | shifted)
        })
        .is_err()
    {
        eprintln!("uvr-hle-audio: failed atomic update on SHAPE XMA context word {word_idx}");
    }
}

fn resolve_apu_range(heaps: &[ApuHeap], apu_addr: u32, byte_len: u64) -> Option<u64> {
    if apu_addr == 0 || byte_len == 0 {
        return None;
    }
    for heap in heaps {
        if let Some(va) = heap.apu_to_va(apu_addr)
            && heap.region.contains_range(va, byte_len)
        {
            return Some(va);
        }
    }
    None
}

fn pump_one_block(ctx_va: u64, voice: &mut XmaVoiceSlot, heaps: &[ApuHeap]) -> bool {
    let Some(word0) = load_context_word(ctx_va, 0) else {
        return false;
    };
    let Some(word1) = load_context_word(ctx_va, 1) else {
        return false;
    };
    let ring_size = extract_field(word0, 22, 5);
    if ring_size == 0 || extract_field(word1, 31, 1) == 0 {
        return false;
    }
    for _ in 0..MAX_DECODE_STEPS_PER_BLOCK {
        if voice.pcm.len() >= SHAPE_XMA_SAMPLES_PER_BLOCK || !decode_one_frame(ctx_va, voice, heaps)
        {
            break;
        }
    }
    if voice.pcm.is_empty() || (voice.pcm.len() < SHAPE_XMA_SAMPLES_PER_BLOCK && !voice.ended) {
        return false;
    }
    let Some(word0_now) = load_context_word(ctx_va, 0) else {
        return false;
    };
    let Some(word7) = load_context_word(ctx_va, 7) else {
        return false;
    };
    let write_idx = extract_field(word0_now, 27, 5) % ring_size;
    let Some(block_bytes_u32) = u32::try_from(SHAPE_XMA_OUTPUT_BLOCK_BYTES).ok() else {
        return false;
    };
    let Some(out_apu) = write_idx
        .checked_mul(block_bytes_u32)
        .and_then(|off| word7.checked_add(off))
    else {
        return false;
    };
    let Some(out_va) = resolve_apu_range(heaps, out_apu, u64::from(block_bytes_u32)) else {
        return false;
    };

    let mut out_bytes = [0u8; SHAPE_XMA_OUTPUT_BLOCK_BYTES];
    let take = voice.pcm.len().min(SHAPE_XMA_SAMPLES_PER_BLOCK);
    for (idx, sample) in voice.pcm.drain(..take).enumerate() {
        let pair = sample.to_le_bytes();
        out_bytes[idx * 2] = pair[0];
        out_bytes[idx * 2 + 1] = pair[1];
    }
    // SAFETY: `out_va` was verified inside a live writable APU heap `MappedApuRegion` covering
    // `SHAPE_XMA_OUTPUT_BLOCK_BYTES` bytes.
    if unsafe { write_slice(out_va, &out_bytes) }.is_err() {
        return false;
    }

    let next_write = (write_idx + 1) % ring_size;
    update_context_field(ctx_va, 0, 27, 5, next_write);
    let read_idx = load_context_word(ctx_va, 9).map_or(0, |w| extract_field(w, 0, 5) % ring_size);
    if next_write == read_idx {
        update_context_field(ctx_va, 1, 31, 1, 0);
    }
    true
}

enum InputSelection {
    Active(u32),
    Flushed(bool),
}

fn select_active_input_buffer(ctx_va: u64, voice: &mut XmaVoiceSlot) -> InputSelection {
    let Some(word0) = load_context_word(ctx_va, 0) else {
        return InputSelection::Flushed(false);
    };
    let valid = extract_field(word0, 20, 2);
    if voice.ended {
        if valid == 0 {
            return InputSelection::Flushed(false);
        }
        voice.ended = false;
        if load_context_word(ctx_va, 2)
            .is_some_and(|w| extract_field(w, 26, 5) == SHAPE_XMA_INPUT_INVALID)
        {
            update_context_field(ctx_va, 2, 26, 6, 0);
        }
    }

    let mut current = load_context_word(ctx_va, 4).map_or(0, |w| extract_field(w, 31, 1));
    if (valid & (1 << current)) == 0 {
        let other = 1 - current;
        if (valid & (1 << other)) == 0 {
            if let Some(decoder) = &mut voice.decoder {
                decoder.flush_i16(&mut voice.scratch);
                voice.pcm.extend(&voice.scratch);
            }
            voice.ended = true;
            update_context_field(ctx_va, 2, 26, 5, SHAPE_XMA_INPUT_INVALID);
            update_context_field(ctx_va, 2, 31, 1, 1);
            return InputSelection::Flushed(!voice.pcm.is_empty());
        }
        current = other;
        update_context_field(ctx_va, 4, 31, 1, current);
        update_context_field(ctx_va, 2, 0, 26, 0);
    }
    InputSelection::Active(current)
}

fn decode_one_frame(ctx_va: u64, voice: &mut XmaVoiceSlot, heaps: &[ApuHeap]) -> bool {
    let current = match select_active_input_buffer(ctx_va, voice) {
        InputSelection::Active(idx) => idx,
        InputSelection::Flushed(has_pcm) => return has_pcm,
    };

    let (Some(word0), Some(word1), Some(word2), Some(word5), Some(word6)) = (
        load_context_word(ctx_va, 0),
        load_context_word(ctx_va, 1),
        load_context_word(ctx_va, 2),
        load_context_word(ctx_va, 5),
        load_context_word(ctx_va, 6),
    ) else {
        return false;
    };
    let (apu_addr, packet_count) = if current == 0 {
        (word5 & !0x7FF, extract_field(word0, 0, 12))
    } else {
        (word6 & !0x7FF, extract_field(word1, 0, 12))
    };
    let input_len_u64 =
        u64::from(packet_count).saturating_mul(u64::try_from(XMA2_PACKET_BYTES).unwrap_or(2048));
    let Some(input_va) = resolve_apu_range(heaps, apu_addr, input_len_u64) else {
        update_context_field(ctx_va, 0, 20 + current, 1, 0);
        return true;
    };
    let Ok(input_len) = usize::try_from(input_len_u64) else {
        return false;
    };
    // SAFETY: `input_va` was verified inside a live APU heap `MappedApuRegion` spanning `input_len`.
    let Ok(input_bytes) = (unsafe { read_slice(input_va, input_len) }) else {
        update_context_field(ctx_va, 0, 20 + current, 1, 0);
        return true;
    };

    let mut read_bit = usize::try_from(extract_field(word2, 0, 26)).unwrap_or(0);
    if read_bit < XMA2_PACKET_HEADER_BITS {
        let first_off = parse_xma2_packet_header(&input_bytes)
            .map_or(0, |hdr| usize::from(hdr.first_frame_bit_offset));
        read_bit = XMA2_PACKET_HEADER_BITS.saturating_add(first_off);
    }

    let Some(span) = extract_xma2_frame(&input_bytes, read_bit, &mut voice.frame_buf) else {
        update_context_field(ctx_va, 0, 20 + current, 1, 0);
        return true;
    };

    let channels = channels_from_word1(word1);
    let ch_usize = usize::from(channels);
    let rate = sample_rate_from_word1(word1);
    let decoder = if let Some(existing) = voice.decoder.as_mut() {
        existing
    } else {
        let Ok(created) = Xma2StreamDecoder::new(channels, rate) else {
            return false;
        };
        voice.decoder.insert(created)
    };
    decoder.decode_frame_i16(&voice.frame_buf, span.bit_len, &mut voice.scratch);

    let mut next_bit = span.next_bit.unwrap_or(0);
    let loops = load_context_word(ctx_va, 0).map_or(0, |w| extract_field(w, 12, 8));
    let loop_end = load_context_word(ctx_va, 4)
        .and_then(|w| usize::try_from(extract_field(w, 0, 26)).ok())
        .unwrap_or(0);
    let ends_loop = loop_end != 0
        && (span.start_bit == loop_end
            || (span.start_bit < loop_end && span.next_bit.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep_subframes = usize::try_from(extract_field(word1, 12, 2)).unwrap_or(0) + 1;
        let keep_samples = keep_subframes * XMA2_SUBFRAME_SAMPLES * ch_usize;
        voice.scratch.truncate(keep_samples);
        next_bit = load_context_word(ctx_va, 3)
            .and_then(|w| usize::try_from(extract_field(w, 0, 26)).ok())
            .unwrap_or(0);
        if loops != 255 {
            update_context_field(ctx_va, 0, 12, 8, loops - 1);
        }
    }

    let skip_samples = voice
        .skip_frames
        .saturating_mul(ch_usize)
        .min(voice.scratch.len());
    voice.skip_frames = voice.skip_frames.saturating_sub(skip_samples / ch_usize);
    voice.pcm.extend(&voice.scratch[skip_samples..]);

    if looping {
        let loop_skip_subframes = usize::try_from(extract_field(word1, 17, 3)).unwrap_or(0);
        voice.skip_frames = loop_skip_subframes.saturating_mul(XMA2_SUBFRAME_SAMPLES);
    }

    if next_bit == 0 {
        update_context_field(ctx_va, 0, 20 + current, 1, 0);
    }
    let next_bit_u32 = u32::try_from(next_bit).unwrap_or(0);
    update_context_field(ctx_va, 2, 0, 26, next_bit_u32);
    true
}
