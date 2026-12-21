// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use uvr_audio_codec::{
    XMA2_PACKET_BYTES, XMA2_PACKET_HEADER_BITS, XMA2_SUBFRAME_SAMPLES, Xma2StreamDecoder,
    extract_xma2_frame_with_packets, parse_xma2_packet_header,
};
use uvr_guest_mem::{read_bytes, write_slice};

use crate::apu_mmap::ApuHeap;
use crate::shape_xma_ctx::{
    FIELD_CURRENT_BUFFER, FIELD_END_OF_INPUT, FIELD_ERROR_CODE, FIELD_ERROR_STATUS,
    FIELD_INITIAL_SKIP_SUBFRAMES, FIELD_INPUT_VALID_MASK, FIELD_LOOP_COUNT, FIELD_LOOP_END_BIT,
    FIELD_LOOP_KEEP_SUBFRAMES, FIELD_LOOP_SKIP_SUBFRAMES, FIELD_LOOP_START_BIT, FIELD_OUTPUT_ADDR,
    FIELD_OUTPUT_READ_IDX, FIELD_OUTPUT_VALID, FIELD_OUTPUT_WRITE_IDX, FIELD_READ_BIT_OFFSET,
    XmaContext,
};

pub(crate) const SHAPE_XMA_CONTEXT_STRIDE_BYTES: u64 = 64;
pub(crate) const SHAPE_XMA_OUTPUT_BLOCK_BYTES: usize = 256;
const SHAPE_XMA_SAMPLES_PER_BLOCK: usize = SHAPE_XMA_OUTPUT_BLOCK_BYTES / 2;
const SHAPE_XMA_INPUT_INVALID: u32 = 4;
const MAX_BLOCKS_PER_PUMP: usize = 32;
const MAX_DECODE_STEPS_PER_BLOCK: usize = 8;

struct XmaVoiceSlot {
    decoder: Option<Xma2StreamDecoder>,
    pcm: VecDeque<i16>,
    scratch: Vec<i16>,
    frame_buf: Vec<u8>,
    packet_buf: Box<[u8; XMA2_PACKET_BYTES]>,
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

    fn context(&self, index: u32) -> Option<XmaContext> {
        let idx = usize::try_from(index).ok()?;
        if idx >= self.slots.len() || self.array_va == 0 {
            return None;
        }
        let offset = u64::from(index).checked_mul(SHAPE_XMA_CONTEXT_STRIDE_BYTES)?;
        Some(XmaContext {
            va: self.array_va.checked_add(offset)?,
        })
    }

    pub(crate) fn enable(&mut self, index: u32, heaps: &[ApuHeap]) {
        let Some(ctx) = self.context(index) else {
            return;
        };
        let Ok(slot_idx) = usize::try_from(index) else {
            return;
        };
        let (Some(channels), Some(skip_subframes)) = (
            ctx.channels(),
            ctx.read(FIELD_INITIAL_SKIP_SUBFRAMES)
                .and_then(|v| usize::try_from(v).ok()),
        ) else {
            return;
        };
        ctx.write(FIELD_ERROR_STATUS, 0);
        self.slots[slot_idx] = Some(XmaVoiceSlot {
            decoder: None,
            pcm: VecDeque::with_capacity(SHAPE_XMA_SAMPLES_PER_BLOCK * 4),
            scratch: Vec::with_capacity(512 * usize::from(channels)),
            frame_buf: Vec::with_capacity(XMA2_PACKET_BYTES),
            packet_buf: Box::new([0u8; XMA2_PACKET_BYTES]),
            skip_frames: skip_subframes.saturating_mul(XMA2_SUBFRAME_SAMPLES),
            ended: false,
        });
        self.pump_slot(slot_idx, ctx, heaps);
    }

    pub(crate) fn disable(&mut self, index: u32) {
        if let Ok(slot_idx) = usize::try_from(index)
            && let Some(slot) = self.slots.get_mut(slot_idx)
        {
            *slot = None;
        }
    }

    pub(crate) fn advance_read(&mut self, index: u32, blocks: u32, heaps: &[ApuHeap]) {
        let Some(ctx) = self.context(index) else {
            return;
        };
        let Ok(slot_idx) = usize::try_from(index) else {
            return;
        };
        let Some(ring) = ctx.ring_state() else {
            return;
        };
        let Some(written) = ring.written_blocks() else {
            return;
        };
        if blocks == 0 || blocks >= ring.size || blocks > written {
            return;
        }
        let next_read = (ring.read_idx + blocks) % ring.size;
        ctx.write(FIELD_OUTPUT_READ_IDX, next_read);
        ctx.write(FIELD_OUTPUT_VALID, 1);
        self.pump_slot(slot_idx, ctx, heaps);
    }

    fn pump_slot(&mut self, slot_idx: usize, ctx: XmaContext, heaps: &[ApuHeap]) {
        let Some(voice) = self.slots.get_mut(slot_idx).and_then(Option::as_mut) else {
            return;
        };
        for _ in 0..MAX_BLOCKS_PER_PUMP {
            if !pump_one_block(ctx, voice, heaps) {
                break;
            }
        }
    }
}

fn ensure_decoder<'a>(
    decoder: &'a mut Option<Xma2StreamDecoder>,
    pcm: &mut VecDeque<i16>,
    skip_frames: &mut usize,
    channels: u16,
    rate: u32,
) -> Option<&'a mut Xma2StreamDecoder> {
    let format_changed = match decoder.as_ref() {
        Some(existing) if existing.channels() == channels && existing.sample_rate_hz() == rate => {
            return decoder.as_mut();
        }
        Some(_) => true,
        None => false,
    };
    let created = Xma2StreamDecoder::new(channels, rate).ok()?;
    if format_changed {
        pcm.clear();
        *skip_frames = 0;
    }
    Some(decoder.insert(created))
}

fn resolve_apu_range(heaps: &[ApuHeap], apu_addr: u32, byte_len: u64) -> Option<u64> {
    if apu_addr == 0 || byte_len == 0 {
        return None;
    }
    heaps.iter().find_map(|heap| {
        let va = heap.apu_to_va(apu_addr)?;
        heap.region.contains_range(va, byte_len).then_some(va)
    })
}

fn read_xma_packet(input_va: u64, packet_idx: usize, dst: &mut [u8; XMA2_PACKET_BYTES]) -> bool {
    let Some(offset) = packet_idx
        .checked_mul(XMA2_PACKET_BYTES)
        .and_then(|v| u64::try_from(v).ok())
    else {
        return false;
    };
    let Some(pkt_va) = input_va.checked_add(offset) else {
        return false;
    };
    // SAFETY: `input_va` was verified inside a live APU heap `MappedApuRegion` spanning
    // `packet_count * XMA2_PACKET_BYTES`, and `packet_idx < packet_count`.
    let Ok(bytes) = (unsafe { read_bytes::<XMA2_PACKET_BYTES>(pkt_va) }) else {
        return false;
    };
    *dst = bytes;
    true
}

fn pump_one_block(ctx: XmaContext, voice: &mut XmaVoiceSlot, heaps: &[ApuHeap]) -> bool {
    let Some(ring) = ctx.ring_state() else {
        return false;
    };
    if ring.size == 0 || !ring.valid {
        return false;
    }
    for _ in 0..MAX_DECODE_STEPS_PER_BLOCK {
        if voice.pcm.len() >= SHAPE_XMA_SAMPLES_PER_BLOCK || !decode_one_frame(ctx, voice, heaps) {
            break;
        }
    }
    if voice.pcm.is_empty() || (voice.pcm.len() < SHAPE_XMA_SAMPLES_PER_BLOCK && !voice.ended) {
        return false;
    }
    let (Some(ring_now), Some(out_base_apu)) = (ctx.ring_state(), ctx.read(FIELD_OUTPUT_ADDR))
    else {
        return false;
    };
    let write_idx = ring_now.write_idx % ring.size;
    let Some(block_bytes_u32) = u32::try_from(SHAPE_XMA_OUTPUT_BLOCK_BYTES).ok() else {
        return false;
    };
    let Some(out_apu) = write_idx
        .checked_mul(block_bytes_u32)
        .and_then(|off| out_base_apu.checked_add(off))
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

    let next_write = (write_idx + 1) % ring.size;
    ctx.write(FIELD_OUTPUT_WRITE_IDX, next_write);
    let read_idx = ring_now.read_idx % ring.size;
    if next_write == read_idx {
        ctx.write(FIELD_OUTPUT_VALID, 0);
    }
    true
}

enum InputSelection {
    Active(u32),
    Flushed(bool),
}

fn select_active_input_buffer(ctx: XmaContext, voice: &mut XmaVoiceSlot) -> InputSelection {
    let Some(valid) = ctx.read(FIELD_INPUT_VALID_MASK) else {
        return InputSelection::Flushed(false);
    };
    if voice.ended {
        if valid == 0 {
            return InputSelection::Flushed(false);
        }
        voice.ended = false;
        if ctx.read(FIELD_ERROR_CODE) == Some(SHAPE_XMA_INPUT_INVALID) {
            ctx.write(FIELD_ERROR_STATUS, 0);
        }
    }

    let mut current = ctx.read(FIELD_CURRENT_BUFFER).unwrap_or(0);
    if (valid & (1 << current)) == 0 {
        let other = 1 - current;
        if (valid & (1 << other)) == 0 {
            if let Some(decoder) = &mut voice.decoder {
                decoder.flush_i16(&mut voice.scratch);
                voice.pcm.extend(&voice.scratch);
            }
            voice.ended = true;
            ctx.write(FIELD_ERROR_CODE, SHAPE_XMA_INPUT_INVALID);
            ctx.write(FIELD_END_OF_INPUT, 1);
            return InputSelection::Flushed(!voice.pcm.is_empty());
        }
        current = other;
        ctx.write(FIELD_CURRENT_BUFFER, current);
        ctx.write(FIELD_READ_BIT_OFFSET, 0);
    }
    InputSelection::Active(current)
}

enum LoopOutcome {
    Continue {
        next_bit: Option<usize>,
    },
    Looped {
        restart_bit: usize,
        next_skip_frames: usize,
    },
}

fn apply_xma_loop(
    ctx: XmaContext,
    voice: &mut XmaVoiceSlot,
    channels: usize,
    input_bits: usize,
    span_start_bit: usize,
    span_next_bit: Option<usize>,
) -> LoopOutcome {
    let loops = ctx.read(FIELD_LOOP_COUNT).unwrap_or(0);
    let loop_end = ctx
        .read(FIELD_LOOP_END_BIT)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let ends_loop = loop_end != 0
        && loop_end < input_bits
        && (span_start_bit == loop_end
            || (span_start_bit < loop_end && span_next_bit.is_none_or(|n| loop_end < n)));
    if loops == 0 || !ends_loop {
        return LoopOutcome::Continue {
            next_bit: span_next_bit,
        };
    }

    let keep_subframes = ctx
        .read(FIELD_LOOP_KEEP_SUBFRAMES)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0)
        + 1;
    let keep_samples = keep_subframes * XMA2_SUBFRAME_SAMPLES * channels;
    voice.scratch.truncate(keep_samples);
    if let Some(decoder) = voice.decoder.as_mut() {
        decoder.reset();
    }
    let restart_bit = ctx
        .read(FIELD_LOOP_START_BIT)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    if loops != 255 {
        ctx.write(FIELD_LOOP_COUNT, loops - 1);
    }
    let next_skip_frames = ctx
        .read(FIELD_LOOP_SKIP_SUBFRAMES)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0)
        .saturating_mul(XMA2_SUBFRAME_SAMPLES);
    LoopOutcome::Looped {
        restart_bit,
        next_skip_frames,
    }
}

fn enqueue_decoded_samples(voice: &mut XmaVoiceSlot, channels: usize) {
    let skip_samples = voice
        .skip_frames
        .saturating_mul(channels)
        .min(voice.scratch.len());
    voice.skip_frames = voice.skip_frames.saturating_sub(skip_samples / channels);
    voice.pcm.extend(&voice.scratch[skip_samples..]);
}

fn decode_one_frame(ctx: XmaContext, voice: &mut XmaVoiceSlot, heaps: &[ApuHeap]) -> bool {
    let current = match select_active_input_buffer(ctx, voice) {
        InputSelection::Active(idx) => idx,
        InputSelection::Flushed(has_pcm) => return has_pcm,
    };
    let (Some((apu_addr, packet_count)), Some(raw_read_bit), Some(channels), Some(rate)) = (
        ctx.input_buffer(current),
        ctx.read(FIELD_READ_BIT_OFFSET),
        ctx.channels(),
        ctx.sample_rate_hz(),
    ) else {
        return false;
    };
    let packet_bytes = u64::try_from(XMA2_PACKET_BYTES).unwrap_or(2048);
    let input_len_u64 = u64::from(packet_count).saturating_mul(packet_bytes);
    let Some(input_va) = resolve_apu_range(heaps, apu_addr, input_len_u64) else {
        ctx.set_input_valid(current, false);
        return true;
    };
    let Ok(packet_count_usize) = usize::try_from(packet_count) else {
        return false;
    };

    let mut read_bit = usize::try_from(raw_read_bit).unwrap_or(0);
    if read_bit < XMA2_PACKET_HEADER_BITS {
        // SAFETY: `input_va` was verified inside a live APU heap `MappedApuRegion` spanning at
        // least `XMA2_PACKET_BYTES` bytes.
        let Ok(hdr_bytes) = (unsafe { read_bytes::<4>(input_va) }) else {
            ctx.set_input_valid(current, false);
            return true;
        };
        let first_off = parse_xma2_packet_header(&hdr_bytes)
            .map_or(0, |hdr| usize::from(hdr.first_frame_bit_offset));
        read_bit = XMA2_PACKET_HEADER_BITS.saturating_add(first_off);
    }

    let Some(span) = extract_xma2_frame_with_packets(
        packet_count_usize,
        read_bit,
        &mut voice.packet_buf,
        &mut voice.frame_buf,
        |pkt_idx, dst| read_xma_packet(input_va, pkt_idx, dst),
    ) else {
        ctx.set_input_valid(current, false);
        return true;
    };

    let Some(decoder) = ensure_decoder(
        &mut voice.decoder,
        &mut voice.pcm,
        &mut voice.skip_frames,
        channels,
        rate,
    ) else {
        return false;
    };
    decoder.decode_frame_i16(&voice.frame_buf, span.bit_len, &mut voice.scratch);

    let ch_usize = usize::from(channels);
    let input_bits = usize::try_from(input_len_u64.saturating_mul(8)).unwrap_or(usize::MAX);
    let outcome = apply_xma_loop(
        ctx,
        voice,
        ch_usize,
        input_bits,
        span.start_bit,
        span.next_bit,
    );
    enqueue_decoded_samples(voice, ch_usize);

    let next_bit = match outcome {
        LoopOutcome::Continue { next_bit } => next_bit,
        LoopOutcome::Looped {
            restart_bit,
            next_skip_frames,
        } => {
            voice.skip_frames = next_skip_frames;
            Some(restart_bit)
        }
    };
    let stored_next = if let Some(bit) = next_bit {
        bit
    } else {
        ctx.set_input_valid(current, false);
        0
    };
    ctx.write(
        FIELD_READ_BIT_OFFSET,
        u32::try_from(stored_next).unwrap_or(0),
    );
    true
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::ensure_decoder;

    #[test]
    fn decoder_recreation_preserves_initial_skip_and_flushes_on_format_change() {
        let mut decoder = None;
        let mut pcm = VecDeque::from([1i16, 2, 3, 4]);
        let mut skip_frames = 128usize;
        assert!(ensure_decoder(&mut decoder, &mut pcm, &mut skip_frames, 1, 48_000).is_some());
        assert_eq!(pcm.len(), 4);
        assert_eq!(skip_frames, 128);

        let same = ensure_decoder(&mut decoder, &mut pcm, &mut skip_frames, 1, 48_000);
        assert!(same.is_some());
        assert_eq!(pcm.len(), 4);
        assert_eq!(skip_frames, 128);

        let changed = ensure_decoder(&mut decoder, &mut pcm, &mut skip_frames, 2, 48_000);
        assert!(changed.is_some_and(|d| d.channels() == 2 && d.sample_rate_hz() == 48_000));
        assert!(pcm.is_empty());
        assert_eq!(skip_frames, 0);

        pcm.extend([5i16, 6]);
        skip_frames = 64;
        let rate_changed = ensure_decoder(&mut decoder, &mut pcm, &mut skip_frames, 2, 32_000);
        assert!(rate_changed.is_some_and(|d| d.channels() == 2 && d.sample_rate_hz() == 32_000));
        assert!(pcm.is_empty());
        assert_eq!(skip_frames, 0);
    }
}
