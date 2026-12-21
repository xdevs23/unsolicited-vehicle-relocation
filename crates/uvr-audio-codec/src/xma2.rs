// SPDX-License-Identifier: MIT

use crate::error::AudioCodecError;
use crate::pcm::f32_to_i16_sample;

pub const XMA2_PACKET_BYTES: usize = 2048;
pub const XMA2_PACKET_HEADER_BITS: usize = 32;
pub const XMA2_PACKET_BITS: usize = XMA2_PACKET_BYTES * 8;
pub const XMA2_SUBFRAME_SAMPLES: usize = 128;
pub const XMA2_SUBFRAMES_PER_FRAME: usize = 4;
pub const XMA2_FRAME_SAMPLES: usize = XMA2_SUBFRAME_SAMPLES * XMA2_SUBFRAMES_PER_FRAME;
pub const XMA2_FRAME_END_SENTINEL: u16 = 0x7FFF;

const FRAME_LENGTH_BITS: usize = 15;
const XMA2_MAX_CHANNELS: u16 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xma2PacketHeader {
    pub frame_count: u8,
    pub first_frame_bit_offset: u16,
    pub metadata: u8,
    pub packet_skip_count: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xma2FrameSpan {
    pub start_bit: usize,
    pub bit_len: usize,
    pub next_bit: Option<usize>,
}

#[must_use]
pub fn parse_xma2_packet_header(packet: &[u8]) -> Option<Xma2PacketHeader> {
    if packet.len() < 4 {
        return None;
    }
    let word = u32::from_be_bytes([packet[0], packet[1], packet[2], packet[3]]);
    let frame_count = u8::try_from((word >> 26) & 0x3F).ok()?;
    let first_frame_bit_offset = u16::try_from((word >> 11) & 0x7FFF).ok()?;
    let metadata = u8::try_from((word >> 8) & 0x07).ok()?;
    let packet_skip_count = u8::try_from(word & 0xFF).ok()?;
    Some(Xma2PacketHeader {
        frame_count,
        first_frame_bit_offset,
        metadata,
        packet_skip_count,
    })
}

trait PacketReader {
    fn packet_count(&self) -> usize;
    fn read_header(&mut self, packet_idx: usize) -> Option<Xma2PacketHeader>;
    fn read_byte(&mut self, packet_idx: usize, byte_in_packet: usize) -> Option<u8>;
}

struct SlicePackets<'a>(&'a [u8]);

impl PacketReader for SlicePackets<'_> {
    fn packet_count(&self) -> usize {
        self.0.len() / XMA2_PACKET_BYTES
    }

    fn read_header(&mut self, packet_idx: usize) -> Option<Xma2PacketHeader> {
        let start = packet_idx.checked_mul(XMA2_PACKET_BYTES)?;
        parse_xma2_packet_header(self.0.get(start..)?)
    }

    fn read_byte(&mut self, packet_idx: usize, byte_in_packet: usize) -> Option<u8> {
        let offset = packet_idx
            .checked_mul(XMA2_PACKET_BYTES)?
            .checked_add(byte_in_packet)?;
        self.0.get(offset).copied()
    }
}

struct CallbackPackets<'a, F> {
    count: usize,
    buf: &'a mut [u8; XMA2_PACKET_BYTES],
    loaded: Option<usize>,
    read_packet: F,
}

impl<F> CallbackPackets<'_, F>
where
    F: FnMut(usize, &mut [u8; XMA2_PACKET_BYTES]) -> bool,
{
    fn ensure_loaded(&mut self, packet_idx: usize) -> bool {
        if self.loaded == Some(packet_idx) {
            return true;
        }
        if packet_idx >= self.count || !(self.read_packet)(packet_idx, self.buf) {
            self.loaded = None;
            return false;
        }
        self.loaded = Some(packet_idx);
        true
    }
}

impl<F> PacketReader for CallbackPackets<'_, F>
where
    F: FnMut(usize, &mut [u8; XMA2_PACKET_BYTES]) -> bool,
{
    fn packet_count(&self) -> usize {
        self.count
    }

    fn read_header(&mut self, packet_idx: usize) -> Option<Xma2PacketHeader> {
        if !self.ensure_loaded(packet_idx) {
            return None;
        }
        parse_xma2_packet_header(self.buf)
    }

    fn read_byte(&mut self, packet_idx: usize, byte_in_packet: usize) -> Option<u8> {
        if !self.ensure_loaded(packet_idx) {
            return None;
        }
        self.buf.get(byte_in_packet).copied()
    }
}

struct PacketBitCursor<R> {
    reader: R,
    packet_count: usize,
    packet_idx: usize,
    bit_in_packet: usize,
}

impl<R: PacketReader> PacketBitCursor<R> {
    fn new(reader: R, bit_offset: usize) -> Option<Self> {
        let packet_count = reader.packet_count();
        if packet_count == 0 {
            return None;
        }
        let packet_idx = bit_offset / XMA2_PACKET_BITS;
        if packet_idx >= packet_count {
            return None;
        }
        let bit_in_packet = (bit_offset % XMA2_PACKET_BITS).max(XMA2_PACKET_HEADER_BITS);
        Some(Self {
            reader,
            packet_count,
            packet_idx,
            bit_in_packet,
        })
    }

    const fn global_bit(&self) -> usize {
        self.packet_idx * XMA2_PACKET_BITS + self.bit_in_packet
    }

    fn read_bit(&mut self) -> Option<u8> {
        if self.bit_in_packet >= XMA2_PACKET_BITS {
            let header = self.reader.read_header(self.packet_idx)?;
            let advance = usize::from(header.packet_skip_count).checked_add(1)?;
            self.packet_idx = self.packet_idx.checked_add(advance)?;
            if self.packet_idx >= self.packet_count {
                return None;
            }
            self.bit_in_packet = XMA2_PACKET_HEADER_BITS;
        }
        let byte_idx = self.bit_in_packet / 8;
        let bit_shift = 7 - (self.bit_in_packet % 8);
        let byte = self.reader.read_byte(self.packet_idx, byte_idx)?;
        self.bit_in_packet += 1;
        Some((byte >> bit_shift) & 1)
    }

    fn read_u16_bits(&mut self, count: usize) -> Option<u16> {
        let mut value = 0u16;
        for _ in 0..count {
            let bit = self.read_bit()?;
            value = (value << 1) | u16::from(bit);
        }
        Some(value)
    }
}

fn set_bit(buf: &mut [u8], bit_idx: usize) {
    buf[bit_idx / 8] |= 1u8 << (7 - (bit_idx % 8));
}

fn extract_frame_from_cursor<R: PacketReader>(
    cursor: &mut PacketBitCursor<R>,
    out_frame: &mut Vec<u8>,
) -> Option<Xma2FrameSpan> {
    let start_bit = cursor.global_bit();
    let raw_len = cursor.read_u16_bits(FRAME_LENGTH_BITS)?;
    if raw_len == XMA2_FRAME_END_SENTINEL || usize::from(raw_len) < FRAME_LENGTH_BITS {
        return None;
    }
    let bit_len = usize::from(raw_len);
    out_frame.resize(bit_len.div_ceil(8), 0);
    for bit_idx in 0..FRAME_LENGTH_BITS {
        if ((raw_len >> (FRAME_LENGTH_BITS - 1 - bit_idx)) & 1) != 0 {
            set_bit(out_frame, bit_idx);
        }
    }
    for bit_idx in FRAME_LENGTH_BITS..bit_len {
        if cursor.read_bit()? != 0 {
            set_bit(out_frame, bit_idx);
        }
    }

    let after_frame_bit = cursor.global_bit();
    let next_bit = match cursor.read_u16_bits(FRAME_LENGTH_BITS) {
        Some(next_len)
            if next_len != XMA2_FRAME_END_SENTINEL
                && usize::from(next_len) >= FRAME_LENGTH_BITS =>
        {
            Some(after_frame_bit)
        }
        _ => None,
    };

    Some(Xma2FrameSpan {
        start_bit,
        bit_len,
        next_bit,
    })
}

pub fn extract_xma2_frame(
    stream: &[u8],
    bit_offset: usize,
    out_frame: &mut Vec<u8>,
) -> Option<Xma2FrameSpan> {
    out_frame.clear();
    let mut cursor = PacketBitCursor::new(SlicePackets(stream), bit_offset)?;
    extract_frame_from_cursor(&mut cursor, out_frame)
}

pub fn extract_xma2_frame_with_packets(
    packet_count: usize,
    bit_offset: usize,
    packet_buf: &mut [u8; XMA2_PACKET_BYTES],
    out_frame: &mut Vec<u8>,
    read_packet: impl FnMut(usize, &mut [u8; XMA2_PACKET_BYTES]) -> bool,
) -> Option<Xma2FrameSpan> {
    out_frame.clear();
    let reader = CallbackPackets {
        count: packet_count,
        buf: packet_buf,
        loaded: None,
        read_packet,
    };
    let mut cursor = PacketBitCursor::new(reader, bit_offset)?;
    extract_frame_from_cursor(&mut cursor, out_frame)
}

fn read_frame_length_header(frame_bytes: &[u8], bit_len: usize) -> Option<usize> {
    if bit_len < FRAME_LENGTH_BITS || frame_bytes.len().saturating_mul(8) < bit_len {
        return None;
    }
    let mut acc = 0usize;
    for pos in 0..FRAME_LENGTH_BITS {
        let byte = *frame_bytes.get(pos / 8)?;
        let bit = usize::from((byte >> (7 - (pos % 8))) & 1);
        acc = (acc << 1) | bit;
    }
    Some(acc)
}

pub struct Xma2StreamDecoder {
    channels: u16,
    sample_rate_hz: u32,
    overlap: Vec<f32>,
    scratch_f32: Vec<f32>,
}

impl Xma2StreamDecoder {
    pub fn new(channels: u16, sample_rate_hz: u32) -> Result<Self, AudioCodecError> {
        if channels == 0 || channels > XMA2_MAX_CHANNELS {
            return Err(AudioCodecError::InvalidChannelCount { channels });
        }
        if sample_rate_hz == 0 {
            return Err(AudioCodecError::InvalidSampleRate { sample_rate_hz });
        }
        let ch = usize::from(channels);
        Ok(Self {
            channels,
            sample_rate_hz,
            overlap: vec![0.0; XMA2_SUBFRAME_SAMPLES * ch],
            scratch_f32: Vec::with_capacity(XMA2_FRAME_SAMPLES * ch),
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

    pub fn reset(&mut self) {
        self.overlap.fill(0.0);
    }

    pub fn decode_frame_f32(&mut self, frame_bytes: &[u8], bit_len: usize, out: &mut Vec<f32>) {
        let ch = usize::from(self.channels);
        let total_samples = XMA2_FRAME_SAMPLES * ch;
        out.clear();
        out.resize(total_samples, 0.0);
        let valid = read_frame_length_header(frame_bytes, bit_len) == Some(bit_len);
        if !valid {
            self.overlap.fill(0.0);
            return;
        }
        let overlap_len = self.overlap.len().min(out.len());
        out[..overlap_len].copy_from_slice(&self.overlap[..overlap_len]);
        self.overlap.fill(0.0);
    }

    pub fn decode_frame_i16(&mut self, frame_bytes: &[u8], bit_len: usize, out: &mut Vec<i16>) {
        out.clear();
        let mut temp = std::mem::take(&mut self.scratch_f32);
        self.decode_frame_f32(frame_bytes, bit_len, &mut temp);
        out.reserve(temp.len());
        for &sample in &temp {
            out.push(f32_to_i16_sample(sample));
        }
        self.scratch_f32 = temp;
    }

    pub fn flush_f32(&mut self, out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(&self.overlap);
        self.overlap.fill(0.0);
    }

    pub fn flush_i16(&mut self, out: &mut Vec<i16>) {
        out.clear();
        out.reserve(self.overlap.len());
        for &sample in &self.overlap {
            out.push(f32_to_i16_sample(sample));
        }
        self.overlap.fill(0.0);
    }

    pub fn decode_packets_f32(&mut self, data: &[u8]) -> Vec<f32> {
        let packet_count = data.len() / XMA2_PACKET_BYTES;
        if packet_count == 0 {
            return Vec::new();
        }
        let Some(first_hdr) = parse_xma2_packet_header(data) else {
            return Vec::new();
        };
        let mut bit_cursor =
            XMA2_PACKET_HEADER_BITS.saturating_add(usize::from(first_hdr.first_frame_bit_offset));
        let max_frames = packet_count.saturating_mul(64).max(1);
        let mut frame_buf = Vec::with_capacity(XMA2_PACKET_BYTES);
        let mut frame_pcm = Vec::with_capacity(XMA2_FRAME_SAMPLES * usize::from(self.channels));
        let mut all_pcm = Vec::new();

        for _ in 0..max_frames {
            let Some(span) = extract_xma2_frame(data, bit_cursor, &mut frame_buf) else {
                break;
            };
            self.decode_frame_f32(&frame_buf, span.bit_len, &mut frame_pcm);
            all_pcm.extend_from_slice(&frame_pcm);
            let Some(next) = span.next_bit else {
                break;
            };
            if next <= bit_cursor {
                break;
            }
            bit_cursor = next;
        }

        all_pcm
    }
}
