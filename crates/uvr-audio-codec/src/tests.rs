// SPDX-License-Identifier: MIT

use std::f32::consts::TAU;

use opus_pure::{Application, MAX_PACKET_BYTES, OpusEncoder};

use crate::{
    AudioCodecError, OpusStreamDecoder, PcmSampleFormat, PitchResampler, XMA2_FRAME_END_SENTINEL,
    XMA2_FRAME_SAMPLES, XMA2_PACKET_BITS, XMA2_PACKET_BYTES, XMA2_PACKET_HEADER_BITS,
    Xma2PacketHeader, Xma2StreamDecoder, convert_to_stereo_48k_f32, decode_ms_adpcm_to_f32,
    decode_pcm_to_f32, extract_xma2_frame, f32_to_i16_sample, parse_xma2_packet_header,
    remix_to_stereo_f32, resample_interleaved_f32,
};

struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_len: 0,
        }
    }

    fn push_bits(&mut self, value: u32, count: usize) {
        for shift in (0..count).rev() {
            let bit = (value >> shift) & 1;
            let byte_idx = self.bit_len / 8;
            if byte_idx >= self.bytes.len() {
                self.bytes.push(0);
            }
            if bit != 0 {
                self.bytes[byte_idx] |= 1u8 << (7 - (self.bit_len % 8));
            }
            self.bit_len += 1;
        }
    }
}

fn write_packet_header(packet: &mut [u8], hdr: Xma2PacketHeader) {
    let word = (u32::from(hdr.frame_count & 0x3F) << 26)
        | (u32::from(hdr.first_frame_bit_offset & 0x7FFF) << 11)
        | (u32::from(hdr.metadata & 0x07) << 8)
        | u32::from(hdr.packet_skip_count);
    packet[0..4].copy_from_slice(&word.to_be_bytes());
}

fn write_bits_into_slice(dst: &mut [u8], start_bit: usize, src: &[u8], bit_count: usize) {
    for i in 0..bit_count {
        let src_bit = (src[i / 8] >> (7 - (i % 8))) & 1;
        let pos = start_bit + i;
        if src_bit != 0 {
            dst[pos / 8] |= 1u8 << (7 - (pos % 8));
        }
    }
}

#[test]
fn pcm_formats_convert_accurately_and_sanitize_non_finite_floats() {
    let u8_in = [0u8, 128, 255];
    let u8_out = match decode_pcm_to_f32(&u8_in, PcmSampleFormat::U8, 1) {
        Ok(samples) => samples,
        Err(err) => panic!("PCM8 decode failed: {err}"),
    };
    assert_eq!(u8_out.len(), 3);
    assert!((u8_out[0] + 1.0).abs() < 1e-5);
    assert!(u8_out[1].abs() < 1e-5);
    assert!((u8_out[2] - (127.0 / 128.0)).abs() < 1e-5);

    let mut i16_in = Vec::new();
    for val in [-32_768i16, 0, 16_384, 32_767] {
        i16_in.extend_from_slice(&val.to_le_bytes());
    }
    let i16_out = match decode_pcm_to_f32(&i16_in, PcmSampleFormat::I16, 2) {
        Ok(samples) => samples,
        Err(err) => panic!("PCM16 decode failed: {err}"),
    };
    assert_eq!(i16_out.len(), 4);
    assert!((i16_out[0] + 1.0).abs() < 1e-5);
    assert!(i16_out[1].abs() < 1e-5);
    assert!((i16_out[2] - 0.5).abs() < 1e-5);
    assert!((i16_out[3] - (32_767.0 / 32_768.0)).abs() < 1e-5);

    let i24_in = [0x00u8, 0x00, 0x40, 0x00, 0x00, 0xC0];
    let i24_out = match decode_pcm_to_f32(&i24_in, PcmSampleFormat::I24, 1) {
        Ok(samples) => samples,
        Err(err) => panic!("PCM24 decode failed: {err}"),
    };
    assert_eq!(i24_out.len(), 2);
    assert!((i24_out[0] - 0.5).abs() < 1e-4);
    assert!((i24_out[1] + 0.5).abs() < 1e-4);

    let mut i32_in = Vec::new();
    for val in [i32::MIN, 0, 1_073_741_824] {
        i32_in.extend_from_slice(&val.to_le_bytes());
    }
    let i32_out = match decode_pcm_to_f32(&i32_in, PcmSampleFormat::I32, 1) {
        Ok(samples) => samples,
        Err(err) => panic!("PCM32 decode failed: {err}"),
    };
    assert_eq!(i32_out.len(), 3);
    assert!((i32_out[0] + 1.0).abs() < 1e-4);
    assert!(i32_out[1].abs() < 1e-6);
    assert!((i32_out[2] - 0.5).abs() < 1e-4);

    let mut f32_in = Vec::new();
    for val in [0.25f32, f32::NAN, f32::INFINITY, -0.75] {
        f32_in.extend_from_slice(&val.to_le_bytes());
    }
    let f32_out = match decode_pcm_to_f32(&f32_in, PcmSampleFormat::F32, 2) {
        Ok(samples) => samples,
        Err(err) => panic!("F32 decode failed: {err}"),
    };
    assert_eq!(f32_out, vec![0.25, 0.0, 0.0, -0.75]);

    assert_eq!(f32_to_i16_sample(0.0), 0);
    assert_eq!(f32_to_i16_sample(1.0), 32_767);
    assert_eq!(f32_to_i16_sample(-1.0), -32_767);
    assert_eq!(f32_to_i16_sample(f32::NAN), 0);
}

#[test]
fn ms_adpcm_block_decodes_mono_and_rejects_invalid_alignment() {
    assert!(matches!(
        decode_ms_adpcm_to_f32(&[0u8; 8], 1, 4),
        Err(AudioCodecError::InvalidBlockAlign { block_align: 4 })
    ));

    let mut block = Vec::new();
    block.push(0u8);
    block.extend_from_slice(&256i16.to_le_bytes());
    block.extend_from_slice(&2000i16.to_le_bytes());
    block.extend_from_slice(&1000i16.to_le_bytes());
    block.push(0x1F);

    let out = match decode_ms_adpcm_to_f32(&block, 1, 8) {
        Ok(samples) => samples,
        Err(err) => panic!("ADPCM decode failed: {err}"),
    };
    assert_eq!(out.len(), 4);
    assert!((out[0] - (1000.0 / 32_768.0)).abs() < 1e-5);
    assert!((out[1] - (2000.0 / 32_768.0)).abs() < 1e-5);
    assert!((out[2] - (2256.0 / 32_768.0)).abs() < 1e-5);
    assert!((out[3] - (2026.0 / 32_768.0)).abs() < 1e-5);
}

#[test]
fn channel_remix_and_resampling_preserve_signal_shape() {
    let mono = [0.5f32, -0.25];
    let stereo_from_mono = match remix_to_stereo_f32(&mono, 1, &[1.0], 0.5) {
        Ok(samples) => samples,
        Err(err) => panic!("mono upmix failed: {err}"),
    };
    assert_eq!(stereo_from_mono, vec![0.25, 0.25, -0.125, -0.125]);

    let surround_51 = [1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0];
    let downmix_51 = match remix_to_stereo_f32(&surround_51, 6, &[], 1.0) {
        Ok(samples) => samples,
        Err(err) => panic!("5.1 downmix failed: {err}"),
    };
    assert_eq!(downmix_51.len(), 2);
    assert!(downmix_51[0] > 0.5 && downmix_51[0] <= 1.0);
    assert!(downmix_51[1] > 0.4 && downmix_51[1] < downmix_51[0]);

    let surround_71 = [1.0f32, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let downmix_71 = match remix_to_stereo_f32(&surround_71, 8, &[], 1.0) {
        Ok(samples) => samples,
        Err(err) => panic!("7.1 downmix failed: {err}"),
    };
    assert!((downmix_71[0] - 1.0).abs() < 1e-5);
    assert!((downmix_71[1] - 1.0).abs() < 1e-5);

    let ramp = [0.0f32, 0.0, 1.0, -1.0];
    let upsampled = match resample_interleaved_f32(&ramp, 2, 24_000, 48_000) {
        Ok(samples) => samples,
        Err(err) => panic!("upsample failed: {err}"),
    };
    assert_eq!(upsampled.len(), 8);
    assert!(upsampled[0].abs() < 1e-5);
    assert!((upsampled[2] - 0.5).abs() < 1e-3);
    assert!((upsampled[3] + 0.5).abs() < 1e-3);

    let converted = match convert_to_stereo_48k_f32(&mono, 1, 24_000, 48_000, &[1.0], 1.0) {
        Ok(samples) => samples,
        Err(err) => panic!("convert failed: {err}"),
    };
    assert_eq!(converted.len(), 8);

    let mut resampler = match PitchResampler::new(1, 1.0) {
        Ok(r) => r,
        Err(err) => panic!("resampler init failed: {err}"),
    };
    resampler.push_interleaved(&[0.0, 0.25, 0.5]);
    let mut chunk = Vec::new();
    assert_eq!(resampler.produce(4, 0.0, 1.0, false, &mut chunk), 0);
    assert_eq!(resampler.pending_frames(), 3);
    resampler.push_interleaved(&[0.75, 1.0]);
    let frames = resampler.produce(4, 0.0, 1.0, false, &mut chunk);
    assert_eq!(frames, 4);
    assert!((chunk[1] - 0.25).abs() < 1e-4);

    let mut snap_resampler = match PitchResampler::new(1, 1.0) {
        Ok(r) => r,
        Err(err) => panic!("snap resampler init failed: {err}"),
    };
    snap_resampler.push_interleaved(&[0.0, 0.25, 0.5, 0.75, 1.0, 1.25]);
    let mut snapped = Vec::new();
    let snap_frames = snap_resampler.produce(2, 0.0, 2.0, false, &mut snapped);
    assert_eq!(snap_frames, 2);
    assert!((snap_resampler.current_pitch() - 2.0).abs() < 1e-4);
    assert!((snapped[0] - 0.0).abs() < 1e-4);
    assert!((snapped[1] - 0.5).abs() < 1e-4);

    let mut clamped_low = match PitchResampler::new(1, 0.01) {
        Ok(r) => r,
        Err(err) => panic!("low pitch init failed: {err}"),
    };
    assert!((clamped_low.current_pitch() - 0.125).abs() < 1e-4);
    clamped_low.push_interleaved(&[0.0, 1.0, 2.0, 3.0]);
    let mut tiny_ramp_out = Vec::new();
    assert_eq!(
        clamped_low.produce(2, 1e-6, 1.0, false, &mut tiny_ramp_out),
        2
    );
    assert!(clamped_low.current_pitch() < 0.2);

    let clamped_high = match PitchResampler::new(1, 32.0) {
        Ok(r) => r,
        Err(err) => panic!("high pitch init failed: {err}"),
    };
    assert!((clamped_high.current_pitch() - 8.0).abs() < 1e-4);
}

#[test]
fn opus_stream_decoder_roundtrips_real_sine_packet_and_rejects_bad_input() {
    let mut encoder = match OpusEncoder::new(48_000, 2, Application::Audio) {
        Ok(enc) => enc,
        Err(err) => panic!("encoder init failed: {err}"),
    };
    let mut decoder = match OpusStreamDecoder::new(48_000, 2) {
        Ok(dec) => dec,
        Err(err) => panic!("decoder init failed: {err}"),
    };

    let frame_size = 960usize;
    let mut packet = vec![0u8; MAX_PACKET_BYTES];
    let mut decoded_peak = 0.0f32;
    for block_idx in 0..4u16 {
        let mut pcm = Vec::with_capacity(frame_size * 2);
        for i in 0..frame_size {
            let sample_idx = u32::from(block_idx) * 960 + u32::try_from(i).unwrap_or(0);
            let t = f32::from(u16::try_from(sample_idx % 48_000).unwrap_or(0)) / 48_000.0;
            let val = 0.5 * (TAU * 440.0 * t).sin();
            pcm.push(val);
            pcm.push(val * 0.5);
        }
        let encoded_len = match encoder.encode(&pcm, frame_size, &mut packet) {
            Ok(n) => n,
            Err(err) => panic!("opus encode failed: {err}"),
        };
        let mut out_pcm = Vec::new();
        let frames = match decoder.decode_f32_into(&packet[..encoded_len], &mut out_pcm) {
            Ok(res) => res,
            Err(err) => panic!("opus decode failed: {err}"),
        };
        assert_eq!(frames, frame_size);
        assert_eq!(out_pcm.len(), frame_size * 2);
        for &s in &out_pcm {
            assert!(s.is_finite());
            decoded_peak = decoded_peak.max(s.abs());
        }
    }
    assert!(
        decoded_peak > 0.15,
        "expected real audio energy, got {decoded_peak}"
    );
    assert!(decoder.reset().is_ok());

    let mut scratch = Vec::new();
    let empty = decoder.decode_f32_into(&[], &mut scratch);
    assert!(matches!(empty, Err(AudioCodecError::EmptyOpusPacket)));
    let bad = decoder.decode_f32_into(&[0x03], &mut scratch);
    assert!(matches!(bad, Err(AudioCodecError::OpusDecodeFailed { .. })));
    assert!(matches!(
        OpusStreamDecoder::new(48_000, 3),
        Err(AudioCodecError::InvalidChannelCount { channels: 3 })
    ));
}

#[test]
fn xma2_packet_parser_handles_spanning_skip_and_clean_silence_framing() {
    let mut frame_bits = BitWriter::new();
    let frame_bit_len = 64usize;
    let frame_len_u32 = u32::try_from(frame_bit_len).unwrap_or(0);
    frame_bits.push_bits(frame_len_u32, 15);
    frame_bits.push_bits(0, 25);
    frame_bits.push_bits(0, 24);

    let mut stream = vec![0u8; XMA2_PACKET_BYTES * 3];
    let first_offset_bits = XMA2_PACKET_BITS - XMA2_PACKET_HEADER_BITS - 20;
    let first_offset_u16 = u16::try_from(first_offset_bits).unwrap_or(0);
    write_packet_header(
        &mut stream[0..XMA2_PACKET_BYTES],
        Xma2PacketHeader {
            frame_count: 1,
            first_frame_bit_offset: first_offset_u16,
            metadata: 2,
            packet_skip_count: 1,
        },
    );
    write_packet_header(
        &mut stream[XMA2_PACKET_BYTES * 2..XMA2_PACKET_BYTES * 3],
        Xma2PacketHeader {
            frame_count: 0,
            first_frame_bit_offset: 0,
            metadata: 0,
            packet_skip_count: 0,
        },
    );

    let parsed = parse_xma2_packet_header(&stream[0..XMA2_PACKET_BYTES]);
    assert_eq!(
        parsed,
        Some(Xma2PacketHeader {
            frame_count: 1,
            first_frame_bit_offset: first_offset_u16,
            metadata: 2,
            packet_skip_count: 1,
        })
    );

    let start_in_pkt0 = XMA2_PACKET_HEADER_BITS + first_offset_bits;
    write_bits_into_slice(&mut stream, start_in_pkt0, &frame_bits.bytes, 20);
    let mut tail_writer = BitWriter::new();
    for i in 20..frame_bit_len {
        let bit = (frame_bits.bytes[i / 8] >> (7 - (i % 8))) & 1;
        tail_writer.push_bits(u32::from(bit), 1);
    }
    tail_writer.push_bits(u32::from(XMA2_FRAME_END_SENTINEL), 15);
    write_bits_into_slice(
        &mut stream,
        2 * XMA2_PACKET_BITS + XMA2_PACKET_HEADER_BITS,
        &tail_writer.bytes,
        tail_writer.bit_len,
    );

    let mut extracted = Vec::new();
    let Some(span) = extract_xma2_frame(&stream, start_in_pkt0, &mut extracted) else {
        panic!("expected spanning XMA2 frame");
    };
    assert_eq!(span.bit_len, frame_bit_len);
    assert_eq!(span.next_bit, None);

    let mut decoder = match Xma2StreamDecoder::new(2, 48_000) {
        Ok(dec) => dec,
        Err(err) => panic!("XMA2 decoder init failed: {err}"),
    };
    let pcm = decoder.decode_packets_f32(&stream);
    assert_eq!(pcm.len(), XMA2_FRAME_SAMPLES * 2);
    assert!(pcm.iter().all(|&s| s == 0.0));

    let mut tail_i16 = Vec::new();
    decoder.flush_i16(&mut tail_i16);
    assert_eq!(tail_i16.len(), 256);

    let mut malformed_out = Vec::new();
    decoder.decode_frame_f32(&[0xFF, 0xFF, 0x00], 24, &mut malformed_out);
    assert_eq!(malformed_out.len(), XMA2_FRAME_SAMPLES * 2);
    assert!(malformed_out.iter().all(|&s| s == 0.0));
}
