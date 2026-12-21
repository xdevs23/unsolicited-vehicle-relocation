// SPDX-License-Identifier: MIT

use std::io::Write;

use bcpack::bc1::{QuadTable, Window};
use bcpack::encode::{Fragment, encode_lanes};
use bcpack::format::{Mode, zigzag};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use uvr_runtime_core::{BcPackFormat, DecompressionCodec};

use crate::decompress::{
    BLOCK_STREAM_FLAG_INTERLEAVED, BLOCK_STREAM_FLAG_PLANAR, BLOCK_STREAM_MAGIC,
    BLOCK_STREAM_VERSION,
};
use crate::error::{DecompressErrorKind, XcrdError};

use super::decompress;

use super::len_u32;

pub(super) struct CodecFixtures {
    pub(super) raw_payload: Vec<u8>,
    pub(super) zlib_bytes: Vec<u8>,
    pub(super) tex_blocks: Vec<u8>,
    pub(super) bc_interleaved: Vec<u8>,
    pub(super) bc_planar: Vec<u8>,
}

fn encode_block_tokens(data: &[u8], block_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if pos >= block_size && pos + block_size <= data.len() {
            let mut repeats = 0usize;
            while repeats < 64
                && pos + (repeats + 1) * block_size <= data.len()
                && data[pos + repeats * block_size..pos + (repeats + 1) * block_size]
                    == data[pos - block_size..pos]
            {
                repeats += 1;
            }
            if repeats > 0 {
                out.push(0xC0u8 | u8::try_from(repeats - 1).unwrap_or(63));
                pos += repeats * block_size;
                continue;
            }
        }
        let mut rle = 1usize;
        while rle < 65 && pos + rle < data.len() && data[pos + rle] == data[pos] {
            rle += 1;
        }
        if rle >= 3 {
            out.push(0x40u8 | u8::try_from(rle - 2).unwrap_or(63));
            out.push(data[pos]);
            pos += rle;
            continue;
        }
        let lit_start = pos;
        let mut lit_len = 1usize;
        while lit_len < 64 && pos + lit_len < data.len() {
            if pos + lit_len + 2 < data.len()
                && data[pos + lit_len] == data[pos + lit_len + 1]
                && data[pos + lit_len] == data[pos + lit_len + 2]
            {
                break;
            }
            lit_len += 1;
        }
        out.push(u8::try_from(lit_len - 1).unwrap_or(63));
        out.extend_from_slice(&data[lit_start..lit_start + lit_len]);
        pos += lit_len;
    }
    out
}

fn encode_block_stream(raw: &[u8], block_size: usize, planar: bool) -> Vec<u8> {
    assert_eq!(raw.len() % block_size, 0);
    let block_count = raw.len() / block_size;
    let payload_input = if planar {
        let mut transposed = Vec::with_capacity(raw.len());
        for lane in 0..block_size {
            for block in 0..block_count {
                transposed.push(raw[block * block_size + lane]);
            }
        }
        transposed
    } else {
        raw.to_vec()
    };

    let mut out = Vec::new();
    out.extend_from_slice(&BLOCK_STREAM_MAGIC);
    out.extend_from_slice(&BLOCK_STREAM_VERSION.to_le_bytes());
    out.extend_from_slice(&u16::try_from(block_size).unwrap_or(16).to_le_bytes());
    out.extend_from_slice(&len_u32(block_count).to_le_bytes());
    let flags = if planar {
        BLOCK_STREAM_FLAG_PLANAR
    } else {
        BLOCK_STREAM_FLAG_INTERLEAVED
    };
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&encode_block_tokens(&payload_input, block_size));
    out
}

pub(super) fn build_codec_fixtures() -> CodecFixtures {
    let raw_payload: Vec<u8> = (0..1024u32)
        .map(|i| u8::try_from((i * 37 + 13) & 0xFF).unwrap_or(0))
        .collect();
    let zlib_bytes = zlib_compress_bytes(&raw_payload);
    let mut tex_blocks = Vec::with_capacity(16 * 32);
    for blk in 0..32u8 {
        let base = if blk < 16 { 0x10 } else { 0x20 + (blk % 4) };
        for lane in 0..16u8 {
            tex_blocks.push(base.wrapping_add(lane * 3));
        }
    }
    let bc_interleaved = encode_block_stream(&tex_blocks, 16, false);
    let bc_planar = encode_block_stream(&tex_blocks, 16, true);
    CodecFixtures {
        raw_payload,
        zlib_bytes,
        tex_blocks,
        bc_interleaved,
        bc_planar,
    }
}

#[test]
fn zlib_decompression_handles_sub_page_exact_page_and_multi_page_payloads() {
    let page_size = rustix::param::page_size().max(1);
    let lengths = [
        0usize,
        1,
        (page_size / 3).max(1),
        page_size,
        page_size.saturating_mul(3).saturating_add(137),
    ];

    for len in lengths {
        let payload: Vec<u8> = (0..len)
            .map(|idx| u8::try_from((idx.wrapping_mul(131).wrapping_add(17)) & 0xFF).unwrap_or(0))
            .collect();
        let compressed = zlib_compress_bytes(&payload);
        let decoded = match decompress(&compressed, len, DecompressionCodec::Zlib) {
            Ok(bytes) => bytes,
            Err(err) => panic!("zlib decompress failed for len {len}: {err}"),
        };
        assert_eq!(decoded, payload);
        if len > 0 {
            assert!(matches!(
                decompress(&compressed, len - 1, DecompressionCodec::Zlib),
                Err(XcrdError::OutOfBounds { .. })
            ));
        }
    }
}

fn zlib_compress_bytes(data: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    if let Err(err) = encoder.write_all(data) {
        panic!("zlib write failed: {err}");
    }
    match encoder.finish() {
        Ok(bytes) => bytes,
        Err(err) => panic!("zlib finish failed: {err}"),
    }
}

fn encode_mode_lanes(mode: Mode, lane_symbols: Vec<Vec<u16>>) -> Vec<u8> {
    let frags: Vec<Vec<Fragment>> = lane_symbols
        .into_iter()
        .map(|symbols| {
            vec![Fragment {
                symbols,
                q: 15,
                z: 0,
            }]
        })
        .collect();
    match encode_lanes(mode.alphabet_bits(), &frags) {
        Ok(stream) => stream,
        Err(err) => panic!("bcpack encode failed for {}: {err}", mode.name()),
    }
}

fn build_zero_ref_bcpack_stream(mode: Mode, blocks: usize) -> Vec<u8> {
    let ab = mode.alphabet_bits();
    let syms_per_lane = blocks * mode.symbols_per_block();
    let mut lane_symbols = vec![vec![0u16; syms_per_lane]; ab.len()];
    for (idx, slot) in lane_symbols[2].iter_mut().enumerate() {
        *slot = zigzag(i32::try_from((idx % 7) + 1).unwrap_or(1));
    }
    if mode == Mode::Bc6h {
        for blk in 0..blocks {
            lane_symbols[15][blk * 2] = 10;
            lane_symbols[15][blk * 2 + 1] = 0;
        }
    } else if mode == Mode::Bc7 {
        let Some(code) = bcpack::bc7::Tables::default_table()
            .control
            .iter()
            .position(Option::is_some)
        else {
            panic!("bc7 control table has no valid entries");
        };
        let lo = u16::try_from(code & 31).unwrap_or(0);
        let hi = u16::try_from(code >> 5).unwrap_or(0);
        for blk in 0..blocks {
            lane_symbols[15][blk * 2] = lo;
            lane_symbols[15][blk * 2 + 1] = hi;
        }
    }
    encode_mode_lanes(mode, lane_symbols)
}

#[test]
fn bcpack_bc1_and_bc5_roundtrip_endpoints_and_chained_zlib() {
    let bc1_endpoints: [[u8; 6]; 4] = [
        [3, 7, 5, 11, 13, 9],
        [15, 2, 14, 1, 18, 6],
        [8, 12, 4, 9, 5, 10],
        [2, 1, 3, 4, 6, 5],
    ];
    let mut bc1_lanes = vec![vec![0u16; bc1_endpoints.len()]; Mode::Bc1.alphabet_bits().len()];
    for (blk, ep) in bc1_endpoints.iter().enumerate() {
        for (field, &val) in ep.iter().enumerate() {
            bc1_lanes[2 + field][blk] = zigzag(i32::from(val));
        }
    }
    let bc1_stream = encode_mode_lanes(Mode::Bc1, bc1_lanes);
    let bc1_expected_len = bc1_endpoints.len() * Mode::Bc1.block_bytes();
    let bc1_decoded = match decompress(
        &bc1_stream,
        bc1_expected_len,
        DecompressionCodec::BcPack(BcPackFormat::Bc1),
    ) {
        Ok(bytes) => bytes,
        Err(err) => panic!("bc1 decompress failed: {err}"),
    };
    assert_eq!(bc1_decoded.len(), bc1_expected_len);
    for (blk, &[r0, g0, b0, r1, g1, b1]) in bc1_endpoints.iter().enumerate() {
        let c0 = (u16::from(r0) << 11) | (u16::from(g0) << 5) | u16::from(b0);
        let c1 = (u16::from(r1) << 11) | (u16::from(g1) << 5) | u16::from(b1);
        assert_eq!(&bc1_decoded[blk * 8..blk * 8 + 2], &c0.to_le_bytes());
        assert_eq!(&bc1_decoded[blk * 8 + 2..blk * 8 + 4], &c1.to_le_bytes());
    }

    let bc5_endpoints: [[u8; 4]; 4] = [
        [10, 20, 30, 40],
        [5, 15, 25, 35],
        [1, 2, 3, 4],
        [12, 18, 24, 30],
    ];
    let mut bc5_lanes = vec![vec![0u16; bc5_endpoints.len() * 2]; Mode::Bc5.alphabet_bits().len()];
    for (blk, &[r0, r1, g0, g1]) in bc5_endpoints.iter().enumerate() {
        bc5_lanes[2][blk * 2] = zigzag(i32::from(r0));
        bc5_lanes[2][blk * 2 + 1] = zigzag(i32::from(r1));
        bc5_lanes[3][blk * 2] = zigzag(i32::from(g0));
        bc5_lanes[3][blk * 2 + 1] = zigzag(i32::from(g1));
    }
    let bc5_stream = encode_mode_lanes(Mode::Bc5, bc5_lanes);
    let bc5_expected_len = bc5_endpoints.len() * Mode::Bc5.block_bytes();
    let bc5_decoded = match decompress(
        &bc5_stream,
        bc5_expected_len,
        DecompressionCodec::BcPack(BcPackFormat::Bc5),
    ) {
        Ok(bytes) => bytes,
        Err(err) => panic!("bc5 decompress failed: {err}"),
    };
    assert_eq!(bc5_decoded.len(), bc5_expected_len);
    for (blk, &[r0, r1, g0, g1]) in bc5_endpoints.iter().enumerate() {
        assert_eq!(bc5_decoded[blk * 16], r0 ^ 0x80);
        assert_eq!(bc5_decoded[blk * 16 + 1], r1 ^ 0x80);
        assert_eq!(bc5_decoded[blk * 16 + 8], g0 ^ 0x80);
        assert_eq!(bc5_decoded[blk * 16 + 9], g1 ^ 0x80);
    }

    let chained_input = zlib_compress_bytes(&bc5_stream);
    let chained_codec = DecompressionCodec::ZlibThenBcPack {
        format: BcPackFormat::Bc5,
        intermediate_len: len_u32(bc5_stream.len()),
    };
    let chained_decoded = match decompress(&chained_input, bc5_expected_len, chained_codec) {
        Ok(bytes) => bytes,
        Err(err) => panic!("zlib+bc5 decompress failed: {err}"),
    };
    assert_eq!(chained_decoded, bc5_decoded);
}

#[test]
fn bcpack_all_formats_roundtrip_and_reject_corrupt_or_unaligned_inputs() {
    let window = Window::default_table();
    let quads = QuadTable::default_table();
    let blocks = 4usize;

    for (format, mode) in [
        (BcPackFormat::Bc1, Mode::Bc1),
        (BcPackFormat::Bc3, Mode::Bc3),
        (BcPackFormat::Bc4, Mode::Bc4),
        (BcPackFormat::Bc5, Mode::Bc5),
        (BcPackFormat::Bc6h, Mode::Bc6h),
        (BcPackFormat::Bc7, Mode::Bc7),
    ] {
        let stream = build_zero_ref_bcpack_stream(mode, blocks);
        let expected_len = blocks * mode.block_bytes();
        let codec = DecompressionCodec::BcPack(format);
        let reference = match bcpack::decode_chunk(mode, &stream, blocks, &window, &quads) {
            Ok(chunk) => chunk.blocks,
            Err(err) => panic!("reference decode failed for {format}: {err}"),
        };

        let decoded = match decompress(&stream, expected_len, codec) {
            Ok(bytes) => bytes,
            Err(err) => panic!("decompress failed for {format}: {err}"),
        };
        assert_eq!(decoded, reference);

        let chained_input = zlib_compress_bytes(&stream);
        let chained_codec = DecompressionCodec::ZlibThenBcPack {
            format,
            intermediate_len: len_u32(stream.len()),
        };
        let chained_decoded = match decompress(&chained_input, expected_len, chained_codec) {
            Ok(bytes) => bytes,
            Err(err) => panic!("chained decompress failed for {format}: {err}"),
        };
        assert_eq!(chained_decoded, reference);

        assert_eq!(decompress(&[], 0, codec).ok(), Some(Vec::new()));
        assert!(matches!(
            decompress(&[0u8], 0, codec),
            Err(XcrdError::DecompressionFailed {
                codec: err_codec,
                detail: DecompressErrorKind::SizeMismatch,
            }) if err_codec == codec
        ));
        assert!(matches!(
            decompress(&stream, expected_len - 1, codec),
            Err(XcrdError::DecompressionFailed {
                codec: err_codec,
                detail: DecompressErrorKind::SizeMismatch,
            }) if err_codec == codec
        ));
        assert!(matches!(
            decompress(&stream[..stream.len() / 2], expected_len, codec),
            Err(XcrdError::DecompressionFailed {
                codec: err_codec,
                detail: DecompressErrorKind::TruncatedStream | DecompressErrorKind::IllegalEndState,
            }) if err_codec == codec
        ));
        assert!(matches!(
            decompress(&[0xFFu8; 16], expected_len, codec),
            Err(XcrdError::DecompressionFailed {
                codec: err_codec,
                detail: DecompressErrorKind::InvalidFragmentHeader
                    | DecompressErrorKind::TruncatedStream,
            }) if err_codec == codec
        ));
        assert!(matches!(
            decompress(
                &chained_input,
                expected_len,
                DecompressionCodec::ZlibThenBcPack {
                    format,
                    intermediate_len: len_u32(stream.len() - 1),
                },
            ),
            Err(XcrdError::OutOfBounds { .. })
        ));
        let corrupt_zlib = zlib_compress_bytes(&[0xFFu8; 16]);
        let corrupt_chained_codec = DecompressionCodec::ZlibThenBcPack {
            format,
            intermediate_len: 16,
        };
        assert!(matches!(
            decompress(&corrupt_zlib, expected_len, corrupt_chained_codec),
            Err(XcrdError::DecompressionFailed {
                codec: err_codec,
                detail: DecompressErrorKind::InvalidFragmentHeader
                    | DecompressErrorKind::TruncatedStream,
            }) if err_codec == corrupt_chained_codec
        ));
    }
}

#[test]
fn bcpack_corrupt_truncated_and_adversarial_inputs_fail_without_panicking() {
    let adversarial_inputs: [&[u8]; 8] = [
        &[],
        &[0x00],
        &[0xFF],
        &[0x00; 64],
        &[0xFF; 64],
        &[0x2F, 0xFF, 0xFF, 0xFF, 0x01, 0x02, 0x03, 0x04],
        &[
            0xC0, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ],
        &[
            0x10, 0xFF, 0xFE, 0xFD, 0xFC, 0xFB, 0xFA, 0xF9, 0xF8, 0xF7, 0xF6, 0xF5, 0xF4, 0xF3,
            0xF2, 0xF1,
        ],
    ];
    for (format, block_bytes) in [
        (BcPackFormat::Bc1, 8usize),
        (BcPackFormat::Bc3, 16),
        (BcPackFormat::Bc4, 8),
        (BcPackFormat::Bc5, 16),
        (BcPackFormat::Bc6h, 16),
        (BcPackFormat::Bc7, 16),
    ] {
        let codec = DecompressionCodec::BcPack(format);
        for &payload in &adversarial_inputs {
            for blocks in [1usize, 4] {
                let res = decompress(payload, blocks * block_bytes, codec);
                assert!(
                    matches!(
                        res,
                        Err(XcrdError::DecompressionFailed {
                            codec: err_codec,
                            ..
                        }) if err_codec == codec
                    ),
                    "expected DecompressionFailed for {format} len={} blocks={blocks}, got {res:?}",
                    payload.len()
                );
            }
        }
    }
}

#[test]
fn bcpack_bc1_decodes_independent_known_vector() {
    let known_vector: [u8; 72] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
        0x03, 0x01, 0x01, 0x20, 0x40, 0x20, 0x20, 0x40, 0x20, 0x01, 0x01, 0x00, 0x10, 0x04, 0x04,
        0x00, 0x04, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x02, 0x02, 0x00, 0x11, 0x05,
        0x05, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x03, 0x03, 0x03, 0x03, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02,
    ];
    let decoded = match decompress(
        &known_vector,
        8,
        DecompressionCodec::BcPack(BcPackFormat::Bc1),
    ) {
        Ok(bytes) => bytes,
        Err(err) => panic!("independent BC1 vector failed: {err}"),
    };
    assert_eq!(decoded, [0x00, 0xF8, 0xE0, 0x07, 0xAA, 0xAA, 0xAA, 0xAA]);
    let mut with_trailing = known_vector.to_vec();
    with_trailing.push(0x01);
    assert!(matches!(
        decompress(
            &with_trailing,
            8,
            DecompressionCodec::BcPack(BcPackFormat::Bc1),
        ),
        Err(XcrdError::DecompressionFailed {
            codec: DecompressionCodec::BcPack(BcPackFormat::Bc1),
            detail: DecompressErrorKind::TrailingBytes,
        })
    ));
}
