// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::io::Read;

use flate2::bufread::ZlibDecoder;
use uvr_actor::OnceInit;
use uvr_runtime_core::{BcPackFormat, DecompressionCodec};

use crate::error::{DecompressErrorKind, XcrdError};

pub const BLOCK_STREAM_MAGIC: [u8; 4] = *b"UVRB";
pub const BLOCK_STREAM_VERSION: u16 = 1;
pub const BLOCK_STREAM_HEADER_LEN: usize = 16;
pub const BLOCK_STREAM_FLAG_INTERLEAVED: u32 = 0;
pub const BLOCK_STREAM_FLAG_PLANAR: u32 = 1;

const TAG_MASK: u8 = 0xC0;
const TAG_LITERAL: u8 = 0x00;
const TAG_RLE: u8 = 0x40;
const TAG_BACKREF: u8 = 0x80;
const TAG_BLOCK_REPEAT: u8 = 0xC0;
const TAG_LEN_MASK: u8 = 0x3F;

fn block_err(detail: DecompressErrorKind) -> XcrdError {
    XcrdError::DecompressionFailed {
        codec: DecompressionCodec::BlockCompressed,
        detail,
    }
}

fn decompress_raw(input: &[u8], expected_len: usize) -> Result<Vec<u8>, XcrdError> {
    if input.len() != expected_len {
        return Err(XcrdError::OutOfBounds {
            expected: expected_len,
            actual: input.len(),
        });
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len)
        .map_err(|source| XcrdError::AllocationCapacity { source })?;
    out.extend_from_slice(input);
    Ok(out)
}

fn decompress_zlib(input: &[u8], expected_len: usize) -> Result<Vec<u8>, XcrdError> {
    let mut decoder = ZlibDecoder::new(input);
    let mut out = Vec::new();
    let page_size = rustix::param::page_size().max(1);
    let chunk_len = if expected_len == 0 {
        1
    } else {
        expected_len.min(page_size)
    };
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(chunk_len)
        .map_err(|source| XcrdError::AllocationCapacity { source })?;
    chunk.resize(chunk_len, 0);
    loop {
        let read_len = decoder
            .read(&mut chunk)
            .map_err(|source| XcrdError::ZlibDecode { source })?;
        if read_len == 0 {
            break;
        }
        let next_total = out
            .len()
            .checked_add(read_len)
            .ok_or(XcrdError::OutOfBounds {
                expected: expected_len,
                actual: usize::MAX,
            })?;
        if next_total > expected_len {
            return Err(XcrdError::OutOfBounds {
                expected: expected_len,
                actual: next_total,
            });
        }
        out.try_reserve(read_len)
            .map_err(|source| XcrdError::AllocationCapacity { source })?;
        out.extend_from_slice(&chunk[..read_len]);
    }
    if out.len() != expected_len {
        return Err(XcrdError::OutOfBounds {
            expected: expected_len,
            actual: out.len(),
        });
    }
    let consumed = usize::try_from(decoder.total_in()).unwrap_or(usize::MAX);
    if consumed != input.len() || !decoder.into_inner().is_empty() {
        return Err(XcrdError::DecompressionFailed {
            codec: DecompressionCodec::Zlib,
            detail: DecompressErrorKind::TrailingBytes,
        });
    }
    Ok(out)
}

fn decode_block_tokens(
    stream: &[u8],
    block_size: usize,
    expected_len: usize,
) -> Result<Vec<u8>, XcrdError> {
    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos < stream.len() {
        let tag = stream[pos];
        pos += 1;
        let payload = usize::from(tag & TAG_LEN_MASK);

        match tag & TAG_MASK {
            TAG_LITERAL => {
                let count = payload + 1;
                let end = pos
                    .checked_add(count)
                    .ok_or_else(|| block_err(DecompressErrorKind::CorruptStream))?;
                let slice = stream
                    .get(pos..end)
                    .ok_or_else(|| block_err(DecompressErrorKind::CorruptStream))?;
                if out.len().saturating_add(count) > expected_len {
                    return Err(block_err(DecompressErrorKind::OutputOverflow));
                }
                out.try_reserve(count)
                    .map_err(|source| XcrdError::AllocationCapacity { source })?;
                out.extend_from_slice(slice);
                pos = end;
            }
            TAG_RLE => {
                let count = payload + 2;
                let &byte = stream
                    .get(pos)
                    .ok_or_else(|| block_err(DecompressErrorKind::CorruptStream))?;
                pos += 1;
                if out.len().saturating_add(count) > expected_len {
                    return Err(block_err(DecompressErrorKind::OutputOverflow));
                }
                out.try_reserve(count)
                    .map_err(|source| XcrdError::AllocationCapacity { source })?;
                out.resize(out.len() + count, byte);
            }
            TAG_BACKREF => {
                let count = payload + 3;
                let dist_bytes = stream
                    .get(pos..pos + 2)
                    .ok_or_else(|| block_err(DecompressErrorKind::CorruptStream))?;
                let distance = usize::from(u16::from_le_bytes([dist_bytes[0], dist_bytes[1]]));
                pos += 2;
                if distance == 0 || distance > out.len() {
                    return Err(block_err(DecompressErrorKind::InvalidBackReference));
                }
                if out.len().saturating_add(count) > expected_len {
                    return Err(block_err(DecompressErrorKind::OutputOverflow));
                }
                out.try_reserve(count)
                    .map_err(|source| XcrdError::AllocationCapacity { source })?;
                for _ in 0..count {
                    let src_idx = out.len() - distance;
                    let byte = out[src_idx];
                    out.push(byte);
                }
            }
            TAG_BLOCK_REPEAT => {
                let repeats = payload + 1;
                if out.len() < block_size {
                    return Err(block_err(DecompressErrorKind::InvalidBackReference));
                }
                let total_bytes = repeats
                    .checked_mul(block_size)
                    .ok_or_else(|| block_err(DecompressErrorKind::OutputOverflow))?;
                if out.len().saturating_add(total_bytes) > expected_len {
                    return Err(block_err(DecompressErrorKind::OutputOverflow));
                }
                let start = out.len() - block_size;
                out.try_reserve(total_bytes)
                    .map_err(|source| XcrdError::AllocationCapacity { source })?;
                for _ in 0..repeats {
                    for lane in 0..block_size {
                        let byte = out[start + lane];
                        out.push(byte);
                    }
                }
            }
            _ => return Err(block_err(DecompressErrorKind::CorruptStream)),
        }
    }

    if out.len() != expected_len {
        return Err(block_err(DecompressErrorKind::SizeMismatch));
    }
    Ok(out)
}

fn deinterleave_planar(
    planar: &[u8],
    block_size: usize,
    block_count: usize,
) -> Result<Vec<u8>, XcrdError> {
    let total = block_size
        .checked_mul(block_count)
        .ok_or_else(|| block_err(DecompressErrorKind::OutputOverflow))?;
    if planar.len() != total {
        return Err(block_err(DecompressErrorKind::SizeMismatch));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|source| XcrdError::AllocationCapacity { source })?;
    for block_idx in 0..block_count {
        for lane in 0..block_size {
            out.push(planar[lane * block_count + block_idx]);
        }
    }
    Ok(out)
}

fn decompress_block_compressed(input: &[u8], expected_len: usize) -> Result<Vec<u8>, XcrdError> {
    if input.len() < BLOCK_STREAM_HEADER_LEN {
        return Err(block_err(DecompressErrorKind::TruncatedHeader));
    }
    if input[0..4] != BLOCK_STREAM_MAGIC {
        return Err(block_err(DecompressErrorKind::InvalidMagic));
    }
    let version = u16::from_le_bytes([input[4], input[5]]);
    if version != BLOCK_STREAM_VERSION {
        return Err(block_err(DecompressErrorKind::UnsupportedVersion));
    }
    let block_size = usize::from(u16::from_le_bytes([input[6], input[7]]));
    if block_size != 8 && block_size != 16 {
        return Err(block_err(DecompressErrorKind::InvalidBlockSize));
    }
    let block_count = usize::try_from(u32::from_le_bytes([
        input[8], input[9], input[10], input[11],
    ]))
    .map_err(|_| block_err(DecompressErrorKind::OutputOverflow))?;
    let flags = u32::from_le_bytes([input[12], input[13], input[14], input[15]]);
    let header_len = block_size
        .checked_mul(block_count)
        .ok_or_else(|| block_err(DecompressErrorKind::OutputOverflow))?;
    if header_len != expected_len {
        return Err(block_err(DecompressErrorKind::SizeMismatch));
    }

    let payload = &input[BLOCK_STREAM_HEADER_LEN..];
    match flags {
        BLOCK_STREAM_FLAG_INTERLEAVED => decode_block_tokens(payload, block_size, expected_len),
        BLOCK_STREAM_FLAG_PLANAR => {
            let planar = decode_block_tokens(payload, block_size, expected_len)?;
            deinterleave_planar(&planar, block_size, block_count)
        }
        _ => Err(block_err(DecompressErrorKind::UnsupportedFlags)),
    }
}

struct Bc1Tables {
    window: bcpack::bc1::Window,
    quads: bcpack::bc1::QuadTable,
}

impl Bc1Tables {
    fn build() -> Self {
        Self {
            window: bcpack::bc1::Window::default_table(),
            quads: bcpack::bc1::QuadTable::default_table(),
        }
    }
}

static BC1_TABLES: OnceInit<Bc1Tables> = OnceInit::new();

fn bc1_tables() -> &'static Bc1Tables {
    BC1_TABLES.get_or_init(Bc1Tables::build)
}

const fn bcpack_mode(format: BcPackFormat) -> bcpack::format::Mode {
    match format {
        BcPackFormat::Bc1 => bcpack::format::Mode::Bc1,
        BcPackFormat::Bc3 => bcpack::format::Mode::Bc3,
        BcPackFormat::Bc4 => bcpack::format::Mode::Bc4,
        BcPackFormat::Bc5 => bcpack::format::Mode::Bc5,
        BcPackFormat::Bc6h => bcpack::format::Mode::Bc6h,
        BcPackFormat::Bc7 => bcpack::format::Mode::Bc7,
    }
}

const fn map_bcpack_error(err: &bcpack::rans::DecodeError) -> DecompressErrorKind {
    match err {
        bcpack::rans::DecodeError::BadHeader { .. } => DecompressErrorKind::InvalidFragmentHeader,
        bcpack::rans::DecodeError::NoProgress { .. } => DecompressErrorKind::TruncatedStream,
        bcpack::rans::DecodeError::CycleLimit => DecompressErrorKind::CycleLimitExceeded,
        bcpack::rans::DecodeError::IllegalEndState { .. } => DecompressErrorKind::IllegalEndState,
        bcpack::rans::DecodeError::TrailingData { .. } => DecompressErrorKind::TrailingBytes,
        bcpack::rans::DecodeError::Invalid(_) => DecompressErrorKind::CorruptStream,
    }
}

fn decompress_bcpack(
    input: &[u8],
    expected_len: usize,
    format: BcPackFormat,
    codec: DecompressionCodec,
) -> Result<Vec<u8>, XcrdError> {
    let mode = bcpack_mode(format);
    let block_bytes = mode.block_bytes();
    if !expected_len.is_multiple_of(block_bytes) {
        return Err(XcrdError::DecompressionFailed {
            codec,
            detail: DecompressErrorKind::SizeMismatch,
        });
    }
    if expected_len == 0 {
        return if input.is_empty() {
            Ok(Vec::new())
        } else {
            Err(XcrdError::DecompressionFailed {
                codec,
                detail: DecompressErrorKind::SizeMismatch,
            })
        };
    }
    let blocks = expected_len / block_bytes;
    let tables = bc1_tables();
    let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        bcpack::decode_chunk(mode, input, blocks, &tables.window, &tables.quads)
    }))
    .map_err(|_| XcrdError::DecompressionFailed {
        codec,
        detail: DecompressErrorKind::DecoderPanicked,
    })?
    .map_err(|err| XcrdError::DecompressionFailed {
        codec,
        detail: map_bcpack_error(&err),
    })?;
    if decoded.blocks.len() != expected_len {
        return Err(XcrdError::DecompressionFailed {
            codec,
            detail: DecompressErrorKind::SizeMismatch,
        });
    }
    Ok(decoded.blocks)
}

pub(crate) fn decompress(
    input: &[u8],
    expected_uncompressed_len: usize,
    codec: DecompressionCodec,
) -> Result<Vec<u8>, XcrdError> {
    match codec {
        DecompressionCodec::None => decompress_raw(input, expected_uncompressed_len),
        DecompressionCodec::Zlib => decompress_zlib(input, expected_uncompressed_len),
        DecompressionCodec::BlockCompressed => {
            decompress_block_compressed(input, expected_uncompressed_len)
        }
        DecompressionCodec::BcPack(format) => {
            decompress_bcpack(input, expected_uncompressed_len, format, codec)
        }
        DecompressionCodec::ZlibThenBcPack {
            format,
            intermediate_len,
        } => {
            let inter_len =
                usize::try_from(intermediate_len).map_err(|_| XcrdError::DecompressionFailed {
                    codec,
                    detail: DecompressErrorKind::OutputOverflow,
                })?;
            let intermediate = decompress_zlib(input, inter_len)?;
            decompress_bcpack(&intermediate, expected_uncompressed_len, format, codec)
        }
    }
}
