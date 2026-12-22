// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;

use crate::model::{
    AdaptiveProfileModel, ContextEntry, ContextKey, MAX_LEAD_NS, MAX_STALL_NS, PROB_SCALE,
    SuccessorStats, Token, effective_weight_fp,
};

const PROFILE_MAGIC: [u8; 4] = *b"UVRP";
const PROFILE_FORMAT_VERSION: u32 = 2;
const ENDIANNESS_MARKER: u32 = 0x0102_0304;
const CHECKSUM_LEN: usize = blake3::OUT_LEN;
const HEADER_LEN: usize = 4 + 4 + 4 + 32 + 1 + 4;

const CTX_TAG_ORDER1: u8 = 0;
const CTX_TAG_ORDER2: u8 = 1;
const CTX_TAG_PHASE: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileCodecError {
    Truncated,
    ChecksumMismatch,
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidEndianness(u32),
    TitleKeyMismatch,
    MalformedPayload(&'static str),
    LengthOverflow,
}

impl fmt::Display for ProfileCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("truncated profile payload"),
            Self::ChecksumMismatch => f.write_str("profile checksum mismatch"),
            Self::InvalidMagic => f.write_str("invalid profile magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported profile format version {v}"),
            Self::InvalidEndianness(marker) => {
                write!(f, "invalid profile endianness marker 0x{marker:08x}")
            }
            Self::TitleKeyMismatch => f.write_str("profile title key mismatch"),
            Self::MalformedPayload(detail) => write!(f, "malformed profile payload: {detail}"),
            Self::LengthOverflow => f.write_str("profile section length overflow"),
        }
    }
}

impl Error for ProfileCodecError {}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], ProfileCodecError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(ProfileCodecError::Truncated)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(ProfileCodecError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ProfileCodecError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, ProfileCodecError> {
        let arr: [u8; 2] = self
            .read_exact(2)?
            .try_into()
            .map_err(|_| ProfileCodecError::Truncated)?;
        Ok(u16::from_le_bytes(arr))
    }

    fn read_u32(&mut self) -> Result<u32, ProfileCodecError> {
        let arr: [u8; 4] = self
            .read_exact(4)?
            .try_into()
            .map_err(|_| ProfileCodecError::Truncated)?;
        Ok(u32::from_le_bytes(arr))
    }

    fn read_u64(&mut self) -> Result<u64, ProfileCodecError> {
        let arr: [u8; 8] = self
            .read_exact(8)?
            .try_into()
            .map_err(|_| ProfileCodecError::Truncated)?;
        Ok(u64::from_le_bytes(arr))
    }

    fn read_count(&mut self, min_item_bytes: usize) -> Result<usize, ProfileCodecError> {
        let raw = self.read_u32()?;
        let count = usize::try_from(raw).map_err(|_| ProfileCodecError::LengthOverflow)?;
        let needed = count
            .checked_mul(min_item_bytes)
            .ok_or(ProfileCodecError::Truncated)?;
        if needed > self.remaining() {
            return Err(ProfileCodecError::Truncated);
        }
        Ok(count)
    }
}

fn len_u32(len: usize) -> Result<u32, ProfileCodecError> {
    u32::try_from(len).map_err(|_| ProfileCodecError::LengthOverflow)
}

pub fn encode_profile(model: &AdaptiveProfileModel) -> Result<Vec<u8>, ProfileCodecError> {
    let mut buf = Vec::with_capacity(model.estimated_bytes().max(HEADER_LEN + CHECKSUM_LEN));
    buf.extend_from_slice(&PROFILE_MAGIC);
    buf.extend_from_slice(&PROFILE_FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&ENDIANNESS_MARKER.to_le_bytes());
    buf.extend_from_slice(&model.title_key());
    if let Some(prec_fp) = model.measured_precision_fp() {
        buf.push(1);
        buf.extend_from_slice(&prec_fp.to_le_bytes());
    } else {
        buf.push(0);
        buf.extend_from_slice(&PROB_SCALE.to_le_bytes());
    }

    let streams = model.streams();
    buf.extend_from_slice(&len_u32(streams.len())?.to_le_bytes());
    for (idx, (name, locator_version)) in streams.iter().enumerate() {
        let stream_id = u16::try_from(idx).map_err(|_| ProfileCodecError::LengthOverflow)?;
        buf.extend_from_slice(&stream_id.to_le_bytes());
        buf.extend_from_slice(&locator_version.to_le_bytes());
        buf.extend_from_slice(&len_u32(name.len())?.to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
    }

    let mut locators: Vec<(Token, &[u8])> = model
        .locators()
        .iter()
        .map(|(&tok, bytes)| (tok, bytes.as_ref()))
        .collect();
    locators.sort_by_key(|(tok, _)| *tok);
    buf.extend_from_slice(&len_u32(locators.len())?.to_le_bytes());
    for (tok, bytes) in locators {
        buf.extend_from_slice(&tok.stream_id.to_le_bytes());
        buf.extend_from_slice(&tok.key.to_le_bytes());
        buf.extend_from_slice(&len_u32(bytes.len())?.to_le_bytes());
        buf.extend_from_slice(bytes);
    }

    let mut transitions: Vec<(ContextKey, &ContextEntry)> = model
        .transitions()
        .iter()
        .filter(|(_, entry)| !entry.successors.is_empty())
        .map(|(&ctx, entry)| (ctx, entry))
        .collect();
    transitions.sort_by_key(|(ctx, _)| *ctx);
    buf.extend_from_slice(&len_u32(transitions.len())?.to_le_bytes());
    for (ctx, entry) in transitions {
        match ctx {
            ContextKey::Order1(tok) => {
                buf.push(CTX_TAG_ORDER1);
                buf.extend_from_slice(&tok.stream_id.to_le_bytes());
                buf.extend_from_slice(&tok.key.to_le_bytes());
            }
            ContextKey::Order2(hash) => {
                buf.push(CTX_TAG_ORDER2);
                buf.extend_from_slice(&hash.to_le_bytes());
            }
            ContextKey::Phase(key) => {
                buf.push(CTX_TAG_PHASE);
                buf.extend_from_slice(&key.to_le_bytes());
            }
        }
        buf.extend_from_slice(&entry.visits.to_le_bytes());
        buf.extend_from_slice(&entry.last_seen_step.to_le_bytes());

        let mut succs: Vec<(Token, &SuccessorStats)> =
            entry.successors.iter().map(|(&t, s)| (t, s)).collect();
        succs.sort_by_key(|(tok, _)| *tok);
        buf.extend_from_slice(&len_u32(succs.len())?.to_le_bytes());
        for (tok, succ) in succs {
            let eff_w = effective_weight_fp(entry.visits, succ);
            buf.extend_from_slice(&tok.stream_id.to_le_bytes());
            buf.extend_from_slice(&tok.key.to_le_bytes());
            buf.extend_from_slice(&eff_w.to_le_bytes());
            buf.extend_from_slice(&succ.lead_ns_ema.min(MAX_LEAD_NS).to_le_bytes());
            buf.extend_from_slice(&succ.stall_ns_ema.min(MAX_STALL_NS).to_le_bytes());
            buf.extend_from_slice(&entry.visits.to_le_bytes());
        }
    }

    let checksum = blake3::hash(&buf);
    buf.extend_from_slice(checksum.as_bytes());
    Ok(buf)
}

fn decode_streams(r: &mut Reader<'_>) -> Result<Vec<(String, u16)>, ProfileCodecError> {
    let stream_count = r.read_count(8)?;
    let mut streams = Vec::with_capacity(stream_count);
    let mut seen_names = HashSet::with_capacity(stream_count);
    for expected_id in 0..stream_count {
        let stream_id = r.read_u16()?;
        if usize::from(stream_id) != expected_id {
            return Err(ProfileCodecError::MalformedPayload(
                "non-contiguous stream id",
            ));
        }
        let locator_version = r.read_u16()?;
        let name_len = r.read_count(1)?;
        let name_bytes = r.read_exact(name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| ProfileCodecError::MalformedPayload("invalid stream utf8"))?;
        if name.is_empty() {
            return Err(ProfileCodecError::MalformedPayload("empty stream name"));
        }
        if !seen_names.insert(name) {
            return Err(ProfileCodecError::MalformedPayload("duplicate stream name"));
        }
        streams.push((name.to_owned(), locator_version));
    }
    Ok(streams)
}

fn decode_locators(
    r: &mut Reader<'_>,
    stream_count: usize,
) -> Result<HashMap<Token, Box<[u8]>>, ProfileCodecError> {
    let locator_count = r.read_count(14)?;
    let mut locators = HashMap::with_capacity(locator_count);
    for _ in 0..locator_count {
        let stream_id = r.read_u16()?;
        if usize::from(stream_id) >= stream_count {
            return Err(ProfileCodecError::MalformedPayload(
                "locator stream id out of range",
            ));
        }
        let key = r.read_u64()?;
        let len = r.read_count(1)?;
        let slice = r.read_exact(len)?;
        let tok = Token { stream_id, key };
        if locators.contains_key(&tok) {
            return Err(ProfileCodecError::MalformedPayload(
                "duplicate locator token",
            ));
        }
        drop(locators.insert(tok, slice.to_vec().into_boxed_slice()));
    }
    Ok(locators)
}

fn decode_transitions(
    r: &mut Reader<'_>,
    stream_count: usize,
) -> Result<HashMap<ContextKey, ContextEntry>, ProfileCodecError> {
    let ctx_count = r.read_count(25)?;
    let mut transitions = HashMap::with_capacity(ctx_count);
    for _ in 0..ctx_count {
        let tag = r.read_u8()?;
        let ctx = match tag {
            CTX_TAG_ORDER1 => {
                let stream_id = r.read_u16()?;
                if usize::from(stream_id) >= stream_count {
                    return Err(ProfileCodecError::MalformedPayload(
                        "order1 stream id out of range",
                    ));
                }
                let key = r.read_u64()?;
                ContextKey::Order1(Token { stream_id, key })
            }
            CTX_TAG_ORDER2 => ContextKey::Order2(r.read_u64()?),
            CTX_TAG_PHASE => ContextKey::Phase(r.read_u64()?),
            _ => return Err(ProfileCodecError::MalformedPayload("unknown context tag")),
        };
        if transitions.contains_key(&ctx) {
            return Err(ProfileCodecError::MalformedPayload("duplicate context key"));
        }
        let visits = r.read_u32()?;
        let last_seen_step = r.read_u64()?;
        let succ_count = r.read_count(34)?;
        let mut successors = HashMap::with_capacity(succ_count);
        for _ in 0..succ_count {
            let stream_id = r.read_u16()?;
            if usize::from(stream_id) >= stream_count {
                return Err(ProfileCodecError::MalformedPayload(
                    "successor stream id out of range",
                ));
            }
            let key = r.read_u64()?;
            let w_fp = r.read_u32()?;
            if w_fp > PROB_SCALE {
                return Err(ProfileCodecError::MalformedPayload(
                    "successor weight out of range",
                ));
            }
            let lead_ns_ema = r.read_u64()?;
            if lead_ns_ema > MAX_LEAD_NS {
                return Err(ProfileCodecError::MalformedPayload(
                    "successor lead_ns_ema out of range",
                ));
            }
            let stall_ns_ema = r.read_u64()?;
            if stall_ns_ema > MAX_STALL_NS {
                return Err(ProfileCodecError::MalformedPayload(
                    "successor stall_ns_ema out of range",
                ));
            }
            let last_ctx_visit = r.read_u32()?;
            let token = Token { stream_id, key };
            if successors.contains_key(&token) {
                return Err(ProfileCodecError::MalformedPayload(
                    "duplicate successor token",
                ));
            }
            successors.extend([(
                token,
                SuccessorStats {
                    w_fp,
                    lead_ns_ema,
                    stall_ns_ema,
                    last_ctx_visit,
                },
            )]);
        }
        drop(transitions.insert(
            ctx,
            ContextEntry {
                visits,
                last_seen_step,
                successors,
            },
        ));
    }
    Ok(transitions)
}

pub fn decode_profile(
    expected_title_key: [u8; 32],
    raw: &[u8],
) -> Result<AdaptiveProfileModel, ProfileCodecError> {
    let content_len = raw
        .len()
        .checked_sub(CHECKSUM_LEN)
        .ok_or(ProfileCodecError::Truncated)?;
    if content_len < HEADER_LEN {
        return Err(ProfileCodecError::Truncated);
    }
    let (content, trailing_checksum) = raw.split_at(content_len);
    if blake3::hash(content).as_bytes() != trailing_checksum {
        return Err(ProfileCodecError::ChecksumMismatch);
    }

    let mut r = Reader::new(content);
    let magic = r.read_exact(4)?;
    if magic != PROFILE_MAGIC {
        return Err(ProfileCodecError::InvalidMagic);
    }
    let version = r.read_u32()?;
    if version != PROFILE_FORMAT_VERSION {
        return Err(ProfileCodecError::UnsupportedVersion(version));
    }
    let endianness = r.read_u32()?;
    if endianness != ENDIANNESS_MARKER {
        return Err(ProfileCodecError::InvalidEndianness(endianness));
    }
    let title_key: [u8; 32] = r
        .read_exact(32)?
        .try_into()
        .map_err(|_| ProfileCodecError::Truncated)?;
    if title_key != expected_title_key {
        return Err(ProfileCodecError::TitleKeyMismatch);
    }
    let has_precision = r.read_u8()?;
    let precision_fp = r.read_u32()?;
    if precision_fp > PROB_SCALE {
        return Err(ProfileCodecError::MalformedPayload(
            "precision out of range",
        ));
    }
    let prior_precision_fp = match has_precision {
        0 => None,
        1 => Some(precision_fp),
        _ => {
            return Err(ProfileCodecError::MalformedPayload(
                "invalid precision flag",
            ));
        }
    };

    let streams = decode_streams(&mut r)?;
    let locators = decode_locators(&mut r, streams.len())?;
    let transitions = decode_transitions(&mut r, streams.len())?;
    if r.remaining() != 0 {
        return Err(ProfileCodecError::MalformedPayload("trailing bytes"));
    }

    Ok(AdaptiveProfileModel::from_persisted(
        title_key,
        prior_precision_fp,
        streams,
        locators,
        transitions,
    ))
}
