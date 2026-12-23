// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ContainerErrorKind, DecodedContainer, ResourceBinding, ShaderError, ShaderStage,
};

use crate::console_container::{decode_console_dxil, estimate_console_dxil_bytecode_bytes};
use crate::io::{XDAT_MAGIC, invalid, read_u32};
use crate::psv0::{decode_isg1, decode_psv0};
use crate::rts0::decode_rts0_bindings;
use crate::xdat::{decode_xdat, estimate_xdat_bytecode_bytes};

const DXBC_MAGIC: &[u8; 4] = b"DXBC";
const BINP_FOURCC: &[u8; 4] = b"BINP";
const G10B_FOURCC: &[u8; 4] = b"G10B";
const DXIL_FOURCC: &[u8; 4] = b"DXIL";
const PSV0_FOURCC: &[u8; 4] = b"PSV0";
const ISG1_FOURCC: &[u8; 4] = b"ISG1";
const RTS0_FOURCC: &[u8; 4] = b"RTS0";

const MD5_K: [u32; 64] = [
    0xD76A_A478,
    0xE8C7_B756,
    0x2420_70DB,
    0xC1BD_CEEE,
    0xF57C_0FAF,
    0x4787_C62A,
    0xA830_4613,
    0xFD46_9501,
    0x6980_98D8,
    0x8B44_F7AF,
    0xFFFF_5BB1,
    0x895C_D7BE,
    0x6B90_1122,
    0xFD98_7193,
    0xA679_438E,
    0x49B4_0821,
    0xF61E_2562,
    0xC040_B340,
    0x265E_5A51,
    0xE9B6_C7AA,
    0xD62F_105D,
    0x0244_1453,
    0xD8A1_E681,
    0xE7D3_FBC8,
    0x21E1_CDE6,
    0xC337_07D6,
    0xF4D5_0D87,
    0x455A_14ED,
    0xA9E3_E905,
    0xFCEF_A3F8,
    0x676F_02D9,
    0x8D2A_4C8A,
    0xFFFA_3942,
    0x8771_F681,
    0x6D9D_6122,
    0xFDE5_380C,
    0xA4BE_EA44,
    0x4BDE_CFA9,
    0xF6BB_4B60,
    0xBEBF_BC70,
    0x289B_7EC6,
    0xEAA1_27FA,
    0xD4EF_3085,
    0x0488_1D05,
    0xD9D4_D039,
    0xE6DB_99E5,
    0x1FA2_7CF8,
    0xC4AC_5665,
    0xF429_2244,
    0x432A_FF97,
    0xAB94_23A7,
    0xFC93_A039,
    0x655B_59C3,
    0x8F0C_CC92,
    0xFFEF_F47D,
    0x8584_5DD1,
    0x6FA8_7E4F,
    0xFE2C_E6E0,
    0xA301_4314,
    0x4E08_11A1,
    0xF753_7E82,
    0xBD3A_F235,
    0x2AD7_D2BB,
    0xEB86_D391,
];

const MD5_SHIFTS: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

fn md5_compress(state: &mut [u32; 4], block: &[u8; 64]) {
    let mut words = [0u32; 16];
    for (idx, word) in words.iter_mut().enumerate() {
        let base = idx * 4;
        *word = u32::from_le_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ]);
    }
    let mut acc_a = state[0];
    let mut acc_b = state[1];
    let mut acc_c = state[2];
    let mut acc_d = state[3];
    for round in 0..64 {
        let (mix_val, word_idx) = match round {
            0..=15 => ((acc_b & acc_c) | (!acc_b & acc_d), round),
            16..=31 => ((acc_d & acc_b) | (!acc_d & acc_c), (5 * round + 1) % 16),
            32..=47 => (acc_b ^ acc_c ^ acc_d, (3 * round + 5) % 16),
            _ => (acc_c ^ (acc_b | !acc_d), (7 * round) % 16),
        };
        let temp = acc_d;
        acc_d = acc_c;
        acc_c = acc_b;
        let sum = acc_a
            .wrapping_add(mix_val)
            .wrapping_add(MD5_K[round])
            .wrapping_add(words[word_idx]);
        acc_b = acc_b.wrapping_add(sum.rotate_left(MD5_SHIFTS[round]));
        acc_a = temp;
    }
    state[0] = state[0].wrapping_add(acc_a);
    state[1] = state[1].wrapping_add(acc_b);
    state[2] = state[2].wrapping_add(acc_c);
    state[3] = state[3].wrapping_add(acc_d);
}

pub fn compute_dxbc_digest(body: &[u8]) -> Result<[u8; 16], ShaderError> {
    let byte_len =
        u32::try_from(body.len()).map_err(|_| invalid(24, ContainerErrorKind::MalformedHeader))?;
    let bit_len = byte_len
        .checked_mul(8)
        .ok_or_else(|| invalid(24, ContainerErrorKind::MalformedHeader))?;
    let dxbc_len_hi = (bit_len >> 2) | 1;

    let mut state = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476];
    let (chunks, rem) = body.as_chunks::<64>();
    for block in chunks {
        md5_compress(&mut state, block);
    }

    let mut block = [0u8; 64];
    if rem.len() >= 56 {
        block[..rem.len()].copy_from_slice(rem);
        block[rem.len()] = 0x80;
        md5_compress(&mut state, &block);
        let mut final_block = [0u8; 64];
        final_block[0..4].copy_from_slice(&bit_len.to_le_bytes());
        final_block[60..64].copy_from_slice(&dxbc_len_hi.to_le_bytes());
        md5_compress(&mut state, &final_block);
    } else {
        block[0..4].copy_from_slice(&bit_len.to_le_bytes());
        block[4..4 + rem.len()].copy_from_slice(rem);
        block[4 + rem.len()] = 0x80;
        block[60..64].copy_from_slice(&dxbc_len_hi.to_le_bytes());
        md5_compress(&mut state, &block);
    }

    let mut digest = [0u8; 16];
    for (idx, word) in state.iter().enumerate() {
        digest[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    Ok(digest)
}

fn copy_bytecode_checked(slice: &[u8], offset: usize) -> Result<Vec<u8>, ShaderError> {
    if !slice.len().is_multiple_of(4) {
        return Err(invalid(offset, ContainerErrorKind::MalformedHeader));
    }
    Ok(slice.to_vec())
}

fn merge_bindings(
    primary: &mut Vec<ResourceBinding>,
    extra: Vec<ResourceBinding>,
    offset: usize,
) -> Result<(), ShaderError> {
    for binding in extra {
        if let Some(existing) = primary.iter().find(|existing| {
            existing.set == binding.set
                && existing.binding == binding.binding
                && existing.kind == binding.kind
        }) {
            if existing.count != binding.count {
                return Err(invalid(offset, ContainerErrorKind::InvalidMetadata));
            }
            continue;
        }
        primary.push(binding);
    }
    Ok(())
}

struct ScannedChunks<'a> {
    xdat: Option<(DecodedContainer, usize)>,
    raw_isa: Option<(Vec<u8>, usize)>,
    dxil: Option<(&'a [u8], usize)>,
    psv0: Option<(&'a [u8], usize)>,
    isg1: Option<(&'a [u8], usize)>,
    rts0: Option<(&'a [u8], usize)>,
}

fn scan_dxbc_chunks(
    container: &[u8],
    chunk_count: usize,
    table_end: usize,
    content_digest: [u8; 32],
) -> Result<ScannedChunks<'_>, ShaderError> {
    let total_size = container.len();
    let mut result = ScannedChunks {
        xdat: None,
        raw_isa: None,
        dxil: None,
        psv0: None,
        isg1: None,
        rts0: None,
    };
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(chunk_count);

    for idx in 0..chunk_count {
        let entry_pos = 32 + idx * 4;
        let chunk_offset = usize::try_from(read_u32(container, entry_pos, 0)?)
            .map_err(|_| invalid(entry_pos, ContainerErrorKind::MalformedHeader))?;
        if chunk_offset < table_end || !chunk_offset.is_multiple_of(4) {
            return Err(invalid(entry_pos, ContainerErrorKind::MalformedHeader));
        }
        let header_end = chunk_offset
            .checked_add(8)
            .ok_or_else(|| invalid(chunk_offset, ContainerErrorKind::MalformedHeader))?;
        if header_end > total_size {
            return Err(invalid(chunk_offset, ContainerErrorKind::TruncatedHeader));
        }
        let chunk_len = usize::try_from(read_u32(container, chunk_offset + 4, 0)?)
            .map_err(|_| invalid(chunk_offset + 4, ContainerErrorKind::MalformedHeader))?;
        let chunk_end = header_end
            .checked_add(chunk_len)
            .ok_or_else(|| invalid(chunk_offset + 4, ContainerErrorKind::MalformedHeader))?;
        if chunk_end > total_size {
            return Err(invalid(
                chunk_offset + 4,
                ContainerErrorKind::TruncatedHeader,
            ));
        }
        ranges.push((chunk_offset, chunk_end));

        let fourcc = &container[chunk_offset..chunk_offset + 4];
        let payload = &container[header_end..chunk_end];
        if fourcc == XDAT_MAGIC {
            if result.xdat.is_some() {
                return Err(invalid(chunk_offset, ContainerErrorKind::MalformedHeader));
            }
            result.xdat = Some((
                decode_xdat(payload, header_end, content_digest)?,
                chunk_offset,
            ));
        } else if fourcc == BINP_FOURCC || fourcc == G10B_FOURCC {
            if result.raw_isa.is_some() {
                return Err(invalid(chunk_offset, ContainerErrorKind::MalformedHeader));
            }
            result.raw_isa = Some((copy_bytecode_checked(payload, header_end)?, chunk_offset));
        } else if fourcc == DXIL_FOURCC {
            if result.dxil.is_some() {
                return Err(invalid(chunk_offset, ContainerErrorKind::MalformedHeader));
            }
            result.dxil = Some((payload, header_end));
        } else if fourcc == PSV0_FOURCC {
            if result.psv0.is_some() {
                return Err(invalid(chunk_offset, ContainerErrorKind::MalformedHeader));
            }
            result.psv0 = Some((payload, header_end));
        } else if fourcc == ISG1_FOURCC {
            if result.isg1.is_some() {
                return Err(invalid(chunk_offset, ContainerErrorKind::MalformedHeader));
            }
            result.isg1 = Some((payload, header_end));
        } else if fourcc == RTS0_FOURCC {
            if result.rts0.is_some() {
                return Err(invalid(chunk_offset, ContainerErrorKind::MalformedHeader));
            }
            result.rts0 = Some((payload, header_end));
        }
    }

    ranges.sort_unstable_by_key(|&(start, _)| start);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(invalid(pair[1].0, ContainerErrorKind::MalformedHeader));
        }
    }

    Ok(result)
}

pub fn estimate_dxbc_bytecode_bytes(raw: &[u8]) -> Option<u64> {
    if raw.len() < 32 || &raw[0..4] != DXBC_MAGIC {
        return None;
    }
    let total_size = usize::try_from(read_u32(raw, 24, 0).ok()?).ok()?;
    if total_size < 32 || total_size > raw.len() {
        return None;
    }
    let chunk_count = usize::try_from(read_u32(raw, 28, 0).ok()?).ok()?;
    let table_end = 32usize.checked_add(chunk_count.checked_mul(4)?)?;
    if table_end > total_size {
        return None;
    }
    let mut xdat_bytes = None;
    let mut raw_isa_bytes = None;
    let mut dxil_bytes = None;
    for idx in 0..chunk_count {
        let entry_pos = 32 + idx * 4;
        let chunk_offset = usize::try_from(read_u32(raw, entry_pos, 0).ok()?).ok()?;
        let header_end = chunk_offset.checked_add(8)?;
        if chunk_offset < table_end || header_end > total_size {
            return None;
        }
        let chunk_len = usize::try_from(read_u32(raw, chunk_offset + 4, 0).ok()?).ok()?;
        let chunk_end = header_end.checked_add(chunk_len)?;
        if chunk_end > total_size {
            return None;
        }
        let fourcc = &raw[chunk_offset..chunk_offset + 4];
        let payload = &raw[header_end..chunk_end];
        if fourcc == BINP_FOURCC || fourcc == G10B_FOURCC {
            raw_isa_bytes = u64::try_from(chunk_len).ok();
        } else if fourcc == XDAT_MAGIC {
            xdat_bytes = estimate_xdat_bytecode_bytes(payload);
        } else if fourcc == DXIL_FOURCC {
            dxil_bytes = estimate_console_dxil_bytecode_bytes(payload);
        }
    }
    raw_isa_bytes
        .filter(|&bytes| bytes > 0)
        .or_else(|| xdat_bytes.filter(|&bytes| bytes > 0))
        .or_else(|| dxil_bytes.filter(|&bytes| bytes > 0))
}

pub fn decode_dxbc(raw: &[u8], content_digest: [u8; 32]) -> Result<DecodedContainer, ShaderError> {
    if raw.len() < 32 {
        return Err(invalid(0, ContainerErrorKind::TruncatedHeader));
    }
    if &raw[0..4] != DXBC_MAGIC {
        return Err(invalid(0, ContainerErrorKind::InvalidMagic));
    }
    let version = read_u32(raw, 20, 0)?;
    if version != 1 {
        return Err(invalid(
            20,
            ContainerErrorKind::UnsupportedVersion { version },
        ));
    }
    let total_size = usize::try_from(read_u32(raw, 24, 0)?)
        .map_err(|_| invalid(24, ContainerErrorKind::MalformedHeader))?;
    if total_size < 32 || total_size > raw.len() {
        return Err(invalid(24, ContainerErrorKind::TruncatedHeader));
    }
    if total_size != raw.len() || !total_size.is_multiple_of(4) {
        return Err(invalid(24, ContainerErrorKind::MalformedHeader));
    }
    let chunk_count = usize::try_from(read_u32(raw, 28, 0)?)
        .map_err(|_| invalid(28, ContainerErrorKind::MalformedHeader))?;
    let table_bytes = chunk_count
        .checked_mul(4)
        .ok_or_else(|| invalid(28, ContainerErrorKind::MalformedHeader))?;
    let table_end = 32usize
        .checked_add(table_bytes)
        .ok_or_else(|| invalid(28, ContainerErrorKind::MalformedHeader))?;
    if table_end > total_size {
        return Err(invalid(28, ContainerErrorKind::TruncatedHeader));
    }

    let expected_digest = compute_dxbc_digest(&raw[20..])?;
    if raw[4..20] != expected_digest {
        return Err(invalid(4, ContainerErrorKind::ChecksumMismatch));
    }

    let scanned = scan_dxbc_chunks(raw, chunk_count, table_end, content_digest)?;
    let mut parsed = match (scanned.xdat, scanned.raw_isa, scanned.dxil) {
        (Some((mut xdat, _)), Some((isa_bytes, isa_offset)), _) => {
            if !xdat.bytecode.is_empty() || isa_bytes.is_empty() {
                return Err(invalid(isa_offset, ContainerErrorKind::MalformedHeader));
            }
            xdat.bytecode = isa_bytes;
            xdat
        }
        (Some((xdat, xdat_offset)), None, _) => {
            if xdat.bytecode.is_empty() {
                return Err(invalid(xdat_offset, ContainerErrorKind::InvalidMetadata));
            }
            xdat
        }
        (None, None, Some((dxil_payload, dxil_offset))) => {
            let mut container = decode_console_dxil(dxil_payload, dxil_offset, content_digest)?;
            if let Some((psv0_payload, psv0_offset)) = scanned.psv0 {
                let psv = decode_psv0(psv0_payload, psv0_offset, container.stage)?;
                if let Some(workgroup_size) = psv.workgroup_size {
                    if container.stage == ShaderStage::Mesh {
                        if let Some(mesh) = container.register_contract.mesh.as_mut() {
                            let psv_threads = workgroup_size[0]
                                .saturating_mul(workgroup_size[1])
                                .saturating_mul(workgroup_size[2]);
                            mesh.mesh_stride =
                                psv_threads.max(mesh.max_vertices).max(mesh.max_primitives);
                        }
                    } else {
                        container.register_contract.workgroup_size = workgroup_size;
                    }
                }
                if let Some(wave_size) = psv.wave_size {
                    container.register_contract.wave_size = wave_size;
                }
                merge_bindings(&mut container.bindings, psv.bindings, psv0_offset)?;
            }
            if let Some((isg1_payload, isg1_offset)) = scanned.isg1 {
                let isg1 = decode_isg1(isg1_payload, isg1_offset, container.stage)?;
                container.register_contract.interpolants = isg1.interpolants;
                container.register_contract.vertex_inputs = isg1.vertex_inputs;
                container.register_contract.fragment_attr_locations = isg1.fragment_attr_locations;
            }
            container
        }
        (None, Some((_, isa_offset)), Some(_)) => {
            return Err(invalid(isa_offset, ContainerErrorKind::MalformedHeader));
        }
        (None, Some((_, isa_offset)), None) => {
            return Err(invalid(isa_offset, ContainerErrorKind::InvalidMetadata));
        }
        (None, None, None) => {
            return Err(invalid(table_end, ContainerErrorKind::UnsupportedChunk));
        }
    };

    if let Some((rts0_payload, rts0_offset)) = scanned.rts0 {
        let rts0_bindings = decode_rts0_bindings(rts0_payload, rts0_offset, parsed.stage)?;
        merge_bindings(&mut parsed.bindings, rts0_bindings, rts0_offset)?;
    }

    Ok(parsed)
}
