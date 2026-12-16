// SPDX-License-Identifier: MIT

use crate::error::RootSigErrorKind;

const DXBC_MAGIC: &[u8; 4] = b"DXBC";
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

pub fn compute_dxbc_digest(body: &[u8]) -> Result<[u8; 16], RootSigErrorKind> {
    let byte_len = u32::try_from(body.len()).map_err(|_| RootSigErrorKind::SizeOverflow)?;
    let bit_len = byte_len
        .checked_mul(8)
        .ok_or(RootSigErrorKind::SizeOverflow)?;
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

pub fn wrap_dxbc_rts0(rts0_payload: &[u8]) -> Result<Vec<u8>, RootSigErrorKind> {
    let payload_len =
        u32::try_from(rts0_payload.len()).map_err(|_| RootSigErrorKind::SizeOverflow)?;
    let header_and_chunk = 32usize + 4 + 8;
    let container_bytes = header_and_chunk
        .checked_add(rts0_payload.len())
        .ok_or(RootSigErrorKind::SizeOverflow)?;
    let total_size = u32::try_from(container_bytes).map_err(|_| RootSigErrorKind::SizeOverflow)?;

    let mut out = Vec::with_capacity(container_bytes);
    out.extend_from_slice(DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total_size.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&36u32.to_le_bytes());
    out.extend_from_slice(RTS0_FOURCC);
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(rts0_payload);

    let digest = compute_dxbc_digest(&out[20..])?;
    out[4..20].copy_from_slice(&digest);
    Ok(out)
}

fn read_le_u32(data: &[u8], offset: usize) -> Result<u32, RootSigErrorKind> {
    let end = offset
        .checked_add(4)
        .ok_or(RootSigErrorKind::SizeOverflow)?;
    let slice = data
        .get(offset..end)
        .ok_or(RootSigErrorKind::OutOfBoundsOffset {
            offset: end,
            size: data.len(),
        })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub fn extract_rts0_payload(blob: &[u8]) -> Result<&[u8], RootSigErrorKind> {
    if blob.len() < 32 || &blob[0..4] != DXBC_MAGIC {
        return Err(RootSigErrorKind::InvalidContainer);
    }
    if read_le_u32(blob, 20)? != 1 {
        return Err(RootSigErrorKind::InvalidContainer);
    }
    let total_size =
        usize::try_from(read_le_u32(blob, 24)?).map_err(|_| RootSigErrorKind::SizeOverflow)?;
    if total_size < 32 || total_size > blob.len() {
        return Err(RootSigErrorKind::TruncatedPayload);
    }
    if !total_size.is_multiple_of(4) {
        return Err(RootSigErrorKind::InvalidContainer);
    }
    let chunk_count =
        usize::try_from(read_le_u32(blob, 28)?).map_err(|_| RootSigErrorKind::SizeOverflow)?;
    let table_bytes = chunk_count
        .checked_mul(4)
        .ok_or(RootSigErrorKind::SizeOverflow)?;
    let table_end = 32usize
        .checked_add(table_bytes)
        .ok_or(RootSigErrorKind::SizeOverflow)?;
    if table_end > total_size {
        return Err(RootSigErrorKind::TruncatedPayload);
    }

    let container = &blob[..total_size];
    let expected_digest = compute_dxbc_digest(&container[20..])?;
    if container[4..20] != expected_digest {
        return Err(RootSigErrorKind::InvalidChecksum);
    }

    for idx in 0..chunk_count {
        let chunk_offset = usize::try_from(read_le_u32(container, 32 + idx * 4)?)
            .map_err(|_| RootSigErrorKind::SizeOverflow)?;
        if chunk_offset < table_end || !chunk_offset.is_multiple_of(4) {
            return Err(RootSigErrorKind::InvalidContainer);
        }
        let header_end = chunk_offset
            .checked_add(8)
            .ok_or(RootSigErrorKind::SizeOverflow)?;
        if header_end > total_size {
            return Err(RootSigErrorKind::OutOfBoundsOffset {
                offset: header_end,
                size: total_size,
            });
        }
        let chunk_len = usize::try_from(read_le_u32(container, chunk_offset + 4)?)
            .map_err(|_| RootSigErrorKind::SizeOverflow)?;
        let chunk_end = header_end
            .checked_add(chunk_len)
            .ok_or(RootSigErrorKind::SizeOverflow)?;
        if chunk_end > total_size {
            return Err(RootSigErrorKind::OutOfBoundsOffset {
                offset: chunk_end,
                size: total_size,
            });
        }
        if &container[chunk_offset..chunk_offset + 4] == RTS0_FOURCC {
            return Ok(&container[header_end..chunk_end]);
        }
    }
    Err(RootSigErrorKind::MissingRts0Chunk)
}
