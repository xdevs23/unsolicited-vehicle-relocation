// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::error::XgError;
use crate::tile_mode::{TileExtent, TileMode};

const Z: u32 = 0;
const X0: u32 = 1 << 0;
const X1: u32 = 1 << 1;
const X2: u32 = 1 << 2;
const X3: u32 = 1 << 3;
const X4: u32 = 1 << 4;
const X5: u32 = 1 << 5;
const X6: u32 = 1 << 6;
const X7: u32 = 1 << 7;
const X8: u32 = 1 << 8;
const Y0: u32 = 1 << 10;
const Y1: u32 = 1 << 11;
const Y2: u32 = 1 << 12;
const Y3: u32 = 1 << 13;
const Y4: u32 = 1 << 14;
const Y5: u32 = 1 << 15;
const Y6: u32 = 1 << 16;
const Y7: u32 = 1 << 17;
const Y8: u32 = 1 << 18;
const Z0: u32 = 1 << 20;
const Z1: u32 = 1 << 21;
const Z2: u32 = 1 << 22;
const Z3: u32 = 1 << 23;
const Z4: u32 = 1 << 24;
const Z5: u32 = 1 << 25;
const Z6: u32 = 1 << 26;
const Z7: u32 = 1 << 27;

const EQ_256B_S: [[u32; 8]; 5] = [
    [X0, X1, X2, X3, Y0, Y1, Y2, Y3],
    [Z, X0, X1, X2, Y0, Y1, Y2, X3],
    [Z, Z, X0, X1, Y0, Y1, Y2, X2],
    [Z, Z, Z, X0, Y0, Y1, X1, X2],
    [Z, Z, Z, Z, Y0, Y1, X0, X1],
];

const EQ_256B_D: [[u32; 8]; 5] = [
    [X0, X1, X2, Y1, Y0, Y2, X3, Y3],
    [Z, X0, X1, X2, Y0, Y1, Y2, X3],
    [Z, Z, X0, X1, Y0, Y1, X2, Y2],
    [Z, Z, Z, X0, Y0, X1, X2, Y1],
    [Z, Z, Z, Z, X0, Y0, X1, Y1],
];

const HI_4KB_S: [[u32; 4]; 5] = [
    [Y4, X4, Y5, X5],
    [Y3, X4, Y4, X5],
    [Y3, X3, Y4, X4],
    [Y2, X3, Y3, X4],
    [Y2, X2, Y3, X3],
];

const HI_4KB_S_X: [[u32; 4]; 5] = [
    [Y4 | X7, X4 | Y7, Z2 | Y5 | X6, Z1 | X5 | Y6],
    [Y3 | X7, X4 | Y6, Z2 | Y4 | X6, Z1 | X5 | Y5],
    [Y3 | X6, X3 | Y6, Z2 | Y4 | X5, Z1 | X4 | Y5],
    [Y2 | X6, X3 | Y5, Z2 | Y3 | X5, Z1 | X4 | Y4],
    [Y2 | X5, X2 | Y5, Z2 | Y3 | X4, Z1 | X3 | Y4],
];

const HI_64KB_S: [[u32; 4]; 5] = [
    [Y6, X6, Y7, X7],
    [Y5, X6, Y6, X7],
    [Y5, X5, Y6, X6],
    [Y4, X5, Y5, X6],
    [Y4, X4, Y5, X5],
];

const HI_64KB_S_T: [[u32; 8]; 5] = [
    [Y4, X4, Y5 | X7, X5 | Y7, X6 | Y6, X6, Y7, X7],
    [Y3, X4, Y4 | X7, X5 | Y6, Y5 | X6, X6, Y6, X7],
    [Y3, X3, Y4 | X6, X4 | Y6, X5 | Y5, X5, Y6, X6],
    [Y2, X3, Y3 | X6, X4 | Y5, Y4 | X5, X5, Y5, X6],
    [Y2, X2, Y3 | X5, X3 | Y5, X4 | Y4, X4, Y5, X5],
];

const HI_64KB_S_X: [[u32; 8]; 5] = [
    [
        Y4 | X8,
        X4 | Y8,
        Z2 | Y5 | X7,
        Z1 | X5 | Y7,
        Z0 | X6 | Y6,
        X6,
        Y7,
        X7,
    ],
    [
        Y3 | X8,
        X4 | Y7,
        Z2 | Y4 | X7,
        Z1 | X5 | Y6,
        Z0 | Y5 | X6,
        X6,
        Y6,
        X7,
    ],
    [
        Y3 | X7,
        X3 | Y7,
        Z2 | Y4 | X6,
        Z1 | X4 | Y6,
        Z0 | X5 | Y5,
        X5,
        Y6,
        X6,
    ],
    [
        Y2 | X7,
        X3 | Y6,
        Z2 | Y3 | X6,
        Z1 | X4 | Y5,
        Z0 | Y4 | X5,
        X5,
        Y5,
        X6,
    ],
    [
        Y2 | X6,
        X2 | Y6,
        Z2 | Y3 | X5,
        Z1 | X3 | Y5,
        Z0 | X4 | Y4,
        X4,
        Y5,
        X5,
    ],
];

const LO_64KB_R_X: [[u32; 8]; 5] = [
    [X0, X1, X2, X3, Y0, Y1, Y2, Y3],
    [Z, X0, X1, X2, Y0, Y1, Y2, X3],
    [Z, Z, X0, X1, Y0, Y1, X2, Y2],
    [Z, Z, Z, X0, Y0, X1, X2, Y1],
    [Z, Z, Z, Z, X0, Y0, X1, Y1],
];

const MID_64KB_R_X: [u32; 4] = [Y4 | X7 | Y7, Z2 | X4 | Y4, Z1 | Y5 | X6, Z0 | X5 | Y6];

const TOP_64KB_R_X: [[u32; 4]; 5] = [
    [X6 | X8 | Y8, Y6, X7, Y7 | X8],
    [X6 | X8 | Y8, Y3, Y6, X7 | Y7],
    [X6 | X8 | Y8, X3, Y3, Y6 | X7],
    [X6 | X8 | Y8, Y2, X3, Y3 | X7],
    [X3 | X8 | Y8, X2, Y2, Y3 | X6],
];

const LO_64KB_Z_X: [[u32; 8]; 5] = [
    [X0, Y0, X1, Y1, X2, Y2, X3, Y3],
    [Z, X0, Y0, X1, Y1, X2, Y2, X3],
    [Z, Z, X0, Y0, X1, Y1, X2, Y2],
    [Z, Z, Z, X0, Y0, X1, Y1, X2],
    [Z, Z, Z, Z, X0, Y0, X1, Y1],
];

const MID_64KB_Z_X_NARROW: [u32; 4] = [Y4 | X7 | Y7, Z1 | X4 | Y4, Z0 | Y5 | X6, X5 | Y6];

const TOP_64KB_Z_X: [[u32; 4]; 5] = [
    [X6 | Y6, Y6, X7, Y7 | X8],
    [X6 | Y6, Y3, Y6, X7 | Y7],
    [X6 | Y6, X3, Y3, Y6 | X7],
    [X6 | Y6, Y2, X3, Y3 | X7],
    [X3 | Y6, X2, Y2, Y3 | X6],
];

const EQ_4KB_S3: [[u32; 12]; 5] = [
    [X0, X1, Z0, Y0, Z1, Y1, X2, Z2, Y2, X3, Z3, Y3],
    [Z, X0, Z0, Y0, Z1, Y1, X1, Z2, Y2, X2, Z3, Y3],
    [Z, Z, X0, Y0, Z0, Y1, X1, Z1, Y2, X2, Z2, Y3],
    [Z, Z, Z, X0, Z0, Y0, X1, Z1, Y1, X2, Z2, Y2],
    [Z, Z, Z, Z, Z0, Y0, X0, Z1, Y1, X1, Z2, Y2],
];

const HI_4KB_S3_X: [[u32; 4]; 5] = [
    [Y2 | X6 | Z6, X3 | Y5 | Z5, Z3 | Y4 | X5, Y3 | X4 | Z4],
    [Y2 | X5 | Z6, X2 | Y5 | Z5, Z3 | X4 | Y4, X3 | Y3 | Z4],
    [Y2 | X5 | Z5, X2 | Z4 | Y5, Z2 | X4 | Y4, X3 | Y3 | Z3],
    [Y1 | X5 | Z5, X2 | Y4 | Z4, Z2 | Y3 | X4, Y2 | X3 | Z3],
    [Y1 | X4 | Z5, X1 | Y4 | Z4, Z2 | X3 | Y3, X2 | Y2 | Z3],
];

const HI_64KB_S3: [[u32; 4]; 5] = [
    [X4, Z4, Y4, X5],
    [X3, Z4, Y4, X4],
    [X3, Z3, Y4, X4],
    [X3, Z3, Y3, X4],
    [X2, Z3, Y3, X3],
];

const HI_64KB_S3_T: [[u32; 5]; 5] = [
    [Y3 | X5, X4 | Y4 | Z4, Z4, Y4, X5],
    [Y3 | X4, X3 | Y4 | Z4, Z4, Y4, X4],
    [Y3 | X4, X3 | Z3 | Y4, Z3, Y4, X4],
    [Y2 | X4, X3 | Y3 | Z3, Z3, Y3, X4],
    [Y2 | X3, X2 | Y3 | Z3, Z3, Y3, X3],
];

const MID_64KB_S3_X: [[u32; 5]; 5] = [
    [
        Y2 | X7 | Z7,
        X3 | Y6 | Z6,
        Z3 | Y5 | X6,
        Y3 | X5 | Z5,
        X4 | Y4 | Z4,
    ],
    [
        Y2 | X6 | Z7,
        X2 | Y6 | Z6,
        Z3 | X5 | Y5,
        Y3 | X4 | Z5,
        X3 | Y4 | Z4,
    ],
    [
        Y2 | X6 | Z6,
        X2 | Z5 | Y6,
        Z2 | X5 | Y5,
        Y3 | X4 | Z4,
        X3 | Z3 | Y4,
    ],
    [
        Y1 | X6 | Z6,
        X2 | Y5 | Z5,
        Z2 | Y4 | X5,
        Y2 | X4 | Z4,
        X3 | Y3 | Z3,
    ],
    [
        Y1 | X5 | Z6,
        X1 | Y5 | Z5,
        Z2 | X4 | Y4,
        Y2 | X3 | Z4,
        X2 | Y3 | Z3,
    ],
];

const TOP_64KB_S3_X: [[u32; 3]; 5] = [
    [Z4, Y4, X5],
    [Z4, Y4, X4],
    [Z3, Y4, X4],
    [Z3, Y3, X4],
    [Z3, Y3, X3],
];

const LO_64KB_D3_X: [[u32; 8]; 5] = [
    [X0, X1, Z0, Y0, Y1, Z1, X2, Z2],
    [Z, X0, Z0, Y0, X1, Z1, Y1, Z2],
    [Z, Z, X0, Y0, X1, Z0, Y1, Z1],
    [Z, Z, Z, X0, Y0, Z0, X1, Z1],
    [Z, Z, Z, Z, X0, Z0, Y0, Z1],
];

const MID_64KB_D3_X: [[u32; 4]; 5] = [
    [Y4 | X7 | Y7, X4 | Y4, Y2 | Y5 | X6, X5 | Y6],
    [Y4 | X7 | Y7, X4 | Y4, Y2 | Y5 | X6, Y3 | X5 | Y6],
    [Y4 | X7 | Y7, X4 | Y4, Y2 | Y5 | X6, Y3 | X5 | Y6],
    [Z3 | Y4 | X7 | Y7, X4 | Y4, Y1 | Y5 | X6, Y2 | X5 | Y6],
    [Z3 | Y4 | X7 | Y7, Y1 | X4 | Y4, X1 | Y5 | X6, Y2 | X5 | Y6],
];

const TOP_64KB_D3_X: [[u32; 4]; 5] = [
    [Z3 | X7, Y3, X3, Z4],
    [Z3 | X7, X2, Z4, X3],
    [Z2 | X7, X2, Z3, X3],
    [Z2 | X7, X2, Y3, X3],
    [Z2 | X7, X2, Y3, X3],
];

#[derive(Clone, Copy)]
pub(crate) struct SwizzleEvalParams {
    pub(crate) mode: TileMode,
    pub(crate) tile: TileExtent,
    pub(crate) bytes_per_element: u32,
    pub(crate) is_3d: bool,
    pub(crate) sample_count: u32,
    pub(crate) pipe_bank_xor: u32,
}

pub(crate) const SWIZZLE_X_BITS: usize = 10;
pub(crate) const SWIZZLE_Y_BITS: usize = 10;
pub(crate) const SWIZZLE_Z_BITS: usize = 12;

const SWIZZLE_X_MASK: u32 = (1 << SWIZZLE_X_BITS) - 1;
const SWIZZLE_Y_MASK: u32 = (1 << SWIZZLE_Y_BITS) - 1;

fn eval_bits(exprs: &[u32], start_bit: u32, x: u32, y: u32, z: u32) -> u64 {
    let mut out = 0u64;
    for (bit, &mask) in (start_bit..).zip(exprs.iter()) {
        let parity = (x & (mask & SWIZZLE_X_MASK)).count_ones()
            ^ (y & ((mask >> SWIZZLE_X_BITS) & SWIZZLE_Y_MASK)).count_ones()
            ^ (z & (mask >> (SWIZZLE_X_BITS + SWIZZLE_Y_BITS))).count_ones();
        out |= u64::from(parity & 1) << bit;
    }
    out
}

fn eval_morton_2d(x: u32, y: u32, tile: TileExtent, log2_bpe: u32) -> u64 {
    let bx = tile.width.trailing_zeros();
    let by = tile.height.trailing_zeros();
    let max_bits = bx.max(by);
    let mut index = 0u64;
    let mut pos = 0u32;
    for bit in 0..max_bits {
        if bit < bx {
            index |= u64::from((x >> bit) & 1) << pos;
            pos += 1;
        }
        if bit < by {
            index |= u64::from((y >> bit) & 1) << pos;
            pos += 1;
        }
    }
    index << log2_bpe
}

fn eval_2d(
    mode: TileMode,
    tile: TileExtent,
    bpe_idx: usize,
    log2_bpe: u32,
    [x, y, z]: [u32; 3],
) -> Result<u64, XgError> {
    let lo_s = || eval_bits(&EQ_256B_S[bpe_idx], 0, x, y, z);
    let lo_d = || eval_bits(&EQ_256B_D[bpe_idx], 0, x, y, z);
    let offset = match mode {
        TileMode::Linear => return Err(XgError::OutOfBounds),
        TileMode::Sw256BS => lo_s(),
        TileMode::Sw256BD | TileMode::Sw256BR => lo_d(),
        TileMode::Sw4KbS => lo_s() | eval_bits(&HI_4KB_S[bpe_idx], 8, x, y, z),
        TileMode::Sw4KbD | TileMode::Sw4KbR | TileMode::Sw4KbRX => {
            lo_d() | eval_bits(&HI_4KB_S[bpe_idx], 8, x, y, z)
        }
        TileMode::Sw4KbSX => lo_s() | eval_bits(&HI_4KB_S_X[bpe_idx], 8, x, y, z),
        TileMode::Sw4KbDX => lo_d() | eval_bits(&HI_4KB_S_X[bpe_idx], 8, x, y, z),
        TileMode::Sw4KbZ | TileMode::Sw4KbZX | TileMode::Sw64KbZ | TileMode::Sw64KbZT => {
            eval_morton_2d(x, y, tile, log2_bpe)
        }
        TileMode::Sw64KbS => {
            lo_s()
                | eval_bits(&HI_4KB_S[bpe_idx], 8, x, y, z)
                | eval_bits(&HI_64KB_S[bpe_idx], 12, x, y, z)
        }
        TileMode::Sw64KbD | TileMode::Sw64KbR => {
            lo_d()
                | eval_bits(&HI_4KB_S[bpe_idx], 8, x, y, z)
                | eval_bits(&HI_64KB_S[bpe_idx], 12, x, y, z)
        }
        TileMode::Sw64KbST => lo_s() | eval_bits(&HI_64KB_S_T[bpe_idx], 8, x, y, z),
        TileMode::Sw64KbDT | TileMode::Sw64KbRT => {
            lo_d() | eval_bits(&HI_64KB_S_T[bpe_idx], 8, x, y, z)
        }
        TileMode::Sw64KbSX | TileMode::SwVarSX => {
            lo_s() | eval_bits(&HI_64KB_S_X[bpe_idx], 8, x, y, z)
        }
        TileMode::Sw64KbDX | TileMode::SwVarDX => {
            lo_d() | eval_bits(&HI_64KB_S_X[bpe_idx], 8, x, y, z)
        }
        TileMode::Sw64KbRX | TileMode::SwVarRX => {
            eval_bits(&LO_64KB_R_X[bpe_idx], 0, x, y, z)
                | eval_bits(&MID_64KB_R_X, 8, x, y, z)
                | eval_bits(&TOP_64KB_R_X[bpe_idx], 12, x, y, z)
        }
        TileMode::Sw64KbZX | TileMode::SwVarZX => {
            let mid = if bpe_idx < 3 {
                &MID_64KB_Z_X_NARROW
            } else {
                &MID_64KB_R_X
            };
            eval_bits(&LO_64KB_Z_X[bpe_idx], 0, x, y, z)
                | eval_bits(mid, 8, x, y, z)
                | eval_bits(&TOP_64KB_Z_X[bpe_idx], 12, x, y, z)
        }
    };
    Ok(offset)
}

fn eval_3d_thick(mode: TileMode, bpe_idx: usize, [x, y, z]: [u32; 3]) -> Result<u64, XgError> {
    let s3_full = || eval_bits(&EQ_4KB_S3[bpe_idx], 0, x, y, z);
    let s3_lo8 = || eval_bits(&EQ_4KB_S3[bpe_idx][..8], 0, x, y, z);
    let offset = match mode {
        TileMode::Sw4KbS | TileMode::Sw4KbZ => s3_full(),
        TileMode::Sw4KbSX | TileMode::Sw4KbZX => {
            s3_lo8() | eval_bits(&HI_4KB_S3_X[bpe_idx], 8, x, y, z)
        }
        TileMode::Sw64KbS | TileMode::Sw64KbZ => {
            s3_full() | eval_bits(&HI_64KB_S3[bpe_idx], 12, x, y, z)
        }
        TileMode::Sw64KbST | TileMode::Sw64KbZT => {
            eval_bits(&EQ_4KB_S3[bpe_idx][..11], 0, x, y, z)
                | eval_bits(&HI_64KB_S3_T[bpe_idx], 11, x, y, z)
        }
        TileMode::Sw64KbSX | TileMode::SwVarSX | TileMode::Sw64KbZX | TileMode::SwVarZX => {
            s3_lo8()
                | eval_bits(&MID_64KB_S3_X[bpe_idx], 8, x, y, z)
                | eval_bits(&TOP_64KB_S3_X[bpe_idx], 13, x, y, z)
        }
        TileMode::Sw64KbDX | TileMode::SwVarDX => {
            eval_bits(&LO_64KB_D3_X[bpe_idx], 0, x, y, z)
                | eval_bits(&MID_64KB_D3_X[bpe_idx], 8, x, y, z)
                | eval_bits(&TOP_64KB_D3_X[bpe_idx], 12, x, y, z)
        }
        _ => return Err(XgError::OutOfBounds),
    };
    Ok(offset)
}

pub(crate) fn eval_swizzle_offset(
    params: SwizzleEvalParams,
    coord: [u32; 3],
) -> Result<u64, XgError> {
    let log2_bpe = params.bytes_per_element.trailing_zeros();
    let bpe_idx = usize::try_from(log2_bpe).map_err(|_| XgError::OutOfBounds)?;
    if bpe_idx >= 5 || !params.bytes_per_element.is_power_of_two() {
        return Err(XgError::OutOfBounds);
    }
    let tile_bytes = params.tile.tile_bytes(params.bytes_per_element)?;
    let mut intra_bytes = if params.sample_count > 1 {
        eval_morton_2d(coord[0], coord[1], params.tile, log2_bpe)
    } else if params.mode.is_thick_3d(params.is_3d) {
        eval_3d_thick(params.mode, bpe_idx, coord)?
    } else {
        eval_2d(params.mode, params.tile, bpe_idx, log2_bpe, coord)?
    };
    if params.mode.uses_xor() {
        let xor_mask = tile_bytes.saturating_sub(1);
        let xor_bits = (u64::from(params.pipe_bank_xor & 0xFF) << 8) & xor_mask;
        intra_bytes ^= xor_bits;
    }
    Ok(intra_bytes)
}
