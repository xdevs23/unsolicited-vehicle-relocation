// SPDX-License-Identifier: MIT

use crate::ir::{BinaryOp, ScalarType};
use crate::ir_cfg::{is_float_scalar, is_int_scalar, is_signed_int_scalar};
use crate::ir_const_eval::scalar_mask;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubgroupOp {
    Ballot,
    Broadcast,
    BroadcastFirst,
    Shuffle,
    IntraHalfShuffle,
    QuadSwapX,
    QuadSwapY,
    QuadSwapDiagonal,
    QuadBroadcast,
    Any,
    All,
    LaneId,
    Reduce(SubgroupReduceOp),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubgroupReduceOp {
    Add,
    Mul,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
}

impl SubgroupReduceOp {
    #[must_use]
    pub const fn from_binary(op: BinaryOp) -> Option<Self> {
        match op {
            BinaryOp::Add => Some(Self::Add),
            BinaryOp::Mul => Some(Self::Mul),
            BinaryOp::Min => Some(Self::Min),
            BinaryOp::Max => Some(Self::Max),
            BinaryOp::BitAnd => Some(Self::BitAnd),
            BinaryOp::BitOr => Some(Self::BitOr),
            BinaryOp::BitXor => Some(Self::BitXor),
            _ => None,
        }
    }

    #[must_use]
    pub const fn binary(self) -> BinaryOp {
        match self {
            Self::Add => BinaryOp::Add,
            Self::Mul => BinaryOp::Mul,
            Self::Min => BinaryOp::Min,
            Self::Max => BinaryOp::Max,
            Self::BitAnd => BinaryOp::BitAnd,
            Self::BitOr => BinaryOp::BitOr,
            Self::BitXor => BinaryOp::BitXor,
        }
    }

    #[must_use]
    pub const fn is_idempotent(self) -> bool {
        matches!(self, Self::Min | Self::Max | Self::BitAnd | Self::BitOr)
    }

    #[must_use]
    pub const fn supports(self, scalar: ScalarType) -> bool {
        match self {
            Self::Add | Self::Mul | Self::Min | Self::Max => !matches!(scalar, ScalarType::Bool),
            Self::BitAnd | Self::BitOr | Self::BitXor => is_int_scalar(scalar),
        }
    }

    #[must_use]
    pub const fn identity_bits(self, scalar: ScalarType) -> Option<u64> {
        if !self.supports(scalar) {
            return None;
        }
        let mask = scalar_mask(scalar);
        let sign_bit = if is_signed_int_scalar(scalar) {
            mask ^ (mask >> 1)
        } else {
            0
        };
        Some(match self {
            Self::Add => float_or(scalar, [0x8000, 0x8000_0000, 1 << 63], 0),
            Self::Mul => float_or(
                scalar,
                [0x3C00, 1.0_f32.to_bits() as u64, 1.0_f64.to_bits()],
                1,
            ),
            Self::Min => float_or(
                scalar,
                [
                    0x7C00,
                    f32::INFINITY.to_bits() as u64,
                    f64::INFINITY.to_bits(),
                ],
                mask ^ sign_bit,
            ),
            Self::Max => float_or(
                scalar,
                [
                    0xFC00,
                    f32::NEG_INFINITY.to_bits() as u64,
                    f64::NEG_INFINITY.to_bits(),
                ],
                sign_bit,
            ),
            Self::BitAnd => mask,
            Self::BitOr | Self::BitXor => 0,
        })
    }

    #[must_use]
    pub const fn is_identity_bits(self, scalar: ScalarType, bits: u64) -> bool {
        let Some(identity) = self.identity_bits(scalar) else {
            return false;
        };
        if bits == identity {
            return true;
        }
        matches!(self, Self::Add) && is_float_scalar(scalar) && bits == 0
    }
}

const fn float_or(scalar: ScalarType, float_bits: [u64; 3], int_bits: u64) -> u64 {
    match scalar {
        ScalarType::F16 => float_bits[0],
        ScalarType::F32 => float_bits[1],
        ScalarType::F64 => float_bits[2],
        _ => int_bits,
    }
}
