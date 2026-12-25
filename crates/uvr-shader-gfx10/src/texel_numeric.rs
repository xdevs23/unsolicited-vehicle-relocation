// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, IrOp, ScalarType, UnaryOp, ValueId};

use crate::texel_walk::{RegisterBits, ValueDefs};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumericUse {
    Float,
    Integer,
    Unsigned,
    Signed,
}

impl NumericUse {
    pub(crate) const fn join(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(Self::Float), _) | (_, Some(Self::Float)) => Some(Self::Float),
            (Some(Self::Unsigned), _) | (_, Some(Self::Unsigned)) => Some(Self::Unsigned),
            (Some(Self::Signed), _) | (_, Some(Self::Signed)) => Some(Self::Signed),
            (Some(Self::Integer), _) | (_, Some(Self::Integer)) => Some(Self::Integer),
            (None, None) => None,
        }
    }

    pub(crate) const fn conclusive(self) -> Evidence {
        Evidence {
            numeric: self,
            conclusive: true,
        }
    }

    pub(crate) const fn suggestive(self) -> Evidence {
        Evidence {
            numeric: self,
            conclusive: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Evidence {
    pub(crate) numeric: NumericUse,
    pub(crate) conclusive: bool,
}

pub(crate) const fn is_float(scalar: ScalarType) -> bool {
    matches!(scalar, ScalarType::F16 | ScalarType::F32 | ScalarType::F64)
}

pub(crate) const fn ordered_use(scalar: ScalarType) -> Option<NumericUse> {
    match scalar {
        ScalarType::F16 | ScalarType::F32 | ScalarType::F64 => Some(NumericUse::Float),
        ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => Some(NumericUse::Signed),
        ScalarType::U16 | ScalarType::U32 | ScalarType::U64 => Some(NumericUse::Unsigned),
        ScalarType::Bool => None,
    }
}

pub(crate) const fn arithmetic_use(scalar: ScalarType) -> Option<NumericUse> {
    match ordered_use(scalar) {
        Some(NumericUse::Signed | NumericUse::Unsigned) => Some(NumericUse::Integer),
        other => other,
    }
}

pub(crate) fn unary_evidence(op: UnaryOp, scalar: ScalarType) -> Option<Evidence> {
    let numeric = match op {
        UnaryOp::Neg | UnaryOp::Abs | UnaryOp::FindMsb => ordered_use(scalar),
        _ => arithmetic_use(scalar),
    }?;
    let scans_bits = matches!(
        op,
        UnaryOp::BitCount | UnaryOp::FindLsb | UnaryOp::FindMsb | UnaryOp::Clz
    );
    Some(Evidence {
        numeric,
        conclusive: scans_bits || numeric == NumericUse::Float,
    })
}

const SIGN: u32 = 1 << (u32::BITS - 1);
const MANTISSA_BITS: u32 = f32::MANTISSA_DIGITS - 1;
const MANTISSA: u32 = (1 << MANTISSA_BITS) - 1;
const EXPONENT: u32 = !(SIGN | MANTISSA);
const EXPONENT_BITS: u32 = EXPONENT.count_ones();
const HALF_SIGN: u32 = 0x8000;
const HALF_MANTISSA_BITS: u32 = 10;
const HALF_MANTISSA: u32 = (1 << HALF_MANTISSA_BITS) - 1;
const HALF_EXPONENT: u32 = 0x7C00;
const HALF_EXPONENT_BITS: u32 = 5;
const HALF_MAX: u32 = 0x7BFF;
const NEG_HALF_MAX: u32 = HALF_SIGN | HALF_MAX;
const FLT_MAX: u32 = f32::MAX.to_bits();
const NEG_FLT_MAX: u32 = f32::MIN.to_bits();
const FLT_MIN_POSITIVE: u32 = f32::MIN_POSITIVE.to_bits();
const NEG_FLT_MIN_POSITIVE: u32 = (-f32::MIN_POSITIVE).to_bits();
const PACKED_HALF_SIGN: u32 = 0x8000_8000;
const PACKED_HALF_ABS: u32 = 0x7FFF_7FFF;
const PACKED_FLOAT_FIELD_MASKS: [u32; 5] = [
    0x007F_E000,
    0x0FFE_0000,
    0x0FFC_0000,
    0x007E_0000,
    0x007C_0000,
];
const SQRT_MAGIC_LOW: u32 = 0x1F80_0000;
const SQRT_MAGIC_HIGH: u32 = 0x1FFF_FFFF;
const RSQRT_MAGIC_LOW: u32 = 0x5F00_0000;
const RSQRT_MAGIC_HIGH: u32 = 0x5F7F_FFFF;
const RCP_MAGIC_LOW: u32 = 0x7E80_0000;
const RCP_MAGIC_HIGH: u32 = 0x7F7F_FFFF;
const LANE_MASKS: [u32; 6] = [
    0x0000_00FF,
    0x0000_FF00,
    0x00FF_0000,
    0xFF00_0000,
    0x0000_FFFF,
    0xFFFF_0000,
];

pub(crate) const fn is_signed_zero(bits: u32) -> bool {
    bits & !SIGN == 0
}

pub(crate) const fn is_float_special(bits: u32) -> bool {
    bits == EXPONENT || bits == (SIGN | EXPONENT)
}

pub(crate) const fn is_float_sentinel(bits: u32) -> bool {
    matches!(
        bits,
        FLT_MAX | NEG_FLT_MAX | FLT_MIN_POSITIVE | NEG_FLT_MIN_POSITIVE
    ) || (bits & EXPONENT == EXPONENT && bits != i32::MAX.cast_unsigned() && bits != u32::MAX)
}

pub(crate) const fn is_half_float_sentinel(half: u32) -> bool {
    matches!(half, HALF_MAX | NEG_HALF_MAX)
        || (half & HALF_EXPONENT == HALF_EXPONENT && half != 0x7FFF && half != 0xFFFF)
}

pub(crate) const fn is_shifted_float_special(bits: u32) -> bool {
    bits == (EXPONENT << 1)
}

pub(crate) const fn is_half_float_special(half: u32) -> bool {
    half == HALF_EXPONENT || half == (HALF_SIGN | HALF_EXPONENT)
}

pub(crate) const fn is_shifted_half_special(half: u32) -> bool {
    half == (HALF_EXPONENT << 1)
}

pub(crate) const fn is_exponent_bias(bits: u32) -> bool {
    bits != 0 && bits & MANTISSA == 0
}

pub(crate) const fn is_packed_half_sign(bits: u32) -> bool {
    bits == PACKED_HALF_SIGN || bits == PACKED_HALF_ABS
}

pub(crate) const fn is_subnormal(bits: u32) -> bool {
    bits & EXPONENT == 0 && !is_signed_zero(bits)
}

pub(crate) const fn is_half_subnormal(half: u32) -> bool {
    half & HALF_EXPONENT == 0 && half & !HALF_SIGN != 0
}

pub(crate) const fn discards_exponent(mask: u32) -> bool {
    mask & EXPONENT == 0
}

pub(crate) const fn discards_half_exponent(half_mask: u32) -> bool {
    half_mask & HALF_EXPONENT == 0
}

pub(crate) const fn field_mask(offset: u32, count: u32) -> u32 {
    let low_bits = match 1u32.checked_shl(count) {
        Some(limit) => limit - 1,
        None => u32::MAX,
    };
    match low_bits.checked_shl(offset) {
        Some(mask) => mask,
        None => 0,
    }
}

pub(crate) const fn is_plausible_float(bits: u32) -> bool {
    const UNIT_EXPONENT: u32 = f32::MAX_EXP.unsigned_abs() - 1;
    ((bits & EXPONENT) >> MANTISSA_BITS).abs_diff(UNIT_EXPONENT) <= u32::BITS
}

pub(crate) const fn is_plausible_half_float(half: u32) -> bool {
    let exp = half & HALF_EXPONENT;
    exp != 0 && exp != HALF_EXPONENT
}

fn is_field_mask(mask: u32) -> bool {
    [SIGN, MANTISSA, EXPONENT, SIGN | EXPONENT]
        .into_iter()
        .any(|field| mask == field || mask == !field)
        || PACKED_FLOAT_FIELD_MASKS.contains(&mask)
}

pub(crate) fn is_half_float_field(half: u32) -> bool {
    [
        HALF_SIGN,
        HALF_MANTISSA,
        HALF_EXPONENT,
        HALF_SIGN | HALF_EXPONENT,
    ]
    .into_iter()
    .any(|field| half == field || half == (!field & 0xFFFF))
}

pub(crate) fn assembles_half_float(op: BinaryOp, half: u32) -> bool {
    is_half_float_field(half)
        || (op != BinaryOp::BitAnd && half & HALF_MANTISSA == 0 && is_plausible_half_float(half))
}

pub(crate) fn preserves_register_lanes(mask: u32) -> bool {
    LANE_MASKS.contains(&!mask)
}

const fn is_field_shift(amount: u32) -> bool {
    amount == MANTISSA_BITS || amount == u32::BITS - 1
}

pub(crate) const fn is_half_field_shift(lane: RegisterBits, amount: u32) -> bool {
    match lane {
        RegisterBits::Low => amount == HALF_MANTISSA_BITS || amount == 15,
        RegisterBits::High => amount == 26 || amount == 31 || amount == 15,
        RegisterBits::All => false,
    }
}

pub(crate) const fn is_field_extract(offset: u32, count: u32) -> bool {
    matches!(
        (offset, count),
        (0, MANTISSA_BITS | 31)
            | (MANTISSA_BITS, EXPONENT_BITS | 9)
            | (31, _)
            | (17, 11)
            | (18, 10)
            | (13, 10 | 15)
    )
}

pub(crate) const fn is_half_field_extract(lane_offset: u32, count: u32) -> bool {
    matches!(
        (lane_offset, count),
        (0, HALF_MANTISSA_BITS | 15) | (HALF_MANTISSA_BITS, HALF_EXPONENT_BITS | 6) | (15, 1)
    )
}

pub(crate) const fn is_bitwise(op: BinaryOp) -> bool {
    matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor)
}

pub(crate) const fn is_shift(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith
    )
}

fn assembles_float(op: BinaryOp, constant: u32) -> bool {
    is_field_mask(constant)
        || (op != BinaryOp::BitAnd && constant & MANTISSA == 0 && is_plausible_float(constant))
}

pub(crate) fn merges_float_field(defs: &ValueDefs<'_>, op: BinaryOp, operand: ValueId) -> bool {
    if defs
        .constant(operand)
        .is_some_and(|bits| assembles_float(op, bits))
    {
        return true;
    }
    match defs.inst(operand).map(|inst| &inst.op) {
        Some(&IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        }) => [lhs, rhs]
            .into_iter()
            .any(|masked| defs.constant(masked).is_some_and(is_field_mask)),
        _ => false,
    }
}

pub(crate) fn shifts_float_field(defs: &ValueDefs<'_>, amount: ValueId) -> bool {
    defs.constant(amount).is_some_and(is_field_shift)
}

pub(crate) fn scales_float_exponent(defs: &ValueDefs<'_>, operand: ValueId) -> bool {
    matches!(
        defs.inst(operand).map(|inst| &inst.op),
        Some(&IrOp::Binary { op: BinaryOp::Shl, rhs, .. })
            if defs.constant(rhs) == Some(MANTISSA_BITS)
    )
}

fn peel_bitcasts(defs: &ValueDefs<'_>, mut value: ValueId) -> ValueId {
    for _ in 0..8 {
        match defs.inst(value).map(|inst| &inst.op) {
            Some(&IrOp::Bitcast { value: inner }) => value = inner,
            _ => break,
        }
    }
    value
}

fn is_shift_right_by_one(defs: &ValueDefs<'_>, operand: ValueId) -> bool {
    let raw = peel_bitcasts(defs, operand);
    matches!(
        defs.inst(raw).map(|inst| &inst.op),
        Some(&IrOp::Binary {
            op: BinaryOp::ShrArith | BinaryOp::ShrLogical,
            rhs,
            ..
        }) if defs.constant(rhs) == Some(1)
    )
}

pub(crate) fn is_float_bit_add_sub(
    defs: &ValueDefs<'_>,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> bool {
    if [lhs, rhs].into_iter().any(|operand| {
        scales_float_exponent(defs, operand) || defs.constant(operand).is_some_and(is_exponent_bias)
    }) {
        return true;
    }
    match op {
        BinaryOp::Add => {
            (defs
                .constant(lhs)
                .is_some_and(|c| (SQRT_MAGIC_LOW..=SQRT_MAGIC_HIGH).contains(&c))
                && is_shift_right_by_one(defs, rhs))
                || (defs
                    .constant(rhs)
                    .is_some_and(|c| (SQRT_MAGIC_LOW..=SQRT_MAGIC_HIGH).contains(&c))
                    && is_shift_right_by_one(defs, lhs))
        }
        BinaryOp::Sub => {
            (defs
                .constant(lhs)
                .is_some_and(|c| (RSQRT_MAGIC_LOW..=RSQRT_MAGIC_HIGH).contains(&c))
                && is_shift_right_by_one(defs, rhs))
                || defs
                    .constant(lhs)
                    .is_some_and(|c| (RCP_MAGIC_LOW..=RCP_MAGIC_HIGH).contains(&c))
        }
        _ => false,
    }
}

fn selects_single_bit(defs: &ValueDefs<'_>, operand: ValueId) -> bool {
    matches!(
        defs.inst(operand).map(|inst| &inst.op),
        Some(&IrOp::Binary { op: BinaryOp::Shl, lhs, .. }) if defs.constant(lhs) == Some(1)
    )
}

pub(crate) fn integer_binary_evidence(
    defs: &ValueDefs<'_>,
    op: BinaryOp,
    scalar: ScalarType,
    other: ValueId,
) -> Option<Evidence> {
    let constant = defs.constant(other);
    match op {
        BinaryOp::Min | BinaryOp::Max => None,
        BinaryOp::BitAnd
            if constant.is_some_and(|mask| {
                mask == 0 || preserves_register_lanes(mask) || is_packed_half_sign(mask)
            }) =>
        {
            None
        }
        BinaryOp::BitOr | BinaryOp::BitXor if constant.is_some_and(is_packed_half_sign) => None,
        BinaryOp::BitAnd if selects_single_bit(defs, other) => {
            Some(NumericUse::Integer.conclusive())
        }
        BinaryOp::BitAnd if constant.is_some() => Some(Evidence {
            numeric: NumericUse::Integer,
            conclusive: constant.is_some_and(|mask| mask != 1 && discards_exponent(mask)),
        }),
        BinaryOp::ShrLogical => Some(NumericUse::Unsigned.suggestive()),
        BinaryOp::ShrArith => Some(NumericUse::Signed.conclusive()),
        BinaryOp::Div | BinaryOp::Rem | BinaryOp::MulHigh => {
            ordered_use(scalar).map(NumericUse::suggestive)
        }
        _ => arithmetic_use(scalar).map(NumericUse::suggestive),
    }
}
