// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    AtomicOp, BinaryOp, BuiltInKind, ComparePredicate, IrInst, IrOp, ResourceRef, SamplerRef,
    ScalarType, SubgroupOp, SubgroupReduceOp, ValueId,
};

use crate::texel_float_flow::FloatFlow;
use crate::texel_numeric::{
    Evidence, NumericUse, arithmetic_use, assembles_half_float, discards_exponent,
    discards_half_exponent, field_mask, integer_binary_evidence, is_bitwise, is_field_extract,
    is_float, is_float_bit_add_sub, is_float_special, is_half_field_extract, is_half_field_shift,
    is_half_float_special, is_plausible_float, is_plausible_half_float, is_shift,
    is_shifted_float_special, is_shifted_half_special, is_signed_zero, merges_float_field,
    ordered_use, shifts_float_field, unary_evidence,
};
use crate::texel_reads::ValueUsers;
use crate::texel_walk::{Carrier, RegisterBits, ValueDefs, is_packed_16bit_vector, scalar_of};

const fn atomic_evidence(op: AtomicOp) -> Option<Evidence> {
    let numeric = match op {
        AtomicOp::Exchange | AtomicOp::SMin | AtomicOp::SMax | AtomicOp::UMin | AtomicOp::UMax => {
            return None;
        }
        AtomicOp::FMin | AtomicOp::FMax => return Some(NumericUse::Float.conclusive()),
        AtomicOp::Add
        | AtomicOp::Sub
        | AtomicOp::CSub
        | AtomicOp::And
        | AtomicOp::Or
        | AtomicOp::Xor
        | AtomicOp::IncWrap
        | AtomicOp::DecWrap => NumericUse::Integer,
    };
    Some(numeric.suggestive())
}

const fn reduce_evidence(op: SubgroupReduceOp, scalar: ScalarType) -> Option<Evidence> {
    if matches!(op, SubgroupReduceOp::Min | SubgroupReduceOp::Max) && !is_float(scalar) {
        return None;
    }
    match (op, arithmetic_use(scalar)) {
        (SubgroupReduceOp::BitAnd | SubgroupReduceOp::BitOr, Some(numeric)) => {
            Some(numeric.conclusive())
        }
        (_, Some(NumericUse::Float)) => Some(NumericUse::Float.conclusive()),
        (_, Some(numeric)) => Some(numeric.suggestive()),
        (_, None) => None,
    }
}

fn indexes_resource(resource: ResourceRef, value: ValueId) -> bool {
    matches!(resource, ResourceRef::Heap { index, .. } if index == value)
}

fn reads_as_address(op: &IrOp, value: ValueId) -> bool {
    let is = |candidate: ValueId| candidate == value;
    match *op {
        IrOp::BufferLoad {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferFormatLoad {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferStore {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferMaskedStore {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferFormatStore {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferAtomic {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferAtomicCompareExchange {
            buffer,
            byte_offset,
            ..
        } => is(byte_offset) || indexes_resource(buffer, value),
        IrOp::SharedLoad { byte_offset }
        | IrOp::SharedStore { byte_offset, .. }
        | IrOp::SharedAtomic { byte_offset, .. }
        | IrOp::SharedAtomicCompareExchange { byte_offset, .. }
        | IrOp::LoadCodeData { byte_offset } => is(byte_offset),
        IrOp::ImageSample {
            texture, sampler, ..
        }
        | IrOp::ImageGather {
            texture, sampler, ..
        }
        | IrOp::ImageQueryLod {
            texture, sampler, ..
        } => {
            indexes_resource(texture, value)
                || matches!(sampler, SamplerRef::Heap { index, .. } if is(index))
        }
        IrOp::BufferStride { buffer, .. }
        | IrOp::BufferByteLength { buffer }
        | IrOp::BufferGuestAddress { buffer } => indexes_resource(buffer, value),
        IrOp::ImageQuerySize { texture, lod, .. } => is(lod) || indexes_resource(texture, value),
        IrOp::ImageLoad {
            texture,
            coords,
            sample,
            lod,
            ..
        } => {
            is(coords)
                || sample.is_some_and(is)
                || lod.is_some_and(is)
                || indexes_resource(texture, value)
        }
        IrOp::ImageStore {
            texture,
            coords,
            sample,
            ..
        }
        | IrOp::ImageAtomic {
            texture,
            coords,
            sample,
            ..
        }
        | IrOp::ImageAtomicCompareExchange {
            texture,
            coords,
            sample,
            ..
        } => is(coords) || sample.is_some_and(is) || indexes_resource(texture, value),
        _ => false,
    }
}

fn classify_half_operand_use(
    defs: &ValueDefs<'_>,
    op: BinaryOp,
    scalar: ScalarType,
    other: ValueId,
    lane: RegisterBits,
) -> Option<Evidence> {
    if is_shift(op) {
        let shift = defs.constant(other);
        if shift.is_some_and(|amount| is_half_field_shift(lane, amount)) {
            return Some(NumericUse::Float.conclusive());
        }
        return match op {
            BinaryOp::ShrArith => {
                if lane == RegisterBits::Low && shift.is_some_and(|amount| amount >= 16) {
                    None
                } else {
                    Some(NumericUse::Signed.conclusive())
                }
            }
            _ => None,
        };
    }
    let constant = defs.constant(other).map(|bits| lane.select(bits));
    match (op, constant) {
        (BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor, Some(bits))
            if assembles_half_float(op, bits) =>
        {
            Some(NumericUse::Float.conclusive())
        }
        (BinaryOp::BitAnd, Some(mask)) => {
            (mask != 0 && discards_half_exponent(mask)).then_some(Evidence {
                numeric: NumericUse::Integer,
                conclusive: mask != 1,
            })
        }
        (BinaryOp::BitOr | BinaryOp::BitXor, Some(bits)) => {
            (bits != 0).then(|| NumericUse::Integer.suggestive())
        }
        (BinaryOp::BitOr, None) => None,
        _ => integer_binary_evidence(defs, op, scalar, other),
    }
}

fn classify_field_extract(
    defs: &ValueDefs<'_>,
    (offset, count): (ValueId, ValueId),
    signed: bool,
    carrier: Carrier,
    texel: RegisterBits,
) -> Option<Evidence> {
    let field = defs.constant(offset).zip(defs.constant(count));
    let numeric = if signed {
        NumericUse::Signed
    } else {
        NumericUse::Unsigned
    };
    let mask = field.map(|(offset, count)| field_mask(offset, count));
    if texel == RegisterBits::Low {
        if let Some((off, cnt)) = field {
            let lane_off = if carrier.bits == RegisterBits::High {
                off.checked_sub(16)
            } else {
                (off < 16).then_some(off)
            };
            if lane_off.is_some_and(|o| is_half_field_extract(o, cnt)) {
                return Some(NumericUse::Float.conclusive());
            }
        }
        let lane_mask = carrier.bits.select(mask?);
        return (lane_mask != 0 && discards_half_exponent(lane_mask)).then_some(Evidence {
            numeric,
            conclusive: lane_mask != 1,
        });
    }
    if field.is_some_and(|(offset, count)| is_field_extract(offset, count)) {
        return Some(NumericUse::Float.conclusive());
    }
    Some(Evidence {
        numeric,
        conclusive: mask.is_some_and(|m| m != 0 && m != 1 && discards_exponent(m)),
    })
}

fn feeds_float_bit_add_sub(defs: &ValueDefs<'_>, users: &ValueUsers<'_>, mut val: ValueId) -> bool {
    for _ in 0..8 {
        let mut next_bitcast = None;
        for &user in users.of_value(val) {
            match user.op {
                IrOp::Binary {
                    op: op @ (BinaryOp::Add | BinaryOp::Sub),
                    lhs,
                    rhs,
                } if is_float_bit_add_sub(defs, op, lhs, rhs) => return true,
                IrOp::Bitcast { .. } => next_bitcast = user.result,
                _ => {}
            }
        }
        match next_bitcast {
            Some(next) => val = next,
            None => return false,
        }
    }
    false
}

fn classify_binary_use(
    defs: &ValueDefs<'_>,
    users: &ValueUsers<'_>,
    float_flow: &FloatFlow,
    inst: &IrInst,
    carrier: Carrier,
    scalar: ScalarType,
    texel: RegisterBits,
) -> Option<Evidence> {
    let IrOp::Binary { op: bop, lhs, rhs } = inst.op else {
        return None;
    };
    if is_float(scalar) {
        return Some(NumericUse::Float.conclusive());
    }
    if is_shift(bop) && carrier.value == rhs {
        return Some(NumericUse::Unsigned.conclusive());
    }
    let other = if carrier.value == lhs { rhs } else { lhs };
    if texel != RegisterBits::Low {
        if matches!(bop, BinaryOp::Add | BinaryOp::Sub) && is_float_bit_add_sub(defs, bop, lhs, rhs)
        {
            return Some(NumericUse::Float.conclusive());
        }
        let reads_float_field = if is_shift(bop) {
            shifts_float_field(defs, other)
                || (matches!(bop, BinaryOp::ShrLogical | BinaryOp::ShrArith)
                    && defs.constant(other) == Some(1)
                    && inst
                        .result
                        .is_some_and(|result| feeds_float_bit_add_sub(defs, users, result)))
        } else {
            is_bitwise(bop) && merges_float_field(defs, bop, other)
        };
        if reads_float_field {
            return Some(NumericUse::Float.conclusive());
        }
    }
    let tracks_float_bits = matches!(
        bop,
        BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Min
            | BinaryOp::Max
            | BinaryOp::ShrArith
            | BinaryOp::ShrLogical
            | BinaryOp::Shl
    );
    if tracks_float_bits
        && inst
            .result
            .is_some_and(|result| float_flow.feeds_float(result, texel))
    {
        return Some(NumericUse::Float.suggestive());
    }
    if texel == RegisterBits::Low {
        return classify_half_operand_use(defs, bop, scalar, other, carrier.bits);
    }
    integer_binary_evidence(defs, bop, scalar, other)
}

fn classify_compare_use(
    defs: &ValueDefs<'_>,
    predicate: ComparePredicate,
    scalar: ScalarType,
    other: ValueId,
    lane: RegisterBits,
    texel: RegisterBits,
) -> Option<Evidence> {
    if is_float(scalar) {
        return Some(NumericUse::Float.conclusive());
    }
    let bits = defs.constant(other)?;
    if texel == RegisterBits::Low {
        let half = lane.select(bits);
        if is_half_float_special(half) || is_shifted_half_special(half) {
            return Some(NumericUse::Float.conclusive());
        }
        if is_plausible_half_float(half) {
            return None;
        }
    }
    if is_float_special(bits) || is_shifted_float_special(bits) {
        return Some(NumericUse::Float.conclusive());
    }
    if is_plausible_float(bits) {
        return None;
    }
    if matches!(predicate, ComparePredicate::Eq | ComparePredicate::Ne) {
        if is_signed_zero(bits) {
            return None;
        }
        return arithmetic_use(scalar).map(NumericUse::suggestive);
    }
    let sign_boundary = match scalar {
        ScalarType::I32 => [0, u32::MAX],
        ScalarType::I16 => [0, u32::from(u16::MAX)],
        ScalarType::U16 => [
            u32::from(i16::MIN.unsigned_abs()),
            u32::from(i16::MAX.unsigned_abs()),
        ],
        _ => [i32::MIN.unsigned_abs(), i32::MAX.unsigned_abs()],
    };
    if sign_boundary.contains(&bits) {
        return None;
    }
    ordered_use(scalar).map(NumericUse::conclusive)
}

pub(crate) fn classify_operand_use(
    defs: &ValueDefs<'_>,
    users: &ValueUsers<'_>,
    float_flow: &FloatFlow,
    inst: &IrInst,
    carrier: Carrier,
    texel: RegisterBits,
) -> Option<Evidence> {
    let value = carrier.value;
    let scalar = defs.scalar(value)?;
    if texel == RegisterBits::All && scalar == ScalarType::F16 {
        return Some(NumericUse::Unsigned.conclusive());
    }
    match inst.op {
        IrOp::Bitcast { .. }
            if texel == RegisterBits::All && is_packed_16bit_vector(inst.result_type) =>
        {
            Some(NumericUse::Unsigned.conclusive())
        }
        IrOp::Unary { op, .. } => unary_evidence(op, scalar),
        IrOp::Binary { .. } => {
            classify_binary_use(defs, users, float_flow, inst, carrier, scalar, texel)
        }
        IrOp::Fma { .. } => ordered_use(scalar).map(NumericUse::conclusive),
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let other = if value == lhs { rhs } else { lhs };
            classify_compare_use(defs, predicate, scalar, other, carrier.bits, texel)
        }
        IrOp::BitFieldExtract {
            value: extracted,
            offset,
            count,
            signed,
        } => {
            if value == extracted {
                classify_field_extract(defs, (offset, count), signed, carrier, texel)
            } else {
                Some(NumericUse::Unsigned.conclusive())
            }
        }
        IrOp::BitFieldInsert { .. } => arithmetic_use(scalar).map(NumericUse::suggestive),
        IrOp::Convert { .. } => {
            let target = scalar_of(inst.result_type)?;
            (is_float(scalar) || is_float(target))
                .then(|| ordered_use(scalar))
                .flatten()
                .map(NumericUse::conclusive)
        }
        IrOp::Subgroup {
            op: SubgroupOp::Reduce(reduce),
            ..
        } => reduce_evidence(reduce, scalar),
        IrOp::ImageSample { coords, .. }
        | IrOp::ImageGather { coords, .. }
        | IrOp::ImageQueryLod { coords, .. }
            if coords == value =>
        {
            Some(NumericUse::Float.conclusive())
        }
        IrOp::StoreBuiltIn {
            kind: BuiltInKind::FragDepth | BuiltInKind::Position,
            value: written,
            ..
        }
        | IrOp::StoreMeshPosition { value: written, .. }
            if written == value =>
        {
            Some(NumericUse::Float.conclusive())
        }
        IrOp::BufferAtomic {
            op, value: operand, ..
        }
        | IrOp::SharedAtomic {
            op, value: operand, ..
        }
        | IrOp::GlobalAtomic {
            op, value: operand, ..
        }
        | IrOp::ImageAtomic {
            op, value: operand, ..
        } if operand == value => atomic_evidence(op),
        ref op => reads_as_address(op, value).then(|| NumericUse::Unsigned.conclusive()),
    }
}
