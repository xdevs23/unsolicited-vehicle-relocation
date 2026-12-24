// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{AtomicOp, BlockId, BuiltInKind, IrType, ScalarType, SubgroupOp, ValueId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InterpValue {
    pub ty: IrType,
    pub lanes: [u64; 4],
}

impl InterpValue {
    pub(crate) fn scalar(ty: IrType, bits: u64) -> Option<Self> {
        let scalar = interp_scalar(ty)?;
        let count = usize::from(interp_lanes(ty)?);
        let masked = bits & interp_mask(scalar);
        let mut lanes = [0u64; 4];
        for slot in lanes.iter_mut().take(count) {
            *slot = masked;
        }
        Some(Self { ty, lanes })
    }

    pub(crate) fn as_bool(self) -> Option<bool> {
        if self.ty == IrType::Scalar(ScalarType::Bool) {
            Some((self.lanes[0] & 1) != 0)
        } else {
            None
        }
    }

    pub(crate) fn as_u64(self) -> Option<u64> {
        match self.ty {
            IrType::Scalar(s) if interp_is_int(s) => Some(self.lanes[0] & interp_mask(s)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct InterpInput {
    pub inputs: BTreeMap<u32, InterpValue>,
    pub builtins: BTreeMap<BuiltInKind, InterpValue>,
    pub root_constants: BTreeMap<(u32, u32), InterpValue>,
    pub buffers: BTreeMap<u32, BTreeMap<u64, u8>>,
    pub shared: BTreeMap<u64, u8>,
    pub global: BTreeMap<u64, u8>,
    pub lane_id: u32,
    pub max_steps: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InterpOutput {
    pub outputs: BTreeMap<u32, InterpValue>,
    pub builtin_outputs: BTreeMap<BuiltInKind, InterpValue>,
    pub buffers: BTreeMap<u32, BTreeMap<u64, u8>>,
    pub shared: BTreeMap<u64, u8>,
    pub global: BTreeMap<u64, u8>,
    pub demoted: bool,
    pub barriers: usize,
    pub terminated_by_return: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InterpError {
    MissingBlock(BlockId),
    MissingValue(ValueId),
    MissingInput(BlockId, usize),
    EvalFailed(BlockId, usize),
    StepLimitExceeded,
    MissingPhiIncoming(BlockId, BlockId),
}

pub(crate) const fn interp_width(s: ScalarType) -> u32 {
    match s {
        ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => 16,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 32,
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => 64,
    }
}

pub(crate) const fn interp_mask(s: ScalarType) -> u64 {
    match s {
        ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => 0xFFFF,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 0xFFFF_FFFF,
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => u64::MAX,
    }
}

pub(crate) const fn interp_is_int(s: ScalarType) -> bool {
    matches!(
        s,
        ScalarType::I16
            | ScalarType::U16
            | ScalarType::I32
            | ScalarType::U32
            | ScalarType::I64
            | ScalarType::U64
    )
}

pub(crate) const fn interp_is_signed(s: ScalarType) -> bool {
    matches!(s, ScalarType::I16 | ScalarType::I32 | ScalarType::I64)
}

pub(crate) const fn interp_scalar(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => Some(s),
    }
}

pub(crate) const fn interp_lanes(ty: IrType) -> Option<u8> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(_) => Some(1),
        IrType::Vector { lanes, .. } => Some(lanes),
    }
}

pub(crate) const fn sext(bits: u64, width: u32) -> i64 {
    let shift = 64 - width;
    i64::from_ne_bytes(bits.wrapping_shl(shift).to_ne_bytes()).wrapping_shr(shift)
}

pub(crate) const fn i64_bits(v: i64, mask: u64) -> u64 {
    u64::from_ne_bytes(v.to_ne_bytes()) & mask
}

pub(crate) fn ref_eval_bitfield_extract(
    val: InterpValue,
    offset: InterpValue,
    count: InterpValue,
    signed: bool,
) -> Option<InterpValue> {
    let s = interp_scalar(val.ty)?;
    if !interp_is_int(s) {
        return None;
    }
    let width = interp_width(s);
    let mask = interp_mask(s);
    let off = u32::try_from(offset.as_u64()?).ok()?;
    let cnt = u32::try_from(count.as_u64()?).ok()?;
    if cnt == 0 {
        return InterpValue::scalar(val.ty, 0);
    }
    if off >= width || cnt > width || off.saturating_add(cnt) > width {
        return None;
    }
    let fmask = if cnt == 64 {
        u64::MAX
    } else {
        (1u64 << cnt) - 1
    };
    let lane_count = usize::from(interp_lanes(val.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(lane_count) {
        let bits = (val.lanes[i] >> off) & fmask;
        *slot = if signed {
            i64_bits(sext(bits, cnt), mask)
        } else {
            bits & mask
        };
    }
    Some(InterpValue { ty: val.ty, lanes })
}

pub(crate) fn ref_eval_bitfield_insert(
    base: InterpValue,
    insert: InterpValue,
    offset: InterpValue,
    count: InterpValue,
) -> Option<InterpValue> {
    if base.ty != insert.ty {
        return None;
    }
    let s = interp_scalar(base.ty)?;
    if !interp_is_int(s) {
        return None;
    }
    let width = interp_width(s);
    let mask = interp_mask(s);
    let off = u32::try_from(offset.as_u64()?).ok()?;
    let cnt = u32::try_from(count.as_u64()?).ok()?;
    if cnt == 0 {
        return Some(base);
    }
    if off >= width || cnt > width || off.saturating_add(cnt) > width {
        return None;
    }
    let fmask = if cnt == 64 {
        u64::MAX
    } else {
        (1u64 << cnt) - 1
    };
    let smask = (fmask << off) & mask;
    let lane_count = usize::from(interp_lanes(base.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(lane_count) {
        let ins = ((insert.lanes[i] & fmask) << off) & mask;
        *slot = ((base.lanes[i] & !smask) | ins) & mask;
    }
    Some(InterpValue { ty: base.ty, lanes })
}

pub(crate) fn ref_eval_select(
    cond: InterpValue,
    if_true: InterpValue,
    if_false: InterpValue,
) -> Option<InterpValue> {
    if if_true.ty != if_false.ty {
        return None;
    }
    let count = usize::from(interp_lanes(if_true.ty)?);
    let scalar_cond = cond.ty == IrType::Scalar(ScalarType::Bool);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        let take_true = (cond.lanes[if scalar_cond { 0 } else { i }] & 1) != 0;
        *slot = if take_true {
            if_true.lanes[i]
        } else {
            if_false.lanes[i]
        };
    }
    Some(InterpValue {
        ty: if_true.ty,
        lanes,
    })
}

pub(crate) fn ref_eval_convert(val: InterpValue, dst_ty: IrType) -> Option<InterpValue> {
    let (src_s, dst_s) = (interp_scalar(val.ty)?, interp_scalar(dst_ty)?);
    if src_s == ScalarType::Bool || dst_s == ScalarType::Bool {
        return None;
    }
    let count = usize::from(interp_lanes(val.ty)?);
    if interp_lanes(dst_ty)? != interp_lanes(val.ty)? {
        return None;
    }
    let src_w = interp_width(src_s);
    let src_m = interp_mask(src_s);
    let dst_m = interp_mask(dst_s);
    let mut lanes = [0u64; 4];
    for (slot, &raw) in lanes.iter_mut().zip(val.lanes.iter()).take(count) {
        let v = raw & src_m;
        *slot = if interp_is_int(src_s) && interp_is_int(dst_s) {
            if interp_is_signed(src_s) {
                i64_bits(sext(v, src_w), dst_m)
            } else {
                v & dst_m
            }
        } else if src_s == ScalarType::F32 && dst_s == ScalarType::F64 {
            f64::from(f32::from_bits(u32::try_from(v).ok()?)).to_bits()
        } else {
            return None;
        };
    }
    Some(InterpValue { ty: dst_ty, lanes })
}

pub(crate) fn ref_eval_bitcast(val: InterpValue, dst_ty: IrType) -> Option<InterpValue> {
    let (src_s, dst_s) = (interp_scalar(val.ty)?, interp_scalar(dst_ty)?);
    if src_s == ScalarType::Bool || dst_s == ScalarType::Bool {
        return None;
    }
    let (sl, dl) = (interp_lanes(val.ty)?, interp_lanes(dst_ty)?);
    if sl == dl && interp_width(src_s) == interp_width(dst_s) {
        let dm = interp_mask(dst_s);
        let mut lanes = [0u64; 4];
        for (slot, &src) in lanes.iter_mut().zip(val.lanes.iter()).take(usize::from(dl)) {
            *slot = src & dm;
        }
        return Some(InterpValue { ty: dst_ty, lanes });
    }
    None
}

pub(crate) fn read_bytes(mem: &BTreeMap<u64, u8>, base: u64, ty: IrType) -> Option<InterpValue> {
    let scalar = interp_scalar(ty)?;
    let count = usize::from(interp_lanes(ty)?);
    let elem_bytes = u64::from(interp_width(scalar)).div_ceil(8);
    let mask = interp_mask(scalar);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        let mut val = 0u64;
        let lane_base = base.checked_add(u64::try_from(i).ok()?.checked_mul(elem_bytes)?)?;
        for b in 0..elem_bytes {
            let byte = match mem.get(&lane_base.checked_add(b)?) {
                Some(&byte) => byte,
                None => 0,
            };
            val |= u64::from(byte) << (b * 8);
        }
        *slot = val & mask;
    }
    Some(InterpValue { ty, lanes })
}

pub(crate) fn write_bytes(mem: &mut BTreeMap<u64, u8>, base: u64, val: InterpValue) -> Option<()> {
    let scalar = interp_scalar(val.ty)?;
    let count = usize::from(interp_lanes(val.ty)?);
    let elem_bytes = u64::from(interp_width(scalar)).div_ceil(8);
    for (i, &lane) in val.lanes.iter().enumerate().take(count) {
        let lane_base = base.checked_add(u64::try_from(i).ok()?.checked_mul(elem_bytes)?)?;
        for b in 0..elem_bytes {
            let byte = u8::try_from((lane >> (b * 8)) & 0xFF).ok()?;
            mem.extend([(lane_base.checked_add(b)?, byte)]);
        }
    }
    Some(())
}

pub(crate) fn apply_atomic_u32(op: AtomicOp, old: u32, val: u32) -> u32 {
    match op {
        AtomicOp::Exchange => val,
        AtomicOp::Add => old.wrapping_add(val),
        AtomicOp::Sub | AtomicOp::CSub => old.wrapping_sub(val),
        AtomicOp::SMin => {
            let a = i32::from_ne_bytes(old.to_ne_bytes());
            let b = i32::from_ne_bytes(val.to_ne_bytes());
            u32::from_ne_bytes(a.min(b).to_ne_bytes())
        }
        AtomicOp::UMin => old.min(val),
        AtomicOp::SMax => {
            let a = i32::from_ne_bytes(old.to_ne_bytes());
            let b = i32::from_ne_bytes(val.to_ne_bytes());
            u32::from_ne_bytes(a.max(b).to_ne_bytes())
        }
        AtomicOp::UMax => old.max(val),
        AtomicOp::And => old & val,
        AtomicOp::Or => old | val,
        AtomicOp::Xor => old ^ val,
        AtomicOp::IncWrap => {
            if old >= val {
                0
            } else {
                old.wrapping_add(1)
            }
        }
        AtomicOp::DecWrap => {
            if old == 0 || old > val {
                val
            } else {
                old.wrapping_sub(1)
            }
        }
        AtomicOp::FMin => f32::from_bits(old).min(f32::from_bits(val)).to_bits(),
        AtomicOp::FMax => f32::from_bits(old).max(f32::from_bits(val)).to_bits(),
    }
}

pub(crate) fn ref_eval_subgroup(
    op: SubgroupOp,
    first_arg: Option<InterpValue>,
    lane_id: u32,
    demoted: bool,
) -> Option<u64> {
    Some(match op {
        SubgroupOp::LaneId => u64::from(lane_id),
        SubgroupOp::Ballot => {
            if first_arg?.as_bool()? && !demoted {
                1u64 << (lane_id & 63)
            } else {
                0
            }
        }
        SubgroupOp::Any | SubgroupOp::All => u64::from(first_arg?.as_bool()? && !demoted),
        _ => first_arg?.lanes[0],
    })
}
