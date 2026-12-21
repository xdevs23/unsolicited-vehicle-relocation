// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BinaryOp, IrInst, IrModule, IrOp, IrType, ScalarType, SubgroupOp, ValueId, WaveSize,
};

use crate::emit_cast::{bit_width, is_float};
use crate::policy_scan::{ModuleUsage, ScanCtx, const_uint_value};
use crate::types::WAVE32_LANES;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CrossHalfUsage {
    #[default]
    None,
    ActiveLanes,
    LaneIndex,
}

impl CrossHalfUsage {
    pub(crate) fn note(&mut self, observed: Self) {
        if *self == Self::None || observed == Self::LaneIndex {
            *self = observed;
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum WaveWidthSensitivity {
    #[default]
    Invariant,
    LaneIdOnly,
    WaveWidthDependent,
}

impl WaveWidthSensitivity {
    pub(crate) fn note(&mut self, observed: Self) {
        if *self == Self::Invariant || observed == Self::WaveWidthDependent {
            *self = observed;
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupUsage {
    pub full_ops: bool,
    pub quad_ops: bool,
    pub width_sensitivity: WaveWidthSensitivity,
    pub cross_half: CrossHalfUsage,
}

impl SubgroupUsage {
    pub(crate) fn note_full_op(&mut self, sensitivity: WaveWidthSensitivity) {
        self.full_ops = true;
        self.width_sensitivity.note(sensitivity);
    }
}

pub(crate) fn scan_subgroup_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    result: Option<ValueId>,
    sub_op: SubgroupOp,
    args: &[ValueId],
) {
    let sg = &mut usage.subgroup_usage;
    let ops = match sub_op {
        SubgroupOp::QuadSwapX
        | SubgroupOp::QuadSwapY
        | SubgroupOp::QuadSwapDiagonal
        | SubgroupOp::QuadBroadcast => {
            sg.quad_ops = true;
            SubgroupOperationFlags::BASIC | SubgroupOperationFlags::QUAD
        }
        SubgroupOp::Ballot => {
            sg.note_full_op(WaveWidthSensitivity::WaveWidthDependent);
            SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT
        }
        SubgroupOp::Broadcast => {
            sg.note_full_op(WaveWidthSensitivity::WaveWidthDependent);
            let below_w32 = args
                .get(1)
                .and_then(|&lane| const_uint_value(ctx.const_ints, lane))
                .is_some_and(|lane| lane < u64::from(WAVE32_LANES));
            let narrow_reduction =
                result.is_some_and(|id| usage.narrow_broadcast_identities.contains_key(&id));
            let kind = if below_w32 || narrow_reduction {
                CrossHalfUsage::ActiveLanes
            } else {
                CrossHalfUsage::LaneIndex
            };
            sg.cross_half.note(kind);
            SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT
        }
        SubgroupOp::BroadcastFirst => {
            sg.note_full_op(WaveWidthSensitivity::WaveWidthDependent);
            let mut flags = SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT;
            if args.len() >= 2 {
                flags.insert(SubgroupOperationFlags::SHUFFLE);
            }
            flags
        }
        SubgroupOp::Shuffle => {
            sg.note_full_op(WaveWidthSensitivity::WaveWidthDependent);
            sg.cross_half.note(CrossHalfUsage::LaneIndex);
            SubgroupOperationFlags::BASIC | SubgroupOperationFlags::SHUFFLE
        }
        SubgroupOp::IntraHalfShuffle => {
            sg.note_full_op(WaveWidthSensitivity::Invariant);
            SubgroupOperationFlags::BASIC | SubgroupOperationFlags::SHUFFLE
        }
        SubgroupOp::Any | SubgroupOp::All => {
            sg.note_full_op(WaveWidthSensitivity::WaveWidthDependent);
            sg.cross_half.note(CrossHalfUsage::ActiveLanes);
            SubgroupOperationFlags::BASIC | SubgroupOperationFlags::VOTE
        }
        SubgroupOp::LaneId => {
            sg.note_full_op(WaveWidthSensitivity::LaneIdOnly);
            SubgroupOperationFlags::BASIC
        }
    };
    usage.subgroup_ops.insert(ops);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NarrowBroadcastIdentity {
    SelfValue(ValueId),
    ConstBits(u64),
}

const fn ir_scalar(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => Some(s),
    }
}

const fn same_shape_and_width(a: IrType, b: IrType) -> bool {
    match (a, b) {
        (IrType::Scalar(sa), IrType::Scalar(sb)) => bit_width(sa) == bit_width(sb),
        (
            IrType::Vector {
                lanes: la,
                scalar: sa,
            },
            IrType::Vector {
                lanes: lb,
                scalar: sb,
            },
        ) => la == lb && bit_width(sa) == bit_width(sb),
        _ => false,
    }
}

fn strip_bitcasts(mut id: ValueId, bitcast_src: &BTreeMap<ValueId, ValueId>) -> ValueId {
    let mut steps = 0usize;
    let limit = bitcast_src.len();
    while let Some(&src) = bitcast_src.get(&id) {
        if steps >= limit {
            break;
        }
        id = src;
        steps += 1;
    }
    id
}

fn value_comes_from_intra_half_reduction(root: ValueId, defs: &BTreeMap<ValueId, &IrInst>) -> bool {
    let mut pending = vec![root];
    let mut visited = BTreeSet::from([root]);
    while let Some(id) = pending.pop() {
        let Some(&inst) = defs.get(&id) else {
            continue;
        };
        match &inst.op {
            IrOp::Subgroup {
                op:
                    SubgroupOp::IntraHalfShuffle
                    | SubgroupOp::QuadSwapX
                    | SubgroupOp::QuadSwapY
                    | SubgroupOp::QuadSwapDiagonal
                    | SubgroupOp::QuadBroadcast,
                ..
            } => return true,
            IrOp::Bitcast { value } => {
                if visited.insert(*value) {
                    pending.push(*value);
                }
            }
            IrOp::Select {
                if_true, if_false, ..
            } => {
                for v in [*if_true, *if_false] {
                    if visited.insert(v) {
                        pending.push(v);
                    }
                }
            }
            IrOp::Binary { lhs, rhs, .. } => {
                for v in [*lhs, *rhs] {
                    if visited.insert(v) {
                        pending.push(v);
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn combine_identity(
    op: BinaryOp,
    broadcast_type: IrType,
    val_type: IrType,
    op_type: IrType,
    val_id: ValueId,
) -> Option<NarrowBroadcastIdentity> {
    if !same_shape_and_width(broadcast_type, op_type) {
        return None;
    }
    let broadcast_scalar = ir_scalar(broadcast_type)?;
    let op_scalar = ir_scalar(op_type)?;
    match op {
        BinaryOp::Min | BinaryOp::Max => match op_scalar {
            ScalarType::Bool => None,
            _ if val_type == broadcast_type => Some(NarrowBroadcastIdentity::SelfValue(val_id)),
            _ => None,
        },
        BinaryOp::BitAnd | BinaryOp::BitOr => {
            if is_float(op_scalar) || val_type != broadcast_type {
                None
            } else {
                Some(NarrowBroadcastIdentity::SelfValue(val_id))
            }
        }
        BinaryOp::Add => match op_scalar {
            ScalarType::Bool => None,
            ScalarType::F16 => Some(NarrowBroadcastIdentity::ConstBits(0x8000)),
            ScalarType::F32 => Some(NarrowBroadcastIdentity::ConstBits(u64::from(
                (-0.0_f32).to_bits(),
            ))),
            ScalarType::F64 => Some(NarrowBroadcastIdentity::ConstBits((-0.0_f64).to_bits())),
            _ => Some(NarrowBroadcastIdentity::ConstBits(0)),
        },
        BinaryOp::BitXor => {
            if is_float(op_scalar) {
                None
            } else {
                Some(NarrowBroadcastIdentity::ConstBits(0))
            }
        }
        BinaryOp::Mul => match op_scalar {
            ScalarType::I16
            | ScalarType::U16
            | ScalarType::I32
            | ScalarType::U32
            | ScalarType::I64
            | ScalarType::U64 => {
                if is_float(broadcast_scalar) {
                    None
                } else {
                    Some(NarrowBroadcastIdentity::ConstBits(1))
                }
            }
            ScalarType::F16 => Some(NarrowBroadcastIdentity::ConstBits(0x3C00)),
            ScalarType::F32 => Some(NarrowBroadcastIdentity::ConstBits(u64::from(
                1.0_f32.to_bits(),
            ))),
            ScalarType::F64 => Some(NarrowBroadcastIdentity::ConstBits(1.0_f64.to_bits())),
            ScalarType::Bool => None,
        },
        BinaryOp::Sub
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::Shl
        | BinaryOp::ShrLogical
        | BinaryOp::ShrArith
        | BinaryOp::MulLegacy
        | BinaryOp::MulHigh => None,
    }
}

fn classify_narrow_broadcast(
    res_id: ValueId,
    val_id: ValueId,
    res_type: IrType,
    defs: &BTreeMap<ValueId, &IrInst>,
    bitcast_src: &BTreeMap<ValueId, ValueId>,
    uses: &BTreeMap<ValueId, Vec<&IrInst>>,
) -> Option<NarrowBroadcastIdentity> {
    let val_type = defs.get(&val_id)?.result_type;
    let val_root = strip_bitcasts(val_id, bitcast_src);
    if !value_comes_from_intra_half_reduction(val_root, defs) {
        return None;
    }
    let mut pending = vec![res_id];
    let mut visited = BTreeSet::from([res_id]);
    let mut resolved: Option<NarrowBroadcastIdentity> = None;

    while let Some(current) = pending.pop() {
        let current_uses = uses.get(&current)?;
        if current_uses.is_empty() {
            return None;
        }
        for &use_inst in current_uses {
            match &use_inst.op {
                IrOp::Bitcast { value } if *value == current => {
                    let bc_id = use_inst.result?;
                    if !same_shape_and_width(res_type, use_inst.result_type) {
                        return None;
                    }
                    if visited.insert(bc_id) {
                        pending.push(bc_id);
                    }
                }
                IrOp::Binary { op, lhs, rhs } => {
                    let matches_lhs = *lhs == current
                        && *rhs != current
                        && strip_bitcasts(*rhs, bitcast_src) == val_root;
                    let matches_rhs = *rhs == current
                        && *lhs != current
                        && strip_bitcasts(*lhs, bitcast_src) == val_root;
                    if !matches_lhs && !matches_rhs {
                        return None;
                    }
                    let ident =
                        combine_identity(*op, res_type, val_type, use_inst.result_type, val_id)?;
                    match resolved {
                        None => resolved = Some(ident),
                        Some(prev) if prev == ident => {}
                        Some(_) => return None,
                    }
                }
                _ => return None,
            }
        }
    }

    resolved
}

pub(crate) fn collect_narrow_broadcast_identities(
    module: &IrModule,
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
) -> BTreeMap<ValueId, NarrowBroadcastIdentity> {
    if module.wave_size != WaveSize::Wave64 {
        return BTreeMap::new();
    }

    let mut candidates = Vec::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(res_id) = inst.result
                && let IrOp::Subgroup {
                    op: SubgroupOp::Broadcast,
                    args,
                } = &inst.op
                && args.len() == 2
                && const_uint_value(const_ints, args[1]) == Some(u64::from(WAVE32_LANES))
            {
                candidates.push((res_id, args[0], inst.result_type));
            }
        }
    }

    if candidates.is_empty() {
        return BTreeMap::new();
    }

    let mut defs = BTreeMap::new();
    let mut bitcast_src = BTreeMap::new();
    let mut uses: BTreeMap<ValueId, Vec<&IrInst>> = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(res_id) = inst.result {
                defs.extend([(res_id, inst)]);
                if let IrOp::Bitcast { value } = inst.op {
                    bitcast_src.extend([(res_id, value)]);
                }
            }
            inst.op.visit_uses(&mut |used| {
                uses.entry(used).or_default().push(inst);
            });
        }
    }

    let mut out = BTreeMap::new();
    for (res_id, val_id, res_type) in candidates {
        if let Some(identity) =
            classify_narrow_broadcast(res_id, val_id, res_type, &defs, &bitcast_src, &uses)
        {
            out.extend([(res_id, identity)]);
        }
    }
    out
}
