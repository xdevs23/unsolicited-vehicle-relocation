// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrInst, IrModule, IrOp, IrType, ScalarType, SubgroupOp, ValueId,
    WaveSize,
};

use crate::emit_cast::{bit_width, is_float};
use crate::policy_scan::{ModuleUsage, ScanCtx, const_uint_value};
use crate::policy_scan_active_mask::{is_active_lane_index, solve_active_masks};
use crate::types::WAVE32_LANES;

pub(crate) type ConstIntMap = BTreeMap<ValueId, (ScalarType, u64)>;
pub(crate) const WAVE32_LANE_COUNT: u64 = WAVE32_LANES as u64;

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

const fn is_quad_op(op: SubgroupOp) -> bool {
    matches!(
        op,
        SubgroupOp::QuadSwapX
            | SubgroupOp::QuadSwapY
            | SubgroupOp::QuadSwapDiagonal
            | SubgroupOp::QuadBroadcast
    )
}

pub(crate) fn scan_subgroup_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    result: Option<ValueId>,
    sub_op: SubgroupOp,
    args: &[ValueId],
) {
    let subgroup = &mut usage.subgroup_usage;
    if is_quad_op(sub_op) {
        subgroup.quad_ops = true;
        usage
            .subgroup_ops
            .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::QUAD);
        return;
    }
    let (sensitivity, extra_flags) = match sub_op {
        SubgroupOp::Ballot => (
            WaveWidthSensitivity::WaveWidthDependent,
            SubgroupOperationFlags::BALLOT,
        ),
        SubgroupOp::Broadcast => {
            let const_lane = args
                .get(1)
                .and_then(|&lane| const_uint_value(ctx.const_ints, lane));
            let within_wave32 = const_lane.is_some_and(|lane| lane < WAVE32_LANE_COUNT)
                || result.is_some_and(|id| usage.narrow_broadcast_identities.contains_key(&id));
            let cross_half = if within_wave32 {
                CrossHalfUsage::ActiveLanes
            } else {
                CrossHalfUsage::LaneIndex
            };
            subgroup.cross_half.note(cross_half);
            let flag = if const_lane.is_some() {
                SubgroupOperationFlags::BALLOT
            } else {
                SubgroupOperationFlags::SHUFFLE
            };
            (WaveWidthSensitivity::WaveWidthDependent, flag)
        }
        SubgroupOp::BroadcastFirst => {
            let extra = if args.len() >= 2 {
                SubgroupOperationFlags::BALLOT | SubgroupOperationFlags::SHUFFLE
            } else {
                SubgroupOperationFlags::BALLOT
            };
            (WaveWidthSensitivity::WaveWidthDependent, extra)
        }
        SubgroupOp::Shuffle => {
            subgroup.cross_half.note(CrossHalfUsage::LaneIndex);
            (
                WaveWidthSensitivity::WaveWidthDependent,
                SubgroupOperationFlags::SHUFFLE,
            )
        }
        SubgroupOp::IntraHalfShuffle => (
            WaveWidthSensitivity::Invariant,
            SubgroupOperationFlags::SHUFFLE,
        ),
        SubgroupOp::Any | SubgroupOp::All => {
            subgroup.cross_half.note(CrossHalfUsage::ActiveLanes);
            (
                WaveWidthSensitivity::WaveWidthDependent,
                SubgroupOperationFlags::VOTE,
            )
        }
        SubgroupOp::LaneId => (
            WaveWidthSensitivity::LaneIdOnly,
            SubgroupOperationFlags::empty(),
        ),
        _ => (
            WaveWidthSensitivity::Invariant,
            SubgroupOperationFlags::empty(),
        ),
    };
    subgroup.note_full_op(sensitivity);
    usage
        .subgroup_ops
        .insert(SubgroupOperationFlags::BASIC | extra_flags);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NarrowBroadcastIdentity {
    SelfValue(ValueId),
    BroadcastLaneZero(ValueId),
    ConstBits(u64),
    ActiveLaneShuffle,
}

const fn type_shape(ty: IrType) -> Option<(u8, ScalarType)> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(scalar) => Some((1, scalar)),
        IrType::Vector { lanes, scalar } => Some((lanes, scalar)),
    }
}

const fn same_shape_and_width(a: IrType, b: IrType) -> bool {
    matches!(
        (type_shape(a), type_shape(b)),
        (Some((lanes_a, scalar_a)), Some((lanes_b, scalar_b)))
            if lanes_a == lanes_b && bit_width(scalar_a) == bit_width(scalar_b)
    )
}

fn combine_identity(
    op: BinaryOp,
    broadcast_ty: IrType,
    value_ty: IrType,
    op_ty: IrType,
    self_identity: NarrowBroadcastIdentity,
) -> Option<NarrowBroadcastIdentity> {
    if !same_shape_and_width(broadcast_ty, op_ty) {
        return None;
    }
    let (_, broadcast_scalar) = type_shape(broadcast_ty)?;
    let (_, op_scalar) = type_shape(op_ty)?;
    match op {
        BinaryOp::Min | BinaryOp::Max
            if op_scalar != ScalarType::Bool && value_ty == broadcast_ty =>
        {
            Some(self_identity)
        }
        BinaryOp::BitAnd | BinaryOp::BitOr if !is_float(op_scalar) && value_ty == broadcast_ty => {
            Some(self_identity)
        }
        BinaryOp::Add if op_scalar != ScalarType::Bool => {
            Some(NarrowBroadcastIdentity::ConstBits(match op_scalar {
                ScalarType::F16 => 0x8000,
                ScalarType::F32 => u64::from((-0.0_f32).to_bits()),
                ScalarType::F64 => (-0.0_f64).to_bits(),
                _ => 0,
            }))
        }
        BinaryOp::BitXor if !is_float(op_scalar) => Some(NarrowBroadcastIdentity::ConstBits(0)),
        BinaryOp::Mul
            if op_scalar != ScalarType::Bool
                && (!is_float(broadcast_scalar) || is_float(op_scalar)) =>
        {
            Some(NarrowBroadcastIdentity::ConstBits(match op_scalar {
                ScalarType::F16 => 0x3C00,
                ScalarType::F32 => u64::from(1.0_f32.to_bits()),
                ScalarType::F64 => 1.0_f64.to_bits(),
                _ => 1,
            }))
        }
        _ => None,
    }
}

pub(crate) struct BroadcastScanGraph<'a> {
    pub(crate) defs: BTreeMap<ValueId, &'a IrInst>,
    pub(crate) uses: BTreeMap<ValueId, Vec<&'a IrInst>>,
    pub(crate) const_ints: &'a ConstIntMap,
}

impl BroadcastScanGraph<'_> {
    pub(crate) fn other_operand_if_const(
        &self,
        lhs: ValueId,
        rhs: ValueId,
        expected: u64,
    ) -> Option<ValueId> {
        if const_uint_value(self.const_ints, rhs) == Some(expected) {
            Some(lhs)
        } else if const_uint_value(self.const_ints, lhs) == Some(expected) {
            Some(rhs)
        } else {
            None
        }
    }

    pub(crate) fn binary_operands(
        &self,
        id: ValueId,
        target: BinaryOp,
    ) -> Option<(ValueId, ValueId)> {
        match self.defs.get(&id)?.op {
            IrOp::Binary { op, lhs, rhs } if op == target => Some((lhs, rhs)),
            _ => None,
        }
    }

    pub(crate) fn select_operands(&self, id: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
        match self.defs.get(&id)?.op {
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => Some((cond, if_true, if_false)),
            _ => None,
        }
    }

    pub(crate) fn compare_ne_zero_operand(&self, cond: ValueId) -> Option<ValueId> {
        match self.defs.get(&cond)?.op {
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs,
                rhs,
            } => self.other_operand_if_const(lhs, rhs, 0),
            _ => None,
        }
    }

    fn strip_bitcasts(&self, mut id: ValueId) -> ValueId {
        for _ in 0..self.defs.len() {
            match self.defs.get(&id).map(|inst| &inst.op) {
                Some(IrOp::Bitcast { value }) => id = *value,
                _ => break,
            }
        }
        id
    }

    fn comes_from_intra_half(&self, root: ValueId) -> bool {
        let mut pending = vec![root];
        let mut visited = BTreeSet::from([root]);
        while let Some(id) = pending.pop() {
            if let Some(&inst) = self.defs.get(&id) {
                match &inst.op {
                    IrOp::Subgroup { op, .. }
                        if *op == SubgroupOp::IntraHalfShuffle || is_quad_op(*op) =>
                    {
                        return true;
                    }
                    IrOp::Bitcast { value } if visited.insert(*value) => pending.push(*value),
                    IrOp::Select {
                        if_true: a,
                        if_false: b,
                        ..
                    }
                    | IrOp::Binary { lhs: a, rhs: b, .. } => {
                        for operand in [*a, *b] {
                            if visited.insert(operand) {
                                pending.push(operand);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }

    fn select_guarded(&self, value_id: Option<ValueId>, cond: ValueId) -> bool {
        if matches!(
            self.const_ints.get(&cond),
            Some((ScalarType::Bool, bits)) if *bits != 0
        ) {
            return true;
        }
        let Some(id) = value_id else {
            return false;
        };
        let Some(lane_uses) = self.uses.get(&id).filter(|users| !users.is_empty()) else {
            return false;
        };
        lane_uses.iter().all(|inst| {
            matches!(
                inst.op,
                IrOp::Select {
                    cond: select_cond,
                    if_true,
                    ..
                } if select_cond == cond && if_true == id
            )
        })
    }

    fn match_reduction_partner(
        &self,
        other_root: ValueId,
        value_id: ValueId,
        value_root: ValueId,
        select_input: Option<(ValueId, ValueId, ValueId)>,
        user_result: Option<ValueId>,
    ) -> Option<NarrowBroadcastIdentity> {
        let pick = |root: ValueId| {
            if root == value_root {
                Some(value_id)
            } else if let Some((cond, if_true, inner_root)) = select_input
                && root == inner_root
                && self.select_guarded(user_result, cond)
            {
                Some(if value_id == value_root {
                    if_true
                } else {
                    value_id
                })
            } else {
                None
            }
        };
        if let Some(self_val) = pick(other_root) {
            return Some(NarrowBroadcastIdentity::SelfValue(self_val));
        }
        let IrOp::Subgroup {
            op: SubgroupOp::Broadcast,
            args,
        } = &self.defs.get(&other_root)?.op
        else {
            return None;
        };
        if args.len() != 2 || const_uint_value(self.const_ints, args[1]) != Some(0) {
            return None;
        }
        pick(self.strip_bitcasts(args[0])).map(NarrowBroadcastIdentity::BroadcastLaneZero)
    }

    fn classify_narrow_broadcast(
        &self,
        result_id: ValueId,
        value_id: ValueId,
        result_ty: IrType,
    ) -> Option<NarrowBroadcastIdentity> {
        let value_ty = self.defs.get(&value_id)?.result_type;
        let value_root = self.strip_bitcasts(value_id);
        if !self.comes_from_intra_half(value_root) {
            return None;
        }
        let select_input = self
            .select_operands(value_root)
            .map(|(cond, if_true, _)| (cond, if_true, self.strip_bitcasts(if_true)));
        let mut pending = vec![result_id];
        let mut visited = BTreeSet::from([result_id]);
        let mut resolved = None;
        while let Some(current) = pending.pop() {
            let users = self.uses.get(&current).filter(|users| !users.is_empty())?;
            for &user in users {
                match &user.op {
                    IrOp::Bitcast { value } if *value == current => {
                        let bitcast_id = user
                            .result
                            .filter(|_| same_shape_and_width(result_ty, user.result_type))?;
                        if visited.insert(bitcast_id) {
                            pending.push(bitcast_id);
                        }
                    }
                    IrOp::Binary { op, lhs, rhs } if (*lhs == current) ^ (*rhs == current) => {
                        let other_operand = if *lhs == current { *rhs } else { *lhs };
                        let other_root = self.strip_bitcasts(other_operand);
                        let self_identity = self.match_reduction_partner(
                            other_root,
                            value_id,
                            value_root,
                            select_input,
                            user.result,
                        )?;
                        let identity = combine_identity(
                            *op,
                            result_ty,
                            value_ty,
                            user.result_type,
                            self_identity,
                        )?;
                        if resolved
                            .replace(identity)
                            .is_some_and(|prev| prev != identity)
                        {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
        }
        resolved
    }
}

pub(crate) fn collect_narrow_broadcast_identities(
    module: &IrModule,
    const_ints: &ConstIntMap,
) -> BTreeMap<ValueId, NarrowBroadcastIdentity> {
    if module.wave_size != WaveSize::Wave64 {
        return BTreeMap::new();
    }
    let mut lane32_broadcasts = Vec::new();
    let mut dynamic_broadcasts = Vec::new();
    let mut graph = BroadcastScanGraph {
        defs: BTreeMap::new(),
        uses: BTreeMap::new(),
        const_ints,
    };
    for inst in module.blocks.iter().flat_map(|block| &block.instructions) {
        if let Some(result_id) = inst.result {
            graph.defs.extend([(result_id, inst)]);
            if let IrOp::Subgroup { op, args } = &inst.op
                && *op == SubgroupOp::Broadcast
                && args.len() == 2
            {
                match const_uint_value(const_ints, args[1]) {
                    Some(WAVE32_LANE_COUNT) => {
                        lane32_broadcasts.push((result_id, args[0], inst.result_type));
                    }
                    None => dynamic_broadcasts.push((result_id, args[1])),
                    _ => {}
                }
            }
        }
        inst.op
            .visit_uses(&mut |used_id| graph.uses.entry(used_id).or_default().push(inst));
    }
    let mut identities: BTreeMap<ValueId, NarrowBroadcastIdentity> = lane32_broadcasts
        .into_iter()
        .filter_map(|(result_id, value_id, result_ty)| {
            graph
                .classify_narrow_broadcast(result_id, value_id, result_ty)
                .map(|identity| (result_id, identity))
        })
        .collect();
    if !dynamic_broadcasts.is_empty() {
        let lane_roots: Vec<ValueId> = dynamic_broadcasts.iter().map(|&(_, lane)| lane).collect();
        let active_masks = solve_active_masks(&graph, &lane_roots);
        for (result_id, lane_id) in dynamic_broadcasts {
            if is_active_lane_index(&graph, lane_id, &active_masks) {
                identities.extend([(result_id, NarrowBroadcastIdentity::ActiveLaneShuffle)]);
            }
        }
    }
    identities
}
