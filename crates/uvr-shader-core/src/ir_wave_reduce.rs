// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};

use crate::ir::{
    IrInst, IrModule, IrOp, IrType, ScalarType, SubgroupOp, SubgroupReduceOp, ValueId,
};
use crate::ir_cfg::{is_float_scalar, is_signed_int_scalar, scalar_bit_width, type_scalar};
use crate::ir_const_eval::ConstValue;
use crate::ir_lane_eval::LaneEvaluator;
use crate::ir_rewrite::{remap_op_uses, resolve_replacement};
use crate::stage::WaveSize;

const MAX_LADDER_DEPTH: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ReduceKind {
    op: SubgroupReduceOp,
    scalar: ScalarType,
}

impl ReduceKind {
    fn combined_by(inst: &IrInst) -> Option<Self> {
        let IrOp::Binary { op, .. } = inst.op else {
            return None;
        };
        let IrType::Scalar(scalar) = inst.result_type else {
            return None;
        };
        let op = SubgroupReduceOp::from_binary(op)?;
        op.supports(scalar).then_some(Self { op, scalar })
    }

    fn combines_like(self, other: Self) -> bool {
        let same_value_class = scalar_bit_width(self.scalar) == scalar_bit_width(other.scalar)
            && is_float_scalar(self.scalar) == is_float_scalar(other.scalar);
        let sign_agnostic = !matches!(self.op, SubgroupReduceOp::Min | SubgroupReduceOp::Max);
        self.op == other.op
            && same_value_class
            && (sign_agnostic
                || is_signed_int_scalar(self.scalar) == is_signed_int_scalar(other.scalar))
    }
}

#[derive(Clone, Copy)]
struct LaneContribution {
    leaf: Option<ValueId>,
    lanes: u64,
}

impl LaneContribution {
    const IDENTITY: Self = Self {
        leaf: None,
        lanes: 0,
    };

    fn merge(self, other: Self, op: SubgroupReduceOp) -> Option<Self> {
        let leaf = match (self.leaf, other.leaf) {
            (Some(a), Some(b)) if a != b => return None,
            (a, b) => a.or(b),
        };
        if !op.is_idempotent() && self.lanes & other.lanes != 0 {
            return None;
        }
        Some(Self {
            leaf,
            lanes: self.lanes | other.lanes,
        })
    }
}

struct LadderMatcher<'a> {
    lanes: LaneEvaluator<'a>,
    wave_size: WaveSize,
    contributions: HashMap<(ValueId, u32, ReduceKind), Option<LaneContribution>>,
}

struct WaveReduction {
    kind: ReduceKind,
    leaf: ValueId,
}

struct MatchedReduction {
    reduce_target: ValueId,
    reduction: WaveReduction,
    replace_root_with: Option<ValueId>,
}

const HALF_WAVE_LANES: u32 = WaveSize::Wave32.lanes();

impl<'a> LadderMatcher<'a> {
    const fn whole_wave(&self) -> u64 {
        match self.wave_size {
            WaveSize::Wave32 => 0xFFFF_FFFF,
            WaveSize::Wave64 => u64::MAX,
        }
    }

    fn strip_bitcasts(&self, mut value: ValueId) -> ValueId {
        for _ in 0..MAX_LADDER_DEPTH {
            match self.lanes.def(value).map(|inst| &inst.op) {
                Some(IrOp::Bitcast { value: inner }) => value = *inner,
                _ => break,
            }
        }
        value
    }

    fn source_lane(&mut self, op: SubgroupOp, lane_index: ValueId, lane: u32) -> Option<u32> {
        let source = u32::try_from(self.lanes.eval(lane_index, lane)?.as_u64()?).ok()?;
        let in_reach = match op {
            SubgroupOp::IntraHalfShuffle => source / HALF_WAVE_LANES == lane / HALF_WAVE_LANES,
            SubgroupOp::Broadcast | SubgroupOp::Shuffle => source < self.wave_size.lanes(),
            _ => false,
        };
        in_reach.then_some(source)
    }

    fn step_to_source(&mut self, inst: &'a IrInst, lane: u32) -> Option<(ValueId, u32)> {
        match &inst.op {
            IrOp::Bitcast { value }
                if self
                    .lanes
                    .def(*value)
                    .and_then(|def| type_scalar(def.result_type))
                    .is_some_and(|scalar| scalar != ScalarType::Bool)
                    && matches!(inst.result_type, IrType::Scalar(_)) =>
            {
                Some((*value, lane))
            }
            IrOp::Subgroup { op, args } => {
                let &[value, lane_index] = args.as_slice() else {
                    return None;
                };
                Some((value, self.source_lane(*op, lane_index, lane)?))
            }
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                let taken = self.lanes.eval(*cond, lane)?.as_bool()?;
                Some((if taken { *if_true } else { *if_false }, lane))
            }
            _ => None,
        }
    }

    fn contribution(
        &mut self,
        value: ValueId,
        lane: u32,
        kind: ReduceKind,
        depth: usize,
    ) -> Option<LaneContribution> {
        if let Some(&known) = self.contributions.get(&(value, lane, kind)) {
            return known;
        }
        if depth > MAX_LADDER_DEPTH {
            return None;
        }
        let found = self.contribution_of_def(value, lane, kind, depth);
        self.contributions.extend([((value, lane, kind), found)]);
        found
    }

    fn contribution_of_def(
        &mut self,
        value: ValueId,
        lane: u32,
        kind: ReduceKind,
        depth: usize,
    ) -> Option<LaneContribution> {
        let inst = self.lanes.def(value)?;
        if let Some(known) = self.lanes.eval(value, lane) {
            return known
                .splat_bits()
                .is_some_and(|bits| kind.op.is_identity_bits(kind.scalar, bits))
                .then_some(LaneContribution::IDENTITY);
        }
        if let IrOp::Binary { lhs, rhs, .. } = inst.op
            && ReduceKind::combined_by(inst).is_some_and(|step| step.combines_like(kind))
        {
            let left = self.contribution(lhs, lane, kind, depth + 1)?;
            let right = self.contribution(rhs, lane, kind, depth + 1)?;
            return left.merge(right, kind.op);
        }
        if let Some((source, source_lane)) = self.step_to_source(inst, lane) {
            return self.contribution(source, source_lane, kind, depth + 1);
        }
        self.masks_inactive_lanes(inst, lane, kind)
            .then(|| LaneContribution {
                leaf: Some(value),
                lanes: 1 << lane,
            })
    }

    fn masks_inactive_lanes(&mut self, inst: &IrInst, lane: u32, kind: ReduceKind) -> bool {
        let IrOp::Select {
            if_true, if_false, ..
        } = inst.op
        else {
            return false;
        };
        [if_true, if_false].into_iter().any(|arm| {
            self.lanes
                .eval(arm, lane)
                .and_then(ConstValue::splat_bits)
                .is_some_and(|bits| kind.op.is_identity_bits(kind.scalar, bits))
        })
    }

    fn constant_lane_broadcast(&self, value: ValueId) -> Option<(ValueId, u32)> {
        let inst = self.lanes.def(self.strip_bitcasts(value))?;
        let IrOp::Subgroup {
            op: SubgroupOp::Broadcast,
            args,
        } = &inst.op
        else {
            return None;
        };
        let &[source, lane_index] = args.as_slice() else {
            return None;
        };
        let IrOp::Const { bits } = self.lanes.def(lane_index)?.op else {
            return None;
        };
        Some((source, u32::try_from(bits).ok()?))
    }

    fn outermost_combine(&mut self, mut value: ValueId, mut lane: u32) -> Option<ReduceKind> {
        for _ in 0..MAX_LADDER_DEPTH {
            let inst = self.lanes.def(value)?;
            if let Some(kind) = ReduceKind::combined_by(inst) {
                return Some(kind);
            }
            (value, lane) = self.step_to_source(inst, lane)?;
        }
        None
    }

    fn is_uniform_whole_wave(&mut self, value: ValueId, kind: ReduceKind, leaf: ValueId) -> bool {
        if !matches!(
            self.lanes.def(value).map(|inst| &inst.op),
            Some(IrOp::Binary { .. } | IrOp::Select { .. })
        ) {
            return false;
        }
        let whole = self.whole_wave();
        (0..self.wave_size.lanes()).all(|lane| {
            self.contribution(value, lane, kind, 0)
                .is_some_and(|c| c.leaf == Some(leaf) && c.lanes == whole)
        })
    }

    fn match_reduction(&mut self, inst: &IrInst) -> Option<MatchedReduction> {
        let result = inst.result?;
        let (kind, broadcast_source) = match inst.op {
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                ..
            } => {
                let (source, lane) = self.constant_lane_broadcast(result)?;
                (self.outermost_combine(source, lane)?, Some(source))
            }
            IrOp::Binary { lhs, rhs, .. }
                if [lhs, rhs]
                    .into_iter()
                    .all(|half| self.constant_lane_broadcast(half).is_some()) =>
            {
                (ReduceKind::combined_by(inst)?, None)
            }
            _ => return None,
        };
        let total = self.contribution(result, 0, kind, 0)?;
        let leaf = total.leaf.filter(|_| total.lanes == self.whole_wave())?;
        let reduction = WaveReduction { kind, leaf };
        if let Some(source) = broadcast_source {
            let stripped = self.strip_bitcasts(source);
            if self.is_uniform_whole_wave(stripped, kind, leaf) {
                return Some(MatchedReduction {
                    reduce_target: stripped,
                    reduction,
                    replace_root_with: Some(source),
                });
            }
        }
        Some(MatchedReduction {
            reduce_target: result,
            reduction,
            replace_root_with: None,
        })
    }
}

struct ReductionRewriter {
    next_id: u32,
    value_types: HashMap<ValueId, IrType>,
}

impl ReductionRewriter {
    fn new(module: &IrModule) -> Self {
        let value_types: HashMap<ValueId, IrType> = module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| inst.result.map(|id| (id, inst.result_type)))
            .collect();
        let next_id = value_types.keys().map(|id| id.0 + 1).max().unwrap_or(0);
        Self {
            next_id,
            value_types,
        }
    }

    fn push(&mut self, ty: IrType, op: IrOp, out: &mut Vec<IrInst>) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        out.push(IrInst {
            result: Some(id),
            result_type: ty,
            op,
        });
        id
    }

    fn rewrite(&mut self, root: &IrInst, reduction: &WaveReduction, out: &mut Vec<IrInst>) {
        let ty = IrType::Scalar(reduction.kind.scalar);
        let value = if self.value_types.get(&reduction.leaf) == Some(&ty) {
            reduction.leaf
        } else {
            let op = IrOp::Bitcast {
                value: reduction.leaf,
            };
            self.push(ty, op, out)
        };
        let reduce = IrOp::Subgroup {
            op: SubgroupOp::Reduce(reduction.kind.op),
            args: vec![value],
        };
        let op = if root.result_type == ty {
            reduce
        } else {
            let value = self.push(ty, reduce, out);
            IrOp::Bitcast { value }
        };
        out.push(IrInst {
            result: root.result,
            result_type: root.result_type,
            op,
        });
    }
}

struct ReductionPlan {
    reductions: HashMap<ValueId, WaveReduction>,
    replacements: BTreeMap<ValueId, ValueId>,
}

fn find_wave_reductions(module: &IrModule) -> ReductionPlan {
    let mut matcher = LadderMatcher {
        lanes: LaneEvaluator::new(module),
        wave_size: module.wave_size,
        contributions: HashMap::new(),
    };
    let mut reductions = HashMap::new();
    let mut replacements = BTreeMap::new();
    for inst in module.blocks.iter().flat_map(|block| &block.instructions) {
        if let Some(root) = inst.result
            && let Some(matched) = matcher.match_reduction(inst)
        {
            reductions.extend([(matched.reduce_target, matched.reduction)]);
            if let Some(replacement) = matched.replace_root_with {
                replacements.extend([(root, replacement)]);
            }
        }
    }
    ReductionPlan {
        reductions,
        replacements,
    }
}

pub fn reduce_whole_wave_ladders(module: &mut IrModule) {
    let has_broadcast = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .any(|inst| {
            matches!(
                inst.op,
                IrOp::Subgroup {
                    op: SubgroupOp::Broadcast,
                    ..
                }
            )
        });
    if !has_broadcast {
        return;
    }
    let plan = find_wave_reductions(module);
    if plan.reductions.is_empty() {
        return;
    }
    let mut rewriter = ReductionRewriter::new(module);
    for block in &mut module.blocks {
        let original = std::mem::take(&mut block.instructions);
        let mut rewritten = Vec::with_capacity(original.len());
        for inst in original {
            if inst
                .result
                .is_some_and(|id| plan.replacements.contains_key(&id))
            {
                continue;
            }
            match inst.result.and_then(|id| plan.reductions.get(&id)) {
                Some(reduction) => rewriter.rewrite(&inst, reduction, &mut rewritten),
                None => rewritten.push(inst),
            }
        }
        block.instructions = rewritten;
    }
    if !plan.replacements.is_empty() {
        for block in &mut module.blocks {
            for inst in &mut block.instructions {
                remap_op_uses(&mut inst.op, &mut |id| {
                    resolve_replacement(&plan.replacements, id)
                });
            }
        }
    }
}
