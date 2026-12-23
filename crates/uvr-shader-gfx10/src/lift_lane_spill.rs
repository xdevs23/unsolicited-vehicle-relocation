// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, HashMap};

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrBlock, IrInst, IrOp, IrType, ScalarType, SubgroupOp,
    ValueId,
};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel};
use crate::operand::SrcOperand;
use crate::ssa::RegKey;
use crate::ssa_rewrite::map_uses_in_op;

#[derive(Default)]
pub(crate) struct LaneWrites {
    lane_by_result: HashMap<ValueId, u32>,
}

pub(crate) fn lift_vop_writelane(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let val = ctx.eval_src(block, args.src0, ScalarType::U32);
    let lane_raw = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::InlineInt(0)),
        ScalarType::U32,
    );
    let max_lane = ctx.ssa.wave_size().lanes() - 1;
    let constant_lane = ctx
        .ssa
        .const_bits(lane_raw)
        .and_then(|bits| u32::try_from(bits).ok())
        .map(|lane| lane & max_lane);
    let lane_mask = ctx.ssa.emit_const(ScalarType::U32, u64::from(max_lane));
    let target_lane = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        lane_raw,
        lane_mask,
    );
    let my_lane = ctx.emit_lane_id();
    let is_target = emit_cmp(ctx, block, ComparePredicate::Eq, my_lane, target_lane);
    let old = ctx.ssa.read_reg(RegKey::Vgpr(args.vdst), block);
    let next = emit_sel(ctx, block, ScalarType::U32, is_target, val, old);
    if let Some(lane) = constant_lane {
        ctx.lane_writes.lane_by_result.extend([(next, lane)]);
    }
    ctx.write_masked_vgpr(block, args.vdst, next, [val, old]);
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LaneSource {
    Scalar(ValueId),
    Phi(ValueId),
}

struct LaneSpillResolver<'a> {
    ops: HashMap<ValueId, &'a IrOp>,
    writes: &'a LaneWrites,
}

impl LaneSpillResolver<'_> {
    fn trace(&self, mut value: ValueId, lane: u32) -> Option<LaneSource> {
        loop {
            match (
                *self.ops.get(&value)?,
                self.writes.lane_by_result.get(&value),
            ) {
                (
                    IrOp::Select {
                        if_true, if_false, ..
                    },
                    Some(&written_lane),
                ) => {
                    if written_lane == lane {
                        return Some(LaneSource::Scalar(*if_true));
                    }
                    value = *if_false;
                }
                (IrOp::Const { .. }, _) => return Some(LaneSource::Scalar(value)),
                (IrOp::Phi { .. }, _) => return Some(LaneSource::Phi(value)),
                _ => return None,
            }
        }
    }

    fn trace_phi_web(
        &self,
        root: ValueId,
        lane: u32,
    ) -> Option<BTreeMap<ValueId, Vec<(BlockId, LaneSource)>>> {
        let mut web = BTreeMap::new();
        let mut pending = vec![root];
        while let Some(phi) = pending.pop() {
            if web.contains_key(&phi) {
                continue;
            }
            let IrOp::Phi { incoming } = self.ops.get(&phi)? else {
                return None;
            };
            let sources = incoming
                .iter()
                .map(|&(pred, value)| Some((pred, self.trace(value, lane)?)))
                .collect::<Option<Vec<_>>>()?;
            pending.extend(sources.iter().filter_map(|&(_, source)| match source {
                LaneSource::Phi(next) => Some(next),
                LaneSource::Scalar(_) => None,
            }));
            web.extend([(phi, sources)]);
        }
        Some(web)
    }
}

struct SpillForwarding {
    next_id: u32,
    lane_phis: HashMap<(ValueId, u32), ValueId>,
    new_phis: HashMap<ValueId, Vec<IrInst>>,
    replacements: HashMap<ValueId, ValueId>,
}

impl SpillForwarding {
    fn forward(
        &mut self,
        resolver: &LaneSpillResolver<'_>,
        read: ValueId,
        vgpr: ValueId,
        lane: u32,
    ) {
        let forwarded = match resolver.trace(vgpr, lane) {
            None => None,
            Some(LaneSource::Scalar(scalar)) => Some(scalar),
            Some(LaneSource::Phi(phi)) => self.lane_phi(resolver, phi, lane),
        };
        if let Some(scalar) = forwarded {
            self.replacements.extend([(read, scalar)]);
        }
    }

    fn lane_phi(
        &mut self,
        resolver: &LaneSpillResolver<'_>,
        root: ValueId,
        lane: u32,
    ) -> Option<ValueId> {
        if let Some(&known) = self.lane_phis.get(&(root, lane)) {
            return Some(known);
        }
        let web = resolver.trace_phi_web(root, lane)?;
        let scalars: BTreeSet<ValueId> = web
            .values()
            .flatten()
            .filter_map(|&(_, source)| match source {
                LaneSource::Scalar(scalar) => Some(scalar),
                LaneSource::Phi(_) => None,
            })
            .collect();
        if scalars.len() <= 1 {
            return scalars.first().copied();
        }
        for &phi in web.keys() {
            let id = ValueId(self.next_id);
            self.next_id += 1;
            self.lane_phis.extend([((phi, lane), id)]);
        }
        for (phi, sources) in &web {
            let incoming = sources
                .iter()
                .map(|&(pred, source)| {
                    let value = match source {
                        LaneSource::Scalar(scalar) => scalar,
                        LaneSource::Phi(next) => *self.lane_phis.get(&(next, lane))?,
                    };
                    Some((pred, value))
                })
                .collect::<Option<Vec<_>>>()?;
            let result = *self.lane_phis.get(&(*phi, lane))?;
            self.new_phis.entry(*phi).or_default().push(IrInst {
                result: Some(result),
                result_type: IrType::Scalar(ScalarType::U32),
                op: IrOp::Phi { incoming },
            });
        }
        self.lane_phis.get(&(root, lane)).copied()
    }

    fn resolve(&self, mut value: ValueId) -> ValueId {
        while let Some(&next) = self.replacements.get(&value) {
            value = next;
        }
        value
    }
}

fn plan_spill_forwarding(blocks: &[IrBlock], writes: &LaneWrites) -> SpillForwarding {
    let ops: HashMap<ValueId, &IrOp> = blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| inst.result.map(|id| (id, &inst.op)))
        .collect();
    let mut forwarding = SpillForwarding {
        next_id: ops.keys().map(|id| id.0 + 1).max().unwrap_or(0),
        lane_phis: HashMap::new(),
        new_phis: HashMap::new(),
        replacements: HashMap::new(),
    };
    let resolver = LaneSpillResolver { ops, writes };
    for inst in blocks.iter().flat_map(|block| &block.instructions) {
        if let IrOp::Subgroup {
            op: SubgroupOp::Broadcast,
            args,
        } = &inst.op
            && let Some(read) = inst.result
            && let &[vgpr, lane_index] = args.as_slice()
            && let Some(IrOp::Const { bits }) = resolver.ops.get(&lane_index)
            && let Ok(lane) = u32::try_from(*bits)
        {
            forwarding.forward(&resolver, read, vgpr, lane);
        }
    }
    forwarding
}

pub(crate) fn forward_lane_spills(blocks: &mut [IrBlock], writes: &LaneWrites) {
    if writes.lane_by_result.is_empty() {
        return;
    }
    let mut forwarding = plan_spill_forwarding(blocks, writes);
    if forwarding.replacements.is_empty() {
        return;
    }
    for block in blocks.iter_mut() {
        let original = std::mem::take(&mut block.instructions);
        let mut rewritten = Vec::with_capacity(original.len());
        for inst in original {
            let lane_phis = inst
                .result
                .and_then(|id| forwarding.new_phis.remove(&id))
                .unwrap_or_default();
            rewritten.push(inst);
            rewritten.extend(lane_phis);
        }
        for inst in &mut rewritten {
            map_uses_in_op(&mut inst.op, &mut |used| *used = forwarding.resolve(*used));
        }
        block.instructions = rewritten;
    }
}
