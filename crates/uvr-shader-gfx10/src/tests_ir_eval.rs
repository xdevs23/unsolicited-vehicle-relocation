// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    AtomicOp, BlockId, BuiltInKind, IrBlock, IrInst, IrModule, IrOp, IrType, SubgroupOp, ValueId,
};

use crate::tests_ir_eval_ops::{
    EvalValue, eval_binary, eval_bitcast, eval_bitfield_extract, eval_compare, eval_convert,
    eval_unary, scalar_of,
};
pub(crate) use crate::tests_ir_eval_ops::{as_f32, as_u32, f32_to_f16};

pub(crate) fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
}

fn lookup_val(vals: &BTreeMap<ValueId, (IrType, EvalValue)>, id: ValueId) -> &(IrType, EvalValue) {
    let Some(entry) = vals.get(&id) else {
        panic!("missing SSA value {id:?}");
    };
    entry
}

fn eval_extract(
    vector: ValueId,
    index: u32,
    vals: &BTreeMap<ValueId, (IrType, EvalValue)>,
) -> EvalValue {
    let EvalValue::Vector(ref lanes) = lookup_val(vals, vector).1 else {
        panic!("Extract operand must be a vector");
    };
    let Ok(lane_idx) = usize::try_from(index) else {
        panic!("Extract index {index} overflow");
    };
    let Some(&lane) = lanes.get(lane_idx) else {
        panic!(
            "Extract index {index} out of bounds for len {}",
            lanes.len()
        );
    };
    EvalValue::Scalar(lane)
}

fn eval_inst(
    inst: &IrInst,
    lane_id: u32,
    vals: &BTreeMap<ValueId, (IrType, EvalValue)>,
) -> EvalValue {
    match inst.op {
        IrOp::Const { bits } => EvalValue::Scalar(bits),
        IrOp::Bitcast { value } => {
            let (src_ty, ref src_val) = *lookup_val(vals, value);
            eval_bitcast(src_ty, inst.result_type, src_val)
        }
        IrOp::Convert { value } => {
            let (src_ty, ref src_val) = *lookup_val(vals, value);
            EvalValue::Scalar(eval_convert(
                scalar_of(src_ty),
                scalar_of(inst.result_type),
                src_val.as_scalar(),
            ))
        }
        IrOp::Unary { op, value } => {
            let v = lookup_val(vals, value).1.as_scalar();
            EvalValue::Scalar(eval_unary(op, scalar_of(inst.result_type), v))
        }
        IrOp::Binary { op, lhs, rhs } => {
            let (l, r) = (
                lookup_val(vals, lhs).1.as_scalar(),
                lookup_val(vals, rhs).1.as_scalar(),
            );
            EvalValue::Scalar(eval_binary(op, scalar_of(inst.result_type), l, r))
        }
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let (lt, ref lv) = *lookup_val(vals, lhs);
            let rv = lookup_val(vals, rhs).1.as_scalar();
            EvalValue::Scalar(eval_compare(predicate, scalar_of(lt), lv.as_scalar(), rv))
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            if lookup_val(vals, cond).1.as_scalar() != 0 {
                lookup_val(vals, if_true).1.clone()
            } else {
                lookup_val(vals, if_false).1.clone()
            }
        }
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => EvalValue::Scalar(u64::from(eval_bitfield_extract(
            as_u32(lookup_val(vals, value).1.as_scalar()),
            as_u32(lookup_val(vals, offset).1.as_scalar()),
            as_u32(lookup_val(vals, count).1.as_scalar()),
            signed,
        ))),
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            ref args,
        } => {
            let bit = u64::from(
                args.first()
                    .is_some_and(|&arg| lookup_val(vals, arg).1.as_scalar() != 0),
            );
            EvalValue::Scalar(bit << lane_id)
        }
        IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            ..
        } => EvalValue::Scalar(u64::from(lane_id)),
        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId) => {
            EvalValue::Vector(vec![u64::from(lane_id), 0, 0])
        }
        IrOp::LoadBuiltIn(_) => match inst.result_type {
            IrType::Scalar(_) => EvalValue::Scalar(0),
            IrType::Vector { lanes, .. } => EvalValue::Vector(vec![0; usize::from(lanes)]),
            IrType::Void => panic!("LoadBuiltIn cannot have void type"),
        },
        IrOp::Construct { ref elements } => EvalValue::Vector(
            elements
                .iter()
                .map(|&id| lookup_val(vals, id).1.as_scalar())
                .collect(),
        ),
        IrOp::Extract { vector, index } => eval_extract(vector, index, vals),
        ref other => panic!("unexpected IR op {other:?}"),
    }
}

enum StepOutcome {
    Continued,
    SharedAtomic(AtomicOp),
    Finished,
}

pub(crate) struct LaneEval {
    lane_id: u32,
    vals: BTreeMap<ValueId, (IrType, EvalValue)>,
    stores: BTreeMap<u32, u64>,
    buffer: BTreeMap<u32, u32>,
    cur_block: BlockId,
    prev_block: Option<BlockId>,
    inst_idx: usize,
    block_steps: usize,
    finished: bool,
}

impl LaneEval {
    pub(crate) fn new(entry_block: BlockId, lane_id: u32) -> Self {
        assert!(lane_id < 64, "lane id {lane_id} out of wave range");
        Self {
            lane_id,
            vals: BTreeMap::new(),
            stores: BTreeMap::new(),
            buffer: BTreeMap::new(),
            cur_block: entry_block,
            prev_block: None,
            inst_idx: 0,
            block_steps: 0,
            finished: false,
        }
    }

    fn is_active(&self, predicate: Option<ValueId>) -> bool {
        predicate.is_none_or(|pred| lookup_val(&self.vals, pred).1.as_scalar() != 0)
    }

    fn aligned_shared_offset(&self, byte_offset: ValueId, op_name: &str) -> u32 {
        let off = as_u32(lookup_val(&self.vals, byte_offset).1.as_scalar());
        assert_eq!(off % 4, 0, "{op_name} offset must be 4-byte aligned");
        off
    }

    fn record_scalar(&mut self, inst: &IrInst, bits: u64) {
        if let Some(res_id) = inst.result {
            self.vals
                .extend([(res_id, (inst.result_type, EvalValue::Scalar(bits)))]);
        }
    }

    fn jump_to(&mut self, target: BlockId) {
        self.prev_block = Some(self.cur_block);
        self.cur_block = target;
        self.inst_idx = 0;
    }

    fn exec_shared_atomic(
        &mut self,
        inst: &IrInst,
        op: AtomicOp,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
        shared: &mut BTreeMap<u32, u32>,
    ) -> StepOutcome {
        let mut old = 0u32;
        if self.is_active(predicate) {
            let off = self.aligned_shared_offset(byte_offset, "SharedAtomic");
            old = shared.get(&off).copied().unwrap_or(0);
            let rhs = as_u32(lookup_val(&self.vals, value).1.as_scalar());
            let next = match op {
                AtomicOp::And => old & rhs,
                AtomicOp::Or => old | rhs,
                other => panic!("unexpected shared atomic op {other:?}"),
            };
            shared.extend([(off, next)]);
        }
        self.record_scalar(inst, u64::from(old));
        StepOutcome::SharedAtomic(op)
    }

    fn exec_buffer_atomic(
        &mut self,
        inst: &IrInst,
        op: AtomicOp,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> StepOutcome {
        let mut old = 0u32;
        if self.is_active(predicate) {
            let off = self.aligned_shared_offset(byte_offset, "BufferAtomic");
            old = self.buffer.get(&off).copied().unwrap_or(0);
            let rhs = as_u32(lookup_val(&self.vals, value).1.as_scalar());
            let next = match op {
                AtomicOp::And => old & rhs,
                AtomicOp::Or => old | rhs,
                other => panic!("unexpected buffer atomic op {other:?}"),
            };
            self.buffer.extend([(off, next)]);
        }
        self.record_scalar(inst, u64::from(old));
        StepOutcome::Continued
    }

    fn exec_buffer_store(
        &mut self,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> StepOutcome {
        if self.is_active(predicate) {
            let off = as_u32(lookup_val(&self.vals, byte_offset).1.as_scalar());
            let val = lookup_val(&self.vals, value).1.as_scalar();
            self.stores.extend([(off, val)]);
            self.buffer.extend([(off, as_u32(val))]);
        }
        StepOutcome::Continued
    }

    fn resolve_block_phis(&mut self, block: &IrBlock, max_steps: usize) {
        assert!(
            self.block_steps < max_steps,
            "eval_module exceeded {max_steps} block steps"
        );
        self.block_steps += 1;
        let mut phi_updates = Vec::new();
        for inst in &block.instructions {
            let IrOp::Phi { ref incoming } = inst.op else {
                break;
            };
            let Some(pred) = self.prev_block else {
                panic!(
                    "Phi in entry block {:?} without predecessor",
                    self.cur_block
                );
            };
            let Some(&(_, src_val)) = incoming.iter().find(|&&(b, _)| b == pred) else {
                panic!(
                    "Phi in {:?} missing incoming edge from {pred:?}",
                    self.cur_block
                );
            };
            let Some(res_id) = inst.result else {
                panic!("Phi must define a result");
            };
            let Some(entry) = self.vals.get(&src_val) else {
                panic!(
                    "missing SSA value {src_val:?} for Phi in {:?}",
                    self.cur_block
                );
            };
            phi_updates.push((res_id, entry.clone()));
            self.inst_idx += 1;
        }
        self.vals.extend(phi_updates);
    }

    fn step_inst(&mut self, module: &IrModule, shared: &mut BTreeMap<u32, u32>) -> StepOutcome {
        if self.finished {
            return StepOutcome::Finished;
        }
        let Ok(block_idx) = usize::try_from(self.cur_block.0) else {
            panic!("block id {:?} overflow", self.cur_block);
        };
        let Some(block) = module.blocks.get(block_idx) else {
            panic!("missing block {:?}", self.cur_block);
        };
        let max_steps = module.blocks.len().saturating_mul(64).max(64);
        if self.inst_idx == 0 {
            self.resolve_block_phis(block, max_steps);
        }
        let Some(inst) = block.instructions.get(self.inst_idx) else {
            self.finished = true;
            return StepOutcome::Finished;
        };
        self.inst_idx += 1;
        match inst.op {
            IrOp::SharedLoad { byte_offset } => {
                let off = self.aligned_shared_offset(byte_offset, "SharedLoad");
                let word = shared.get(&off).copied().unwrap_or(0);
                self.record_scalar(inst, u64::from(word));
                StepOutcome::Continued
            }
            IrOp::SharedStore {
                byte_offset,
                value,
                predicate,
            } => {
                if self.is_active(predicate) {
                    let off = self.aligned_shared_offset(byte_offset, "SharedStore");
                    let val = as_u32(lookup_val(&self.vals, value).1.as_scalar());
                    shared.extend([(off, val)]);
                }
                StepOutcome::Continued
            }
            IrOp::SharedAtomic {
                op,
                byte_offset,
                value,
                predicate,
            } => self.exec_shared_atomic(inst, op, byte_offset, value, predicate, shared),
            IrOp::BufferLoad { byte_offset, .. } => {
                let off = self.aligned_shared_offset(byte_offset, "BufferLoad");
                let word = self.buffer.get(&off).copied().unwrap_or(0);
                self.record_scalar(inst, u64::from(word));
                StepOutcome::Continued
            }
            IrOp::BufferAtomic {
                op,
                byte_offset,
                value,
                predicate,
                ..
            } => self.exec_buffer_atomic(inst, op, byte_offset, value, predicate),
            IrOp::BufferStore {
                byte_offset,
                value,
                predicate,
                ..
            } => self.exec_buffer_store(byte_offset, value, predicate),
            IrOp::LoopMerge { .. } => StepOutcome::Continued,
            IrOp::Branch { target } => {
                self.jump_to(target);
                StepOutcome::Continued
            }
            IrOp::BranchConditional {
                cond,
                true_target,
                false_target,
                ..
            } => {
                let target = if lookup_val(&self.vals, cond).1.as_scalar() != 0 {
                    true_target
                } else {
                    false_target
                };
                self.jump_to(target);
                StepOutcome::Continued
            }
            IrOp::Return => {
                self.finished = true;
                StepOutcome::Finished
            }
            IrOp::Unreachable => panic!("reached Unreachable in block {:?}", self.cur_block),
            _ => {
                if let Some(res_id) = inst.result {
                    let out = eval_inst(inst, self.lane_id, &self.vals);
                    self.vals.extend([(res_id, (inst.result_type, out))]);
                }
                StepOutcome::Continued
            }
        }
    }

    pub(crate) fn step_until_shared_atomic(
        &mut self,
        module: &IrModule,
        shared: &mut BTreeMap<u32, u32>,
    ) -> Option<AtomicOp> {
        loop {
            match self.step_inst(module, shared) {
                StepOutcome::Continued => {}
                StepOutcome::SharedAtomic(op) => return Some(op),
                StepOutcome::Finished => return None,
            }
        }
    }

    pub(crate) fn run(&mut self, module: &IrModule, shared: &mut BTreeMap<u32, u32>) {
        while !matches!(self.step_inst(module, shared), StepOutcome::Finished) {}
    }

    pub(crate) fn stores(&self) -> &BTreeMap<u32, u64> {
        &self.stores
    }
}

pub(crate) fn eval_module_with_shared(
    module: &IrModule,
) -> (BTreeMap<u32, u64>, BTreeMap<u32, u32>) {
    let mut lane = LaneEval::new(module.entry_block, 0);
    let mut shared = BTreeMap::new();
    lane.run(module, &mut shared);
    (lane.stores, shared)
}

pub(crate) fn eval_module_with_buffer(
    module: &IrModule,
    initial_buffer: BTreeMap<u32, u32>,
) -> (BTreeMap<u32, u64>, BTreeMap<u32, u32>) {
    let mut lane = LaneEval::new(module.entry_block, 0);
    lane.buffer = initial_buffer;
    let mut shared = BTreeMap::new();
    lane.run(module, &mut shared);
    (lane.stores, lane.buffer)
}

pub(crate) fn eval_module(module: &IrModule) -> BTreeMap<u32, u64> {
    eval_module_with_shared(module).0
}

pub(crate) fn stored(stores: &BTreeMap<u32, u64>, offset: u32) -> u64 {
    let Some(&value) = stores.get(&offset) else {
        panic!("missing store at offset {offset}");
    };
    value
}
