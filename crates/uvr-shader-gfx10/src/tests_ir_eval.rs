// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{AtomicOp, BlockId, IrBlock, IrInst, IrModule, IrOp, IrType, ValueId};

use crate::tests_ir_eval_ops::{EvalValue, eval_atomic_u32, eval_inst, lookup_val};
pub(crate) use crate::tests_ir_eval_ops::{as_f32, as_u32, f32_to_f16};

pub(crate) fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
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
    global_mem: BTreeMap<u64, u32>,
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
            global_mem: BTreeMap::new(),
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

    fn aligned_global_addr(&self, addr_id: ValueId, op_name: &str) -> u64 {
        let addr = lookup_val(&self.vals, addr_id).1.as_scalar();
        assert_eq!(addr % 4, 0, "{op_name} address must be 4-byte aligned");
        addr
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
                AtomicOp::FMin => {
                    if f32::from_bits(rhs) < f32::from_bits(old) {
                        rhs
                    } else {
                        old
                    }
                }
                AtomicOp::FMax => {
                    if f32::from_bits(rhs) > f32::from_bits(old) {
                        rhs
                    } else {
                        old
                    }
                }
                other => panic!("unexpected shared atomic op {other:?}"),
            };
            shared.extend([(off, next)]);
        }
        self.record_scalar(inst, u64::from(old));
        StepOutcome::SharedAtomic(op)
    }

    fn exec_global_load(&mut self, inst: &IrInst, addr_id: ValueId) -> StepOutcome {
        let addr = self.aligned_global_addr(addr_id, "GlobalLoad");
        let word = self.global_mem.get(&addr).copied().unwrap_or(0);
        self.record_scalar(inst, u64::from(word));
        StepOutcome::Continued
    }

    fn exec_global_store(
        &mut self,
        addr_id: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> StepOutcome {
        if self.is_active(predicate) {
            let addr = self.aligned_global_addr(addr_id, "GlobalStore");
            let val = as_u32(lookup_val(&self.vals, value).1.as_scalar());
            self.global_mem.extend([(addr, val)]);
        }
        StepOutcome::Continued
    }

    fn exec_global_atomic(
        &mut self,
        inst: &IrInst,
        op: AtomicOp,
        addr_id: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> StepOutcome {
        let mut old = 0u32;
        if self.is_active(predicate) {
            let addr = self.aligned_global_addr(addr_id, "GlobalAtomic");
            old = self.global_mem.get(&addr).copied().unwrap_or(0);
            let rhs = as_u32(lookup_val(&self.vals, value).1.as_scalar());
            self.global_mem
                .extend([(addr, eval_atomic_u32(op, old, rhs))]);
        }
        self.record_scalar(inst, u64::from(old));
        StepOutcome::Continued
    }

    fn exec_global_cmpxchg(
        &mut self,
        inst: &IrInst,
        addr_id: ValueId,
        expected: ValueId,
        desired: ValueId,
        predicate: Option<ValueId>,
    ) -> StepOutcome {
        let mut old = 0u32;
        if self.is_active(predicate) {
            let addr = self.aligned_global_addr(addr_id, "GlobalAtomicCompareExchange");
            old = self.global_mem.get(&addr).copied().unwrap_or(0);
            let exp = as_u32(lookup_val(&self.vals, expected).1.as_scalar());
            let des = as_u32(lookup_val(&self.vals, desired).1.as_scalar());
            if old == exp {
                self.global_mem.extend([(addr, des)]);
            }
        }
        self.record_scalar(inst, u64::from(old));
        StepOutcome::Continued
    }

    fn exec_shared_store(
        &mut self,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
        shared: &mut BTreeMap<u32, u32>,
    ) -> StepOutcome {
        if self.is_active(predicate) {
            let off = self.aligned_shared_offset(byte_offset, "SharedStore");
            let val = as_u32(lookup_val(&self.vals, value).1.as_scalar());
            shared.extend([(off, val)]);
        }
        StepOutcome::Continued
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
            self.buffer.extend([(off, eval_atomic_u32(op, old, rhs))]);
        }
        self.record_scalar(inst, u64::from(old));
        StepOutcome::Continued
    }

    fn exec_buffer_masked_store(
        &mut self,
        byte_offset: ValueId,
        clear_mask: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> StepOutcome {
        if self.is_active(predicate) {
            let off = self.aligned_shared_offset(byte_offset, "BufferMaskedStore");
            let old = self.buffer.get(&off).copied().unwrap_or(0);
            let keep = as_u32(lookup_val(&self.vals, clear_mask).1.as_scalar());
            let placed = as_u32(lookup_val(&self.vals, value).1.as_scalar());
            let next = (old & keep) | placed;
            self.stores.extend([(off, u64::from(next))]);
            self.buffer.extend([(off, next)]);
        }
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

    fn exec_mem_op(
        &mut self,
        inst: &IrInst,
        shared: &mut BTreeMap<u32, u32>,
    ) -> Option<StepOutcome> {
        let outcome = match inst.op {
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
            } => self.exec_shared_store(byte_offset, value, predicate, shared),
            IrOp::SharedAtomic {
                op,
                byte_offset,
                value,
                predicate,
            } => self.exec_shared_atomic(inst, op, byte_offset, value, predicate, shared),
            IrOp::GlobalLoad { addr, .. } => self.exec_global_load(inst, addr),
            IrOp::GlobalStore {
                addr,
                value,
                predicate,
                ..
            } => self.exec_global_store(addr, value, predicate),
            IrOp::GlobalAtomic {
                op,
                addr,
                value,
                predicate,
            } => self.exec_global_atomic(inst, op, addr, value, predicate),
            IrOp::GlobalAtomicCompareExchange {
                addr,
                expected,
                desired,
                predicate,
            } => self.exec_global_cmpxchg(inst, addr, expected, desired, predicate),
            IrOp::BufferLoad { byte_offset, .. } => {
                let off = self.aligned_global_addr(byte_offset, "BufferLoad");
                let word = u32::try_from(off)
                    .ok()
                    .and_then(|o| self.buffer.get(&o).copied())
                    .unwrap_or(0);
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
            IrOp::BufferMaskedStore {
                byte_offset,
                clear_mask,
                value,
                predicate,
                ..
            } => self.exec_buffer_masked_store(byte_offset, clear_mask, value, predicate),
            IrOp::BufferStore {
                byte_offset,
                value,
                predicate,
                ..
            } => self.exec_buffer_store(byte_offset, value, predicate),
            _ => return None,
        };
        Some(outcome)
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
        if let Some(outcome) = self.exec_mem_op(inst, shared) {
            return outcome;
        }
        match inst.op {
            IrOp::LoadCodeData { byte_offset } => {
                let Some(table) = &module.code_data else {
                    panic!("LoadCodeData requires embedded code data");
                };
                let byte = self.aligned_shared_offset(byte_offset, "LoadCodeData");
                self.record_scalar(inst, u64::from(table.load(byte)));
                StepOutcome::Continued
            }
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

pub(crate) fn eval_module_with_global_mem(
    module: &IrModule,
    initial_global: BTreeMap<u64, u32>,
) -> (BTreeMap<u32, u64>, BTreeMap<u64, u32>) {
    let mut lane = LaneEval::new(module.entry_block, 0);
    lane.global_mem = initial_global;
    let mut shared = BTreeMap::new();
    lane.run(module, &mut shared);
    (lane.stores, lane.global_mem)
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
