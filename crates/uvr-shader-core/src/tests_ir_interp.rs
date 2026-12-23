// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{
    BlockId, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceRef, ScalarType, SubgroupOp, ValueId,
};
use crate::tests_ir_interp_alu::{ref_eval_binary, ref_eval_compare, ref_eval_fma, ref_eval_unary};
pub(crate) use crate::tests_ir_interp_ops::{InterpError, InterpInput, InterpOutput, InterpValue};
use crate::tests_ir_interp_ops::{
    apply_atomic_u32, read_bytes, ref_eval_bitcast, ref_eval_bitfield_extract,
    ref_eval_bitfield_insert, ref_eval_convert, ref_eval_select, write_bytes,
};

struct InterpState<'a> {
    module: &'a IrModule,
    input: &'a InterpInput,
    values: BTreeMap<ValueId, InterpValue>,
    out: InterpOutput,
}

impl<'a> InterpState<'a> {
    fn new(module: &'a IrModule, input: &'a InterpInput) -> Self {
        Self {
            module,
            input,
            values: BTreeMap::new(),
            out: InterpOutput {
                outputs: BTreeMap::new(),
                builtin_outputs: BTreeMap::new(),
                buffers: input.buffers.clone(),
                shared: input.shared.clone(),
                global: input.global.clone(),
                demoted: false,
                barriers: 0,
                terminated_by_return: false,
            },
        }
    }

    fn get(&self, id: ValueId) -> Result<InterpValue, InterpError> {
        self.values
            .get(&id)
            .copied()
            .ok_or(InterpError::MissingValue(id))
    }

    fn set_result(&mut self, inst: &IrInst, val: InterpValue) {
        if let Some(res) = inst.result {
            self.values.extend([(res, val)]);
        }
    }

    fn pred_active(
        &self,
        block: BlockId,
        idx: usize,
        pred: Option<ValueId>,
    ) -> Result<bool, InterpError> {
        match pred {
            None => Ok(true),
            Some(p) => self
                .get(p)?
                .as_bool()
                .ok_or(InterpError::EvalFailed(block, idx)),
        }
    }

    fn eval_pure_op(
        &self,
        block: BlockId,
        idx: usize,
        inst: &IrInst,
    ) -> Result<Option<InterpValue>, InterpError> {
        let fail = || InterpError::EvalFailed(block, idx);
        let val = match &inst.op {
            IrOp::Const { bits } => {
                InterpValue::scalar(inst.result_type, *bits).ok_or_else(fail)?
            }
            IrOp::Unary { op, value } => ref_eval_unary(*op, self.get(*value)?).ok_or_else(fail)?,
            IrOp::Binary { op, lhs, rhs } => {
                ref_eval_binary(*op, self.get(*lhs)?, self.get(*rhs)?).ok_or_else(fail)?
            }
            IrOp::Fma { a, b, c } => {
                ref_eval_fma(self.get(*a)?, self.get(*b)?, self.get(*c)?).ok_or_else(fail)?
            }
            IrOp::BitFieldExtract {
                value,
                offset,
                count,
                signed,
            } => ref_eval_bitfield_extract(
                self.get(*value)?,
                self.get(*offset)?,
                self.get(*count)?,
                *signed,
            )
            .ok_or_else(fail)?,
            IrOp::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => ref_eval_bitfield_insert(
                self.get(*base)?,
                self.get(*insert)?,
                self.get(*offset)?,
                self.get(*count)?,
            )
            .ok_or_else(fail)?,
            IrOp::Compare {
                predicate,
                lhs,
                rhs,
            } => ref_eval_compare(
                *predicate,
                self.get(*lhs)?,
                self.get(*rhs)?,
                inst.result_type,
            )
            .ok_or_else(fail)?,
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => ref_eval_select(self.get(*cond)?, self.get(*if_true)?, self.get(*if_false)?)
                .ok_or_else(fail)?,
            IrOp::Convert { value } => {
                ref_eval_convert(self.get(*value)?, inst.result_type).ok_or_else(fail)?
            }
            IrOp::Bitcast { value } => {
                ref_eval_bitcast(self.get(*value)?, inst.result_type).ok_or_else(fail)?
            }
            IrOp::Construct { elements } => {
                let mut lanes = [0u64; 4];
                for (slot, &e) in lanes.iter_mut().zip(elements.iter()) {
                    *slot = self.get(e)?.lanes[0];
                }
                InterpValue {
                    ty: inst.result_type,
                    lanes,
                }
            }
            IrOp::Extract { vector, index } => {
                let v = self.get(*vector)?;
                let i = usize::try_from(*index).map_err(|_| fail())?;
                let mut lanes = [0u64; 4];
                lanes[0] = *v.lanes.get(i).ok_or_else(fail)?;
                InterpValue {
                    ty: inst.result_type,
                    lanes,
                }
            }
            IrOp::Insert {
                vector,
                element,
                index,
            } => {
                let mut v = self.get(*vector)?;
                let e = self.get(*element)?;
                let i = usize::try_from(*index).map_err(|_| fail())?;
                *v.lanes.get_mut(i).ok_or_else(fail)? = e.lanes[0];
                v
            }
            IrOp::LoadCodeData { byte_offset } => {
                let byte = u32::try_from(self.get(*byte_offset)?.lanes[0]).map_err(|_| fail())?;
                let table = self.module.code_data.as_ref().ok_or_else(fail)?;
                InterpValue::scalar(inst.result_type, u64::from(table.load(byte)))
                    .ok_or_else(fail)?
            }
            _ => return Ok(None),
        };
        Ok(Some(val))
    }

    fn exec_mem_op(
        &mut self,
        block: BlockId,
        idx: usize,
        inst: &IrInst,
    ) -> Result<bool, InterpError> {
        let fail = || InterpError::EvalFailed(block, idx);
        match &inst.op {
            IrOp::SharedLoad { byte_offset } => {
                let off = self.get(*byte_offset)?.as_u64().ok_or_else(fail)?;
                let val = read_bytes(&self.out.shared, off, inst.result_type).ok_or_else(fail)?;
                self.set_result(inst, val);
            }
            IrOp::SharedStore {
                byte_offset,
                value,
                predicate,
            } => {
                if self.pred_active(block, idx, *predicate)? {
                    let off = self.get(*byte_offset)?.as_u64().ok_or_else(fail)?;
                    let v = self.get(*value)?;
                    write_bytes(&mut self.out.shared, off, v).ok_or_else(fail)?;
                }
            }
            IrOp::SharedAtomic {
                op,
                byte_offset,
                value,
                predicate,
            } => {
                let off = self.get(*byte_offset)?.as_u64().ok_or_else(fail)?;
                let old_cv = read_bytes(&self.out.shared, off, IrType::Scalar(ScalarType::U32))
                    .ok_or_else(fail)?;
                let old = u32::try_from(old_cv.lanes[0]).map_err(|_| fail())?;
                if self.pred_active(block, idx, *predicate)? {
                    let arg = u32::try_from(self.get(*value)?.lanes[0]).map_err(|_| fail())?;
                    let next = apply_atomic_u32(*op, old, arg);
                    let next_cv =
                        InterpValue::scalar(IrType::Scalar(ScalarType::U32), u64::from(next))
                            .ok_or_else(fail)?;
                    write_bytes(&mut self.out.shared, off, next_cv).ok_or_else(fail)?;
                }
                let res_cv =
                    InterpValue::scalar(inst.result_type, u64::from(old)).ok_or_else(fail)?;
                self.set_result(inst, res_cv);
            }
            IrOp::BufferLoad {
                buffer,
                byte_offset,
            } => {
                let key = match *buffer {
                    ResourceRef::Binding(binding_index) => binding_index,
                    ResourceRef::Heap { index, .. } => {
                        u32::try_from(self.get(index)?.as_u64().ok_or_else(fail)?)
                            .map_err(|_| fail())?
                    }
                };
                let off = self.get(*byte_offset)?.as_u64().ok_or_else(fail)?;
                let empty = BTreeMap::new();
                let buf = match self.out.buffers.get(&key) {
                    Some(buf) => buf,
                    None => &empty,
                };
                let val = read_bytes(buf, off, inst.result_type).ok_or_else(fail)?;
                self.set_result(inst, val);
            }
            IrOp::BufferStore {
                buffer,
                byte_offset,
                value,
                predicate,
            } => {
                if self.pred_active(block, idx, *predicate)? {
                    let key = match *buffer {
                        ResourceRef::Binding(binding_index) => binding_index,
                        ResourceRef::Heap { index, .. } => {
                            u32::try_from(self.get(index)?.as_u64().ok_or_else(fail)?)
                                .map_err(|_| fail())?
                        }
                    };
                    let off = self.get(*byte_offset)?.as_u64().ok_or_else(fail)?;
                    let v = self.get(*value)?;
                    let buf = self.out.buffers.entry(key).or_default();
                    write_bytes(buf, off, v).ok_or_else(fail)?;
                }
            }
            IrOp::GlobalLoad { addr } => {
                let off = self.get(*addr)?.as_u64().ok_or_else(fail)?;
                let val = read_bytes(&self.out.global, off, inst.result_type).ok_or_else(fail)?;
                self.set_result(inst, val);
            }
            IrOp::GlobalStore {
                addr,
                value,
                predicate,
            } => {
                if self.pred_active(block, idx, *predicate)? {
                    let off = self.get(*addr)?.as_u64().ok_or_else(fail)?;
                    let v = self.get(*value)?;
                    write_bytes(&mut self.out.global, off, v).ok_or_else(fail)?;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn exec_subgroup(
        &mut self,
        block: BlockId,
        idx: usize,
        inst: &IrInst,
        op: SubgroupOp,
        args: &[ValueId],
    ) -> Result<(), InterpError> {
        let fail = || InterpError::EvalFailed(block, idx);
        let bits = match op {
            SubgroupOp::LaneId => u64::from(self.input.lane_id),
            SubgroupOp::Ballot => {
                let p = self
                    .get(*args.first().ok_or_else(fail)?)?
                    .as_bool()
                    .ok_or_else(fail)?;
                if p && !self.out.demoted {
                    1u64 << (self.input.lane_id & 63)
                } else {
                    0
                }
            }
            SubgroupOp::Any | SubgroupOp::All => {
                let p = self
                    .get(*args.first().ok_or_else(fail)?)?
                    .as_bool()
                    .ok_or_else(fail)?;
                u64::from(p && !self.out.demoted)
            }
            _ => self.get(*args.first().ok_or_else(fail)?)?.lanes[0],
        };
        let val = InterpValue::scalar(inst.result_type, bits).ok_or_else(fail)?;
        self.set_result(inst, val);
        Ok(())
    }

    fn exec_io_or_subgroup(
        &mut self,
        block: BlockId,
        idx: usize,
        inst: &IrInst,
    ) -> Result<(), InterpError> {
        let fail = || InterpError::EvalFailed(block, idx);
        match &inst.op {
            IrOp::Phi { .. } | IrOp::LoopMerge { .. } => {}
            IrOp::LoadInput { location, .. } => {
                let val = self
                    .input
                    .inputs
                    .get(location)
                    .copied()
                    .ok_or(InterpError::MissingInput(block, idx))?;
                self.set_result(inst, val);
            }
            IrOp::LoadBuiltIn(kind) => {
                let val = self
                    .input
                    .builtins
                    .get(kind)
                    .copied()
                    .ok_or(InterpError::MissingInput(block, idx))?;
                self.set_result(inst, val);
            }
            IrOp::LoadRootConstant { parameter, dword } => {
                let val = self
                    .input
                    .root_constants
                    .get(&(*parameter, *dword))
                    .copied()
                    .ok_or(InterpError::MissingInput(block, idx))?;
                self.set_result(inst, val);
            }
            IrOp::BufferStride {
                fallback_stride, ..
            } => {
                let val = InterpValue::scalar(inst.result_type, u64::from(*fallback_stride))
                    .ok_or_else(fail)?;
                self.set_result(inst, val);
            }
            IrOp::IsHelperInvocation => {
                let val = InterpValue::scalar(
                    IrType::Scalar(ScalarType::Bool),
                    u64::from(self.out.demoted),
                )
                .ok_or_else(fail)?;
                self.set_result(inst, val);
            }
            IrOp::Subgroup { op, args } => self.exec_subgroup(block, idx, inst, *op, args)?,
            IrOp::StoreOutput {
                location,
                value,
                predicate,
            } => {
                if self.pred_active(block, idx, *predicate)? {
                    let v = self.get(*value)?;
                    self.out.outputs.extend([(*location, v)]);
                }
            }
            IrOp::StoreBuiltIn {
                kind,
                value,
                predicate,
            } => {
                if self.pred_active(block, idx, *predicate)? {
                    let v = self.get(*value)?;
                    self.out.builtin_outputs.extend([(*kind, v)]);
                }
            }
            IrOp::Barrier { .. } => self.out.barriers += 1,
            IrOp::Demote { predicate } => {
                if self.pred_active(block, idx, *predicate)? {
                    self.out.demoted = true;
                }
            }
            _ => return Err(fail()),
        }
        Ok(())
    }

    fn exec_non_term(
        &mut self,
        block: BlockId,
        idx: usize,
        inst: &IrInst,
    ) -> Result<(), InterpError> {
        if let Some(val) = self.eval_pure_op(block, idx, inst)? {
            self.set_result(inst, val);
            return Ok(());
        }
        if self.exec_mem_op(block, idx, inst)? {
            return Ok(());
        }
        self.exec_io_or_subgroup(block, idx, inst)
    }
}

pub(crate) fn interpret_module(
    module: &IrModule,
    input: &InterpInput,
) -> Result<InterpOutput, InterpError> {
    let by_id: BTreeMap<BlockId, &IrBlock> = module.blocks.iter().map(|b| (b.id, b)).collect();
    let mut state = InterpState::new(module, input);
    let mut prev_block: Option<BlockId> = None;
    let mut cur_block = module.entry_block;
    let max_steps = if input.max_steps == 0 {
        10_000
    } else {
        input.max_steps
    };
    let mut steps = 0usize;

    loop {
        let Some(&block) = by_id.get(&cur_block) else {
            return Err(InterpError::MissingBlock(cur_block));
        };
        let mut phi_updates = Vec::new();
        for inst in &block.instructions {
            let IrOp::Phi { incoming } = &inst.op else {
                break;
            };
            let Some(pred) = prev_block else {
                return Err(InterpError::MissingPhiIncoming(cur_block, cur_block));
            };
            let Some(&(_, val_id)) = incoming.iter().find(|&&(p, _)| p == pred) else {
                return Err(InterpError::MissingPhiIncoming(cur_block, pred));
            };
            if let Some(res) = inst.result {
                phi_updates.push((res, state.get(val_id)?));
            }
        }
        for (res, val) in phi_updates {
            state.values.extend([(res, val)]);
        }

        for (idx, inst) in block.instructions.iter().enumerate() {
            steps += 1;
            if steps > max_steps {
                return Err(InterpError::StepLimitExceeded);
            }
            match inst.op {
                IrOp::Branch { target } => {
                    prev_block = Some(cur_block);
                    cur_block = target;
                    break;
                }
                IrOp::BranchConditional {
                    cond,
                    true_target,
                    false_target,
                    ..
                } => {
                    let c = state
                        .get(cond)?
                        .as_bool()
                        .ok_or(InterpError::EvalFailed(cur_block, idx))?;
                    prev_block = Some(cur_block);
                    cur_block = if c { true_target } else { false_target };
                    break;
                }
                IrOp::Return => {
                    state.out.terminated_by_return = true;
                    return Ok(state.out);
                }
                IrOp::Unreachable => {
                    state.out.terminated_by_return = false;
                    return Ok(state.out);
                }
                _ => state.exec_non_term(cur_block, idx, inst)?,
            }
        }
    }
}
