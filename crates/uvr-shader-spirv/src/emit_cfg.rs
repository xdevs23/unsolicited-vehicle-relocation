// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use spirv::{AddressingModel, FunctionControl, LoopControl, MemoryModel, SelectionControl, Word};
use uvr_shader_core::{
    BlockId, EmissionErrorKind, IrBlock, IrErrorKind, IrModule, IrOp, IrType, LoweringTarget,
    ShaderError, SpirvBinary,
};

use crate::cfg_order::{block_splits_inline, find_block_loop_merge, order_blocks_rpo};
use crate::dual_analysis::compute_dual_values;
use crate::emit_buffer_stride_table::emit_table_lookup_helpers;
use crate::emit_global::collect_u64_add_const;
use crate::emit_ops::{Emitter, PendingPhi, PhiHalf};
use crate::policy::plan_lowering;
use crate::resources::{
    declare_resources, emit_capabilities_and_extensions, emit_execution_modes,
    execution_model_for_stage,
};
use crate::types::{EmittedValue, TypeCache};

impl Emitter<'_> {
    fn entry_label(&self, block: BlockId) -> Result<Word, ShaderError> {
        self.entry_labels
            .get(&block)
            .copied()
            .ok_or(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::InvalidBranchTarget {
                    target_block: block,
                },
            })
    }

    fn record_edge_exit(
        &mut self,
        src_block: BlockId,
        target_block: BlockId,
        synthetic_continue: Option<Word>,
    ) {
        if target_block == src_block && synthetic_continue.is_some() {
            return;
        }
        self.edge_exits
            .extend([((src_block, target_block), self.current_label)]);
    }

    fn emit_block_phis(&mut self, block: &IrBlock) -> Result<(), ShaderError> {
        let emulate = self.plan.wave_lowering.is_emulate_wave64();
        for inst in &block.instructions {
            let IrOp::Phi { incoming } = &inst.op else {
                continue;
            };
            let Some(result_id) = inst.result else {
                return Err(self.err(EmissionErrorKind::InvalidBlockStructure));
            };
            let phi_ty = self.types.ir_type(&mut self.builder, inst.result_type)?;
            let Some(block_index) = self.builder.selected_block() else {
                return Err(self.err(EmissionErrorKind::BuilderFailed));
            };
            if emulate && self.dual_values.contains(&result_id) {
                let lo = self
                    .builder
                    .phi(phi_ty, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let lo_idx = self.current_block_inst_len(block_index)? - 1;
                self.pending_phis.push(PendingPhi {
                    block_id: block.id,
                    block_index,
                    inst_index: lo_idx,
                    incoming: incoming.clone(),
                    half: Some(PhiHalf::Lo),
                });
                let hi = self
                    .builder
                    .phi(phi_ty, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let hi_idx = self.current_block_inst_len(block_index)? - 1;
                self.pending_phis.push(PendingPhi {
                    block_id: block.id,
                    block_index,
                    inst_index: hi_idx,
                    incoming: incoming.clone(),
                    half: Some(PhiHalf::Hi),
                });
                self.values
                    .extend([(result_id, (inst.result_type, EmittedValue::Dual { lo, hi }))]);
            } else {
                let phi_word = self
                    .builder
                    .phi(phi_ty, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let inst_index = self.current_block_inst_len(block_index)? - 1;
                self.pending_phis.push(PendingPhi {
                    block_id: block.id,
                    block_index,
                    inst_index,
                    incoming: incoming.clone(),
                    half: None,
                });
                self.values.extend([(
                    result_id,
                    (inst.result_type, EmittedValue::Single(phi_word)),
                )]);
            }
        }
        Ok(())
    }

    fn current_block_inst_len(&self, block_index: usize) -> Result<usize, ShaderError> {
        let Some(fn_idx) = self.builder.selected_function() else {
            return Err(self.err(EmissionErrorKind::BuilderFailed));
        };
        Ok(
            self.builder.module_ref().functions[fn_idx].blocks[block_index]
                .instructions
                .len(),
        )
    }

    fn resolve_target_label(
        &self,
        block_id: BlockId,
        target: BlockId,
        synthetic_continue: Option<Word>,
    ) -> Result<Word, ShaderError> {
        if target == block_id
            && let Some(cont) = synthetic_continue
        {
            return Ok(cont);
        }
        self.entry_label(target)
    }

    fn emit_cond_branch(
        &mut self,
        block_id: BlockId,
        cond: uvr_shader_core::ValueId,
        targets: (BlockId, BlockId, Option<BlockId>),
        state: (bool, bool, Option<Word>),
    ) -> Result<(), ShaderError> {
        let (true_target, false_target, merge_block) = targets;
        let (emitted_loop_merge, split_loop_header, synthetic_continue) = state;
        let (_, cond_v) = self.lookup(cond)?;
        if cond_v.is_dual() {
            return Err(self.err(EmissionErrorKind::UnsupportedWaveLowering));
        }
        let cond_word = cond_v.lo();
        let true_label = self.resolve_target_label(block_id, true_target, synthetic_continue)?;
        let false_label = self.resolve_target_label(block_id, false_target, synthetic_continue)?;
        self.record_edge_exit(block_id, true_target, synthetic_continue);
        self.record_edge_exit(block_id, false_target, synthetic_continue);
        if true_label == false_label {
            return self
                .builder
                .branch(true_label)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        if (!emitted_loop_merge || split_loop_header)
            && let Some(merge_blk) = merge_block
            && merge_blk != block_id
        {
            let merge_label = self.entry_label(merge_blk)?;
            if merge_label != self.current_label {
                self.builder
                    .selection_merge(merge_label, SelectionControl::NONE)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            }
        }
        self.builder
            .branch_conditional(cond_word, true_label, false_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_block_inst(
        &mut self,
        block_id: BlockId,
        inst: &uvr_shader_core::IrInst,
        emitted_loop_merge: &mut bool,
        split_loop_header: bool,
        synthetic_continue: Option<Word>,
    ) -> Result<bool, ShaderError> {
        if self.emit_side_effect_op(&inst.op)? {
            return Ok(false);
        }
        match &inst.op {
            IrOp::Phi { .. } => Ok(false),
            IrOp::LoopMerge {
                merge_block,
                continue_block,
            } => {
                if !*emitted_loop_merge {
                    let merge_label = self.entry_label(*merge_block)?;
                    let cont_label = self.entry_label(*continue_block)?;
                    self.builder
                        .loop_merge(merge_label, cont_label, LoopControl::NONE, [])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    *emitted_loop_merge = true;
                }
                Ok(false)
            }
            IrOp::Branch { target } => {
                let target_label =
                    self.resolve_target_label(block_id, *target, synthetic_continue)?;
                self.record_edge_exit(block_id, *target, synthetic_continue);
                self.builder
                    .branch(target_label)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(true)
            }
            IrOp::BranchConditional {
                cond,
                true_target,
                false_target,
                merge_block,
            } => {
                self.emit_cond_branch(
                    block_id,
                    *cond,
                    (*true_target, *false_target, *merge_block),
                    (*emitted_loop_merge, split_loop_header, synthetic_continue),
                )?;
                Ok(true)
            }
            IrOp::Return => {
                self.builder
                    .ret()
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(true)
            }
            IrOp::Unreachable => {
                self.builder
                    .unreachable()
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(true)
            }
            other => {
                let emitted = self.emit_value_op(other, inst.result, inst.result_type)?;
                if let Some(res_id) = inst.result {
                    self.values.extend([(res_id, (inst.result_type, emitted))]);
                }
                Ok(false)
            }
        }
    }

    fn emit_block(&mut self, block: &IrBlock) -> Result<(), ShaderError> {
        self.current_block = block.id;
        self.block_resolved_va.clear();
        let entry = self.entry_label(block.id)?;
        let entered = self
            .builder
            .begin_block(Some(entry))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(entered, entry);
        self.current_label = entry;

        self.emit_block_phis(block)?;
        if block.id == self.module.entry_block {
            if let Some(total_threads) = self.plan.wave_lowering.padded_tail_threads() {
                self.padded_active_mask = Some(self.emit_padded_active_mask(total_threads)?);
            }
            self.hoist_entry_buffer_strides()?;
        }

        let loop_merge_info = find_block_loop_merge(block);
        let split_loop_header = loop_merge_info.is_some()
            && block_splits_inline(
                block,
                self.plan.use_demote_ext(),
                self.plan.wave_lowering.padded_tail_threads().is_some(),
            );
        let mut synthetic_continue: Option<Word> = None;
        let mut emitted_loop_merge = false;

        if let Some((merge_blk, cont_blk)) = loop_merge_info
            && split_loop_header
        {
            let merge_label = self.entry_label(merge_blk)?;
            let body_label = self.builder.id();
            let cont_label = if cont_blk == block.id {
                let c = self.builder.id();
                synthetic_continue = Some(c);
                c
            } else {
                self.entry_label(cont_blk)?
            };
            self.builder
                .loop_merge(merge_label, cont_label, LoopControl::NONE, [])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder
                .branch(body_label)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let entered_body = self
                .builder
                .begin_block(Some(body_label))
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            debug_assert_eq!(entered_body, body_label);
            self.current_label = body_label;
            emitted_loop_merge = true;
        }

        let mut terminated = false;
        for inst in &block.instructions {
            if self.emit_block_inst(
                block.id,
                inst,
                &mut emitted_loop_merge,
                split_loop_header,
                synthetic_continue,
            )? {
                terminated = true;
            }
        }

        if !terminated {
            return Err(ShaderError::InvalidIr {
                block: block.id,
                reason: IrErrorKind::MissingTerminator,
            });
        }

        if let Some(cont_label) = synthetic_continue {
            let entered_cont = self
                .builder
                .begin_block(Some(cont_label))
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            debug_assert_eq!(entered_cont, cont_label);
            self.builder
                .branch(entry)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.edge_exits.extend([((block.id, block.id), cont_label)]);
        }

        Ok(())
    }

    fn patch_phis(&mut self, fn_idx: usize) -> Result<(), ShaderError> {
        let known_blocks: BTreeSet<BlockId> = self.module.blocks.iter().map(|b| b.id).collect();
        let pending = std::mem::take(&mut self.pending_phis);
        for phi in pending {
            self.current_block = phi.block_id;
            let mut operands = Vec::with_capacity(phi.incoming.len() * 2);
            let mut seen_preds = BTreeSet::new();
            for (pred_block, val_id) in phi.incoming {
                if !self.entry_labels.contains_key(&pred_block) {
                    if known_blocks.contains(&pred_block) {
                        continue;
                    }
                    return Err(ShaderError::InvalidIr {
                        block: phi.block_id,
                        reason: IrErrorKind::InvalidBranchTarget {
                            target_block: pred_block,
                        },
                    });
                }
                let pred_label = self
                    .edge_exits
                    .get(&(pred_block, phi.block_id))
                    .copied()
                    .ok_or(ShaderError::InvalidIr {
                        block: pred_block,
                        reason: IrErrorKind::InvalidBranchTarget {
                            target_block: phi.block_id,
                        },
                    })?;
                if !seen_preds.insert(pred_label) {
                    continue;
                }
                let (_, emitted) = self.lookup(val_id)?;
                let val_word = match phi.half {
                    Some(PhiHalf::Hi) => emitted.hi(),
                    Some(PhiHalf::Lo) => emitted.lo(),
                    None => {
                        if emitted.is_dual() {
                            return Err(self.err(EmissionErrorKind::UnsupportedWaveLowering));
                        }
                        emitted.lo()
                    }
                };
                operands.push(Operand::IdRef(val_word));
                operands.push(Operand::IdRef(pred_label));
            }
            self.builder.module_mut().functions[fn_idx].blocks[phi.block_index].instructions
                [phi.inst_index]
                .operands = operands;
        }
        Ok(())
    }
}

pub fn emit_module(module: &IrModule, target: &LoweringTarget) -> Result<SpirvBinary, ShaderError> {
    let plan = plan_lowering(module, target)?;
    let stage = module.stage;
    let mut builder = Builder::new();
    builder.set_version(1, 5);
    emit_capabilities_and_extensions(&mut builder, module, &plan);
    let glsl_ext = builder.ext_inst_import("GLSL.std.450");
    let addr_model = if plan.usage.uses_global_memory {
        AddressingModel::PhysicalStorageBuffer64
    } else {
        AddressingModel::Logical
    };
    builder.memory_model(addr_model, MemoryModel::GLSL450);

    let mut types = TypeCache::new(stage, plan.native_f16(), plan.native_i16(), glsl_ext);
    let resources = declare_resources(&mut builder, &mut types, module, &plan)?;
    let resolve_global_va_fn =
        emit_table_lookup_helpers(&mut builder, &mut types, stage, &resources)?;

    let fail = || ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::BuilderFailed,
    };
    let void_ty = types.void_ty(&mut builder);
    let fn_ty = builder.type_function(void_ty, []);
    let body_fn = builder
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .map_err(|_| fail())?;
    let fn_idx = builder.selected_function().ok_or_else(fail)?;

    let ordered_blocks = order_blocks_rpo(module);
    let entry_labels: BTreeMap<BlockId, Word> = ordered_blocks
        .iter()
        .map(|b| (b.id, builder.id()))
        .collect();

    let has_padded_tail = plan.wave_lowering.padded_tail_threads().is_some();
    let dual_values = if plan.wave_lowering.is_emulate_wave64() {
        compute_dual_values(module, has_padded_tail)
    } else {
        BTreeSet::new()
    };
    let mut const_ints = BTreeMap::new();
    for block in &ordered_blocks {
        for inst in &block.instructions {
            if let Some(res_id) = inst.result
                && let IrOp::Const { bits } = inst.op
                && let IrType::Scalar(scalar) = inst.result_type
            {
                const_ints.extend([(res_id, (scalar, bits))]);
            }
        }
    }
    let u64_add_const = collect_u64_add_const(&ordered_blocks, &const_ints);

    let mut emitter = Emitter {
        stage,
        module,
        plan: &plan,
        builder,
        types,
        resources,
        values: BTreeMap::new(),
        dual_values,
        const_ints,
        u64_add_const,
        entry_labels,
        edge_exits: BTreeMap::new(),
        current_block: module.entry_block,
        current_label: 0,
        pending_phis: Vec::new(),
        padded_active_mask: None,
        resolve_global_va_fn,
        block_resolved_va: BTreeMap::new(),
        hoisted_buffer_strides: BTreeMap::new(),
    };

    for block in ordered_blocks {
        emitter.emit_block(block)?;
    }

    emitter.patch_phis(fn_idx)?;
    emitter.builder.end_function().map_err(|_| fail())?;
    let entry_fn = emitter.finalize_entry_fn(body_fn, void_ty, fn_ty)?;
    let exec_model = execution_model_for_stage(stage);
    emitter.builder.entry_point(
        exec_model,
        entry_fn,
        "main",
        emitter.resources.interface_vars.clone(),
    );
    emit_execution_modes(&mut emitter.builder, entry_fn, module, &plan);

    let words = emitter.builder.module().assemble();
    Ok(SpirvBinary {
        stage,
        words,
        entry_point: String::from("main"),
        required_subgroup_size: plan.required_subgroup_size,
        require_full_subgroups: plan.require_full_subgroups,
        workgroup_x_divisor: plan.workgroup_x_divisor,
        image_component_types: emitter.resources.image_component_types,
        image_view_kinds: emitter.resources.image_view_kinds,
    })
}
