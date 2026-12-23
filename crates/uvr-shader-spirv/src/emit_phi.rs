// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rspirv::dr::Operand;
use spirv::Word;
use uvr_shader_core::{
    BlockId, EmissionErrorKind, IrBlock, IrErrorKind, IrOp, ShaderError, ValueId,
};

use crate::emit_ops::{Emitter, PendingPhi, PhiHalf};
use crate::types::EmittedValue;

impl Emitter<'_> {
    fn push_pending_phi(
        &mut self,
        block_id: BlockId,
        block_index: usize,
        phi_ty: Word,
        incoming: &[(BlockId, ValueId)],
        half: Option<PhiHalf>,
    ) -> Result<Word, ShaderError> {
        let word = self
            .builder
            .phi(phi_ty, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let inst_index = self.current_block_inst_len(block_index)? - 1;
        self.pending_phis.push(PendingPhi {
            block_id,
            block_index,
            inst_index,
            incoming: incoming.to_vec(),
            half,
        });
        Ok(word)
    }

    pub(crate) fn emit_block_phis(&mut self, block: &IrBlock) -> Result<(), ShaderError> {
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
            let emitted = if emulate && self.dual_values.contains(&result_id) {
                let lo = self.push_pending_phi(
                    block.id,
                    block_index,
                    phi_ty,
                    incoming,
                    Some(PhiHalf::Lo),
                )?;
                let hi = self.push_pending_phi(
                    block.id,
                    block_index,
                    phi_ty,
                    incoming,
                    Some(PhiHalf::Hi),
                )?;
                EmittedValue::Dual { lo, hi }
            } else {
                let phi_word =
                    self.push_pending_phi(block.id, block_index, phi_ty, incoming, None)?;
                EmittedValue::Single(phi_word)
            };
            self.values
                .extend([(result_id, (inst.result_type, emitted))]);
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

    pub(crate) fn patch_phis(&mut self, fn_idx: usize) -> Result<(), ShaderError> {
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
