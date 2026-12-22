// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Scope, Word};
use uvr_shader_core::{EmissionErrorKind, IrType, ScalarType, ShaderError, SubgroupOp, ValueId};

use crate::emit_ops::Emitter;
use crate::types::{EmittedValue, WAVE32_LANES, WAVE32_MASK};

impl Emitter<'_> {
    fn shuffle_within_half(
        &mut self,
        scope: Word,
        res_ty: Word,
        val: Word,
        lane_idx: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let lane_mask = self.types.const_u32(&mut self.builder, WAVE32_MASK);
        let lane_mod = self
            .builder
            .bitwise_and(u32_ty, None, lane_idx, lane_mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .group_non_uniform_shuffle(res_ty, None, scope, val, lane_mod)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn shuffle_across_halves(
        &mut self,
        scope: Word,
        res_ty: Word,
        val: EmittedValue,
        lane_idx: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let lane_mask = self.types.const_u32(&mut self.builder, WAVE32_MASK);
        let w32_lanes = self.types.const_u32(&mut self.builder, WAVE32_LANES);
        let lane_mod = self
            .builder
            .bitwise_and(u32_ty, None, lane_idx, lane_mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let from_lo = self
            .builder
            .group_non_uniform_shuffle(res_ty, None, scope, val.lo(), lane_mod)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let from_hi = self
            .builder
            .group_non_uniform_shuffle(res_ty, None, scope, val.hi(), lane_mod)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let zero = self.types.const_u32(&mut self.builder, 0);
        let hi_bit = self
            .builder
            .bitwise_and(u32_ty, None, lane_idx, w32_lanes)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let is_hi = self
            .builder
            .i_not_equal(bool_ty, None, hi_bit, zero)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .select(res_ty, None, is_hi, from_hi, from_lo)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_w64_ballot(
        &mut self,
        scope: Word,
        pred: EmittedValue,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let pred = self.mask_pred_with_padded_active(pred)?;
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let vec4_u32 = self
            .types
            .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
        let b_lo = self
            .builder
            .group_non_uniform_ballot(vec4_u32, None, scope, pred.lo())
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let b_hi = self
            .builder
            .group_non_uniform_ballot(vec4_u32, None, scope, pred.hi())
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo_u32 = self
            .builder
            .composite_extract(u32_ty, None, b_lo, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi_u32 = self
            .builder
            .composite_extract(u32_ty, None, b_hi, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.format_ballot_result(lo_u32, hi_u32, result_type)
    }

    fn emit_w64_broadcast_first(
        &mut self,
        scope: Word,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let val = self.arg_value(args, 0)?;
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        match args.len() {
            1 => {
                let id = self
                    .builder
                    .group_non_uniform_broadcast_first(res_ty, None, scope, val.lo())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            2 => {
                let pred = self.mask_pred_with_padded_active(self.arg_value(args, 1)?)?;
                let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
                let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
                let vec4_u32 = self
                    .types
                    .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
                let b_lo = self
                    .builder
                    .group_non_uniform_ballot(vec4_u32, None, scope, pred.lo())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let b_hi = self
                    .builder
                    .group_non_uniform_ballot(vec4_u32, None, scope, pred.hi())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let lo_mask = self
                    .builder
                    .composite_extract(u32_ty, None, b_lo, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let hi_mask = self
                    .builder
                    .composite_extract(u32_ty, None, b_hi, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let zero = self.types.const_u32(&mut self.builder, 0);
                let has_lo = self
                    .builder
                    .i_not_equal(bool_ty, None, lo_mask, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let has_hi = self
                    .builder
                    .i_not_equal(bool_ty, None, hi_mask, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let lane_lo = self.glsl_ext_inst(u32_ty, GLOp::FindILsb, &[lo_mask])?;
                let lane_hi = self.glsl_ext_inst(u32_ty, GLOp::FindILsb, &[hi_mask])?;
                let safe_lane_lo = self
                    .builder
                    .select(u32_ty, None, has_lo, lane_lo, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let safe_lane_hi = self
                    .builder
                    .select(u32_ty, None, has_hi, lane_hi, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let from_lo = self
                    .builder
                    .group_non_uniform_shuffle(res_ty, None, scope, val.lo(), safe_lane_lo)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let from_hi = self
                    .builder
                    .group_non_uniform_shuffle(res_ty, None, scope, val.hi(), safe_lane_hi)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let selected = self
                    .builder
                    .select(res_ty, None, has_lo, from_lo, from_hi)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(selected))
            }
            _ => Err(self.err(EmissionErrorKind::InvalidOperandCount)),
        }
    }

    fn emit_w64_quad(
        &mut self,
        scope: Word,
        op: SubgroupOp,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let val = self.arg_value(args, 0)?;
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        if op == SubgroupOp::QuadBroadcast {
            let lane = self.arg_value(args, 1)?;
            let lo = self
                .builder
                .group_non_uniform_quad_broadcast(res_ty, None, scope, val.lo(), lane.lo())
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let hi = self
                .builder
                .group_non_uniform_quad_broadcast(res_ty, None, scope, val.hi(), lane.hi())
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            return Ok(EmittedValue::Dual { lo, hi });
        }
        let dir_num = match op {
            SubgroupOp::QuadSwapX => 0u32,
            SubgroupOp::QuadSwapY => 1u32,
            _ => 2u32,
        };
        let dir = self.types.const_u32(&mut self.builder, dir_num);
        let lo = self
            .builder
            .group_non_uniform_quad_swap(res_ty, None, scope, val.lo(), dir)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .group_non_uniform_quad_swap(res_ty, None, scope, val.hi(), dir)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Dual { lo, hi })
    }

    pub(crate) fn emit_subgroup_wave64_on_32(
        &mut self,
        op: SubgroupOp,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let scope = self.types.scope_const(&mut self.builder, Scope::Subgroup);
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        match op {
            SubgroupOp::LaneId => {
                let lo = self.load_hw_subgroup_lane_id()?;
                let w32_lanes = self.types.const_u32(&mut self.builder, WAVE32_LANES);
                let hi = self
                    .builder
                    .i_add(u32_ty, None, lo, w32_lanes)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Dual { lo, hi })
            }
            SubgroupOp::Ballot => {
                let pred = self.arg_value(args, 0)?;
                self.emit_w64_ballot(scope, pred, result_type)
            }
            SubgroupOp::Any => {
                let pred = self.mask_pred_with_padded_active(self.arg_value(args, 0)?)?;
                let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
                let lo = self
                    .builder
                    .group_non_uniform_any(bool_ty, None, scope, pred.lo())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let hi = self
                    .builder
                    .group_non_uniform_any(bool_ty, None, scope, pred.hi())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let combined = self
                    .builder
                    .logical_or(bool_ty, None, lo, hi)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(combined))
            }
            SubgroupOp::All => {
                let raw_pred = self.arg_value(args, 0)?;
                let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
                let pred = if let Some(active) = self.padded_active_mask {
                    self.emit_lane_2(raw_pred, active, |this, pv, av| {
                        let inactive = this
                            .builder
                            .logical_not(bool_ty, None, av)
                            .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                        this.builder
                            .logical_or(bool_ty, None, inactive, pv)
                            .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
                    })?
                } else {
                    raw_pred
                };
                let lo = self
                    .builder
                    .group_non_uniform_all(bool_ty, None, scope, pred.lo())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let hi = self
                    .builder
                    .group_non_uniform_all(bool_ty, None, scope, pred.hi())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let combined = self
                    .builder
                    .logical_and(bool_ty, None, lo, hi)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(combined))
            }
            SubgroupOp::Reduce(reduce_op) => {
                self.emit_subgroup_reduce(reduce_op, args, result_type)
            }
            SubgroupOp::BroadcastFirst => self.emit_w64_broadcast_first(scope, args, result_type),
            SubgroupOp::Broadcast | SubgroupOp::Shuffle => {
                let val = self.arg_value(args, 0)?;
                let lane = self.arg_value(args, 1)?;
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                if lane.is_dual() {
                    let lo = self.shuffle_across_halves(scope, res_ty, val, lane.lo())?;
                    let hi = self.shuffle_across_halves(scope, res_ty, val, lane.hi())?;
                    Ok(EmittedValue::Dual { lo, hi })
                } else {
                    let id = self.shuffle_across_halves(scope, res_ty, val, lane.lo())?;
                    Ok(EmittedValue::Single(id))
                }
            }
            SubgroupOp::IntraHalfShuffle => {
                let val = self.arg_value(args, 0)?;
                let lane = self.arg_value(args, 1)?;
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                self.emit_lane_2(val, lane, |this, v, l| {
                    this.shuffle_within_half(scope, res_ty, v, l)
                })
            }
            SubgroupOp::QuadSwapX
            | SubgroupOp::QuadSwapY
            | SubgroupOp::QuadSwapDiagonal
            | SubgroupOp::QuadBroadcast => self.emit_w64_quad(scope, op, args, result_type),
        }
    }
}
