// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, GroupOperation, LoopControl, Scope, Word};
use uvr_shader_core::{
    EmissionErrorKind, IrType, ScalarType, ShaderError, SubgroupReduceOp, ValueId,
};

use crate::emit_ops::Emitter;
use crate::types::{EmittedValue, WAVE32_LANES};

#[derive(Clone, Copy)]
enum ReduceClass {
    Signed,
    Unsigned,
    Float,
}

const fn reduce_class(scalar: ScalarType) -> Option<ReduceClass> {
    match scalar {
        ScalarType::Bool => None,
        ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => Some(ReduceClass::Signed),
        ScalarType::U16 | ScalarType::U32 | ScalarType::U64 => Some(ReduceClass::Unsigned),
        ScalarType::F16 | ScalarType::F32 | ScalarType::F64 => Some(ReduceClass::Float),
    }
}

struct ReduceWordArgs {
    op: SubgroupReduceOp,
    scalar: ScalarType,
    value: Word,
    word_mask: Word,
    lane_base: u32,
    init_acc: Word,
    init_has: Word,
}

impl Emitter<'_> {
    fn native_group_reduce_word(
        &mut self,
        op: SubgroupReduceOp,
        scalar: ScalarType,
        value: Word,
    ) -> Result<Word, ShaderError> {
        let Some(class) = reduce_class(scalar) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let ty = self
            .types
            .ir_type(&mut self.builder, IrType::Scalar(scalar))?;
        let scope = self.types.scope_const(&mut self.builder, Scope::Subgroup);
        let kind = GroupOperation::Reduce;
        let b = &mut self.builder;
        match (op, class) {
            (SubgroupReduceOp::Add, ReduceClass::Float) => {
                b.group_non_uniform_f_add(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Add, _) => {
                b.group_non_uniform_i_add(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Mul, ReduceClass::Float) => {
                b.group_non_uniform_f_mul(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Mul, _) => {
                b.group_non_uniform_i_mul(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Min, ReduceClass::Float) => {
                b.group_non_uniform_f_min(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Min, ReduceClass::Signed) => {
                b.group_non_uniform_s_min(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Min, ReduceClass::Unsigned) => {
                b.group_non_uniform_u_min(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Max, ReduceClass::Float) => {
                b.group_non_uniform_f_max(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Max, ReduceClass::Signed) => {
                b.group_non_uniform_s_max(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::Max, ReduceClass::Unsigned) => {
                b.group_non_uniform_u_max(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::BitAnd, _) => {
                b.group_non_uniform_bitwise_and(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::BitOr, _) => {
                b.group_non_uniform_bitwise_or(ty, None, scope, kind, value, None)
            }
            (SubgroupReduceOp::BitXor, _) => {
                b.group_non_uniform_bitwise_xor(ty, None, scope, kind, value, None)
            }
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn reduce_ballot_word(&mut self, args: &ReduceWordArgs) -> Result<(Word, Word), ShaderError> {
        let result_ty = IrType::Scalar(args.scalar);
        let elem_ty = self.types.ir_type(&mut self.builder, result_ty)?;
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let zero = self.types.const_u32(&mut self.builder, 0);
        let one = self.types.const_u32(&mut self.builder, 1);
        let const_true = self.types.const_bool(&mut self.builder, true);
        let scope = self.types.scope_const(&mut self.builder, Scope::Subgroup);

        let pre_label = self.current_label;
        let head_label = self.builder.id();
        let body_label = self.builder.id();
        let cont_label = self.builder.id();
        let merge_label = self.builder.id();
        let next_rem_id = self.builder.id();
        let next_acc_id = self.builder.id();

        self.builder
            .branch(head_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_labeled_block(head_label)?;
        let rem = self
            .builder
            .phi(
                u32_ty,
                None,
                [(args.word_mask, pre_label), (next_rem_id, cont_label)],
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let acc = self
            .builder
            .phi(
                elem_ty,
                None,
                [(args.init_acc, pre_label), (next_acc_id, cont_label)],
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let has = self
            .builder
            .phi(
                bool_ty,
                None,
                [(args.init_has, pre_label), (const_true, cont_label)],
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let done = self
            .builder
            .i_equal(bool_ty, None, rem, zero)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .loop_merge(merge_label, cont_label, LoopControl::NONE, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(done, merge_label, body_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_labeled_block(body_label)?;
        let bit = self.glsl_ext_inst(u32_ty, GLOp::FindILsb, &[rem])?;
        let lane = if args.lane_base == 0 {
            bit
        } else {
            let base = self.types.const_u32(&mut self.builder, args.lane_base);
            self.builder
                .i_add(u32_ty, None, bit, base)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        };
        let lane_val = self
            .builder
            .group_non_uniform_shuffle(elem_ty, None, scope, args.value, lane)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let combined = self.emit_binary_word(args.op.binary(), result_ty, acc, lane_val)?;
        let next_acc = self
            .builder
            .select(elem_ty, Some(next_acc_id), has, combined, lane_val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(next_acc, next_acc_id);
        let rem_minus_one = self
            .builder
            .i_sub(u32_ty, None, rem, one)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let next_rem = self
            .builder
            .bitwise_and(u32_ty, Some(next_rem_id), rem, rem_minus_one)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(next_rem, next_rem_id);
        self.builder
            .branch(cont_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_labeled_block(cont_label)?;
        self.builder
            .branch(head_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_labeled_block(merge_label)?;
        Ok((acc, has))
    }

    fn shuffle_reduce_word(
        &mut self,
        op: SubgroupReduceOp,
        scalar: ScalarType,
        value: Word,
    ) -> Result<Word, ShaderError> {
        let Some(identity_bits) = op.identity_bits(scalar) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let max_lanes = if self.plan.wave_lowering.is_emulate_wave64() {
            WAVE32_LANES
        } else {
            self.plan
                .required_subgroup_size
                .unwrap_or(self.plan.max_subgroup_size)
                .max(WAVE32_LANES)
        };
        let ballot_words = max_lanes.div_ceil(WAVE32_LANES).clamp(1, 4);
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let vec4_u32 = self
            .types
            .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
        let scope = self.types.scope_const(&mut self.builder, Scope::Subgroup);
        let const_true = self.types.const_bool(&mut self.builder, true);
        let ballot = self
            .builder
            .group_non_uniform_ballot(vec4_u32, None, scope, const_true)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let mut acc = self.emit_const_word(identity_bits, IrType::Scalar(scalar))?;
        let mut has = self.types.const_bool(&mut self.builder, false);
        for word_idx in 0..ballot_words {
            let word_mask = self
                .builder
                .composite_extract(u32_ty, None, ballot, [word_idx])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            (acc, has) = self.reduce_ballot_word(&ReduceWordArgs {
                op,
                scalar,
                value,
                word_mask,
                lane_base: word_idx * WAVE32_LANES,
                init_acc: acc,
                init_has: has,
            })?;
        }
        Ok(acc)
    }

    fn group_reduce_word(
        &mut self,
        op: SubgroupReduceOp,
        scalar: ScalarType,
        value: Word,
    ) -> Result<Word, ShaderError> {
        if self.plan.use_subgroup_arithmetic() {
            self.native_group_reduce_word(op, scalar, value)
        } else {
            self.shuffle_reduce_word(op, scalar, value)
        }
    }

    fn mask_reduce_input_with_padded_active(
        &mut self,
        op: SubgroupReduceOp,
        scalar: ScalarType,
        value: EmittedValue,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(active) = self.padded_active_mask else {
            return Ok(value);
        };
        let ty = IrType::Scalar(scalar);
        let Some(identity) = op.identity_bits(scalar) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let identity = self.emit_const_word(identity, ty)?;
        let res_ty = self.types.ir_type(&mut self.builder, ty)?;
        self.emit_lane_2(value, active, |this, value, active| {
            this.builder
                .select(res_ty, None, active, value, identity)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }

    pub(crate) fn emit_subgroup_reduce(
        &mut self,
        op: SubgroupReduceOp,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let IrType::Scalar(scalar) = result_type else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let value = self.arg_value(args, 0)?;
        if !self.plan.wave_lowering.is_emulate_wave64() {
            return self
                .group_reduce_word(op, scalar, value.lo())
                .map(EmittedValue::Single);
        }
        let value = self.mask_reduce_input_with_padded_active(op, scalar, value)?;
        let low = self.group_reduce_word(op, scalar, value.lo())?;
        let high = self.group_reduce_word(op, scalar, value.hi())?;
        self.emit_binary_word(op.binary(), result_type, low, high)
            .map(EmittedValue::Single)
    }
}
