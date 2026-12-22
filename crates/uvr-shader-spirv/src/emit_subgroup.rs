// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Scope, Word};
use uvr_shader_core::{
    EmissionErrorKind, IrType, ScalarType, ShaderError, SubgroupOp, ValueId, WaveSize,
};

use crate::emit_ops::Emitter;
use crate::policy::WaveLowering;
use crate::policy_scan_broadcast::NarrowBroadcastIdentity;
use crate::types::{EmittedValue, WAVE32_LANES, WAVE64_LANES};

impl Emitter<'_> {
    fn effective_native_subgroup_size(&self) -> u32 {
        match self.plan.wave_lowering {
            WaveLowering::EmulateWave64OnWave32(_) => WAVE64_LANES,
            WaveLowering::NarrowWave64ToWave32 => {
                self.plan.required_subgroup_size.unwrap_or(WAVE32_LANES)
            }
            WaveLowering::RequireNative(lanes) => self.plan.required_subgroup_size.unwrap_or(lanes),
            WaveLowering::AnySubgroup => self
                .plan
                .required_subgroup_size
                .unwrap_or_else(|| self.module.wave_size.lanes()),
        }
    }

    fn const_lane_uint(&self, lane_id: ValueId) -> Option<u64> {
        let &(scalar, bits) = self.const_ints.get(&lane_id)?;
        match scalar {
            ScalarType::U16 | ScalarType::I16 => Some(bits & 0xFFFF),
            ScalarType::U32 | ScalarType::I32 => Some(bits & 0xFFFF_FFFF),
            ScalarType::U64 | ScalarType::I64 => Some(bits),
            _ => None,
        }
    }

    fn emit_narrow_broadcast_identity(
        &mut self,
        identity: NarrowBroadcastIdentity,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        match identity {
            NarrowBroadcastIdentity::SelfValue(val_id) => Ok(self.lookup(val_id)?.1),
            NarrowBroadcastIdentity::BroadcastLaneZero(val_id) => {
                let val = self.lookup(val_id)?.1.lo();
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                let scope = self.types.scope_const(&mut self.builder, Scope::Subgroup);
                let zero = self.types.const_u32(&mut self.builder, 0);
                let id = self
                    .builder
                    .group_non_uniform_broadcast(res_ty, None, scope, val, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            NarrowBroadcastIdentity::ConstBits(bits) => self
                .emit_const_word(bits, result_type)
                .map(EmittedValue::Single),
            NarrowBroadcastIdentity::ActiveLaneShuffle => {
                Err(self.err(EmissionErrorKind::UnsupportedOperation))
            }
        }
    }

    pub fn emit_subgroup(
        &mut self,
        result_id: Option<ValueId>,
        op: SubgroupOp,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if self.plan.wave_lowering.is_emulate_wave64() {
            return self.emit_subgroup_wave64_on_32(op, args, result_type);
        }
        self.emit_subgroup_native(result_id, op, args, result_type)
    }

    pub(crate) fn load_hw_subgroup_lane_id(&mut self) -> Result<Word, ShaderError> {
        let Some(var) = self.resources.subgroup_local_id_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        self.builder
            .load(u32_ty, None, var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn format_ballot_result(
        &mut self,
        lo_u32: Word,
        hi_u32: Word,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        match self.types.lower_type(result_type) {
            IrType::Scalar(ScalarType::U64) => Ok(EmittedValue::Single(
                self.pack_u32_pair_to_u64(lo_u32, hi_u32)?,
            )),
            IrType::Scalar(ScalarType::I64) => {
                let combined = self.pack_u32_pair_to_u64(lo_u32, hi_u32)?;
                let i64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::I64);
                let signed = self
                    .builder
                    .bitcast(i64_ty, None, combined)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(signed))
            }
            IrType::Scalar(ScalarType::U32) => Ok(EmittedValue::Single(lo_u32)),
            IrType::Scalar(ScalarType::I32) => {
                let i32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::I32);
                let signed = self
                    .builder
                    .bitcast(i32_ty, None, lo_u32)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(signed))
            }
            IrType::Vector {
                lanes: 2,
                scalar: ScalarType::U32,
            } => {
                let vec2_u32 = self
                    .types
                    .vector_ty(&mut self.builder, 2, ScalarType::U32)?;
                let pair = self
                    .builder
                    .composite_construct(vec2_u32, None, [lo_u32, hi_u32])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(pair))
            }
            IrType::Vector {
                lanes: 2,
                scalar: ScalarType::I32,
            } => {
                let i32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::I32);
                let lo_i = self
                    .builder
                    .bitcast(i32_ty, None, lo_u32)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let hi_i = self
                    .builder
                    .bitcast(i32_ty, None, hi_u32)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let vec2_i32 = self
                    .types
                    .vector_ty(&mut self.builder, 2, ScalarType::I32)?;
                let pair = self
                    .builder
                    .composite_construct(vec2_i32, None, [lo_i, hi_i])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(pair))
            }
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn emit_native_ballot(
        &mut self,
        scope: Word,
        pred: Word,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let vec4_u32 = self
            .types
            .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
        let ballot = self
            .builder
            .group_non_uniform_ballot(vec4_u32, None, scope, pred)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let lo = self
            .builder
            .composite_extract(u32_ty, None, ballot, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .composite_extract(u32_ty, None, ballot, [1])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.format_ballot_result(lo, hi, result_type)
    }

    fn emit_native_broadcast_first(
        &mut self,
        scope: Word,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let val = self.arg_single(args, 0)?;
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        match args.len() {
            1 => {
                let id = self
                    .builder
                    .group_non_uniform_broadcast_first(res_ty, None, scope, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            2 => {
                let pred = self.arg_single(args, 1)?;
                if self.types.is_const_bool(pred, true) {
                    let id = self
                        .builder
                        .group_non_uniform_broadcast_first(res_ty, None, scope, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    return Ok(EmittedValue::Single(id));
                }
                let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
                let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
                let vec4_u32 = self
                    .types
                    .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
                let ballot = self
                    .builder
                    .group_non_uniform_ballot(vec4_u32, None, scope, pred)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let lo = self
                    .builder
                    .composite_extract(u32_ty, None, ballot, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let zero = self.types.const_u32(&mut self.builder, 0);
                let has_lo = self
                    .builder
                    .i_not_equal(bool_ty, None, lo, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let lane_lo = self.glsl_ext_inst(u32_ty, GLOp::FindILsb, &[lo])?;
                let safe_lane_lo = self
                    .builder
                    .select(u32_ty, None, has_lo, lane_lo, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let lane = if self.effective_native_subgroup_size() <= WAVE32_LANES {
                    safe_lane_lo
                } else {
                    let hi = self
                        .builder
                        .composite_extract(u32_ty, None, ballot, [1])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let has_hi = self
                        .builder
                        .i_not_equal(bool_ty, None, hi, zero)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let lane_hi_rel = self.glsl_ext_inst(u32_ty, GLOp::FindILsb, &[hi])?;
                    let w32 = self.types.const_u32(&mut self.builder, WAVE32_LANES);
                    let lane_hi = self
                        .builder
                        .i_add(u32_ty, None, lane_hi_rel, w32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let safe_lane_hi = self
                        .builder
                        .select(u32_ty, None, has_hi, lane_hi, zero)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    self.builder
                        .select(u32_ty, None, has_lo, safe_lane_lo, safe_lane_hi)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                };
                let id = self
                    .builder
                    .group_non_uniform_shuffle(res_ty, None, scope, val, lane)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            _ => Err(self.err(EmissionErrorKind::InvalidOperandCount)),
        }
    }

    fn load_subgroup_size(&mut self) -> Result<Option<Word>, ShaderError> {
        let Some(sg_size_var) = self.resources.subgroup_size_var else {
            return Ok(None);
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        self.builder
            .load(u32_ty, None, sg_size_var, None, [])
            .map(Some)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn guard_intra_half_lane(&mut self, lane: Word) -> Result<Word, ShaderError> {
        let Some(sg_size) = self.load_subgroup_size()? else {
            return Ok(lane);
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let hw_lane = self.load_hw_subgroup_lane_id()?;
        let in_bounds = self
            .builder
            .u_less_than(bool_ty, None, lane, sg_size)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .select(u32_ty, None, in_bounds, lane, hw_lane)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn guard_dynamic_broadcast_lane(
        &mut self,
        lane_id: ValueId,
        eff_sg: u32,
    ) -> Result<Word, ShaderError> {
        let (lane_ir_ty, lane_emitted) = self.lookup(lane_id)?;
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let raw_lane = lane_emitted.lo();
        let lane_u32 = match self.types.lower_type(lane_ir_ty) {
            IrType::Scalar(ScalarType::U32) => raw_lane,
            IrType::Scalar(ScalarType::I32) => self
                .builder
                .bitcast(u32_ty, None, raw_lane)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?,
            IrType::Scalar(
                ScalarType::U16 | ScalarType::I16 | ScalarType::U64 | ScalarType::I64,
            ) => self
                .builder
                .u_convert(u32_ty, None, raw_lane)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?,
            _ => return Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        };
        let lane_mask = if let Some(sg_size) = self.load_subgroup_size()? {
            let one = self.types.const_u32(&mut self.builder, 1);
            self.builder
                .i_sub(u32_ty, None, sg_size, one)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        } else {
            self.types
                .const_u32(&mut self.builder, eff_sg.saturating_sub(1))
        };
        self.builder
            .bitwise_and(u32_ty, None, lane_u32, lane_mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_native_broadcast(
        &mut self,
        result_id: Option<ValueId>,
        scope: Word,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let eff_sg = self.effective_native_subgroup_size();
        if self.module.wave_size == WaveSize::Wave64
            && eff_sg <= WAVE32_LANES
            && let Some(res_id) = result_id
            && let Some(&identity) = self.plan.usage.narrow_broadcast_identities.get(&res_id)
            && !matches!(identity, NarrowBroadcastIdentity::ActiveLaneShuffle)
        {
            return self.emit_narrow_broadcast_identity(identity, result_type);
        }
        let val = self.arg_single(args, 0)?;
        let &lane_id = args
            .get(1)
            .ok_or_else(|| self.err(EmissionErrorKind::InvalidOperandCount))?;
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        if let Some(const_lane) = self.const_lane_uint(lane_id) {
            if const_lane >= u64::from(eff_sg) {
                return Err(self.err(EmissionErrorKind::UnsupportedWaveLowering));
            }
            let lane = self.arg_single(args, 1)?;
            let id = self
                .builder
                .group_non_uniform_broadcast(res_ty, None, scope, val, lane)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            Ok(EmittedValue::Single(id))
        } else {
            let lane = self.guard_dynamic_broadcast_lane(lane_id, eff_sg)?;
            let id = self
                .builder
                .group_non_uniform_shuffle(res_ty, None, scope, val, lane)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            Ok(EmittedValue::Single(id))
        }
    }

    fn emit_subgroup_native(
        &mut self,
        result_id: Option<ValueId>,
        op: SubgroupOp,
        args: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let scope = self.types.scope_const(&mut self.builder, Scope::Subgroup);
        match op {
            SubgroupOp::Reduce(reduce_op) => {
                self.emit_subgroup_reduce(reduce_op, args, result_type)
            }
            SubgroupOp::LaneId => Ok(EmittedValue::Single(self.load_hw_subgroup_lane_id()?)),
            SubgroupOp::Ballot => {
                let pred = self.arg_single(args, 0)?;
                self.emit_native_ballot(scope, pred, result_type)
            }
            SubgroupOp::Broadcast => {
                self.emit_native_broadcast(result_id, scope, args, result_type)
            }
            SubgroupOp::BroadcastFirst => {
                self.emit_native_broadcast_first(scope, args, result_type)
            }
            SubgroupOp::Shuffle | SubgroupOp::IntraHalfShuffle => {
                let val = self.arg_single(args, 0)?;
                let raw_lane = self.arg_single(args, 1)?;
                let lane = if op == SubgroupOp::IntraHalfShuffle {
                    self.guard_intra_half_lane(raw_lane)?
                } else {
                    raw_lane
                };
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                let id = self
                    .builder
                    .group_non_uniform_shuffle(res_ty, None, scope, val, lane)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            SubgroupOp::QuadSwapX | SubgroupOp::QuadSwapY | SubgroupOp::QuadSwapDiagonal => {
                let val = self.arg_single(args, 0)?;
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                let dir_num = match op {
                    SubgroupOp::QuadSwapX => 0u32,
                    SubgroupOp::QuadSwapY => 1u32,
                    _ => 2u32,
                };
                let dir = self.types.const_u32(&mut self.builder, dir_num);
                let id = self
                    .builder
                    .group_non_uniform_quad_swap(res_ty, None, scope, val, dir)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            SubgroupOp::QuadBroadcast => {
                let val = self.arg_single(args, 0)?;
                let lane = self.arg_single(args, 1)?;
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                let id = self
                    .builder
                    .group_non_uniform_quad_broadcast(res_ty, None, scope, val, lane)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            SubgroupOp::Any => {
                let pred = self.arg_single(args, 0)?;
                let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
                let id = self
                    .builder
                    .group_non_uniform_any(bool_ty, None, scope, pred)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
            SubgroupOp::All => {
                let pred = self.arg_single(args, 0)?;
                let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
                let id = self
                    .builder
                    .group_non_uniform_all(bool_ty, None, scope, pred)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmittedValue::Single(id))
            }
        }
    }

    pub(crate) fn pack_u32_pair_to_u64(&mut self, lo: Word, hi: Word) -> Result<Word, ShaderError> {
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        let lo64 = self
            .builder
            .u_convert(u64_ty, None, lo)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi64 = self
            .builder
            .u_convert(u64_ty, None, hi)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let word_bits = self
            .types
            .const_u64(&mut self.builder, u64::from(u32::BITS));
        let hi_shifted = self
            .builder
            .shift_left_logical(u64_ty, None, hi64, word_bits)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .bitwise_or(u64_ty, None, lo64, hi_shifted)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }
}
