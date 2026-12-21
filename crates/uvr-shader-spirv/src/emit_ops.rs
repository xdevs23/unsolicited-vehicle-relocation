// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rspirv::dr::{Builder, Operand};
use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{
    BlockId, EmissionErrorKind, IrErrorKind, IrModule, IrOp, IrType, ScalarType, ShaderError,
    ShaderStage, ValueId,
};

use crate::emit_global_va_table::ResolveGlobalVaFn;
use crate::emit_image::{ImageGatherArgs, ImageSampleArgs};
use crate::policy::LoweringPlan;
use crate::resources::Resources;
use crate::types::{EmittedValue, TypeCache};

#[derive(Debug, Clone, Copy)]
pub enum PhiHalf {
    Lo,
    Hi,
}

#[derive(Debug)]
pub struct PendingPhi {
    pub block_id: BlockId,
    pub block_index: usize,
    pub inst_index: usize,
    pub incoming: Vec<(BlockId, ValueId)>,
    pub half: Option<PhiHalf>,
}

pub struct Emitter<'a> {
    pub stage: ShaderStage,
    pub module: &'a IrModule,
    pub plan: &'a LoweringPlan,
    pub builder: Builder,
    pub types: TypeCache,
    pub resources: Resources,
    pub values: BTreeMap<ValueId, (IrType, EmittedValue)>,
    pub dual_values: BTreeSet<ValueId>,
    pub const_ints: BTreeMap<ValueId, (ScalarType, u64)>,
    pub u64_add_const: BTreeMap<ValueId, (ValueId, u64)>,
    pub entry_labels: BTreeMap<BlockId, Word>,
    pub edge_exits: BTreeMap<(BlockId, BlockId), Word>,
    pub current_block: BlockId,
    pub current_label: Word,
    pub pending_phis: Vec<PendingPhi>,
    pub padded_active_mask: Option<EmittedValue>,
    pub resolve_global_va_fn: Option<ResolveGlobalVaFn>,
    pub block_resolved_va: BTreeMap<(ValueId, bool), (u64, Word, Word)>,
    pub hoisted_buffer_strides: BTreeMap<u32, Word>,
}

impl Emitter<'_> {
    #[must_use]
    pub const fn err(&self, reason: EmissionErrorKind) -> ShaderError {
        ShaderError::EmissionFailed {
            stage: self.stage,
            reason,
        }
    }

    pub fn lookup(&self, id: ValueId) -> Result<(IrType, EmittedValue), ShaderError> {
        self.values.get(&id).copied().ok_or(ShaderError::InvalidIr {
            block: self.current_block,
            reason: IrErrorKind::UndefinedValue { value_id: id.0 },
        })
    }

    pub fn arg_value(&self, args: &[ValueId], idx: usize) -> Result<EmittedValue, ShaderError> {
        let &id = args
            .get(idx)
            .ok_or_else(|| self.err(EmissionErrorKind::InvalidOperandCount))?;
        Ok(self.lookup(id)?.1)
    }

    pub fn arg_single(&self, args: &[ValueId], idx: usize) -> Result<Word, ShaderError> {
        Ok(self.arg_value(args, idx)?.lo())
    }

    pub fn glsl_ext_inst(
        &mut self,
        res_ty: Word,
        op: GLOp,
        operands: &[Word],
    ) -> Result<Word, ShaderError> {
        let ext = self.types.glsl_ext();
        let ops: Vec<Operand> = operands.iter().copied().map(Operand::IdRef).collect();
        self.builder
            .ext_inst(res_ty, None, ext, op as u32, ops)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn mask_pred_with_padded_active(
        &mut self,
        pred: EmittedValue,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(active) = self.padded_active_mask else {
            return Ok(pred);
        };
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        self.emit_lane_2(pred, active, |this, pv, av| {
            this.builder
                .logical_and(bool_ty, None, pv, av)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }

    pub fn mask_opt_pred_with_padded_active(
        &mut self,
        pred: Option<EmittedValue>,
    ) -> Result<Option<EmittedValue>, ShaderError> {
        match pred {
            Some(p) => self.mask_pred_with_padded_active(p).map(Some),
            None => Ok(self.padded_active_mask),
        }
    }

    pub fn emit_lane_1<F>(&mut self, a: EmittedValue, mut f: F) -> Result<EmittedValue, ShaderError>
    where
        F: FnMut(&mut Self, Word) -> Result<Word, ShaderError>,
    {
        if a.is_dual() {
            let lo = f(self, a.lo())?;
            let hi = f(self, a.hi())?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(f(self, a.lo())?))
        }
    }

    pub fn emit_lane_2<F>(
        &mut self,
        a: EmittedValue,
        b: EmittedValue,
        mut f: F,
    ) -> Result<EmittedValue, ShaderError>
    where
        F: FnMut(&mut Self, Word, Word) -> Result<Word, ShaderError>,
    {
        if a.is_dual() || b.is_dual() {
            let lo = f(self, a.lo(), b.lo())?;
            let hi = f(self, a.hi(), b.hi())?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(f(self, a.lo(), b.lo())?))
        }
    }

    pub fn emit_lane_3<F>(
        &mut self,
        a: EmittedValue,
        b: EmittedValue,
        c: EmittedValue,
        mut f: F,
    ) -> Result<EmittedValue, ShaderError>
    where
        F: FnMut(&mut Self, Word, Word, Word) -> Result<Word, ShaderError>,
    {
        if a.is_dual() || b.is_dual() || c.is_dual() {
            let lo = f(self, a.lo(), b.lo(), c.lo())?;
            let hi = f(self, a.hi(), b.hi(), c.hi())?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(f(self, a.lo(), b.lo(), c.lo())?))
        }
    }

    pub(crate) fn emit_const_word(
        &mut self,
        bits: u64,
        result_type: IrType,
    ) -> Result<Word, ShaderError> {
        match result_type {
            IrType::Scalar(s) => Ok(self.types.const_scalar(&mut self.builder, s, bits)),
            IrType::Vector { lanes, scalar } => {
                let elem = self.types.const_scalar(&mut self.builder, scalar, bits);
                let vec_ty = self.types.vector_ty(&mut self.builder, lanes, scalar)?;
                Ok(self
                    .builder
                    .constant_composite(vec_ty, vec![elem; usize::from(lanes)]))
            }
            IrType::Void => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn emit_const_op(
        &mut self,
        bits: u64,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        self.emit_const_word(bits, result_type)
            .map(EmittedValue::Single)
    }

    fn emit_bitfield_insert(
        &mut self,
        base: ValueId,
        insert: ValueId,
        offset: ValueId,
        count: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, vb) = self.lookup(base)?;
        let (_, vi) = self.lookup(insert)?;
        let (_, vo) = self.lookup(offset)?;
        let (_, vc) = self.lookup(count)?;
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        if vb.is_dual() || vi.is_dual() || vo.is_dual() || vc.is_dual() {
            let lo = self
                .builder
                .bit_field_insert(res_ty, None, vb.lo(), vi.lo(), vo.lo(), vc.lo())
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let hi = self
                .builder
                .bit_field_insert(res_ty, None, vb.hi(), vi.hi(), vo.hi(), vc.hi())
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            let id = self
                .builder
                .bit_field_insert(res_ty, None, vb.lo(), vi.lo(), vo.lo(), vc.lo())
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            Ok(EmittedValue::Single(id))
        }
    }

    fn emit_bitfield_extract(
        &mut self,
        value: ValueId,
        offset: ValueId,
        count: ValueId,
        signed: bool,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, vv) = self.lookup(value)?;
        let (_, vo) = self.lookup(offset)?;
        let (_, vc) = self.lookup(count)?;
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        self.emit_lane_3(vv, vo, vc, |this, x, o, c| {
            if signed {
                this.builder.bit_field_s_extract(res_ty, None, x, o, c)
            } else {
                this.builder.bit_field_u_extract(res_ty, None, x, o, c)
            }
            .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }

    fn emit_extract_or_insert(
        &mut self,
        op: &IrOp,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        match op {
            IrOp::Extract { vector, index } => {
                let (_, vv) = self.lookup(*vector)?;
                self.emit_lane_1(vv, |this, v| {
                    this.builder
                        .composite_extract(res_ty, None, v, [*index])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
                })
            }
            IrOp::Insert {
                vector,
                element,
                index,
            } => {
                let (_, vv) = self.lookup(*vector)?;
                let (_, ve) = self.lookup(*element)?;
                self.emit_lane_2(vv, ve, |this, v, e| {
                    this.builder
                        .composite_insert(res_ty, None, e, v, [*index])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
                })
            }
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn emit_resource_value_op(
        &mut self,
        op: &IrOp,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        match op {
            IrOp::BufferLoad {
                binding_index,
                byte_offset,
            } => self.emit_buffer_load(*binding_index, *byte_offset, result_type),
            IrOp::BufferStride {
                binding_index,
                fallback_stride,
            } => self.emit_buffer_stride(*binding_index, *fallback_stride, result_type),
            IrOp::GlobalLoad { addr } => self.emit_global_load(*addr, result_type),
            IrOp::GlobalAtomic {
                op: atomic_op,
                addr,
                value,
                predicate,
            } => self.emit_global_atomic(*atomic_op, *addr, *value, *predicate),
            IrOp::GlobalAtomicCompareExchange {
                addr,
                expected,
                desired,
                predicate,
            } => self.emit_global_atomic_cmpxchg(*addr, *expected, *desired, *predicate),
            IrOp::BufferAtomic { .. }
            | IrOp::BufferAtomicCompareExchange { .. }
            | IrOp::SharedAtomic { .. }
            | IrOp::SharedAtomicCompareExchange { .. }
            | IrOp::ImageAtomic { .. }
            | IrOp::ImageAtomicCompareExchange { .. } => self.emit_atomic_value_op(op),
            IrOp::ImageSample {
                texture_binding,
                sampler,
                coords,
                lod,
                dref,
                const_offset,
                ..
            } => self.emit_image_sample(&ImageSampleArgs {
                texture_binding: *texture_binding,
                sampler: *sampler,
                coords: *coords,
                lod: *lod,
                dref: *dref,
                const_offset: *const_offset,
                result_type,
            }),
            IrOp::ImageGather {
                texture_binding,
                sampler,
                coords,
                component,
                dref,
                offset,
                ..
            } => self.emit_image_gather(&ImageGatherArgs {
                texture_binding: *texture_binding,
                sampler: *sampler,
                coords: *coords,
                component: *component,
                dref: *dref,
                offset: *offset,
                result_type,
            }),
            IrOp::ImageQuerySize {
                texture_binding,
                dim,
                lod,
            } => self.emit_image_query_size(*texture_binding, *dim, *lod, result_type),
            IrOp::ImageQueryLod {
                texture_binding,
                sampler,
                dim,
                coords,
            } => self.emit_image_query_lod(*texture_binding, *sampler, *dim, *coords, result_type),
            IrOp::ImageLoad {
                texture_binding,
                dim,
                coords,
                sample,
            } => self.emit_image_load(*texture_binding, *dim, *coords, *sample, result_type),
            IrOp::SharedLoad { byte_offset } => self.emit_shared_load(*byte_offset, result_type),
            IrOp::LoadRootConstant { parameter, dword } => {
                self.emit_load_root_constant(*parameter, *dword, result_type)
            }
            IrOp::LoadInput { location, .. } => self.emit_load_input(*location, result_type),
            IrOp::LoadBuiltIn(kind) => self.emit_load_builtin(*kind, result_type),
            IrOp::IsHelperInvocation => self.emit_is_helper_invocation(result_type),
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    pub fn emit_value_op(
        &mut self,
        op: &IrOp,
        result_id: Option<ValueId>,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        match op {
            IrOp::Const { bits } => self.emit_const_op(*bits, result_type),
            IrOp::Unary { op: uop, value } => {
                let (_, v) = self.lookup(*value)?;
                self.emit_lane_1(v, |this, x| this.emit_unary_word(*uop, result_type, x))
            }
            IrOp::Binary { op: bop, lhs, rhs } => {
                let (_, l) = self.lookup(*lhs)?;
                let (_, r) = self.lookup(*rhs)?;
                self.emit_lane_2(l, r, |this, a, b| {
                    this.emit_binary_word(*bop, result_type, a, b)
                })
            }
            IrOp::Fma { a, b, c } => {
                let (_, va) = self.lookup(*a)?;
                let (_, vb) = self.lookup(*b)?;
                let (_, vc) = self.lookup(*c)?;
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                self.emit_lane_3(va, vb, vc, |this, x, y, z| {
                    this.glsl_ext_inst(res_ty, GLOp::Fma, &[x, y, z])
                })
            }
            IrOp::BitFieldExtract {
                value,
                offset,
                count,
                signed,
            } => self.emit_bitfield_extract(*value, *offset, *count, *signed, result_type),
            IrOp::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => self.emit_bitfield_insert(*base, *insert, *offset, *count, result_type),
            IrOp::Compare {
                predicate,
                lhs,
                rhs,
            } => {
                let (lhs_ty, vl) = self.lookup(*lhs)?;
                let (_, vr) = self.lookup(*rhs)?;
                self.emit_lane_2(vl, vr, |this, a, b| {
                    this.emit_compare_word(*predicate, lhs_ty, result_type, a, b)
                })
            }
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                let (_, vc) = self.lookup(*cond)?;
                let (_, vt) = self.lookup(*if_true)?;
                let (_, vf) = self.lookup(*if_false)?;
                let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
                self.emit_lane_3(vc, vt, vf, |this, c, t, f| {
                    this.builder
                        .select(res_ty, None, c, t, f)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
                })
            }
            IrOp::Convert { value } => {
                let (src_ty, v) = self.lookup(*value)?;
                self.emit_lane_1(v, |this, x| this.emit_convert_word(src_ty, result_type, x))
            }
            IrOp::Bitcast { value } => {
                let (src_ty, v) = self.lookup(*value)?;
                self.emit_lane_1(v, |this, x| this.emit_bitcast_word(src_ty, result_type, x))
            }
            IrOp::Construct { elements } => self.emit_construct(elements, result_type),
            IrOp::Extract { .. } | IrOp::Insert { .. } => {
                self.emit_extract_or_insert(op, result_type)
            }
            IrOp::Subgroup { op: sub_op, args } => {
                self.emit_subgroup(result_id, *sub_op, args, result_type)
            }
            _ => self.emit_resource_value_op(op, result_type),
        }
    }

    fn emit_construct(
        &mut self,
        elements: &[ValueId],
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let mut vals = Vec::with_capacity(elements.len());
        let mut any_dual = false;
        for &elem in elements {
            let (_, v) = self.lookup(elem)?;
            any_dual |= v.is_dual();
            vals.push(v);
        }
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        if any_dual {
            let lo_elems: Vec<Word> = vals.iter().map(|v| v.lo()).collect();
            let hi_elems: Vec<Word> = vals.iter().map(|v| v.hi()).collect();
            let lo = self
                .builder
                .composite_construct(res_ty, None, lo_elems)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let hi = self
                .builder
                .composite_construct(res_ty, None, hi_elems)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            let elems: Vec<Word> = vals.iter().map(|v| v.lo()).collect();
            let id = self
                .builder
                .composite_construct(res_ty, None, elems)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            Ok(EmittedValue::Single(id))
        }
    }
}
