// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{EmissionErrorKind, IrOp, IrType, ShaderError, ValueId};

use crate::emit_ops::Emitter;
use crate::types::EmittedValue;

impl Emitter<'_> {
    pub(crate) fn emit_bitfield_insert(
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

    pub(crate) fn emit_bitfield_extract(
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

    pub(crate) fn emit_extract_or_insert(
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

    pub(crate) fn emit_construct(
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
