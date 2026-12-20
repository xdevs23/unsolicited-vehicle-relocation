// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{MemoryAccess, Scope, StorageClass, Word};
use uvr_shader_core::{
    AtomicOp, EmissionErrorKind, IrErrorKind, IrType, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::emit_ops::Emitter;
use crate::types::EmittedValue;

impl Emitter<'_> {
    fn lookup_u64_addr(&self, addr: ValueId) -> Result<EmittedValue, ShaderError> {
        let (addr_ty, addr_v) = self.lookup(addr)?;
        if addr_ty != IrType::Scalar(ScalarType::U64) {
            return Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        Ok(addr_v)
    }

    fn call_resolve_global_va(&mut self, addr: Word) -> Result<Word, ShaderError> {
        let Some(fn_id) = self.resolve_global_va_fn else {
            return Err(self.err(EmissionErrorKind::UnsupportedGlobalMemory));
        };
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        self.builder
            .function_call(u64_ty, None, fn_id, [addr])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn phys_u32_ptr(&mut self, host_addr: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let ptr_ty = self.types.pointer_ty(
            &mut self.builder,
            StorageClass::PhysicalStorageBuffer,
            u32_ty,
        );
        self.builder
            .convert_u_to_ptr(ptr_ty, None, host_addr)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn host_nonzero_cond(
        &mut self,
        host_addr: Word,
        pred: Option<Word>,
    ) -> Result<Word, ShaderError> {
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let zero64 = self.types.const_u64(&mut self.builder, 0);
        let nonzero = self
            .builder
            .i_not_equal(bool_ty, None, host_addr, zero64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        match pred {
            Some(p) => self
                .builder
                .logical_and(bool_ty, None, nonzero, p)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            None => Ok(nonzero),
        }
    }

    fn emit_global_load_word(
        &mut self,
        addr: Word,
        pred: Option<Word>,
        result_type: IrType,
    ) -> Result<Word, ShaderError> {
        let host = self.call_resolve_global_va(addr)?;
        let cond = self.host_nonzero_cond(host, pred)?;
        self.emit_predicated_value(Some(cond), result_type, |inner| {
            let ptr = inner.phys_u32_ptr(host)?;
            let u32_ty = inner.types.scalar_ty(&mut inner.builder, ScalarType::U32);
            let raw = inner
                .builder
                .load(
                    u32_ty,
                    None,
                    ptr,
                    Some(MemoryAccess::ALIGNED),
                    [Operand::LiteralBit32(4)],
                )
                .map_err(|_| inner.err(EmissionErrorKind::BuilderFailed))?;
            match result_type {
                IrType::Scalar(ScalarType::U32) => Ok(raw),
                IrType::Scalar(s @ (ScalarType::I32 | ScalarType::F32)) => {
                    let dst_ty = inner.types.scalar_ty(&mut inner.builder, s);
                    inner
                        .builder
                        .bitcast(dst_ty, None, raw)
                        .map_err(|_| inner.err(EmissionErrorKind::BuilderFailed))
                }
                _ => Err(inner.err(EmissionErrorKind::UnsupportedOperation)),
            }
        })
    }

    pub fn emit_global_load(
        &mut self,
        addr: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let addr_v = self.lookup_u64_addr(addr)?;
        if let Some(active) = self.padded_active_mask {
            return self.emit_lane_2(addr_v, active, |this, addr_w, pred_w| {
                this.emit_global_load_word(addr_w, Some(pred_w), result_type)
            });
        }
        self.emit_lane_1(addr_v, |this, addr_w| {
            this.emit_global_load_word(addr_w, None, result_type)
        })
    }

    fn emit_global_store_word(
        &mut self,
        addr: Word,
        val: Word,
        pred: Option<Word>,
    ) -> Result<(), ShaderError> {
        let host = self.call_resolve_global_va(addr)?;
        let cond = self.host_nonzero_cond(host, pred)?;
        self.emit_predicated(Some(cond), |inner| {
            let ptr = inner.phys_u32_ptr(host)?;
            inner
                .builder
                .store(
                    ptr,
                    val,
                    Some(MemoryAccess::ALIGNED),
                    [Operand::LiteralBit32(4)],
                )
                .map_err(|_| inner.err(EmissionErrorKind::BuilderFailed))
        })
    }

    pub fn emit_global_store(
        &mut self,
        addr: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let addr_v = self.lookup_u64_addr(addr)?;
        let (_, val_v) = self.lookup(value)?;
        let pred_v = predicate
            .map(|p| self.lookup(p).map(|(_, v)| v))
            .transpose()?;
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = addr_v.is_dual() || val_v.is_dual() || pred_v.is_some_and(EmittedValue::is_dual);
        self.emit_global_store_word(addr_v.lo(), val_v.lo(), pred_v.map(EmittedValue::lo))?;
        if dual {
            self.emit_global_store_word(addr_v.hi(), val_v.hi(), pred_v.map(EmittedValue::hi))?;
        }
        Ok(())
    }

    fn emit_global_atomic_guarded<F>(
        &mut self,
        addr: ValueId,
        predicate: Option<ValueId>,
        mut body: F,
    ) -> Result<EmittedValue, ShaderError>
    where
        F: FnMut(&mut Self, Word, fn(EmittedValue) -> Word) -> Result<Word, ShaderError>,
    {
        let addr_v = self.lookup_u64_addr(addr)?;
        let pred_v = predicate
            .map(|p| self.lookup(p).map(|(_, v)| v))
            .transpose()?;
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = self.plan.wave_lowering.is_emulate_wave64();
        let mut emit_half = |this: &mut Self, pick: fn(EmittedValue) -> Word| {
            let host = this.call_resolve_global_va(pick(addr_v))?;
            let cond = this.host_nonzero_cond(host, pred_v.map(pick))?;
            this.emit_predicated_value(Some(cond), IrType::Scalar(ScalarType::U32), |inner| {
                let ptr = inner.phys_u32_ptr(host)?;
                body(inner, ptr, pick)
            })
        };
        let lo = emit_half(self, EmittedValue::lo)?;
        if dual {
            let hi = emit_half(self, EmittedValue::hi)?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(lo))
        }
    }

    pub fn emit_global_atomic(
        &mut self,
        op: AtomicOp,
        addr: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, val_v) = self.lookup(value)?;
        self.emit_global_atomic_guarded(addr, predicate, |inner, ptr, pick| {
            inner.emit_atomic_word_at_ptr(op, ptr, Scope::Device, pick(val_v))
        })
    }

    pub fn emit_global_atomic_cmpxchg(
        &mut self,
        addr: ValueId,
        expected: ValueId,
        desired: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, exp_v) = self.lookup(expected)?;
        let (_, des_v) = self.lookup(desired)?;
        self.emit_global_atomic_guarded(addr, predicate, |inner, ptr, pick| {
            inner.emit_cas_word_at_ptr(ptr, Scope::Device, pick(exp_v), pick(des_v))
        })
    }

    pub fn emit_is_helper_invocation(
        &mut self,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if result_type != IrType::Scalar(ScalarType::Bool) {
            return Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        if self.stage != ShaderStage::Fragment {
            let false_val = self
                .types
                .const_scalar(&mut self.builder, ScalarType::Bool, 0);
            return Ok(EmittedValue::Single(false_val));
        }
        let Some(var) = self.resources.helper_invocation_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let loaded = self
            .builder
            .load(bool_ty, None, var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Single(loaded))
    }
}
