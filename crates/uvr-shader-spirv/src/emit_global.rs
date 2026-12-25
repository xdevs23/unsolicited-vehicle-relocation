// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rspirv::dr::Operand;
use spirv::{MemoryAccess, Scope, StorageClass, Word};
use uvr_shader_core::{
    AtomicOp, BinaryOp, EmissionErrorKind, IrBlock, IrErrorKind, IrOp, IrType, ScalarType,
    ShaderError, ShaderStage, ValueId,
};

use crate::emit_ops::Emitter;
use crate::types::EmittedValue;

const MAX_COALESCED_GLOBAL_DELTA_BYTES: u64 = 64;

#[must_use]
pub fn collect_u64_add_const(
    ordered_blocks: &[&IrBlock],
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
) -> BTreeMap<ValueId, (ValueId, u64)> {
    let mut u64_add_const: BTreeMap<ValueId, (ValueId, u64)> = BTreeMap::new();
    for block in ordered_blocks {
        for inst in &block.instructions {
            if let Some(res_id) = inst.result
                && inst.result_type == IrType::Scalar(ScalarType::U64)
                && let IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs,
                    rhs,
                } = inst.op
            {
                let pair = match (const_ints.get(&lhs), const_ints.get(&rhs)) {
                    (_, Some(&(ScalarType::U64, delta))) => Some((lhs, delta)),
                    (Some(&(ScalarType::U64, delta)), _) => Some((rhs, delta)),
                    _ => None,
                };
                if let Some((base, delta)) = pair {
                    let (root, total) = match u64_add_const.get(&base) {
                        Some(&(r, prev)) => match prev.checked_add(delta) {
                            Some(sum) => (r, sum),
                            None => (base, delta),
                        },
                        None => (base, delta),
                    };
                    u64_add_const.extend([(res_id, (root, total))]);
                }
            }
        }
    }
    u64_add_const
}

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

    fn call_resolve_global_va(
        &mut self,
        addr_id: ValueId,
        addr_word: Word,
        is_hi_half: bool,
    ) -> Result<Word, ShaderError> {
        let (root_id, delta) = self
            .u64_add_const
            .get(&addr_id)
            .copied()
            .unwrap_or((addr_id, 0));
        if let Some(&(cached_delta, cached_host, cached_rem)) =
            self.block_resolved_va.get(&(root_id, is_hi_half))
            && let Some(rel) = delta.checked_sub(cached_delta)
            && rel <= MAX_COALESCED_GLOBAL_DELTA_BYTES
            && rel.is_multiple_of(4)
        {
            if rel == 0 {
                return Ok(cached_host);
            }
            let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
            let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
            let c0 = self.types.const_u64(&mut self.builder, 0);
            let c_rel = self.types.const_u64(&mut self.builder, rel);
            let c_needed_bytes = self.types.const_u64(&mut self.builder, rel + 4);
            let in_span = self
                .builder
                .u_greater_than_equal(bool_ty, None, cached_rem, c_needed_bytes)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let shifted = self
                .builder
                .i_add(u64_ty, None, cached_host, c_rel)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            return self
                .builder
                .select(u64_ty, None, in_span, shifted, c0)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }

        let Some(resolve_fn) = self.guest_addresses.guest_spans.as_ref() else {
            return Err(self.err(EmissionErrorKind::UnsupportedGlobalMemory));
        };
        let fn_id = resolve_fn.fn_id;
        let result_ty = resolve_fn.result_ty;
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        let packed = self
            .builder
            .function_call(result_ty, None, fn_id, [addr_word])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let host = self
            .builder
            .composite_extract(u64_ty, None, packed, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let rem = self
            .builder
            .composite_extract(u64_ty, None, packed, [1])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.block_resolved_va
            .extend([((root_id, is_hi_half), (delta, host, rem))]);
        Ok(host)
    }

    fn coherent_phys_u32_ptr(&mut self, host_addr: Word) -> Result<Word, ShaderError> {
        let Some(block_ty) = self.resources.coherent_word_block_ty else {
            return Err(self.err(EmissionErrorKind::UnsupportedGlobalMemory));
        };
        let block_ptr = self.host_ptr(host_addr, block_ty)?;
        let ptr_ty = self.phys_u32_ptr_ty();
        let member = self.types.const_u32(&mut self.builder, 0);
        self.builder
            .access_chain(ptr_ty, None, block_ptr, [member])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn phys_u32_ptr_ty(&mut self) -> Word {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        self.types.pointer_ty(
            &mut self.builder,
            StorageClass::PhysicalStorageBuffer,
            u32_ty,
        )
    }

    fn phys_u32_ptr(&mut self, host_addr: Word, coherent: bool) -> Result<Word, ShaderError> {
        if coherent {
            return self.coherent_phys_u32_ptr(host_addr);
        }
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        self.host_ptr(host_addr, u32_ty)
    }

    fn host_ptr(&mut self, host_addr: Word, pointee: Word) -> Result<Word, ShaderError> {
        let ptr_ty = self.types.pointer_ty(
            &mut self.builder,
            StorageClass::PhysicalStorageBuffer,
            pointee,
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
        addr_id: ValueId,
        addr_word: Word,
        is_hi_half: bool,
        pred: Option<Word>,
        result_type: IrType,
        coherent: bool,
    ) -> Result<Word, ShaderError> {
        let host = self.call_resolve_global_va(addr_id, addr_word, is_hi_half)?;
        let cond = self.host_nonzero_cond(host, pred)?;
        self.emit_predicated_value(Some(cond), result_type, |inner| {
            let ptr = inner.phys_u32_ptr(host, coherent)?;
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
        coherent: bool,
    ) -> Result<EmittedValue, ShaderError> {
        let addr_v = self.lookup_u64_addr(addr)?;
        let pred_v = self.padded_active_mask;
        let dual = addr_v.is_dual() || pred_v.is_some_and(EmittedValue::is_dual);
        let lo = self.emit_global_load_word(
            addr,
            addr_v.lo(),
            false,
            pred_v.map(EmittedValue::lo),
            result_type,
            coherent,
        )?;
        if dual {
            let hi = self.emit_global_load_word(
                addr,
                addr_v.hi(),
                addr_v.is_dual(),
                pred_v.map(EmittedValue::hi),
                result_type,
                coherent,
            )?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(lo))
        }
    }

    fn emit_global_store_word(
        &mut self,
        addr_id: ValueId,
        addr_word: Word,
        is_hi_half: bool,
        val: Word,
        pred: Option<Word>,
        coherent: bool,
    ) -> Result<(), ShaderError> {
        let host = self.call_resolve_global_va(addr_id, addr_word, is_hi_half)?;
        let cond = self.host_nonzero_cond(host, pred)?;
        self.emit_predicated(Some(cond), |inner| {
            let ptr = inner.phys_u32_ptr(host, coherent)?;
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
        coherent: bool,
    ) -> Result<(), ShaderError> {
        let addr_v = self.lookup_u64_addr(addr)?;
        let (_, val_v) = self.lookup(value)?;
        let pred_v = predicate
            .map(|p| self.lookup(p).map(|(_, v)| v))
            .transpose()?;
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = addr_v.is_dual() || val_v.is_dual() || pred_v.is_some_and(EmittedValue::is_dual);
        self.emit_global_store_word(
            addr,
            addr_v.lo(),
            false,
            val_v.lo(),
            pred_v.map(EmittedValue::lo),
            coherent,
        )?;
        if dual {
            self.emit_global_store_word(
                addr,
                addr_v.hi(),
                addr_v.is_dual(),
                val_v.hi(),
                pred_v.map(EmittedValue::hi),
                coherent,
            )?;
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
        let mut emit_half = |this: &mut Self, is_hi_half: bool, pick: fn(EmittedValue) -> Word| {
            let host = this.call_resolve_global_va(addr, pick(addr_v), is_hi_half)?;
            let cond = this.host_nonzero_cond(host, pred_v.map(pick))?;
            this.emit_predicated_value(Some(cond), IrType::Scalar(ScalarType::U32), |inner| {
                let ptr = inner.phys_u32_ptr(host, true)?;
                body(inner, ptr, pick)
            })
        };
        let lo = emit_half(self, false, EmittedValue::lo)?;
        if dual {
            let hi = emit_half(self, addr_v.is_dual(), EmittedValue::hi)?;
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
