// SPDX-License-Identifier: MIT

use spirv::{LoopControl, MemorySemantics, Scope, SelectionControl, StorageClass, Word};
use uvr_shader_core::{AtomicOp, EmissionErrorKind, IrOp, ScalarType, ShaderError, ValueId};

use crate::emit_ops::Emitter;
use crate::resources::StorageTextureVar;
use crate::types::EmittedValue;

#[derive(Clone, Copy)]
enum AtomicTarget {
    StorageBuffer(Word),
    Workgroup(Word),
    ImageTexel { var: Word, is_msaa: bool },
}

#[derive(Clone, Copy)]
struct AtomicAddr {
    addr: Word,
    sample: Option<Word>,
}

#[derive(Clone, Copy)]
enum AtomicAction {
    Op(AtomicOp),
    CompareExchange(ValueId),
}

impl Emitter<'_> {
    fn begin_atomic_block(&mut self, label: Word) -> Result<(), ShaderError> {
        let entered = self
            .builder
            .begin_block(Some(label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(entered, label);
        self.current_label = label;
        Ok(())
    }
    fn emit_atomic_ptr(
        &mut self,
        target: AtomicTarget,
        loc: AtomicAddr,
    ) -> Result<(Word, Scope), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        match target {
            AtomicTarget::StorageBuffer(var) => {
                let word_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, loc.addr, c2)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let ptr_ty =
                    self.types
                        .pointer_ty(&mut self.builder, StorageClass::StorageBuffer, u32_ty);
                let ptr = self
                    .builder
                    .access_chain(ptr_ty, None, var, [c0, word_idx])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok((ptr, Scope::Device))
            }
            AtomicTarget::Workgroup(var) => {
                let word_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, loc.addr, c2)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let ptr_ty =
                    self.types
                        .pointer_ty(&mut self.builder, StorageClass::Workgroup, u32_ty);
                let ptr = self
                    .builder
                    .access_chain(ptr_ty, None, var, [word_idx])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok((ptr, Scope::Workgroup))
            }
            AtomicTarget::ImageTexel { var, is_msaa } => {
                let sample_w = if is_msaa {
                    loc.sample
                        .ok_or_else(|| self.err(EmissionErrorKind::UnsupportedOperation))?
                } else {
                    c0
                };
                let ptr_ty = self
                    .types
                    .pointer_ty(&mut self.builder, StorageClass::Image, u32_ty);
                let ptr = self
                    .builder
                    .image_texel_pointer(ptr_ty, None, var, loc.addr, sample_w)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok((ptr, Scope::Device))
            }
        }
    }

    fn emit_cas_loop_next(
        &mut self,
        op: AtomicOp,
        cur: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let zero = self.types.const_u32(&mut self.builder, 0);
        let one = self.types.const_u32(&mut self.builder, 1);
        match op {
            AtomicOp::CSub => {
                let ge = self
                    .builder
                    .u_greater_than_equal(bool_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let diff = self
                    .builder
                    .i_sub(u32_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .select(u32_ty, None, ge, diff, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            AtomicOp::IncWrap => {
                let ge = self
                    .builder
                    .u_greater_than_equal(bool_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let inc = self
                    .builder
                    .i_add(u32_ty, None, cur, one)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .select(u32_ty, None, ge, zero, inc)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            AtomicOp::DecWrap => {
                let is_zero = self
                    .builder
                    .i_equal(bool_ty, None, cur, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let gt_val = self
                    .builder
                    .u_greater_than(bool_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let wrap = self
                    .builder
                    .logical_or(bool_ty, None, is_zero, gt_val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let dec = self
                    .builder
                    .i_sub(u32_ty, None, cur, one)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .select(u32_ty, None, wrap, val, dec)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn emit_cas_loop_atomic(
        &mut self,
        op: AtomicOp,
        ptr: Word,
        scope_id: Word,
        sem: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let pre_label = self.current_label;
        let init = self
            .builder
            .atomic_load(u32_ty, None, ptr, scope_id, sem)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let head_label = self.builder.id();
        let body_label = self.builder.id();
        let cont_label = self.builder.id();
        let merge_label = self.builder.id();
        let observed_id = self.builder.id();
        self.builder
            .branch(head_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(head_label)?;
        let cur = self
            .builder
            .phi(u32_ty, None, [(init, pre_label), (observed_id, cont_label)])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .loop_merge(merge_label, cont_label, LoopControl::NONE, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch(body_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(body_label)?;
        let next = self.emit_cas_loop_next(op, cur, val)?;
        let observed = self
            .builder
            .atomic_compare_exchange(
                u32_ty,
                Some(observed_id),
                ptr,
                scope_id,
                sem,
                sem,
                next,
                cur,
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(observed, observed_id);
        let done = self
            .builder
            .i_equal(bool_ty, None, observed, cur)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(done, merge_label, cont_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(cont_label)?;
        self.builder
            .branch(head_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(merge_label)?;
        Ok(observed)
    }

    fn emit_atomic_word(
        &mut self,
        op: AtomicOp,
        target: AtomicTarget,
        loc: AtomicAddr,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let (ptr, scope_kind) = self.emit_atomic_ptr(target, loc)?;
        let scope = self.types.scope_const(&mut self.builder, scope_kind);
        let sem = self
            .types
            .memory_semantics_const(&mut self.builder, MemorySemantics::empty());
        if matches!(op, AtomicOp::CSub | AtomicOp::IncWrap | AtomicOp::DecWrap) {
            return self.emit_cas_loop_atomic(op, ptr, scope, sem, val);
        }
        match op {
            AtomicOp::Exchange => self
                .builder
                .atomic_exchange(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::Add => self
                .builder
                .atomic_i_add(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::Sub => self
                .builder
                .atomic_i_sub(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::SMin => self
                .builder
                .atomic_s_min(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::UMin => self
                .builder
                .atomic_u_min(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::SMax => self
                .builder
                .atomic_s_max(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::UMax => self
                .builder
                .atomic_u_max(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::And => self.builder.atomic_and(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::Or => self.builder.atomic_or(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::Xor => self.builder.atomic_xor(u32_ty, None, ptr, scope, sem, val),
            AtomicOp::CSub | AtomicOp::IncWrap | AtomicOp::DecWrap => {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            }
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_cas_word(
        &mut self,
        target: AtomicTarget,
        loc: AtomicAddr,
        cmp: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let (ptr, scope_kind) = self.emit_atomic_ptr(target, loc)?;
        let scope = self.types.scope_const(&mut self.builder, scope_kind);
        let sem = self
            .types
            .memory_semantics_const(&mut self.builder, MemorySemantics::empty());
        self.builder
            .atomic_compare_exchange(u32_ty, None, ptr, scope, sem, sem, val, cmp)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_predicated_u32<F>(
        &mut self,
        pred: Option<Word>,
        mut body: F,
    ) -> Result<Word, ShaderError>
    where
        F: FnMut(&mut Self) -> Result<Word, ShaderError>,
    {
        let Some(cond) = pred else {
            return body(self);
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let zero = self.types.const_u32(&mut self.builder, 0);
        let pre_label = self.current_label;
        let then_label = self.builder.id();
        let merge_label = self.builder.id();
        self.builder
            .selection_merge(merge_label, SelectionControl::NONE)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(cond, then_label, merge_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.begin_atomic_block(then_label)?;
        let atomic_res = body(self)?;
        let then_exit = self.current_label;
        self.builder
            .branch(merge_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.begin_atomic_block(merge_label)?;
        self.builder
            .phi(u32_ty, None, [(atomic_res, then_exit), (zero, pre_label)])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_atomic_action(
        &mut self,
        target: AtomicTarget,
        action: AtomicAction,
        addr: ValueId,
        sample: Option<ValueId>,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, addr_v) = self.lookup(addr)?;
        let sample_v = sample.map(|s| self.lookup(s).map(|(_, v)| v)).transpose()?;
        let (_, val_v) = self.lookup(value)?;
        let cmp_v = match action {
            AtomicAction::Op(_) => None,
            AtomicAction::CompareExchange(cmp) => Some(self.lookup(cmp)?.1),
        };
        let pred_v = predicate
            .map(|p| self.lookup(p).map(|(_, v)| v))
            .transpose()?;
        let dual = addr_v.is_dual()
            || sample_v.is_some_and(EmittedValue::is_dual)
            || val_v.is_dual()
            || cmp_v.is_some_and(EmittedValue::is_dual)
            || pred_v.is_some_and(EmittedValue::is_dual);
        let emit_half = |this: &mut Self, pick: fn(EmittedValue) -> Word| {
            let loc = AtomicAddr {
                addr: pick(addr_v),
                sample: sample_v.map(pick),
            };
            this.emit_predicated_u32(pred_v.map(pick), |inner| match action {
                AtomicAction::Op(op) => inner.emit_atomic_word(op, target, loc, pick(val_v)),
                AtomicAction::CompareExchange(_) => {
                    let cmp_word = cmp_v
                        .map(pick)
                        .ok_or_else(|| inner.err(EmissionErrorKind::UnsupportedOperation))?;
                    inner.emit_cas_word(target, loc, cmp_word, pick(val_v))
                }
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

    fn resolve_buffer_target(&self, binding_index: u32) -> Result<AtomicTarget, ShaderError> {
        let Some(&var) = self.resources.write_buffers.get(&binding_index) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex { binding_index }));
        };
        Ok(AtomicTarget::StorageBuffer(var))
    }

    fn resolve_shared_target(&self) -> Result<AtomicTarget, ShaderError> {
        let Some(var) = self.resources.shared_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        Ok(AtomicTarget::Workgroup(var))
    }

    fn resolve_image_target(&self, texture_binding: u32) -> Result<AtomicTarget, ShaderError> {
        let Some(&StorageTextureVar { var, dim, .. }) =
            self.resources.storage_textures.get(&texture_binding)
        else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        };
        Ok(AtomicTarget::ImageTexel {
            var,
            is_msaa: dim.is_msaa(),
        })
    }

    pub fn emit_atomic_value_op(&mut self, op: &IrOp) -> Result<EmittedValue, ShaderError> {
        let (target, action, addr, sample, value, predicate) = match op {
            IrOp::BufferAtomic {
                op: atomic_op,
                binding_index,
                byte_offset,
                value,
                predicate,
            } => (
                self.resolve_buffer_target(*binding_index)?,
                AtomicAction::Op(*atomic_op),
                *byte_offset,
                None,
                *value,
                *predicate,
            ),
            IrOp::BufferAtomicCompareExchange {
                binding_index,
                byte_offset,
                comparator,
                value,
                predicate,
            } => (
                self.resolve_buffer_target(*binding_index)?,
                AtomicAction::CompareExchange(*comparator),
                *byte_offset,
                None,
                *value,
                *predicate,
            ),
            IrOp::SharedAtomic {
                op: atomic_op,
                byte_offset,
                value,
                predicate,
            } => (
                self.resolve_shared_target()?,
                AtomicAction::Op(*atomic_op),
                *byte_offset,
                None,
                *value,
                *predicate,
            ),
            IrOp::SharedAtomicCompareExchange {
                byte_offset,
                comparator,
                value,
                predicate,
            } => (
                self.resolve_shared_target()?,
                AtomicAction::CompareExchange(*comparator),
                *byte_offset,
                None,
                *value,
                *predicate,
            ),
            IrOp::ImageAtomic {
                op: atomic_op,
                texture_binding,
                coords,
                sample,
                value,
                predicate,
                ..
            } => (
                self.resolve_image_target(*texture_binding)?,
                AtomicAction::Op(*atomic_op),
                *coords,
                *sample,
                *value,
                *predicate,
            ),
            IrOp::ImageAtomicCompareExchange {
                texture_binding,
                coords,
                sample,
                comparator,
                value,
                predicate,
                ..
            } => (
                self.resolve_image_target(*texture_binding)?,
                AtomicAction::CompareExchange(*comparator),
                *coords,
                *sample,
                *value,
                *predicate,
            ),
            _ => return Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        };
        self.emit_atomic_action(target, action, addr, sample, value, predicate)
    }
}
