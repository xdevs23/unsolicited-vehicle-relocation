// SPDX-License-Identifier: MIT

use spirv::{Scope, StorageClass, Word};
use uvr_shader_core::{
    AtomicOp, EmissionErrorKind, ImageDim, IrOp, IrType, ResourceRef, ScalarType, ShaderError,
    ValueId,
};

use crate::cfg_order::atomic_uses_cas_loop;
use crate::emit_ops::Emitter;
use crate::emit_resource_heap::{HeapImageTexelTarget, HeapIndexRef};
use crate::resources::StorageTextureVar;
use crate::types::EmittedValue;

#[derive(Clone, Copy)]
enum AtomicTarget {
    StorageBuffer(Word),
    ResourceHeapBuffer {
        var: Word,
        idx: HeapIndexRef,
    },
    Workgroup(Word),
    ImageTexel {
        var: Word,
        is_msaa: bool,
        scalar: ScalarType,
    },
    ResourceHeapImageTexel {
        var: Word,
        image_ty: Word,
        idx: HeapIndexRef,
        is_msaa: bool,
        scalar: ScalarType,
    },
}

impl AtomicTarget {
    const fn scalar(self) -> ScalarType {
        match self {
            Self::StorageBuffer(_) | Self::ResourceHeapBuffer { .. } | Self::Workgroup(_) => {
                ScalarType::U32
            }
            Self::ImageTexel { scalar, .. } | Self::ResourceHeapImageTexel { scalar, .. } => scalar,
        }
    }
}

#[derive(Clone, Copy)]
struct AtomicAddr {
    addr: Word,
    sample: Option<Word>,
    is_hi: bool,
}

#[derive(Clone, Copy)]
enum AtomicAction {
    Op(AtomicOp),
    CompareExchange(ValueId),
}

impl Emitter<'_> {
    pub(crate) fn begin_atomic_block(&mut self, label: Word) -> Result<(), ShaderError> {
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
            AtomicTarget::StorageBuffer(var) | AtomicTarget::Workgroup(var) => {
                let word_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, loc.addr, c2)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let (storage_class, scope) = match target {
                    AtomicTarget::StorageBuffer(_) => (StorageClass::StorageBuffer, Scope::Device),
                    _ => (StorageClass::Workgroup, Scope::Workgroup),
                };
                let ptr_ty = self
                    .types
                    .pointer_ty(&mut self.builder, storage_class, u32_ty);
                let ptr = if matches!(target, AtomicTarget::StorageBuffer(_)) {
                    self.builder.access_chain(ptr_ty, None, var, [c0, word_idx])
                } else {
                    self.builder.access_chain(ptr_ty, None, var, [word_idx])
                }
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok((ptr, scope))
            }
            AtomicTarget::ResourceHeapBuffer { var, idx } => {
                let ptr =
                    self.resource_heap_buffer_atomic_ptr(var, idx.lane(loc.is_hi), loc.addr)?;
                Ok((ptr, Scope::Device))
            }
            AtomicTarget::ImageTexel {
                var,
                is_msaa,
                scalar,
            } => {
                let sample_w = if is_msaa {
                    loc.sample
                        .ok_or_else(|| self.err(EmissionErrorKind::UnsupportedOperation))?
                } else {
                    c0
                };
                let texel_ty = self.types.scalar_ty(&mut self.builder, scalar);
                let ptr_ty =
                    self.types
                        .pointer_ty(&mut self.builder, StorageClass::Image, texel_ty);
                let ptr = self
                    .builder
                    .image_texel_pointer(ptr_ty, None, var, loc.addr, sample_w)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok((ptr, Scope::Device))
            }
            AtomicTarget::ResourceHeapImageTexel {
                var,
                image_ty,
                idx,
                is_msaa,
                scalar,
            } => {
                let sample_w = if is_msaa {
                    loc.sample
                        .ok_or_else(|| self.err(EmissionErrorKind::UnsupportedOperation))?
                } else {
                    c0
                };
                let ptr = self.resource_heap_image_texel_ptr(HeapImageTexelTarget {
                    heap_var: var,
                    image_ty,
                    idx: idx.lane(loc.is_hi),
                    coord: loc.addr,
                    sample: sample_w,
                    scalar,
                })?;
                Ok((ptr, Scope::Device))
            }
        }
    }

    fn emit_atomic_scalar_at_ptr(
        &mut self,
        op: AtomicOp,
        ptr: Word,
        scope_kind: Scope,
        val: Word,
        scalar: ScalarType,
    ) -> Result<Word, ShaderError> {
        let elem_ty = self.types.scalar_ty(&mut self.builder, scalar);
        let scope = self.types.scope_const(&mut self.builder, scope_kind);
        let semantics = self.plan.usage.coherent.atomic_semantics(scope_kind);
        if atomic_uses_cas_loop(op) {
            return self.emit_cas_loop_atomic(op, ptr, scope, semantics, val, scalar);
        }
        let sem = self
            .types
            .memory_semantics_const(&mut self.builder, semantics.on_write);
        match op {
            AtomicOp::Exchange => self
                .builder
                .atomic_exchange(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::Add => self
                .builder
                .atomic_i_add(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::Sub => self
                .builder
                .atomic_i_sub(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::SMin => self
                .builder
                .atomic_s_min(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::UMin => self
                .builder
                .atomic_u_min(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::SMax => self
                .builder
                .atomic_s_max(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::UMax => self
                .builder
                .atomic_u_max(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::And => self.builder.atomic_and(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::Or => self.builder.atomic_or(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::Xor => self.builder.atomic_xor(elem_ty, None, ptr, scope, sem, val),
            AtomicOp::CSub
            | AtomicOp::IncWrap
            | AtomicOp::DecWrap
            | AtomicOp::FMin
            | AtomicOp::FMax => {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            }
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn emit_atomic_word_at_ptr(
        &mut self,
        op: AtomicOp,
        ptr: Word,
        scope_kind: Scope,
        val: Word,
    ) -> Result<Word, ShaderError> {
        self.emit_atomic_scalar_at_ptr(op, ptr, scope_kind, val, ScalarType::U32)
    }

    fn emit_cas_scalar_at_ptr(
        &mut self,
        ptr: Word,
        scope_kind: Scope,
        cmp: Word,
        val: Word,
        scalar: ScalarType,
    ) -> Result<Word, ShaderError> {
        let elem_ty = self.types.scalar_ty(&mut self.builder, scalar);
        let scope = self.types.scope_const(&mut self.builder, scope_kind);
        let semantics = self.plan.usage.coherent.atomic_semantics(scope_kind);
        let equal = self
            .types
            .memory_semantics_const(&mut self.builder, semantics.on_write);
        let unequal = self
            .types
            .memory_semantics_const(&mut self.builder, semantics.on_failed_exchange);
        self.builder
            .atomic_compare_exchange(elem_ty, None, ptr, scope, equal, unequal, val, cmp)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn emit_cas_word_at_ptr(
        &mut self,
        ptr: Word,
        scope_kind: Scope,
        cmp: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        self.emit_cas_scalar_at_ptr(ptr, scope_kind, cmp, val, ScalarType::U32)
    }

    fn emit_atomic_word(
        &mut self,
        op: AtomicOp,
        target: AtomicTarget,
        loc: AtomicAddr,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let (ptr, scope_kind) = self.emit_atomic_ptr(target, loc)?;
        self.emit_atomic_scalar_at_ptr(op, ptr, scope_kind, val, target.scalar())
    }

    fn emit_cas_word(
        &mut self,
        target: AtomicTarget,
        loc: AtomicAddr,
        cmp: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let (ptr, scope_kind) = self.emit_atomic_ptr(target, loc)?;
        self.emit_cas_scalar_at_ptr(ptr, scope_kind, cmp, val, target.scalar())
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
        let scalar = target.scalar();
        let atomic_ty = IrType::Scalar(scalar);
        let (_, addr_v) = self.lookup(addr)?;
        let sample_v = sample.map(|s| self.lookup(s).map(|(_, v)| v)).transpose()?;
        let (val_ty, raw_val_v) = self.lookup(value)?;
        let val_v = self.emit_lane_1(raw_val_v, |this, w| {
            this.bitcast_atomic_lane(val_ty, atomic_ty, w)
        })?;
        let cmp_v = match action {
            AtomicAction::Op(_) => None,
            AtomicAction::CompareExchange(cmp) => {
                let (cmp_ty, raw_cmp_v) = self.lookup(cmp)?;
                Some(self.emit_lane_1(raw_cmp_v, |this, w| {
                    this.bitcast_atomic_lane(cmp_ty, atomic_ty, w)
                })?)
            }
        };
        let pred_v = predicate
            .map(|p| self.lookup(p).map(|(_, v)| v))
            .transpose()?;
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = self.plan.wave_lowering.is_emulate_wave64();
        let emit_half = |this: &mut Self, is_hi: bool, pick: fn(EmittedValue) -> Word| {
            let loc = AtomicAddr {
                addr: pick(addr_v),
                sample: sample_v.map(pick),
                is_hi,
            };
            let res =
                this.emit_predicated_value(pred_v.map(pick), atomic_ty, |inner| match action {
                    AtomicAction::Op(op) => inner.emit_atomic_word(op, target, loc, pick(val_v)),
                    AtomicAction::CompareExchange(_) => {
                        let cmp_word = cmp_v
                            .map(pick)
                            .ok_or_else(|| inner.err(EmissionErrorKind::UnsupportedOperation))?;
                        inner.emit_cas_word(target, loc, cmp_word, pick(val_v))
                    }
                })?;
            this.bitcast_atomic_lane(atomic_ty, val_ty, res)
        };
        let lo = emit_half(self, false, EmittedValue::lo)?;
        if dual {
            let hi = emit_half(self, true, EmittedValue::hi)?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(lo))
        }
    }

    fn resolve_buffer_target(&self, buffer: ResourceRef) -> Result<AtomicTarget, ShaderError> {
        match buffer {
            ResourceRef::Binding(binding_index) => self
                .resources
                .write_buffers
                .get(&binding_index)
                .copied()
                .map(AtomicTarget::StorageBuffer)
                .ok_or_else(|| self.err(EmissionErrorKind::InvalidBindingIndex { binding_index })),
            ResourceRef::Heap { index, uniformity } => {
                let (var, idx) = self.resolve_resource_heap_atomic_buffer(index, uniformity)?;
                Ok(AtomicTarget::ResourceHeapBuffer { var, idx })
            }
        }
    }

    fn resolve_image_target(
        &self,
        texture: ResourceRef,
        dim: ImageDim,
        value: ValueId,
    ) -> Result<AtomicTarget, ShaderError> {
        match texture {
            ResourceRef::Binding(binding_index) => self
                .resources
                .storage_textures
                .get(&binding_index)
                .map(
                    |&StorageTextureVar {
                         var,
                         dim,
                         sampled_scalar,
                         ..
                     }| {
                        AtomicTarget::ImageTexel {
                            var,
                            is_msaa: dim.is_msaa(),
                            scalar: sampled_scalar,
                        }
                    },
                )
                .ok_or_else(|| self.err(EmissionErrorKind::InvalidBindingIndex { binding_index })),
            ResourceRef::Heap { index, uniformity } => {
                let (tex, idx) =
                    self.resolve_resource_heap_atomic_image(index, uniformity, dim, value)?;
                Ok(AtomicTarget::ResourceHeapImageTexel {
                    var: tex.var,
                    image_ty: tex.image_ty,
                    idx,
                    is_msaa: dim.is_msaa(),
                    scalar: tex.sampled_scalar,
                })
            }
        }
    }

    pub fn emit_atomic_value_op(&mut self, op: &IrOp) -> Result<EmittedValue, ShaderError> {
        let shared = || {
            self.resources
                .shared_var
                .map(AtomicTarget::Workgroup)
                .ok_or_else(|| self.err(EmissionErrorKind::UnsupportedOperation))
        };
        let (target, action, addr, sample, value, predicate) = match *op {
            IrOp::BufferAtomic {
                op,
                buffer,
                byte_offset,
                value,
                predicate,
            } => (
                self.resolve_buffer_target(buffer)?,
                AtomicAction::Op(op),
                byte_offset,
                None,
                value,
                predicate,
            ),
            IrOp::BufferAtomicCompareExchange {
                buffer,
                byte_offset,
                comparator,
                value,
                predicate,
            } => (
                self.resolve_buffer_target(buffer)?,
                AtomicAction::CompareExchange(comparator),
                byte_offset,
                None,
                value,
                predicate,
            ),
            IrOp::SharedAtomic {
                op,
                byte_offset,
                value,
                predicate,
            } => (
                shared()?,
                AtomicAction::Op(op),
                byte_offset,
                None,
                value,
                predicate,
            ),
            IrOp::SharedAtomicCompareExchange {
                byte_offset,
                comparator,
                value,
                predicate,
            } => (
                shared()?,
                AtomicAction::CompareExchange(comparator),
                byte_offset,
                None,
                value,
                predicate,
            ),
            IrOp::ImageAtomic {
                op,
                texture,
                dim,
                coords,
                sample,
                value,
                predicate,
            } => (
                self.resolve_image_target(texture, dim, value)?,
                AtomicAction::Op(op),
                coords,
                sample,
                value,
                predicate,
            ),
            IrOp::ImageAtomicCompareExchange {
                texture,
                dim,
                coords,
                sample,
                comparator,
                value,
                predicate,
            } => (
                self.resolve_image_target(texture, dim, value)?,
                AtomicAction::CompareExchange(comparator),
                coords,
                sample,
                value,
                predicate,
            ),
            _ => return Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        };
        self.emit_atomic_action(target, action, addr, sample, value, predicate)
    }
}
