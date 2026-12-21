// SPDX-License-Identifier: MIT

use rspirv::dr::{InsertPoint, Instruction};
use spirv::{MemorySemantics, Op, Scope, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, IrOp, IrType, MemoryScope, ScalarType, ShaderError, ValueId,
};

use crate::emit_ops::Emitter;
use crate::resources::BufferVar;
use crate::types::EmittedValue;

impl Emitter<'_> {
    pub fn emit_predicated<F>(&mut self, pred: Option<Word>, mut body: F) -> Result<(), ShaderError>
    where
        F: FnMut(&mut Self) -> Result<(), ShaderError>,
    {
        let Some(cond) = pred else {
            return body(self);
        };
        if self.types.is_const_bool(cond, true) {
            return body(self);
        }
        if self.types.is_const_bool(cond, false) {
            return Ok(());
        }
        let then_label = self.builder.id();
        let merge_label = self.builder.id();
        self.builder
            .selection_merge(merge_label, self.plan.guarded_selection_control)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(cond, then_label, merge_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let entered = self
            .builder
            .begin_block(Some(then_label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(entered, then_label);
        self.current_label = then_label;
        body(self)?;
        self.builder
            .branch(merge_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let merged = self
            .builder
            .begin_block(Some(merge_label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(merged, merge_label);
        self.current_label = merge_label;
        Ok(())
    }

    pub(crate) fn emit_predicated_value<F>(
        &mut self,
        pred: Option<Word>,
        result_type: IrType,
        mut body: F,
    ) -> Result<Word, ShaderError>
    where
        F: FnMut(&mut Self) -> Result<Word, ShaderError>,
    {
        let Some(cond) = pred else {
            return body(self);
        };
        if self.types.is_const_bool(cond, true) {
            return body(self);
        }
        if self.types.is_const_bool(cond, false) {
            return self.emit_const_word(0, result_type);
        }
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        let zero = self.emit_const_word(0, result_type)?;
        let pre_label = self.current_label;
        let then_label = self.builder.id();
        let merge_label = self.builder.id();
        self.builder
            .selection_merge(merge_label, self.plan.guarded_selection_control)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(cond, then_label, merge_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let entered = self
            .builder
            .begin_block(Some(then_label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(entered, then_label);
        self.current_label = then_label;
        let val = body(self)?;
        let then_exit = self.current_label;
        self.builder
            .branch(merge_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let merged = self
            .builder
            .begin_block(Some(merge_label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(merged, merge_label);
        self.current_label = merge_label;
        self.builder
            .phi(res_ty, None, [(val, then_exit), (zero, pre_label)])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn load_buffer_u32_word(
        &mut self,
        bvar: BufferVar,
        byte_offset: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        match bvar {
            BufferVar::StorageBuffer(var) => {
                let word_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, byte_offset, c2)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let ptr_ty =
                    self.types
                        .pointer_ty(&mut self.builder, StorageClass::StorageBuffer, u32_ty);
                let ptr = self
                    .builder
                    .access_chain(ptr_ty, None, var, [c0, word_idx])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .load(u32_ty, None, ptr, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            BufferVar::UniformBuffer(var) => {
                let c4 = self.types.const_u32(&mut self.builder, 4);
                let c3 = self.types.const_u32(&mut self.builder, 3);
                let vec_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, byte_offset, c4)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let word_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, byte_offset, c2)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let comp_idx = self
                    .builder
                    .bitwise_and(u32_ty, None, word_idx, c3)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let ptr_ty =
                    self.types
                        .pointer_ty(&mut self.builder, StorageClass::Uniform, u32_ty);
                let ptr = self
                    .builder
                    .access_chain(ptr_ty, None, var, [c0, vec_idx, comp_idx])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .load(u32_ty, None, ptr, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            BufferVar::PushConstant(var) => {
                let word_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, byte_offset, c2)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let ptr_ty =
                    self.types
                        .pointer_ty(&mut self.builder, StorageClass::PushConstant, u32_ty);
                let ptr = self
                    .builder
                    .access_chain(ptr_ty, None, var, [c0, word_idx])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .load(u32_ty, None, ptr, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
        }
    }

    pub fn emit_buffer_load(
        &mut self,
        binding_index: u32,
        byte_offset: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(&bvar) = self.resources.read_buffers.get(&binding_index) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex { binding_index }));
        };
        let (_, off_val) = self.lookup(byte_offset)?;
        self.emit_lane_1(off_val, |this, off| {
            this.load_typed_from_u32_fn(off, result_type, |inner, addr| {
                inner.load_buffer_u32_word(bvar, addr)
            })
        })
    }

    fn store_ssbo_u32(
        &mut self,
        var: Word,
        byte_offset: Word,
        raw: Word,
    ) -> Result<(), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_offset, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::StorageBuffer, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, var, [c0, word_idx])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .store(ptr, raw, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn emit_buffer_store(
        &mut self,
        binding_index: u32,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(&var) = self.resources.write_buffers.get(&binding_index) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex { binding_index }));
        };
        let (_, off_v) = self.lookup(byte_offset)?;
        let (val_ty, val_v) = self.lookup(value)?;
        let pred_v = match predicate {
            Some(p) => Some(self.lookup(p)?.1),
            None => None,
        };
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = off_v.is_dual() || val_v.is_dual() || pred_v.is_some_and(EmittedValue::is_dual);
        self.emit_predicated(pred_v.map(EmittedValue::lo), |this| {
            this.store_typed_to_u32_fn(
                off_v.lo(),
                val_ty,
                val_v.lo(),
                |inner, addr| inner.load_buffer_u32_word(BufferVar::StorageBuffer(var), addr),
                |inner, addr, raw| inner.store_ssbo_u32(var, addr, raw),
            )
        })?;
        if dual {
            self.emit_predicated(pred_v.map(EmittedValue::hi), |this| {
                this.store_typed_to_u32_fn(
                    off_v.hi(),
                    val_ty,
                    val_v.hi(),
                    |inner, addr| inner.load_buffer_u32_word(BufferVar::StorageBuffer(var), addr),
                    |inner, addr, raw| inner.store_ssbo_u32(var, addr, raw),
                )
            })?;
        }
        Ok(())
    }

    fn load_shared_u32(&mut self, byte_offset: Word) -> Result<Word, ShaderError> {
        let Some(var) = self.resources.shared_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_offset, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::Workgroup, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, var, [word_idx])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn store_shared_u32(&mut self, byte_offset: Word, raw: Word) -> Result<(), ShaderError> {
        let Some(var) = self.resources.shared_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_offset, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::Workgroup, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, var, [word_idx])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .store(ptr, raw, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn emit_shared_load(
        &mut self,
        byte_offset: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, off_val) = self.lookup(byte_offset)?;
        if let Some(active) = self.padded_active_mask {
            return self.emit_lane_2(off_val, active, |this, off, pred| {
                this.emit_predicated_value(Some(pred), result_type, |inner| {
                    inner.load_typed_from_u32_fn(off, result_type, Self::load_shared_u32)
                })
            });
        }
        self.emit_lane_1(off_val, |this, off| {
            this.load_typed_from_u32_fn(off, result_type, Self::load_shared_u32)
        })
    }

    pub fn emit_shared_store(
        &mut self,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let (_, off_v) = self.lookup(byte_offset)?;
        let (val_ty, val_v) = self.lookup(value)?;
        let pred_v = match predicate {
            Some(p) => Some(self.lookup(p)?.1),
            None => None,
        };
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = off_v.is_dual() || val_v.is_dual() || pred_v.is_some_and(EmittedValue::is_dual);
        self.emit_predicated(pred_v.map(EmittedValue::lo), |this| {
            this.store_typed_to_u32_fn(
                off_v.lo(),
                val_ty,
                val_v.lo(),
                Self::load_shared_u32,
                Self::store_shared_u32,
            )
        })?;
        if dual {
            self.emit_predicated(pred_v.map(EmittedValue::hi), |this| {
                this.store_typed_to_u32_fn(
                    off_v.hi(),
                    val_ty,
                    val_v.hi(),
                    Self::load_shared_u32,
                    Self::store_shared_u32,
                )
            })?;
        }
        Ok(())
    }

    pub fn emit_barrier(
        &mut self,
        execution: Option<MemoryScope>,
        memory: MemoryScope,
    ) -> Result<(), ShaderError> {
        let (mem_scope, semantics) = match memory {
            MemoryScope::Workgroup => (
                Scope::Workgroup,
                MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY,
            ),
            MemoryScope::Device => (
                Scope::Device,
                MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::UNIFORM_MEMORY,
            ),
        };
        let mem_scope_id = self.types.scope_const(&mut self.builder, mem_scope);
        let sem_id = self
            .types
            .memory_semantics_const(&mut self.builder, semantics);
        if let Some(exec) = execution {
            let exec_scope = match exec {
                MemoryScope::Workgroup => Scope::Workgroup,
                MemoryScope::Device => {
                    return Err(self.err(EmissionErrorKind::UnsupportedOperation));
                }
            };
            let exec_scope_id = self.types.scope_const(&mut self.builder, exec_scope);
            self.builder
                .control_barrier(exec_scope_id, mem_scope_id, sem_id)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
        } else {
            self.builder
                .memory_barrier(mem_scope_id, sem_id)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
        }
    }

    pub fn emit_demote(&mut self, predicate: Option<ValueId>) -> Result<(), ShaderError> {
        let pred_w = match predicate {
            Some(p) => Some(self.lookup(p)?.1.lo()),
            None => None,
        };
        if self.plan.use_demote_ext() {
            return self.emit_predicated(pred_w, |this| {
                this.builder
                    .insert_into_block(
                        InsertPoint::End,
                        Instruction::new(Op::DemoteToHelperInvocation, None, None, Vec::new()),
                    )
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
            });
        }
        let cond = pred_w.unwrap_or_else(|| self.types.const_bool(&mut self.builder, true));
        let kill_label = self.builder.id();
        let merge_label = self.builder.id();
        self.builder
            .selection_merge(merge_label, self.plan.guarded_selection_control)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(cond, kill_label, merge_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let entered = self
            .builder
            .begin_block(Some(kill_label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(entered, kill_label);
        self.builder
            .kill()
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let merged = self
            .builder
            .begin_block(Some(merge_label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(merged, merge_label);
        self.current_label = merge_label;
        Ok(())
    }

    pub fn emit_side_effect_op(&mut self, op: &IrOp) -> Result<bool, ShaderError> {
        match op {
            IrOp::BufferStore {
                binding_index,
                byte_offset,
                value,
                predicate,
            } => self.emit_buffer_store(*binding_index, *byte_offset, *value, *predicate)?,
            IrOp::GlobalStore {
                addr,
                value,
                predicate,
            } => self.emit_global_store(*addr, *value, *predicate)?,
            IrOp::ImageStore {
                texture_binding,
                coords,
                sample,
                value,
                predicate,
                ..
            } => self.emit_image_store(*texture_binding, *coords, *sample, *value, *predicate)?,
            IrOp::SharedStore {
                byte_offset,
                value,
                predicate,
            } => self.emit_shared_store(*byte_offset, *value, *predicate)?,
            IrOp::StoreOutput {
                location,
                value,
                predicate,
            } => self.emit_store_output(*location, *value, *predicate)?,
            IrOp::StoreBuiltIn {
                kind,
                value,
                predicate,
            } => self.emit_store_builtin(*kind, *value, *predicate)?,
            IrOp::SetMeshOutputs {
                vertex_count,
                primitive_count,
            } => self.emit_set_mesh_outputs(*vertex_count, *primitive_count)?,
            IrOp::StoreMeshPosition { value, predicate } => {
                self.emit_store_mesh_position(*value, *predicate)?;
            }
            IrOp::StoreMeshOutput {
                location,
                value,
                predicate,
                ..
            } => self.emit_store_mesh_output(*location, *value, *predicate)?,
            IrOp::StoreMeshPrimitive {
                packed_indices,
                predicate,
            } => self.emit_store_mesh_primitive(*packed_indices, *predicate)?,
            IrOp::Barrier { execution, memory } => self.emit_barrier(*execution, *memory)?,
            IrOp::Demote { predicate } => self.emit_demote(*predicate)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}
