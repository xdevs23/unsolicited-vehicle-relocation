// SPDX-License-Identifier: MIT

use spirv::{Decoration, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, IndexUniformity, IrErrorKind, IrType, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_META_STRIDE_BYTES, ScalarType, ShaderError, ValueId,
};

use crate::emit_ops::Emitter;
use crate::types::EmittedValue;

const RESOURCE_HEAP_META_DWORDS_SHIFT: u32 = (RESOURCE_HEAP_META_STRIDE_BYTES / 4).trailing_zeros();
const RESOURCE_HEAP_META_ELEMENT_FIELD: u32 = 0;
const RESOURCE_HEAP_META_OFFSET_SHIFT_FIELD: u32 = 1;

#[derive(Clone, Copy)]
pub(crate) struct HeapIndexRef {
    pub(crate) idx_ty: IrType,
    pub(crate) idx_v: EmittedValue,
    pub(crate) uniformity: IndexUniformity,
}

impl HeapIndexRef {
    pub(crate) const fn lane(self, is_hi: bool) -> HeapIndexLane {
        HeapIndexLane {
            idx_ty: self.idx_ty,
            raw_idx: if is_hi {
                self.idx_v.hi()
            } else {
                self.idx_v.lo()
            },
            uniformity: self.uniformity,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct HeapIndexLane {
    pub(crate) idx_ty: IrType,
    pub(crate) raw_idx: Word,
    pub(crate) uniformity: IndexUniformity,
}

#[derive(Clone, Copy)]
pub(crate) struct HeapImageTexelTarget {
    pub(crate) heap_var: Word,
    pub(crate) image_ty: Word,
    pub(crate) idx: HeapIndexLane,
    pub(crate) coord: Word,
    pub(crate) sample: Word,
    pub(crate) scalar: ScalarType,
}

impl Emitter<'_> {
    pub(crate) fn prepare_heap_index(
        &mut self,
        idx_ty: IrType,
        raw_idx: Word,
        uniformity: IndexUniformity,
    ) -> Result<(Word, bool), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let mut idx_word =
            self.emit_bitcast_word(idx_ty, IrType::Scalar(ScalarType::U32), raw_idx)?;
        let non_uniform = uniformity == IndexUniformity::NonUniform;
        if non_uniform {
            idx_word = self
                .builder
                .copy_object(u32_ty, None, idx_word)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder.decorate(idx_word, Decoration::NonUniform, []);
        }
        Ok((idx_word, non_uniform))
    }

    pub(crate) fn resource_heap_buffer_u32_ptr(
        &mut self,
        heap_var: Word,
        idx_ty: IrType,
        raw_idx: Word,
        uniformity: IndexUniformity,
        byte_offset: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        let (idx_word, non_uniform) = self.prepare_heap_index(idx_ty, raw_idx, uniformity)?;
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_offset, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::StorageBuffer, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, heap_var, [idx_word, c0, word_idx])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if non_uniform {
            self.builder.decorate(ptr, Decoration::NonUniform, []);
        }
        Ok(ptr)
    }

    pub(crate) fn load_resource_heap_buffer_u32(
        &mut self,
        heap_var: Word,
        idx_ty: IrType,
        raw_idx: Word,
        uniformity: IndexUniformity,
        byte_offset: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let ptr =
            self.resource_heap_buffer_u32_ptr(heap_var, idx_ty, raw_idx, uniformity, byte_offset)?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn store_resource_heap_buffer_u32(
        &mut self,
        heap_var: Word,
        idx_ty: IrType,
        raw_idx: Word,
        uniformity: IndexUniformity,
        byte_offset: Word,
        raw: Word,
    ) -> Result<(), ShaderError> {
        let ptr =
            self.resource_heap_buffer_u32_ptr(heap_var, idx_ty, raw_idx, uniformity, byte_offset)?;
        self.builder
            .store(ptr, raw, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn resource_heap_buffer_atomic_ptr(
        &mut self,
        heap_var: Word,
        lane: HeapIndexLane,
        byte_offset: Word,
    ) -> Result<Word, ShaderError> {
        let shifted =
            self.add_resource_heap_offset_shift(lane.idx_ty, lane.raw_idx, byte_offset)?;
        self.resource_heap_buffer_u32_ptr(
            heap_var,
            lane.idx_ty,
            lane.raw_idx,
            lane.uniformity,
            shifted,
        )
    }

    pub(crate) fn emit_resource_heap_buffer_load(
        &mut self,
        index: ValueId,
        uniformity: IndexUniformity,
        off_val: EmittedValue,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(heap_var) = self.resources.resource_heap_buffers else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            }));
        };
        let (idx_ty, idx_v) = self.lookup(index)?;
        self.emit_lane_2(idx_v, off_val, |this, idx_w, off| {
            let shifted = this.add_resource_heap_offset_shift(idx_ty, idx_w, off)?;
            this.load_typed_from_u32_fn(shifted, result_type, |inner, addr| {
                inner.load_resource_heap_buffer_u32(heap_var, idx_ty, idx_w, uniformity, addr)
            })
        })
    }

    pub(crate) fn emit_resource_heap_buffer_store(
        &mut self,
        index: ValueId,
        uniformity: IndexUniformity,
        off_v: EmittedValue,
        val_ty: IrType,
        val_v: EmittedValue,
        pred_v: Option<EmittedValue>,
    ) -> Result<(), ShaderError> {
        let Some(heap_var) = self.resources.resource_heap_buffers else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            }));
        };
        let (idx_ty, idx_v) = self.lookup(index)?;
        let dual = idx_v.is_dual()
            || off_v.is_dual()
            || val_v.is_dual()
            || pred_v.is_some_and(EmittedValue::is_dual);
        let write_lane = |this: &mut Self,
                          idx_w: Word,
                          off: Word,
                          val: Word,
                          pred: Option<Word>|
         -> Result<(), ShaderError> {
            this.emit_predicated(pred, |inner| {
                let shifted = inner.add_resource_heap_offset_shift(idx_ty, idx_w, off)?;
                inner.store_typed_to_u32_fn(
                    shifted,
                    val_ty,
                    val,
                    |s, addr| {
                        s.load_resource_heap_buffer_u32(heap_var, idx_ty, idx_w, uniformity, addr)
                    },
                    |s, addr, raw| {
                        s.store_resource_heap_buffer_u32(
                            heap_var, idx_ty, idx_w, uniformity, addr, raw,
                        )
                    },
                )
            })
        };
        write_lane(
            self,
            idx_v.lo(),
            off_v.lo(),
            val_v.lo(),
            pred_v.map(EmittedValue::lo),
        )?;
        if dual {
            write_lane(
                self,
                idx_v.hi(),
                off_v.hi(),
                val_v.hi(),
                pred_v.map(EmittedValue::hi),
            )?;
        }
        Ok(())
    }

    pub(crate) fn resolve_resource_heap_atomic_buffer(
        &self,
        index: ValueId,
        uniformity: IndexUniformity,
    ) -> Result<(Word, HeapIndexRef), ShaderError> {
        let var = self.resources.resource_heap_buffers.ok_or_else(|| {
            self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            })
        })?;
        let (idx_ty, idx_v) = self.lookup(index)?;
        Ok((
            var,
            HeapIndexRef {
                idx_ty,
                idx_v,
                uniformity,
            },
        ))
    }

    fn load_resource_heap_meta_word(
        &mut self,
        idx_ty: IrType,
        raw_idx: Word,
        field_offset: u32,
    ) -> Result<Word, ShaderError> {
        let Some(table_var) = self.resources.resource_heap_stride_table_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c_shift = self
            .types
            .const_u32(&mut self.builder, RESOURCE_HEAP_META_DWORDS_SHIFT);
        let table_len = self
            .builder
            .array_length(u32_ty, None, table_var, 0)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let slot_count = self
            .builder
            .shift_right_logical(u32_ty, None, table_len, c_shift)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let idx_u32 = self.emit_bitcast_word(idx_ty, IrType::Scalar(ScalarType::U32), raw_idx)?;
        let in_bounds = self
            .builder
            .u_less_than(bool_ty, None, idx_u32, slot_count)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let slot_base = self
            .builder
            .shift_left_logical(u32_ty, None, idx_u32, c_shift)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let word_idx = if field_offset == 0 {
            slot_base
        } else {
            let c_off = self.types.const_u32(&mut self.builder, field_offset);
            self.builder
                .i_add(u32_ty, None, slot_base, c_off)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        };
        let safe_idx = self
            .builder
            .select(u32_ty, None, in_bounds, word_idx, c0)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let raw_loaded =
            self.load_u32_element(StorageClass::StorageBuffer, table_var, &[safe_idx])?;
        self.builder
            .select(u32_ty, None, in_bounds, raw_loaded, c0)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn add_resource_heap_offset_shift(
        &mut self,
        idx_ty: IrType,
        raw_idx: Word,
        byte_offset: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let shift = self.load_resource_heap_meta_word(
            idx_ty,
            raw_idx,
            RESOURCE_HEAP_META_OFFSET_SHIFT_FIELD,
        )?;
        self.builder
            .i_add(u32_ty, None, byte_offset, shift)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn emit_resource_heap_buffer_stride(
        &mut self,
        index: ValueId,
        fallback_stride: u32,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if result_type != IrType::Scalar(ScalarType::U32) {
            return Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        let (idx_ty, idx_v) = self.lookup(index)?;
        self.emit_lane_1(idx_v, |this, raw_idx| {
            let element = this.load_resource_heap_element(idx_ty, raw_idx)?;
            this.element_stride_or(element, fallback_stride)
        })
    }

    pub(crate) fn load_resource_heap_element(
        &mut self,
        idx_ty: IrType,
        raw_idx: Word,
    ) -> Result<Word, ShaderError> {
        self.load_resource_heap_meta_word(idx_ty, raw_idx, RESOURCE_HEAP_META_ELEMENT_FIELD)
    }

    pub(crate) fn emit_resource_heap_buffer_byte_length(
        &mut self,
        index: ValueId,
        uniformity: IndexUniformity,
    ) -> Result<EmittedValue, ShaderError> {
        let (Some(heap_var), Some(struct_ty)) = (
            self.resources.resource_heap_buffers,
            self.resources.resource_heap_buffer_struct_ty,
        ) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            }));
        };
        let (idx_ty, idx_v) = self.lookup(index)?;
        self.emit_lane_1(idx_v, |this, raw_idx| {
            let u32_ty = this.types.scalar_ty(&mut this.builder, ScalarType::U32);
            let bool_ty = this.types.scalar_ty(&mut this.builder, ScalarType::Bool);
            let c0 = this.types.const_u32(&mut this.builder, 0);
            let c2 = this.types.const_u32(&mut this.builder, 2);
            let (idx_word, non_uniform) = this.prepare_heap_index(idx_ty, raw_idx, uniformity)?;
            let ptr_ty =
                this.types
                    .pointer_ty(&mut this.builder, StorageClass::StorageBuffer, struct_ty);
            let ptr = this
                .builder
                .access_chain(ptr_ty, None, heap_var, [idx_word])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            if non_uniform {
                this.builder.decorate(ptr, Decoration::NonUniform, []);
            }
            let word_len = this
                .builder
                .array_length(u32_ty, None, ptr, 0)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            let raw_bytes = this
                .builder
                .shift_left_logical(u32_ty, None, word_len, c2)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            let shift = this.load_resource_heap_meta_word(
                idx_ty,
                raw_idx,
                RESOURCE_HEAP_META_OFFSET_SHIFT_FIELD,
            )?;
            let in_range = this
                .builder
                .u_greater_than_equal(bool_ty, None, raw_bytes, shift)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            let adjusted = this
                .builder
                .i_sub(u32_ty, None, raw_bytes, shift)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            this.builder
                .select(u32_ty, None, in_range, adjusted, c0)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }
}
