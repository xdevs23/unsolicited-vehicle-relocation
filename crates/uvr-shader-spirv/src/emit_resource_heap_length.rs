// SPDX-License-Identifier: MIT

use spirv::{Decoration, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, IndexUniformity, IrType, RESOURCE_HEAP_BINDING, ScalarType, ShaderError,
    ValueId,
};

use crate::emit_ops::Emitter;
use crate::emit_resource_heap::{HeapIndexLane, RESOURCE_HEAP_META_OFFSET_SHIFT_FIELD};
use crate::types::EmittedValue;

impl Emitter<'_> {
    fn resource_heap_buffer_word_len(
        &mut self,
        heap_var: Word,
        idx_word: Word,
        non_uniform: bool,
    ) -> Result<Word, ShaderError> {
        let Some(struct_ty) = self.resources.resource_heap_buffer_struct_ty else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            }));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let ptr_ty =
            self.types
                .pointer_ty(&mut self.builder, StorageClass::StorageBuffer, struct_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, heap_var, [idx_word])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if non_uniform {
            self.builder.decorate(ptr, Decoration::NonUniform, []);
        }
        self.builder
            .array_length(u32_ty, None, ptr, 0)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn load_resource_heap_buffer_u32_u64_offset(
        &mut self,
        heap_var: Word,
        lane: HeapIndexLane,
        off_ty: IrType,
        byte_offset_u64: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c2 = self.types.const_u64(&mut self.builder, 2);
        let byte_offset_u64 =
            self.emit_bitcast_word(off_ty, IrType::Scalar(ScalarType::U64), byte_offset_u64)?;
        let shift_u32 = self.load_resource_heap_meta_word(
            lane.idx_ty,
            lane.raw_idx,
            RESOURCE_HEAP_META_OFFSET_SHIFT_FIELD,
        )?;
        let shift_u64 = self
            .builder
            .u_convert(u64_ty, None, shift_u32)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let shifted = self
            .builder
            .i_add(u64_ty, None, byte_offset_u64, shift_u64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let no_overflow = self
            .builder
            .u_greater_than_equal(bool_ty, None, shifted, byte_offset_u64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let word_idx_u64 = self
            .builder
            .shift_right_logical(u64_ty, None, shifted, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let (idx_word, non_uniform) =
            self.prepare_heap_index(lane.idx_ty, lane.raw_idx, lane.uniformity)?;
        let array_len_u32 = self.resource_heap_buffer_word_len(heap_var, idx_word, non_uniform)?;
        let array_len_u64 = self
            .builder
            .u_convert(u64_ty, None, array_len_u32)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let len_ok = self
            .builder
            .u_less_than(bool_ty, None, word_idx_u64, array_len_u64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let in_bounds = self
            .builder
            .logical_and(bool_ty, None, no_overflow, len_ok)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.emit_predicated_value(Some(in_bounds), IrType::Scalar(ScalarType::U32), |this| {
            let word_idx = this
                .builder
                .u_convert(u32_ty, None, word_idx_u64)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            let ptr_ty =
                this.types
                    .pointer_ty(&mut this.builder, StorageClass::StorageBuffer, u32_ty);
            let ptr = this
                .builder
                .access_chain(ptr_ty, None, heap_var, [idx_word, c0, word_idx])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            if non_uniform {
                this.builder.decorate(ptr, Decoration::NonUniform, []);
            }
            this.builder
                .load(u32_ty, None, ptr, None, [])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }

    pub(crate) fn emit_resource_heap_buffer_byte_length(
        &mut self,
        index: ValueId,
        uniformity: IndexUniformity,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(heap_var) = self.resources.resource_heap_buffers else {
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
            let word_len = this.resource_heap_buffer_word_len(heap_var, idx_word, non_uniform)?;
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
