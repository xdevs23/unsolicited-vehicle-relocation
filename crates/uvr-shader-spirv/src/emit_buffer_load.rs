// SPDX-License-Identifier: MIT

use spirv::{StorageClass, Word};
use uvr_shader_core::{EmissionErrorKind, IrType, ResourceRef, ScalarType, ShaderError, ValueId};

use crate::buffer_dword_offsets::{
    BufferStrideSource, DWORD_INDEX_MASK, StridedByteOffset, TableStrideKey, is_dword_scalar,
};
use crate::emit_ops::Emitter;
use crate::resources::BufferVar;
use crate::types::EmittedValue;

#[derive(Debug, Clone, Copy)]
pub struct StrideDwordScale {
    pub key: TableStrideKey,
    pub is_dword_multiple: Word,
    pub multiplier: Word,
    pub shift: Word,
}

#[derive(Debug, Clone, Copy)]
pub struct ScaledBufferIndex {
    scaled: EmittedValue,
    table_scale: Option<StrideDwordScale>,
}

impl Emitter<'_> {
    pub(crate) fn emit_stride_dword_scale(
        &mut self,
        key: TableStrideKey,
        stride: Word,
    ) -> Result<StrideDwordScale, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        let c3 = self.types.const_u32(&mut self.builder, 3);
        let remainder = self
            .builder
            .bitwise_and(u32_ty, None, stride, c3)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let is_dword_multiple = self
            .builder
            .i_equal(bool_ty, None, remainder, c0)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let stride_dwords = self
            .builder
            .shift_right_logical(u32_ty, None, stride, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let multiplier = self
            .builder
            .select(u32_ty, None, is_dword_multiple, stride_dwords, stride)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let shift = self
            .builder
            .select(u32_ty, None, is_dword_multiple, c0, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(StrideDwordScale {
            key,
            is_dword_multiple,
            multiplier,
            shift,
        })
    }

    pub(crate) fn is_unused_byte_math(&self, result: Option<ValueId>) -> bool {
        result.is_some_and(|id| self.strided_loads.unused_byte_math.contains(&id))
    }

    pub(crate) fn emit_scaled_buffer_index(&mut self, product: ValueId) -> Result<(), ShaderError> {
        let Some(&strided) = self.strided_loads.products.get(&product) else {
            return Ok(());
        };
        let (_, index) = self.lookup(strided.index)?;
        let (multiplier, table_scale) = match strided.stride {
            BufferStrideSource::Table(key) => {
                let Some(scale) = self
                    .hoisted_buffer_strides
                    .get(&key)
                    .and_then(|hoisted| hoisted.dword_scale)
                else {
                    return Err(self.err(EmissionErrorKind::UnsupportedOperation));
                };
                (scale.multiplier, Some(scale))
            }
            BufferStrideSource::DwordMultiple { stride_dwords } => {
                (self.types.const_u32(&mut self.builder, stride_dwords), None)
            }
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let scaled = self.emit_lane_1(index, |this, idx| {
            this.builder
                .i_mul(u32_ty, None, idx, multiplier)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })?;
        self.scaled_buffer_indices.extend([(
            product,
            ScaledBufferIndex {
                scaled,
                table_scale,
            },
        )]);
        Ok(())
    }

    fn emit_strided_word_index(
        &mut self,
        offset: StridedByteOffset,
        scaled: Word,
        table_scale: Option<StrideDwordScale>,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let offset_index = if offset.const_bytes == 0 {
            scaled
        } else {
            let addend = match table_scale {
                Some(scale) => {
                    if let Some(hoisted) = self
                        .hoisted_stride_offsets
                        .get(&(scale.key, offset.const_bytes))
                        .copied()
                    {
                        hoisted
                    } else {
                        let dwords = self
                            .types
                            .const_u32(&mut self.builder, offset.const_dwords());
                        let bytes = self.types.const_u32(&mut self.builder, offset.const_bytes);
                        self.builder
                            .select(u32_ty, None, scale.is_dword_multiple, dwords, bytes)
                            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                    }
                }
                None => self
                    .types
                    .const_u32(&mut self.builder, offset.const_dwords()),
            };
            self.builder
                .i_add(u32_ty, None, scaled, addend)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        };
        let unmasked = match table_scale {
            Some(scale) => self
                .builder
                .shift_right_logical(u32_ty, None, offset_index, scale.shift)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?,
            None => offset_index,
        };
        let mask = self.types.const_u32(&mut self.builder, DWORD_INDEX_MASK);
        self.builder
            .bitwise_and(u32_ty, None, unmasked, mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn load_u32_element(
        &mut self,
        storage_class: StorageClass,
        var: Word,
        indices: &[Word],
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, storage_class, u32_ty);
        let ptr = self
            .builder
            .access_chain(
                ptr_ty,
                None,
                var,
                std::iter::once(c0).chain(indices.iter().copied()),
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn load_buffer_u32_word(
        &mut self,
        bvar: BufferVar,
        byte_offset: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_offset, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        match bvar {
            BufferVar::StorageBuffer(var) => {
                self.load_u32_element(StorageClass::StorageBuffer, var, &[word_idx])
            }
            BufferVar::PushConstant(var) => {
                self.load_u32_element(StorageClass::PushConstant, var, &[word_idx])
            }
            BufferVar::UniformBuffer(var) => {
                let c3 = self.types.const_u32(&mut self.builder, 3);
                let c4 = self.types.const_u32(&mut self.builder, 4);
                let vec_idx = self
                    .builder
                    .shift_right_logical(u32_ty, None, byte_offset, c4)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let comp_idx = self
                    .builder
                    .bitwise_and(u32_ty, None, word_idx, c3)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.load_u32_element(StorageClass::Uniform, var, &[vec_idx, comp_idx])
            }
        }
    }

    pub(crate) fn load_buffer_u32_word_u64_offset(
        &mut self,
        bvar: BufferVar,
        off_ty: IrType,
        byte_offset_u64: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let byte_offset_u64 =
            self.emit_bitcast_word(off_ty, IrType::Scalar(ScalarType::U64), byte_offset_u64)?;
        let c2 = self.types.const_u64(&mut self.builder, 2);
        let word_idx_u64 = self
            .builder
            .shift_right_logical(u64_ty, None, byte_offset_u64, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let array_len_u64 = match bvar {
            BufferVar::StorageBuffer(var) => {
                let len_u32 = self
                    .builder
                    .array_length(u32_ty, None, var, 0)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .u_convert(u64_ty, None, len_u32)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            }
            BufferVar::PushConstant(_) => self.types.const_u64(
                &mut self.builder,
                u64::from(self.resources.push_constant_dwords),
            ),
            BufferVar::UniformBuffer(_) => self.types.const_u64(
                &mut self.builder,
                u64::from(self.plan.uniform_vec4_count).saturating_mul(4),
            ),
        };
        let in_bounds = self
            .builder
            .u_less_than(bool_ty, None, word_idx_u64, array_len_u64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.emit_predicated_value(Some(in_bounds), IrType::Scalar(ScalarType::U32), |this| {
            let word_idx = this
                .builder
                .u_convert(u32_ty, None, word_idx_u64)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            match bvar {
                BufferVar::StorageBuffer(var) => {
                    this.load_u32_element(StorageClass::StorageBuffer, var, &[word_idx])
                }
                BufferVar::PushConstant(var) => {
                    this.load_u32_element(StorageClass::PushConstant, var, &[word_idx])
                }
                BufferVar::UniformBuffer(var) => {
                    let c2_u32 = this.types.const_u32(&mut this.builder, 2);
                    let c3_u32 = this.types.const_u32(&mut this.builder, 3);
                    let vec_idx = this
                        .builder
                        .shift_right_logical(u32_ty, None, word_idx, c2_u32)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    let comp_idx = this
                        .builder
                        .bitwise_and(u32_ty, None, word_idx, c3_u32)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    this.load_u32_element(StorageClass::Uniform, var, &[vec_idx, comp_idx])
                }
            }
        })
    }

    pub fn emit_buffer_load(
        &mut self,
        buffer: ResourceRef,
        byte_offset: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let binding_index = match buffer {
            ResourceRef::Binding(binding_index) => binding_index,
            ResourceRef::Heap { index, uniformity } => {
                let (off_ty, off_val) = self.lookup(byte_offset)?;
                return self.emit_resource_heap_buffer_load(
                    index,
                    uniformity,
                    off_ty,
                    off_val,
                    result_type,
                );
            }
        };
        let Some(&bvar) = self.resources.read_buffers.get(&binding_index) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex { binding_index }));
        };
        if let BufferVar::StorageBuffer(var) = bvar
            && is_dword_scalar(result_type)
            && let Some(&offset) = self.strided_loads.byte_offsets.get(&byte_offset)
            && let Some(&index) = self.scaled_buffer_indices.get(&offset.product)
        {
            return self.emit_lane_1(index.scaled, |this, scaled| {
                let word_idx = this.emit_strided_word_index(offset, scaled, index.table_scale)?;
                let raw = this.load_u32_element(StorageClass::StorageBuffer, var, &[word_idx])?;
                this.emit_bitcast_word(IrType::Scalar(ScalarType::U32), result_type, raw)
            });
        }
        let (off_ty, off_val) = self.lookup(byte_offset)?;
        if matches!(off_ty, IrType::Scalar(ScalarType::U64 | ScalarType::I64)) {
            if result_type != IrType::Scalar(ScalarType::U32) {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            }
            return self.emit_lane_1(off_val, |this, off| {
                this.load_buffer_u32_word_u64_offset(bvar, off_ty, off)
            });
        }
        self.emit_lane_1(off_val, |this, off| {
            this.load_typed_from_u32_fn(off, result_type, |inner, addr| {
                inner.load_buffer_u32_word(bvar, addr)
            })
        })
    }

    pub fn emit_buffer_byte_length(
        &mut self,
        buffer: ResourceRef,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if result_type != IrType::Scalar(ScalarType::U32) {
            return Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: uvr_shader_core::IrErrorKind::TypeMismatch,
            });
        }
        let binding_index = match buffer {
            ResourceRef::Binding(binding_index) => binding_index,
            ResourceRef::Heap { index, uniformity } => {
                return self.emit_resource_heap_buffer_byte_length(index, uniformity);
            }
        };
        let Some(&bvar) = self.resources.read_buffers.get(&binding_index) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex { binding_index }));
        };
        let byte_len = match bvar {
            BufferVar::StorageBuffer(var) => {
                let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
                let c2 = self.types.const_u32(&mut self.builder, 2);
                let word_len = self
                    .builder
                    .array_length(u32_ty, None, var, 0)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .shift_left_logical(u32_ty, None, word_len, c2)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            }
            BufferVar::UniformBuffer(_) => {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            }
            BufferVar::PushConstant(_) => self.types.const_u32(
                &mut self.builder,
                self.resources.push_constant_dwords.saturating_mul(4),
            ),
        };
        Ok(EmittedValue::Single(byte_len))
    }
}
