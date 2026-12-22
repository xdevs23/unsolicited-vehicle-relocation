// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rspirv::dr::Builder;
use spirv::{StorageClass, Word};
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_HEADER_DWORDS, BUFFER_STRIDE_TABLE_LANE_BASE_DWORD,
    BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD, BUFFER_STRIDE_TABLE_LANE_DWORDS,
    BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD, BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD,
    BUFFER_STRIDE_TABLE_ZERO_DWORD, DESCRIPTOR_BINDING_PARAM_STRIDE, EmissionErrorKind,
    IrErrorKind, IrOp, IrType, ResourceRef, ScalarType, ShaderError, ShaderStage,
};

use crate::emit_global_va_table::{ResolveGlobalVaFn, maybe_emit_resolve_global_va_fn};
use crate::emit_ops::Emitter;
use crate::resources::Resources;
use crate::types::{EmittedValue, TypeCache};

pub fn emit_table_lookup_helpers(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    resources: &Resources,
) -> Result<Option<ResolveGlobalVaFn>, ShaderError> {
    maybe_emit_resolve_global_va_fn(builder, types, stage, resources.global_va_table_var)
}

impl Emitter<'_> {
    pub(crate) fn load_stride_table_word(
        &mut self,
        table_var: Word,
        word_idx: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::StorageBuffer, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, table_var, [c0, word_idx])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn hoist_entry_buffer_strides(&mut self) -> Result<(), ShaderError> {
        let Some(table_var) = self.resources.buffer_stride_table_var else {
            return Ok(());
        };
        let mut unique_bindings = BTreeSet::new();
        for block in &self.module.blocks {
            for inst in &block.instructions {
                if let IrOp::BufferStride {
                    buffer: ResourceRef::Binding(binding_index),
                    ..
                } = inst.op
                {
                    unique_bindings.extend([binding_index]);
                }
            }
        }
        if unique_bindings.is_empty() {
            return Ok(());
        }

        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let c_zero_idx = self
            .types
            .const_u32(&mut self.builder, BUFFER_STRIDE_TABLE_ZERO_DWORD);
        let c_lane_count_idx = self
            .types
            .const_u32(&mut self.builder, BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD);
        let lane_count = self.load_stride_table_word(table_var, c_lane_count_idx)?;

        for binding_index in unique_bindings {
            let lane = binding_index % DESCRIPTOR_BINDING_PARAM_STRIDE;
            let group = binding_index / DESCRIPTOR_BINDING_PARAM_STRIDE;
            let dir_off =
                BUFFER_STRIDE_TABLE_HEADER_DWORDS + lane * BUFFER_STRIDE_TABLE_LANE_DWORDS;

            let c_lane = self.types.const_u32(&mut self.builder, lane);
            let c_group = self.types.const_u32(&mut self.builder, group);
            let c_base_idx = self.types.const_u32(
                &mut self.builder,
                dir_off + BUFFER_STRIDE_TABLE_LANE_BASE_DWORD,
            );
            let c_min_idx = self.types.const_u32(
                &mut self.builder,
                dir_off + BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD,
            );
            let c_len_idx = self.types.const_u32(
                &mut self.builder,
                dir_off + BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD,
            );

            let in_lanes = self
                .builder
                .u_less_than(bool_ty, None, c_lane, lane_count)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let base_word_idx = self
                .builder
                .select(u32_ty, None, in_lanes, c_base_idx, c_zero_idx)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let min_word_idx = self
                .builder
                .select(u32_ty, None, in_lanes, c_min_idx, c_zero_idx)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let len_word_idx = self
                .builder
                .select(u32_ty, None, in_lanes, c_len_idx, c_zero_idx)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

            let base = self.load_stride_table_word(table_var, base_word_idx)?;
            let min_group = self.load_stride_table_word(table_var, min_word_idx)?;
            let group_len = self.load_stride_table_word(table_var, len_word_idx)?;

            let rel_group = self
                .builder
                .i_sub(u32_ty, None, c_group, min_group)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let in_min = self
                .builder
                .u_greater_than_equal(bool_ty, None, c_group, min_group)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let in_len = self
                .builder
                .u_less_than(bool_ty, None, rel_group, group_len)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let in_range = self
                .builder
                .logical_and(bool_ty, None, in_min, in_len)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let payload_idx = self
                .builder
                .i_add(u32_ty, None, base, rel_group)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let safe_idx = self
                .builder
                .select(u32_ty, None, in_range, payload_idx, c_zero_idx)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let stride = self.load_stride_table_word(table_var, safe_idx)?;
            self.hoisted_buffer_strides
                .extend([(binding_index, stride)]);
        }
        Ok(())
    }

    pub fn emit_buffer_stride(
        &mut self,
        buffer: ResourceRef,
        fallback_stride: u32,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let binding_index = match buffer {
            ResourceRef::Binding(binding_index) => binding_index,
            ResourceRef::Heap { index, .. } => {
                return self.emit_resource_heap_buffer_stride(index, fallback_stride, result_type);
            }
        };
        if result_type != IrType::Scalar(ScalarType::U32) {
            return Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        let Some(&hoisted) = self.hoisted_buffer_strides.get(&binding_index) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c_fallback = self.types.const_u32(&mut self.builder, fallback_stride);
        let has_stride = self
            .builder
            .i_not_equal(bool_ty, None, hoisted, c0)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let id = self
            .builder
            .select(u32_ty, None, has_stride, hoisted, c_fallback)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Single(id))
    }
}
