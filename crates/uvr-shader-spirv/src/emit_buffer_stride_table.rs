// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use spirv::{StorageClass, Word};
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_HEADER_DWORDS, BUFFER_STRIDE_TABLE_LANE_BASE_DWORD,
    BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD, BUFFER_STRIDE_TABLE_LANE_DWORDS,
    BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD, BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD,
    BUFFER_STRIDE_TABLE_ZERO_DWORD, DESCRIPTOR_BINDING_PARAM_STRIDE, EmissionErrorKind,
    IrErrorKind, IrModule, IrOp, IrType, ResourceRef, ScalarType, ShaderError,
};

use crate::buffer_dword_offsets::TableStrideKey;
use crate::emit_buffer_load::StrideDwordScale;
use crate::emit_ops::Emitter;
use crate::types::EmittedValue;

#[derive(Debug, Clone, Copy)]
pub struct HoistedBufferStride {
    stride_bytes: Word,
    pub(crate) dword_scale: Option<StrideDwordScale>,
}

#[derive(Default)]
struct TableElementUses {
    fallback_strides: BTreeSet<u32>,
    has_typed_access: bool,
    reads_guest_address: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct TablePayloadWord {
    pub(crate) index: Word,
    pub(crate) in_range: Word,
    pub(crate) lane_count: Word,
}

fn collect_table_element_uses(module: &IrModule) -> BTreeMap<u32, TableElementUses> {
    let mut uses_by_binding: BTreeMap<u32, TableElementUses> = BTreeMap::new();
    for inst in module.blocks.iter().flat_map(|b| &b.instructions) {
        match inst.op {
            IrOp::BufferStride {
                buffer: ResourceRef::Binding(binding_index),
                fallback_stride,
            } => {
                uses_by_binding
                    .entry(binding_index)
                    .or_default()
                    .fallback_strides
                    .extend([fallback_stride]);
            }
            IrOp::BufferFormatLoad {
                buffer: ResourceRef::Binding(binding_index),
                ..
            }
            | IrOp::BufferFormatStore {
                buffer: ResourceRef::Binding(binding_index),
                ..
            } => {
                uses_by_binding
                    .entry(binding_index)
                    .or_default()
                    .has_typed_access = true;
            }
            IrOp::BufferGuestAddress {
                buffer: ResourceRef::Binding(binding_index),
            } => {
                uses_by_binding
                    .entry(binding_index)
                    .or_default()
                    .reads_guest_address = true;
            }
            _ => {}
        }
    }
    uses_by_binding
}

impl Emitter<'_> {
    pub fn hoist_entry_buffer_elements(&mut self) -> Result<(), ShaderError> {
        let Some(table_var) = self.resources.buffer_stride_table_var else {
            return Ok(());
        };
        let uses_by_binding = collect_table_element_uses(self.module);
        if uses_by_binding.is_empty() {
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
        let lane_count =
            self.load_u32_element(StorageClass::StorageBuffer, table_var, &[c_lane_count_idx])?;

        for (binding_index, uses) in uses_by_binding {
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

            let base =
                self.load_u32_element(StorageClass::StorageBuffer, table_var, &[base_word_idx])?;
            let min_group =
                self.load_u32_element(StorageClass::StorageBuffer, table_var, &[min_word_idx])?;
            let group_len =
                self.load_u32_element(StorageClass::StorageBuffer, table_var, &[len_word_idx])?;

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
            if uses.reads_guest_address {
                self.hoist_buffer_guest_address(
                    table_var,
                    binding_index,
                    TablePayloadWord {
                        index: payload_idx,
                        in_range,
                        lane_count,
                    },
                )?;
            }
            if uses.has_typed_access || !uses.fallback_strides.is_empty() {
                let element =
                    self.load_u32_element(StorageClass::StorageBuffer, table_var, &[safe_idx])?;
                self.hoist_element_uses(binding_index, uses, element)?;
            }
        }
        Ok(())
    }

    fn hoist_element_uses(
        &mut self,
        binding_index: u32,
        uses: TableElementUses,
        element: Word,
    ) -> Result<(), ShaderError> {
        if uses.has_typed_access {
            let descriptor = self.resolve_typed_descriptor(element)?;
            self.typed_descriptors
                .bound
                .extend([(binding_index, descriptor)]);
        }
        for fallback_stride in uses.fallback_strides {
            self.hoist_effective_stride(
                TableStrideKey {
                    binding_index,
                    fallback_stride,
                },
                element,
            )?;
        }
        Ok(())
    }

    fn hoist_effective_stride(
        &mut self,
        key: TableStrideKey,
        element: Word,
    ) -> Result<(), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let stride_bytes = self.element_stride_or(element, key.fallback_stride)?;
        let dword_scale = if self.strided_loads.uses_table_stride(key) {
            let scale = self.emit_stride_dword_scale(key, stride_bytes)?;
            let const_offsets = self.strided_loads.table_const_offsets(key);
            for const_bytes in const_offsets {
                let dwords = self.types.const_u32(&mut self.builder, const_bytes >> 2);
                let bytes = self.types.const_u32(&mut self.builder, const_bytes);
                let selected = self
                    .builder
                    .select(u32_ty, None, scale.is_dword_multiple, dwords, bytes)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.hoisted_stride_offsets
                    .extend([((key, const_bytes), selected)]);
            }
            Some(scale)
        } else {
            None
        };
        self.hoisted_buffer_strides.extend([(
            key,
            HoistedBufferStride {
                stride_bytes,
                dword_scale,
            },
        )]);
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
        let key = TableStrideKey {
            binding_index,
            fallback_stride,
        };
        let Some(hoisted) = self.hoisted_buffer_strides.get(&key) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        Ok(EmittedValue::Single(hoisted.stride_bytes))
    }
}
