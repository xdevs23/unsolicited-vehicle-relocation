// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rspirv::dr::Builder;
use spirv::{StorageClass, Word};
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD, BUFFER_STRIDE_TABLE_GUEST_ADDRESS_DWORDS,
    BUFFER_STRIDE_TABLE_HEADER_DWORDS, BUFFER_STRIDE_TABLE_LANE_DWORDS,
    BUFFER_STRIDE_TABLE_ZERO_DWORD, EmissionErrorKind, HEAP_SLOT_KEY_BASE, HEAP_SLOT_KEY_STRIDE,
    IrErrorKind, IrModule, IrOp, IrType, ResourceRef, ScalarType, ShaderError, ShaderStage,
    ValueId,
};

use crate::emit_buffer_stride_table::TablePayloadWord;
use crate::emit_global_va_table::{ResolveGlobalVaFn, maybe_emit_resolve_global_va_fn};
use crate::emit_ops::Emitter;
use crate::resources::Resources;
use crate::types::{EmittedValue, TypeCache};
use crate::va_table_words::VaTableSection;

pub struct GuestAddressLookups {
    pub guest_spans: Option<ResolveGlobalVaFn>,
    pub heap_slots: Option<ResolveGlobalVaFn>,
    bound_views: BTreeMap<u32, Word>,
}

fn reads_heap_guest_address(module: &IrModule) -> bool {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|inst| {
            matches!(
                inst.op,
                IrOp::BufferGuestAddress {
                    buffer: ResourceRef::Heap { .. }
                }
            )
        })
}

pub fn emit_guest_address_lookups(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    module: &IrModule,
    resources: &Resources,
) -> Result<GuestAddressLookups, ShaderError> {
    let table_var = resources.global_va_table_var;
    let heap_table_var = table_var.filter(|_| reads_heap_guest_address(module));
    Ok(GuestAddressLookups {
        guest_spans: maybe_emit_resolve_global_va_fn(
            builder,
            types,
            stage,
            table_var,
            VaTableSection::GuestSpans,
        )?,
        heap_slots: maybe_emit_resolve_global_va_fn(
            builder,
            types,
            stage,
            heap_table_var,
            VaTableSection::HeapSlots,
        )?,
        bound_views: BTreeMap::new(),
    })
}

impl Emitter<'_> {
    fn u32_i_add(&mut self, lhs: Word, rhs: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        self.builder
            .i_add(u32_ty, None, lhs, rhs)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn u32_i_mul(&mut self, lhs: Word, rhs: u32) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let factor = self.types.const_u32(&mut self.builder, rhs);
        self.builder
            .i_mul(u32_ty, None, lhs, factor)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn pack_u32_pair(&mut self, lo: Word, hi: Word) -> Result<Word, ShaderError> {
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        let high_shift = self
            .types
            .const_u64(&mut self.builder, u64::from(u32::BITS));
        let lo64 = self
            .builder
            .u_convert(u64_ty, None, lo)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi64 = self
            .builder
            .u_convert(u64_ty, None, hi)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi_shifted = self
            .builder
            .shift_left_logical(u64_ty, None, hi64, high_shift)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .bitwise_or(u64_ty, None, lo64, hi_shifted)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn hoist_buffer_guest_address(
        &mut self,
        table_var: Word,
        binding_index: u32,
        payload: TablePayloadWord,
    ) -> Result<(), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let zero_idx = self
            .types
            .const_u32(&mut self.builder, BUFFER_STRIDE_TABLE_ZERO_DWORD);
        let base_idx = self.types.const_u32(
            &mut self.builder,
            BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD,
        );
        let header_dwords = self
            .types
            .const_u32(&mut self.builder, BUFFER_STRIDE_TABLE_HEADER_DWORDS);
        let address_base =
            self.load_u32_element(StorageClass::StorageBuffer, table_var, &[base_idx])?;
        let has_addresses = self
            .builder
            .i_not_equal(bool_ty, None, address_base, zero_idx)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let is_present = self
            .builder
            .logical_and(bool_ty, None, payload.in_range, has_addresses)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lane_dwords = self.u32_i_mul(payload.lane_count, BUFFER_STRIDE_TABLE_LANE_DWORDS)?;
        let payload_start = self.u32_i_add(header_dwords, lane_dwords)?;
        let payload_offset = self
            .builder
            .i_sub(u32_ty, None, payload.index, payload_start)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let address_offset =
            self.u32_i_mul(payload_offset, BUFFER_STRIDE_TABLE_GUEST_ADDRESS_DWORDS)?;
        let lo_idx = self.u32_i_add(address_base, address_offset)?;
        let one = self.types.const_u32(&mut self.builder, 1);
        let hi_idx = self.u32_i_add(lo_idx, one)?;
        let mut halves = [lo_idx, hi_idx];
        for half in &mut halves {
            let safe_idx = self
                .builder
                .select(u32_ty, None, is_present, *half, zero_idx)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            *half = self.load_u32_element(StorageClass::StorageBuffer, table_var, &[safe_idx])?;
        }
        let address = self.pack_u32_pair(halves[0], halves[1])?;
        self.guest_addresses
            .bound_views
            .extend([(binding_index, address)]);
        Ok(())
    }

    fn emit_heap_guest_address(&mut self, index: ValueId) -> Result<EmittedValue, ShaderError> {
        let (idx_ty, idx_v) = self.lookup(index)?;
        self.emit_lane_1(idx_v, |this, raw_idx| {
            let Some((fn_id, result_ty)) = this
                .guest_addresses
                .heap_slots
                .as_ref()
                .map(|lookup| (lookup.fn_id, lookup.result_ty))
            else {
                return Err(this.err(EmissionErrorKind::UnsupportedGlobalMemory));
            };
            let u64_ty = this.types.scalar_ty(&mut this.builder, ScalarType::U64);
            let key_base = this.types.const_u64(&mut this.builder, HEAP_SLOT_KEY_BASE);
            let key_stride = this
                .types
                .const_u64(&mut this.builder, HEAP_SLOT_KEY_STRIDE);
            let idx_u32 =
                this.emit_bitcast_word(idx_ty, IrType::Scalar(ScalarType::U32), raw_idx)?;
            let idx_u64 = this
                .builder
                .u_convert(u64_ty, None, idx_u32)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            let slot_offset = this
                .builder
                .i_mul(u64_ty, None, idx_u64, key_stride)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            let key = this
                .builder
                .bitwise_or(u64_ty, None, key_base, slot_offset)
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            let resolved = this
                .builder
                .function_call(result_ty, None, fn_id, [key])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            this.builder
                .composite_extract(u64_ty, None, resolved, [0])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }

    pub(crate) fn emit_buffer_guest_address(
        &mut self,
        buffer: ResourceRef,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if result_type != IrType::Scalar(ScalarType::U64) {
            return Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        match buffer {
            ResourceRef::Binding(binding_index) => self
                .guest_addresses
                .bound_views
                .get(&binding_index)
                .map(|&address| EmittedValue::Single(address))
                .ok_or_else(|| self.err(EmissionErrorKind::InvalidBindingIndex { binding_index })),
            ResourceRef::Heap { index, .. } => self.emit_heap_guest_address(index),
        }
    }
}
