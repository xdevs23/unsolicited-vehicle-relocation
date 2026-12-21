// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rspirv::dr::Builder;
use spirv::{FunctionControl, LoopControl, SelectionControl, StorageClass, Word};
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_ENTRY_BINDING_DWORD, BUFFER_STRIDE_TABLE_ENTRY_DWORDS,
    BUFFER_STRIDE_TABLE_ENTRY_STRIDE_DWORD, BUFFER_STRIDE_TABLE_HEADER_DWORDS,
    BUFFER_STRIDE_TABLE_HEADER_ENTRY_COUNT_DWORD, EmissionErrorKind, IrErrorKind, IrOp, IrType,
    ScalarType, ShaderError, ShaderStage,
};

use crate::emit_global_va_table::maybe_emit_resolve_global_va_fn;
use crate::emit_ops::Emitter;
use crate::resources::Resources;
use crate::types::{EmittedValue, TypeCache};

struct StrideSearchLabels {
    read_hdr: Word,
    loop_head: Word,
    loop_body: Word,
    go_left: Word,
    check_gt: Word,
    go_right: Word,
    found_lbl: Word,
    inner_merge: Word,
    outer_merge: Word,
    loop_cont: Word,
    loop_merge: Word,
    exit_lbl: Word,
    next_lo_id: Word,
    next_hi_id: Word,
}

impl StrideSearchLabels {
    fn alloc(builder: &mut Builder) -> Self {
        Self {
            read_hdr: builder.id(),
            loop_head: builder.id(),
            loop_body: builder.id(),
            go_left: builder.id(),
            check_gt: builder.id(),
            go_right: builder.id(),
            found_lbl: builder.id(),
            inner_merge: builder.id(),
            outer_merge: builder.id(),
            loop_cont: builder.id(),
            loop_merge: builder.id(),
            exit_lbl: builder.id(),
            next_lo_id: builder.id(),
            next_hi_id: builder.id(),
        }
    }
}

struct StrideSearchBuilder<'a> {
    builder: &'a mut Builder,
    types: &'a mut TypeCache,
    stage: ShaderStage,
    table_var: Word,
}

impl StrideSearchBuilder<'_> {
    const fn err(&self) -> ShaderError {
        ShaderError::EmissionFailed {
            stage: self.stage,
            reason: EmissionErrorKind::BuilderFailed,
        }
    }

    fn begin_block(&mut self, label: Word) -> Result<(), ShaderError> {
        let entered = self
            .builder
            .begin_block(Some(label))
            .map_err(|_| self.err())?;
        debug_assert_eq!(entered, label);
        Ok(())
    }

    fn offset_u32(&mut self, base: Word, offset: u32) -> Result<Word, ShaderError> {
        if offset == 0 {
            return Ok(base);
        }
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let c_off = self.types.const_u32(self.builder, offset);
        self.builder
            .i_add(u32_ty, None, base, c_off)
            .map_err(|_| self.err())
    }

    fn load_u32(&mut self, word_idx: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(self.builder, 0);
        let ptr_ty = self
            .types
            .pointer_ty(self.builder, StorageClass::StorageBuffer, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, self.table_var, [c0, word_idx])
            .map_err(|_| self.err())?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|_| self.err())
    }

    fn emit_entry_and_clamped_count(
        &mut self,
        entry_lbl: Word,
        lbl: &StrideSearchLabels,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c_hdr = self
            .types
            .const_u32(self.builder, BUFFER_STRIDE_TABLE_HEADER_DWORDS);
        let c_stride = self
            .types
            .const_u32(self.builder, BUFFER_STRIDE_TABLE_ENTRY_DWORDS);
        let c_count_idx = self
            .types
            .const_u32(self.builder, BUFFER_STRIDE_TABLE_HEADER_ENTRY_COUNT_DWORD);

        self.begin_block(entry_lbl)?;
        let array_len = self
            .builder
            .array_length(u32_ty, None, self.table_var, 0)
            .map_err(|_| self.err())?;
        let has_header = self
            .builder
            .u_greater_than_equal(bool_ty, None, array_len, c_hdr)
            .map_err(|_| self.err())?;
        self.builder
            .selection_merge(lbl.exit_lbl, SelectionControl::NONE)
            .map_err(|_| self.err())?;
        self.builder
            .branch_conditional(has_header, lbl.read_hdr, lbl.exit_lbl, [])
            .map_err(|_| self.err())?;

        self.begin_block(lbl.read_hdr)?;
        let body_words = self
            .builder
            .i_sub(u32_ty, None, array_len, c_hdr)
            .map_err(|_| self.err())?;
        let max_entries = self
            .builder
            .u_div(u32_ty, None, body_words, c_stride)
            .map_err(|_| self.err())?;
        let raw_count = self.load_u32(c_count_idx)?;
        let use_raw = self
            .builder
            .u_less_than(bool_ty, None, raw_count, max_entries)
            .map_err(|_| self.err())?;
        let count = self
            .builder
            .select(u32_ty, None, use_raw, raw_count, max_entries)
            .map_err(|_| self.err())?;
        self.builder.branch(lbl.loop_head).map_err(|_| self.err())?;
        Ok(count)
    }

    fn emit_gt_and_found(
        &mut self,
        binding_index: Word,
        fallback_stride: Word,
        mid: Word,
        base_idx: Word,
        entry_binding: Word,
        lbl: &StrideSearchLabels,
    ) -> Result<(Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c0_u32 = self.types.const_u32(self.builder, 0);
        let c1_u32 = self.types.const_u32(self.builder, 1);

        self.begin_block(lbl.check_gt)?;
        let gt_binding = self
            .builder
            .u_greater_than(bool_ty, None, binding_index, entry_binding)
            .map_err(|_| self.err())?;
        self.builder
            .selection_merge(lbl.inner_merge, SelectionControl::NONE)
            .map_err(|_| self.err())?;
        self.builder
            .branch_conditional(gt_binding, lbl.go_right, lbl.found_lbl, [])
            .map_err(|_| self.err())?;

        self.begin_block(lbl.go_right)?;
        let mid_plus_1 = self
            .builder
            .i_add(u32_ty, None, mid, c1_u32)
            .map_err(|_| self.err())?;
        self.builder
            .branch(lbl.inner_merge)
            .map_err(|_| self.err())?;

        self.begin_block(lbl.found_lbl)?;
        let stride_idx = self.offset_u32(base_idx, BUFFER_STRIDE_TABLE_ENTRY_STRIDE_DWORD)?;
        let raw_stride = self.load_u32(stride_idx)?;
        let is_nonzero = self
            .builder
            .i_not_equal(bool_ty, None, raw_stride, c0_u32)
            .map_err(|_| self.err())?;
        let found_stride = self
            .builder
            .select(u32_ty, None, is_nonzero, raw_stride, fallback_stride)
            .map_err(|_| self.err())?;
        self.builder
            .branch(lbl.loop_merge)
            .map_err(|_| self.err())?;

        self.begin_block(lbl.inner_merge)?;
        self.builder
            .branch(lbl.outer_merge)
            .map_err(|_| self.err())?;
        Ok((mid_plus_1, found_stride))
    }

    fn emit_loop_body(
        &mut self,
        binding_index: Word,
        fallback_stride: Word,
        lo: Word,
        hi: Word,
        lbl: &StrideSearchLabels,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c1_u32 = self.types.const_u32(self.builder, 1);
        let c_hdr = self
            .types
            .const_u32(self.builder, BUFFER_STRIDE_TABLE_HEADER_DWORDS);
        let c_stride = self
            .types
            .const_u32(self.builder, BUFFER_STRIDE_TABLE_ENTRY_DWORDS);

        self.begin_block(lbl.loop_body)?;
        let diff = self
            .builder
            .i_sub(u32_ty, None, hi, lo)
            .map_err(|_| self.err())?;
        let half = self
            .builder
            .shift_right_logical(u32_ty, None, diff, c1_u32)
            .map_err(|_| self.err())?;
        let mid = self
            .builder
            .i_add(u32_ty, None, lo, half)
            .map_err(|_| self.err())?;
        let entry_off = self
            .builder
            .i_mul(u32_ty, None, mid, c_stride)
            .map_err(|_| self.err())?;
        let base_idx = self
            .builder
            .i_add(u32_ty, None, c_hdr, entry_off)
            .map_err(|_| self.err())?;
        let key_idx = self.offset_u32(base_idx, BUFFER_STRIDE_TABLE_ENTRY_BINDING_DWORD)?;
        let entry_binding = self.load_u32(key_idx)?;
        let lt_binding = self
            .builder
            .u_less_than(bool_ty, None, binding_index, entry_binding)
            .map_err(|_| self.err())?;
        self.builder
            .selection_merge(lbl.outer_merge, SelectionControl::NONE)
            .map_err(|_| self.err())?;
        self.builder
            .branch_conditional(lt_binding, lbl.go_left, lbl.check_gt, [])
            .map_err(|_| self.err())?;

        self.begin_block(lbl.go_left)?;
        self.builder
            .branch(lbl.outer_merge)
            .map_err(|_| self.err())?;

        let (mid_plus_1, found_stride) = self.emit_gt_and_found(
            binding_index,
            fallback_stride,
            mid,
            base_idx,
            entry_binding,
            lbl,
        )?;

        self.begin_block(lbl.outer_merge)?;
        let next_lo = self
            .builder
            .phi(
                u32_ty,
                Some(lbl.next_lo_id),
                [(lo, lbl.go_left), (mid_plus_1, lbl.inner_merge)],
            )
            .map_err(|_| self.err())?;
        debug_assert_eq!(next_lo, lbl.next_lo_id);
        let next_hi = self
            .builder
            .phi(
                u32_ty,
                Some(lbl.next_hi_id),
                [(mid, lbl.go_left), (hi, lbl.inner_merge)],
            )
            .map_err(|_| self.err())?;
        debug_assert_eq!(next_hi, lbl.next_hi_id);
        self.builder.branch(lbl.loop_cont).map_err(|_| self.err())?;
        Ok(found_stride)
    }
}

pub fn maybe_emit_resolve_buffer_stride_fn(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    table_var: Option<Word>,
) -> Result<Option<Word>, ShaderError> {
    let Some(table_var) = table_var else {
        return Ok(None);
    };
    let mut sb = StrideSearchBuilder {
        builder,
        types,
        stage,
        table_var,
    };
    let u32_ty = sb.types.scalar_ty(sb.builder, ScalarType::U32);
    let bool_ty = sb.types.scalar_ty(sb.builder, ScalarType::Bool);
    let c0_u32 = sb.types.const_u32(sb.builder, 0);

    let fn_ty = sb.builder.type_function(u32_ty, [u32_ty, u32_ty]);
    let fn_id = sb
        .builder
        .begin_function(u32_ty, None, FunctionControl::NONE, fn_ty)
        .map_err(|_| sb.err())?;
    let binding_index = sb
        .builder
        .function_parameter(u32_ty)
        .map_err(|_| sb.err())?;
    let fallback_stride = sb
        .builder
        .function_parameter(u32_ty)
        .map_err(|_| sb.err())?;
    let entry_lbl = sb.builder.id();
    let lbl = StrideSearchLabels::alloc(sb.builder);

    let count = sb.emit_entry_and_clamped_count(entry_lbl, &lbl)?;

    sb.begin_block(lbl.loop_head)?;
    let lo = sb
        .builder
        .phi(
            u32_ty,
            None,
            [(c0_u32, lbl.read_hdr), (lbl.next_lo_id, lbl.loop_cont)],
        )
        .map_err(|_| sb.err())?;
    let hi = sb
        .builder
        .phi(
            u32_ty,
            None,
            [(count, lbl.read_hdr), (lbl.next_hi_id, lbl.loop_cont)],
        )
        .map_err(|_| sb.err())?;
    let has_more = sb
        .builder
        .u_less_than(bool_ty, None, lo, hi)
        .map_err(|_| sb.err())?;
    sb.builder
        .loop_merge(lbl.loop_merge, lbl.loop_cont, LoopControl::NONE, [])
        .map_err(|_| sb.err())?;
    sb.builder
        .branch_conditional(has_more, lbl.loop_body, lbl.loop_merge, [])
        .map_err(|_| sb.err())?;

    let found_stride = sb.emit_loop_body(binding_index, fallback_stride, lo, hi, &lbl)?;

    sb.begin_block(lbl.loop_cont)?;
    sb.builder.branch(lbl.loop_head).map_err(|_| sb.err())?;

    sb.begin_block(lbl.loop_merge)?;
    let loop_result = sb
        .builder
        .phi(
            u32_ty,
            None,
            [
                (fallback_stride, lbl.loop_head),
                (found_stride, lbl.found_lbl),
            ],
        )
        .map_err(|_| sb.err())?;
    sb.builder.branch(lbl.exit_lbl).map_err(|_| sb.err())?;

    sb.begin_block(lbl.exit_lbl)?;
    let result = sb
        .builder
        .phi(
            u32_ty,
            None,
            [(fallback_stride, entry_lbl), (loop_result, lbl.loop_merge)],
        )
        .map_err(|_| sb.err())?;
    sb.builder.ret_value(result).map_err(|_| sb.err())?;
    sb.builder.end_function().map_err(|_| sb.err())?;
    Ok(Some(fn_id))
}

pub fn emit_table_lookup_helpers(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    resources: &Resources,
) -> Result<(Option<Word>, Option<Word>), ShaderError> {
    let resolve_global_va_fn =
        maybe_emit_resolve_global_va_fn(builder, types, stage, resources.global_va_table_var)?;
    let resolve_buffer_stride_fn = maybe_emit_resolve_buffer_stride_fn(
        builder,
        types,
        stage,
        resources.buffer_stride_table_var,
    )?;
    Ok((resolve_global_va_fn, resolve_buffer_stride_fn))
}

impl Emitter<'_> {
    pub fn hoist_entry_buffer_strides(&mut self) -> Result<(), ShaderError> {
        let Some(fn_id) = self.resolve_buffer_stride_fn else {
            return Ok(());
        };
        let mut unique_bindings = BTreeSet::new();
        for block in &self.module.blocks {
            for inst in &block.instructions {
                if let IrOp::BufferStride { binding_index, .. } = inst.op {
                    unique_bindings.extend([binding_index]);
                }
            }
        }
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        for binding_index in unique_bindings {
            let c_binding = self.types.const_u32(&mut self.builder, binding_index);
            let stride = self
                .builder
                .function_call(u32_ty, None, fn_id, [c_binding, c0])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.hoisted_buffer_strides
                .extend([(binding_index, stride)]);
        }
        Ok(())
    }

    pub fn emit_buffer_stride(
        &mut self,
        binding_index: u32,
        fallback_stride: u32,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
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
