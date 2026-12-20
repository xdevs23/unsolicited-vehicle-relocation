// SPDX-License-Identifier: MIT

use rspirv::dr::Builder;
use spirv::{FunctionControl, LoopControl, SelectionControl, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, GLOBAL_VA_TABLE_ENTRY_DWORDS, GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD,
    GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD, GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD,
    GLOBAL_VA_TABLE_HEADER_DWORDS, GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD, ScalarType,
    ShaderError, ShaderStage,
};

use crate::types::TypeCache;

struct VaSearchLabels {
    read_hdr: Word,
    loop_head: Word,
    loop_body: Word,
    go_left: Word,
    check_end: Word,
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

impl VaSearchLabels {
    fn alloc(builder: &mut Builder) -> Self {
        Self {
            read_hdr: builder.id(),
            loop_head: builder.id(),
            loop_body: builder.id(),
            go_left: builder.id(),
            check_end: builder.id(),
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

struct VaSearchBuilder<'a> {
    builder: &'a mut Builder,
    types: &'a mut TypeCache,
    stage: ShaderStage,
    table_var: Word,
}

impl VaSearchBuilder<'_> {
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

    fn load_u64(&mut self, word_idx: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(self.builder, ScalarType::U64);
        let c1 = self.types.const_u32(self.builder, 1);
        let c32 = self.types.const_u64(self.builder, 32);
        let lo = self.load_u32(word_idx)?;
        let hi_idx = self
            .builder
            .i_add(u32_ty, None, word_idx, c1)
            .map_err(|_| self.err())?;
        let hi = self.load_u32(hi_idx)?;
        let lo64 = self
            .builder
            .u_convert(u64_ty, None, lo)
            .map_err(|_| self.err())?;
        let hi64 = self
            .builder
            .u_convert(u64_ty, None, hi)
            .map_err(|_| self.err())?;
        let hi_shifted = self
            .builder
            .shift_left_logical(u64_ty, None, hi64, c32)
            .map_err(|_| self.err())?;
        self.builder
            .bitwise_or(u64_ty, None, lo64, hi_shifted)
            .map_err(|_| self.err())
    }

    fn emit_loop_body(
        &mut self,
        addr: Word,
        lo: Word,
        hi: Word,
        lbl: &VaSearchLabels,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c1_u32 = self.types.const_u32(self.builder, 1);
        let c_hdr = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_HEADER_DWORDS);
        let c_stride = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_ENTRY_DWORDS);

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
        let start_idx = self.offset_u32(base_idx, GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD)?;
        let guest_start = self.load_u64(start_idx)?;
        let lt_start = self
            .builder
            .u_less_than(bool_ty, None, addr, guest_start)
            .map_err(|_| self.err())?;
        self.builder
            .selection_merge(lbl.outer_merge, SelectionControl::NONE)
            .map_err(|_| self.err())?;
        self.builder
            .branch_conditional(lt_start, lbl.go_left, lbl.check_end, [])
            .map_err(|_| self.err())?;

        self.begin_block(lbl.go_left)?;
        self.builder
            .branch(lbl.outer_merge)
            .map_err(|_| self.err())?;

        let (mid_plus_1, host_addr) = self.emit_upper_bound_check(addr, mid, base_idx, lbl)?;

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
        Ok(host_addr)
    }

    fn emit_upper_bound_check(
        &mut self,
        addr: Word,
        mid: Word,
        base_idx: Word,
        lbl: &VaSearchLabels,
    ) -> Result<(Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(self.builder, ScalarType::U64);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c1_u32 = self.types.const_u32(self.builder, 1);
        let c0_u64 = self.types.const_u64(self.builder, 0);
        let c3_u64 = self.types.const_u64(self.builder, 3);
        let c4_u64 = self.types.const_u64(self.builder, 4);

        self.begin_block(lbl.check_end)?;
        let end_idx = self.offset_u32(base_idx, GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD)?;
        let guest_end = self.load_u64(end_idx)?;
        let ge_end = self
            .builder
            .u_greater_than_equal(bool_ty, None, addr, guest_end)
            .map_err(|_| self.err())?;
        let rem = self
            .builder
            .i_sub(u64_ty, None, guest_end, addr)
            .map_err(|_| self.err())?;
        let rem_lt_4 = self
            .builder
            .u_less_than(bool_ty, None, rem, c4_u64)
            .map_err(|_| self.err())?;
        let go_right_cond = self
            .builder
            .logical_or(bool_ty, None, ge_end, rem_lt_4)
            .map_err(|_| self.err())?;
        self.builder
            .selection_merge(lbl.inner_merge, SelectionControl::NONE)
            .map_err(|_| self.err())?;
        self.builder
            .branch_conditional(go_right_cond, lbl.go_right, lbl.found_lbl, [])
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
        let delta_idx = self.offset_u32(base_idx, GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD)?;
        let host_delta = self.load_u64(delta_idx)?;
        let raw_host = self
            .builder
            .i_add(u64_ty, None, addr, host_delta)
            .map_err(|_| self.err())?;
        let low_bits = self
            .builder
            .bitwise_and(u64_ty, None, raw_host, c3_u64)
            .map_err(|_| self.err())?;
        let is_aligned = self
            .builder
            .i_equal(bool_ty, None, low_bits, c0_u64)
            .map_err(|_| self.err())?;
        let host_addr = self
            .builder
            .select(u64_ty, None, is_aligned, raw_host, c0_u64)
            .map_err(|_| self.err())?;
        self.builder
            .branch(lbl.loop_merge)
            .map_err(|_| self.err())?;

        self.begin_block(lbl.inner_merge)?;
        self.builder
            .branch(lbl.outer_merge)
            .map_err(|_| self.err())?;
        Ok((mid_plus_1, host_addr))
    }

    fn emit_entry_and_clamped_count(
        &mut self,
        raw_addr: Word,
        entry_lbl: Word,
        lbl: &VaSearchLabels,
    ) -> Result<(Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(self.builder, ScalarType::U64);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c_align_mask = self.types.const_u64(self.builder, !3u64);
        let c_hdr = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_HEADER_DWORDS);
        let c_stride = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_ENTRY_DWORDS);
        let c_count_idx = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD);

        self.begin_block(entry_lbl)?;
        let addr = self
            .builder
            .bitwise_and(u64_ty, None, raw_addr, c_align_mask)
            .map_err(|_| self.err())?;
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
        Ok((addr, count))
    }
}

pub fn maybe_emit_resolve_global_va_fn(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    table_var: Option<Word>,
) -> Result<Option<Word>, ShaderError> {
    let Some(table_var) = table_var else {
        return Ok(None);
    };
    let mut sb = VaSearchBuilder {
        builder,
        types,
        stage,
        table_var,
    };
    let u32_ty = sb.types.scalar_ty(sb.builder, ScalarType::U32);
    let u64_ty = sb.types.scalar_ty(sb.builder, ScalarType::U64);
    let bool_ty = sb.types.scalar_ty(sb.builder, ScalarType::Bool);
    let c0_u32 = sb.types.const_u32(sb.builder, 0);
    let c0_u64 = sb.types.const_u64(sb.builder, 0);

    let fn_ty = sb.builder.type_function(u64_ty, [u64_ty]);
    let fn_id = sb
        .builder
        .begin_function(u64_ty, None, FunctionControl::NONE, fn_ty)
        .map_err(|_| sb.err())?;
    let raw_addr = sb
        .builder
        .function_parameter(u64_ty)
        .map_err(|_| sb.err())?;
    let entry_lbl = sb.builder.id();
    let lbl = VaSearchLabels::alloc(sb.builder);

    let (addr, count) = sb.emit_entry_and_clamped_count(raw_addr, entry_lbl, &lbl)?;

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

    let host_addr = sb.emit_loop_body(addr, lo, hi, &lbl)?;

    sb.begin_block(lbl.loop_cont)?;
    sb.builder.branch(lbl.loop_head).map_err(|_| sb.err())?;

    sb.begin_block(lbl.loop_merge)?;
    let loop_result = sb
        .builder
        .phi(
            u64_ty,
            None,
            [(c0_u64, lbl.loop_head), (host_addr, lbl.found_lbl)],
        )
        .map_err(|_| sb.err())?;
    sb.builder.branch(lbl.exit_lbl).map_err(|_| sb.err())?;

    sb.begin_block(lbl.exit_lbl)?;
    let result = sb
        .builder
        .phi(
            u64_ty,
            None,
            [(c0_u64, entry_lbl), (loop_result, lbl.loop_merge)],
        )
        .map_err(|_| sb.err())?;
    sb.builder.ret_value(result).map_err(|_| sb.err())?;
    sb.builder.end_function().map_err(|_| sb.err())?;
    Ok(Some(fn_id))
}
